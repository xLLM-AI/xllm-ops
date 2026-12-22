// Portions derived from TileLang Ascend (MIT), Copyright (c) Tile-AI.
// See LICENSE in this directory.
#pragma once
// clang-format off
#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
// clang-format on

#include "catlass/detail/tag_to_layout.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/tile/atlasa2/copy_gm_to_l1.hpp"
// Use the native Ascend 950 Cube data movement.
#include "catlass/gemm/tile/ascend950/copy_l0c_to_gm.hpp"
#include "catlass/gemm/tile/ascend950/copy_l1_to_l0a.hpp"
#include "catlass/gemm/tile/ascend950/copy_l1_to_l0b.hpp"
#include "catlass/gemm/tile/atlasa2/copy_ub_to_gm.hpp"
#include "catlass/layout/layout.hpp"

#include "../../arch35/reduce_2d_950.h"

#define CUDART_INF_F 1.0f / 0.0f

// Vector-function attributes used by the retained 950 kernels. These were
// provided by the validated TileLang checkout's CATLASS compatibility header.
#ifndef CATLASS_DEVICE_SIMD_VF
#define CATLASS_DEVICE_SIMD_VF __simd_vf__ static
#endif

namespace tl::ascend {
using namespace Catlass;
using namespace tla;
using namespace Catlass::Gemm::Tile;
using namespace Catlass::Gemm::Block;
using namespace AscendC;

// The shared CATLASS MTE loaders supply the GM-to-L1 copy specialization.
using GmToL1ArchTag = Arch::AtlasA2;
using L1ToL0ArchTag = Arch::Ascend950;
using L0CToGmArchTag = Arch::Ascend950;
using LayoutGM = layout::RowMajor;

// The Ascend 950 L0A load specialization uses zN.
using LayoutL0A = layout::zN;
using LayoutL0B = layout::nZ;
using LayoutL1 = layout::zN;
using LayoutL1T = layout::nZ;

// Keep zero coordinates as uint32_t for the CATLASS loader's CeilDiv<T>.
CATLASS_DEVICE auto SaraZeroTileCoord() {
  return tla::MakeCoord(uint32_t{0}, uint32_t{0});
}

// Elements of T in a 32-byte C0 block.
template <typename T> CATLASS_DEVICE constexpr uint32_t EleNumPerC0() {
  return BYTE_PER_C0 / sizeof(T);
}

template <typename T>
CATLASS_DEVICE constexpr uint64_t EleNumToBytes(uint64_t n) {
  return n * sizeof(T);
}

template <typename T, uint32_t dstM, uint32_t dstN>
CATLASS_DEVICE void
copy_gm_to_l1(LocalTensor<T> dstTensor, GlobalTensor<T> srcTensor,
              uint32_t realSrcN = 1, uint32_t realTailM = 0,
              uint32_t realTailN = 0, bool need_clear = true) {
  uint32_t tailM = realTailM == 0 ? dstM : realTailM;
  uint32_t tailN = realTailN == 0 ? dstN : realTailN;
  // Only the primary copy (dst offset 0, i.e. need_clear == true) is allowed to
  // zero-init the full L1 tile. Sub-region copies (need_clear == false, e.g.
  // the second DMA of a splice / vertical-merge pattern) must NOT clear,
  // otherwise they clobber data already written into the same NZ tile. The
  // full-tile clear is only correct when it targets the tile base, which the
  // codegen guarantees by passing need_clear = (dst_offset == 0).
  //
  // The clear must cover the zN FRACTAL extent, not just dstM*dstN elements:
  // the zN layout pads rows up to 16 and interleaves the padding holes inside
  // the tile (e.g. zN(K=200, N=128) stores each 16-column N band at a
  // roundUp16(K)*16 = 3328-element stride, leaving 8 unwritten K rows per
  // band). The GM copy only writes valid elements, and Mmad rounds its k
  // argument up to whole C0 fractals, so a gemm_v0 K-tail tile
  // (kSize % 16 != 0) multiplies whatever sits in those holes (issue #1341).
  // Zero-init them whenever the tile has fractal padding
  // (extent != dstM*dstN) or a partial tail copy.
  constexpr uint32_t ELE_PER_C0 = EleNumPerC0<T>();
  constexpr uint32_t C0_PER_FRACTAL = Catlass::C0_NUM_PER_FRACTAL;

  const uint32_t paddedRows =
      (dstM + C0_PER_FRACTAL - 1) / C0_PER_FRACTAL * C0_PER_FRACTAL;
  const uint32_t fractalExtent =
      ((dstN + ELE_PER_C0 - 1) / ELE_PER_C0) * paddedRows * ELE_PER_C0;
  if (need_clear &&
      (tailM != dstM || tailN != dstN || fractalExtent != dstM * dstN)) {
    AscendC::InitConstValue(
        dstTensor, {1,
                    static_cast<uint16_t>(EleNumToBytes<T>(fractalExtent) /
                                          Catlass::BYTE_PER_C0),
                    0, 0});
    AscendC::PipeBarrier<PIPE_MTE2>();
  }
  auto src_full_layout = tla::MakeLayout<T, LayoutGM>(tailM, realSrcN);
  auto src_full =
      tla::MakeTensor(srcTensor, src_full_layout, Arch::PositionGM{});
  auto src =
      tla::GetTile(src_full, SaraZeroTileCoord(),
                   tla::MakeShape(tailM, tailN));

  constexpr auto layoutInL1 = tla::MakeLayout<T, LayoutL1>(dstM, dstN);
  auto dst = tla::MakeTensor(dstTensor, layoutInL1, Arch::PositionL1{});

  TileCopyTla<GmToL1ArchTag, decltype(src), decltype(dst)> tileCopier;
  tileCopier(dst, src);
}

template <typename T, uint32_t srcM, uint32_t srcN, bool transpose = false>
CATLASS_DEVICE void copy_l1_to_l0a(LocalTensor<T> dstTensor,
                                   LocalTensor<T> srcTensor, uint32_t dstM,
                                   uint32_t dstN) {
  using LayoutL1Sel = std::conditional_t<transpose, LayoutL1T, LayoutL1>;
  constexpr auto src_layout = transpose
                                  ? tla::MakeLayout<T, LayoutL1Sel>(srcN, srcM)
                                  : tla::MakeLayout<T, LayoutL1Sel>(srcM, srcN);
  auto src_full = tla::MakeTensor(srcTensor, src_layout, Arch::PositionL1{});
  auto src =
      tla::GetTile(src_full, SaraZeroTileCoord(),
                   tla::MakeShape(dstM, dstN));

  auto layoutAInL0 = tla::MakeLayout<T, LayoutL0A>(dstM, dstN);
  auto dst = tla::MakeTensor(dstTensor, layoutAInL0, Arch::PositionL0A{});

  TileCopyTla<L1ToL0ArchTag, decltype(src), decltype(dst)> tileCopier;
  tileCopier(dst, src);
}

template <typename T, uint32_t srcM, uint32_t srcN, bool transpose = false>
CATLASS_DEVICE void copy_l1_to_l0b(LocalTensor<T> dstTensor,
                                   LocalTensor<T> srcTensor, uint32_t dstM,
                                   uint32_t dstN) {
  using LayoutL1Sel = std::conditional_t<transpose, LayoutL1T, LayoutL1>;
  constexpr auto src_layout = transpose
                                  ? tla::MakeLayout<T, LayoutL1Sel>(srcN, srcM)
                                  : tla::MakeLayout<T, LayoutL1Sel>(srcM, srcN);
  auto src_full = tla::MakeTensor(srcTensor, src_layout, Arch::PositionL1{});
  auto src =
      tla::GetTile(src_full, SaraZeroTileCoord(),
                   tla::MakeShape(dstM, dstN));

  auto layoutBInL0 = tla::MakeLayout<T, LayoutL0B>(dstM, dstN);
  auto dst = tla::MakeTensor(dstTensor, layoutBInL0, Arch::PositionL0B{});

  TileCopyTla<L1ToL0ArchTag, decltype(src), decltype(dst)> tileCopier;
  tileCopier(dst, src);
}

template <typename T1, typename T2, uint32_t M, uint32_t N>
CATLASS_DEVICE void mma(LocalTensor<T1> const A, LocalTensor<T1> const B,
                        LocalTensor<T2> const C, bool init, uint32_t K,
                        uint32_t n_actual = N, uint8_t unitFlag = 0) {
  // n_actual: runtime number of output columns to compute (<= N). Defaults to
  // the compile-time N, so existing callers are byte-identical. Enables
  // variable-N gemm (e.g. QK over the actual window length), mirroring how K is
  // already a runtime arg.
  MmadParams mmadParams;
  mmadParams.m = M;
  mmadParams.n = n_actual;
  mmadParams.k = K;
  mmadParams.cmatrixInitVal = init;
  // MmadParams does not default-initialise cmatrixSource, and the hardware
  // reads it whenever cmatrixInitVal == false (an accumulating mma, C sourced
  // from L0C). A single-mma caller never notices, but a K-accumulating sequence
  // that also sets unitFlag reads the uninitialised field and hangs the cube.
  // false ("source from L0C") is what every accumulating caller already means.
  mmadParams.cmatrixSource = false;
  // unitFlag drives the hardware mma->fixpipe pipeline: 0b10 keeps the result
  // in L0C, 0b11 releases it to a paired fixpipe. That is what lets
  // fixpipe(tile i) overlap mma(tile i+1) across a two-slot L0C ping-pong,
  // without a software M_FIX/FIX_M handshake. Defaults to 0 (off), so every
  // existing caller is byte-for-byte unchanged.
  mmadParams.unitFlag = unitFlag;

  Mmad(C, A, B, mmadParams);
}

template <typename T1, typename T2, typename LayoutGM, uint32_t srcM,
          uint32_t srcN, bool enRelu = false>
CATLASS_DEVICE void
copy_l0c_to_gm(GlobalTensor<T2> dstTensor, LocalTensor<T1> srcTensor,
               uint32_t realDstN = 1, uint32_t realTailM = 0,
               uint32_t realTailN = 0, uint8_t unitFlag = 0) {
  uint32_t tailM = realTailM == 0 ? srcM : realTailM;
  uint32_t tailN = realTailN == 0 ? srcN : realTailN;
  auto layoutInL0C = tla::MakeLayoutL0C(srcM, srcN);
  auto src = tla::MakeTensor(srcTensor, layoutInL0C, Arch::PositionL0C{});
  auto dst_full_layout = tla::MakeLayout<T2, LayoutGM>(tailM, realDstN);
  auto dst_full =
      tla::MakeTensor(dstTensor, dst_full_layout, Arch::PositionGM{});
  auto dst =
      tla::GetTile(dst_full, SaraZeroTileCoord(),
                   tla::MakeShape(tailM, tailN));

  CopyL0CToGmTla<L0CToGmArchTag, decltype(src), decltype(dst),
                 ScaleGranularity::NO_QUANT, enRelu>
      tileCopier;
  // unitFlag (default 0 = a standalone fixpipe) pairs with the Mmad unitFlag to
  // form the hardware mma->fixpipe pipeline; CopyL0CToGmTla already plumbs it
  // through to FixpipeParams.
  tileCopier(dst, src, unitFlag);
}

template <typename T, uint32_t srcN, uint32_t srcM = 1>
CATLASS_DEVICE void
copy_ub_to_gm(GlobalTensor<T> dstTensor, LocalTensor<T> srcTensor,
              uint32_t realdstN = 1, uint32_t maskShapeM = srcM,
              uint32_t maskShapeN = srcN) {
  // MTE3 (UB -> GM) copy semantics (dav-c220 / dav-c310):
  //  * per burst the UB source advances ceil(blockLen / 32) + srcStride
  //    whole 32B blocks - the "narrow UB rows sit in 32B slots" convention
  //    (MTE-filled buffers and the packed-mask helpers write rows on 32B
  //    boundaries);
  //  * the GM-side stride is byte granular - destination addresses need no
  //    alignment;
  //  * blockLen is a 16-bit field (max 65535), blockCount a 12-bit field
  //    (max 4095).
  // A compact sub-32B-pitch multi-row source (e.g. a V-pipe (M, 1) fp32
  // keepdim reduce result, issue #1682) breaks that slot stepping; when
  // both sides are packed the copy is one contiguous slab, emitted as a
  // single flat burst.
  // bisheng's cross-pipe dependency sync only covers straight-line code: a
  // GM scalar store beside a DataCopyPad (notably in a sibling branch) or a
  // runtime branch around the call makes it miscompile and deadlock the MTE3
  // queue. So the DataCopyPad below stays straight-line and unconditional,
  // and what the engine cannot express aborts explicitly instead of
  // silently corrupting.
  constexpr uint32_t kBlockBytes = 32;
  const uint32_t blockLen = EleNumToBytes<T>(maskShapeN);
  const uint32_t srcPitch = EleNumToBytes<T>(srcN);
  const uint32_t dstPitch = EleNumToBytes<T>(realdstN);
  if (blockLen == 0 || maskShapeM == 0) {
    return;
  }

  const bool packed = srcN == maskShapeN && realdstN == maskShapeN;
  const uint64_t total = static_cast<uint64_t>(maskShapeM) * blockLen;
  const bool flat = packed && total <= 65535;
  // A srcPitch >= 32B that is not a 32B multiple (e.g. a compact (M, 10)
  // fp32 source, 40B rows) can be read by neither DMA form: no srcStride
  // makes the multi-burst step such a pitch, and per-row single bursts
  // would need 32B-aligned sources (device: MTE ADDR_MISALIGN); a scalar
  // fallback is barred by the bisheng constraint above. Only the
  // single-burst forms (one row, or both sides packed) are correct - abort
  // the rest via trap(), since ASCENDC_ASSERT compiles to nothing in a
  // real device build.
  if constexpr (srcPitch % kBlockBytes != 0 && srcPitch >= kBlockBytes) {
    if (!(maskShapeM == 1 || flat)) {
      trap();
    }
  }
  // Flat form (both sides packed): one burst covers the whole slab.
  // Everything else keeps the classic multi-burst.
  uint32_t blockCount = maskShapeM;
  uint32_t burstLen = blockLen;
  uint32_t srcStride = (srcPitch - blockLen) / kBlockBytes;
  uint32_t dstStride = dstPitch - blockLen;
  if (flat) {
    blockCount = 1;
    burstLen = static_cast<uint32_t>(total);
    srcStride = 0;
    dstStride = 0;
  }
  AscendC::DataCopyExtParams dataCopyParams(blockCount, burstLen, srcStride,
                                            dstStride, 0);
  AscendC::DataCopyPad(dstTensor, srcTensor, dataCopyParams);
}

template <typename T1, typename T2, uint32_t len>
CATLASS_DEVICE void copy_ub_to_ub(LocalTensor<T1> dstTensor,
                                  LocalTensor<T2> srcTensor) {
  if constexpr (std::is_same_v<T1, T2>) {
    AscendC::DataCopy(dstTensor, srcTensor, len);
  } else {
    if constexpr ((std::is_same_v<T1, float> && std::is_same_v<T2, half>) ||
                  (std::is_same_v<T1, float> &&
                   std::is_same_v<T2, bfloat16_t>) ||
                  (std::is_same_v<T1, float> && std::is_same_v<T2, int16_t>) ||
                  (std::is_same_v<T1, half> && std::is_same_v<T2, int8_t>) ||
                  (std::is_same_v<T1, int16_t> &&
                   std::is_same_v<T2, int32_t>)) {
      AscendC::Cast(dstTensor, srcTensor, AscendC::RoundMode::CAST_NONE, len);
    } else {
      AscendC::Cast(dstTensor, srcTensor, AscendC::RoundMode::CAST_RINT, len);
    }
  }
}

template <typename T1, typename T2, uint32_t len>
CATLASS_DEVICE void
copy_ub_to_ub(LocalTensor<T1> dstTensor, LocalTensor<T2> srcTensor,
              uint32_t src_rows, uint32_t src_cols, uint32_t src_stride,
              uint32_t dst_rows, uint32_t dst_cols, uint32_t dst_stride) {
  if (src_cols == src_stride && dst_cols == dst_stride) {
    copy_ub_to_ub<T1, T2, len>(dstTensor, srcTensor);
  } else {
    for (uint32_t i = 0; i < src_rows; i++) {
      if constexpr (std::is_same_v<T1, T2>) {
        AscendC::DataCopy(dstTensor[i * dst_stride], srcTensor[i * src_stride],
                          src_cols);
      } else {
        if constexpr ((std::is_same_v<T1, float> && std::is_same_v<T2, half>) ||
                      (std::is_same_v<T1, float> &&
                       std::is_same_v<T2, bfloat16_t>) ||
                      (std::is_same_v<T1, float> &&
                       std::is_same_v<T2, int16_t>) ||
                      (std::is_same_v<T1, half> &&
                       std::is_same_v<T2, int8_t>) ||
                      (std::is_same_v<T1, int16_t> &&
                       std::is_same_v<T2, int32_t>)) {
          AscendC::Cast(dstTensor[i * dst_stride], srcTensor[i * src_stride],
                        AscendC::RoundMode::CAST_NONE, src_cols);
        } else {
          AscendC::Cast(dstTensor[i * dst_stride], srcTensor[i * src_stride],
                        AscendC::RoundMode::CAST_RINT, src_cols);
        }
      }
    }
  }
}

#pragma begin_pipe(V)
template <typename T, reduce2d_v2::Reduce2DKind Kind, bool Clear, uint32_t M,
          uint32_t N, int32_t Dim, uint32_t PhysicalRow, bool AllowRepeatZero>
CATLASS_DEVICE void reduce_2d(LocalTensor<T> const &dstTensor,
                              LocalTensor<T> const &srcTensor,
                              LocalTensor<T> const &sharedTmpBuffer) {
  static_assert(std::is_same_v<T, float> && Dim == -1,
                "Reduce2D v2 only supports fp32 row reduction");
  reduce2d_v2::Reduce2D<T, Kind, Clear, M, N, PhysicalRow, AllowRepeatZero>(
      dstTensor, srcTensor, sharedTmpBuffer);
}
#pragma end_pipe

template <typename T, int32_t dim, int32_t axis, bool isReuseSource = false>
CATLASS_DEVICE void
Broadcast(const LocalTensor<T> &dst, const LocalTensor<T> &src,
          LocalTensor<uint8_t> sharedTmpBuffer, const uint32_t dstShape[dim],
          const uint32_t srcShape[dim]) {
  AscendC::Broadcast<T, dim, axis, isReuseSource>(dst, src, dstShape, srcShape,
                                                  sharedTmpBuffer);
}

} // namespace tl::ascend
