// Portions derived from TileLang Ascend (MIT), Copyright (c) Tile-AI.
// See LICENSE in this directory.
#pragma once
// clang-format off
#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
// clang-format on

#include "catlass/detail/tag_to_layout.hpp"
#include "kernel/gm_to_l1_nd_to_zn.h"
// Use the native Ascend 950 Cube data movement.
#include "catlass/gemm/tile/ascend950/copy_l0c_to_gm.hpp"
#include "catlass/gemm/tile/ascend950/copy_l1_to_l0a.hpp"
#include "catlass/gemm/tile/ascend950/copy_l1_to_l0b.hpp"
#include "catlass/layout/layout.hpp"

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
using namespace AscendC;

using L1ToL0ArchTag = Arch::Ascend950;
using L0CToGmArchTag = Arch::Ascend950;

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
  // Clear the padded zN tile only for the first copy. A spliced copy
  // targets an offset in an existing tile and must leave other rows intact.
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
  // Q/K/V have at most eight heads of 128 channels, so the source stride
  // fits in one ND-to-zN transfer.
  xllm::kernel::CopyGmToL1NdToZn(
      dstTensor, srcTensor, tailM, tailN, realSrcN, paddedRows);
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

// Output and probability tiles have whole, C0-aligned BF16 rows.
template <uint32_t rowWidth>
CATLASS_DEVICE void copy_ub_to_gm(GlobalTensor<bfloat16_t> dst,
                                  LocalTensor<bfloat16_t> src,
                                  uint32_t dstRowStride, uint32_t rows) {
  constexpr uint32_t rowBytes = rowWidth * sizeof(bfloat16_t);
  static_assert(rowBytes % Catlass::BYTE_PER_C0 == 0);
  if (rows == 0) return;
  const bool contiguous = dstRowStride == rowWidth;
  AscendC::DataCopyExtParams params(
      contiguous ? 1 : rows, contiguous ? rows * rowBytes : rowBytes, 0,
      (dstRowStride - rowWidth) * sizeof(bfloat16_t), 0);
  AscendC::DataCopyPad(dst, src, params);
}

} // namespace tl::ascend
