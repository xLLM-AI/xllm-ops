/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include <cstdint>

// A5 (Ascend950 / DAV_3510) target: select catlass arch35 templates.
#ifndef CATLASS_ARCH
#define CATLASS_ARCH 3510
#endif

#include "kernel_operator.h"
#include "fused_matmul_add_rms_norm_bias_common.h"

#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "fmarb_mmad.hpp"

// Split the tile rows across the two paired AIV subblocks at a 16-row aligned
// boundary so each Fixpipe write starts on an L0C fractal row. Small tiles
// (valid_rows <= 16) cannot be split on a fractal boundary and go entirely to
// subblock 0.
CATLASS_DEVICE int32_t FmarbSplitRows(int32_t valid_rows) {
  if (valid_rows <= 16) {
    return valid_rows;
  }
  int32_t half = ((valid_rows + 1) / 2 + 15) / 16 * 16;
  return half > valid_rows ? valid_rows : half;
}

namespace Catlass {
namespace Gemm {
namespace Tile {

// Fixpipe L0C -> AIV UB with F322BF16 quant, split by rows across the two
// paired subblocks with two NO_SPLIT Fixpipe calls (dual-dst SPLIT_M only
// supports NoQuant fp32). Each subblock receives its own bf16 tile at the same
// UB offset; subblock 1 starts at row FmarbSplitRows(valid_rows).
// Only used by the 1:2 tight-coupled path; 1:1 loose-coupled mode rejects
// FIX_L0C_TO_UB and relays the tile through GM instead (FmarbCopyL0CToGmTla).
template <class TensorC>
struct FmarbCopyL0CToUBTla {
  using ElementDst = bfloat16_t;
  using ElementSrc = float;

  template <class TensorDst, class TensorSrc>
  CATLASS_DEVICE void operator()(TensorDst const& dstTensor,
                                 TensorSrc const& srcTensor,
                                 uint8_t unitFlag = 0) {
    const uint32_t m = static_cast<uint32_t>(tla::get<0>(dstTensor.originShape()));
    const uint32_t n = static_cast<uint32_t>(tla::get<1>(dstTensor.originShape()));
    const uint32_t srcStride =
        static_cast<uint32_t>(tla::get<1, 1>(srcTensor.stride()) /
                              tla::get<0, 0>(srcTensor.stride()));
    const uint32_t dstStride =
        static_cast<uint32_t>(tla::get<0>(dstTensor.stride()));

    AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> intriParams;
    intriParams.nSize = ((n + 15) / 16) * 16;
    intriParams.srcStride = srcStride;
    intriParams.dstStride = dstStride;
    intriParams.quantPre = QuantMode_t::F322BF16;
    intriParams.reluEn = false;
    intriParams.unitFlag = unitFlag;
    intriParams.dualDstCtl = 0;
    intriParams.subBlockId = 0;
    auto dstOffset0 = dstTensor.layout()(dstTensor.coord());
    auto srcOffset0 = srcTensor.layout()(srcTensor.coord());
    const uint32_t splitRows =
        static_cast<uint32_t>(FmarbSplitRows(static_cast<int32_t>(m)));
    intriParams.mSize = splitRows;
    AscendC::Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR_UB>(
        dstTensor.data()[dstOffset0], srcTensor.data()[srcOffset0], intriParams);
    if (m > splitRows) {
      intriParams.subBlockId = 1;
      intriParams.mSize = m - splitRows;
      // Each subblock's UB tile starts at row 0 of its own buffer, so dstOffset
      // stays the same; only the L0C source advances by splitRows rows.
      auto srcOffset1 = srcOffset0 +
          splitRows * static_cast<uint32_t>(tla::get<0, 0>(srcTensor.stride()));
      AscendC::Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR_UB>(
          dstTensor.data()[dstOffset0], srcTensor.data()[srcOffset1], intriParams);
    }
  }
};

// Fixpipe L0C -> GM row-major bf16 (F322BF16) for the CV 1:1 decode path.
// nSize stays at the exact valid column count so a tile never writes past its
// columns into the neighbouring tile's slice of the shared GM buffer.
template <class TensorC>
struct FmarbCopyL0CToGmTla {
  using ElementDst = bfloat16_t;
  using ElementSrc = float;

  template <class TensorDst, class TensorSrc>
  CATLASS_DEVICE void operator()(TensorDst const& dstTensor,
                                 TensorSrc const& srcTensor,
                                 uint8_t unitFlag = 0) {
    const uint32_t m = static_cast<uint32_t>(tla::get<0>(dstTensor.originShape()));
    const uint32_t n = static_cast<uint32_t>(tla::get<1>(dstTensor.originShape()));
    const uint32_t srcStride =
        static_cast<uint32_t>(tla::get<1, 1>(srcTensor.stride()) /
                              tla::get<0, 0>(srcTensor.stride()));
    const uint32_t dstStride =
        static_cast<uint32_t>(tla::get<0>(dstTensor.stride()));

    AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> intriParams;
    intriParams.nSize = static_cast<uint16_t>(n);
    intriParams.mSize = static_cast<uint16_t>(m);
    intriParams.srcStride = static_cast<uint16_t>(srcStride);
    intriParams.dstStride = dstStride;
    intriParams.quantPre = QuantMode_t::F322BF16;
    intriParams.reluEn = false;
    intriParams.unitFlag = unitFlag;
    intriParams.params.ndNum = 1;
    intriParams.params.srcNdStride = 1;
    intriParams.params.dstNdStride = 1;
    auto dstOffset = dstTensor.layout()(dstTensor.coord());
    auto srcOffset = srcTensor.layout()(srcTensor.coord());
    AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
        dstTensor.data()[dstOffset], srcTensor.data()[srcOffset], intriParams);
  }
};

template <
    class ArchTag, class ElementA_, class LayoutTagA, class ElementB_,
    class LayoutTagB, class ElementC_, class LayoutTagC, class ElementBias = void,
    int32_t SubBlocks = 2>
struct FmarbTileCopyTlaToUB
    : public PackedTileCopyTla<ArchTag, ElementA_, LayoutTagA, ElementB_,
                               LayoutTagB, ElementC_, LayoutTagC, ElementBias> {
  template <class TensorC>
  using CopyL0CToDst = std::conditional_t<
      SubBlocks == 1, FmarbCopyL0CToGmTla<TensorC>,
      FmarbCopyL0CToUBTla<TensorC>>;
};

}  // namespace Tile
}  // namespace Gemm
}  // namespace Catlass

namespace {

struct FmarbLaunchParams {
  GM_ADDR x;
  GM_ADDR weight;
  GM_ADDR residual;
  GM_ADDR gamma;
  GM_ADDR beta;
  GM_ADDR y;
  GM_ADDR rstd;
  GM_ADDR xOut;
  GM_ADDR workspace;
  int32_t rows;
  int32_t hiddenSize;
  int32_t columns;
  float epsilon;
  int32_t hasBeta;
};

constexpr AscendC::MicroAPI::CastTrait kBf16ToF32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr AscendC::MicroAPI::CastTrait kF32ToBf16Rint = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// Pass1 streamed tile VF: for each row of a Cube output tile,
//   x = fp32(proj_bf16) + fp32(residual)   (proj already rounded by Fixpipe)
//   x_out = bf16(x)                        (CAST_RINT)
//   partial[row] = sum(x^2) over this tile's columns (fp32)
// residual and xout are separate buffers; xout is double-buffered by the
// caller and the full residual tile stays in UB for pass2.
__simd_vf__ void TileAddSumSqVF(__ubuf__ bfloat16_t* proj,
                                __ubuf__ bfloat16_t* residual,
                                __ubuf__ bfloat16_t* xout,
                                __ubuf__ float* partials, uint32_t rows,
                                uint32_t cols, uint32_t projRowStride,
                                uint32_t rowStride) {
  using namespace AscendC::MicroAPI;
  MaskReg maskOne = CreateMask<float, MaskPattern::VL1>();
  for (uint32_t r = 0; r < rows; ++r) {
    RegTensor<float> acc;
    Duplicate(acc, 0.0f);
    uint32_t remain = cols;
    for (uint32_t off = 0; off < cols; off += 64) {
      MaskReg preg = UpdateMask<float>(remain);
      RegTensor<bfloat16_t> pReg, rReg, xoReg;
      RegTensor<float> p, rv, x, sq, chunkSum;
      DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(pReg, proj +
                                                               r * projRowStride +
                                                               off);
      Cast<float, bfloat16_t, kBf16ToF32>(p, pReg, preg);
      DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rReg, residual +
                                                               r * rowStride +
                                                               off);
      Cast<float, bfloat16_t, kBf16ToF32>(rv, rReg, preg);
      Add(x, p, rv, preg);
      Cast<bfloat16_t, float, kF32ToBf16Rint>(xoReg, x, preg);
      DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(xout + r * rowStride + off,
                                                     xoReg, preg);
      Mul(sq, x, x, preg);
      Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(chunkSum,
                                                                     sq, preg);
      Add(acc, acc, chunkSum, maskOne);
    }
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(partials + r, acc,
                                                       maskOne);
  }
}

// Pass2a VF: reduce the transposed per-column-tile partial sums
// (partials[ct * partRowStride + row]) into rstd for every row of this tile,
// stored packed in UB (one float per row).
__simd_vf__ void Pass2RstdVF(__ubuf__ float* partials,
                             __ubuf__ float* rstdPack, uint32_t rows,
                             uint32_t partialCount, uint32_t partRowStride,
                             float avgFactor, float epsilon) {
  using namespace AscendC::MicroAPI;
  RegTensor<float> one;
  Duplicate(one, 1.0f);
  for (uint32_t rb = 0; rb < rows; rb += 64) {
    uint32_t n = rows - rb < 64 ? rows - rb : 64;
    MaskReg rmask = UpdateMask<float>(n);
    RegTensor<float> acc;
    Duplicate(acc, 0.0f);
    for (uint32_t ct = 0; ct < partialCount; ++ct) {
      RegTensor<float> pv;
      LoadAlign<float, LoadDist::DIST_NORM>(
          pv, partials + ct * partRowStride + rb);
      Add(acc, acc, pv, rmask);
    }
    Muls<float, float, MaskMergeMode::ZEROING>(acc, acc, avgFactor, rmask);
    Adds<float, float, MaskMergeMode::ZEROING>(acc, acc, epsilon, rmask);
    Sqrt(acc, acc, rmask);
    Div(acc, one, acc, rmask);
    DataCopy<float, StoreDist::DIST_NORM>(rstdPack + rb, acc, rmask);
  }
}

// Pass2b tile VF: write y = bf16(x * rstd * gamma [+ beta]) where
// x = fp32(proj_bf16) + fp32(residual) is recomputed from the UB-resident
// proj and residual tiles and rstd comes from the packed rstd buffer.
template <bool HAS_BETA>
__simd_vf__ void Pass2TileVF(__ubuf__ float* rstdPack,
                             __ubuf__ bfloat16_t* proj,
                             __ubuf__ bfloat16_t* residual,
                             __ubuf__ bfloat16_t* gammaSlice,
                             __ubuf__ bfloat16_t* betaSlice,
                             __ubuf__ bfloat16_t* yout, uint32_t rows,
                             uint32_t cols, uint32_t projRowStride,
                             uint32_t resRowStride, uint32_t yRowStride) {
  using namespace AscendC::MicroAPI;
  for (uint32_t r = 0; r < rows; ++r) {
    RegTensor<float> rstdVec;
    DataCopy<float, LoadDist::DIST_BRC_B32>(rstdVec, rstdPack + r);
    uint32_t remain = cols;
    for (uint32_t off = 0; off < cols; off += 64) {
      MaskReg preg = UpdateMask<float>(remain);
      RegTensor<bfloat16_t> pReg, rReg, gReg, yReg;
      RegTensor<float> p, rv, x, t, g;
      DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(pReg, proj +
                                                               r * projRowStride +
                                                               off);
      Cast<float, bfloat16_t, kBf16ToF32>(p, pReg, preg);
      DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rReg, residual +
                                                               r * resRowStride +
                                                               off);
      Cast<float, bfloat16_t, kBf16ToF32>(rv, rReg, preg);
      Add(x, p, rv, preg);
      Mul(t, x, rstdVec, preg);
      DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(gReg, gammaSlice + off);
      Cast<float, bfloat16_t, kBf16ToF32>(g, gReg, preg);
      Mul(t, t, g, preg);
      if constexpr (HAS_BETA) {
        RegTensor<bfloat16_t> bReg;
        RegTensor<float> b;
        DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(bReg, betaSlice + off);
        Cast<float, bfloat16_t, kBf16ToF32>(b, bReg, preg);
        Add(t, t, b, preg);
      }
      Cast<bfloat16_t, float, kF32ToBf16Rint>(yReg, t, preg);
      DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(yout + r * yRowStride +
                                                         off,
                                                     yReg, preg);
    }
  }
}

// UB byte layout (A5: 248KB = 253952B):
//   gamma slice   [0,       512)    256 bf16 for this core's column tile
//   beta slice    [512,     1024)   256 bf16 (optional)
//   rstd          [1024,    2048)   active rows * fp32, packed (single tile)
//   partials      [2048,    18688)  column_tiles (<=32) x 128 fp32 + slack
//   residual tile [18688,   84224)  128 rows * 256 bf16, full pass1 tile kept
//                                   for pass2 x recompute
//   out stages    [84224,  116992)  2 x (32 rows * 256 bf16), shared by
//                                   pass1 x_out and pass2 y (sequential)
//   pass1 partial [116992, 119040)  2 x (32 rows * 8 fp32)
//   proj stage0   [119040, 184576)  128 rows * 256 bf16, Fixpipe target
//   proj stage1   [184576, 250112)  second Fixpipe stage: AIC can produce the
//                                   next tile while AIV consumes this one
constexpr uint32_t kUbGammaSlice = 0;
constexpr uint32_t kUbBetaSlice = 512;
constexpr uint32_t kUbRstd = 1024;
constexpr uint32_t kUbRstdStageBytes = 1024;  // 256 fp32 (<=128 active rows)
constexpr uint32_t kUbPart = kUbRstd + kUbRstdStageBytes;
constexpr uint32_t kUbHalfRows = fmarb::kTileM / 2;
constexpr uint32_t kUbPartBytes = (fmarb::kBlocks * kUbHalfRows + 64) * sizeof(float);
constexpr uint32_t kUbRes =
    (kUbPart + kUbPartBytes + 511) / 512 * 512;
constexpr uint32_t kUbResBytes = kUbHalfRows * 256 * sizeof(bfloat16_t);
constexpr uint32_t kUbOut = (kUbRes + kUbResBytes + 511) / 512 * 512;
constexpr uint32_t kUbOutStageBytes = 32 * 256 * sizeof(bfloat16_t);
constexpr uint32_t kUbP1Part = kUbOut + 2 * kUbOutStageBytes;
constexpr uint32_t kUbP1PartStageBytes = 32 * 8 * sizeof(float);
constexpr uint32_t kUbProj =
    (kUbP1Part + 2 * kUbP1PartStageBytes + 511) / 512 * 512;
constexpr uint32_t kUbProjStageBytes = kUbHalfRows * 256 * sizeof(bfloat16_t);
constexpr uint32_t kUbTotalBytes = kUbProj + 2 * kUbProjStageBytes;
static_assert(kUbTotalBytes <= 248 * 1024, "UB layout exceeds 248KB");

// CrossCore CV pipeline:
//   - Cube runs waves of row tiles. Each 256xN fp32 accumulator is written
//     straight from L0C into both paired AIV subblocks' UB at the proj stage
//     buffer with Fixpipe F322BF16 (two NO_SPLIT calls split at a 16-row
//     boundary), so proj never touches GM and is already bf16-rounded like a
//     standalone MatMulV3 output.
//   - Handshake (mode 4 intra-block) per proj stage s (0/1): AIV posts one
//     initial credit on flag 6+s and releases it once pass2 has consumed the
//     UB proj tile; AIC waits both subblock credits (6+s / 22+s) before FIX
//     and signals ready (8+s / 24+s) after FIX.
//   - AIV pass1 consumes each tile as soon as the Cube produces it: computes
//     x_out (bf16) and per-row partial sums (fp32) into GM; residual stays in
//     UB for pass2.
//   - At the end of a wave, an AIV-only barrier makes every partial sum of the
//     wave's rows visible; AIV pass2 then reduces partials to rstd and writes
//     y from the UB-resident proj+residual tiles, so residual/proj are never
//     read a second time from GM.
// Host tiling guarantees column_tiles <= kBlocks, hence each AIV owns at most
// one tile per wave and its UB tiles are never overwritten mid-wave.
template <int32_t TileM, int32_t TileN, int32_t TileK, uint32_t L1AStages,
          int32_t L0K = 64, uint32_t L1BStages = L1AStages,
          int32_t SubBlocks = 2>
class FusedMatmulAddRmsNormBiasCv final {
 public:
  using ArchTag = Catlass::Arch::Ascend950;

  template <int32_t Core = g_coreType>
  CATLASS_DEVICE void operator()(const FmarbLaunchParams& launch) {
    if constexpr (Core == AscendC::AIC) {
      cube(launch);
    }
    if constexpr (Core == AscendC::AIV) {
      vector(launch);
    }
  }

 private:
  static constexpr uint16_t kFlagCredit = 6;  // + stage: AIV -> AIC proj free
  static constexpr uint16_t kFlagReady = 8;   // + stage: AIC -> AIV proj ready
  static constexpr uint16_t kFlagSub1 = 16;   // AIC addresses subblock 1
  // In 1:1 loose-coupled mode the ready/credit flags share the wait_flag_dev
  // id space with the AIV-only wave barrier, so keep the barrier off 8/9.
  static constexpr uint16_t kWaveBarrierFlag = (SubBlocks == 1) ? 10 : 8;

  CATLASS_DEVICE static uint16_t CreditFlag(int32_t stage) {
    return static_cast<uint16_t>(kFlagCredit + stage);
  }
  CATLASS_DEVICE static uint16_t ReadyFlag(int32_t stage) {
    return static_cast<uint16_t>(kFlagReady + stage);
  }

  // CV sync: 1:2 is tight-coupled (mode 0x4 intra-block flags), 1:1 is
  // loose-coupled on arch35 and must use mode 0x2 (ffts_cross_core_sync).
  template <pipe_t Pipe>
  CATLASS_DEVICE static void CvSetFlag(uint16_t flag) {
    if constexpr (SubBlocks == 1) {
      AscendC::CrossCoreSetFlag<0x2, Pipe>(flag);
    } else {
      AscendC::CrossCoreSetFlag<0x4, Pipe>(flag);
    }
  }
  template <pipe_t Pipe>
  CATLASS_DEVICE static void CvWaitFlag(uint16_t flag) {
    if constexpr (SubBlocks == 1) {
      AscendC::CrossCoreWaitFlag<0x2, Pipe>(flag);
    } else {
      AscendC::CrossCoreWaitFlag<0x4, Pipe>(flag);
    }
  }

  // User workspace layout: [partials (fp32) | 512B pad] [proj (bf16, 1:1 only)].
  // Mirrors the host tiling computation.
  CATLASS_DEVICE static int64_t ProjOffsetBytes(const FmarbLaunchParams& p) {
    const int64_t row_tiles =
        (static_cast<int64_t>(p.rows) + TileM - 1) / TileM;
    const int32_t column_tiles = (p.columns + TileN - 1) / TileN;
    const int64_t halfRows = TileM / SubBlocks;
    const int64_t halfStrideRaw = p.rows < halfRows ? p.rows : halfRows;
    const int64_t halfStride =
        (halfStrideRaw + fmarb::kPartialRowAlign - 1) /
        fmarb::kPartialRowAlign * fmarb::kPartialRowAlign;
    const int64_t partialBytes =
        row_tiles * SubBlocks * column_tiles * halfStride *
        static_cast<int64_t>(sizeof(float));
    return (partialBytes + 511) / 512 * 512;
  }

  using A5GemmBlock = Catlass::Gemm::Block::BlockMmadTla<
      Catlass::Gemm::MmadPingpongTlaMulti<Catlass::Arch::Ascend950,
                                          true,
                                          false,
                                          1,
                                          false,
                                          L1AStages,
                                          L1BStages,
                                          2,
                                          2>,
      tla::Shape<tla::Int<TileM>, tla::Int<TileN>, tla::Int<TileK>>,
      tla::Shape<tla::Int<TileM>, tla::Int<TileN>, tla::Int<L0K>>,
      bfloat16_t,
      bfloat16_t,
      float,
      void,
      Catlass::Gemm::Tile::FmarbTileCopyTlaToUB<
          Catlass::Arch::Ascend950,
          bfloat16_t,
          Catlass::layout::RowMajor,
          bfloat16_t,
          Catlass::layout::ColumnMajor,
          bfloat16_t,
          Catlass::layout::RowMajor,
          void,
          SubBlocks>>;

  CATLASS_DEVICE static int32_t RowsPerWave(int32_t column_tiles) {
    const int32_t rows_per_wave = fmarb::kBlocks / column_tiles;
    return rows_per_wave < 1 ? 1 : rows_per_wave;
  }

  // One arch35 (Ascend950) cube GEMM tile:
  //   proj[valid_rows, valid_cols] (bf16, UB via Fixpipe)
  //     = A[row:row+valid_rows, hidden] (bf16, RowMajor)
  //     @ B[hidden, col:col+valid_cols] (bf16, ColumnMajor == w^T).
  // The block is created once per core so its L1/L0/L0C double-buffer state and
  // event credits carry across task boundaries instead of draining each tile.
  template <class TensorA, class TensorB, class TensorC>
  CATLASS_DEVICE void gemm_a5(A5GemmBlock& block, TensorA& tA, TensorB& tB,
                              TensorC& tC, int32_t row, int32_t col,
                              int32_t valid_rows, int32_t valid_cols,
                              int32_t hidden) {
    Catlass::GemmCoord shape{static_cast<Catlass::GemmCoord::Index>(valid_rows),
                             static_cast<Catlass::GemmCoord::Index>(valid_cols),
                             static_cast<Catlass::GemmCoord::Index>(hidden)};
    auto bA = GetTile(tA, tla::MakeCoord(row, 0),
                      tla::MakeShape(shape.m(), shape.k()));
    auto bB = GetTile(tB, tla::MakeCoord(0, col),
                      tla::MakeShape(shape.k(), shape.n()));
    block(bA, bB, tC, shape);
  }

  CATLASS_DEVICE void cube(const FmarbLaunchParams& p) {
    A5GemmBlock block(resource_);
    block.preSetFlags();
    AscendC::GlobalTensor<bfloat16_t> x, w;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.x));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.weight));
    const int32_t core = AscendC::GetBlockIdx();
    const int32_t core_count = AscendC::GetBlockNum();
    const int64_t row_tiles =
        (static_cast<int64_t>(p.rows) + TileM - 1) / TileM;
    const int32_t column_tiles = (p.columns + TileN - 1) / TileN;
    const int32_t rows_per_wave = RowsPerWave(column_tiles);
    auto layoutA = tla::MakeLayout<bfloat16_t, Catlass::layout::RowMajor>(
        p.rows, p.hiddenSize);
    auto layoutB = tla::MakeLayout<bfloat16_t, Catlass::layout::ColumnMajor>(
        p.hiddenSize, p.columns);
    auto tA = tla::MakeTensor(x[0], layoutA, Catlass::Arch::PositionGM{});
    auto tB = tla::MakeTensor(w[0], layoutB, Catlass::Arch::PositionGM{});
    // CV 1:1 (loose-coupled) cannot Fixpipe L0C -> UB on arch35, so the bf16
    // projection goes L0C -> GM workspace and the paired AIV loads it back.
    AscendC::GlobalTensor<bfloat16_t> projGm;
    if constexpr (SubBlocks == 1) {
      projGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
          p.workspace + ProjOffsetBytes(p)));
    }
    int32_t task_idx = 0;
    for (int64_t row_tile_base = 0; row_tile_base < row_tiles;
         row_tile_base += rows_per_wave) {
      const int64_t wave_row_tiles =
          (row_tiles - row_tile_base < rows_per_wave
               ? row_tiles - row_tile_base
               : rows_per_wave);
      const int64_t wave_tasks = wave_row_tiles * column_tiles;
      for (int64_t t = core; t < wave_tasks; t += core_count) {
        const int64_t row_tile = row_tile_base + t / column_tiles;
        const int32_t col_tile = static_cast<int32_t>(t % column_tiles);
        const int32_t row = static_cast<int32_t>(row_tile * TileM);
        const int32_t column = col_tile * TileN;
        const int32_t valid_rows =
            (p.rows - row < TileM ? p.rows - row : TileM);
        const int32_t valid_cols =
            (p.columns - column < TileN ? p.columns - column : TileN);
        const int32_t stage = task_idx & 1;
        if constexpr (SubBlocks == 1) {
          CvWaitFlag<PIPE_FIX>(CreditFlag(stage));
          auto layoutGm = tla::MakeLayout(
              tla::MakeShape(valid_rows, valid_cols),
              tla::MakeStride(static_cast<int64_t>(p.columns),
                              tla::Int<1>{}));
          auto tC = tla::MakeTensor(
              projGm[static_cast<int64_t>(row) * p.columns + column],
              layoutGm, Catlass::Arch::PositionGM{});
          gemm_a5(block, tA, tB, tC, row, column, valid_rows, valid_cols,
                  p.hiddenSize);
          CvSetFlag<PIPE_FIX>(ReadyFlag(stage));
        } else {
          // UB target of the paired AIVs' proj tile (same byte offset in both
          // subblocks; Fixpipe splits the rows across them).
          AscendC::LocalTensor<bfloat16_t> ubProj(
              AscendC::TPosition::VECCALC,
              kUbProj + static_cast<uint32_t>(stage) * kUbProjStageBytes,
              static_cast<uint32_t>(TileM / SubBlocks * TileN));
          CvWaitFlag<PIPE_FIX>(CreditFlag(stage));
          CvWaitFlag<PIPE_FIX>(CreditFlag(stage) + kFlagSub1);
          auto layoutUb = tla::MakeLayout(
              tla::MakeShape(valid_rows, valid_cols),
              tla::MakeStride(tla::Int<TileN>{}, tla::Int<1>{}));
          auto tC = tla::MakeTensor(ubProj, layoutUb, Catlass::Arch::PositionUB{});
          gemm_a5(block, tA, tB, tC, row, column, valid_rows, valid_cols,
                  p.hiddenSize);
          CvSetFlag<PIPE_FIX>(ReadyFlag(stage));
          CvSetFlag<PIPE_FIX>(ReadyFlag(stage) + kFlagSub1);
        }
        ++task_idx;
      }
    }
    block.finalWaitFlags();
    // Drain the initial per-stage credits so intra-block flags stay balanced.
    CvWaitFlag<PIPE_FIX>(CreditFlag(0));
    CvWaitFlag<PIPE_FIX>(CreditFlag(1));
    if constexpr (SubBlocks == 2) {
      CvWaitFlag<PIPE_FIX>(CreditFlag(0) + kFlagSub1);
      CvWaitFlag<PIPE_FIX>(CreditFlag(1) + kFlagSub1);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
  }

  struct PipeSync {
    bool mte3VPending[2];
    bool resV2Mte2Pending;
    bool partV2Mte2Pending;
    bool rstdMte3Pending;
  };

  CATLASS_DEVICE static int32_t StageEvent(int32_t stage) {
    return stage == 0 ? EVENT_ID0 : EVENT_ID1;
  }

  CATLASS_DEVICE static void pass1Load(
      const FmarbLaunchParams& p, PipeSync& sync,
      AscendC::GlobalTensor<bfloat16_t>& resGm,
      AscendC::LocalTensor<bfloat16_t>& resBuf, int32_t row_start,
      int32_t active_rows, int32_t batch, int32_t column, int32_t valid_cols,
      uint32_t rowStride, int32_t b, int32_t stage) {
    const AscendC::DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0,
                                                        bfloat16_t(0)};
    const int32_t active =
        (active_rows - b * batch < batch ? active_rows - b * batch : batch);
    const int32_t ev = StageEvent(stage);
    if (sync.resV2Mte2Pending) {
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
      sync.resV2Mte2Pending = false;
    }
    const int64_t gmOff =
        static_cast<int64_t>(row_start + b * batch) * p.columns + column;
    const AscendC::DataCopyExtParams inParams{
        static_cast<uint16_t>(active),
        static_cast<uint32_t>(valid_cols * sizeof(bfloat16_t)),
        static_cast<uint32_t>((p.columns - valid_cols) * sizeof(bfloat16_t)),
        0, 0};
    AscendC::LocalTensor<bfloat16_t> dst =
        resBuf[static_cast<uint32_t>(b * batch) * rowStride];
    AscendC::DataCopyPad(dst, resGm[gmOff], inParams, pad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
  }

  // Pass1 for one AIV half-tile: processes 32-row batches with a 2-stage
  // MTE2/VF/MTE3 pipeline. proj is already resident in UB (Fixpipe bf16), so
  // only residual is loaded from GM into its dedicated slice; x_out goes to a
  // double-buffered output stage and partial sums are written as one
  // contiguous block per batch into the transposed workspace
  // partial[col_tile * rowsPad + row].
  CATLASS_DEVICE void pass1_tile(
      const FmarbLaunchParams& p, PipeSync& sync,
      AscendC::GlobalTensor<bfloat16_t>& resGm,
      AscendC::GlobalTensor<bfloat16_t>& xoutGm,
      AscendC::GlobalTensor<float>& partialGm,
      AscendC::LocalTensor<bfloat16_t>& resBuf,
      AscendC::LocalTensor<bfloat16_t>* p1Out,
      AscendC::LocalTensor<float>* p1Partial,
      AscendC::LocalTensor<bfloat16_t>& projStage, int64_t partialBase,
      int32_t row_start, int32_t active_rows, int32_t column,
      int32_t valid_cols, bool firstBatchLoaded) {
    const uint32_t rowStride =
        static_cast<uint32_t>(((valid_cols + 15) / 16) * 16);
    const uint32_t projRowStride = static_cast<uint32_t>(TileN);
    const int32_t batch = fmarb::kPass1Batch;
    const int32_t num_batches = (active_rows + batch - 1) / batch;
    if (num_batches <= 0) {
      return;
    }
    if (!firstBatchLoaded) {
      pass1Load(p, sync, resGm, resBuf, row_start, active_rows, batch, column,
                valid_cols, rowStride, 0, 0);
    }
    for (int32_t b = 0; b < num_batches; ++b) {
      const int32_t stage = b & 1;
      if (b + 1 < num_batches) {
        pass1Load(p, sync, resGm, resBuf, row_start, active_rows, batch,
                  column, valid_cols, rowStride, b + 1, stage ^ 1);
      }
      const int32_t active =
          (active_rows - b * batch < batch ? active_rows - b * batch : batch);
      const int32_t ev = StageEvent(stage);
      const int64_t gmOff =
          static_cast<int64_t>(row_start + b * batch) * p.columns + column;
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
      if (sync.mte3VPending[stage]) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev);
        sync.mte3VPending[stage] = false;
      }
      __ubuf__ bfloat16_t* resPtr =
          (__ubuf__ bfloat16_t*)resBuf.GetPhyAddr() +
          static_cast<uint32_t>(b * batch) * rowStride;
      __ubuf__ bfloat16_t* projPtr =
          (__ubuf__ bfloat16_t*)projStage.GetPhyAddr() +
          static_cast<uint32_t>(b * batch) * projRowStride;
      __ubuf__ bfloat16_t* outPtr =
          (__ubuf__ bfloat16_t*)p1Out[stage].GetPhyAddr();
      TileAddSumSqVF(projPtr, resPtr, outPtr,
                     (__ubuf__ float*)p1Partial[stage].GetPhyAddr(),
                     static_cast<uint32_t>(active),
                     static_cast<uint32_t>(valid_cols), projRowStride,
                     rowStride);
      AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev);
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev);
      const AscendC::DataCopyExtParams partialOut{
          1, static_cast<uint32_t>(active * sizeof(float)), 0, 0, 0};
      AscendC::DataCopyPad(partialGm[partialBase + b * batch],
                           p1Partial[stage], partialOut);
      if (b == num_batches - 1) {
        // Signal the AIV wave barrier as soon as this core's partial sums are
        // on MTE3, before the xout copy, so xout overlaps the barrier/pass2.
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(kWaveBarrierFlag);
      }
      const AscendC::DataCopyExtParams outParams{
          static_cast<uint16_t>(active),
          static_cast<uint32_t>(valid_cols * sizeof(bfloat16_t)), 0,
          static_cast<uint32_t>((p.columns - valid_cols) * sizeof(bfloat16_t)),
          0};
      AscendC::DataCopyPad(xoutGm[gmOff], p1Out[stage], outParams);
      AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev);
      sync.mte3VPending[stage] = true;
    }
  }

  // Pass2 for one AIV half-tile: load this row block's partials from every
  // column tile in one strided copy, reduce them to rstd, then write y from
  // the UB-resident proj+residual tiles in 32-row batches.
  CATLASS_DEVICE void pass2_tile(
      const FmarbLaunchParams& p, PipeSync& sync,
      AscendC::GlobalTensor<bfloat16_t>& yGm,
      AscendC::GlobalTensor<float>& rstdGm,
      AscendC::GlobalTensor<float>& partialGm,
      AscendC::LocalTensor<bfloat16_t>& gammaLocal,
      AscendC::LocalTensor<bfloat16_t>& betaLocal,
      AscendC::LocalTensor<bfloat16_t>* p2Y,
      AscendC::LocalTensor<bfloat16_t>& resBuf,
      AscendC::LocalTensor<bfloat16_t>& projStage,
      AscendC::LocalTensor<float>& partLocal,
      AscendC::LocalTensor<float>* rstdLocal, int64_t partialBase,
      int64_t halfStride, int32_t row_start, int32_t active_rows,
      int32_t column, int32_t valid_cols, int32_t col_tile,
      int32_t column_tiles, float avgFactor) {
    const uint32_t rowStride =
        static_cast<uint32_t>(((valid_cols + 15) / 16) * 16);
    const uint32_t projRowStride = static_cast<uint32_t>(TileN);
    const int32_t batch = fmarb::kPass1Batch;
    const int32_t num_batches = (active_rows + batch - 1) / batch;
    if (num_batches <= 0) {
      return;
    }
    if (sync.partV2Mte2Pending) {
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
      sync.partV2Mte2Pending = false;
    }
    const AscendC::DataCopyPadExtParams<float> padF{false, 0, 0, 0.0f};
    const AscendC::DataCopyExtParams partIn =
        (active_rows == halfStride)
            ? AscendC::DataCopyExtParams{
                  1,
                  static_cast<uint32_t>(column_tiles * active_rows *
                                        sizeof(float)),
                  0, 0, 0}
            : AscendC::DataCopyExtParams{
                  static_cast<uint16_t>(column_tiles),
                  static_cast<uint32_t>(active_rows * sizeof(float)),
                  static_cast<uint32_t>((halfStride - active_rows) *
                                        sizeof(float)),
                  0, 0};
    AscendC::DataCopyPad(partLocal, partialGm[partialBase], partIn, padF);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

    __ubuf__ bfloat16_t* gammaPtr =
        (__ubuf__ bfloat16_t*)gammaLocal.GetPhyAddr();
    __ubuf__ bfloat16_t* betaPtr =
        (__ubuf__ bfloat16_t*)betaLocal.GetPhyAddr();
    __ubuf__ float* rstdPack = (__ubuf__ float*)rstdLocal[0].GetPhyAddr();
    __ubuf__ float* partPtr = (__ubuf__ float*)partLocal.GetPhyAddr();
    const uint32_t partRowStride =
        static_cast<uint32_t>(((active_rows + 7) / 8) * 8);
    if (sync.rstdMte3Pending) {
      AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
      sync.rstdMte3Pending = false;
    }
    Pass2RstdVF(partPtr, rstdPack, static_cast<uint32_t>(active_rows),
                static_cast<uint32_t>(column_tiles), partRowStride, avgFactor,
                p.epsilon);
    if (col_tile == 0) {
      AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
      const AscendC::DataCopyExtParams rstdOut{
          1, static_cast<uint32_t>(active_rows * sizeof(float)), 0, 0, 0};
      AscendC::DataCopyPad(rstdGm[row_start], rstdLocal[0], rstdOut);
      AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
      sync.rstdMte3Pending = true;
    }
    for (int32_t b = 0; b < num_batches; ++b) {
      const int32_t stage = b & 1;
      const int32_t active =
          (active_rows - b * batch < batch ? active_rows - b * batch : batch);
      const int32_t ev = StageEvent(stage);
      if (sync.mte3VPending[stage]) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev);
        sync.mte3VPending[stage] = false;
      }
      __ubuf__ bfloat16_t* projPtr =
          (__ubuf__ bfloat16_t*)projStage.GetPhyAddr() +
          static_cast<uint32_t>(b * batch) * projRowStride;
      __ubuf__ bfloat16_t* resPtr =
          (__ubuf__ bfloat16_t*)resBuf.GetPhyAddr() +
          static_cast<uint32_t>(b * batch) * rowStride;
      if (p.hasBeta != 0) {
        Pass2TileVF<true>(
            rstdPack + b * batch, projPtr, resPtr, gammaPtr, betaPtr,
            (__ubuf__ bfloat16_t*)p2Y[stage].GetPhyAddr(),
            static_cast<uint32_t>(active), static_cast<uint32_t>(valid_cols),
            projRowStride, rowStride, rowStride);
      } else {
        Pass2TileVF<false>(
            rstdPack + b * batch, projPtr, resPtr, gammaPtr, betaPtr,
            (__ubuf__ bfloat16_t*)p2Y[stage].GetPhyAddr(),
            static_cast<uint32_t>(active), static_cast<uint32_t>(valid_cols),
            projRowStride, rowStride, rowStride);
      }
      AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev);
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev);
      const int64_t gmOff =
          static_cast<int64_t>(row_start + b * batch) * p.columns + column;
      const AscendC::DataCopyExtParams yOut{
          static_cast<uint16_t>(active),
          static_cast<uint32_t>(valid_cols * sizeof(bfloat16_t)), 0,
          static_cast<uint32_t>((p.columns - valid_cols) * sizeof(bfloat16_t)),
          0};
      AscendC::DataCopyPad(yGm[gmOff], p2Y[stage], yOut);
      AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev);
      sync.mte3VPending[stage] = true;
    }
    // The next wave's pass1 overwrites the residual buffer on MTE2, so wait
    // for pass2's V reads before issuing those loads.
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
    sync.resV2Mte2Pending = true;
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    sync.partV2Mte2Pending = true;
  }

  CATLASS_DEVICE void vector(const FmarbLaunchParams& p) {
    // Initial credit for both proj stages: both UB tiles are free for FIX.
    // Posted before any tensor setup so the Cube never waits on AIV prologue.
    CvSetFlag<PIPE_MTE3>(CreditFlag(0));
    CvSetFlag<PIPE_MTE3>(CreditFlag(1));
    auto gammaLocal =
        resource_.ubBuf.template GetBufferByByte<bfloat16_t>(kUbGammaSlice);
    auto betaLocal =
        resource_.ubBuf.template GetBufferByByte<bfloat16_t>(kUbBetaSlice);
    AscendC::LocalTensor<float> rstdLocal[2];
    for (int32_t s = 0; s < 2; ++s) {
      rstdLocal[s] = resource_.ubBuf.template GetBufferByByte<float>(
          kUbRstd + s * kUbRstdStageBytes);
    }
    auto partLocal =
        resource_.ubBuf.template GetBufferByByte<float>(kUbPart);
    auto resLocal =
        resource_.ubBuf.template GetBufferByByte<bfloat16_t>(kUbRes);
    AscendC::LocalTensor<bfloat16_t> projLocal[2];
    AscendC::LocalTensor<bfloat16_t> outLocal[2];
    AscendC::LocalTensor<float> p1Partial[2];
    for (int32_t s = 0; s < 2; ++s) {
      projLocal[s] = resource_.ubBuf.template GetBufferByByte<bfloat16_t>(
          kUbProj + static_cast<uint32_t>(s) * kUbProjStageBytes);
      outLocal[s] = resource_.ubBuf.template GetBufferByByte<bfloat16_t>(
          kUbOut + static_cast<uint32_t>(s) * kUbOutStageBytes);
      p1Partial[s] = resource_.ubBuf.template GetBufferByByte<float>(
          kUbP1Part + static_cast<uint32_t>(s) * kUbP1PartStageBytes);
    }

    AscendC::GlobalTensor<bfloat16_t> resGm, gammaGm, betaGm;
    AscendC::GlobalTensor<bfloat16_t> yGm, xoutGm;
    AscendC::GlobalTensor<float> rstdGm, partialGm;
    partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.workspace));
    resGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.residual));
    resGm.SetL2CacheHint<AscendC::CacheRwMode::READ>(
        AscendC::CacheMode::CACHE_MODE_DISABLE);
    gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.gamma));
    betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.beta));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.y));
    xoutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.xOut));
    rstdGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.rstd));
    // CV 1:1 relay buffer (see cube()).
    AscendC::GlobalTensor<bfloat16_t> projGm;
    if constexpr (SubBlocks == 1) {
      projGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
          p.workspace + ProjOffsetBytes(p)));
    }

    const int32_t aiv = AscendC::GetBlockIdx();
    const int32_t subcore = AscendC::GetSubBlockIdx();
    const int32_t core = aiv / SubBlocks;
    const int64_t row_tiles =
        (static_cast<int64_t>(p.rows) + TileM - 1) / TileM;
    const int32_t column_tiles = (p.columns + TileN - 1) / TileN;
    const int32_t rows_per_wave = RowsPerWave(column_tiles);
    const float avgFactor = 1.0f / static_cast<float>(p.columns);
    // Transposed partial workspace: [row_tile][slot][col_tile][halfStride]
    // with halfStride covering a slot's rows, so pass2 reads all column
    // tiles of its rows as one contiguous block for full tiles.
    const int64_t halfRows = TileM / SubBlocks;
    const int64_t halfStrideRaw =
        static_cast<int64_t>(p.rows) < halfRows ? p.rows : halfRows;
    const int64_t halfStride =
        (halfStrideRaw + fmarb::kPartialRowAlign - 1) /
        fmarb::kPartialRowAlign * fmarb::kPartialRowAlign;

    // A core keeps the same column tile in every wave (t = core), so its
    // gamma/beta slice is loaded once.
    const int32_t core_col_tile = core % column_tiles;
    const int32_t core_column = core_col_tile * TileN;
    const int32_t core_valid_cols =
        (p.columns - core_column < TileN ? p.columns - core_column : TileN);
    const AscendC::DataCopyExtParams sliceIn{
        1, static_cast<uint32_t>(core_valid_cols * sizeof(bfloat16_t)), 0, 0,
        0};
    const AscendC::DataCopyPadExtParams<bfloat16_t> slicePad{false, 0, 0,
                                                             bfloat16_t(0)};
    AscendC::DataCopyPad(gammaLocal, gammaGm[core_column], sliceIn, slicePad);
    if (p.hasBeta != 0) {
      AscendC::DataCopyPad(betaLocal, betaGm[core_column], sliceIn, slicePad);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

    PipeSync sync{{false, false}, false, false, false};
    int32_t task_idx = 0;
    for (int64_t row_tile_base = 0; row_tile_base < row_tiles;
         row_tile_base += rows_per_wave) {
      const int64_t wave_row_tiles =
          (row_tiles - row_tile_base < rows_per_wave
               ? row_tiles - row_tile_base
               : rows_per_wave);
      const int64_t wave_tasks = wave_row_tiles * column_tiles;
      bool has_task = false;
      int32_t stage = 0;
      int32_t row_start = 0;
      int32_t active_rows = 0;
      int32_t column = 0;
      int32_t valid_cols = 0;
      int32_t col_tile = 0;
      int64_t partialBase = 0;
      if (core < wave_tasks) {
        const int64_t row_tile = row_tile_base + core / column_tiles;
        col_tile = static_cast<int32_t>(core % column_tiles);
        const int32_t row = static_cast<int32_t>(row_tile * TileM);
        column = col_tile * TileN;
        const int32_t valid_rows =
            (p.rows - row < TileM ? p.rows - row : TileM);
        valid_cols =
            (p.columns - column < TileN ? p.columns - column : TileN);
        has_task = true;
        stage = task_idx & 1;
        const int32_t split =
            (SubBlocks == 1) ? valid_rows : FmarbSplitRows(valid_rows);
        const int32_t half = (SubBlocks == 1 || subcore == 0) ? 0 : 1;
        const int32_t row_offset = (half == 0) ? 0 : split;
        active_rows = (half == 0) ? split : valid_rows - split;
        row_start = row + row_offset;
        partialBase = ((row_tile * SubBlocks + half) * column_tiles + col_tile) *
                      halfStride;
        // Prefetch the first residual batch while the Cube is still computing
        // this tile: residual is independent of the projection, so its load
        // latency is hidden behind the GEMM instead of sitting on the tail.
        bool firstBatchLoaded = false;
        if (active_rows > 0) {
          const uint32_t rowStride =
              static_cast<uint32_t>(((valid_cols + 15) / 16) * 16);
          pass1Load(p, sync, resGm, resLocal, row_start, active_rows,
                    fmarb::kPass1Batch, column, valid_cols, rowStride, 0, 0);
          firstBatchLoaded = true;
        }
        if constexpr (SubBlocks == 1) {
          // Wait for the AIC's L0C->GM Fixpipe on MTE2, then pull this core's
          // proj tile into the same UB stage the 1:2 Fixpipe would fill.
          CvWaitFlag<PIPE_MTE2>(ReadyFlag(stage));
          if (active_rows > 0) {
            const uint32_t alignedCols =
                static_cast<uint32_t>(((valid_cols + 15) / 16) * 16);
            const AscendC::DataCopyExtParams projIn{
                static_cast<uint16_t>(active_rows),
                static_cast<uint32_t>(valid_cols * sizeof(bfloat16_t)),
                static_cast<uint32_t>((p.columns - valid_cols) *
                                      sizeof(bfloat16_t)),
                static_cast<uint32_t>((TileN - alignedCols) / 16), 0};
            const AscendC::DataCopyPadExtParams<bfloat16_t> projPad{
                false, 0, 0, bfloat16_t(0)};
            const int64_t projOff =
                static_cast<int64_t>(row_start) * p.columns + column;
            AscendC::DataCopyPad(projLocal[stage], projGm[projOff], projIn,
                                 projPad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
          }
        } else {
          CvWaitFlag<PIPE_V>(ReadyFlag(stage));
        }
        if (active_rows > 0) {
          pass1_tile(p, sync, resGm, xoutGm, partialGm, resLocal, outLocal,
                     p1Partial, projLocal[stage], partialBase, row_start,
                     active_rows, column, valid_cols, firstBatchLoaded);
        }
      }
      // AIV-only wave barrier: pass1_tile posts flag 8 on MTE3 right after
      // its partial sums, so waiting here makes every partial of this wave
      // visible across AIV cores without waiting for xout writes or stalling
      // the Cube, which keeps producing the next wave concurrently. The xout
      // write stays in flight while we wait and load partials; pass2_tile
      // waits for its output stage (MTE3_V) before reusing it for y.
      if (has_task && active_rows > 0) {
        // pass1_tile issued the cross-core set flag.
      } else {
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(kWaveBarrierFlag);
      }
      AscendC::CrossCoreWaitFlag(kWaveBarrierFlag);

      if (has_task && active_rows > 0) {
        pass2_tile(p, sync, yGm, rstdGm, partialGm, gammaLocal, betaLocal,
                   outLocal, resLocal, projLocal[stage], partLocal, rstdLocal,
                   partialBase - static_cast<int64_t>(col_tile) * halfStride,
                   halfStride, row_start, active_rows, column, valid_cols,
                   col_tile, column_tiles, avgFactor);
      }
      // pass2 reads proj/residual from UB, so the stage can only be handed
      // back to the Cube once pass2's V pipe work has been issued. Signal on
      // MTE3, which is ordered after the pass2 V_MTE3 handoff.
      if (has_task) {
        CvSetFlag<PIPE_MTE3>(CreditFlag(stage));
        ++task_idx;
      }
    }
    for (int32_t s = 0; s < 2; ++s) {
      const int32_t ev = StageEvent(s);
      if (sync.mte3VPending[s]) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev);
        sync.mte3VPending[s] = false;
      }
    }
    if (sync.resV2Mte2Pending) {
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
      sync.resV2Mte2Pending = false;
    }
    if (sync.partV2Mte2Pending) {
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
      sync.partV2Mte2Pending = false;
    }
    if (sync.rstdMte3Pending) {
      AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
      sync.rstdMte3Pending = false;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
  }

  Catlass::Arch::Resource<ArchTag> resource_;
};
}  // namespace

extern "C" __global__ __aicore__ void fused_matmul_add_rms_norm_bias(
    GM_ADDR x, GM_ADDR weight, GM_ADDR residual, GM_ADDR gamma, GM_ADDR beta,
    GM_ADDR y, GM_ADDR rstd, GM_ADDR xOut, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(data, tiling);
    using namespace fmarb;
    // A5: GetUserWorkspace() already skips the libApi reserved area.
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    FmarbLaunchParams params{
        x, weight, residual, gamma, beta, y, rstd, xOut, userWorkspace,
        data.rows, data.hiddenSize, data.columns, data.epsilon, data.hasBeta,
    };
    if (TILING_KEY_IS(0)) {
      KERNEL_TASK_TYPE(0, KERNEL_TYPE_MIX_AIC_1_2);
      if (data.tileN == kTileN128) {
        // Small-row decode path on 1:2 for rows > kDecodeTileM.
        FusedMatmulAddRmsNormBiasCv<kDecodeTileM, kTileN128, 256, 2, 128, 6>
            kernel;
        kernel(params);
      } else {
        FusedMatmulAddRmsNormBiasCv<kTileM, kTileN, kTileK, kL1Stages> kernel;
        kernel(params);
      }
    } else if (TILING_KEY_IS(1)) {
      // Small-row decode path: one AIV per AIC (CV 1:1, 32 AIVs) is enough for
      // the tiny AddRmsNormBias workload and avoids waking the idle subblock.
      KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_1);
      FusedMatmulAddRmsNormBiasCv<kDecodeTileM, kTileN128, 256, 2, 128, 6, 1>
          kernel;
      kernel(params);
    }
}

// The generated mixed-kernel wrapper calls matmul::clearWorkspace.
#include "lib/matmul_intf.h"
