/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <type_traits>

#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "kernel_utils/block/block_mmad_pingpong_tla_multi.hpp"

namespace qkvrg {

// Keep consecutive cores on a small rectangle of X and weight tiles.
// A row group is also the minimum exchange unit to avoid crossing windows.
constexpr int32_t kRowGroup = 4;

CATLASS_DEVICE int64_t projection_task(int64_t index,
                                       int64_t rows,
                                       int32_t cols) {
  int64_t group = index / (cols * kRowGroup);
  int64_t start = group * kRowGroup;
  int32_t height = rows - start >= kRowGroup
                       ? kRowGroup
                       : static_cast<int32_t>(rows - start);
  int32_t offset = static_cast<int32_t>(index - start * cols);
  int32_t col = offset / height;
  if (group % 2 != 0) col = cols - 1 - col;
  return (start + offset % height) * cols + col;
}

// Both frontends share the same BF16 rounding boundary. Keep the workspace
// pitch at TileN even for a partial gate tile, as expected by both AIVs.
template <int32_t TileM, int32_t TileN, int32_t TileK, bool WeightNz>
class QkvProjectionA5 {
  using WeightLayout = std::conditional_t<WeightNz,
                                          Catlass::layout::nZ,
                                          Catlass::layout::ColumnMajor>;
  using MmPolicy = Catlass::Gemm::
      MmadPingpongTlaMulti<Catlass::Arch::Ascend950, true, false>;
  using MmTileCopy =
      Catlass::Gemm::Tile::PackedTileCopyTla<Catlass::Arch::Ascend950,
                                             bfloat16_t,
                                             Catlass::layout::RowMajor,
                                             bfloat16_t,
                                             WeightLayout,
                                             bfloat16_t,
                                             Catlass::layout::RowMajor>;
  using MmL1 = tla::Shape<tla::Int<TileM>, tla::Int<TileN>, tla::Int<TileK>>;
  using MmL0 = tla::Shape<tla::Int<TileM>, tla::Int<TileN>, tla::Int<64>>;
  using MmBlock = Catlass::Gemm::Block::BlockMmadTla<MmPolicy,
                                                     MmL1,
                                                     MmL0,
                                                     bfloat16_t,
                                                     bfloat16_t,
                                                     bfloat16_t,
                                                     void,
                                                     MmTileCopy>;
  MmBlock block;

 public:
  template <typename Params>
  CATLASS_DEVICE QkvProjectionA5(
      Catlass::Arch::Resource<Catlass::Arch::Ascend950>& resource,
      const Params& p)
      : block(resource),
        weight_cols_((p.q_heads + 2 * p.kv_heads) * kHeadDim + p.q_heads) {
    block.preSetFlags();
  }
  CATLASS_DEVICE ~QkvProjectionA5() { block.finalWaitFlags(); }

  CATLASS_DEVICE void operator()(AscendC::GlobalTensor<bfloat16_t> gmA,
                                 AscendC::GlobalTensor<bfloat16_t> gmB,
                                 AscendC::GlobalTensor<bfloat16_t> gmC,
                                 int32_t valid_rows,
                                 int32_t valid_cols,
                                 int32_t /*row*/,
                                 int32_t first_col) {
    constexpr int32_t hidden = kHiddenSize;
    auto layoutA = tla::MakeLayout<bfloat16_t, Catlass::layout::RowMajor>(
        valid_rows, hidden);
    // The logical [N, K] weight is transposed for GEMM. NZ stores each
    // K/16 slab across the full padded N, including any unused gate columns.
    // CATLASS nZ copies these slabs directly into the existing L1 layout.
    constexpr int32_t col_stride = WeightNz ? 16 : hidden;
    auto layoutB = tla::MakeLayout<bfloat16_t, WeightLayout>(
        hidden, WeightNz ? weight_cols_ : valid_cols);
    auto layoutC =
        tla::MakeLayout<bfloat16_t, Catlass::layout::RowMajor>(TileM, TileN);
    auto tA = tla::MakeTensor(gmA[0], layoutA, Catlass::Arch::PositionGM{});
    auto tB = tla::MakeTensor(gmB[static_cast<int64_t>(first_col) * col_stride],
                              layoutB,
                              Catlass::Arch::PositionGM{});
    auto tC = tla::MakeTensor(gmC[0], layoutC, Catlass::Arch::PositionGM{});
    // arch35 GemmCoord::Index is unsigned; brace-init from signed int32_t dims
    // is a C++11 narrowing error. Dims are always positive, so cast explicitly.
    Catlass::GemmCoord shape{static_cast<Catlass::GemmCoord::Index>(valid_rows),
                             static_cast<Catlass::GemmCoord::Index>(valid_cols),
                             static_cast<Catlass::GemmCoord::Index>(hidden)};
    auto bA =
        GetTile(tA, tla::MakeCoord(0, 0), tla::MakeShape(shape.m(), shape.k()));
    auto bB =
        GetTile(tB, tla::MakeCoord(0, 0), tla::MakeShape(shape.k(), shape.n()));
    auto bC =
        GetTile(tC, tla::MakeCoord(0, 0), tla::MakeShape(shape.m(), shape.n()));
    block(bA, bB, bC, shape);
  }

 private:
  // The NZ stride includes the gate columns even when the gate is not emitted.
  int32_t weight_cols_;
};

// Match SplitQkvNormRope on Ascend 950. Each work item has one head,
// so the two halves of D=128 each fit in a single FP32 vector register.
template <typename T>
__simd_vf__ inline void norm_rope_vf(__ubuf__ T* dst,
                                     __ubuf__ T* x,
                                     __ubuf__ T* rope,
                                     __ubuf__ float* gamma,
                                     __ubuf__ float* scales,
                                     uint16_t rows) {
  using namespace AscendC::Reg;
  MaskReg full = CreateMask<float, MaskPattern::ALL>();
  MaskReg first = CreateMask<float, MaskPattern::VL1>();
  RegTensor<float> lo, hi, sum, one, scale, gl, gh, cos_v, sin_v;
  RegTensor<float> ca, cb, cc, cd, a, b;
  RegTensor<T> packed;
  for (uint16_t t = 0; t < rows; ++t) {
    LoadAlign<T, LoadDist::DIST_UNPACK_B16>(packed, x + t * 128);
    Cast<float, T, AscendC::layoutZMrgZ>(lo, packed, full);
    LoadAlign<T, LoadDist::DIST_UNPACK_B16>(packed, x + t * 128 + 64);
    Cast<float, T, AscendC::layoutZMrgZ>(hi, packed, full);
    Mul(sum, lo, lo, full);
    MulAddDst(sum, hi, hi, full);
    ReduceSum(sum, sum, full);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
        scales + t, sum, first);
  }
  LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
  Duplicate(one, 1.0f, full);
  for (uint16_t i = 0; i < rows; i += 64) {
    LoadAlign(sum, scales + i);
    Muls(sum, sum, 1.0f / 128, full);
    Adds(sum, sum, 1e-6f, full);
    Sqrt(sum, sum, full);
    Div(sum, one, sum, full);
    StoreAlign(scales + i, sum, full);
  }
  LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
  LoadAlign(gl, gamma);
  LoadAlign(gh, gamma + 64);
  // Fold gamma into the rotation coefficients. Only round the result to BF16.
  for (uint16_t t = 0; t < rows; ++t) {
    LoadAlign<T, LoadDist::DIST_UNPACK_B16>(packed, rope + t * 128);
    Cast<float, T, AscendC::layoutZMrgZ>(cos_v, packed, full);
    LoadAlign<T, LoadDist::DIST_UNPACK_B16>(packed, rope + t * 128 + 64);
    Cast<float, T, AscendC::layoutZMrgZ>(sin_v, packed, full);
    Mul(ca, gl, cos_v, full);
    Mul(cc, gl, sin_v, full);
    Mul(cd, gh, cos_v, full);
    Muls(sin_v, sin_v, -1.0f, full);
    Mul(cb, gh, sin_v, full);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(scale, scales + t);
    LoadAlign<T, LoadDist::DIST_UNPACK_B16>(packed, x + t * 128);
    Cast<float, T, AscendC::layoutZMrgZ>(lo, packed, full);
    LoadAlign<T, LoadDist::DIST_UNPACK_B16>(packed, x + t * 128 + 64);
    Cast<float, T, AscendC::layoutZMrgZ>(hi, packed, full);
    Mul(lo, lo, scale, full);
    Mul(hi, hi, scale, full);
    Mul(a, lo, ca, full);
    MulAddDst(a, hi, cb, full);
    Mul(b, hi, cd, full);
    MulAddDst(b, lo, cc, full);
    Cast<T, float, AscendC::LayoutZMrgZRndRSatNS>(packed, a, full);
    StoreAlign<T, StoreDist::DIST_PACK_B32>(dst + t * 128, packed, full);
    Cast<T, float, AscendC::LayoutZMrgZRndRSatNS>(packed, b, full);
    StoreAlign<T, StoreDist::DIST_PACK_B32>(dst + t * 128 + 64, packed, full);
  }
}

template <int32_t Rows, typename Resource, typename Store>
CATLASS_DEVICE void prepare_head(Resource& resource,
                                 const AscendC::LocalTensor<bfloat16_t>& tile,
                                 GM_ADDR freqs,
                                 GM_ADDR gamma,
                                 int32_t row,
                                 int32_t rows,
                                 Store store) {
  static_assert(Rows <= 128);
  // The projected head occupies the first plane of the AIV buffer.
  constexpr int32_t plane = Rows * 128 * sizeof(bfloat16_t);
  auto& ub = resource.ubBuf;
  auto freq = ub.template GetBufferByByte<float>(plane);
  auto rope = ub.template GetBufferByByte<bfloat16_t>(3 * plane);
  auto output = ub.template GetBufferByByte<bfloat16_t>(4 * plane);
  auto weight_bf16 = ub.template GetBufferByByte<bfloat16_t>(5 * plane);
  auto weight = ub.template GetBufferByByte<float>(5 * plane + 256);
  auto scales = ub.template GetBufferByByte<float>(5 * plane + 768);
  AscendC::GlobalTensor<bfloat16_t> weights;
  weights.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gamma));
  AscendC::GlobalTensor<float> frequencies;
  frequencies.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(freqs));
  AscendC::DataCopy(weight_bf16, weights, 128);
  AscendC::DataCopy(
      freq, frequencies[static_cast<int64_t>(row) * 128], rows * 128);
  AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
  AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
  AscendC::Cast(weight, weight_bf16, AscendC::RoundMode::CAST_NONE, 128);
  AscendC::Cast(rope, freq, AscendC::RoundMode::CAST_RINT, rows * 128);
  AscendC::PipeBarrier<PIPE_V>();
  norm_rope_vf<bfloat16_t>(
      reinterpret_cast<__ubuf__ bfloat16_t*>(output.GetPhyAddr()),
      reinterpret_cast<__ubuf__ bfloat16_t*>(tile.GetPhyAddr()),
      reinterpret_cast<__ubuf__ bfloat16_t*>(rope.GetPhyAddr()),
      reinterpret_cast<__ubuf__ float*>(weight.GetPhyAddr()),
      reinterpret_cast<__ubuf__ float*>(scales.GetPhyAddr()),
      static_cast<uint16_t>(rows));
  AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
  AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
  store(output, row, rows);
}
}  // namespace qkvrg
