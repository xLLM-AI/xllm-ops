/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

namespace qkvrg {
using ProjectionA =
    Catlass::Gemm::GemmType<bfloat16_t, Catlass::layout::RowMajor>;
using ProjectionB =
    Catlass::Gemm::GemmType<bfloat16_t, Catlass::layout::ColumnMajor>;
using ProjectionC = ProjectionA;

// A3 visits output tiles in row-major order on both Cube and Vector.
CATLASS_DEVICE int64_t projection_task(int64_t task, int64_t, int32_t) {
  return task;
}

template <int32_t ComputeN>
class QkvProjectionA3 {
  using Block = Catlass::Gemm::Block::BlockMmad<
      Catlass::Gemm::MmadAtlasA2Pingpong<true>,
      Catlass::GemmShape<kA3TileM, ComputeN, kTileK>,
      Catlass::GemmShape<kA3TileM, ComputeN, 64>,
      ProjectionA,
      ProjectionB,
      ProjectionC>;
  Block block_;
  Catlass::layout::RowMajor layout_a_;
  Catlass::layout::ColumnMajor layout_b_;
  Catlass::layout::RowMajor layout_c_;
  int32_t rows_;
  int32_t k_shift_;

  // Match the installed MatMulV2 ShiftBlockAccess pass. The K=6144
  // reduction contains twelve 512-element outer blocks; odd logical
  // partitions reverse those blocks, preserving forward order inside each.
  CATLASS_DEVICE uint32_t native_k_order(int32_t rows,
                                         int32_t k_shift,
                                         int32_t row,
                                         int32_t column) {
    if (k_shift == 0 || rows >= 4096) return 0;
    int32_t index = 0;
    int32_t extent = 0;
    bool overlap = false;
    if (rows <= 48) {
      index = column / 448;
      extent = 23;
      overlap = index >= 21;
    } else if (rows == 737 || rows == 738) {
      index = row / 128;
      extent = 6;
      overlap = index >= 4;
    } else if (rows == 807 || rows == 808) {
      index = column / 896;
      extent = 12;
      overlap = index >= 10;
    }
    if (extent < 4 || extent > 25 || overlap) return 0;
    const uint32_t offset = (12 / (extent / 2)) * ((index / 2) % (extent / 2));
    return offset | ((index % 2) ? 256U : 0U);
  }

 public:
  template <typename Params>
  CATLASS_DEVICE QkvProjectionA3(
      Catlass::Arch::Resource<Catlass::Arch::AtlasA2>& resource,
      const Params& p)
      : block_(resource),
        layout_a_(p.rows, kHiddenSize),
        layout_b_(kHiddenSize, p.projection_columns),
        layout_c_(kA3TileM, kTileN),
        rows_(p.rows),
        k_shift_(p.k_shift) {}

  CATLASS_DEVICE void operator()(AscendC::GlobalTensor<bfloat16_t> x,
                                 AscendC::GlobalTensor<bfloat16_t> w,
                                 AscendC::GlobalTensor<bfloat16_t> out,
                                 int32_t valid_rows,
                                 int32_t valid_cols,
                                 int32_t row,
                                 int32_t column) {
    block_(x,
           layout_a_,
           w[static_cast<int64_t>(column) * kHiddenSize],
           layout_b_,
           out,
           layout_c_,
           Catlass::GemmCoord(valid_rows, valid_cols, kHiddenSize),
           native_k_order(rows_, k_shift_, row, column));
  }
};

// Batch 32 rows in UB and write each batch before reusing its output buffer.
template <int32_t Rows, typename Resource, typename Store>
CATLASS_DEVICE void prepare_head(Resource& resource,
                                 const AscendC::LocalTensor<bfloat16_t>& tile,
                                 GM_ADDR freqs,
                                 GM_ADDR gamma,
                                 int32_t row,
                                 int32_t rows,
                                 Store store) {
  constexpr int32_t batch = 32;
  constexpr int32_t count = batch * 128;
  constexpr int32_t plane = batch * 64;
  constexpr int32_t base = 32768;
  auto value = resource.ubBuf.template GetBufferByByte<float>(base);
  auto squares = resource.ubBuf.template GetBufferByByte<float>(base + 16384);
  auto frequency = resource.ubBuf.template GetBufferByByte<float>(base + 32768);
  auto frequency_bf16 =
      resource.ubBuf.template GetBufferByByte<bfloat16_t>(base + 49152);
  auto normalized =
      resource.ubBuf.template GetBufferByByte<bfloat16_t>(base + 57344);
  auto products = resource.ubBuf.template GetBufferByByte<float>(base + 65536);
  auto rounded =
      resource.ubBuf.template GetBufferByByte<bfloat16_t>(base + 98304);
  auto output =
      resource.ubBuf.template GetBufferByByte<bfloat16_t>(base + 114688);
  auto weight_bf16 =
      resource.ubBuf.template GetBufferByByte<bfloat16_t>(base + 122880);
  auto weight = resource.ubBuf.template GetBufferByByte<float>(base + 123136);
  auto sum = resource.ubBuf.template GetBufferByByte<float>(base + 123648);
  auto ones = resource.ubBuf.template GetBufferByByte<float>(base + 123904);
  auto inverse = resource.ubBuf.template GetBufferByByte<float>(base + 124160);
  AscendC::GlobalTensor<bfloat16_t> weights;
  weights.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gamma));
  AscendC::GlobalTensor<float> frequencies;
  frequencies.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(freqs));
  AscendC::DataCopy(weight_bf16, weights, 128);
  AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
  AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
  AscendC::Cast(weight, weight_bf16, AscendC::RoundMode::CAST_NONE, 128);
  AscendC::Duplicate(ones, 1.0f, 64);
  AscendC::PipeBarrier<PIPE_V>();
  for (int32_t local_row = 0; local_row < rows; local_row += batch) {
    AscendC::PipeBarrier<PIPE_ALL>();
    const int32_t active = rows - local_row < batch ? rows - local_row : batch;
    AscendC::DataCopy(frequency,
                      frequencies[static_cast<int64_t>(row + local_row) * 128],
                      active * 128);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Duplicate(value, 0.0f, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(value,
                  tile[local_row * 128],
                  AscendC::RoundMode::CAST_NONE,
                  active * 128);
    AscendC::Cast(
        frequency_bf16, frequency, AscendC::RoundMode::CAST_RINT, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(
        frequency, frequency_bf16, AscendC::RoundMode::CAST_NONE, count);
    AscendC::Mul(squares, value, value, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add<float, true>(squares,
                              squares,
                              squares[64],
                              static_cast<uint64_t>(64),
                              batch,
                              AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 16));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum<float, true>(
        sum, squares, static_cast<uint64_t>(64), batch, 1, 1, 16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(sum, sum, 1.0f / 128, batch);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(sum, sum, 1e-6f, batch);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sqrt(sum, sum, batch);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(sum, ones, sum, batch);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Brcb(inverse, sum, 4, AscendC::BrcbRepeatParams(1, 8));
    AscendC::PipeBarrier<PIPE_V>();
    // Four groups of eight rows, each row's reciprocal repeated in a block.
    for (int32_t group = 0; group < batch; group += 8) {
      AscendC::Mul<float, true>(
          value[group * 128],
          value[group * 128],
          inverse[group * 8],
          static_cast<uint64_t>(64),
          16,
          AscendC::BinaryRepeatParams(16, 16, 1, 1, 1, 0));
    }
    AscendC::PipeBarrier<PIPE_V>();
    for (int32_t half = 0; half < 2; ++half) {
      AscendC::Mul<float, true>(
          value[half * 64],
          value[half * 64],
          weight[half * 64],
          static_cast<uint64_t>(64),
          batch,
          AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(normalized, value, AscendC::RoundMode::CAST_RINT, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(value, normalized, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul<float, true>(products,
                              value,
                              frequency,
                              static_cast<uint64_t>(64),
                              batch,
                              AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
    AscendC::Mul<float, true>(products[plane],
                              value[64],
                              frequency[64],
                              static_cast<uint64_t>(64),
                              batch,
                              AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
    AscendC::Mul<float, true>(products[2 * plane],
                              value[64],
                              frequency,
                              static_cast<uint64_t>(64),
                              batch,
                              AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
    AscendC::Mul<float, true>(products[3 * plane],
                              value,
                              frequency[64],
                              static_cast<uint64_t>(64),
                              batch,
                              AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(rounded, products, AscendC::RoundMode::CAST_RINT, 4 * plane);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(products, rounded, AscendC::RoundMode::CAST_NONE, 4 * plane);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(products, products, products[plane], plane);
    AscendC::Add(
        products[plane], products[2 * plane], products[3 * plane], plane);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast<bfloat16_t, float, true>(
        output,
        products,
        AscendC::RoundMode::CAST_RINT,
        static_cast<uint64_t>(64),
        batch,
        AscendC::UnaryRepeatParams(1, 1, 8, 8));
    AscendC::Cast<bfloat16_t, float, true>(
        output[64],
        products[plane],
        AscendC::RoundMode::CAST_RINT,
        static_cast<uint64_t>(64),
        batch,
        AscendC::UnaryRepeatParams(1, 1, 8, 8));
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    store(output, row + local_row, active);
  }
}
}  // namespace qkvrg
