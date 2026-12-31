/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include <cstdint>

#include "qkv_projection_rmsnorm_rope_gate_common.h"

// The projection uses the tile constants shared with host tiling above.
#include "kernel_utils/block/qkv_projection.hpp"

namespace {
using qkvrg::kTileM;
using qkvrg::kTileN;

struct QkvLaunchParams {
  GM_ADDR x;
  GM_ADDR weight;
  GM_ADDR q;
  GM_ADDR k;
  GM_ADDR v;
  GM_ADDR gate;
  GM_ADDR workspace;
  GM_ADDR qGamma;
  GM_ADDR kGamma;
  GM_ADDR rope;
  int32_t rows;
  int32_t qHeads;
  int32_t kvHeads;
  int32_t columns;
  int32_t kShift;
  int32_t weightNz;
};

// Each Cube owns two bounded tiles, shared with its two Vector subcores.
// FIX rounds FP32 accumulators to BF16 before the Vector postprocessing.
// This preserves the rounding boundary of the separate projection.
template <bool ReferenceHeads>
class QkvgCv final {
 public:
  struct Params {
    GM_ADDR x;
    GM_ADDR w;
    GM_ADDR qk;
    GM_ADDR v;
    GM_ADDR gate;
    GM_ADDR workspace;
    int32_t rows;
    GM_ADDR qw;
    GM_ADDR kw;
    GM_ADDR freqs;
    GM_ADDR prepared_v;
    int32_t first_length;
    int32_t q_heads;
    int32_t kv_heads;
    int32_t projection_columns;
    int32_t k_shift = 0;
    bool weight_nz = false;
  };
  template <int32_t Core = g_coreType>
  CATLASS_DEVICE void operator()(const QkvLaunchParams& launch) {
    using namespace qkvrg;
    const Params p{
        launch.x,
        launch.weight,
        launch.q,
        launch.k,
        launch.gate,
        launch.workspace,
        launch.rows,
        launch.qGamma,
        launch.kGamma,
        launch.rope,
        launch.v,
        launch.rows,
        ReferenceHeads ? kReferenceQHeads : launch.qHeads,
        ReferenceHeads ? kReferenceKvHeads : launch.kvHeads,
        ReferenceHeads ? kReferenceColumns : launch.columns,
        launch.kShift,
        launch.weightNz != 0,
    };
    if constexpr (Core == AscendC::AIC) {
      qkvrg::project(resource_, p);
    }
    if constexpr (Core == AscendC::AIV) {
      vector(p);
    }
  }

 private:
  CATLASS_DEVICE void vector(const Params& p) {
    constexpr int32_t half_rows = kTileM / 2;
    auto tile = resource_.ubBuf.template GetBufferByByte<bfloat16_t>(0);
    constexpr int32_t tile_bytes = half_rows * kTileN * sizeof(bfloat16_t);
    auto value = resource_.ubBuf.template GetBufferByByte<float>(tile_bytes);
    auto ones = resource_.ubBuf.template GetBufferByByte<float>(
        tile_bytes + half_rows * 128 * sizeof(float));
    auto sigmoid = resource_.ubBuf.template GetBufferByByte<bfloat16_t>(
        tile_bytes + 2 * half_rows * 128 * sizeof(float));
    AscendC::GlobalTensor<bfloat16_t> workspace, qk, v, gate;
    workspace.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(p.workspace));
    qk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.qk));
    v.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.prepared_v));
    if (p.gate != nullptr) {
      gate.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.gate));
    }
    const int32_t core = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
    const int32_t subcore = AscendC::GetSubBlockIdx();
    const int32_t core_count = AscendC::GetBlockNum();
    const int32_t column_tiles = (p.projection_columns + kTileN - 1) / kTileN;
    const int32_t gate_start = (p.q_heads + 2 * p.kv_heads) * 128;
    constexpr int32_t block_elements = 32 / sizeof(bfloat16_t);
    const int32_t gate_stride = (p.q_heads + block_elements - 1) / block_elements * block_elements;
    const int64_t row_tiles = p.rows / kTileM + (p.rows % kTileM != 0);
    const int64_t tasks = row_tiles * column_tiles;
    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(2);
    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(3);
    int32_t iteration = 0;
    for (int64_t task = core; task < tasks; task += core_count, ++iteration) {
      const int64_t tile_index =
          qkvrg::projection_task(task, row_tiles, column_tiles);
      const int32_t row =
          static_cast<int32_t>((tile_index / column_tiles) * kTileM) +
          subcore * half_rows;
      const int32_t column =
          static_cast<int32_t>((tile_index % column_tiles) * kTileN);
      const bool is_gate = column >= gate_start;
      const int32_t valid_rows =
          (p.rows <= row
               ? 0
               : (p.rows - row < half_rows ? p.rows - row : half_rows));
      const int32_t slot = iteration % 2;
      AscendC::CrossCoreWaitFlag(slot);
      // The preceding epilogue/output must finish before this UB tile is
      // reused.
      AscendC::PipeBarrier<PIPE_ALL>();
      if (valid_rows > 0) {
        const int64_t offset =
            (core * 2 + slot) * kTileM * kTileN + subcore * half_rows * kTileN;
        const int32_t width = is_gate ? p.q_heads : kTileN;
        if (width % block_elements == 0) {
          const AscendC::DataCopyParams copy{
              static_cast<uint16_t>(valid_rows),
              static_cast<uint16_t>(width / block_elements),
              static_cast<uint16_t>((kTileN - width) / block_elements),
              0};
          AscendC::DataCopy(tile, workspace[offset], copy);
        } else {
          // GM rows are kTileN wide. In UB, each gate row occupies just
          // its actual width rounded up to one 32-byte DMA alignment.
          const AscendC::DataCopyExtParams copy{
              static_cast<uint16_t>(valid_rows),
              static_cast<uint32_t>(width * sizeof(bfloat16_t)),
              static_cast<uint32_t>((kTileN - width) * sizeof(bfloat16_t)),
              0,
              0};
          const AscendC::DataCopyPadExtParams<bfloat16_t> pad{
              true, 0, static_cast<uint8_t>(gate_stride - width), 0};
          AscendC::DataCopyPad(tile, workspace[offset], copy, pad);
        }
      }
      AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
      // Release only after both Vector subcores have copied their rows.
      AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(2 + slot);
      if (valid_rows > 0) {
        if (!is_gate) {
          const int32_t kv_column = column / 128 - p.q_heads;
          if (column < p.q_heads * 128 || kv_column % 2 == 0) {
            prepare_head(p, tile, row, valid_rows, column);
          } else {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            store_head(p, p.prepared_v, tile, row, valid_rows, kv_column / 2);
          }
        } else {
          const uint32_t count = valid_rows * gate_stride;
          AscendC::Cast(value, tile, AscendC::RoundMode::CAST_NONE, count);
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Muls(value, value, -1.0f, count);
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Exp(value, value, count);
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Adds(value, value, 1.0f, count);
          AscendC::Duplicate(ones, 1.0f, count);
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Div(value, ones, value, count);
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Cast(sigmoid, value, AscendC::RoundMode::CAST_RINT, count);
          AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
          AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
          const AscendC::DataCopyExtParams copy{
              static_cast<uint16_t>(valid_rows),
              static_cast<uint32_t>(p.q_heads * 2),
              0,
              0,
              0};
          AscendC::DataCopyPad(
              gate[static_cast<int64_t>(row) * p.q_heads], sigmoid, copy);
        }
      }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
  }
  CATLASS_DEVICE void store_head(const Params& p,
                                 GM_ADDR destination,
                                 const AscendC::LocalTensor<bfloat16_t>& source,
                                 int32_t row,
                                 int32_t rows,
                                 int32_t head) {
    AscendC::GlobalTensor<bfloat16_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(destination));
    const int32_t output_heads = destination == p.qk ? p.q_heads : p.kv_heads;
    const AscendC::DataCopyParams copy{
        static_cast<uint16_t>(rows),
        8,
        0,
        static_cast<uint16_t>((output_heads - 1) * 8)};
    const int64_t offset =
        (static_cast<int64_t>(row) * output_heads + head) * 128;
    AscendC::DataCopy(output[offset], source, copy);
  }
  struct HeadStore {
    QkvgCv& kernel;
    const Params& p;
    bool is_query;
    int32_t head;

    CATLASS_DEVICE void operator()(
        const AscendC::LocalTensor<bfloat16_t>& output,
        int32_t begin,
        int32_t count) const {
      kernel.store_head(p, is_query ? p.qk : p.v, output, begin, count, head);
    }
  };

  CATLASS_DEVICE void prepare_head(const Params& p,
                                   const AscendC::LocalTensor<bfloat16_t>& tile,
                                   int32_t row,
                                   int32_t rows,
                                   int32_t column) {
    const bool is_query = column < p.q_heads * 128;
    const int32_t head =
        is_query ? column / 128 : (column / 128 - p.q_heads) / 2;
    qkvrg::prepare_head<kTileM / 2>(resource_,
                                    tile,
                                    p.freqs,
                                    is_query ? p.qw : p.kw,
                                    row,
                                    rows,
                                    HeadStore{*this, p, is_query, head});
    AscendC::PipeBarrier<PIPE_ALL>();
  }
  qkvrg::ProjectionResource resource_;
};
}  // namespace

extern "C" __global__ __aicore__ void qkv_projection_rmsnorm_rope_gate(
    GM_ADDR x, GM_ADDR weight, GM_ADDR qGamma, GM_ADDR kGamma, GM_ADDR rope,
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gate, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA(data, tiling);
    using namespace qkvrg;
    QkvLaunchParams params{
        x,
        weight,
        q,
        k,
        v,
        gate,
        AscendC::GetUserWorkspace(workspace),
        qGamma,
        kGamma,
        rope,
        data.rows,
        data.qHeads,
        data.kvHeads,
        data.columns,
        data.kShift,
        data.weightNz,
    };
    // Preserve fixed strides and the aligned gate transfer for the common
    // 48Q/16KV shape, with a separate dynamic instantiation for other heads.
    if (data.columns == kReferenceColumns) {
      QkvgCv<true> kernel;
      kernel(params);
    } else {
      QkvgCv<false> kernel;
      kernel(params);
    }
}

// The generated mixed-kernel wrapper calls matmul::clearWorkspace.
#include "lib/matmul_intf.h"
