/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#ifndef CATLASS_ARCH
#if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || \
    (defined(__CCE_AICORE__) && __CCE_AICORE__ == 310)
#define CATLASS_ARCH 3510
#else
#define CATLASS_ARCH 2201
#endif
#endif

#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "kernel_operator.h"

// Select the device code once. Host tiling still uses the runtime SoC.
#if CATLASS_ARCH == 3510
#include "kernel_utils/block/qkv_projection_a5.hpp"
namespace qkvrg {
using ArchTag = Catlass::Arch::Ascend950;
constexpr int32_t kTileM = kA5TileM;
constexpr int32_t kMaxCubeBlocks = kMaxA5Blocks;
constexpr bool kIsA5 = true;
template <int32_t ComputeN, bool WeightNz>
using ProjectionBlock = QkvProjectionA5<kTileM, ComputeN, kTileK, WeightNz>;
}  // namespace qkvrg
#else
#include "kernel_utils/block/qkv_projection_a3.hpp"
namespace qkvrg {
using ArchTag = Catlass::Arch::AtlasA2;
constexpr int32_t kTileM = kA3TileM;
constexpr int32_t kMaxCubeBlocks = kBlocks;
constexpr bool kIsA5 = false;
template <int32_t ComputeN, bool WeightNz>
using ProjectionBlock = QkvProjectionA3<ComputeN>;
}  // namespace qkvrg
#endif

namespace qkvrg {
using ProjectionResource = Catlass::Arch::Resource<ArchTag>;

// The producer and both vector consumers must agree on tile order and stride.
template <int32_t ComputeN, bool WeightNz, typename Params>
CATLASS_DEVICE void project_tiles(ProjectionResource& resource,
                                  const Params& p) {
  ProjectionBlock<ComputeN, WeightNz> block(resource, p);
  AscendC::GlobalTensor<bfloat16_t> x, w, workspace;
  x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.x));
  w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.w));
  workspace.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.workspace));
  const int32_t core = AscendC::GetBlockIdx();
  const int32_t core_count = AscendC::GetBlockNum();
  const int64_t row_tiles = p.rows / kTileM + (p.rows % kTileM != 0);
  const int32_t column_tiles = (p.projection_columns + kTileN - 1) / kTileN;
  int32_t iteration = 0;
  for (int64_t task = core; task < row_tiles * column_tiles;
       task += core_count, ++iteration) {
    const int64_t tile_index = projection_task(task, row_tiles, column_tiles);
    const int32_t row =
        static_cast<int32_t>((tile_index / column_tiles) * kTileM);
    const int32_t column =
        static_cast<int32_t>((tile_index % column_tiles) * kTileN);
    const int32_t valid_rows = (p.rows - row < kTileM ? p.rows - row : kTileM);
    const int32_t slot = iteration % 2;
    AscendC::CrossCoreWaitFlag(2 + slot);
    // The two 64-column Cube tiles are internal to this same mixed kernel.
    // They rejoin the original 128-column head before its Vector RMS/RoPE.
    for (int32_t inner = 0; inner < kTileN; inner += ComputeN) {
      const int32_t start_column = column + inner;
      if (start_column >= p.projection_columns) break;
      const int32_t valid_cols = (p.projection_columns - start_column < ComputeN
                                      ? p.projection_columns - start_column
                                      : ComputeN);
      block(x[static_cast<int64_t>(row) * kHiddenSize],
            w,
            workspace[(core * 2 + slot) * kTileM * kTileN + inner],
            valid_rows,
            valid_cols,
            row,
            start_column);
    }
    AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(slot);
  }
  AscendC::CrossCoreWaitFlag(2);
  AscendC::CrossCoreWaitFlag(3);
  AscendC::PipeBarrier<PIPE_ALL>();
}

template <typename Params>
CATLASS_DEVICE void project(ProjectionResource& resource, const Params& p) {
  if constexpr (kIsA5) {
    if (p.weight_nz) {
      project_tiles<kTileN, true>(resource, p);
    } else {
      project_tiles<kTileN, false>(resource, p);
    }
  } else if (p.k_shift != 0 && p.rows <= 48) {
    project_tiles<64, false>(resource, p);
  } else {
    project_tiles<kTileN, false>(resource, p);
  }
}
}  // namespace qkvrg
