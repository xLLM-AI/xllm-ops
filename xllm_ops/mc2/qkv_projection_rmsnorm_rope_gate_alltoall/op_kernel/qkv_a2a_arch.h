/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include "kernel_utils/block/qkv_projection.hpp"
#include "qkv_projection_rmsnorm_rope_gate_stream.h"

namespace qkva2a {
constexpr int32_t kMaxChunks = 64;
}  // namespace qkva2a

// HCCL context layouts and the A3 streaming block are device-specific.
#if CATLASS_ARCH == 3510
#include "adv_api/hccl/hccl.h"

namespace qkva2a {
using HcclOpResParam = AscendC::HcclCombineOpParam;
__aicore__ inline bool ResolveWindows(__gm__ HcclOpResParam* param,
                                      int32_t rank,
                                      int32_t ranks,
                                      __gm__ bfloat16_t** remote,
                                      __gm__ bfloat16_t*& own) {
  if (rank >= ranks) {
    return false;
  }
  // A5 AIV full mesh exposes the local and peer windows in rank order.
  for (int32_t r = 0; r < ranks; ++r) {
    if (param->windowsIn[r] == 0) {
      return false;
    }
    remote[r] = reinterpret_cast<__gm__ bfloat16_t*>(param->windowsIn[r]);
  }
  own = remote[rank];
  return true;
}

__aicore__ inline uint32_t RemoteStart(uintptr_t) { return 0; }

template <typename Params>
CATLASS_DEVICE int32_t TileColumns(const Params&) {
  return qkvrg::kTileN;
}

template <typename Params>
CATLASS_DEVICE void Project(qkvrg::ProjectionResource& resource,
                            const Params& p) {
  qkvrg::project(resource, p);
}

// Swizzled groups must stay within a chunk, except at the end of the input.
CATLASS_DEVICE int32_t PlanChunks(int64_t tiles,
                                  int64_t capacity,
                                  int64_t slot_bytes,
                                  int32_t& tiles_per_chunk) {
  constexpr int32_t group = qkvrg::kRowGroup;
  const int64_t max_tiles = capacity / slot_bytes;
  const int64_t n = max_tiles >= tiles ? tiles : max_tiles / group * group;
  if (n == 0 || tiles > kMaxChunks * n) {
    return 0;
  }
  tiles_per_chunk = static_cast<int32_t>(n);
  return static_cast<int32_t>((tiles + n - 1) / n);
}

constexpr bool kSupportsResident = false;
__aicore__ inline bool UseLocalFallback() {
  AscendC::Trap();
  return false;
}
}  // namespace qkva2a
#else
#include "catlass/gemm/block/block_mmad_stream.hpp"

namespace qkva2a {
// A3 V2 context: the local window is localWindowsIn; the window of
// remote rank r is remoteRes[r].nextDevicePtr->windowsIn, with remoteRes at
// rWinStart bytes past the context.
struct RankRelation {
  uint32_t remoteUsrRankId;
  uint32_t remoteWorldRank;
  uint64_t windowsIn;
  uint64_t windowsOut;
  uint64_t windowsExp;
};
struct RemoteResPtr {
  RankRelation* nextHostPtr;
  RankRelation* nextDevicePtr;
};
struct HcclOpResParam {
  uint64_t workSpace;
  uint64_t workSpaceSize;
  uint32_t rankId;
  uint32_t rankNum;
  uint64_t winSize;
  uint64_t localWindowsIn;
  uint64_t localWindowsOut;
  char hcomId[128];
  uint64_t winExpSize;
  uint64_t localWindowsExp;
  uint32_t rWinStart;
};
__aicore__ inline bool ResolveWindows(__gm__ HcclOpResParam* param,
                                      int32_t rank,
                                      int32_t ranks,
                                      __gm__ bfloat16_t** remote,
                                      __gm__ bfloat16_t*& own) {
  own = reinterpret_cast<__gm__ bfloat16_t*>(param->localWindowsIn);
  auto* remote_res = reinterpret_cast<__gm__ RemoteResPtr*>(
      reinterpret_cast<uintptr_t>(param) + param->rWinStart);
  for (int32_t r = 0; r < ranks; ++r) {
    if (r == rank) {
      remote[r] = own;
      continue;
    }
    // Entries beyond the valid range can hold garbage: keep plausible device
    // addresses only.
    auto* relation = remote_res[r].nextDevicePtr;
    const bool plausible =
        relation != nullptr &&
        (reinterpret_cast<uintptr_t>(relation) >> 40) == 0x12ULL;
    remote[r] = plausible
                    ? reinterpret_cast<__gm__ bfloat16_t*>(relation->windowsIn)
                    : nullptr;
  }
  return true;
}

__aicore__ inline uint32_t RemoteStart(uintptr_t context) {
  return reinterpret_cast<__gm__ HcclOpResParam*>(context)->rWinStart;
}

// Only ND shapes requiring MatMulV2's K order bypass BlockMmadStream.
template <typename Params>
CATLASS_DEVICE int32_t TileColumns(const Params& p) {
  const bool shifted = !p.weight_nz && p.k_shift != 0 &&
                       (p.rows <= 48 || p.rows == 737 || p.rows == 738 ||
                        p.rows == 807 || p.rows == 808);
  return shifted ? qkvrg::kTileN : qkvrg::kStreamN;
}

// Output tile `task` of a kStreamN stream: its operands and valid extents.
template <class StreamTile, typename Params>
static CATLASS_DEVICE StreamTile StreamTileOf(const Params& p,
                                              int64_t task,
                                              int32_t column_tiles) {
  using namespace qkvrg;
  const int32_t row = static_cast<int32_t>((task / column_tiles) * kTileM);
  const int32_t column = static_cast<int32_t>((task % column_tiles) * kStreamN);
  StreamTile tile{};
  tile.a = p.x + static_cast<int64_t>(row) * 6144 * sizeof(bfloat16_t);
  tile.b = p.w + static_cast<int64_t>(column) * 6144 * sizeof(bfloat16_t);
  tile.column = column;
  tile.rows = p.rows - row < kTileM ? p.rows - row : kTileM;
  tile.columns = p.projection_columns - column < kStreamN
                     ? p.projection_columns - column
                     : kStreamN;
  return tile;
}

// Output tiles of kStreamN columns in one stream (BlockMmadStream): A of every
// K stage is loaded once for two 128-column accumulators, and the first stages
// of the next tile are on their way while the current tile is still being
// multiplied. WeightNz: the weight is in the fractal NZ storage, one plain copy
// per K stage lands it in L1 in the layout of the tile; otherwise it is
// row-major and every column of a K stage is a separate 2 * kStreamK-byte run.
template <bool WeightNz, typename Params>
CATLASS_DEVICE void cube_stream(qkvrg::ProjectionResource& resource,
                                const Params& p) {
  using namespace qkvrg;
  using Stream = Catlass::Gemm::Block::BlockMmadStream<
      kStreamStagesA,
      kStreamStagesB,
      WeightNz,
      Catlass::GemmShape<kTileM, kStreamN, kStreamK>,
      Catlass::GemmShape<kTileM, kStreamN, 64>,
      ProjectionA,
      ProjectionB,
      ProjectionC>;
  using StreamTile = typename Stream::Tile;
  AscendC::GlobalTensor<bfloat16_t> workspace;
  workspace.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.workspace));
  const Catlass::layout::RowMajor layout_a(p.rows, 6144);
  const Catlass::layout::ColumnMajor layout_b(6144, p.projection_columns);
  const Catlass::layout::RowMajor layout_c(kTileM, kStreamN);
  Stream stream(resource, layout_a, layout_b, 6144);
  const int32_t core = AscendC::GetBlockIdx();
  const int32_t core_count = AscendC::GetBlockNum();
  const int64_t row_tiles = p.rows / kTileM + (p.rows % kTileM != 0);
  const int32_t column_tiles = (p.projection_columns + kStreamN - 1) / kStreamN;
  const int64_t tasks = row_tiles * column_tiles;
  int32_t iteration = 0;
  for (int64_t task = core; task < tasks; task += core_count, ++iteration) {
    const StreamTile tile = StreamTileOf<StreamTile>(p, task, column_tiles);
    const int64_t following = task + core_count;
    StreamTile next{};
    if (following < tasks) {
      next = StreamTileOf<StreamTile>(p, following, column_tiles);
    }
    stream.Compute(tile, following < tasks, next);
    const int32_t slot = iteration % 2;
    // The accumulators go into this tile's slot: wait until both Vector
    // subcores have copied the tile that was stored there out.
    AscendC::CrossCoreWaitFlag(2 + slot);
    stream.Store(
        tile, workspace[(core * 2 + slot) * kTileM * kStreamN], layout_c);
    AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(slot);
  }
  AscendC::CrossCoreWaitFlag(2);
  AscendC::CrossCoreWaitFlag(3);
  AscendC::PipeBarrier<PIPE_ALL>();
}

template <typename Params>
CATLASS_DEVICE void Project(qkvrg::ProjectionResource& resource,
                            const Params& p) {
  if (TileColumns(p) == qkvrg::kTileN) {
    qkvrg::project(resource, p);
  } else if (p.weight_nz) {
    cube_stream<true>(resource, p);
  } else {
    cube_stream<false>(resource, p);
  }
}

// Preserve the balanced A3 partition, including its final partial tile.
CATLASS_DEVICE int32_t PlanChunks(int64_t tiles,
                                  int64_t capacity,
                                  int64_t slot_bytes,
                                  int32_t& tiles_per_chunk) {
  for (int32_t chunks = 1; chunks <= kMaxChunks; ++chunks) {
    const int64_t n = (tiles + chunks - 1) / chunks;
    if (n * slot_bytes <= capacity) {
      tiles_per_chunk = static_cast<int32_t>(n);
      return chunks;
    }
  }
  return 0;
}

// A3 keeps its local-only behavior for unusable windows.
constexpr bool kSupportsResident = true;
__aicore__ inline bool UseLocalFallback() { return true; }
}  // namespace qkva2a
#endif
