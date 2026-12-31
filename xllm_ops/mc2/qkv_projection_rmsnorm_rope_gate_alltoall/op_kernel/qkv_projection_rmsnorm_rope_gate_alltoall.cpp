/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include <cstdint>

#ifndef CATLASS_ARCH
#if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || \
    (defined(__CCE_AICORE__) && __CCE_AICORE__ == 310)
#define CATLASS_ARCH 3510
#else
#define CATLASS_ARCH 2201
#endif
#endif

#include "kernel_operator.h"
#include "qkv_projection_rmsnorm_rope_gate_common.h"
#include "qkv_projection_rmsnorm_rope_gate_stream.h"
#include "qkv_a2a_window.h"

#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#if CATLASS_ARCH != 3510
#include "catlass/gemm/block/block_mmad_stream.hpp"
#endif
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#if CATLASS_ARCH == 3510
#include "kernel_utils/block/qkv_projection_a5.hpp"
#endif

namespace {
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
  int32_t worldSize;
  int32_t call_tag;
  int32_t dbgFlags;
  int32_t weightNz;
};

// One produced head tile belongs to one of these; `head` indexes the Q heads or the KV heads.
enum class HeadKind : int32_t { kQuery = 0, kKey = 1, kValue = 2 };

// tiling dbgFlags: diagnostics only. Bits 0 and 8 write into the first 64 gate rows, bit 6 can leave a
// chunk copied out before its data has arrived.
constexpr int32_t kDbgDumpContext = 1;  // store the HCCL context and the wait statistics in the first 64 gate rows
constexpr int32_t kDbgBoundedWait = 64;  // give up a token wait that takes long, and record it
constexpr int32_t kDbgProgress = 256;    // every Vector block: phase markers in the gate head

// Rows of one head tile handled by one Vector subcore.
constexpr int32_t kSubTileRows = 64;
// Upper bound on the chunks a call is split into.
constexpr int32_t kMaxChunks = 64;
// Chunks of the resident plan (see the class comment): the copy-out of a chunk overlaps the
// multiply-adds of the chunks behind it, so only the last one is copied out after the Cube.
constexpr int32_t kResidentChunks = 4;
// Whether calls that fit take the resident plan; off, every call goes chunk by chunk. The plan
// shortens a call only with the NZ weight (about 60 us at 2606 rows per rank) and has been
// checked at the operator level only, so it is off until the model and cross-host runs pass.
constexpr bool kResidentPlan = false;
// Where the tokens of a Vector block live in UB while it keeps processing tiles (the tiles and
// their post-processing use the first 150 KiB).
constexpr int32_t kTokenUbBytes = 160 * 1024;
// Units of the copy-out that a Vector block copies between two of its tiles.
constexpr int64_t kCopyUnitsPerVisit = 4;
// Planes (64 rows x 128 columns) of one peer held in UB while a chunk is copied out.
constexpr int32_t kMaxPlanes = 6;

// Each Cube owns two bounded tiles, shared with its two Vector subcores.
// FIX rounds FP32 accumulators to BF16 before the Vector postprocessing.
// This preserves the rounding boundary of the separate projection.
// On top of the projection, RMSNorm, RoPE and gate of QkvProjectionRmsnormRopeGate, every Q/K/V
// head is written to the rank that owns it after the Ulysses head-scatter all-to-all: into that
// rank's output tensor directly when it is this rank, otherwise into its HCCL window, from where
// the owner copies it out. The window holds one chunk of rows at a time.
// When the data of a whole call fits into the window at once (the resident plan), the rows are
// split into a few chunks that all stay there: every Vector block announces a chunk as soon as
// it has written its part of it, and copies its share of a peer's chunk out as soon as that has
// arrived, between two of its tiles. So the copy-out of every chunk but the last overlaps the
// multiply-adds of the rows behind it. Each block returns the "consumed" token of a chunk as
// soon as its share of it is out; the wait for the peers' tokens of the last chunk, at the end,
// then covers every chunk: nothing else may write into this rank's window slots (not the next
// call, nor another operator on the same communicator) before every peer has read them.

#if CATLASS_ARCH == 3510
constexpr int32_t kTileM = qkvrg::kA5TileM;
#else
constexpr int32_t kTileM = qkvrg::kA3TileM;
#endif
template <int32_t TileM, int32_t TileN, int32_t TileK, bool ReferenceHeads>
class QkvgCv final {
 public:
#if CATLASS_ARCH == 3510
  using ArchTag = Catlass::Arch::Ascend950;
#else
  using ArchTag = Catlass::Arch::AtlasA2;
  using A = Catlass::Gemm::GemmType<bfloat16_t, Catlass::layout::RowMajor>;
  using B = Catlass::Gemm::GemmType<bfloat16_t, Catlass::layout::ColumnMajor>;
  using C = Catlass::Gemm::GemmType<bfloat16_t, Catlass::layout::RowMajor>;
  using L1 = Catlass::GemmShape<TileM, TileN, TileK>;
  using L0 = Catlass::GemmShape<TileM, TileN, 64>;
  using Policy = Catlass::Gemm::MmadAtlasA2Pingpong<true>;
  using Block = Catlass::Gemm::Block::BlockMmad<Policy, L1, L0, A, B, C>;
#endif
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
    int32_t world = 1;
    int32_t call_tag = 1;
    int32_t dbg_flags = 0;
    // The weight is in the fractal NZ storage (as torch_npu's npu_format_cast leaves it) rather
    // than row-major.
    bool weight_nz = false;
  };
  template <int32_t Core = g_coreType>
  CATLASS_DEVICE void operator()(const QkvLaunchParams& launch) {
    using namespace qkvrg;
    const Params p{
        launch.x, launch.weight, launch.q, launch.k, launch.gate, launch.workspace,
        launch.rows, launch.qGamma, launch.kGamma, launch.rope, launch.v, launch.rows,
        ReferenceHeads ? kReferenceQHeads : launch.qHeads,
        ReferenceHeads ? kReferenceKvHeads : launch.kvHeads,
        ReferenceHeads ? kReferenceColumns : launch.columns,
        launch.kShift, launch.worldSize, launch.call_tag, launch.dbgFlags,
        launch.weightNz != 0,
    };
    if constexpr (Core == AscendC::AIC) {
      cube(p);
    }
    if constexpr (Core == AscendC::AIV) {
      vector(p);
    }
  }

 private:
  // Match the installed MatMulV2 ShiftBlockAccess pass. The K=6144
  // reduction contains twelve 512-element outer blocks; odd logical
  // partitions reverse those blocks, preserving forward order inside each.
  CATLASS_DEVICE uint32_t native_k_order(const Params& p,
                                         int32_t row,
                                         int32_t column) {
    if (p.k_shift == 0 || p.rows >= 4096) return 0;
    int32_t index = 0;
    int32_t extent = 0;
    bool overlap = false;
    if (p.rows <= 48) {
      index = column / 448;
      extent = 23;
      overlap = index >= 21;
    } else if (p.rows == 737 || p.rows == 738) {
      index = row / 128;
      extent = 6;
      overlap = index >= 4;
    } else if (p.rows == 807 || p.rows == 808) {
      index = column / 896;
      extent = 12;
      overlap = index >= 10;
    }
    if (extent < 4 || extent > 25 || overlap) return 0;
    const uint32_t offset = (12 / (extent / 2)) * ((index / 2) % (extent / 2));
    return offset | ((index % 2) ? 256U : 0U);
  }

  // Whether any tile follows the reordered K of the installed MatMulV2 (see native_k_order). Those
  // tiles keep the ping-pong block, which reproduces that order. It reads the weight row by row,
  // so a weight in the fractal NZ storage keeps the usual order instead.
  static CATLASS_DEVICE bool ShiftedK(const Params& p) {
    return !p.weight_nz && p.k_shift != 0 &&
           (p.rows <= 48 || p.rows == 737 || p.rows == 738 || p.rows == 807 || p.rows == 808);
  }

  CATLASS_DEVICE void cube(const Params& p) {
#if CATLASS_ARCH == 3510
    if (p.weight_nz) {
      cube_tiles<TileN, true>(p);
    } else {
      cube_tiles<TileN>(p);
    }
#else
    if (ShiftedK(p)) {
      if (p.rows <= 48) {
        cube_tiles<64>(p);
      } else {
        cube_tiles<128>(p);
      }
    } else if (p.weight_nz) {
      cube_stream<true>(p);
    } else {
      cube_stream<false>(p);
    }
#endif
  }

#if CATLASS_ARCH != 3510
  // Output tiles of kStreamN columns in one stream (BlockMmadStream): A of every K stage is loaded
  // once for two 128-column accumulators, and the first stages of the next tile are on their way
  // while the current tile is still being multiplied.
  // WeightNz: the weight is in the fractal NZ storage, one plain copy per K stage lands it in L1
  // in the layout of the tile; otherwise it is row-major and every column of a K stage is a
  // separate 2 * kStreamK-byte run.
  template <bool WeightNz>
  CATLASS_DEVICE void cube_stream(const Params& p) {
    using namespace qkvrg;
    using Stream = Catlass::Gemm::Block::BlockMmadStream<
        kStreamStagesA, kStreamStagesB, WeightNz,
        Catlass::GemmShape<TileM, kStreamN, kStreamK>,
        Catlass::GemmShape<TileM, kStreamN, 64>, A, B, C>;
    using StreamTile = typename Stream::Tile;
    AscendC::GlobalTensor<bfloat16_t> workspace;
    workspace.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(p.workspace));
    const Catlass::layout::RowMajor layout_a(p.rows, 6144);
    const Catlass::layout::ColumnMajor layout_b(6144, p.projection_columns);
    const Catlass::layout::RowMajor layout_c(TileM, kStreamN);
    Stream stream(resource_, layout_a, layout_b, 6144);
    const int32_t core = AscendC::GetBlockIdx();
    const int32_t core_count = AscendC::GetBlockNum();
    const int64_t row_tiles = RowTiles(p);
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
      // The accumulators go into this tile's slot: wait until both Vector subcores have copied
      // the tile that was stored there out.
      AscendC::CrossCoreWaitFlag(2 + slot);
      stream.Store(tile, workspace[(core * 2 + slot) * TileM * kStreamN], layout_c);
      AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(slot);
    }
    AscendC::CrossCoreWaitFlag(2);
    AscendC::CrossCoreWaitFlag(3);
    AscendC::PipeBarrier<PIPE_ALL>();
  }

  // Output tile `task` of a kStreamN stream: its operands and valid extents.
  template <class StreamTile>
  static CATLASS_DEVICE StreamTile StreamTileOf(const Params& p, int64_t task,
                                                 int32_t column_tiles) {
    using namespace qkvrg;
    const int32_t row = static_cast<int32_t>((task / column_tiles) * TileM);
    const int32_t column = static_cast<int32_t>((task % column_tiles) * kStreamN);
    StreamTile tile{};
    tile.a = p.x + static_cast<int64_t>(row) * 6144 * sizeof(bfloat16_t);
    tile.b = p.w + static_cast<int64_t>(column) * 6144 * sizeof(bfloat16_t);
    tile.column = column;
    tile.rows = p.rows - row < TileM ? p.rows - row : TileM;
    tile.columns = p.projection_columns - column < kStreamN ? p.projection_columns - column
                                                            : kStreamN;
    return tile;
  }

#endif

  // Tiles of the K order of the installed MatMulV2, one 128-column tile per task.
  template <int32_t ComputeN, bool WeightNz = false>
  CATLASS_DEVICE void cube_tiles(const Params& p) {
#if CATLASS_ARCH == 3510
    qkvrg::QkvProjectionA5<TileM, TileN, TileK, WeightNz> block(resource_);
    const int32_t weight_cols =
        (p.q_heads + 2 * p.kv_heads) * qkvrg::kHeadDim + p.q_heads;
#else
    using NativeL1 = Catlass::GemmShape<TileM, ComputeN, TileK>;
    using NativeL0 = Catlass::GemmShape<TileM, ComputeN, 64>;
    using NativeBlock =
        Catlass::Gemm::Block::BlockMmad<Policy, NativeL1, NativeL0, A, B, C>;
    NativeBlock block(resource_);
#endif
    AscendC::GlobalTensor<bfloat16_t> x, w, workspace;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.x));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.w));
    workspace.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(p.workspace));
    const int32_t core = AscendC::GetBlockIdx();
    const int32_t core_count = AscendC::GetBlockNum();
    const int64_t row_tiles = RowTiles(p);
    const int32_t column_tiles = (p.projection_columns + TileN - 1) / TileN;
#if CATLASS_ARCH != 3510
    const Catlass::layout::RowMajor layout_a(p.rows, 6144);
    const Catlass::layout::ColumnMajor layout_b(6144, p.projection_columns);
    const Catlass::layout::RowMajor layout_c(TileM, TileN);
#endif
    int32_t iteration = 0;
    for (int64_t task = core; task < row_tiles * column_tiles;
         task += core_count, ++iteration) {
#if CATLASS_ARCH == 3510
      const int64_t tile_index =
          qkvrg::projection_task(task, row_tiles, column_tiles);
#else
      const int64_t tile_index = task;
#endif
      const int32_t row =
          static_cast<int32_t>((tile_index / column_tiles) * TileM);
      const int32_t column =
          static_cast<int32_t>((tile_index % column_tiles) * TileN);
      const int32_t valid_rows = (p.rows - row < TileM ? p.rows - row : TileM);
      const int32_t slot = iteration % 2;
      AscendC::CrossCoreWaitFlag(2 + slot);
      // The two 64-column Cube tiles are internal to this same mixed kernel.
      // They rejoin the original 128-column head before its Vector RMS/RoPE.
      for (int32_t inner = 0; inner < TileN; inner += ComputeN) {
        const int32_t start_column = column + inner;
        if (start_column >= p.projection_columns) break;
        const int32_t valid_cols = (p.projection_columns - start_column < ComputeN
                                        ? p.projection_columns - start_column
                                        : ComputeN);
#if CATLASS_ARCH == 3510
        block(x[static_cast<int64_t>(row) * qkvrg::kHiddenSize],
              w,
              workspace[(core * 2 + slot) * TileM * TileN + inner],
              valid_rows,
              valid_cols,
              weight_cols,
              start_column);
#else
        block(x[static_cast<int64_t>(row) * 6144],
              layout_a,
              w[static_cast<int64_t>(start_column) * 6144],
              layout_b,
              workspace[(core * 2 + slot) * TileM * TileN + inner],
              layout_c,
              Catlass::GemmCoord(valid_rows, valid_cols, 6144),
              native_k_order(p, row, start_column));
#endif
      }
      AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(slot);
    }
    AscendC::CrossCoreWaitFlag(2);
    AscendC::CrossCoreWaitFlag(3);
    AscendC::PipeBarrier<PIPE_ALL>();
  }

  // ---- all-to-all bookkeeping (Vector side only) ----

  static CATLASS_DEVICE int64_t RowTiles(const Params& p) {
    return p.rows / TileM + (p.rows % TileM != 0);
  }

  // Heads this rank keeps after the all-to-all, i.e. per peer and plane.
  static CATLASS_DEVICE int32_t QueryLocal(const Params& p) { return p.q_heads / p.world; }
  static CATLASS_DEVICE int32_t KvLocal(const Params& p) { return p.kv_heads / p.world; }

  // Bytes one row of one peer's slot occupies: its Q planes and its K and V planes.
  static CATLASS_DEVICE int64_t SlotRowBytes(const Params& p) {
    return static_cast<int64_t>(QueryLocal(p) + 2 * KvLocal(p)) * 128 * sizeof(bfloat16_t);
  }

  // Chunks contain whole row tiles. A5 swizzles tasks within each row group,
  // so only the last chunk may end with a partial group.
  // A peer's slot is indexed by its rank (see StoreHead), so the range covers
  // world-size slots although this rank's own slot stays unused. Returns 0 when
  // even kMaxChunks chunks do not fit. The caller checks for this before
  // writing any data.
  CATLASS_DEVICE int32_t PlanChunks(const Params& p) {
#if CATLASS_ARCH == 3510
    const int64_t tiles = RowTiles(p);
    const int64_t slot_bytes =
        static_cast<int64_t>(p.world) * TileM * SlotRowBytes(p);
    const int64_t limit = window_.capacity() / slot_bytes;
    const int64_t per_chunk =
        limit >= tiles ? tiles : limit / qkvrg::kRowGroup * qkvrg::kRowGroup;
    if (per_chunk == 0 || tiles > kMaxChunks * per_chunk) return 0;
    tiles_per_chunk_ = static_cast<int32_t>(per_chunk);
    return static_cast<int32_t>((tiles + per_chunk - 1) / per_chunk);
#else
    const int64_t tiles = RowTiles(p);
    const int64_t capacity = static_cast<int64_t>(window_.capacity());
    for (int32_t chunks = 1; chunks <= kMaxChunks; ++chunks) {
      const int64_t largest = (tiles + chunks - 1) / chunks * TileM;
      if (static_cast<int64_t>(p.world) * largest * SlotRowBytes(p) <= capacity) {
        return chunks;
      }
    }
    return 0;
#endif
  }

  CATLASS_DEVICE int32_t ChunkRow0(int32_t chunk) const {
    return chunk * tiles_per_chunk_ * TileM;
  }

  // Rows of chunk `chunk`; the last tile of the last chunk may be partial.
  CATLASS_DEVICE int32_t ChunkRows(const Params& p, int32_t chunk) const {
    const int64_t limit = static_cast<int64_t>(chunk + 1) * tiles_per_chunk_;
    const int64_t end_tile = limit < RowTiles(p) ? limit : RowTiles(p);
    const int64_t end = end_tile * TileM;
    return static_cast<int32_t>((end < p.rows ? end : p.rows) - ChunkRow0(chunk));
  }

  // Elements of one peer's slot in a chunk: all planes back to back.
  CATLASS_DEVICE int64_t SlotElements(const Params& p, int32_t chunk) const {
    return static_cast<int64_t>(ChunkRows(p, chunk)) *
           static_cast<int64_t>(QueryLocal(p) + 2 * KvLocal(p)) * 128;
  }

  // Resident plan (see the class comment): possible when the slots of a whole call fit into the
  // window at once; the call then gets up to kResidentChunks chunks. Sets the chunking and the
  // peer whose chunks this block copies out.
  CATLASS_DEVICE bool PlanResident(const Params& p) {
    const int64_t tiles = RowTiles(p);
    if (static_cast<int64_t>(p.world) * tiles * TileM * SlotRowBytes(p) > window_.capacity()) {
      return false;
    }
    chunk_count_ = tiles < kResidentChunks ? static_cast<int32_t>(tiles) : kResidentChunks;
    tiles_per_chunk_ = static_cast<int32_t>((tiles + chunk_count_ - 1) / chunk_count_);
    // The rounding up may leave the last of those chunks without a tile: five tiles in four chunks
    // give two tiles per chunk, which three chunks hold. Every announced chunk has rows.
    chunk_count_ = static_cast<int32_t>((tiles + tiles_per_chunk_ - 1) / tiles_per_chunk_);
    source_ = window_.index() % (p.world - 1);
    return true;
  }

  // First element of the chunk slots in a window: the slots of the chunks before `chunk` in the
  // resident plan, where every chunk of the call keeps its own slots until it has been copied
  // out; without it every chunk reuses the first slots.
  CATLASS_DEVICE int64_t Slots0(const Params& p, int32_t chunk) const {
    int64_t offset = 0;
    if (!resident_) {
      return offset;
    }
    for (int32_t c = 0; c < chunk; ++c) {
      offset += static_cast<int64_t>(p.world) * SlotElements(p, c);
    }
    return offset;
  }

  // First plane of a head kind inside a slot: the Q planes, then the K planes, then the V planes.
  static CATLASS_DEVICE int32_t FirstPlane(const Params& p, HeadKind kind) {
    return kind == HeadKind::kQuery ? 0
           : kind == HeadKind::kKey  ? QueryLocal(p)
                                     : QueryLocal(p) + KvLocal(p);
  }

  // Units of one peer in a chunk: one 64-row group of each plane kind (Q, K or V).
  CATLASS_DEVICE int64_t UnitsPerPeer(const Params& p, int32_t chunk) const {
    return static_cast<int64_t>((ChunkRows(p, chunk) + kSubTileRows - 1) / kSubTileRows) * 3;
  }

  // Copies one unit of chunk `chunk` of peer `peer` (counted without this rank) from this rank's
  // window into the output tensors. A unit is one 64-row group of one plane kind (Q, K or V);
  // `unit / 3` is the row group and `unit % 3` the kind, both counted within that peer. The Q
  // planes of a row group are interleaved into the [row, head, dim] layout on the way out.
  CATLASS_DEVICE void CopyUnit(const Params& p, int32_t chunk, int64_t unit, int32_t peer) {
    const int32_t query_local = QueryLocal(p);
    const int32_t kv_local = KvLocal(p);
    const int32_t rows = ChunkRows(p, chunk);
    const int64_t slot = SlotElements(p, chunk);
    AscendC::GlobalTensor<bfloat16_t> window;
    window.SetGlobalBuffer(window_.DataWindow(window_.rank()));
    auto planes = resource_.ubBuf.template GetBufferByByte<bfloat16_t>(0);
    constexpr int32_t plane_elements = kSubTileRows * 128;
    const int32_t kind = static_cast<int32_t>(unit % 3);
    const int64_t group = unit / 3;
    // Peers are enumerated without this rank.
    const int32_t source = peer >= rank_ ? static_cast<int32_t>(peer) + 1 : static_cast<int32_t>(peer);
    const int32_t row = static_cast<int32_t>(group) * kSubTileRows;
    const int32_t count_rows = rows - row < kSubTileRows ? rows - row : kSubTileRows;
    const int32_t heads = kind == 0 ? query_local : kv_local;
    const int64_t source_base =
        Slots0(p, chunk) + static_cast<int64_t>(source) * slot +
        static_cast<int64_t>(FirstPlane(p, static_cast<HeadKind>(kind))) * rows * 128 +
        static_cast<int64_t>(row) * 128;
    AscendC::GlobalTensor<bfloat16_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
        kind == 0 ? p.qk : kind == 1 ? p.v : p.prepared_v));
    const int64_t out_row = static_cast<int64_t>(source) * p.rows + ChunkRow0(chunk) + row;
    const int64_t row_elements = static_cast<int64_t>(heads) * 128;
    const AscendC::DataCopyParams load{static_cast<uint16_t>(count_rows), 8, 0, 0};
    const AscendC::DataCopyParams store{
        static_cast<uint16_t>(count_rows), 8, 0, static_cast<uint16_t>((heads - 1) * 8)};
    // At most six 16 KB planes in UB at a time (a peer owns up to 24 Q planes at world size 2).
    for (int32_t base = 0; base < heads; base += kMaxPlanes) {
      const int32_t batch = heads - base < kMaxPlanes ? heads - base : kMaxPlanes;
      for (int32_t plane = 0; plane < batch; ++plane) {
        AscendC::DataCopy(planes[plane * plane_elements],
                          window[source_base + static_cast<int64_t>(base + plane) * rows * 128],
                          load);
      }
      AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID6);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID6);
      for (int32_t plane = 0; plane < batch; ++plane) {
        AscendC::DataCopy(output[out_row * row_elements +
                                 static_cast<int64_t>(base + plane) * 128],
                          planes[plane * plane_elements], store);
      }
      AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID6);
      AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID6);
    }
  }

  // Copies one chunk of every peer's slot from this rank's window into the output tensors, the
  // units dealt over the Vector blocks: `unit` runs over [peer][row group][kind].
  CATLASS_DEVICE void StageChunk(const Params& p, int32_t chunk) {
    const int64_t groups = UnitsPerPeer(p, chunk) / 3;
    const int64_t units = static_cast<int64_t>(p.world - 1) * UnitsPerPeer(p, chunk);
    for (int64_t unit = window_.index(); unit < units; unit += window_.count()) {
      CopyUnit(p, chunk, unit % (3 * groups), static_cast<int32_t>(unit / (3 * groups)));
    }
    AscendC::PipeBarrier<PIPE_ALL>();
  }

  // Resident plan: after the MTE3 pipe has carried this block's writes of the current chunk into
  // the peers' windows, announces the chunk to every peer.
  CATLASS_DEVICE void PublishChunk(const Params& p) {
    window_.Mark(1, chunk_);
    AscendC::PipeBarrier<PIPE_ALL>();
    // The writes into the peers' windows for this chunk were issued on MTE3: wait until that
    // pipe has carried them out. The tokens then follow them on the same pipe.
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID7);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID7);
    auto tokens = resource_.ubBuf.template GetBufferByByte<int32_t>(kTokenUbBytes);
    window_.PublishTokens(qkva2a::TokenKind::kData, chunk_, tokens);
    window_.Mark(2, chunk_);
  }

  // Resident plan: the units of chunk `chunk` of this block's peer that this block copies out,
  // a contiguous share of them so that the copy can go in several visits. Empty when the peer
  // has fewer units than the blocks on it share.
  CATLASS_DEVICE void UnitRange(const Params& p, int32_t chunk, int64_t& first,
                                int64_t& past) const {
    const int32_t peers = p.world - 1;
    const int64_t units = UnitsPerPeer(p, chunk);
    const int32_t share = (window_.count() - 1 - source_) / peers + 1;  // blocks on this peer
    const int64_t length = (units + share - 1) / share;
    first = (window_.index() / peers) * length;
    if (first > units) {
      first = units;
    }
    past = first + length;
    if (past > units) {
      past = units;
    }
  }

  // Resident plan: copies out the arrived chunks of this block's peer, at most `budget` units on
  // this visit, and returns; with `wait` it stays until every chunk is out. A chunk goes back to
  // its producer as soon as this block's share of it has left the window.
  CATLASS_DEVICE void CopyArrived(const Params& p, bool wait, int64_t budget) {
    auto tokens = resource_.ubBuf.template GetBufferByByte<int32_t>(kTokenUbBytes);
    // The planes of the copy-out go where the tile buffers were.
    AscendC::PipeBarrier<PIPE_ALL>();
    while (copied_ < chunk_count_) {
      if (unit_ == unit_past_) {
        if (staging_) {
          staging_ = false;
          // The last unit's loads and stores have been waited for: tell the peers.
          window_.PublishTokens(qkva2a::TokenKind::kConsumed, copied_, tokens);
          ++copied_;
          continue;
        }
        if (!window_.TokensIn(qkva2a::TokenKind::kData, copied_, source_, tokens)) {
          if (!wait) {
            return;
          }
          continue;
        }
        window_.Mark(3, copied_);
        staging_ = true;
        UnitRange(p, copied_, unit_, unit_past_);
        if (unit_ == unit_past_) {
          // Nothing of this chunk falls to this block: it is through with the chunk as it is,
          // and the next pass tells the peer so.
          continue;
        }
      }
      if (budget <= 0) {
        return;
      }
      --budget;
      CopyUnit(p, copied_, unit_, source_);
      ++unit_;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
  }

  // Resident plan: the end of the call. Every peer must have read this rank's slots before
  // anything else (the next call, or another operator on the same communicator) writes into
  // them. The consumed tokens of the last chunk stand for the others: the blocks copy the
  // chunks out in order.
  CATLASS_DEVICE void FinishResident(const Params& p) {
    window_.Mark(4, chunk_count_ - 1);
    auto tokens = resource_.ubBuf.template GetBufferByByte<int32_t>(0);
    window_.WaitTokens(qkva2a::TokenKind::kConsumed, chunk_count_ - 1, tokens);
    window_.Mark(6, chunk_count_ - 1);
  }

  // Closes the current chunk: publishes this rank's data tokens for it, waits until the peers'
  // data for it is in this rank's window, copies it out, then publishes this rank's consumed
  // tokens and waits until every peer has done the same, so that the slots can be overwritten.
  // Every Vector block calls it once per chunk, in chunk order.
  CATLASS_DEVICE void FinishChunk(const Params& p) {
    if (!comm_) return;
    window_.Mark(1, chunk_);
    AscendC::PipeBarrier<PIPE_ALL>();
    // The writes into the peers' windows for this chunk were issued on MTE3: wait until that
    // pipe has carried them out. The tokens then follow them on the same pipe.
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID7);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID7);
    auto tokens = resource_.ubBuf.template GetBufferByByte<int32_t>(0);
    window_.PublishTokens(qkva2a::TokenKind::kData, chunk_, tokens);
    window_.Mark(2, chunk_);
    window_.WaitTokens(qkva2a::TokenKind::kData, chunk_, tokens);
    window_.Mark(3, chunk_);
    AscendC::PipeBarrier<PIPE_ALL>();
    StageChunk(p, chunk_);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID7);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID7);
    window_.Mark(4, chunk_);
    // The chunk is out of this rank's window: tell the peers, and wait until they have
    // copied this rank's data out of their windows before the slots are reused.
    AscendC::PipeBarrier<PIPE_ALL>();
    window_.PublishTokens(qkva2a::TokenKind::kConsumed, chunk_, tokens);
    window_.Mark(5, chunk_);
    window_.WaitTokens(qkva2a::TokenKind::kConsumed, chunk_, tokens);
    window_.Mark(6, chunk_);
  }

  // Writes one finished head tile (`rows` x 128, rows contiguous in `source`) for the head
  // `head` of kind `kind` starting at global row `row`: to this rank's output when this rank
  // owns the head, otherwise into the owner's window, as one contiguous plane segment.
  CATLASS_DEVICE void StoreHead(const Params& p,
                                HeadKind kind,
                                int32_t head,
                                const AscendC::LocalTensor<bfloat16_t>& source,
                                int32_t row,
                                int32_t rows) {
    const int32_t kv_local = KvLocal(p);
    const int32_t per_group = p.q_heads / p.kv_heads;
    int32_t owner;
    int32_t local;
    if (kind == HeadKind::kQuery) {
      // Q heads of one KV group travel together: heads [group * R, (group + 1) * R).
      const int32_t group = head / per_group;
      owner = group / kv_local;
      local = (group % kv_local) * per_group + head % per_group;
    } else {
      owner = head / kv_local;
      local = head % kv_local;
    }
    const int32_t heads = kind == HeadKind::kQuery ? QueryLocal(p) : kv_local;
    AscendC::GlobalTensor<bfloat16_t> output;
    int64_t offset;
    uint16_t stride;
    if (owner == rank_ || !comm_) {
      if (owner != rank_) return;
      output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
          kind == HeadKind::kQuery ? p.qk : kind == HeadKind::kKey ? p.v : p.prepared_v));
      offset = (static_cast<int64_t>(rank_) * p.rows + row) * heads * 128 +
               static_cast<int64_t>(local) * 128;
      stride = static_cast<uint16_t>((heads - 1) * 8);
    } else {
      __gm__ bfloat16_t* peer = window_.DataWindow(owner);
      if (peer == nullptr) return;
      output.SetGlobalBuffer(peer);
      // This rank's slot of the owner's window, the head's plane, the row inside the chunk.
      offset = Slots0(p, chunk_) + static_cast<int64_t>(rank_) * SlotElements(p, chunk_) +
               static_cast<int64_t>(FirstPlane(p, kind) + local) * ChunkRows(p, chunk_) * 128 +
               static_cast<int64_t>(row - ChunkRow0(chunk_)) * 128;
      stride = 0;
    }
    const AscendC::DataCopyParams copy{static_cast<uint16_t>(rows), 8, 0, stride};
    AscendC::DataCopy(output[offset], source, copy);
  }

  CATLASS_DEVICE void vector(const Params& p) {
    using namespace qkvrg;
    constexpr int32_t half_rows = TileM / 2;
    // Columns of one Cube tile: kStreamN when the Cube streams (its accumulators of 128 columns
    // lie side by side in the workspace tile and in UB), otherwise TileN.
#if CATLASS_ARCH == 3510
    constexpr int32_t tile_n = TileN;
#else
    const int32_t tile_n = ShiftedK(p) ? TileN : kStreamN;
#endif
    const int32_t parts = tile_n / TileN;
    auto tile = resource_.ubBuf.template GetBufferByByte<bfloat16_t>(0);
    const int32_t tile_bytes = half_rows * tile_n * sizeof(bfloat16_t);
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
    gate.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.gate));
    const int32_t core = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
    const int32_t subcore = AscendC::GetSubBlockIdx();
    const int32_t core_count = AscendC::GetBlockNum();
    const int32_t column_tiles = (p.projection_columns + tile_n - 1) / tile_n;
    const int32_t gate_start = (p.q_heads + 2 * p.kv_heads) * 128;
    constexpr int32_t block_elements = 32 / sizeof(bfloat16_t);
    const int32_t gate_stride = (p.q_heads + block_elements - 1) / block_elements * block_elements;
    const int64_t row_tiles = RowTiles(p);
    const int64_t tasks = row_tiles * column_tiles;

    // Window capacity and peer addresses are only available at runtime.
    comm_ = window_.Init(p.call_tag);
    window_.set_bounded((p.dbg_flags & kDbgBoundedWait) != 0);
    if ((p.dbg_flags & kDbgProgress) != 0) {
      window_.set_progress(p.gate);
    }
    window_.Mark(7, 0);
    if (comm_ && window_.ranks() != p.world) {
      comm_ = false;
    }
    rank_ = comm_ ? window_.rank() : 0;
    chunk_count_ = comm_ ? PlanChunks(p) : 0;
    if (chunk_count_ == 0) {
#if CATLASS_ARCH == 3510
      // Invalid A5 windows must not leave a partially populated output.
      AscendC::Trap();
      return;
#else
      // Keep the existing A3 local-only behavior for an unusable window.
      comm_ = false;
      rank_ = 0;
      chunk_count_ = 1;
      tiles_per_chunk_ = static_cast<int32_t>(row_tiles);
    } else {
      tiles_per_chunk_ = static_cast<int32_t>((row_tiles + chunk_count_ - 1) / chunk_count_);
#endif
    }
#if CATLASS_ARCH != 3510
    resident_ = comm_ && kResidentPlan && PlanResident(p);
#endif
    if ((p.dbg_flags & kDbgDumpContext) != 0 && AscendC::GetBlockIdx() == 0) {
      window_.DumpContext(p.gate);
    }

    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(2);
    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(3);
    int32_t iteration = 0;
    chunk_ = 0;
    for (int64_t task = core; task < tasks; task += core_count, ++iteration) {
      // Close every chunk that ends before this task's row tile.
      while (chunk_ + 1 < chunk_count_ &&
             task / column_tiles >= static_cast<int64_t>(chunk_ + 1) * tiles_per_chunk_) {
        if (resident_) {
          PublishChunk(p);
        } else {
          FinishChunk(p);
        }
        ++chunk_;
      }
#if CATLASS_ARCH == 3510
      const int64_t tile_index =
          qkvrg::projection_task(task, row_tiles, column_tiles);
#else
      const int64_t tile_index = task;
#endif
      const int32_t row =
          static_cast<int32_t>((tile_index / column_tiles) * TileM) +
          subcore * half_rows;
      const int32_t tile_column =
          static_cast<int32_t>((tile_index % column_tiles) * tile_n);
      const int32_t valid_rows =
          (p.rows <= row
               ? 0
               : (p.rows - row < half_rows ? p.rows - row : half_rows));
      const int32_t slot = iteration % 2;
      // Resident plan, between two tiles: whatever has arrived of this block's peer's chunks goes
      // out now, a few units at a time. A chunk is looked for only once this block has announced
      // its own part of it; the peers are never much further ahead.
      if (resident_ && chunk_ > copied_) {
        CopyArrived(p, false, kCopyUnitsPerVisit);
      }
      AscendC::CrossCoreWaitFlag(slot);
      // The preceding epilogue/output must finish before this UB tile is
      // reused.
      AscendC::PipeBarrier<PIPE_ALL>();
      // Every 128-column part of the Cube tile gets its own place in UB.
      for (int32_t part = 0; part < parts; ++part) {
        const int32_t column = tile_column + part * TileN;
        if (valid_rows <= 0 || column >= p.projection_columns) {
          continue;
        }
        // The Cube writes rows tile_n wide: a part starts at its column of the row.
        const int64_t offset =
            (core * 2 + slot) * TileM * tile_n + subcore * half_rows * tile_n +
            part * TileN;
        const int32_t width = column >= gate_start ? p.q_heads : TileN;
        if (width % block_elements == 0) {
          const AscendC::DataCopyParams copy{
              static_cast<uint16_t>(valid_rows),
              static_cast<uint16_t>(width / block_elements),
              static_cast<uint16_t>((tile_n - width) / block_elements),
              0};
          AscendC::DataCopy(tile[part * half_rows * TileN], workspace[offset], copy);
        } else {
          // GM rows are tile_n wide. In UB, each gate row occupies just
          // its actual width rounded up to one 32-byte DMA alignment.
          const AscendC::DataCopyExtParams copy{
              static_cast<uint16_t>(valid_rows),
              static_cast<uint32_t>(width * sizeof(bfloat16_t)),
              static_cast<uint32_t>((tile_n - width) * sizeof(bfloat16_t)),
              0,
              0};
          const AscendC::DataCopyPadExtParams<bfloat16_t> pad{
              true, 0, static_cast<uint8_t>(gate_stride - width), 0};
          AscendC::DataCopyPad(tile[part * half_rows * TileN], workspace[offset], copy, pad);
        }
      }
      AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
      // Release only after both Vector subcores have copied their rows.
      AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(2 + slot);
      for (int32_t part = 0; part < parts; ++part) {
        const int32_t column = tile_column + part * TileN;
        if (valid_rows <= 0 || column >= p.projection_columns) {
          continue;
        }
        const auto head = tile[part * half_rows * TileN];
        if (column < gate_start) {
          const int32_t kv_column = column / 128 - p.q_heads;
          if (column < p.q_heads * 128 || kv_column % 2 == 0) {
            prepare_head(p, head, row, valid_rows, column);
          } else {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            StoreHead(p, HeadKind::kValue, kv_column / 2, head, row, valid_rows);
          }
        } else {
          const uint32_t count = valid_rows * gate_stride;
          AscendC::Cast(value, head, AscendC::RoundMode::CAST_NONE, count);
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
          // The context dump (XLLM_QKV_A2A_DBG bit 0) owns the first 64 gate rows.
          const int32_t gate_row =
              (p.dbg_flags & kDbgDumpContext) != 0 ? row + 64 : row;
          if (gate_row + valid_rows <= p.rows) {
            AscendC::DataCopyPad(
                gate[static_cast<int64_t>(gate_row) * p.q_heads], sigmoid, copy);
          }
        }
      }
    }
    // The last chunk, and any chunk that held no task of this block.
    for (; chunk_ < chunk_count_; ++chunk_) {
      if (resident_) {
        PublishChunk(p);
      } else {
        FinishChunk(p);
      }
    }
    if (resident_) {
      CopyArrived(p, true, static_cast<int64_t>(1) << 60);
      FinishResident(p);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    window_.Mark(8, 0);
    if ((p.dbg_flags & kDbgDumpContext) != 0 && AscendC::GetBlockIdx() == 0) {
      window_.DumpCallInfo(p.gate);
    }
  }
  // Batch 32 rows: reduce and broadcast entirely on Vector, with no scalar
  // GetValue rendezvous. Only sample boundaries split the final DMA stores.
  CATLASS_DEVICE void prepare_head(const Params& p,
                                   const AscendC::LocalTensor<bfloat16_t>& tile,
                                   int32_t row,
                                   int32_t rows,
                                   int32_t column) {
#if CATLASS_ARCH == 3510
    const bool is_query = column < p.q_heads * 128;
    const int32_t head =
        is_query ? column / 128 : (column / 128 - p.q_heads) / 2;
    auto output = qkvrg::prepare_a5<TileM / 2>(
        resource_, tile, p.freqs, is_query ? p.qw : p.kw, row, rows);
    StoreHead(p,
              is_query ? HeadKind::kQuery : HeadKind::kKey,
              head,
              output,
              row,
              rows);
#else
    constexpr int32_t batch = 32;
    constexpr int32_t count = batch * 128;
    constexpr int32_t plane = batch * 64;
    constexpr int32_t base = 32768;
    auto value = resource_.ubBuf.template GetBufferByByte<float>(base);
    auto squares =
        resource_.ubBuf.template GetBufferByByte<float>(base + 16384);
    auto frequency =
        resource_.ubBuf.template GetBufferByByte<float>(base + 32768);
    auto frequency_bf16 =
        resource_.ubBuf.template GetBufferByByte<bfloat16_t>(base + 49152);
    auto normalized =
        resource_.ubBuf.template GetBufferByByte<bfloat16_t>(base + 57344);
    auto products =
        resource_.ubBuf.template GetBufferByByte<float>(base + 65536);
    auto rounded =
        resource_.ubBuf.template GetBufferByByte<bfloat16_t>(base + 98304);
    auto output =
        resource_.ubBuf.template GetBufferByByte<bfloat16_t>(base + 114688);
    auto weight_bf16 =
        resource_.ubBuf.template GetBufferByByte<bfloat16_t>(base + 122880);
    auto weight =
        resource_.ubBuf.template GetBufferByByte<float>(base + 123136);
    auto sum = resource_.ubBuf.template GetBufferByByte<float>(base + 123648);
    auto ones = resource_.ubBuf.template GetBufferByByte<float>(base + 123904);
    auto inverse =
        resource_.ubBuf.template GetBufferByByte<float>(base + 124160);
    AscendC::GlobalTensor<bfloat16_t> weights;
    weights.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
        column < p.q_heads * 128 ? p.qw : p.kw));
    AscendC::GlobalTensor<float> frequencies;
    frequencies.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.freqs));
    AscendC::DataCopy(weight_bf16, weights, 128);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(weight, weight_bf16, AscendC::RoundMode::CAST_NONE, 128);
    AscendC::Duplicate(ones, 1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    for (int32_t local_row = 0; local_row < rows; local_row += batch) {
      AscendC::PipeBarrier<PIPE_ALL>();
      const int32_t active =
          rows - local_row < batch ? rows - local_row : batch;
      AscendC::DataCopy(
          frequency,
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
      AscendC::Add<float, true>(
          squares,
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
      AscendC::Mul<float, true>(
          products,
          value,
          frequency,
          static_cast<uint64_t>(64),
          batch,
          AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
      AscendC::Mul<float, true>(
          products[plane],
          value[64],
          frequency[64],
          static_cast<uint64_t>(64),
          batch,
          AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
      AscendC::Mul<float, true>(
          products[2 * plane],
          value[64],
          frequency,
          static_cast<uint64_t>(64),
          batch,
          AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
      AscendC::Mul<float, true>(
          products[3 * plane],
          value,
          frequency[64],
          static_cast<uint64_t>(64),
          batch,
          AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Cast(
          rounded, products, AscendC::RoundMode::CAST_RINT, 4 * plane);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Cast(
          products, rounded, AscendC::RoundMode::CAST_NONE, 4 * plane);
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
      const bool is_query = column < p.q_heads * 128;
      StoreHead(p,
                is_query ? HeadKind::kQuery : HeadKind::kKey,
                is_query ? column / 128 : (column / 128 - p.q_heads) / 2,
                output,
                row + local_row,
                active);
    }
#endif
    AscendC::PipeBarrier<PIPE_ALL>();
  }
  Catlass::Arch::Resource<ArchTag> resource_;
  qkva2a::Window window_;
  // All-to-all state of this Vector block, set at the start of vector().
  bool comm_ = false;
  int32_t rank_ = 0;
  int32_t chunk_ = 0;
  int32_t chunk_count_ = 1;
  int32_t tiles_per_chunk_ = 0;
  // Resident plan (see the class comment).
  bool resident_ = false;
  int32_t source_ = 0;   // the peer whose chunks this block copies out
  int32_t copied_ = 0;   // chunks of the peer that are out
  bool staging_ = false; // the units of chunk `copied_` are being copied out
  int64_t unit_ = 0;     // the next unit of that copy-out ...
  int64_t unit_past_ = 0;  // ... and the end of this block's range of units
};
}  // namespace

extern "C" __global__ __aicore__ void qkv_projection_rmsnorm_rope_gate_alltoall(
    GM_ADDR x, GM_ADDR weight, GM_ADDR qGamma, GM_ADDR kGamma, GM_ADDR rope,
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gate, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA(data, tiling);
    using namespace qkvrg;
    QkvLaunchParams params{
        x, weight, q, k, v, gate, AscendC::GetUserWorkspace(workspace),
        qGamma, kGamma, rope, data.rows,
        data.qHeads, data.kvHeads, data.columns, data.kShift,
        data.worldSize, data.call_tag, data.dbgFlags, data.weightNz,
    };
    // Preserve fixed strides and the aligned gate transfer for the common
    // 48Q/16KV shape, with a separate dynamic instantiation for other heads.
    if (data.columns == kReferenceColumns) {
        QkvgCv<kTileM, kTileN, kTileK, true> kernel;
        kernel(params);
    } else {
        QkvgCv<kTileM, kTileN, kTileK, false> kernel;
        kernel(params);
    }
}

// The generated mixed-kernel wrapper calls matmul::clearWorkspace.
#include "lib/matmul_intf.h"
