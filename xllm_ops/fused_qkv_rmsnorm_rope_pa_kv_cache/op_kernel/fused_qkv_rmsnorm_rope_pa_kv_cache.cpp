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
#include "fused_qkv_rmsnorm_rope_pa_kv_cache_common.h"

#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "kernel_utils/block/block_mmad_pingpong_tla_multi.hpp"

namespace {
struct FqrrLaunchParams {
  GM_ADDR x;
  GM_ADDR weight;
  GM_ADDR qGamma;
  GM_ADDR kGamma;
  GM_ADDR cosSinCache;
  GM_ADDR positions;
  GM_ADDR qBias;
  GM_ADDR kBias;
  GM_ADDR slotMapping;
  GM_ADDR keyCache;
  GM_ADDR valueCache;
  GM_ADDR q;
  GM_ADDR k;
  GM_ADDR v;
  GM_ADDR keyCacheOut;
  GM_ADDR valueCacheOut;
  GM_ADDR workspace;
  int32_t rows;
  int32_t hiddenSize;
  int32_t qHeads;
  int32_t kvHeads;
  int32_t ropeDim;
  int32_t hasBias;
  int32_t columns;
  int32_t hasCache;
  int32_t slotDtype;
  int64_t totalSlots;
  int32_t cacheRowElements;
};

// Tile scheduling: group column tiles into blocks of 8 so the 32 cores working
// on a contiguous window of tasks share 4 row tiles and 8 column tiles in L2
// (working set ~24MB) instead of streaming the whole weight and x matrices.
constexpr int32_t kColGroup = 8;

struct TaskCoord {
  int32_t row_tile;
  int32_t column_tile;
};

CATLASS_DEVICE TaskCoord MapTask(int64_t task, int64_t row_tiles,
                                 int32_t column_tiles) {
  int64_t rem = task;
  for (int32_t group = 0; group < column_tiles; group += kColGroup) {
    const int32_t width =
        (column_tiles - group < kColGroup ? column_tiles - group : kColGroup);
    const int64_t group_tasks = row_tiles * width;
    if (rem < group_tasks) {
      return {static_cast<int32_t>(rem / width),
              group + static_cast<int32_t>(rem % width)};
    }
    rem -= group_tasks;
  }
  return {0, 0};
}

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

// Fused bias + RMSNorm + RoPE for rope_dim == 128: one VF invocation per
// batch instead of ~20 separate vector API launches per head.
template <bool HAS_BIAS>
__simd_vf__ void QkNormRope128VF(__ubuf__ bfloat16_t* tile,
                                 __ubuf__ float* freq,
                                 __ubuf__ bfloat16_t* gamma,
                                 __ubuf__ bfloat16_t* bias,
                                 __ubuf__ bfloat16_t* output,
                                 uint32_t active) {
  using namespace AscendC::MicroAPI;
  MaskReg mask_all = CreateMask<float, MaskPattern::ALL>();
  MaskReg mask_one = CreateMask<float, MaskPattern::VL1>();

  RegTensor<float> gamma_lo, gamma_hi;
  {
    RegTensor<bfloat16_t> g_lo, g_hi;
    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(g_lo, gamma);
    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(g_hi, gamma + 64);
    Cast<float, bfloat16_t, kBf16ToF32>(gamma_lo, g_lo, mask_all);
    Cast<float, bfloat16_t, kBf16ToF32>(gamma_hi, g_hi, mask_all);
  }
  RegTensor<float> bias_lo, bias_hi;
  if constexpr (HAS_BIAS) {
    RegTensor<bfloat16_t> b_lo, b_hi;
    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(b_lo, bias);
    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(b_hi, bias + 64);
    Cast<float, bfloat16_t, kBf16ToF32>(bias_lo, b_lo, mask_all);
    Cast<float, bfloat16_t, kBf16ToF32>(bias_hi, b_hi, mask_all);
  }
  RegTensor<float> one;
  Duplicate(one, 1.0f);

  for (uint32_t r = 0; r < active; ++r) {
    RegTensor<bfloat16_t> t_lo, t_hi;
    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(t_lo, tile + r * 128);
    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(t_hi, tile + r * 128 + 64);
    RegTensor<float> x_lo, x_hi;
    Cast<float, bfloat16_t, kBf16ToF32>(x_lo, t_lo, mask_all);
    Cast<float, bfloat16_t, kBf16ToF32>(x_hi, t_hi, mask_all);
    if constexpr (HAS_BIAS) {
      Add(x_lo, x_lo, bias_lo, mask_all);
      Add(x_hi, x_hi, bias_hi, mask_all);
    }
    RegTensor<float> sq_lo, sq_hi, sq, sum, inv;
    Mul(sq_lo, x_lo, x_lo, mask_all);
    Mul(sq_hi, x_hi, x_hi, mask_all);
    Add(sq, sq_lo, sq_hi, mask_all);
    Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(
        sum, sq, mask_all);
    Muls<float, float, MaskMergeMode::ZEROING>(sum, sum, 1.0f / 128.0f,
                                               mask_one);
    Adds<float, float, MaskMergeMode::ZEROING>(sum, sum, 1e-6f, mask_one);
    Sqrt(sum, sum, mask_one);
    Div(sum, one, sum, mask_one);
    Duplicate<float, HighLowPart::LOWEST, MaskMergeMode::ZEROING>(
        inv, sum, mask_all);
    Mul(x_lo, x_lo, inv, mask_all);
    Mul(x_hi, x_hi, inv, mask_all);
    Mul(x_lo, x_lo, gamma_lo, mask_all);
    Mul(x_hi, x_hi, gamma_hi, mask_all);

    RegTensor<float> cos_v, sin_v;
    LoadAlign<float, LoadDist::DIST_NORM>(cos_v, freq + r * 128);
    LoadAlign<float, LoadDist::DIST_NORM>(sin_v, freq + r * 128 + 64);
    RegTensor<float> p_lo, p_hi, out_lo, out_hi;
    Mul(p_lo, x_lo, cos_v, mask_all);
    Mul(p_hi, x_hi, sin_v, mask_all);
    Sub(out_lo, p_lo, p_hi, mask_all);
    Mul(p_lo, x_hi, cos_v, mask_all);
    Mul(p_hi, x_lo, sin_v, mask_all);
    Add(out_hi, p_lo, p_hi, mask_all);

    RegTensor<bfloat16_t> o_lo, o_hi;
    Cast<bfloat16_t, float, kF32ToBf16Rint>(o_lo, out_lo, mask_all);
    Cast<bfloat16_t, float, kF32ToBf16Rint>(o_hi, out_hi, mask_all);
    DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(output + r * 128, o_lo,
                                                   mask_all);
    DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(output + r * 128 + 64, o_hi,
                                                   mask_all);
  }
}

// Replicate one 128-float frequency row inside UB for identical positions.
// Avoids both extra GM MTE2 requests and one VF launch per repeated row.
__simd_vf__ void ReplicateRow128VF(__ubuf__ float* dst,
                                   __ubuf__ float* src,
                                   uint32_t count) {
  using namespace AscendC::MicroAPI;
  MaskReg mask_all = CreateMask<float, MaskPattern::ALL>();
  RegTensor<float> lo, hi;
  LoadAlign<float, LoadDist::DIST_NORM>(lo, src);
  LoadAlign<float, LoadDist::DIST_NORM>(hi, src + 64);
  for (uint32_t k = 0; k < count; ++k) {
    StoreAlign<float, StoreDist::DIST_NORM>(dst + k * 128, lo, mask_all);
    StoreAlign<float, StoreDist::DIST_NORM>(dst + k * 128 + 64, hi, mask_all);
  }
}

// Each Cube owns two bounded tiles, shared with its two Vector subcores.
// FIX rounds FP32 accumulators to BF16 before the Vector postprocessing.
// This preserves the rounding boundary of the separate projection.
template <int32_t TileM, int32_t TileN, int32_t TileK>
class FusedQkvCv final {
 public:
  using ArchTag = Catlass::Arch::Ascend950;
  struct Params {
    GM_ADDR x;
    GM_ADDR w;
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR workspace;
    int32_t rows;
    GM_ADDR qw;
    GM_ADDR kw;
    GM_ADDR cosSinCache;
    GM_ADDR positions;
    GM_ADDR qBias;
    GM_ADDR kBias;
    GM_ADDR slotMapping;
    GM_ADDR keyCache;
    GM_ADDR valueCache;
    GM_ADDR keyCacheOut;
    GM_ADDR valueCacheOut;
    int32_t q_heads;
    int32_t kv_heads;
    int32_t rope_dim;
    int32_t has_bias;
    int32_t projection_columns;
    int32_t hidden_size;
    int32_t has_cache;
    int32_t slot_dtype;
    int64_t total_slots;
    int32_t cache_row_elements;
  };
  template <int32_t Core = g_coreType>
  CATLASS_DEVICE void operator()(const FqrrLaunchParams& launch) {
    const Params p{
        launch.x, launch.weight, launch.q, launch.k, launch.v,
        launch.workspace,
        launch.rows, launch.qGamma, launch.kGamma, launch.cosSinCache,
        launch.positions, launch.qBias, launch.kBias,
        launch.slotMapping, launch.keyCache, launch.valueCache,
        launch.keyCacheOut, launch.valueCacheOut,
        launch.qHeads, launch.kvHeads, launch.ropeDim, launch.hasBias,
        launch.columns, launch.hiddenSize,
        launch.hasCache, launch.slotDtype, launch.totalSlots,
        launch.cacheRowElements,
    };
    if constexpr (Core == AscendC::AIC) {
      cube(p);
    }
    if constexpr (Core == AscendC::AIV) {
      vector(p);
    }
  }

 private:
  CATLASS_DEVICE void cube(const Params& p) {
    cube_tiles<TileN>(p);
  }

  template <int32_t ComputeN>
  using A5GemmBlock = Catlass::Gemm::Block::BlockMmadTla<
      Catlass::Gemm::MmadPingpongTlaMulti<Catlass::Arch::Ascend950,
                                          true,
                                          false,
                                          1,
                                          false,
                                          fqrr::kL1Stages,
                                          fqrr::kL1Stages,
                                          2,
                                          2>,
      tla::Shape<tla::Int<TileM>, tla::Int<ComputeN>, tla::Int<TileK>>,
      tla::Shape<tla::Int<TileM>, tla::Int<ComputeN>, tla::Int<64>>,
      bfloat16_t,
      bfloat16_t,
      bfloat16_t,
      void,
      Catlass::Gemm::Tile::PackedTileCopyTla<
          Catlass::Arch::Ascend950,
          bfloat16_t,
          Catlass::layout::RowMajor,
          bfloat16_t,
          Catlass::layout::ColumnMajor,
          bfloat16_t,
          Catlass::layout::RowMajor>>;

  // One arch35 (Ascend950) cube GEMM tile:
  //   C[valid_rows, valid_cols] (bf16, GM, row stride TileN)
  //     = A[valid_rows, hidden] (bf16, RowMajor)
  //     @ B[hidden, valid_cols] (bf16, ColumnMajor == w^T).
  // The block is created once per core so its L1/L0 double-buffer state and
  // event credits carry across task boundaries instead of draining each tile.
  template <int32_t ComputeN>
  CATLASS_DEVICE void gemm_a5(A5GemmBlock<ComputeN>& block,
                              AscendC::GlobalTensor<bfloat16_t>& gmA,
                              AscendC::GlobalTensor<bfloat16_t>& gmB,
                              AscendC::GlobalTensor<bfloat16_t>& gmC,
                              int32_t valid_rows,
                              int32_t valid_cols,
                              int32_t hidden) {
    auto layoutA =
        tla::MakeLayout<bfloat16_t, Catlass::layout::RowMajor>(valid_rows, hidden);
    auto layoutB = tla::MakeLayout<bfloat16_t, Catlass::layout::ColumnMajor>(
        hidden, valid_cols);
    auto layoutC =
        tla::MakeLayout<bfloat16_t, Catlass::layout::RowMajor>(TileM, TileN);
    auto tA = tla::MakeTensor(gmA[0], layoutA, Catlass::Arch::PositionGM{});
    auto tB = tla::MakeTensor(gmB[0], layoutB, Catlass::Arch::PositionGM{});
    auto tC = tla::MakeTensor(gmC[0], layoutC, Catlass::Arch::PositionGM{});
    Catlass::GemmCoord shape{static_cast<Catlass::GemmCoord::Index>(valid_rows),
                             static_cast<Catlass::GemmCoord::Index>(valid_cols),
                             static_cast<Catlass::GemmCoord::Index>(hidden)};
    auto bA = GetTile(tA, tla::MakeCoord(0, 0), tla::MakeShape(shape.m(), shape.k()));
    auto bB = GetTile(tB, tla::MakeCoord(0, 0), tla::MakeShape(shape.k(), shape.n()));
    auto bC = GetTile(tC, tla::MakeCoord(0, 0), tla::MakeShape(shape.m(), shape.n()));
    block(bA, bB, bC, shape);
  }

  static constexpr int32_t kSlots = fqrr::kWorkspaceSlots;

  template <int32_t ComputeN>
  CATLASS_DEVICE void cube_tiles(const Params& p) {
    A5GemmBlock<ComputeN> block(resource_);
    block.preSetFlags();
    AscendC::GlobalTensor<bfloat16_t> x, w, workspace;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.x));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.w));
    workspace.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(p.workspace));
    const int32_t core = AscendC::GetBlockIdx();
    const int32_t core_count = AscendC::GetBlockNum();
    const int64_t row_tiles = p.rows / TileM + (p.rows % TileM != 0);
    const int32_t column_tiles = (p.projection_columns + TileN - 1) / TileN;
    int32_t iteration = 0;
    for (int64_t task = core; task < row_tiles * column_tiles;
         task += core_count, ++iteration) {
      const TaskCoord coord = MapTask(task, row_tiles, column_tiles);
      const int32_t row = coord.row_tile * TileM;
      const int32_t column = coord.column_tile * TileN;
      const int32_t valid_rows = (p.rows - row < TileM ? p.rows - row : TileM);
      const int32_t slot = iteration % kSlots;
      // 950: mode 0x4 flags are per-subcore (id / id+16); wait both AIVs
      // to release this workspace slot before FIX writes it. The wait runs on
      // PIPE_FIX so scalar/MTE2/M can prepare the next GEMM meanwhile.
      AscendC::CrossCoreWaitFlag<0x4, PIPE_FIX>(
          static_cast<uint16_t>(kSlots + slot));
      AscendC::CrossCoreWaitFlag<0x4, PIPE_FIX>(
          static_cast<uint16_t>(kSlots + slot + 16));
      for (int32_t inner = 0; inner < TileN; inner += ComputeN) {
        const int32_t start_column = column + inner;
        if (start_column >= p.projection_columns) break;
        const int32_t valid_cols = (p.projection_columns - start_column < ComputeN
                                        ? p.projection_columns - start_column
                                        : ComputeN);
        AscendC::GlobalTensor<bfloat16_t> xTile =
            x[static_cast<int64_t>(row) * p.hidden_size];
        AscendC::GlobalTensor<bfloat16_t> wTile =
            w[static_cast<int64_t>(start_column) * p.hidden_size];
        AscendC::GlobalTensor<bfloat16_t> wsTile =
            workspace[(core * kSlots + slot) * TileM * TileN + inner];
        gemm_a5<ComputeN>(
            block, xTile, wTile, wsTile, valid_rows, valid_cols, p.hidden_size);
      }
      AscendC::PipeBarrier<PIPE_FIX>();
      AscendC::CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(slot));
      AscendC::CrossCoreSetFlag<0x4, PIPE_FIX>(
          static_cast<uint16_t>(slot + 16));
    }
    block.finalWaitFlags();
    // Drain the primed free credits (one per slot, per subcore).
    for (int32_t slot = 0; slot < kSlots; ++slot) {
      AscendC::CrossCoreWaitFlag<0x4, PIPE_S>(
          static_cast<uint16_t>(kSlots + slot));
      AscendC::CrossCoreWaitFlag<0x4, PIPE_S>(
          static_cast<uint16_t>(kSlots + slot + 16));
    }
    AscendC::PipeBarrier<PIPE_ALL>();
  }

  // UB layout for the vector stage (bytes):
  //   tile0      [0,      16384)   64 rows x 128 bf16 projection tile
  //   value      [16384,  49152)   64 x 128 f32
  //   frequency  [49152, 114688)  128 x 128 f32 cos/sin (shared across heads)
  //   products   [114688,180224)  4 x 64 x 64 f32 (also RMS squares scratch)
  //   tile1      [180224,196608)   second tile buffer (double buffering)
  //   output1    [196608,212992)   second output buffer (double buffering)
  //   output0    [212992,229376)   64 x 128 bf16
  //   small buffers [229376, 234496)
  struct VectorBuffers {
    AscendC::LocalTensor<bfloat16_t> tile;
    AscendC::LocalTensor<float> value;
    AscendC::LocalTensor<float> frequency;
    AscendC::LocalTensor<float> products;
    AscendC::LocalTensor<bfloat16_t> output;
    AscendC::LocalTensor<bfloat16_t> tile1;
    AscendC::LocalTensor<bfloat16_t> output1;
    AscendC::LocalTensor<bfloat16_t> weight_bf16;
    AscendC::LocalTensor<float> weight;
    AscendC::LocalTensor<float> sum;
    AscendC::LocalTensor<float> ones;
    AscendC::LocalTensor<float> inverse;
    AscendC::LocalTensor<int64_t> pos_buf;
    AscendC::LocalTensor<bfloat16_t> bias_bf16;
    AscendC::LocalTensor<float> bias_f32;
    AscendC::LocalTensor<bfloat16_t> gamma_q_bf16;
    AscendC::LocalTensor<bfloat16_t> gamma_k_bf16;
    AscendC::LocalTensor<int64_t> slot_i64;
    AscendC::LocalTensor<int32_t> slot_i32;
  };

  struct SyncState {
    bool tile_vec_pending[2];
    bool tile_v_pending[2];
    bool out_store_pending[2];
    bool bias_vec_pending;
    bool freq_pending;
  };

  CATLASS_DEVICE void vector(const Params& p) {
    constexpr int32_t head_blocks = TileN / 128;
    constexpr int32_t batch = 64;
    constexpr int32_t kHeadSplitMaxRows = 64;
    VectorBuffers b;
    b.tile = resource_.ubBuf.template GetBufferByByte<bfloat16_t>(0);
    b.value = resource_.ubBuf.template GetBufferByByte<float>(16384);
    b.frequency = resource_.ubBuf.template GetBufferByByte<float>(49152);
    b.products = resource_.ubBuf.template GetBufferByByte<float>(114688);
    b.output = resource_.ubBuf.template GetBufferByByte<bfloat16_t>(212992);
    b.tile1 = resource_.ubBuf.template GetBufferByByte<bfloat16_t>(180224);
    b.output1 = resource_.ubBuf.template GetBufferByByte<bfloat16_t>(196608);
    b.weight_bf16 =
        resource_.ubBuf.template GetBufferByByte<bfloat16_t>(229376);
    b.weight = resource_.ubBuf.template GetBufferByByte<float>(229632);
    b.sum = resource_.ubBuf.template GetBufferByByte<float>(230144);
    b.ones = resource_.ubBuf.template GetBufferByByte<float>(230400);
    b.inverse = resource_.ubBuf.template GetBufferByByte<float>(230656);
    b.pos_buf = resource_.ubBuf.template GetBufferByByte<int64_t>(232704);
    b.bias_bf16 =
        resource_.ubBuf.template GetBufferByByte<bfloat16_t>(233728);
    b.bias_f32 = resource_.ubBuf.template GetBufferByByte<float>(233984);
    b.gamma_q_bf16 =
        resource_.ubBuf.template GetBufferByByte<bfloat16_t>(234496);
    b.gamma_k_bf16 =
        resource_.ubBuf.template GetBufferByByte<bfloat16_t>(234752);
    b.slot_i64 = resource_.ubBuf.template GetBufferByByte<int64_t>(235008);
    b.slot_i32 = resource_.ubBuf.template GetBufferByByte<int32_t>(235008);

    AscendC::Duplicate(b.ones, 1.0f, 64);
    // Preload Q/K gamma once per kernel; the fused VF casts it in registers.
    {
      AscendC::GlobalTensor<bfloat16_t> qg, kg;
      qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.qw));
      kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.kw));
      AscendC::DataCopy(b.gamma_q_bf16, qg, 128);
      AscendC::DataCopy(b.gamma_k_bf16, kg, 128);
      AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
    }
    AscendC::GlobalTensor<bfloat16_t> workspace, q_out, k_out, v_out;
    workspace.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(p.workspace));
    q_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.q));
    k_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.k));
    v_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.v));
    const int32_t core = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
    const int32_t subcore = AscendC::GetSubBlockIdx();
    const int32_t core_count = AscendC::GetBlockNum();
    const int32_t column_tiles = (p.projection_columns + TileN - 1) / TileN;
    const int64_t row_tiles = p.rows / TileM + (p.rows % TileM != 0);
    const int64_t tasks = row_tiles * column_tiles;
    for (int32_t slot = 0; slot < kSlots; ++slot) {
      AscendC::CrossCoreSetFlag<0x4, PIPE_S>(
          static_cast<uint16_t>(kSlots + slot));
    }
    int32_t iteration = 0;
    int32_t buf_parity = 0;
    SyncState sync{{false, false}, {false, false}, {false, false}, false,
                   false};
    for (int64_t task = core; task < tasks; task += core_count, ++iteration) {
      const TaskCoord coord = MapTask(task, row_tiles, column_tiles);
      const int32_t row_tile_base = coord.row_tile * TileM;
      const int32_t tile_rows =
          (p.rows - row_tile_base < TileM ? p.rows - row_tile_base : TileM);
      const int32_t column = coord.column_tile * TileN;
      int32_t row_offset = 0;
      int32_t valid_rows = 0;
      int32_t hb_begin = 0;
      int32_t hb_end = head_blocks;
      if (tile_rows <= kHeadSplitMaxRows) {
        // Small decode-like tiles: split the two head blocks across the two
        // AIV subcores so each runs one VF batch instead of two serial ones.
        valid_rows = tile_rows;
        hb_begin = subcore;
        hb_end = subcore + 1;
      } else {
        const int32_t half0 = (tile_rows + 1) / 2;
        row_offset = (subcore == 0 ? 0 : half0);
        valid_rows = (subcore == 0 ? half0 : tile_rows - half0);
        hb_begin = 0;
        hb_end = head_blocks;
      }
      const bool has_work =
          valid_rows > 0 && hb_begin < hb_end &&
          column + hb_begin * 128 < p.projection_columns;
      const int32_t slot = iteration % kSlots;
      if (has_work) {
        if (sync.freq_pending) {
          AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
          sync.freq_pending = false;
        }
        // Positions/cache/gamma do not depend on the Cube output, so gather
        // before waiting for the ready flag to overlap with the GEMM.
        gather_frequency(p, b, row_tile_base + row_offset, valid_rows);
      }
      AscendC::CrossCoreWaitFlag<0x4, PIPE_S>(static_cast<uint16_t>(slot));
      if (has_work) {
        const int32_t row_base = row_tile_base + row_offset;
        const int32_t batches = (valid_rows + batch - 1) / batch;
        const int32_t hb_limit = (hb_end < head_blocks ? hb_end : head_blocks);
        for (int32_t hb = hb_begin; hb < hb_limit; ++hb) {
          const int32_t col = column + hb * 128;
          if (col >= p.projection_columns) {
            break;
          }
          const bool is_q = col < p.q_heads * 128;
          const int32_t kv_col = col / 128 - p.q_heads;
          const bool is_v = !is_q && (kv_col % 2 != 0);
          if (is_v) {
            const int32_t v_column = kv_col / 2 * 128;
            const int32_t p0 = buf_parity;
            prefetch_tile_v(workspace, b, sync, core, slot, row_offset, 0, hb,
                            valid_rows < batch ? valid_rows : batch, p0);
            for (int32_t bi = 0; bi < batches; ++bi) {
              const int32_t lr = bi * batch;
              const int32_t active =
                  (valid_rows - lr < batch ? valid_rows - lr : batch);
              const int32_t parity = p0 ^ (bi & 1);
              if (bi + 1 < batches) {
                const int32_t lr_next = lr + batch;
                const int32_t active_next =
                    (valid_rows - lr_next < batch ? valid_rows - lr_next
                                                  : batch);
                prefetch_tile_v(workspace, b, sync, core, slot, row_offset,
                                lr_next, hb, active_next, parity ^ 1);
              }
              AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(parity);
              const auto& tile = parity == 0 ? b.tile : b.tile1;
              if (p.v != nullptr) {
                store_head_2d(p.v, tile, row_base + lr, active,
                              p.kv_heads * 128, v_column);
              }
              scatter_head_cache(p.valueCacheOut, tile, b, p, lr, active,
                                 v_column / 128);
              AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(parity);
              sync.tile_v_pending[parity] = true;
            }
            buf_parity = p0 ^ (batches & 1);
          } else {
            const int32_t head_idx = is_q ? col / 128 : kv_col / 2;
            const bool fast_rope = (p.rope_dim == 128);
            if (!fast_rope) {
              load_head_params(p, b, is_q, head_idx);
            } else if (p.has_bias != 0) {
              load_head_bias(p, b, sync, is_q, head_idx);
            }
            const int32_t p0 = buf_parity;
            prefetch_tile(workspace, b, sync, core, slot, row_offset, 0, hb,
                          valid_rows < batch ? valid_rows : batch, p0);
            for (int32_t bi = 0; bi < batches; ++bi) {
              const int32_t lr = bi * batch;
              const int32_t active =
                  (valid_rows - lr < batch ? valid_rows - lr : batch);
              const int32_t parity = p0 ^ (bi & 1);
              if (bi + 1 < batches) {
                const int32_t lr_next = lr + batch;
                const int32_t active_next =
                    (valid_rows - lr_next < batch ? valid_rows - lr_next
                                                  : batch);
                prefetch_tile(workspace, b, sync, core, slot, row_offset,
                              lr_next, hb, active_next, parity ^ 1);
              }
              compute_qk_batch(p, b, sync, active, lr, row_base + lr, col,
                               is_q, head_idx, parity, fast_rope);
            }
            buf_parity = p0 ^ (batches & 1);
            if (fast_rope && p.has_bias != 0) {
              AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
              sync.bias_vec_pending = true;
            }
          }
        }
        // Release the frequency buffer for the next task's gather.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
        sync.freq_pending = true;
      }
      AscendC::CrossCoreSetFlag<0x4, PIPE_MTE2>(
          static_cast<uint16_t>(kSlots + slot));
    }
    if (sync.freq_pending) {
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
      sync.freq_pending = false;
    }
    if (sync.bias_vec_pending) {
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
      sync.bias_vec_pending = false;
    }
    for (int32_t pidx = 0; pidx < 2; ++pidx) {
      if (sync.tile_vec_pending[pidx]) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(pidx);
      }
      if (sync.tile_v_pending[pidx]) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(pidx);
      }
      if (sync.out_store_pending[pidx]) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(pidx);
      }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
  }

  CATLASS_DEVICE void prefetch_tile(
      AscendC::GlobalTensor<bfloat16_t>& workspace,
      const VectorBuffers& b, SyncState& sync,
      int32_t core, int32_t slot, int32_t row_offset,
      int32_t lr, int32_t hb, int32_t active, int32_t parity) {
    if (sync.tile_vec_pending[parity]) {
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(parity);
      sync.tile_vec_pending[parity] = false;
    }
    if (sync.tile_v_pending[parity]) {
      AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(parity);
      sync.tile_v_pending[parity] = false;
    }
    const int64_t ws_offset =
        static_cast<int64_t>(core * kSlots + slot) * TileM * TileN +
        static_cast<int64_t>(row_offset + lr) * TileN + hb * 128;
    const AscendC::DataCopyParams copy{
        static_cast<uint16_t>(active),
        static_cast<uint16_t>(128 * sizeof(bfloat16_t) / 32),
        static_cast<uint16_t>((TileN - 128) * sizeof(bfloat16_t) / 32),
        0};
    auto tile = parity == 0 ? b.tile : b.tile1;
    AscendC::DataCopy(tile, workspace[ws_offset], copy);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(parity);
  }

  CATLASS_DEVICE void prefetch_tile_v(
      AscendC::GlobalTensor<bfloat16_t>& workspace,
      const VectorBuffers& b, SyncState& sync,
      int32_t core, int32_t slot, int32_t row_offset,
      int32_t lr, int32_t hb, int32_t active, int32_t parity) {
    if (sync.tile_vec_pending[parity]) {
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(parity);
      sync.tile_vec_pending[parity] = false;
    }
    if (sync.tile_v_pending[parity]) {
      AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(parity);
      sync.tile_v_pending[parity] = false;
    }
    const int64_t ws_offset =
        static_cast<int64_t>(core * kSlots + slot) * TileM * TileN +
        static_cast<int64_t>(row_offset + lr) * TileN + hb * 128;
    const AscendC::DataCopyParams copy{
        static_cast<uint16_t>(active),
        static_cast<uint16_t>(128 * sizeof(bfloat16_t) / 32),
        static_cast<uint16_t>((TileN - 128) * sizeof(bfloat16_t) / 32),
        0};
    auto tile = parity == 0 ? b.tile : b.tile1;
    AscendC::DataCopy(tile, workspace[ws_offset], copy);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(parity);
  }

  CATLASS_DEVICE void load_head_bias(const Params& p,
                                     const VectorBuffers& b,
                                     SyncState& sync,
                                     bool is_q, int32_t head_idx) {
    if (sync.bias_vec_pending) {
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
      sync.bias_vec_pending = false;
    }
    AscendC::GlobalTensor<bfloat16_t> bias_gm;
    bias_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
        is_q ? p.qBias : p.kBias));
    AscendC::DataCopy(b.bias_bf16, bias_gm[head_idx * 128], 128);
  }

  CATLASS_DEVICE void load_head_params(const Params& p,
                                       const VectorBuffers& b,
                                       bool is_q, int32_t head_idx) {
    AscendC::GlobalTensor<bfloat16_t> weights;
    weights.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
        is_q ? p.qw : p.kw));
    AscendC::DataCopy(b.weight_bf16, weights, 128);
    if (p.has_bias != 0) {
      AscendC::GlobalTensor<bfloat16_t> bias_gm;
      bias_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
          is_q ? p.qBias : p.kBias));
      AscendC::DataCopy(b.bias_bf16, bias_gm[head_idx * 128], 128);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    AscendC::Cast(b.weight, b.weight_bf16, AscendC::RoundMode::CAST_NONE, 128);
    if (p.has_bias != 0) {
      AscendC::Cast(b.bias_f32, b.bias_bf16, AscendC::RoundMode::CAST_NONE,
                    128);
    }
    // Keep the next head's MTE2 load from overwriting weight_bf16/bias_bf16
    // while these casts are still pending in the vector pipe.
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
  }

  // Load positions[row_base .. row_base+valid_rows) and gather the matching
  // cos/sin rows into b.frequency (row stride 128 f32) for all head blocks
  // of this task.
  CATLASS_DEVICE void gather_frequency(const Params& p,
                                       const VectorBuffers& b,
                                       int32_t row_base, int32_t valid_rows) {
    AscendC::GlobalTensor<int64_t> positions;
    positions.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(p.positions));
    AscendC::GlobalTensor<float> cos_sin_cache;
    cos_sin_cache.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.cosSinCache));
    const AscendC::DataCopyExtParams pos_copy{
        1, static_cast<uint32_t>(valid_rows * sizeof(int64_t)), 0, 0, 0};
    AscendC::DataCopyPad(b.pos_buf, positions[row_base], pos_copy,
                         AscendC::DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
    if (p.has_cache != 0) {
      if (p.slot_dtype == 1) {
        AscendC::GlobalTensor<int64_t> slots;
        slots.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(p.slotMapping));
        AscendC::DataCopyPad(
            b.slot_i64, slots[row_base],
            AscendC::DataCopyExtParams{
                1, static_cast<uint32_t>(valid_rows * sizeof(int64_t)), 0, 0, 0},
            AscendC::DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
      } else {
        AscendC::GlobalTensor<int32_t> slots;
        slots.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.slotMapping));
        AscendC::DataCopyPad(
            b.slot_i32, slots[row_base],
            AscendC::DataCopyExtParams{
                1, static_cast<uint32_t>(valid_rows * sizeof(int32_t)), 0, 0, 0},
            AscendC::DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
      }
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    if (p.has_cache != 0) {
      AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID5);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID5);
    }
    const int32_t rope_dim = p.rope_dim;
    const int32_t cache_stride = rope_dim * 2;
    const bool aligned = (rope_dim % 8 == 0);
    // Pass 1: issue one GM->UB copy per run; contiguous-position runs use a
    // single 2D DataCopy, identical-position runs copy one row and are
    // replicated in UB by Pass 2.
    int32_t r = 0;
    while (r < valid_rows) {
      const int64_t pos0 = b.pos_buf.GetValue(r);
      int32_t cont = 1;
      while (r + cont < valid_rows &&
             b.pos_buf.GetValue(r + cont) == pos0 + cont) {
        ++cont;
      }
      if (cont > 1 && aligned) {
        const uint16_t block_len =
            static_cast<uint16_t>(rope_dim * sizeof(float) / 32);
        const uint16_t src_stride = static_cast<uint16_t>(
            (cache_stride - rope_dim) * sizeof(float) / 32);
        const uint16_t dst_stride = static_cast<uint16_t>(
            (128 - rope_dim) * sizeof(float) / 32);
        AscendC::DataCopy(
            b.frequency[r * 128], cos_sin_cache[pos0 * cache_stride],
            AscendC::DataCopyParams{static_cast<uint16_t>(cont), block_len,
                                    src_stride, dst_stride});
        r += cont;
        continue;
      }
      int32_t eq = 1;
      while (r + eq < valid_rows &&
             b.pos_buf.GetValue(r + eq) == pos0) {
        ++eq;
      }
      if (aligned) {
        AscendC::DataCopy(b.frequency[r * 128],
                          cos_sin_cache[pos0 * cache_stride], rope_dim);
      } else {
        AscendC::DataCopyPad(
            b.frequency[r * 128], cos_sin_cache[pos0 * cache_stride],
            AscendC::DataCopyExtParams{
                1, static_cast<uint32_t>(rope_dim * sizeof(float)), 0, 0, 0},
            AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0});
      }
      r += eq;
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
    // Pass 2: replicate identical-position runs inside UB.
    r = 0;
    while (r < valid_rows) {
      const int64_t pos0 = b.pos_buf.GetValue(r);
      int32_t cont = 1;
      while (r + cont < valid_rows &&
             b.pos_buf.GetValue(r + cont) == pos0 + cont) {
        ++cont;
      }
      if (cont > 1 && aligned) {
        r += cont;
        continue;
      }
      int32_t eq = 1;
      while (r + eq < valid_rows &&
             b.pos_buf.GetValue(r + eq) == pos0) {
        ++eq;
      }
      if (eq > 1) {
        auto src = b.frequency[r * 128];
        auto dst = b.frequency[(r + 1) * 128];
        ReplicateRow128VF((__ubuf__ float*)dst.GetPhyAddr(),
                          (__ubuf__ float*)src.GetPhyAddr(),
                          static_cast<uint32_t>(eq - 1));
      }
      r += eq;
    }
    AscendC::PipeBarrier<PIPE_V>();
  }

  // Process one batch (active <= 64 rows) of a Q or K head block.
  // b.tile holds [active, 128] bf16; b.frequency already holds the f32
  // cos/sin for all valid_rows (offset by local_row).
  CATLASS_DEVICE void compute_qk_batch(const Params& p,
                                       const VectorBuffers& b,
                                       SyncState& sync,
                                       int32_t active,
                                       int32_t local_row,
                                       int32_t row_out,
                                       int32_t column,
                                       bool is_q,
                                       int32_t head_idx,
                                       int32_t parity,
                                       bool fast_rope) {
    const int32_t count = active * 128;
    const uint8_t active_u8 = static_cast<uint8_t>(active);
    auto freq = b.frequency[local_row * 128];
    auto tile = parity == 0 ? b.tile : b.tile1;
    auto output = parity == 0 ? b.output : b.output1;
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(parity);
    if (fast_rope) {
      if (sync.out_store_pending[parity]) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(parity);
        sync.out_store_pending[parity] = false;
      }
      __ubuf__ bfloat16_t* tile_ptr =
          (__ubuf__ bfloat16_t*)tile.GetPhyAddr();
      __ubuf__ float* freq_ptr = (__ubuf__ float*)freq.GetPhyAddr();
      __ubuf__ bfloat16_t* gamma_ptr =
          (__ubuf__ bfloat16_t*)(is_q ? b.gamma_q_bf16 : b.gamma_k_bf16)
              .GetPhyAddr();
      __ubuf__ bfloat16_t* bias_ptr =
          (__ubuf__ bfloat16_t*)b.bias_bf16.GetPhyAddr();
      __ubuf__ bfloat16_t* out_ptr =
          (__ubuf__ bfloat16_t*)output.GetPhyAddr();
      if (p.has_bias != 0) {
        QkNormRope128VF<true>(tile_ptr, freq_ptr, gamma_ptr, bias_ptr, out_ptr,
                              static_cast<uint32_t>(active));
      } else {
        QkNormRope128VF<false>(tile_ptr, freq_ptr, gamma_ptr, bias_ptr,
                               out_ptr, static_cast<uint32_t>(active));
      }
      AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(parity);
      sync.tile_vec_pending[parity] = true;
      AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(parity);
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(parity);
      if (is_q) {
        if (p.q != nullptr) {
          store_head_2d(p.q, output, row_out, active, p.q_heads * 128,
                        column);
        }
      } else {
        if (p.k != nullptr) {
          store_head_2d(p.k, output, row_out, active, p.kv_heads * 128,
                        head_idx * 128);
        }
        scatter_head_cache(p.keyCacheOut, output, b, p, local_row, active,
                           head_idx);
      }
      AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(parity);
      sync.out_store_pending[parity] = true;
      return;
    }
    // 1) projection tile (bf16) -> f32 value, optional bias
    AscendC::Cast(b.value, tile, AscendC::RoundMode::CAST_NONE, count);
    // tile buffer is free for the next prefetch after this cast
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(parity);
    sync.tile_vec_pending[parity] = true;
    AscendC::PipeBarrier<PIPE_V>();
    if (p.has_bias != 0) {
      AscendC::Add<float, true>(
          b.value, b.value, b.bias_f32, 64, active_u8,
          AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
      AscendC::Add<float, true>(
          b.value[64], b.value[64], b.bias_f32[64], 64, active_u8,
          AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
      AscendC::PipeBarrier<PIPE_V>();
    }
    // 2) RMS norm: squares in products scratch, fold halves, reduce
    AscendC::Mul(b.products, b.value, b.value, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add<float, true>(
        b.products, b.products, b.products[64], 64, active_u8,
        AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 16));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum<float, true>(
        b.sum, b.products, static_cast<uint64_t>(64), active_u8, 1, 1, 16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(b.sum, b.sum, 1.0f / 128, active);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(b.sum, b.sum, 1e-6f, active);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sqrt(b.sum, b.sum, active);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(b.sum, b.ones, b.sum, active);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Brcb(b.inverse, b.sum,
                  static_cast<uint8_t>((active + 7) / 8),
                  AscendC::BrcbRepeatParams(1, 8));
    AscendC::PipeBarrier<PIPE_V>();
    for (int32_t group = 0; group < active; group += 8) {
      AscendC::Mul<float, true>(
          b.value[group * 128], b.value[group * 128], b.inverse[group * 8],
          static_cast<uint64_t>(64), 16,
          AscendC::BinaryRepeatParams(16, 16, 1, 1, 1, 0));
    }
    AscendC::PipeBarrier<PIPE_V>();
    // 3) gamma multiply
    AscendC::Mul<float, true>(
        b.value, b.value, b.weight, static_cast<uint64_t>(64), active_u8,
        AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
    AscendC::Mul<float, true>(
        b.value[64], b.value[64], b.weight[64], static_cast<uint64_t>(64),
        active_u8, AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
    AscendC::PipeBarrier<PIPE_V>();
    if (sync.out_store_pending[parity]) {
      AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(parity);
      sync.out_store_pending[parity] = false;
    }
    // 4) RoPE (fp32 throughout, single final cast to bf16)
    if (p.rope_dim == 128) {
      const int32_t plane = active * 64;
      AscendC::Mul<float, true>(
          b.products, b.value, freq, static_cast<uint64_t>(64), active_u8,
          AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
      AscendC::Mul<float, true>(
          b.products[plane], b.value[64], freq[64], static_cast<uint64_t>(64),
          active_u8, AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
      AscendC::Mul<float, true>(
          b.products[2 * plane], b.value[64], freq,
          static_cast<uint64_t>(64), active_u8,
          AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
      AscendC::Mul<float, true>(
          b.products[3 * plane], b.value, freq[64],
          static_cast<uint64_t>(64), active_u8,
          AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Sub(b.products, b.products, b.products[plane], plane);
      AscendC::Add(b.products[plane], b.products[2 * plane],
                   b.products[3 * plane], plane);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Cast<bfloat16_t, float, true>(
          output, b.products, AscendC::RoundMode::CAST_RINT,
          static_cast<uint64_t>(64), active_u8,
          AscendC::UnaryRepeatParams(1, 1, 8, 8));
      AscendC::Cast<bfloat16_t, float, true>(
          output[64], b.products[plane], AscendC::RoundMode::CAST_RINT,
          static_cast<uint64_t>(64), active_u8,
          AscendC::UnaryRepeatParams(1, 1, 8, 8));
    } else {
      const int32_t half_rope = p.rope_dim / 2;
      AscendC::Cast(output, b.value, AscendC::RoundMode::CAST_RINT, count);
      AscendC::PipeBarrier<PIPE_V>();
      for (int32_t r = 0; r < active; ++r) {
        AscendC::Mul(b.products, b.value[r * 128], freq[r * 128], half_rope);
        AscendC::Mul(b.products[64], b.value[r * 128 + half_rope],
                     freq[r * 128 + half_rope], half_rope);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(b.products, b.products, b.products[64], half_rope);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(output[r * 128], b.products,
                      AscendC::RoundMode::CAST_RINT, half_rope);
        AscendC::Mul(b.products, b.value[r * 128 + half_rope],
                     freq[r * 128], half_rope);
        AscendC::Mul(b.products[64], b.value[r * 128],
                     freq[r * 128 + half_rope], half_rope);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(b.products, b.products, b.products[64], half_rope);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(output[r * 128 + half_rope], b.products,
                      AscendC::RoundMode::CAST_RINT, half_rope);
      }
    }
    // 5) store q/k
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(parity);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(parity);
    if (is_q) {
      if (p.q != nullptr) {
        store_head_2d(p.q, output, row_out, active, p.q_heads * 128, column);
      }
    } else {
      if (p.k != nullptr) {
        store_head_2d(p.k, output, row_out, active, p.kv_heads * 128,
                      head_idx * 128);
      }
      scatter_head_cache(p.keyCacheOut, output, b, p, local_row, active,
                         head_idx);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(parity);
    sync.out_store_pending[parity] = true;
  }

  // Scatter one [active, 128] bf16 head block into the paged cache row
  // selected by slot_mapping. Norm layout: [num_blocks, block_size, kv_heads,
  // 128] flattened to row stride kv_heads*128; negative/out-of-range slots
  // are skipped like ScatterPaKvCache.
  CATLASS_DEVICE void scatter_head_cache(
      GM_ADDR cache_dest,
      const AscendC::LocalTensor<bfloat16_t>& source,
      const VectorBuffers& b, const Params& p,
      int32_t local_row, int32_t active, int32_t head_idx) {
    if (p.has_cache == 0 || cache_dest == nullptr) {
      return;
    }
    AscendC::GlobalTensor<bfloat16_t> cache;
    cache.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cache_dest));
    const int64_t head_offset = static_cast<int64_t>(head_idx) * 128;
    for (int32_t i = 0; i < active; ++i) {
      const int64_t slot = p.slot_dtype == 1
          ? b.slot_i64.GetValue(local_row + i)
          : static_cast<int64_t>(b.slot_i32.GetValue(local_row + i));
      if (slot < 0 || slot >= p.total_slots) {
        continue;
      }
      const int64_t dst = slot * p.cache_row_elements + head_offset;
      AscendC::DataCopy(cache[dst], source[i * 128], 128);
    }
  }

  // 2D output: [rows, output_hidden] flattened, each row contiguous.
  CATLASS_DEVICE void store_head_2d(
      GM_ADDR destination,
      const AscendC::LocalTensor<bfloat16_t>& source,
      int32_t row, int32_t rows, int32_t output_hidden,
      int32_t column_offset) {
    AscendC::GlobalTensor<bfloat16_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(destination));
    constexpr int32_t block_elements = 32 / sizeof(bfloat16_t);
    const int64_t base = static_cast<int64_t>(row) * output_hidden + column_offset;
    if (128 % block_elements == 0) {
      const AscendC::DataCopyParams copy{
          static_cast<uint16_t>(rows),
          static_cast<uint16_t>(128 / block_elements),
          0,
          static_cast<uint16_t>((output_hidden - 128) / block_elements)};
      AscendC::DataCopy(output[base], source, copy);
    } else {
      const AscendC::DataCopyExtParams copy{
          static_cast<uint16_t>(rows),
          static_cast<uint32_t>(128 * sizeof(bfloat16_t)),
          static_cast<uint32_t>((output_hidden - 128) * sizeof(bfloat16_t)),
          0, 0};
      AscendC::DataCopyPad(output[base], source, copy);
    }
  }
  Catlass::Arch::Resource<ArchTag> resource_;
};
}  // namespace

extern "C" __global__ __aicore__ void fused_qkv_rmsnorm_rope_pa_kv_cache(
    GM_ADDR x, GM_ADDR weight, GM_ADDR qGamma, GM_ADDR kGamma,
    GM_ADDR cosSinCache, GM_ADDR positions, GM_ADDR qBias, GM_ADDR kBias,
    GM_ADDR slotMapping, GM_ADDR keyCache, GM_ADDR valueCache,
    GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR keyCacheOut, GM_ADDR valueCacheOut,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA(data, tiling);
    using namespace fqrr;
    // A5: GetUserWorkspace() already skips the libApi reserved area.
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    FqrrLaunchParams params{
        x, weight, qGamma, kGamma, cosSinCache, positions, qBias, kBias,
        slotMapping, keyCache, valueCache,
        q, k, v, keyCacheOut, valueCacheOut, userWorkspace,
        data.rows, data.hiddenSize, data.qHeads, data.kvHeads,
        data.ropeDim, data.hasBias, data.columns,
        data.hasCache, data.slotDtype, data.totalSlots,
        data.cacheRowElements,
    };
    FusedQkvCv<kTileM, kTileN, kTileK> kernel;
    kernel(params);
}

// The generated mixed-kernel wrapper calls matmul::clearWorkspace.
#include "lib/matmul_intf.h"
