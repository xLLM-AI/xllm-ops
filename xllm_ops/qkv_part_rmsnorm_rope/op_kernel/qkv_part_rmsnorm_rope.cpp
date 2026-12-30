/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include <cstdint>

// A5(Ascend950/DAV_3510) arch detection. The device(kernel) translation unit may
// not receive -DCATLASS_ARCH from the host-side CMake inject, so derive it from
// the toolchain arch macro BEFORE any catlass include (same idiom as
// pre_process_fwd_kernel_merged / x_attention). QKV_PART_ARCH35 gates the arch35
// cube path; CATLASS_ARCH selects catlass's arch35(3510) vs arch22(2201)
// templates. A2/A3 builds keep CATLASS_ARCH=2201 and the original cube path.
#if (defined(__CCE_AICORE__) && __CCE_AICORE__ == 310) || \
    (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || \
    (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)
#define QKV_PART_ARCH35 1
#endif
#ifndef CATLASS_ARCH
#ifdef QKV_PART_ARCH35
#define CATLASS_ARCH 3510
#else
#define CATLASS_ARCH 2201
#endif
#endif

#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "kernel_operator.h"
#include "qkv_part_rmsnorm_rope_common.h"
#ifdef QKV_PART_ARCH35
// arch35 cube: BlockMmadTla + MmadPingpongTlaMulti. This header transitively
// pulls in catlass.hpp, gemm/tile/tile_copy.hpp (PackedTileCopyTla),
// gemm_coord.hpp, tla/layout.hpp and tla/tensor.hpp.
#include "kernel_utils/block/block_mmad_pingpong_tla_multi.hpp"
#endif

namespace {
struct QkvPartLaunchParams {
  GM_ADDR x;
  GM_ADDR weight;
  GM_ADDR y;
  GM_ADDR workspace;
  GM_ADDR gamma;
  GM_ADDR rope;
  int32_t rows;
  int32_t n_cols;
  int32_t heads;
  int32_t part;
  int32_t k_shift;
  int32_t hidden;
};

// Same Cube/Vector handshake as packed QkvgCv: Cube writes ping-pong workspace
// tiles, Vector RMS/RoPE/sigmoid/identity on the paired AIV subcores.
template <int32_t TileM, int32_t TileN, int32_t TileK>
class QkvPartCv final {
 public:
#ifdef QKV_PART_ARCH35
  using ArchTag = Catlass::Arch::Ascend950;
#else
  using ArchTag = Catlass::Arch::AtlasA2;
#endif
  using A = Catlass::Gemm::GemmType<bfloat16_t, Catlass::layout::RowMajor>;
  using B = Catlass::Gemm::GemmType<bfloat16_t, Catlass::layout::ColumnMajor>;
  using C = Catlass::Gemm::GemmType<bfloat16_t, Catlass::layout::RowMajor>;
  using L1 = Catlass::GemmShape<TileM, TileN, TileK>;
  using L0 = Catlass::GemmShape<TileM, TileN, 64>;
  using Policy = Catlass::Gemm::MmadAtlasA2Pingpong<true>;
  using Block = Catlass::Gemm::Block::BlockMmad<Policy, L1, L0, A, B, C>;
  struct Params {
    GM_ADDR x;
    GM_ADDR w;
    GM_ADDR y;
    GM_ADDR workspace;
    GM_ADDR gamma;
    GM_ADDR freqs;
    int32_t rows;
    int32_t n_cols;
    int32_t heads;
    int32_t part;
    int32_t k_shift;
    int32_t hidden;
  };

  template <int32_t Core = g_coreType>
  CATLASS_DEVICE void operator()(const QkvPartLaunchParams& launch) {
    const Params p{
        launch.x,
        launch.weight,
        launch.y,
        launch.workspace,
        launch.gamma,
        launch.rope,
        launch.rows,
        launch.n_cols,
        launch.heads,
        launch.part,
        launch.k_shift,
        launch.hidden,
    };
    if constexpr (Core == AscendC::AIC) {
      cube(p);
    }
    if constexpr (Core == AscendC::AIV) {
      vector(p);
    }
  }

 private:
  CATLASS_DEVICE uint32_t native_k_order(const Params& p,
                                         int32_t row,
                                         int32_t column) {
    // Tuned constants below are specific to hidden == kHiddenSize.
    if (p.k_shift == 0 || p.rows >= 4096 || p.hidden != qkvpart::kHiddenSize) {
      return 0;
    }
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

  CATLASS_DEVICE void cube(const Params& p) {
    if (p.rows <= 48) {
      cube_tiles<64>(p);
    } else {
      cube_tiles<128>(p);
    }
  }

#ifdef QKV_PART_ARCH35
  // One arch35 (Ascend950) cube GEMM tile:
  //   C[valid_rows, valid_cols] (bf16, GM, row stride TileN)
  //     = A[valid_rows, hidden] (bf16, RowMajor)
  //     @ B[hidden, valid_cols] (bf16, ColumnMajor == w^T).
  // Mirrors pre_process's RunMmadNT create-per-call idiom: preSetFlags() /
  // operator() / finalWaitFlags() is the "C written back to GM" guarantee the
  // cube->vector 0x2 handshake relies on. C's parent layout is [TileM, TileN]
  // (ld=TileN) and GetTile crops to (valid_rows, valid_cols) inheriting that
  // stride, so the fixpipe writes rows TileN apart exactly like the A2 kernel --
  // the vector path reads workspace rows TileN apart (critical for gate width
  // heads<128 and partial column tiles). native k-order is an A2-only tuning
  // and is dropped here.
  template <int32_t ComputeN>
  CATLASS_DEVICE void gemm_a5(AscendC::GlobalTensor<bfloat16_t>& gmA,
                              AscendC::GlobalTensor<bfloat16_t>& gmB,
                              AscendC::GlobalTensor<bfloat16_t>& gmC,
                              int32_t valid_rows,
                              int32_t valid_cols,
                              int32_t hidden) {
    using MmPolicy = Catlass::Gemm::MmadPingpongTlaMulti<Catlass::Arch::Ascend950,
                                                         true,
                                                         false>;
    using MmTileCopy =
        Catlass::Gemm::Tile::PackedTileCopyTla<Catlass::Arch::Ascend950,
                                               bfloat16_t,
                                               Catlass::layout::RowMajor,
                                               bfloat16_t,
                                               Catlass::layout::ColumnMajor,
                                               bfloat16_t,
                                               Catlass::layout::RowMajor>;
    using MmL1 = tla::Shape<tla::Int<TileM>, tla::Int<ComputeN>, tla::Int<TileK>>;
    using MmL0 = tla::Shape<tla::Int<TileM>, tla::Int<ComputeN>, tla::Int<64>>;
    using MmBlock = Catlass::Gemm::Block::BlockMmadTla<MmPolicy,
                                                       MmL1,
                                                       MmL0,
                                                       bfloat16_t,
                                                       bfloat16_t,
                                                       bfloat16_t,
                                                       void,
                                                       MmTileCopy>;
    auto layoutA =
        tla::MakeLayout<bfloat16_t, Catlass::layout::RowMajor>(valid_rows, hidden);
    auto layoutB = tla::MakeLayout<bfloat16_t, Catlass::layout::ColumnMajor>(
        hidden, valid_cols);
    auto layoutC =
        tla::MakeLayout<bfloat16_t, Catlass::layout::RowMajor>(TileM, TileN);
    auto tA = tla::MakeTensor(gmA[0], layoutA, Catlass::Arch::PositionGM{});
    auto tB = tla::MakeTensor(gmB[0], layoutB, Catlass::Arch::PositionGM{});
    auto tC = tla::MakeTensor(gmC[0], layoutC, Catlass::Arch::PositionGM{});
    // arch35 GemmCoord::Index is unsigned; brace-init from signed int32_t dims
    // is a C++11 narrowing error. Dims are always positive, so cast explicitly.
    Catlass::GemmCoord shape{static_cast<Catlass::GemmCoord::Index>(valid_rows),
                             static_cast<Catlass::GemmCoord::Index>(valid_cols),
                             static_cast<Catlass::GemmCoord::Index>(hidden)};
    auto bA = GetTile(tA, tla::MakeCoord(0, 0), tla::MakeShape(shape.m(), shape.k()));
    auto bB = GetTile(tB, tla::MakeCoord(0, 0), tla::MakeShape(shape.k(), shape.n()));
    auto bC = GetTile(tC, tla::MakeCoord(0, 0), tla::MakeShape(shape.m(), shape.n()));
    MmBlock block(resource_);
    block.preSetFlags();
    block(bA, bB, bC, shape);
    block.finalWaitFlags();
  }
#endif

  template <int32_t ComputeN>
  CATLASS_DEVICE void cube_tiles(const Params& p) {
#ifdef QKV_PART_ARCH35
    AscendC::GlobalTensor<bfloat16_t> x, w, workspace;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.x));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.w));
    workspace.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(p.workspace));
    const int32_t core = AscendC::GetBlockIdx();
    const int32_t core_count = AscendC::GetBlockNum();
    const int64_t row_tiles = p.rows / TileM + (p.rows % TileM != 0);
    const int32_t column_tiles = (p.n_cols + TileN - 1) / TileN;
    int32_t iteration = 0;
    for (int64_t task = core; task < row_tiles * column_tiles;
         task += core_count, ++iteration) {
      const int32_t row = static_cast<int32_t>((task / column_tiles) * TileM);
      const int32_t column =
          static_cast<int32_t>((task % column_tiles) * TileN);
      const int32_t valid_rows = (p.rows - row < TileM ? p.rows - row : TileM);
      const int32_t slot = iteration % qkvpart::kSlots;
      AscendC::CrossCoreWaitFlag(qkvpart::kSlots + slot);
      for (int32_t inner = 0; inner < TileN; inner += ComputeN) {
        const int32_t start_column = column + inner;
        if (start_column >= p.n_cols) break;
        const int32_t valid_cols =
            (p.n_cols - start_column < ComputeN ? p.n_cols - start_column
                                                : ComputeN);
        AscendC::GlobalTensor<bfloat16_t> xTile =
            x[static_cast<int64_t>(row) * p.hidden];
        AscendC::GlobalTensor<bfloat16_t> wTile =
            w[static_cast<int64_t>(start_column) * p.hidden];
        AscendC::GlobalTensor<bfloat16_t> wsTile =
            workspace[(core * qkvpart::kSlots + slot) * TileM * TileN + inner];
        gemm_a5<ComputeN>(
            xTile, wTile, wsTile, valid_rows, valid_cols, p.hidden);
      }
      AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(slot);
    }
    for (int32_t s = 0; s < qkvpart::kSlots; ++s) {
      AscendC::CrossCoreWaitFlag(qkvpart::kSlots + s);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#else
    using NativeL1 = Catlass::GemmShape<TileM, ComputeN, TileK>;
    using NativeL0 = Catlass::GemmShape<TileM, ComputeN, 64>;
    using NativeBlock =
        Catlass::Gemm::Block::BlockMmad<Policy, NativeL1, NativeL0, A, B, C>;
    NativeBlock block(resource_);
    AscendC::GlobalTensor<bfloat16_t> x, w, workspace;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.x));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.w));
    workspace.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(p.workspace));
    const int32_t core = AscendC::GetBlockIdx();
    const int32_t core_count = AscendC::GetBlockNum();
    const int64_t row_tiles = p.rows / TileM + (p.rows % TileM != 0);
    const int32_t column_tiles = (p.n_cols + TileN - 1) / TileN;
    const Catlass::layout::RowMajor layout_a(p.rows, p.hidden);
    const Catlass::layout::ColumnMajor layout_b(p.hidden, p.n_cols);
    const Catlass::layout::RowMajor layout_c(TileM, TileN);
    int32_t iteration = 0;
    for (int64_t task = core; task < row_tiles * column_tiles;
         task += core_count, ++iteration) {
      const int32_t row = static_cast<int32_t>((task / column_tiles) * TileM);
      const int32_t column =
          static_cast<int32_t>((task % column_tiles) * TileN);
      const int32_t valid_rows = (p.rows - row < TileM ? p.rows - row : TileM);
      const int32_t slot = iteration % qkvpart::kSlots;
      AscendC::CrossCoreWaitFlag(qkvpart::kSlots + slot);
      for (int32_t inner = 0; inner < TileN; inner += ComputeN) {
        const int32_t start_column = column + inner;
        if (start_column >= p.n_cols) break;
        const int32_t valid_cols =
            (p.n_cols - start_column < ComputeN ? p.n_cols - start_column
                                                : ComputeN);
        block(x[static_cast<int64_t>(row) * p.hidden],
              layout_a,
              w[static_cast<int64_t>(start_column) * p.hidden],
              layout_b,
              workspace[(core * qkvpart::kSlots + slot) * TileM * TileN +
                        inner],
              layout_c,
              Catlass::GemmCoord(valid_rows, valid_cols, p.hidden),
              native_k_order(p, row, start_column));
      }
      AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(slot);
    }
    for (int32_t s = 0; s < qkvpart::kSlots; ++s) {
      AscendC::CrossCoreWaitFlag(qkvpart::kSlots + s);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
  }

  CATLASS_DEVICE void vector(const Params& p) {
    constexpr int32_t half_rows = TileM / 2;
    auto tile = resource_.ubBuf.template GetBufferByByte<bfloat16_t>(0);
    constexpr int32_t tile_bytes = half_rows * TileN * sizeof(bfloat16_t);
    auto value = resource_.ubBuf.template GetBufferByByte<float>(tile_bytes);
    auto ones = resource_.ubBuf.template GetBufferByByte<float>(
        tile_bytes + half_rows * 128 * sizeof(float));
    auto sigmoid = resource_.ubBuf.template GetBufferByByte<bfloat16_t>(
        tile_bytes + 2 * half_rows * 128 * sizeof(float));
    AscendC::GlobalTensor<bfloat16_t> workspace, y;
    workspace.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(p.workspace));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.y));
    const int32_t core = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
    const int32_t subcore = AscendC::GetSubBlockIdx();
    const int32_t core_count = AscendC::GetBlockNum();
    const int32_t column_tiles = (p.n_cols + TileN - 1) / TileN;
    constexpr int32_t block_elements = 32 / sizeof(bfloat16_t);
    const int32_t gate_stride =
        (p.heads + block_elements - 1) / block_elements * block_elements;
    const int64_t row_tiles = p.rows / TileM + (p.rows % TileM != 0);
    const int64_t tasks = row_tiles * column_tiles;
    const bool is_gate = p.part == qkvpart::kPartGate;
    for (int32_t s = 0; s < qkvpart::kSlots; ++s) {
      AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(qkvpart::kSlots + s);
    }
    int32_t iteration = 0;
    for (int64_t task = core; task < tasks; task += core_count, ++iteration) {
      const int32_t row = static_cast<int32_t>((task / column_tiles) * TileM) +
                          subcore * half_rows;
      const int32_t column =
          static_cast<int32_t>((task % column_tiles) * TileN);
      const int32_t valid_rows =
          (p.rows <= row
               ? 0
               : (p.rows - row < half_rows ? p.rows - row : half_rows));
      const int32_t slot = iteration % qkvpart::kSlots;
      AscendC::CrossCoreWaitFlag(slot);
      AscendC::PipeBarrier<PIPE_ALL>();
      if (valid_rows > 0) {
        const int64_t offset =
            (core * qkvpart::kSlots + slot) * TileM * TileN +
            subcore * half_rows * TileN;
        const int32_t width = is_gate ? p.heads : TileN;
        if (width % block_elements == 0) {
          const AscendC::DataCopyParams copy{
              static_cast<uint16_t>(valid_rows),
              static_cast<uint16_t>(width / block_elements),
              static_cast<uint16_t>((TileN - width) / block_elements),
              0};
          AscendC::DataCopy(tile, workspace[offset], copy);
        } else {
          const AscendC::DataCopyExtParams copy{
              static_cast<uint16_t>(valid_rows),
              static_cast<uint32_t>(width * sizeof(bfloat16_t)),
              static_cast<uint32_t>((TileN - width) * sizeof(bfloat16_t)),
              0,
              0};
          const AscendC::DataCopyPadExtParams<bfloat16_t> pad{
              true, 0, static_cast<uint8_t>(gate_stride - width), 0};
          AscendC::DataCopyPad(tile, workspace[offset], copy, pad);
        }
      }
      AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
      AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(qkvpart::kSlots + slot);
      if (valid_rows > 0) {
        if (is_gate) {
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
              static_cast<uint32_t>(p.heads * 2),
              0,
              0,
              0};
          AscendC::DataCopyPad(
              y[static_cast<int64_t>(row) * p.heads], sigmoid, copy);
        } else if (p.part == qkvpart::kPartV) {
          AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
          AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
          store_head(p, tile, row, valid_rows, column / 128);
        } else {
          prepare_head(p, tile, row, valid_rows, column);
        }
      }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
  }

  CATLASS_DEVICE void store_head(const Params& p,
                                 const AscendC::LocalTensor<bfloat16_t>& source,
                                 int32_t row,
                                 int32_t rows,
                                 int32_t head) {
    AscendC::GlobalTensor<bfloat16_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.y));
    const AscendC::DataCopyParams copy{
        static_cast<uint16_t>(rows),
        8,
        0,
        static_cast<uint16_t>((p.heads - 1) * 8)};
    const int64_t offset = (static_cast<int64_t>(row) * p.heads + head) * 128;
    AscendC::DataCopy(output[offset], source, copy);
  }

  CATLASS_DEVICE void prepare_head(const Params& p,
                                   const AscendC::LocalTensor<bfloat16_t>& tile,
                                   int32_t row,
                                   int32_t rows,
                                   int32_t column) {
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
    weights.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.gamma));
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
      store_head(p, output, row + local_row, active, column / 128);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
  }

  Catlass::Arch::Resource<ArchTag> resource_;
};
}  // namespace

extern "C" __global__ __aicore__ void qkv_part_rmsnorm_rope(GM_ADDR x,
                                                            GM_ADDR weight,
                                                            GM_ADDR gamma,
                                                            GM_ADDR rope,
                                                            GM_ADDR y,
                                                            GM_ADDR workspace,
                                                            GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  GET_TILING_DATA(data, tiling);
  QkvPartLaunchParams params{
      x,
      weight,
      y,
      AscendC::GetUserWorkspace(workspace),
      gamma,
      rope,
      data.rows,
      data.nCols,
      data.heads,
      data.part,
      data.kShift,
      data.hidden,
  };
  QkvPartCv<qkvpart::kTileM, qkvpart::kTileN, qkvpart::kTileK> kernel;
  kernel(params);
}

#include "lib/matmul_intf.h"
