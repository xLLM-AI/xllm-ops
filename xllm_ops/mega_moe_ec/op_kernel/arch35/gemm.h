/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Ascend 950 projections. Keep weights packed once by xLLM in BF16 NZ.
#pragma once

#include "mega_moe_ec_common.h"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#include <type_traits>

namespace {
using TileResource = Arch::Resource<Arch::Ascend950>;

namespace ec950 {
using Bf16 = bfloat16_t;
using TileCopy = Gemm::Tile::PackedTileCopyTla<Arch::Ascend950, Bf16,
                                              layout::RowMajor, Bf16,
                                              layout::zN, Bf16,
                                              layout::RowMajor>;
// Two stages each for A and B in L1 and L0. A full 256 x 256 output
// accumulates in one 256 KiB FP32 L0C tile, drained by Fixpipe.
using Policy = Gemm::MmadPingpongMutex<Arch::Ascend950, true, false, 1, false,
                                      2, 2, 2, 2>;

template <uint32_t M, uint32_t N, uint32_t K>
using TileShape = tla::Shape<tla::Int<M>, tla::Int<N>, tla::Int<K>>;

// With 24 output columns on 32 cores, four M blocks form three full
// waves. Keep a short residual block off the full-wave swizzle and spread
// alignment slack across complete waves when a second height is needed.
struct Fc2Waves {
  uint32_t firstRows;
  uint32_t secondM;
};

CATLASS_DEVICE Fc2Waves splitFc2Waves(uint32_t rows, uint32_t activeM) {
  const uint32_t blocks = (rows - 1) / activeM + 1;
  if (blocks >= 5 && blocks % 4 == 1 && rows % activeM) {
    return {(blocks - 1) * activeM, activeM};
  }
  if (blocks % 4 == 0) {
    const uint32_t groups = blocks / 4;
    const uint32_t units = (rows - 1) / 64 + 1;
    const uint32_t lo = units / groups;
    const uint32_t rem = units % groups;
    if (rem && (lo == 14 || lo == 15) && (lo + 1) * 16 == activeM) {
      return {4 * rem * activeM, lo * 16};
    }
  }
  return {rows, activeM};
}

template <uint32_t M, uint32_t N, class Order>
CATLASS_DEVICE void project(TileResource& resource, GM_ADDR x, GM_ADDR w,
                            GM_ADDR y, uint32_t rows, uint32_t n, uint32_t k) {
  using Compute =
      Gemm::Block::BlockMmadTla<Policy, TileShape<M, N, 256>,
                                TileShape<M, N, 64>, Bf16, Bf16, Bf16, void,
                                TileCopy>;
  AscendC::GlobalTensor<Bf16> a, b, c;
  a.SetGlobalBuffer(reinterpret_cast<__gm__ Bf16*>(x));
  b.SetGlobalBuffer(reinterpret_cast<__gm__ Bf16*>(w));
  c.SetGlobalBuffer(reinterpret_cast<__gm__ Bf16*>(y));
  auto lhs = tla::MakeTensor(a, tla::MakeLayout<Bf16, layout::RowMajor>(rows, k),
                             Arch::PositionGM{});
  // For [K,N] logical coordinates, zN addresses (col/16)*K*16+row*16+col%16.
  auto rhs = tla::MakeTensor(b, tla::MakeLayout<Bf16, layout::zN>(k, n),
                             Arch::PositionGM{});
  auto dst = tla::MakeTensor(c, tla::MakeLayout<Bf16, layout::RowMajor>(rows, n),
                             Arch::PositionGM{});
  uint32_t activeM = M;
  if constexpr (M == 256 && N == 256) {
    // FC2 can spread its rows over spare slots in the last wave.
    constexpr uint32_t cols = modelDim / N;
    const uint32_t cores = AscendC::GetBlockNum();
    if (n == modelDim && rows > 0 && cores > cols) {
      const uint32_t blocks = (rows - 1) / M + 1;
      const uint32_t waves = (blocks * cols - 1) / cores + 1;
      const uint32_t cap = waves * cores / cols;
      if (cap > blocks) {
        const uint32_t aligned = ((rows - 1) / (cap * 16) + 1) * 16;
        if (aligned >= 224 && aligned < M) activeM = aligned;
      }
    }
  }
  Fc2Waves split{rows, activeM};
  if constexpr (M == 256 && N == 256) {
    if (n == modelDim && k == ec_dims::kIntermediate && rows &&
        AscendC::GetBlockNum() * 3 == 4 * (modelDim / N)) {
      split = splitFc2Waves(rows, activeM);
    }
  }
  Compute block(resource);
  for (uint32_t base = 0; base < rows;) {
    const uint32_t count = base ? rows - base : split.firstRows;
    const uint32_t height = base ? split.secondM : activeM;
    Order order(GemmCoord(count, n, k), Catlass::MakeCoord(height, N));
    const uint32_t tasks = order.GetCoreLoops();
    for (uint32_t task = AscendC::GetBlockIdx(); task < tasks;
         task += AscendC::GetBlockNum()) {
      const auto coord = order.GetBlockCoord(task);
      const auto actual = order.GetActualBlockShape(coord);
      const uint32_t row = base + coord.m() * height, col = coord.n() * N;
      auto tileA = tla::GetTile(lhs, tla::MakeCoord(row, 0U),
                                tla::MakeShape(actual.m(), k));
      auto tileB = tla::GetTile(rhs, tla::MakeCoord(0U, col),
                                tla::MakeShape(k, actual.n()));
      auto tileC = tla::GetTile(dst, tla::MakeCoord(row, col),
                                tla::MakeShape(actual.m(), actual.n()));
      block(tileA, tileB, tileC, actual);
    }
    base += count;
  }
  AscendC::PipeBarrier<PIPE_ALL>();
}

using NarrowOrder = Gemm::Block::GemmIdentityBlockSwizzle<1, 0>;
}  // namespace ec950

template <bool Wide>
CATLASS_DEVICE void overlapProjectSlice(TileResource& res, GM_ADDR x, GM_ADDR w,
                                        GM_ADDR y, uint32_t begin,
                                        uint32_t rows, uint32_t total,
                                        uint32_t window, uint32_t n, uint32_t k,
                                        bool splitFirst = false) {
  // The caller has already advanced x and y to this stripe. Each 950
  // tile walks K in order, so its result is independent of core ownership
  // and no A3 window-relative swizzle reconstruction is needed.
  (void)begin;
  (void)total;
  (void)window;
  (void)splitFirst;
  using Order =
      std::conditional_t<Wide, Gemm::Block::GemmIdentityBlockSwizzle<8, 1>,
                         Gemm::Block::GemmIdentityBlockSwizzle<8, 0>>;
  ec950::project<256, 256, Order>(res, x, w, y, rows, n, k);
}

CATLASS_DEVICE void projectGate(TileResource& res, GM_ADDR x, GM_ADDR w,
                                GM_ADDR y, uint32_t localRows) {
  ec950::project<128, 64, ec950::NarrowOrder>(
      res, x, w, y, localRows, ec_dims::kGateWidth, modelDim);
}

CATLASS_DEVICE void ProjectRouterAndPublishTokens(GM_ADDR x, GM_ADDR weight,
                                                  GM_ADDR scores,
                                                  GM_ADDR published,
                                                  uint32_t workers,
                                                  uint32_t rows) {
  using namespace AscendC;
  if constexpr (g_coreType == AscendC::AIC) {
    TileResource resource;
    ec950::project<128, 64, ec950::NarrowOrder>(
        resource, x, weight, scores, rows, ec_dims::kExperts, modelDim);
  } else {
    constexpr uint32_t depth = 4;
    GlobalTensor<bfloat16_t> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(published));
    LocalTensor<bfloat16_t> buf(TPosition::VECIN, 0, depth * modelDim);
    for (uint32_t j = 0; j < depth; ++j) {
      SetFlag<HardEvent::MTE3_MTE2>(j);
    }
    uint32_t slot = 0;
    for (uint32_t row = GetBlockIdx(); row < rows; row += workers) {
      WaitFlag<HardEvent::MTE3_MTE2>(slot);
      DataCopy(buf[slot * modelDim], src[row * modelDim], modelDim);
      SetFlag<HardEvent::MTE2_MTE3>(slot);
      WaitFlag<HardEvent::MTE2_MTE3>(slot);
      DataCopy(dst[row * modelDim], buf[slot * modelDim], modelDim);
      SetFlag<HardEvent::MTE3_MTE2>(slot);
      slot = (slot + 1) % depth;
    }
    for (uint32_t j = 0; j < depth; ++j) {
      WaitFlag<HardEvent::MTE3_MTE2>(j);
    }
  }
  PipeBarrier<PIPE_ALL>();
}
}  // namespace
