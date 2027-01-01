// Copyright (c) 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>

#include "catlass/gemm/block/block_mmad.hpp"
#include "kernel_utils/block/block_mmad_pingpong_tla_multi.hpp"
#include "vf_gate_norm.h"

namespace XLLM {

// One instance per AIC spans both edges and every body tile. UnitFlag
// orders L0C reuse against Fixpipe without draining the other pipelines.
template <bool TransposeB>
class CatlassMatmul {
  using Arch = Catlass::Arch::Ascend950;
  using Policy = Catlass::Gemm::MmadPingpongTlaMulti<Arch, true, false>;
  using Row = Catlass::layout::RowMajor;
  using Weight = std::conditional_t<TransposeB, Catlass::layout::ColumnMajor, Row>;
  using Copy =
      Catlass::Gemm::Tile::PackedTileCopyTla<Arch, Bf, Row, Bf, Weight, Bf, Row>;
  static constexpr uint32_t kBlockM = 256;
  static constexpr uint32_t kBlockN = 256;
  using L1 = tla::Shape<tla::Int<kBlockM>, tla::Int<kBlockN>, tla::Int<256>>;
  using L0 = tla::Shape<tla::Int<kBlockM>, tla::Int<kBlockN>, tla::Int<64>>;
  using Block = Catlass::Gemm::Block::
      BlockMmadTla<Policy, L1, L0, Bf, Bf, Bf, void, Copy>;

 public:
  CATLASS_DEVICE CatlassMatmul(GM_ADDR a, GM_ADDR b, GM_ADDR c,
                               uint32_t k, uint32_t n)
      : block_(resource_), k_(k), n_(n) {
    a_.SetGlobalBuffer(reinterpret_cast<__gm__ Bf*>(a));
    b_.SetGlobalBuffer(reinterpret_cast<__gm__ Bf*>(b));
    c_.SetGlobalBuffer(reinterpret_cast<__gm__ Bf*>(c));
    block_.preSetFlags();
  }

  CATLASS_DEVICE ~CatlassMatmul() { block_.finalWaitFlags(); }

  CATLASS_DEVICE void Process(uint32_t first, uint32_t rows, bool packed) {
    const uint32_t columns = (n_ + kBlockN - 1) / kBlockN;
    const uint32_t cores = AscendC::GetBlockNum();
    const uint32_t mBlocks = (rows + kBlockM - 1) / kBlockM;
    const uint32_t blocks = mBlocks * columns;
    const uint32_t tail = blocks % cores;
    const uint32_t full = blocks - tail;
    const uint32_t parts = tail == 0 ? 1 : cores / tail;
    const uint32_t mParts = parts >= 2 ? 2 : 1;
    const uint32_t nParts = parts >= 4 ? 2 : 1;
    for (uint32_t task = AscendC::GetBlockIdx();
         task < full + tail * mParts * nParts;
         task += cores) {
      const bool split = task >= full && mParts > 1;
      const uint32_t index = split ? full + (task - full) % tail : task;
      // Traverse groups of four M blocks in alternating N directions.
      constexpr uint32_t groupRows = 4;
      const uint32_t group = index / (columns * groupRows);
      const uint32_t start = group * groupRows;
      const uint32_t height =
          mBlocks - start < groupRows ? mBlocks - start : groupRows;
      const uint32_t within = index - start * columns;
      const uint32_t col = within / height;
      uint32_t m = (start + within % height) * kBlockM;
      uint32_t n = (group % 2 == 0 ? col : columns - 1 - col) * kBlockN;
      uint32_t validM = rows - m < kBlockM ? rows - m : kBlockM;
      uint32_t validN = n_ - n < kBlockN ? n_ - n : kBlockN;
      if (split) {
        // Split only the final partial wave. Keep the second half aligned.
        const uint32_t part = (task - full) / tail;
        const uint32_t halfM = ((validM + 31) / 32) * 16;
        const uint32_t delta = (part % mParts) * halfM;
        if (delta >= validM) {
          continue;
        }
        m += delta;
        validM = validM - delta < halfM ? validM - delta : halfM;
        validN /= nParts;
        n += (part / mParts) * validN;
      }
      if (packed) {
        Multiply<Catlass::layout::zN>(first + m, n, validM, validN);
      } else {
        Multiply<Row>(first + m, n, validM, validN);
      }
    }
  }

 private:
  template <class LayoutA>
  CATLASS_DEVICE void Multiply(uint32_t m,
                               uint32_t n,
                               uint32_t rows,
                               uint32_t cols) {
    const uint64_t offset = static_cast<uint64_t>(m) * k_;
    const auto rowLayout = tla::MakeLayout<Bf, LayoutA>(rows, k_);
    const auto weightLayout = tla::MakeLayout<Bf, Weight>(k_, n_);
    auto a =
        tla::MakeTensor(a_[offset], rowLayout, Catlass::Arch::PositionGM{});
    auto b = tla::MakeTensor(b_[0], weightLayout, Catlass::Arch::PositionGM{});
    // Fixpipe writes a slice of y directly with the full output pitch.
    const auto outLayout = tla::MakeLayout(
        tla::MakeShape(rows, cols),
        tla::MakeStride(static_cast<int64_t>(n_), tla::Int<1>{}));
    auto c =
        tla::MakeTensor(c_[static_cast<uint64_t>(m) * n_ + n], outLayout, Catlass::Arch::PositionGM{});
    auto tileA = GetTile(a, tla::MakeCoord(0, 0), tla::MakeShape(rows, k_));
    auto tileB = GetTile(b, tla::MakeCoord(0, n), tla::MakeShape(k_, cols));
    block_(tileA, tileB, c, Catlass::GemmCoord{rows, cols, k_});
  }

  Catlass::Arch::Resource<Arch> resource_;
  Block block_;
  uint32_t k_;
  uint32_t n_;
  AscendC::GlobalTensor<Bf> a_;
  AscendC::GlobalTensor<Bf> b_;
  AscendC::GlobalTensor<Bf> c_;
};

}  // namespace XLLM
