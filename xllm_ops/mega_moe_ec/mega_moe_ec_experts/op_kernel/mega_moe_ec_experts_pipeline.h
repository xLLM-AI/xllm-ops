/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 分块流水执行跨卡取数、两层投影和 SwiGLU，再将加权路由结果与共享专家输出合并。

#pragma once

// clang-format off
#include "mega_moe_ec_common.h"
#include "catccos/catccos.hpp"
#include "catccos/arch/shmem_comm.hpp"
#include "catccos/comm/tile/tile_remote_copy.hpp"
#include "catccos/comm/tile/tile_remote_copy_shmem_to_local_ub.hpp"
// clang-format on

namespace {
constexpr uint32_t kExpertRowBytes = modelDim * sizeof(bfloat16_t);
constexpr uint32_t kRoutedFc1Width = 2 * ::mega_moe_ec::kIntermediate;

struct StripeArgs {
  using Ptr = GM_ADDR;
  Ptr window, x, ids, w1, w2, sw1, sw2, gate, slots, scales, published;
  Ptr packed, up, act, shared, logits, out, packedW2;
  uint64_t sync;
  uint32_t workers, width, rows, sharedRows, head, overlap;
  uint32_t validTokens, capacity, firstCapacity, localRows, localExperts;
  float routedScale;
};

// Read only the slots belonging to this rank's experts. A source shard is
// published once; the MTE transfer writes directly to the batched GEMM input.
CATLASS_DEVICE void gatherExpertInputsByTokenId(GM_ADDR base,
                                                GM_ADDR slots,
                                                GM_ADDR result,
                                                uint32_t count,
                                                uint32_t rows,
                                                uint32_t validTokens,
                                                uint64_t sync,
                                                uint32_t stride) {
  AscendC::SetSyncBaseAddr(sync);
  constexpr uint32_t width = modelDim;
  constexpr uint32_t buffers = 4;
  using Transfer =
      Catccos::Comm::Tile::TileRemoteCopy<Arch::AtlasA2,
                                          true,
                                          Row,
                                          Row,
                                          void,
                                          Catccos::detail::CopyDirect::Get,
                                          Catccos::detail::CopyTransport::Mte>;
  Transfer get;
  AscendC::GlobalTensor<bfloat16_t> src, dst;
  AscendC::GlobalTensor<int32_t> indices;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(result));
  indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots));
  AscendC::LocalTensor<bfloat16_t> buf(
      AscendC::TPosition::VECIN, 0, width * buffers);
  layout::RowMajor line(1, width);
  for (uint32_t i = 0; i < buffers; ++i) {
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(i);
  }
  uint32_t slot = 0;
  for (uint32_t i = AscendC::GetBlockIdx(); i < count; i += stride) {
    const uint32_t token = indices.GetValue(i);
    if (token >= validTokens) {
      continue;
    }
    const uint32_t peer = token / rows;
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(slot);
    get(dst[i * width],
        line,
        src[(token % rows) * width],
        line,
        MatrixCoord(1, width),
        buf[slot * width],
        slot,
        peer);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(slot);
    slot = (slot + 1) % buffers;
  }
  for (uint32_t i = 0; i < buffers; ++i) {
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(i);
  }
  AscendC::PipeBarrier<PIPE_ALL>();
}

// The input ring and the FP32 accumulator are private to one vector core.
// The ring is released by V only after Cast has consumed its BF16 row.
CATLASS_DEVICE void fetchAndSumWeightedExpertOutputs(const StripeArgs& p,
                                                     uint32_t begin,
                                                     uint32_t end) {
  using namespace AscendC;
  SetSyncBaseAddr(p.sync);
  const uint32_t local = p.localExperts;
  constexpr uint32_t experts = ::mega_moe_ec::kExperts;
  constexpr uint32_t d = modelDim, depth = 4, bytes = kExpertRowBytes;
  const uint32_t maxPosition = local * p.capacity;
  GlobalTensor<int32_t> slots;
  GlobalTensor<float> weights;
  GlobalTensor<bfloat16_t> src, dst;
  slots.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.slots));
  weights.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.scales));
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.window));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.out));
  LocalTensor<bfloat16_t> ring(TPosition::VECIN, 0, d * depth);
  LocalTensor<float> temp(TPosition::VECCALC, bytes * depth, d);
  LocalTensor<float> sum(TPosition::VECCALC, bytes * (depth + 2), d);
  LocalTensor<bfloat16_t> out(TPosition::VECOUT, bytes * (depth + 4), d);
  auto line = tla::MakeLayout(tla::MakeShape(1u, d), tla::MakeStride(d, 1u));
  auto gm = tla::MakeTensor(src, line, Arch::PositionGM{});
  auto ub = tla::MakeTensor(ring, line, Arch::PositionUB{});
  Catccos::Comm::Tile::
      TileRemoteCopyShmemToLocalUb<Arch::AtlasA2, decltype(ub), decltype(gm)>
          get;
  for (uint32_t j = 0; j < depth; ++j) {
    SetFlag<HardEvent::V_MTE2>(j);
  }
  SetFlag<HardEvent::MTE3_V>(0);
  for (uint32_t row = begin + GetBlockIdx(); row < end; row += p.workers) {
    uint32_t count = 0, done = 0;
    float pending[depth];
    // Drain the ring after the final expert, never truncating heavily routed
    // tokens.
    for (uint32_t e = 0; e < experts || done < count; ++e) {
      if (e < experts) {
        const uint32_t pos = slots.GetValue(row * experts + e);
        if (!pos || pos > maxPosition) {
          continue;
        }
        const uint32_t j = count % depth;
        WaitFlag<HardEvent::V_MTE2>(j);
        auto target = tla::MakeTensor(ring[j * d], line, Arch::PositionUB{});
        auto ptr = reinterpret_cast<__gm__ bfloat16_t*>(p.window) +
                   uint64_t(pos - 1) * d;
        GlobalTensor<bfloat16_t> sourceRow;
        sourceRow.SetGlobalBuffer(ptr);
        auto origin = tla::MakeTensor(sourceRow, line, Arch::PositionGM{});
        get(target, origin, e / local, j);
        SetFlag<HardEvent::MTE2_V>(j);
        pending[j] = weights.GetValue(row * experts + e);
        ++count;
        if (count - done < depth) {
          continue;
        }
      }
      const uint32_t j = done % depth;
      WaitFlag<HardEvent::MTE2_V>(j);
      Cast(temp, ring[j * d], RoundMode::CAST_NONE, d);
      SetFlag<HardEvent::V_MTE2>(j);
      PipeBarrier<PIPE_V>();
      if (!done) {
        Muls(sum, temp, pending[j], d);
      } else {
        Muls(temp, temp, pending[j], d);
        PipeBarrier<PIPE_V>();
        Add(sum, sum, temp, d);
      }
      PipeBarrier<PIPE_V>();
      ++done;
    }
    if (!count) {
      Duplicate(sum, 0.0f, d);
      PipeBarrier<PIPE_V>();
    }
    WaitFlag<HardEvent::MTE3_V>(0);
    Cast(out, sum, RoundMode::CAST_RINT, d);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(dst[row * d], out, d);
    SetFlag<HardEvent::MTE3_V>(0);
    PipeBarrier<PIPE_V>();
  }
  WaitFlag<HardEvent::MTE3_V>(0);
  for (uint32_t j = 0; j < depth; ++j) {
    WaitFlag<HardEvent::V_MTE2>(j);
  }
  PipeBarrier<PIPE_ALL>();
}

// Each AIV handles one intermediate tile. Two slots alternate gate and up.
// Inputs and outputs have separate events and a single writer reuses FP32
// scratch.
CATLASS_DEVICE void swigluTiles(GM_ADDR input,
                                GM_ADDR output,
                                uint32_t rows,
                                uint32_t width,
                                uint32_t workers,
                                uint32_t padding = 0) {
  using namespace AscendC;
  constexpr uint32_t tileWidth = ::mega_moe_ec::kIntermediate,
                     bytes = tileWidth * 2;
  GlobalTensor<bfloat16_t> src, dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
  LocalTensor<bfloat16_t> inputs(TPosition::VECIN, 0, 4 * tileWidth);
  LocalTensor<bfloat16_t> outputs(TPosition::VECOUT, 4 * bytes, 2 * tileWidth);
  LocalTensor<float> gate(TPosition::VECCALC, 6 * bytes, tileWidth);
  LocalTensor<float> up(TPosition::VECCALC, 8 * bytes, tileWidth);
  LocalTensor<float> denom(TPosition::VECCALC, 10 * bytes, tileWidth);
  const uint32_t cols = width / tileWidth;
  for (uint32_t j = 0; j < 2; ++j) {
    SetFlag<HardEvent::V_MTE2>(j);
    SetFlag<HardEvent::MTE3_V>(j);
  }
  uint32_t j = 0;
  for (uint32_t i = GetBlockIdx(); i < rows * cols; i += workers) {
    auto a = inputs[j * 2 * tileWidth];
    auto b = inputs[(j * 2 + 1) * tileWidth];
    auto out = outputs[j * tileWidth];
    const uint64_t offset =
        uint64_t(i / cols) * width * 2 + i % cols * tileWidth;
    WaitFlag<HardEvent::V_MTE2>(j);
    DataCopy(a, src[offset], tileWidth);
    DataCopy(b, src[offset + width], tileWidth);
    SetFlag<HardEvent::MTE2_V>(j);
    WaitFlag<HardEvent::MTE2_V>(j);
    Cast(gate, a, RoundMode::CAST_NONE, tileWidth);
    Cast(up, b, RoundMode::CAST_NONE, tileWidth);
    SetFlag<HardEvent::V_MTE2>(j);
    PipeBarrier<PIPE_V>();
    Muls(denom, gate, -1.0f, tileWidth);
    PipeBarrier<PIPE_V>();
    Exp(denom, denom, tileWidth);
    PipeBarrier<PIPE_V>();
    Adds(denom, denom, 1.0f, tileWidth);
    PipeBarrier<PIPE_V>();
    Div(gate, gate, denom, tileWidth);
    PipeBarrier<PIPE_V>();
    Mul(gate, gate, up, tileWidth);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE3_V>(j);
    Cast(out, gate, RoundMode::CAST_RINT, tileWidth);
    SetFlag<HardEvent::V_MTE3>(j);
    WaitFlag<HardEvent::V_MTE3>(j);
    DataCopy(dst[uint64_t(i) * tileWidth + uint64_t(i / cols) * padding],
             out,
             tileWidth);
    SetFlag<HardEvent::MTE3_V>(j);
    PipeBarrier<PIPE_V>();
    j ^= 1;
  }
  for (uint32_t slot = 0; slot < 2; ++slot) {
    WaitFlag<HardEvent::V_MTE2>(slot);
    WaitFlag<HardEvent::MTE3_V>(slot);
  }
  PipeBarrier<PIPE_ALL>();
}

// One stripe covers exactly one expert. The caller already offsets its weights.
template <bool Nz>
struct ProjectionParams {
  GemmCoord problemShape;
  GM_ADDR ptrA;
  layout::RowMajor layoutA;
  GM_ADDR ptrB;
  WeightLayout<Nz> layoutB;
  GM_ADDR ptrC;
  layout::RowMajor layoutC;
};

// Contiguous ND [M,K] times logical [K,N] with the selected weight layout.
// The K rotation changes FP32 summation order. Keep all routing logits on
// their original path, including the narrow shared gate projection.
template <bool Nz, int M, int N, class Order>
struct PrefetchedProjection {
  static constexpr bool kNz = Nz;
  using Policy = Gemm::MmadAtlasA2Preload<true, true>;
  using Compute = Gemm::Block::BlockMmad<Policy,
                                         GemmShape<M, N, 256>,
                                         GemmShape<M, N, 64>,
                                         Row,
                                         Weight<Nz>,
                                         Row>;
  struct Tile {
    GemmCoord shape;
    int64_t a, b, c;
  };
  CATLASS_DEVICE static Tile locate(Order& order,
                                    const ProjectionParams<Nz>& p,
                                    uint32_t task) {
    auto coord = order.GetBlockCoord(task);
    auto shape = order.GetActualBlockShape(coord);
    int64_t row = int64_t(coord.m()) * M, col = int64_t(coord.n()) * N;
    return {shape,
            row * p.layoutA.stride(0),
            p.layoutB.GetOffset(MatrixCoord(0, uint32_t(col))),
            row * p.problemShape.n() + col};
  }
  CATLASS_DEVICE static void run(const ProjectionParams<Nz>& p,
                                 Arch::Resource<Arch::AtlasA2>& resources) {
    Order order(p.problemShape, MakeCoord(uint32_t(M), uint32_t(N)));
    auto limit = order.GetCoreLoops();
    uint32_t idx = AscendC::GetBlockIdx();
    if (idx >= limit) return;
    Compute block(resources);
    AscendC::GlobalTensor<bfloat16_t> a, b, c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.ptrA));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.ptrB));
    c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.ptrC));
    auto current = locate(order, p, idx);
    for (auto i = idx; i < limit; i += AscendC::GetBlockNum()) {
      auto j = i + AscendC::GetBlockNum();
      bool more = j < limit;
      auto next = more ? locate(order, p, j) : current;
      block(a[current.a],
            p.layoutA,
            b[current.b],
            p.layoutB,
            c[current.c],
            p.layoutC,
            a[next.a],
            b[next.b],
            current.shape,
            next.shape,
            i == idx,
            more);
      current = next;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
  }
};

// Routed FC1 and both kinds of FC2 prefer a tall tile.
// The wider shared FC1 reuses weights along M with the opposite traversal.
template <bool Nz>
using TallProjection =
    PrefetchedProjection<Nz,
                         256,
                         128,
                         Gemm::Block::GemmIdentityBlockSwizzle<5, 0>>;
template <bool Nz>
using WideProjection =
    PrefetchedProjection<Nz,
                         128,
                         256,
                         Gemm::Block::GemmIdentityBlockSwizzle<8, 1>>;

// Apply both branch weights in UB, rounding each product to BF16 before
// the final addition. Each AIV owns a disjoint set of complete token rows.
CATLASS_DEVICE void mergeExpertOutputs(GM_ADDR routed,
                                       GM_ADDR shared,
                                       GM_ADDR gates,
                                       uint32_t rows,
                                       uint32_t workers,
                                       float routedScale) {
  using namespace AscendC;
  constexpr uint32_t d = modelDim, bytes = kExpertRowBytes;
  GlobalTensor<bfloat16_t> r, s;
  r.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(routed));
  s.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared));
  LocalTensor<bfloat16_t> input(TPosition::VECIN, 0, 4 * d);
  LocalTensor<bfloat16_t> output(TPosition::VECOUT, 4 * bytes, 2 * d);
  LocalTensor<float> a(TPosition::VECCALC, 6 * bytes, d);
  LocalTensor<float> b(TPosition::VECCALC, 8 * bytes, d);
  for (uint32_t j = 0; j < 2; ++j) {
    SetFlag<HardEvent::V_MTE2>(j);
    SetFlag<HardEvent::MTE3_V>(j);
  }
  constexpr uint32_t batch = 64;
  constexpr uint32_t lane = batch * ::mega_moe_ec::kGateWidth;
  constexpr uint32_t start = 10 * bytes;
  static_assert(start + lane * 10 <= 192 * 1024);
  GlobalTensor<bfloat16_t> logits;
  logits.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gates));
  LocalTensor<bfloat16_t> raw(TPosition::VECIN, start, lane);
  LocalTensor<float> prob(TPosition::VECCALC, start + 2 * lane, lane);
  LocalTensor<float> ones(TPosition::VECCALC, start + 6 * lane, lane);
  uint32_t j = 0;
  for (uint32_t i = 0;; ++i) {
    uint32_t row = (GetBlockIdx() + i / batch * workers) * batch + i % batch;
    if (row >= rows) break;
    if (i % batch == 0) {
      // Gate GEMM stores one logit per padded row.
      uint32_t n =
          (rows - row < batch ? rows - row : batch) * ::mega_moe_ec::kGateWidth;
      PipeBarrier<PIPE_ALL>();
      DataCopy(raw, logits[row * ::mega_moe_ec::kGateWidth], n);
      SetFlag<HardEvent::MTE2_V>(0);
      WaitFlag<HardEvent::MTE2_V>(0);
      Cast(prob, raw, RoundMode::CAST_NONE, n);
      Duplicate(ones, 1.0f, n);
      PipeBarrier<PIPE_V>();
      Muls(prob, prob, -1.0f, n);
      PipeBarrier<PIPE_V>();
      Exp(prob, prob, n);
      PipeBarrier<PIPE_V>();
      Adds(prob, prob, 1.0f, n);
      PipeBarrier<PIPE_V>();
      Div(prob, ones, prob, n);
      PipeBarrier<PIPE_V>();
      Cast(raw, prob, RoundMode::CAST_RINT, n);
      PipeBarrier<PIPE_V>();
      Cast(prob, raw, RoundMode::CAST_NONE, n);
      SetFlag<HardEvent::V_S>(0);
      WaitFlag<HardEvent::V_S>(0);
    }
    const float gate = prob.GetValue(i % batch * ::mega_moe_ec::kGateWidth);
    auto left = input[2 * j * d];
    auto right = input[(2 * j + 1) * d];
    auto out = output[j * d];
    WaitFlag<HardEvent::V_MTE2>(j);
    DataCopy(left, r[row * d], d);
    DataCopy(right, s[row * d], d);
    SetFlag<HardEvent::MTE2_V>(j);
    WaitFlag<HardEvent::MTE2_V>(j);
    Cast(a, left, RoundMode::CAST_NONE, d);
    Cast(b, right, RoundMode::CAST_NONE, d);
    PipeBarrier<PIPE_V>();
    Muls(a, a, routedScale, d);
    Muls(b, b, gate, d);
    PipeBarrier<PIPE_V>();
    Cast(left, a, RoundMode::CAST_RINT, d);
    Cast(right, b, RoundMode::CAST_RINT, d);
    PipeBarrier<PIPE_V>();
    Cast(a, left, RoundMode::CAST_NONE, d);
    Cast(b, right, RoundMode::CAST_NONE, d);
    SetFlag<HardEvent::V_MTE2>(j);
    PipeBarrier<PIPE_V>();
    Add(a, a, b, d);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE3_V>(j);
    Cast(out, a, RoundMode::CAST_RINT, d);
    SetFlag<HardEvent::V_MTE3>(j);
    WaitFlag<HardEvent::V_MTE3>(j);
    DataCopy(r[row * d], out, d);
    SetFlag<HardEvent::MTE3_V>(j);
    PipeBarrier<PIPE_V>();
    j ^= 1;
  }
  for (uint32_t n = 0; n < 2; ++n) {
    WaitFlag<HardEvent::V_MTE2>(n);
    WaitFlag<HardEvent::MTE3_V>(n);
  }
  PipeBarrier<PIPE_ALL>();
}

using TileResource = Arch::Resource<Arch::AtlasA2>;

// Each token stripe comprises full CATLASS tiles plus at most one ragged tail.
// The optional split after the first sample keeps the tuned two-sample
// boundaries. All remaining samples share one contiguous expert range.
struct ExpertStripe {
  uint32_t expert, offset, count;
};

struct StripeLayout {
  uint32_t rows, head, capacity, firstCapacity, secondCapacity;
  uint32_t firstExpert, first, second, sample0, tasks;

  CATLASS_DEVICE explicit StripeLayout(const StripeArgs& p)
      : rows(p.rows),
        capacity(p.capacity),
        firstCapacity(p.firstCapacity),
        secondCapacity(p.capacity - p.firstCapacity) {
    // A short first sample may fit entirely in the first stripe, even when
    // the profile does not request a separate head.
    head = p.head && p.head < rows ? p.head : rows;
    if (head > firstCapacity) head = firstCapacity;
    firstExpert = 1 + (firstCapacity - head + rows - 1) / rows;
    first = (firstCapacity + rows - 1) / rows;
    second = (secondCapacity + rows - 1) / rows;
    sample0 = firstExpert + (p.localExperts - 1) * first;
    tasks = sample0 + p.localExperts * second;
  }

  CATLASS_DEVICE ExpertStripe at(uint32_t task) const {
    if (task == 0) return {0, 0, head};
    bool tail = task >= sample0;
    uint32_t id = 0, start = 0;
    if (task < firstExpert) {
      start = head + (task - 1) * rows;
    } else {
      uint32_t index = tail ? task - sample0 : task - firstExpert;
      uint32_t blocks = tail ? second : first;
      id = (tail ? 0 : 1) + index / blocks;
      start = index % blocks * rows;
    }
    uint32_t left = (tail ? secondCapacity : firstCapacity) - start;
    return {id,
            id * capacity + (tail ? firstCapacity : 0) + start,
            left < rows ? left : rows};
  }
};

// Samples packed for one expert are contiguous. Keep a short first stripe
// for startup, then balance the remaining work in multiples of three M tiles.
struct ExpertWavePlan {
  static constexpr uint32_t wave = 768;
  StripeLayout original;
  uint32_t tasks, head, remainderStripes, fullStripes;
  bool enabled;

  CATLASS_DEVICE explicit ExpertWavePlan(const StripeArgs& p)
      : original(p), tasks(original.tasks), head(0), remainderStripes(0),
        fullStripes(0), enabled(p.localExperts == 3 &&
                                p.firstCapacity < p.capacity && p.rows >= 3072) {
    if (!enabled) return;
    const uint32_t limit = p.rows / wave * wave;
    head = p.capacity <= p.rows ? p.capacity : 1536;
    remainderStripes = (uint64_t(p.capacity - head) + limit - 1) / limit;
    fullStripes = (uint64_t(p.capacity) + limit - 1) / limit;
    tasks = 1 + remainderStripes + 2 * fullStripes;
  }

  CATLASS_DEVICE static uint32_t cut(uint32_t part,
                                     uint32_t parts,
                                     uint32_t rows) {
    if (part == 0) return 0;
    if (part == parts) return rows;
    const uint64_t divisor = uint64_t(wave) * parts;
    return (uint64_t(part) * rows + divisor - 1) / divisor * wave;
  }

  CATLASS_DEVICE ExpertStripe at(uint32_t task) const {
    if (!enabled) return original.at(task);
    if (task == 0) return {0, 0, head};
    uint32_t expert = 0, index = task - 1;
    uint32_t start = head, parts = remainderStripes;
    if (index >= remainderStripes) {
      index -= remainderStripes;
      expert = 1 + index / fullStripes;
      index %= fullStripes;
      start = 0;
      parts = fullStripes;
    }
    const uint32_t rows = original.capacity - start;
    const uint32_t begin = cut(index, parts, rows);
    const uint32_t end = cut(index + 1, parts, rows);
    return {expert, expert * original.capacity + start + begin, end - begin};
  }
};

template <class Projection>
CATLASS_DEVICE void projectRows(TileResource& res,
                                GM_ADDR x,
                                GM_ADDR w,
                                GM_ADDR y,
                                uint32_t m,
                                uint32_t n,
                                uint32_t k,
                                uint32_t pad = 0) {
  ProjectionParams<Projection::kNz> params{
      GemmCoord(m, n, k),
      x,
      layout::RowMajor(m, k, k + pad),
      w,
      weightLayout<Projection::kNz>(k, n, pad),
      y,
      layout::RowMajor(m, n)};
  Projection::run(params, res);
}

// Keep the original non-shuffled accumulation order for the shared gate.
template <bool Nz>
CATLASS_DEVICE void projectGate(TileResource& res,
                                GM_ADDR x,
                                GM_ADDR w,
                                GM_ADDR y,
                                uint32_t localRows) {
  using Mmad = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>,
                                      GemmShape<128, 256, 256>,
                                      GemmShape<128, 256, 64>,
                                      Row,
                                      Weight<Nz>,
                                      Row>;
  Mmad block(res);
  AscendC::GlobalTensor<bfloat16_t> a, b, c;
  a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
  b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w));
  c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y));
  constexpr uint32_t columns = ::mega_moe_ec::kGateWidth;
  auto la = layout::RowMajor(localRows, modelDim);
  auto lb = weightLayout<Nz>(modelDim, columns);
  auto lc = layout::RowMajor(localRows, columns);
  for (uint32_t row = AscendC::GetBlockIdx() * 128; row < localRows;
       row += 128 * AscendC::GetBlockNum()) {
    auto m = localRows - row < 128 ? localRows - row : 128;
    block(a[row * modelDim],
          la,
          b,
          lb,
          c[row * columns],
          lc,
          GemmCoord(m, columns, modelDim));
  }
  AscendC::PipeBarrier<PIPE_ALL>();
}

// All expert results are available after the cross-rank fence. Each owner
// row is visited once regardless of the number or order of packed samples.
CATLASS_DEVICE void combineReleasedRows(const StripeArgs& p,
                                        uint32_t part,
                                        uint32_t parts) {
  const uint32_t begin = uint64_t(p.localRows) * part / parts;
  const uint32_t end = uint64_t(p.localRows) * (part + 1) / parts;
  fetchAndSumWeightedExpertOutputs(p, begin, end);
}

// AIC and AIV execute identical, rank-independent tick counts. A stripe tail
// changes only the transfer/GEMM shape, never the number of mixed barriers.
template <bool Nz>
CATLASS_DEVICE void expertStripePipeline(const StripeArgs& p,
                                         TileResource* res) {
  const ExpertWavePlan plan(p);
  const uint32_t localRows = p.localRows;
  const uint32_t r = p.rows, sr = p.sharedRows, tasks = plan.tasks;
  const uint32_t release = tasks + 3;
  const uint32_t sharedTasks = (localRows + sr - 1) / sr;
  const uint32_t sharedStart = release - p.overlap;
  const uint32_t end = sharedStart + sharedTasks + 2;
  // Only ND shared FC2 needs a padded row pitch. NZ reads the packed W2
  // directly.
  const uint32_t pad = !Nz && p.width == ::mega_moe_ec::kMaxSharedWidth
                           ? ::mega_moe_ec::kSharedPad
                           : 0;
  const uint32_t pitch = p.width + pad;
  const uint32_t routed = r * ::mega_moe_ec::kIntermediate;
  const uint32_t upSlot =
      (routed > sr * p.width ? routed : sr * p.width) * 2 * sizeof(bfloat16_t);
  const uint32_t actSlot =
      (routed > sr * pitch ? routed : sr * pitch) * sizeof(bfloat16_t);
  // Shared FC1 may occupy up to two empty FC1 slots at the routed tail.
  // Use absolute tick parity and the larger of the routed and shared
  // footprints for each slot, even when shared tiles have fewer rows.
  for (uint32_t t = 0; t < end; ++t) {
    uint32_t now = t % 2, prev = now ^ 1;
    if constexpr (g_coreType == AscendC::AIV) {
      if (t == release) {
        Catccos::Arch::ShmemComm comm{
            Catccos::Arch::ShmemComm::Params(p.window)};
        comm.CrossRankSync();
      }
      if (t < tasks) {
        auto a = plan.at(t);
        gatherExpertInputsByTokenId(p.published,
                                    p.ids + a.offset * sizeof(int32_t),
                                    p.packed + now * r * kExpertRowBytes,
                                    a.count,
                                    p.localRows,
                                    p.validTokens,
                                    p.sync,
                                    p.workers);
      }
      if (t >= 2 && t < tasks + 2) {
        auto a = plan.at(t - 2);
        swigluTiles(p.up + now * upSlot,
                    p.act + now * actSlot,
                    a.count,
                    ::mega_moe_ec::kIntermediate,
                    p.workers);
      }
      if (t > sharedStart && t <= sharedStart + sharedTasks) {
        uint32_t left = localRows - (t - sharedStart - 1) * sr;
        swigluTiles(p.up + now * upSlot,
                    p.act + now * actSlot,
                    left < sr ? left : sr,
                    p.width,
                    p.workers,
                    pad);
      }
      if (t >= release) {
        combineReleasedRows(p, t - release, end - release);
      }
      if (t == 2 && pad) {
        copyRowsWithPitch<::mega_moe_ec::kNarrowSharedWidth>(
            p.sw2, p.packedW2, modelDim, p.width, pitch, p.workers);
      }
    } else {
      if (t >= 1 && t < tasks + 1) {
        auto a = plan.at(t - 1);
        projectRows<TallProjection<Nz>>(*res,
                                        p.packed + prev * r * kExpertRowBytes,
                                        p.w1 + a.expert * w2Bytes * 2,
                                        p.up + prev * upSlot,
                                        a.count,
                                        kRoutedFc1Width,
                                        modelDim);
      }
      if (t >= 3 && t < release) {
        auto a = plan.at(t - 3);
        projectRows<TallProjection<Nz>>(
            *res,
            p.act + prev * actSlot,
            p.w2 + a.expert * w2Bytes,
            p.window + uint64_t(a.offset) * kExpertRowBytes,
            a.count,
            modelDim,
            ::mega_moe_ec::kIntermediate);
      }
      if (t >= sharedStart && t < sharedStart + sharedTasks) {
        uint32_t begin = (t - sharedStart) * sr, left = localRows - begin;
        projectRows<WideProjection<Nz>>(*res,
                                        p.x + uint64_t(begin) * kExpertRowBytes,
                                        p.sw1,
                                        p.up + prev * upSlot,
                                        left < sr ? left : sr,
                                        p.width * 2,
                                        modelDim);
      }
      if (t >= sharedStart + 2) {
        uint32_t begin = (t - sharedStart - 2) * sr, left = localRows - begin;
        projectRows<TallProjection<Nz>>(
            *res,
            p.act + prev * actSlot,
            pad ? p.packedW2 : p.sw2,
            p.shared + uint64_t(begin) * kExpertRowBytes,
            left < sr ? left : sr,
            modelDim,
            p.width,
            pad);
      }
    }
    AscendC::SyncAll<false>();
  }
  if constexpr (g_coreType == AscendC::AIV) {
    Catccos::Arch::ShmemComm comm{Catccos::Arch::ShmemComm::Params(p.window)};
    comm.CrossRankSync();  // no rank can reuse the symmetric bank before the
                           // last reader
  } else {
    projectGate<Nz>(*res, p.shared, p.gate, p.logits, localRows);
  }
  AscendC::SyncAll<false>();
  if constexpr (g_coreType == AscendC::AIV) {
    mergeExpertOutputs(
        p.out, p.shared, p.logits, localRows, p.workers, p.routedScale);
  }
}

template <bool Nz>
CATLASS_DEVICE void RunExperts(const StripeArgs& p) {
  AscendC::SetSyncBaseAddr(p.sync);
  if constexpr (g_coreType == AscendC::AIC) {
    TileResource resources;
    expertStripePipeline<Nz>(p, &resources);
  } else {
    expertStripePipeline<Nz>(p, nullptr);
  }
}
}  // namespace
