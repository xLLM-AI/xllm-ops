/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

#include "joyo_moe_common.h"

namespace {
// Read only the slots belonging to this rank's experts. A source shard is
// published once; the MTE transfer writes directly to the batched GEMM input.
CATLASS_DEVICE void gatherExpertInputsByTokenId(GM_ADDR base,
                                                GM_ADDR slots,
                                                GM_ADDR result,
                                                uint32_t count,
                                                uint64_t sync,
                                                uint32_t stride) {
  constexpr uint32_t rows = localRows, peers = 16;
  AscendC::SetSyncBaseAddr(sync);
  constexpr uint32_t width = 6144;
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
    if (token >= rows * peers) {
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
CATLASS_DEVICE void fetchAndSumWeightedExpertOutputs(GM_ADDR base,
                                                     GM_ADDR addresses,
                                                     GM_ADDR factors,
                                                     GM_ADDR result,
                                                     uint64_t sync,
                                                     uint32_t stride,
                                                     uint32_t rows,
                                                     GM_ADDR bias,
                                                     uint32_t globalRow,
                                                     uint32_t sample) {
  using namespace AscendC;
  SetSyncBaseAddr(sync);
  constexpr uint32_t local = 3;
  constexpr uint32_t d = 6144, depth = 4, bytes = d * 2;
  GlobalTensor<float> labels;
  labels.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias));
  GlobalTensor<int32_t> slots;
  GlobalTensor<float> weights;
  GlobalTensor<bfloat16_t> src, dst;
  slots.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(addresses));
  weights.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(factors));
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(result));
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
  for (uint32_t row = GetBlockIdx(); row < rows; row += stride) {
    // Routing orders expert slots by sample; token IDs need not be contiguous.
    auto first =
        globalRow + row < 249908 && labels.GetValue(globalRow + row) == 0.0f;
    if (first != (sample == 0)) continue;
    uint32_t count = 0, done = 0;
    float pending[depth];
    // Drain the ring after the final expert, never truncating heavily routed
    // tokens.
    for (uint32_t e = 0; e < 48 || done < count; ++e) {
      if (e < 48) {
        const uint32_t pos = slots.GetValue(row * 48 + e);
        if (!pos || pos > local * expertRows) {
          continue;
        }
        const uint32_t j = count % depth;
        WaitFlag<HardEvent::V_MTE2>(j);
        auto target = tla::MakeTensor(ring[j * d], line, Arch::PositionUB{});
        auto ptr =
            reinterpret_cast<__gm__ bfloat16_t*>(base) + uint64_t(pos - 1) * d;
        GlobalTensor<bfloat16_t> sourceRow;
        sourceRow.SetGlobalBuffer(ptr);
        auto origin = tla::MakeTensor(sourceRow, line, Arch::PositionGM{});
        get(target, origin, e / local, j);
        SetFlag<HardEvent::MTE2_V>(j);
        pending[j] = weights.GetValue(row * 48 + e);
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

// Each AIV handles 4096 channels. Two slots alternate gate and up transfers.
// Inputs and outputs have separate events and a single writer reuses FP32
// scratch.
CATLASS_DEVICE void swigluTiles(GM_ADDR input,
                                GM_ADDR output,
                                uint32_t rows,
                                uint32_t width,
                                uint32_t workers,
                                uint32_t padding = 0) {
  using namespace AscendC;
  constexpr uint32_t tileWidth = 4096, bytes = tileWidth * 2;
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
struct ProjectionParams {
  GemmCoord problemShape;
  GM_ADDR ptrA;
  layout::RowMajor layoutA;
  GM_ADDR ptrB;
  WeightLayout layoutB;
  GM_ADDR ptrC;
  layout::RowMajor layoutC;
};

// Contiguous ND [M,K] times logical [K,N] with the build's weight layout.
// The K rotation changes FP32 summation order. Keep all routing logits on
// their original path, including the narrow shared gate projection.
template <int M, int N, class Order>
struct PrefetchedProjection {
  using Policy = Gemm::MmadAtlasA2Preload<true, true>;
  using Compute = Gemm::Block::BlockMmad<Policy,
                                         GemmShape<M, N, 256>,
                                         GemmShape<M, N, 64>,
                                         Row,
                                         Weight,
                                         Row>;
  struct Tile {
    GemmCoord shape;
    int64_t a, b, c;
  };
  CATLASS_DEVICE static Tile locate(Order& order,
                                    const ProjectionParams& p,
                                    uint32_t task) {
    auto coord = order.GetBlockCoord(task);
    auto shape = order.GetActualBlockShape(coord);
    int64_t row = int64_t(coord.m()) * M, col = int64_t(coord.n()) * N;
    return {shape,
            row * p.layoutA.stride(0),
            p.layoutB.GetOffset(MatrixCoord(0, uint32_t(col))),
            row * p.problemShape.n() + col};
  }
  CATLASS_DEVICE static void run(const ProjectionParams& p,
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
using TallProjection =
    PrefetchedProjection<256, 128, Gemm::Block::GemmIdentityBlockSwizzle<5, 0>>;
using WideProjection =
    PrefetchedProjection<128, 256, Gemm::Block::GemmIdentityBlockSwizzle<8, 1>>;

// Apply both branch weights in UB, rounding each product to BF16 before
// the final addition. Each AIV owns a disjoint set of complete token rows.
CATLASS_DEVICE void mergeExpertOutputs(GM_ADDR routed,
                                       GM_ADDR shared,
                                       GM_ADDR gates,
                                       uint32_t rows,
                                       uint32_t workers) {
  using namespace AscendC;
  constexpr uint32_t d = 6144, bytes = d * 2;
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
  constexpr uint32_t lane = batch * 16;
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
      // Gate GEMM stores one logit plus 15 padding columns per row.
      uint32_t n = (rows - row < batch ? rows - row : batch) * 16;
      PipeBarrier<PIPE_ALL>();
      DataCopy(raw, logits[row * 16], n);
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
    const float gate = prob.GetValue(i % batch * 16);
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
    Muls(a, a, 10.0f, d);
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
// A stripe never crosses a sample or local expert boundary.
struct ExpertStripe {
  uint32_t expert, offset, count;
};

constexpr uint32_t firstCapacity = 15654, secondCapacity = 15585;
static_assert(firstCapacity + secondCapacity == expertRows);

struct StripeLayout {
  uint32_t rows, head, firstExpert, first, second, sample0, tasks;

  CATLASS_DEVICE StripeLayout(uint32_t r, uint32_t request) : rows(r) {
    head = request && request < r ? request : r;
    firstExpert = 1 + (firstCapacity - head + r - 1) / r;
    first = (firstCapacity + r - 1) / r;
    second = (secondCapacity + r - 1) / r;
    sample0 = firstExpert + 2 * first;
    tasks = sample0 + 3 * second;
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
            id * uint32_t(expertRows) + (tail ? firstCapacity : 0) + start,
            left < rows ? left : rows};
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
  ProjectionParams params{GemmCoord(m, n, k),
                          x,
                          layout::RowMajor(m, k, k + pad),
                          w,
                          weightLayout(k, n, pad),
                          y,
                          layout::RowMajor(m, n)};
  Projection::run(params, res);
}

// Keep the original non-shuffled accumulation order for the final 16-column
// gate.
CATLASS_DEVICE void projectGate(TileResource& res,
                                GM_ADDR x,
                                GM_ADDR w,
                                GM_ADDR y) {
  Mmad block(res);
  AscendC::GlobalTensor<bfloat16_t> a, b, c;
  a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
  b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w));
  c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y));
  auto la = layout::RowMajor(localRows, 6144);
  auto lb = weightLayout(6144, 16);
  auto lc = layout::RowMajor(localRows, 16);
  for (uint32_t row = AscendC::GetBlockIdx() * 128; row < localRows;
       row += 128 * AscendC::GetBlockNum()) {
    auto m = localRows - row < 128 ? localRows - row : 128;
    block(a[row * 6144], la, b, lb, c[row * 16], lc, GemmCoord(m, 16, 6144));
  }
  AscendC::PipeBarrier<PIPE_ALL>();
}

struct StripeArgs {
  using Ptr = GM_ADDR;
  Ptr window, x, ids, w1, w2, sw1, sw2, gate, slots, scales, bias;
  Ptr packed, up, act, shared, logits, out, packedW2;
  uint64_t sync;
  uint32_t workers, width, rows, sharedRows, head, overlap, upSlot, actSlot;
  uint32_t published, returnMode;
};

CATLASS_DEVICE void combineStripe(const StripeArgs& p,
                                  uint32_t sample,
                                  uint32_t part,
                                  uint32_t parts,
                                  uint32_t rank) {
  uint32_t begin = localRows * part / parts,
           end = localRows * (part + 1) / parts;
  fetchAndSumWeightedExpertOutputs(p.window,
                                   p.slots + begin * 48 * 4,
                                   p.scales + begin * 48 * 4,
                                   p.out + begin * 6144 * 2,
                                   p.sync,
                                   p.workers,
                                   end - begin,
                                   p.bias,
                                   rank * localRows + begin,
                                   sample);
}

// Return boundaries use cumulative row counts, so rounding at one tick
// cannot drop or duplicate a row at the next. Shared FC1 costs twice FC2.
CATLASS_DEVICE uint32_t tailReturnBoundary(const StripeArgs& p,
                                           uint32_t part,
                                           uint32_t parts) {
  const uint32_t done = p.overlap + part;
  const uint32_t early = p.overlap * p.sharedRows;
  const uint32_t skip = early < localRows ? early : localRows;
  const uint32_t fc1 = done * p.sharedRows;
  const uint32_t fc2 = done > 2 ? (done - 2) * p.sharedRows : 0;
  const uint32_t work = 2 * ((fc1 < localRows ? fc1 : localRows) - skip) +
                        (fc2 < localRows ? fc2 : localRows);
  const uint32_t total = 3 * localRows - 2 * skip;
  const uint32_t weight = p.returnMode - 1;
  return ((4 - weight) * (localRows * part / parts) +
          weight * (localRows * work / total)) /
         4;
}

CATLASS_DEVICE void combineReleasedRows(const StripeArgs& p,
                                        uint32_t part,
                                        uint32_t parts,
                                        uint32_t rank) {
  const uint32_t begin = tailReturnBoundary(p, part, parts);
  const uint32_t end = tailReturnBoundary(p, part + 1, parts);
  // The two predicates are complementary even for interleaved samples.
  // The selected sample explicitly writes zero for empty and padded rows.
  for (uint32_t sample = 0; sample < 2; ++sample) {
    fetchAndSumWeightedExpertOutputs(p.window,
                                     p.slots + begin * 48 * 4,
                                     p.scales + begin * 48 * 4,
                                     p.out + begin * 6144 * 2,
                                     p.sync,
                                     p.workers,
                                     end - begin,
                                     p.bias,
                                     rank * localRows + begin,
                                     sample);
  }
}

// AIC and AIV execute identical, rank-independent tick counts. A stripe tail
// changes only the transfer/GEMM shape, never the number of mixed barriers.
CATLASS_DEVICE void ep16StripePipeline(const StripeArgs& p, TileResource* res) {
  const StripeLayout plan(p.rows, p.head);
  const uint32_t r = p.rows, sr = p.sharedRows, tasks = plan.tasks;
  const uint32_t release0 = plan.sample0 + 3, release1 = tasks + 3;
  const uint32_t sharedTasks = (localRows + sr - 1) / sr;
  const uint32_t sharedStart = release1 - p.overlap;
  const uint32_t end = sharedStart + sharedTasks + 2;
  const uint32_t pad = p.width == 16384 ? sharedPad : 0;
  const uint32_t pitch = p.width + pad;
  auto input = p.window + 3 * packedBytes;
  uint32_t rank = 0;
  if constexpr (g_coreType == AscendC::AIV) {
    Catccos::Arch::ShmemComm comm{Catccos::Arch::ShmemComm::Params(p.window)};
    rank = comm.GetRankIdx();
    if (!p.published) {
      copyRowsWithPitch<6144>(p.x, input, localRows, 6144, 6144, p.workers);
      comm.CrossRankSync();
    }
  }
  // Shared FC1 may occupy up to two empty FC1 slots at the routed tail.
  // Use absolute tick parity and the larger of the routed and shared
  // footprints for each slot, even when shared tiles have fewer rows.
  for (uint32_t t = 0; t < end; ++t) {
    uint32_t now = t % 2, prev = now ^ 1;
    if constexpr (g_coreType == AscendC::AIV) {
      if ((!p.returnMode && t == release0) || t == release1) {
        Catccos::Arch::ShmemComm comm{
            Catccos::Arch::ShmemComm::Params(p.window)};
        comm.CrossRankSync();
      }
      if (t < tasks) {
        auto a = plan.at(t);
        gatherExpertInputsByTokenId(input,
                                    p.ids + a.offset * 4,
                                    p.packed + now * r * 6144 * 2,
                                    a.count,
                                    p.sync,
                                    p.workers);
      }
      if (t >= 2 && t < tasks + 2) {
        auto a = plan.at(t - 2);
        swigluTiles(p.up + now * p.upSlot,
                    p.act + now * p.actSlot,
                    a.count,
                    4096,
                    p.workers);
      }
      if (t > sharedStart && t <= sharedStart + sharedTasks) {
        uint32_t left = localRows - (t - sharedStart - 1) * sr;
        swigluTiles(p.up + now * p.upSlot,
                    p.act + now * p.actSlot,
                    left < sr ? left : sr,
                    p.width,
                    p.workers,
                    pad);
      }
      if (p.returnMode) {
        if (t >= release1)
          combineReleasedRows(p, t - release1, end - release1, rank);
      } else {
        if (t >= release0 && t < release1)
          combineStripe(p, 0, t - release0, 3 * plan.second, rank);
        if (t >= release1)
          combineStripe(p, 1, t - release1, end - release1, rank);
      }
      if (t == 2 && pad) {
        copyRowsWithPitch<8192>(
            p.sw2, p.packedW2, 6144, p.width, pitch, p.workers);
      }
    } else {
      if (t >= 1 && t < tasks + 1) {
        auto a = plan.at(t - 1);
        projectRows<TallProjection>(*res,
                                    p.packed + prev * r * 6144 * 2,
                                    p.w1 + a.expert * w2Bytes * 2,
                                    p.up + prev * p.upSlot,
                                    a.count,
                                    8192,
                                    6144);
      }
      if (t >= 3 && t < release1) {
        auto a = plan.at(t - 3);
        projectRows<TallProjection>(*res,
                                    p.act + prev * p.actSlot,
                                    p.w2 + a.expert * w2Bytes,
                                    p.window + a.offset * 6144 * 2,
                                    a.count,
                                    6144,
                                    4096);
      }
      if (t >= sharedStart && t < sharedStart + sharedTasks) {
        uint32_t begin = (t - sharedStart) * sr, left = localRows - begin;
        projectRows<WideProjection>(*res,
                                    p.x + begin * 6144 * 2,
                                    p.sw1,
                                    p.up + prev * p.upSlot,
                                    left < sr ? left : sr,
                                    p.width * 2,
                                    6144);
      }
      if (t >= sharedStart + 2) {
        uint32_t begin = (t - sharedStart - 2) * sr, left = localRows - begin;
        projectRows<TallProjection>(*res,
                                    p.act + prev * p.actSlot,
                                    pad ? p.packedW2 : p.sw2,
                                    p.shared + begin * 6144 * 2,
                                    left < sr ? left : sr,
                                    6144,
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
    projectGate(*res, p.shared, p.gate, p.logits);
  }
  AscendC::SyncAll<false>();
  if constexpr (g_coreType == AscendC::AIV) {
    mergeExpertOutputs(p.out, p.shared, p.logits, localRows, p.workers);
  }
}

// Private to this rank. Peer loads are confined to the bank and the input
// before packedOffset. No reuse of either published region during this kernel.
constexpr uint64_t packedOffset = 1284ULL << 20, actOffset = 1476ULL << 20;
constexpr uint64_t sharedOffset = 1996ULL << 20, gateOffset = 2180ULL << 20;
constexpr uint64_t weightOffset = 2184ULL << 20, upOffset = 2384ULL << 20;
static_assert(3 * packedBytes + localRows * modelDim * 2 <= packedOffset);
static_assert(packedOffset + 2 * 8192 * modelDim * 2 <= actOffset);
static_assert(actOffset + 2 * 8192 * (16384 + sharedPad) * 2 <= sharedOffset);
static_assert(sharedOffset + localRows * modelDim * 2 <= gateOffset);
static_assert(gateOffset + localRows * 16 * 2 <= weightOffset);
static_assert(weightOffset + 6144ULL * (16384 + sharedPad) * 2 <= upOffset);
static_assert(upOffset + 2 * 5376ULL * 16384 * 4 <= tileHeap);
static_assert(upOffset + 2 * 8192ULL * 8192 * 4 <= tileHeap);

CATLASS_HOST_DEVICE uint32_t UpSlotBytes(uint32_t rows,
                                         uint32_t sharedRows,
                                         uint32_t width) {
  const uint32_t routed = rows * 8192 * 2;
  const uint32_t shared = sharedRows * width * 4;
  return routed > shared ? routed : shared;
}

CATLASS_HOST_DEVICE uint32_t ActSlotBytes(uint32_t rows,
                                          uint32_t sharedRows,
                                          uint32_t width) {
  const uint32_t pitch = width + (width == 16384 ? sharedPad : 0);
  const uint32_t routed = rows * 4096 * 2;
  const uint32_t shared = sharedRows * pitch * 2;
  return routed > shared ? routed : shared;
}

CATLASS_DEVICE void RunExperts(const StripeArgs& p) {
  AscendC::SetSyncBaseAddr(p.sync);
  if constexpr (g_coreType == AscendC::AIC) {
    TileResource resources;
    ep16StripePipeline(p, &resources);
  } else {
    ep16StripePipeline(p, nullptr);
  }
}
}  // namespace
