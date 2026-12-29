/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

namespace {
CATLASS_DEVICE uint32_t overlapRowBatch(const EcArgs& p) {
  if ((p.rows + 31) / 32 >= p.workers) return 32;
  return (p.rows + 15) / 16 >= p.workers ? 16 : 8;
}

CATLASS_DEVICE void overlapCombineRows(const EcArgs& p, uint32_t begin,
                                       uint32_t countRows,
                                       AscendC::LocalTensor<int32_t> slots,
                                       AscendC::LocalTensor<float> weights) {
  using namespace AscendC;
  const uint32_t local = ::mega_moe_ec::kExperts / p.ep;
  constexpr uint32_t experts = ::mega_moe_ec::kExperts;
  constexpr uint32_t d = modelDim, depth = 4, bytes = kExpertRowBytes;
  const uint32_t maxPosition = local * p.capacity;
  GlobalTensor<bfloat16_t> dst;
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.out));
  static_assert(bytes * (depth + 5) == 108 * 1024);
  LocalTensor<bfloat16_t> ring(TPosition::VECIN, 0, d * depth);
  LocalTensor<float> temp(TPosition::VECCALC, bytes * depth, d);
  LocalTensor<float> sum(TPosition::VECCALC, bytes * (depth + 2), d);
  LocalTensor<bfloat16_t> out(TPosition::VECOUT, bytes * (depth + 4), d);
  // EP16 opens the four-slot ring halfway through each lane's own rows.
  // EP48 keeps two reads outstanding. Change depth only at token boundaries.
  const uint32_t tile = overlapRowBatch(p);
  const uint32_t first = GetBlockIdx() * tile;
  const uint32_t step = p.workers * tile;
  const uint32_t available = p.rows - first;
  const uint32_t assigned =
      (available / step) * tile + RouteMin(tile, available % step);
  const uint32_t prior = ((begin - first) / step) * tile;
  const uint32_t cutoff = assigned - assigned / 2;
  for (uint32_t j = 0; j < depth; ++j) {
    SetFlag<HardEvent::V_MTE2>(j);
  }
  SetFlag<HardEvent::MTE3_V>(0);
  for (uint32_t r = 0; r < countRows; ++r) {
    const uint32_t active = p.ep == 48 ? 2 : (prior + r < cutoff ? 1 : depth);
    uint32_t count = 0, done = 0;
    float pending[depth];
    // Drain the ring after the final expert, never truncating heavily routed
    // tokens.
    for (uint32_t e = 0; e < experts || done < count; ++e) {
      if (e < experts) {
        const uint32_t pos = slots.GetValue(r * experts + e);
        if (!pos || pos > maxPosition) {
          continue;
        }
        const uint32_t j = count & (active - 1);
        WaitFlag<HardEvent::V_MTE2>(j);
        uint64_t index = pos - 1;
        // A replay can exceed 2^32 BF16 elements. Offset the pointer
        // before constructing the one-row tensor.
        GlobalTensor<bfloat16_t> sourceRow;
        auto ptr = reinterpret_cast<__gm__ bfloat16_t*>(p.window);
        sourceRow.SetGlobalBuffer(ptr + index * d);
        WindowGet{p.peerTable}.read(ring[j * d], sourceRow, e / local, d);
        SetFlag<HardEvent::MTE2_V>(j);
        pending[j] = weights.GetValue(r * experts + e);
        ++count;
        if (count - done < active) {
          continue;
        }
      }
      const uint32_t j = done & (active - 1);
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
    DataCopy(dst[(begin + r) * d], out, d);
    SetFlag<HardEvent::MTE3_V>(0);
    PipeBarrier<PIPE_V>();
  }
  WaitFlag<HardEvent::MTE3_V>(0);
  for (uint32_t j = 0; j < depth; ++j) {
    WaitFlag<HardEvent::V_MTE2>(j);
  }
  PipeBarrier<PIPE_ALL>();
}

CATLASS_DEVICE void overlapOwnerRows(const EcArgs& p, uint32_t valid) {
  using namespace AscendC;
  constexpr uint32_t experts = ::mega_moe_ec::kExperts;
  const uint32_t rows = p.rows, stride = p.stride, workers = p.workers;
  const uint32_t tile = overlapRowBatch(p);
  constexpr uint32_t block = 32 / sizeof(float);
  constexpr uint32_t blocks = experts / block;
  const uint32_t pitch = tile + block;
  const uint32_t elems = experts * tile;
  const uint32_t bytes = elems * sizeof(float);
  const uint32_t line = tile * sizeof(float);
  const uint32_t sums = 6 * bytes + elems * sizeof(bfloat16_t);
  const uint32_t source = sums + (2 + 2 * block) * line;
  // Low UB is scratch, reused by the 4-row ring as soon as weights
  // are ready. Only the two [tile,48] views survive the handoff.
  constexpr uint32_t saved = 108 * 1024;
  static_assert(saved + 2 * 32 * experts * 4 <= 120 * 1024);
  static_assert(experts == 48 && block == 8);

  const uint32_t first = GetBlockIdx() * tile;
  if (first >= rows) return;
  GlobalTensor<bfloat16_t> scores;
  GlobalTensor<int32_t> peers;
  scores.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.scores));
  peers.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.peers));
  LocalTensor<int32_t> offset(TPosition::VECCALC, 0, elems);
  LocalTensor<int32_t> owned(TPosition::VECOUT, saved, elems);
  LocalTensor<float> prob(TPosition::VECOUT, saved + bytes, elems);
  LocalTensor<float> selected(TPosition::VECCALC, 3 * bytes, elems);
  LocalTensor<float> ones(TPosition::VECCALC, 4 * bytes, elems);
  LocalTensor<float> masked(TPosition::VECCALC, 5 * bytes, elems);
  LocalTensor<bfloat16_t> raw(TPosition::VECIN, 6 * bytes, elems);
  LocalTensor<float> hits(TPosition::VECCALC, sums, tile);
  LocalTensor<float> denom(TPosition::VECCALC, sums + line, tile);
  LocalTensor<float> counts(TPosition::VECCALC, sums + 2 * line, tile * block);
  LocalTensor<float> divs(TPosition::VECCALC, sums + (2 + block) * line,
                          tile * block);
  LocalTensor<int32_t> src(TPosition::VECIN, source, pitch * experts);

  for (uint32_t begin = first; begin < rows; begin += workers * tile) {
    // A padding block between expert rows avoids a power-of-two UB pitch.
    // A single byte-offset map transposes every [48, tile] slot slice.
    Duplicate(ones, 1.0f, elems);
    RouteIndices(offset, int32_t(0), experts);
    PipeBarrier<PIPE_V>();
    Muls(offset, offset, int32_t(pitch * sizeof(int32_t)), experts);
    for (uint32_t n = 1; n < tile; n *= 2) {
      PipeBarrier<PIPE_V>();
      Adds(offset[n * experts], offset, int32_t(n * sizeof(int32_t)),
           n * experts);
    }

    const uint32_t batch = rows - begin < tile ? rows - begin : tile;
    const uint32_t real =
        begin >= valid ? 0 : (valid - begin < batch ? valid - begin : batch);
    const uint32_t n = real * experts;
    if (real != 0) {
      const uint32_t aligned = (real + block - 1) / block * block;
      DataCopyExtParams copy{experts, aligned * 4, (stride - aligned) * 4,
                             (pitch - aligned) / block, 0};
      DataCopyPad(src, peers[begin], copy,
                  DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
      DataCopy(raw, scores[begin * experts], n);
      PipeBarrier<PIPE_ALL>();
      Gather(owned, src, offset.ReinterpretCast<uint32_t>(), 0, n);
      Cast(prob, raw, RoundMode::CAST_NONE, n);
      PipeBarrier<PIPE_V>();
      Muls(prob, prob, -1.0f, n);
      Cast(selected, owned, RoundMode::CAST_NONE, n);
      PipeBarrier<PIPE_V>();
      Exp(prob, prob, n);
      Mins(selected, selected, 1.0f, n);
      PipeBarrier<PIPE_V>();
      Adds(prob, prob, 1.0f, n);
      WholeReduceSum(hits, selected, experts, real, 1, 1, blocks);
      PipeBarrier<PIPE_V>();
      Div(prob, ones, prob, n);
      Sqrt(hits, hits, real);
      PipeBarrier<PIPE_V>();
      Mul(masked, prob, selected, n);
      PipeBarrier<PIPE_V>();
      WholeReduceSum(denom, masked, experts, real, 1, 1, blocks);
      PipeBarrier<PIPE_V>();
      Maxs(denom, denom, 1.0e-9f, real);
      PipeBarrier<PIPE_V>();

      // Broadcast one block per token and reuse it across all six blocks.
      // Only the denominator is masked. Match the framework's FP32
      // division followed by multiplication and a BF16 round trip.
      Brcb(divs, denom, aligned / block, {1, 8});
      Brcb(counts, hits, aligned / block, {1, 8});
      PipeBarrier<PIPE_V>();
      const BinaryRepeatParams broadcast{1, 1, 0, blocks, blocks, 1};
      Div(prob, prob, divs, experts, real, broadcast);
      PipeBarrier<PIPE_V>();
      Mul(prob, prob, counts, experts, real, broadcast);
      PipeBarrier<PIPE_V>();
      Cast(raw, prob, RoundMode::CAST_RINT, n);
      PipeBarrier<PIPE_V>();
      Cast(prob, raw, RoundMode::CAST_NONE, n);
    }
    if (real < batch) {
      Duplicate(owned[n], int32_t(0), (batch - real) * experts);
      Duplicate(prob[n], 0.0f, (batch - real) * experts);
    }
    PipeBarrier<PIPE_ALL>();
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    overlapCombineRows(p, begin, batch, owned, prob);
  }
}

CATLASS_DEVICE void overlapMergeOutputs(GM_ADDR routed, GM_ADDR shared,
                                        GM_ADDR gates, uint32_t rows,
                                        uint32_t workers, float routedScale,
                                        uint32_t batch) {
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
  const uint32_t lane = batch * ::mega_moe_ec::kGateWidth;
  constexpr uint32_t start = 10 * bytes;
  static_assert(start + 32 * ::mega_moe_ec::kGateWidth * 10 <= 125 * 1024);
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

}  // namespace
