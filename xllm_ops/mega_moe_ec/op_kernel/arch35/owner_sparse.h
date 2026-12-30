/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "norm_vf.h"

namespace {
namespace ec950 {
constexpr uint32_t kOwnerThreads = 32;

// One lane owns the mask, ordered IDs and hit count of a complete row.
__simt_vf__ __aicore__ LAUNCH_BOUND(kOwnerThreads) inline void compactSlots(
    __ubuf__ int32_t* slots, __ubuf__ int32_t* ids, __ubuf__ int32_t* lengths,
    __ubuf__ float* mask, __ubuf__ float* hits, uint32_t real, uint32_t tile,
    uint32_t limit) {
  const uint32_t r = threadIdx.x;
  if (r >= tile) return;
  constexpr uint32_t experts = ec_dims::kExperts;
  const uint32_t base = r * experts;
  uint32_t count = 0;
  if (r < real) {
    for (uint32_t e = 0; e < experts; ++e) {
      const uint32_t pos = slots[base + e];
      const bool valid = pos && pos <= limit;
      mask[base + e] = valid ? 1.0f : 0.0f;
      if (valid) ids[base + count++] = e;
    }
  }
  lengths[r] = count;
  hits[r] = static_cast<float>(count);
}

CATLASS_DEVICE void combineRows(const EcArgs& p, uint32_t begin,
                                uint32_t countRows,
                                AscendC::LocalTensor<int32_t> slots,
                                AscendC::LocalTensor<float> weights,
                                AscendC::LocalTensor<int32_t> ids,
                                AscendC::LocalTensor<int32_t> lengths,
                                uint32_t ub, uint32_t assigned,
                                uint32_t prior) {
  using namespace AscendC;
  const uint32_t local = ec_dims::kExperts / p.ep;
  constexpr uint32_t experts = ec_dims::kExperts;
  constexpr uint32_t d = modelDim, depth = 4, bytes = kExpertRowBytes;
  const uint32_t maxPosition = local * p.capacity;
  GlobalTensor<bfloat16_t> dst;
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.out));
  static_assert(bytes * (depth + 5) == 108 * 1024);
  LocalTensor<bfloat16_t> ring(TPosition::VECIN, ub, d * depth);
  LocalTensor<float> temp(TPosition::VECCALC, ub + bytes * depth, d);
  LocalTensor<float> sum(TPosition::VECCALC, ub + bytes * (depth + 2), d);
  LocalTensor<bfloat16_t> out(TPosition::VECOUT, ub + bytes * (depth + 4), d);
  // Open the full ring only in the final phase of this lane's rows.
  const WindowGet window{p.peerTable};
  const uint64_t offset = reinterpret_cast<uint64_t>(p.window) -
                          window.word(2 + window.rank());
  constexpr uint8_t ringId = 18, outputId = 22;
  // For at least six full batches, keep the narrower queue longer to
  // limit simultaneous peer reads. The final quarter still drains at depth 4.
  const uint32_t ramp = assigned >= 6 * kOwnerThreads ? 4 : 2;
  const uint32_t cutoff = assigned - assigned / ramp;
  for (uint32_t r = 0; r < countRows; ++r) {
    const uint32_t active = prior + r < cutoff ? 1 : depth;
    uint32_t count = 0, done = 0;
    float pending[depth];
    const uint32_t selected = lengths.GetValue(r);
    // Preserve the expert accumulation order and fully drain the ring.
    for (uint32_t k = 0; k < selected || done < count; ++k) {
      if (k < selected) {
        const uint32_t e = ids.GetValue(r * experts + k);
        const uint32_t pos = slots.GetValue(r * experts + e);
        if (!pos || pos > maxPosition) {
          continue;
        }
        const uint32_t j = count & (active - 1);
        const uint8_t id = ringId + j;
        AscendC::Mutex::Lock<PIPE_MTE2>(id);
        // Keep byte offsets wide for large windows. Bypass L2 only for
        // this once-consumed payload, never for the peer table or scores.
        const uint64_t rowOffset = offset + uint64_t(pos - 1) * bytes;
        GlobalTensor<bfloat16_t> remote;
        remote.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
            window.peerBase(e / local) + rowOffset));
        remote.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp(1, bytes, 0, 0, 0);
        DataCopyPadExtParams<bfloat16_t> pad{};
        DataCopyPad(ring[j * d], remote, cp, pad);
        AscendC::Mutex::Unlock<PIPE_MTE2>(id);
        pending[j] = weights.GetValue(r * experts + e);
        ++count;
        if (count - done < active) {
          continue;
        }
      }
      const uint32_t j = done & (active - 1);
      const uint8_t id = ringId + j;
      const bool last = done + 1 == selected;
      AscendC::Mutex::Lock<PIPE_V>(id);
      if (last) AscendC::Mutex::Lock<PIPE_V>(outputId);
      auto prev = (done & 1) ? sum : temp;
      auto next = (done & 1) ? temp : sum;
      auto row = ring[j * d];
      if (!done) {
        if (last) {
          addExpert<true, true>(row, prev, next, out, pending[j]);
        } else {
          addExpert<true, false>(row, prev, next, out, pending[j]);
        }
      } else if (last) {
        addExpert<false, true>(row, prev, next, out, pending[j]);
      } else {
        addExpert<false, false>(row, prev, next, out, pending[j]);
      }
      if (last) AscendC::Mutex::Unlock<PIPE_V>(outputId);
      AscendC::Mutex::Unlock<PIPE_V>(id);
      PipeBarrier<PIPE_V>();
      ++done;
    }
    if (!count) {
      AscendC::Mutex::Lock<PIPE_V>(outputId);
      Duplicate(out.ReinterpretCast<uint16_t>(), uint16_t(0), d);
      AscendC::Mutex::Unlock<PIPE_V>(outputId);
    }
    AscendC::Mutex::Lock<PIPE_MTE3>(outputId);
    DataCopy(dst[(begin + r) * d], out, d);
    AscendC::Mutex::Unlock<PIPE_MTE3>(outputId);
  }
  PipeBarrier<PIPE_ALL>();
}

CATLASS_DEVICE void ownerRows(const EcArgs& p, uint32_t valid) {
  using namespace AscendC;
  constexpr uint32_t experts = ec_dims::kExperts;
  const uint32_t rows = p.rows, stride = p.stride, workers = p.workers;
  const uint32_t tile = overlapRowBatch(p);
  constexpr uint32_t block = 32 / sizeof(float);
  constexpr uint32_t blocks = experts / block;
  const uint32_t elems = experts * tile;
  const uint32_t bytes = elems * sizeof(float);
  constexpr uint32_t line = 256;
  const uint32_t sums = 6 * bytes + elems * sizeof(bfloat16_t);
  // The low 108 KiB switch from normalization scratch to the payload ring.
  // Positions, weights and compact lists must survive that transition.
  // Static LocalTensor offsets alone do not declare SIMT shared memory.
  // Reserve the kernel's peak UB footprint (including earlier routing)
  // when the direct launcher supplies no dynamic UB. Leave 64 KiB for
  // the compiler and SIMT data cache.
  __ubuf__ uint8_t storage[192 * 1024];
  const uint32_t ub = static_cast<uint32_t>(reinterpret_cast<uint64_t>(storage));
  constexpr uint32_t saved = 108 * 1024;
  static_assert(saved + (3 * experts + 1) * kOwnerThreads * 4 <= 128 * 1024);
  static_assert(experts == 48 && block == 8);

  // Balance by whole 32-byte groups in the position table. Retain larger
  // normalization tiles within each contiguous worker range.
  const uint32_t groups = (rows + block - 1) / block;
  const uint32_t lane = GetBlockIdx();
  const uint32_t q = groups / workers, rem = groups % workers;
  const uint32_t first = block * (lane * q + RouteMin(lane, rem));
  if (first >= rows) return;
  const uint32_t assigned = RouteMin(rows - first, block * (q + (lane < rem)));
  GlobalTensor<bfloat16_t> scores;
  GlobalTensor<int32_t> peers;
  scores.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.scores));
  peers.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.peers));
  LocalTensor<int32_t> owned(TPosition::VECIN, ub + saved, elems);
  LocalTensor<float> prob(TPosition::VECOUT, ub + saved + bytes, elems);
  LocalTensor<int32_t> ids(TPosition::VECCALC, ub + saved + 2 * bytes, elems);
  LocalTensor<int32_t> lengths(TPosition::VECCALC, ub + saved + 3 * bytes, tile);
  LocalTensor<float> selected(TPosition::VECCALC, ub + 3 * bytes, elems);
  LocalTensor<float> scoreTmp(TPosition::VECCALC, ub, elems + 16);
  LocalTensor<float> masked(TPosition::VECCALC, ub + 5 * bytes, elems);
  LocalTensor<bfloat16_t> raw(TPosition::VECIN, ub + 6 * bytes, elems);
  // A full physical vector per factor, including the last short batch.
  LocalTensor<float> hits(TPosition::VECCALC, ub + sums, 64);
  LocalTensor<float> denom(TPosition::VECCALC, ub + sums + line, 64);
  LocalTensor<float> root(TPosition::VECCALC, ub + sums + 2 * line, 64);
  LocalTensor<float> safe(TPosition::VECCALC, ub + sums + 3 * line, 64);

  const uint32_t limit = (experts / p.ep) * p.capacity;
  for (uint32_t prior = 0; prior < assigned; prior += tile) {
    const uint32_t begin = first + prior;
    const uint32_t batch = RouteMin(tile, assigned - prior);
    const uint32_t real =
        begin >= valid ? 0 : (valid - begin < batch ? valid - begin : batch);
    const uint32_t n = real * experts;
    const uint32_t aligned = (real + block - 1) / block * block;
    if (real != 0) {
      // EP8 x (3 x 2) experts, rows split into groups of four. Transpose
      // GM [expert, row] directly into UB [row, expert] in element units.
      const uint64_t s = stride;
      MultiCopyLoopInfo<5> loop{{1, 4, s, 2 * s, 6 * s},
                                {48, 192, 1, 2, 6},
                                {4, aligned / 4, 2, 3, 8}, {}, {}};
      MultiCopyParams<int32_t, 5> params{loop, 0};
      NdDmaDci();
      DataCopy<int32_t, 5>(owned, peers[begin], params);
      DataCopy(raw, scores[begin * experts], n);
      PipeBarrier<PIPE_ALL>();
    }
    // All-padding batches also need fresh zero lengths.
    asc_vf_call<compactSlots>(
        dim3{kOwnerThreads},
        reinterpret_cast<__ubuf__ int32_t*>(storage + saved),
        reinterpret_cast<__ubuf__ int32_t*>(storage + saved + 2 * bytes),
        reinterpret_cast<__ubuf__ int32_t*>(storage + saved + 3 * bytes),
        reinterpret_cast<__ubuf__ float*>(storage + 3 * bytes),
        reinterpret_cast<__ubuf__ float*>(storage + sums), real, tile, limit);
    PipeBarrier<PIPE_ALL>();
    if (real != 0) {
      sigmoidMasked(raw, selected, scoreTmp, masked, n);
      PipeBarrier<PIPE_V>();
      WholeReduceSum(denom, masked, experts, real, 1, 1, blocks);
      PipeBarrier<PIPE_V>();
      normalizeFactors(hits, denom, root, safe, real);
      PipeBarrier<PIPE_V>();
      normalizeRows(scoreTmp, root, safe, prob, real);
    }
    PipeBarrier<PIPE_ALL>();
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    combineRows(p, begin, batch, owned, prob, ids, lengths, ub, assigned, prior);
  }
}

}  // namespace ec950
}  // namespace
