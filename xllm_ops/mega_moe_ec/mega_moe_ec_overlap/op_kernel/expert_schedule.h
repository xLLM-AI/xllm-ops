/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once
#include "sort_scores.h"
#include "merge_scores.h"
#include "select_tokens.h"
#include "expert_pipeline.h"
#include "expert_tiles.h"
#include "symmetric_views.h"
#include "first_stripe.h"

namespace {
// Only the lengths of occupied stripes vary. A physical ping/pong slot
// always reserves p.tile rows even when the first or final stripe is short.
struct ExpertStripePlan {
  uint32_t lengths[3], heads[3], steps[3];
  uint32_t local, tasks;

  CATLASS_DEVICE void load(const EcArgs& p) {
    AscendC::GlobalTensor<int32_t> counts;
    counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.counts));
    ec3InvalidateGm();
    tasks = 0;
    local = ::mega_moe_ec::kExperts / p.ep;
    for (uint32_t e = 0; e < local; ++e) {
      uint32_t m = counts.GetValue(e * 8);
      if (m > p.capacity) m = 0;
      lengths[e] = m;
      if (firstStripeEnabled(p)) {
        heads[e] = firstStripeRows(RouteMin(m, p.tile));
        steps[e] = p.tile;
        tasks += firstStripeCount(m, heads[e], p.tile);
        continue;
      }
      uint32_t head = p.tile, step = p.tile;
      if (p.tile < m && m <= 7680 + 768) {
        head = 3840;
      }
      heads[e] = RouteMin(m, RouteMin(head, p.tile));
      steps[e] = RouteMin(step, p.tile);
      if (m) tasks += 1 + (m - heads[e] + steps[e] - 1) / steps[e];
    }
  }

  CATLASS_DEVICE ExpertStripe at(const EcArgs& p, uint32_t i) const {
    for (uint32_t e = 0; e < local; ++e) {
      const uint32_t m = lengths[e];
      if (!m) continue;
      const uint32_t h = heads[e], s = steps[e];
      if (firstStripeEnabled(p)) {
        // EP48 has a single local expert.
        return splitStripeAt(m, h, s, i);
      }
      const uint32_t n = 1 + (m - h + s - 1) / s;
      if (i < n) {
        const uint32_t start = i ? h + (i - 1) * s : 0;
        return {e, e * p.capacity + start, i ? RouteMin(s, m - start) : h};
      }
      i -= n;
    }
    return {0, 0, 0};
  }
};

CATLASS_DEVICE void runExpertPipeline(const EcArgs& p, ExpertStripePlan& plan,
                                      TileResource* res) {
  using namespace AscendC;
  constexpr uint32_t mid = ::mega_moe_ec::kIntermediate;
  const uint64_t packed = uint64_t(p.tile) * kExpertRowBytes;
  const uint64_t act = uint64_t(p.tile) * mid * sizeof(bfloat16_t);
  ExpertStripe prev{}, down{}, current = plan.at(p, 0);
  for (uint32_t b = 0; b < plan.tasks + 2; ++b) {
    const uint32_t now = b & 1, other = now ^ 1;
    const ExpertStripe next = plan.at(p, b + 1);
    if constexpr (g_coreType == AscendC::AIC) {
      if (down.count)
        firstStripeProject(p, *res, p.act + now * act,
                           p.w2 + uint64_t(down.expert) * w2Bytes,
                           p.window + uint64_t(down.offset) * kExpertRowBytes,
                           down.offset - down.expert * p.capacity, down.count,
                           plan.lengths[down.expert], p.tile, modelDim, mid);
      if (current.count)
        firstStripeProject(
            p, *res, p.packed + now * packed,
            p.w1 + uint64_t(current.expert) * w2Bytes * 2, p.up + now * act * 2,
            current.offset - current.expert * p.capacity, current.count,
            plan.lengths[current.expert], p.tile, kRoutedFc1Width, modelDim);
    } else {
      // Every rank has B0, including the all-empty case. Finish the
      // shared activation before D1 reuses its UB and event slots.
      if (b == 0 && p.rows)
        overlapSharedAct(p.sharedUp, p.sharedAct, p.rows, p.width, p.workers);
      if (b == plan.tasks + 1) {
        BuildPositions(p.ids, p.positions, p.ep, p.rows, p.stride, p.capacity,
                       p.workers);
      } else if (next.count && prev.count)
        overlapDispatchActivate(p, next, p.packed + other * packed,
                                p.up + other * act * 2, p.act + other * act,
                                prev.count);
      else if (next.count)
        ec3Dispatch(p, next, p.packed + other * packed);
      else if (prev.count)
        swigluTiles(p.up + other * act * 2, p.act + other * act, prev.count,
                    mid, p.workers);
    }
    SyncAll<false>();
    down = prev;
    prev = current;
    current = next;
  }
}

CATLASS_DEVICE void routeAndComputeExperts(const EcArgs& p) {
  using namespace AscendC;
  const uint32_t head = p.rows;
  ExpertStripePlan plan;
  if constexpr (g_coreType == AscendC::AIV) {
    overlapPack(p);
    SyncAll<true>();
    const uint32_t local = ::mega_moe_ec::kExperts / p.ep;
    const uint32_t tile = overlapSortWidth(p);
    const uint32_t padded =
        (p.world * ec3Pitch(p.rows) + tile - 1) / tile * tile;
    const uint32_t total = local * (padded / tile);
    Catccos::Arch::ShmemComm world{Catccos::Arch::ShmemComm::Params(p.scores)};
    world.CrossRankSync();
    // The second pass consumes the prefetched page on each active lane
    // and fetches only pages t >= p.workers. Keep its UB live in between.
    overlapSortColumns(p, padded, 0, total, true);
    overlapSortColumns(p, padded, 0, total, false);
    SyncAll<true>();
    world.CrossRankSync();
    GM_ADDR bank = p.scratch;
    GM_ADDR other = bank + uint64_t(local) * padded * 8;
    for (uint32_t w = tile; w < padded; w *= 4) {
      overlapMergeRouteRuns(bank, other, local, padded, w, p.workers);
      SyncAll<true>();
      GM_ADDR old = bank;
      bank = other;
      other = old;
    }
    // With one team every valid global ID is already team-relative.
    overlapSelectRouteIds(bank, p.columns, p.ids, local, padded, p.tokens,
                          p.capacity, p.workers);
    SyncAll<true>();
    if (GetBlockIdx() < local) {
      GlobalTensor<int32_t> counts;
      counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.counts));
      LocalTensor<int32_t> line(TPosition::VECOUT, 0, 8);
      Duplicate(line, static_cast<int32_t>(p.capacity), 8);
      PipeBarrier<PIPE_ALL>();
      DataCopy(counts[GetBlockIdx() * 8], line, 8);
      PipeBarrier<PIPE_ALL>();
    }
    SyncAll<true>();
    plan.load(p);
    const ExpertStripe first = plan.at(p, 0);
    if (first.count) ec3Dispatch(p, first, p.packed);

  } else {
    TileResource res;
    if (head)
      overlapProjectSlice<true>(res, p.x, p.sw1, p.sharedUp, 0, head, p.rows,
                                p.rows, p.width * 2, modelDim);
  }
  SyncAll<false>();  // S0 FC1, published counts and packed slot zero are ready.
  if constexpr (g_coreType == AscendC::AIC) {
    plan.load(p);
    TileResource res;
    runExpertPipeline(p, plan, &res);
  } else {
    runExpertPipeline(p, plan, nullptr);
  }
}
}  // namespace

#include "owner_finalize.h"
