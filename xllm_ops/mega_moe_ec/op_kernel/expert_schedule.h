/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once
#include "sort_scores.h"
#include "merge_scores.h"
#include "select_tokens.h"
#if CATLASS_ARCH != 3510
#include "expert_pipeline.h"
#endif
#include "expert_tiles.h"
#include "symmetric_views.h"
#if CATLASS_ARCH == 3510
#include "arch35/stripe_plan.h"
#include "arch35/ffn_cv.h"
#endif

namespace {
// Expert choice fills exactly capacity slots per expert. EP48 splits the
// first tile on a five-block swizzle boundary. EP16 may shorten its first
// stripe, then advances by full tiles even across a GEMM window boundary.
struct ExpertStripePlan {
  uint32_t head, perExpert, tasks;

  CATLASS_DEVICE explicit ExpertStripePlan(const EcArgs& p) {
    head = p.tile;
    if (p.ep == 48) {
      head = p.tile >= 3840 ? 2560 : p.tile >= 2560 ? 1280 : p.tile;
      perExpert = (p.capacity + p.tile - 1) / p.tile + (head < p.tile);
    } else {
      if (p.tile < p.capacity && p.capacity <= 8448) head = 3840;
      perExpert = 1 + (p.capacity - head + p.tile - 1) / p.tile;
#if CATLASS_ARCH == 3510
      head = ec950::alignedStripeHead(p, head, perExpert);
#endif
    }
    tasks = perExpert * (ec_dims::kExperts / p.ep);
  }

  CATLASS_DEVICE ExpertStripe at(const EcArgs& p, uint32_t i) const {
    if (i >= tasks) return {};
    const uint32_t expert = i / perExpert, stripe = i % perExpert;
    const uint32_t base = expert * p.capacity;
    if (stripe == 0) return {expert, base, head};
    if (p.ep == 48 && head < p.tile) {
      if (stripe == 1) return {expert, base + head, p.tile - head};
      const uint32_t start = (stripe - 1) * p.tile;
      return {expert, base + start, RouteMin(p.tile, p.capacity - start)};
    }
    const uint32_t start = head + (stripe - 1) * p.tile;
    return {expert, base + start, RouteMin(p.tile, p.capacity - start)};
  }
};

CATLASS_DEVICE void runExpertPipeline(const EcArgs& p,
                                      const ExpertStripePlan& plan,
                                      TileResource* res) {
  using namespace AscendC;
  constexpr uint32_t mid = ec_dims::kIntermediate;
  const uint64_t packed = uint64_t(p.tile) * kExpertRowBytes;
  const uint64_t act = uint64_t(p.tile) * mid * sizeof(bfloat16_t);
  ExpertStripe prev{}, down{}, current = plan.at(p, 0);
#if CATLASS_ARCH == 3510
  const ExpertStripe last = plan.at(p, plan.tasks - 1);
  const uint32_t tail = ec950::ffncv::reserveRows(p, last.count);
  const uint32_t cut = last.count - tail;
  const uint32_t slot = (plan.tasks - 1) & 1;
  GM_ADDR tailAct = p.act + slot * act + uint64_t(cut) * mid * sizeof(bfloat16_t);
#endif
  for (uint32_t b = 0; b < plan.tasks + 2; ++b) {
    const uint32_t now = b & 1, other = now ^ 1;
    const ExpertStripe next = plan.at(p, b + 1);
#if CATLASS_ARCH == 3510
    // Full dispatch, with the last M tile removed from the three GM stages.
    if (b + 1 == plan.tasks) current.count = cut;
    if constexpr (g_coreType == AscendC::AIC) {
      // Consume the resident activation before ordinary FC2 can reuse L1.
      if (tail && b == plan.tasks + 1)
        ec950::ffncv::projectDown(tailAct, p.w2 + uint64_t(last.expert) * w2Bytes,
            p.window + uint64_t(last.offset + cut) * kExpertRowBytes, tail);
    }
#endif
    if constexpr (g_coreType == AscendC::AIC) {
      if (down.count)
        overlapProjectSlice<false>(*res, p.act + now * act,
                           p.w2 + uint64_t(down.expert) * w2Bytes,
                           p.window + uint64_t(down.offset) * kExpertRowBytes,
                           down.offset - down.expert * p.capacity, down.count,
                           p.capacity, p.tile, modelDim, mid, p.ep == 48);
      if (current.count)
        overlapProjectSlice<false>(
            *res, p.packed + now * packed,
            p.w1 + uint64_t(current.expert) * w2Bytes * 2, p.up + now * act * 2,
            current.offset - current.expert * p.capacity, current.count,
            p.capacity, p.tile, kRoutedFc1Width, modelDim, p.ep == 48);
    } else {
      // Finish shared activation before dispatch reuses its UB and events.
#if CATLASS_ARCH == 3510
      const uint32_t sharedLanes = p.workers / 2;
#else
      constexpr uint32_t sharedLanes = 24;
#endif
      if (b == 0 && GetBlockIdx() < sharedLanes)
        swigluTiles<2048>(p.sharedUp, p.sharedAct, p.rows, p.width, sharedLanes);
      if (b == plan.tasks + 1) {
        BuildPositions(p.ids, p.positions, p.ep, p.rows, p.stride, p.capacity,
                       p.workers);
      } else if (next.count && prev.count)
        overlapDispatchActivate(p, next, p.packed + other * packed,
                                p.up + other * act * 2, p.act + other * act,
                                prev.count);
      else if (next.count) {
        const uint32_t lanes = dispatchLanes(p);
        if (GetBlockIdx() < lanes) {
          ec3Dispatch(p, next, p.packed + other * packed, lanes);
        }
      } else if (prev.count)
        swigluTiles<mid>(p.up + other * act * 2, p.act + other * act,
                         prev.count, mid, p.workers);
    }
#if CATLASS_ARCH == 3510
    if (tail && b == plan.tasks) {
      if constexpr (g_coreType == AscendC::AIC) {
        ec950::ffncv::projectUp(p.packed + slot * packed + uint64_t(cut) * kExpertRowBytes,
                                p.w1 + uint64_t(last.expert) * w2Bytes * 2, tail);
      } else {
        ec950::ffncv::activate(tailAct, tail, p.workers / 2);
      }
    }
#endif
    SyncAll<false>();
    down = prev;
    prev = current;
    current = next;
  }
}

CATLASS_DEVICE void routeAndComputeExperts(const EcArgs& p) {
  using namespace AscendC;
  const ExpertStripePlan plan(p);
  if constexpr (g_coreType == AscendC::AIV) {
    overlapPack(p);
    SyncAll<true>();
    const uint32_t local = ec_dims::kExperts / p.ep;
    const uint32_t tile = overlapSortWidth(p);
    const uint32_t padded =
        (p.ep * ec3Pitch(p.rows) + tile - 1) / tile * tile;
    const uint32_t total = local * (padded / tile);
    windowBarrier(p.peerTable);
    overlapSortColumns(p, padded, tile, total);
    SyncAll<true>();
    windowBarrier(p.peerTable);
    GM_ADDR bank = p.scratch;
    GM_ADDR other = bank + uint64_t(local) * padded * 8;
    for (uint32_t w = tile; w < padded; w *= 4) {
      overlapMergeRouteRuns(bank, other, local, padded, w, p.workers);
      SyncAll<true>();
      GM_ADDR old = bank;
      bank = other;
      other = old;
    }
    overlapSelectRouteIds(bank, p.columns, p.ids, local, padded, p.tokens,
                          p.capacity, p.workers);
    SyncAll<true>();
    // The IDs were just written by DMA and are read through the scalar cache.
    ec3InvalidateGm();
    const ExpertStripe first = plan.at(p, 0);
    ec3Dispatch(p, first, p.packed, p.workers);
  } else {
    TileResource res;
    overlapProjectSlice<true>(res, p.x, p.sw1, p.sharedUp, 0, p.rows, p.rows,
                              p.rows, p.width * 2, modelDim);
  }
  SyncAll<false>();  // Shared FC1 and packed slot zero are ready.
  if constexpr (g_coreType == AscendC::AIC) {
    TileResource res;
    runExpertPipeline(p, plan, &res);
  } else {
    runExpertPipeline(p, plan, nullptr);
  }
}
}  // namespace

#include "owner_finalize.h"
