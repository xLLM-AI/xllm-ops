/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once
#include "symmetric_views.h"

#include "gate_barrier.h"

namespace {
CATLASS_DEVICE void combineExpertOutputs(const EcArgs& p) {
  using namespace AscendC;
  if constexpr (g_coreType == AscendC::AIV) {
    aclshmemx_sync_vec(p.team);
    overlapGatherHostSlots(p);
    SyncAll<true>();
    const uint64_t start = uint64_t(p.rank) * p.rows;
    const uint32_t valid =
        start >= p.tokens ? 0 : RouteMin(p.tokens - start, p.rows);
    overlapOwnerRows(p, valid);
    SyncAll<true>();  // All remote reads have drained before team exit.
  } else {
    TileResource res;
    overlapProjectSlice<false>(res, p.sharedAct, p.sw2, p.shared, 0, p.rows,
                               p.rows, p.rows, modelDim, p.width);
  }
  overlapGateBarrier();
  if constexpr (g_coreType == AscendC::AIV) {
    aclshmemx_sync_vec(p.team);
  } else {
    TileResource res;
    projectGate<true>(res, p.shared, p.gate, p.logits, p.rows);
  }
  SyncAll<false>();
  if constexpr (g_coreType == AscendC::AIV) {
    overlapMergeOutputs(p.out, p.shared, p.logits, p.rows, p.workers, p.scale,
                        overlapRowBatch(p));
  }
}

}  // namespace
