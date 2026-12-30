/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once
#include "symmetric_views.h"

#include "gate_barrier.h"
#if CATLASS_ARCH == 3510
#include "arch35/merge_vf.h"
#include "arch35/owner_sparse.h"
#endif

namespace {
CATLASS_DEVICE void combineExpertOutputs(const EcArgs& p) {
  using namespace AscendC;
  if constexpr (g_coreType == AscendC::AIV) {
    windowBarrier(p.peerTable);
    overlapGatherHostSlots(p);
    SyncAll<true>();
    const uint64_t start = uint64_t(p.rank) * p.rows;
    const uint32_t valid =
        start >= p.tokens ? 0 : RouteMin(p.tokens - start, p.rows);
#if CATLASS_ARCH == 3510
    ec950::ownerRows(p, valid);
#else
    overlapOwnerRows(p, valid);
#endif
    SyncAll<true>();  // All remote reads have drained before team exit.
  } else {
    TileResource res;
    overlapProjectSlice<false>(res, p.sharedAct, p.sw2, p.shared, 0, p.rows,
                               p.rows, p.rows, modelDim, p.width);
  }
  overlapGateBarrier();
  if constexpr (g_coreType == AscendC::AIV) {
    windowBarrier(p.peerTable);
  } else {
    TileResource res;
    projectGate(res, p.shared, p.gate, p.logits, p.rows);
  }
  SyncAll<false>();
  if constexpr (g_coreType == AscendC::AIV) {
#if CATLASS_ARCH == 3510
    ec950::mergeOutputs(p.out, p.shared, p.logits, p.rows, p.workers, p.scale,
                        overlapRowBatch(p));
#else
    overlapMergeOutputs(p.out, p.shared, p.logits, p.rows, p.workers, p.scale,
                        overlapRowBatch(p));
#endif
  }
}

}  // namespace
