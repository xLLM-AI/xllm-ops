/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

namespace {
// Called after the shared FC2 drain and the AIV-only peer-read barrier.
// Gate consumes only shared FC2. Team exit consumes only the peer reads.
CATLASS_DEVICE void overlapGateBarrier() {
  if constexpr (g_coreType == AscendC::AIC) {
    // All AICs, including those with no gate rows, publish once and
    // wait once. Mode zero synchronizes only AICs in this branch.
    // Slot 8 is separate from the dav_c220 SyncAll slots 11..14.
    AscendC::CrossCoreSetFlag<0, PIPE_FIX>(8);
    AscendC::CrossCoreWaitFlag<0>(8);
  }
}
}  // namespace
