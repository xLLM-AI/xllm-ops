/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cstdint>

namespace qkvpart {
constexpr int32_t kHiddenSize = 6144;
constexpr int32_t kHeadDim = 128;
constexpr int32_t kBlocks = 24;
constexpr int32_t kTileM = 256;
constexpr int32_t kTileN = 128;
constexpr int32_t kTileK = 256;
constexpr int32_t kPartQ = 0;
constexpr int32_t kPartK = 1;
constexpr int32_t kPartV = 2;
constexpr int32_t kPartGate = 3;
// store_head() encodes the per-head output gap as uint16 32B-blocks:
// (heads - 1) * 8 must not wrap, so non-gate parts cap at 8192 heads.
constexpr int32_t kMaxHeads = 8192;
// Cross-core flag budget is 8 ids per direction: ready 0..kSlots-1 (AIC->AIV),
// free kSlots..2*kSlots-1 (AIV->AIC), so kSlots must stay <= 4.
constexpr int32_t kSlots = 2;
constexpr uint64_t kUserWorkspaceBytes =
    kBlocks * static_cast<uint64_t>(kSlots) * kTileM * kTileN *
    sizeof(uint16_t);
}  // namespace qkvpart
