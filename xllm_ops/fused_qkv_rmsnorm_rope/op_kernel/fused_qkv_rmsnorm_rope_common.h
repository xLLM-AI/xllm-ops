/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cstdint>

namespace fqrr {
constexpr int32_t kHeadDim = 128;
// A5 (Ascend950, arch35): all 32 AICs, 256x256x256 tile (L1/L0 budgets are
// exact for two L1 stages and two L0 stages).
constexpr int32_t kBlocks = 32;
constexpr int32_t kTileM = 256;
constexpr int32_t kTileN = 256;
constexpr int32_t kTileK = 256;
constexpr uint32_t kL1Stages = 2;
// Each Cube has four BF16 tiles for its paired Vector cores so the Cube can
// stay ahead of the Vector stage without stalling on a slot release.
constexpr int32_t kWorkspaceSlots = 4;
constexpr uint64_t kUserWorkspaceBytes =
    static_cast<uint64_t>(kBlocks) * kWorkspaceSlots * kTileM * kTileN *
    sizeof(uint16_t);
}  // namespace fqrr
