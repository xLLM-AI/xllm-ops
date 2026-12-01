/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cstdint>

namespace qkvrg {
constexpr int32_t kHiddenSize = 6144;
constexpr int32_t kHeadDim = 128;
// The small-row K traversal was tuned with 48 Q and 16 KV heads.
constexpr int32_t kReferenceQHeads = 48;
constexpr int32_t kReferenceKvHeads = 16;
constexpr int32_t kReferenceColumns =
    (kReferenceQHeads + 2 * kReferenceKvHeads) * kHeadDim + kReferenceQHeads;
constexpr int32_t kBlocks = 24;
constexpr int32_t kTileM = 128;
constexpr int32_t kTileN = 128;
constexpr int32_t kTileK = 256;
// Each Cube has two BF16 tiles for its paired Vector cores.
constexpr uint64_t kUserWorkspaceBytes = kBlocks * 2ULL * kTileM * kTileN * sizeof(uint16_t);
}  // namespace qkvrg
