/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cstdint>

// Cube tile of QkvProjectionRmsnormRopeGateAlltoall, shared by its tiling (the workspace holds two
// of them per core) and its kernel.
namespace qkvrg {
// Columns of one Cube tile: kStreamN / 128 accumulators of 128 columns share every tile of A.
constexpr int32_t kStreamN = 256;
// Depth of one L1 stage along K.
constexpr int32_t kStreamK = 256;
// L1 stages in flight for the activations and for the weight: with a 256-column weight tile
// (2 x 64 + 3 x 128) KiB is the 512 KiB of L1. The weight is then loaded two stages ahead of the
// multiply-adds and the activations one.
constexpr int32_t kStreamStagesA = 2;
constexpr int32_t kStreamStagesB = 3;
}  // namespace qkvrg
