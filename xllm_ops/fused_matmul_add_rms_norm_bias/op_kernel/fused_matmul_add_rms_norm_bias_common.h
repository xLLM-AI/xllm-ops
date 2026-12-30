/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cstdint>

namespace fmarb {
// A5 (Ascend950, arch35): all 32 AICs, 256x256x256 tile (minimal MTE2 traffic;
// L1/L0 budgets are exact for two L1 stages and two L0 stages). For
// single-row-tile shapes the kernel switches to a 128-wide N tile so all 32
// AICs stay busy.
constexpr int32_t kBlocks = 32;
constexpr int32_t kTileM = 256;
constexpr int32_t kTileN = 256;
constexpr int32_t kTileN128 = 128;
// Small-row decode path (tileN == kTileN128) uses a 32-row tile so the AIV
// subblock split stays 16-row aligned while L1/L0 budget allows a larger K.
constexpr int32_t kDecodeTileM = 32;
constexpr int32_t kTileK = 128;
constexpr uint32_t kL1Stages = 4;
constexpr int32_t kVecChunk = 64;
constexpr int32_t kMaxColumns = 8192;
// Rows per UB batch in the streamed pass1/pass2 tile consumer.
constexpr int32_t kPass1Batch = 32;
// Workspace partial sums are stored transposed: partial[col_tile * rowsPad +
// row] with rowsPad = rows rounded up to kPartialRowAlign (32B-aligned fp32
// row blocks for vector loads).
constexpr int32_t kPartialRowAlign = 8;
}  // namespace fmarb
