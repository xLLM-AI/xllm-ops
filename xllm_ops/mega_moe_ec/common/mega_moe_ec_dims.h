/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

#include <cstdint>

namespace ec_dims {
// Model dimensions define the compiled GEMMs. Token counts, expert ownership
// and scratch offsets are derived from the live request.
constexpr uint32_t kExperts = 48;
constexpr uint32_t kHidden = 6144;
constexpr uint32_t kIntermediate = 4096;
constexpr uint32_t kBlock = 16;
constexpr uint32_t kGateWidth = kBlock;
constexpr uint32_t kSlotAlignment = 32 / sizeof(float);
constexpr uint32_t kMaxRows =
    (UINT32_MAX / kHidden / kSlotAlignment) * kSlotAlignment;
constexpr uint32_t kNarrowSharedWidth = 8192;
constexpr uint32_t kMaxSharedWidth = 16384;
constexpr uint64_t kRowBytes = uint64_t(kHidden) * 2;
}  // namespace ec_dims
