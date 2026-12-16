/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

#include <cstdint>

namespace joyo {

// Compiled A3 specialization. Keep the hardware-dependent GEMM geometry and
// communication limits here, separate from per-request routing and scaling.
constexpr uint32_t kEpSize = 16;
constexpr uint32_t kExperts = 48;
constexpr uint32_t kLocalExperts = kExperts / kEpSize;
constexpr uint32_t kHidden = 6144;
constexpr uint32_t kIntermediate = 4096;
constexpr uint32_t kBlock = 16;
constexpr uint32_t kGateWidth = kBlock;
constexpr uint32_t kRows = 15620;
constexpr uint32_t kPaddedTokens = kRows * kEpSize;
constexpr uint32_t kSlotAlignment = 32 / sizeof(float);
constexpr uint32_t kSlotStride =
    (kRows + kSlotAlignment - 1) / kSlotAlignment * kSlotAlignment;
constexpr uint32_t kMaxCapacity = 32768;
constexpr uint64_t kWindowBytes = 3ULL << 30;
constexpr uint32_t kMaxStripeRows = 8192;
constexpr uint32_t kNarrowSharedWidth = 8192;
constexpr uint32_t kMaxSharedWidth = 16384;
constexpr uint32_t kNarrowSharedRows = 5376;
constexpr uint32_t kWideSharedRows = 4096;
static_assert(kExperts % kEpSize == 0 && kLocalExperts == 3);
static_assert(kLocalExperts * kMaxCapacity < (1U << 24),
              "FP32 slot addresses must be exact");

// Public request and result use only 32-bit fields so ctypes and the host
// compiler agree on alignment. The operator owns the tile schedule.
struct Request {
  uint32_t epSize, experts, hidden, intermediate, width;
  uint32_t validTokens, firstCapacity, capacity;
  float routedScale;
};
struct Layout {
  uint32_t rows, slotStride, slotAlignment;
};
static_assert(sizeof(Request) == 36 && sizeof(Layout) == 12);
struct Schedule {
  uint32_t rows, sharedRows, head, overlap;
};

constexpr bool SupportsWidth(uint32_t width) {
  return width == kNarrowSharedWidth || width == kMaxSharedWidth;
}

constexpr bool SupportsModel(const Request& r) {
  return r.epSize == kEpSize && r.experts == kExperts && r.hidden == kHidden &&
         r.intermediate == kIntermediate && SupportsWidth(r.width);
}

// Both the registered op and the stream-ordered launcher use this check.
// No unverified schedule may address memory beyond the symmetric window.
inline bool SelectSchedule(const Request& r, Schedule& plan) {
  if (!SupportsModel(r) || r.validTokens <= kPaddedTokens - kEpSize ||
      r.validTokens > kPaddedTokens || !r.firstCapacity ||
      r.firstCapacity >= r.capacity || r.capacity > kMaxCapacity ||
      !__builtin_isfinite(r.routedScale))
    return false;

  plan = r.width == kNarrowSharedWidth
             ? Schedule{kNarrowSharedRows, kNarrowSharedRows, 1536, 2}
             : Schedule{7936, kWideSharedRows, 768, 2};
  if (plan.head > r.firstCapacity) plan.head = r.firstCapacity;
  return true;
}
}  // namespace joyo
