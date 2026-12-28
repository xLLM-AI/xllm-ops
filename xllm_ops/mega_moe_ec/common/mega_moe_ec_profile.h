/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 供框架与算子按同一规则校验请求、选择专家分块并计算 HCCL 窗口偏移。
#pragma once

#include <cstdint>

namespace mega_moe_ec {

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

struct Request {
  uint32_t epSize, experts, hidden, intermediate, width;
  uint32_t validTokens, capacity;
  float routedScale;
};
constexpr bool SupportsEp(uint32_t epSize) {
  return epSize == 16 || epSize == 48;
}

constexpr bool SupportsWidth(uint32_t width) {
  return width == kNarrowSharedWidth || width == kMaxSharedWidth;
}

constexpr bool SupportsModel(const Request& r) {
  return SupportsEp(r.epSize) && r.experts == kExperts && r.hidden == kHidden &&
         r.intermediate == kIntermediate && SupportsWidth(r.width);
}

constexpr uint64_t AlignScratch(uint64_t bytes) {
  constexpr uint64_t alignment = 4ULL << 20;
  return (bytes + alignment - 1) / alignment * alignment;
}
}  // namespace mega_moe_ec
