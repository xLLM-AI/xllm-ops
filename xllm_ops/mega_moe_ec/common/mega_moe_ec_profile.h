/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 供框架与算子按同一规则校验请求、选择专家分块并计算 HCCL 窗口偏移。
#pragma once

#include "mega_moe_ec_dims.h"

namespace mega_moe_ec {
using namespace ::ec_dims;

struct Request {
  uint32_t epSize, experts, hidden, intermediate, width;
  uint32_t validTokens, capacity;
  float routedScale;
};
constexpr bool SupportsEp(uint32_t epSize) {
  // The host tiler checks this against the actual architecture.
  return epSize == 8 || epSize == 16 || epSize == 48;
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
