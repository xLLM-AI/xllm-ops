/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 统一路由核的分块长度和用户工作区大小，所有偏移均按字节计算。

#pragma once

#include "mega_moe_ec_profile.h"

namespace mega_moe_ec {

constexpr uint32_t kRouteTile = 4096;

constexpr uint64_t RouteWorkspaceBytes(uint32_t ep,
                                       uint32_t rows,
                                       uint32_t validTokens,
                                       uint32_t stride) {
  // BF16 score shards, two banks of (FP32 key, INT32 index) records per
  // local expert, then the aligned INT32 slot slices for this token owner.
  const uint64_t aligned =
      (uint64_t(validTokens) + kRouteTile - 1) / kRouteTile * kRouteTile;
  const uint64_t scores = 2ULL * kExperts * ep * rows;
  const uint64_t records = 2ULL * 8 * (kExperts / ep) * aligned;
  const uint64_t slots = sizeof(int32_t) * uint64_t(kExperts) * stride;
  return scores + records + slots;
}

}  // namespace mega_moe_ec
