/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

#ifndef SEGMENT_ATTENTION_PAIRED_UB_LAYOUT_950_H
#define SEGMENT_ATTENTION_PAIRED_UB_LAYOUT_950_H

#include <cstdint>

namespace sara {
// Reserve one shared, non-overlapping map for the small-head variants.
// Two 64-row states are stored for each pair of KV stages.
struct PairedUbLayout950 {
  static constexpr uint32_t kMaxStages = 32;
  static constexpr uint32_t kPairStateElements = (kMaxStages / 2) * 64;
  static constexpr uint32_t kUbBytes = 196352;
  static constexpr uint32_t kAccO = 0;
  static constexpr uint32_t kFactors = 8192 * sizeof(float);
  static constexpr uint32_t kPairSums =
      kFactors + kPairStateElements * sizeof(float);
  static constexpr uint32_t kSumexp =
      kPairSums + kPairStateElements * sizeof(float);
  static constexpr uint32_t kNegMax = kSumexp + 64 * sizeof(float);
  static constexpr uint32_t kOIO = kNegMax + 128 * sizeof(float);
  static constexpr uint32_t kProbHalf = kOIO + 8192 * sizeof(uint16_t);
  static constexpr uint32_t kWork = kProbHalf + 8192 * sizeof(uint16_t);
  static constexpr uint32_t kBroadcast = kWork + 8192 * sizeof(float);
  static constexpr uint32_t kRowRules = kBroadcast + 8192 * sizeof(float);
  static constexpr uint32_t kRowStarts = kRowRules + 64 * sizeof(int32_t);
  static constexpr uint32_t kRowEnds = kRowStarts + 64 * sizeof(int32_t);
  static constexpr uint32_t kScratch = kRowEnds + 64 * sizeof(int32_t);
  static constexpr uint32_t kScorePair = kScratch + 4672;
  static constexpr uint32_t kEnd = kScorePair + 8192 * sizeof(float);
  static_assert(kEnd <= kUbBytes,
                "Paired 950 UB layout exceeds its allocation");
  static_assert(kEnd % 32 == 0, "Paired 950 buffers must be DMA aligned");
};
}  // namespace sara

#endif
