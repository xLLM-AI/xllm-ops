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

#ifndef SEGMENT_METADATA_H
#define SEGMENT_METADATA_H
#include "kernel_operator.h"

struct SegmentInteraction {
  int32_t begin;
  int32_t end;
};

__aicore__ inline SegmentInteraction GetSegmentInteraction(
    const AscendC::GlobalTensor<int>& offsets,
    const AscendC::GlobalTensor<int>& rules,
    int64_t base,
    int32_t max_segs) {
  const int32_t first_end = offsets.GetValue(base + 1);
  if (max_segs == 1) {
    // A single rule-1 segment spans the whole request. Other single segments
    // have no interaction range.
    return {rules.GetValue(0) == 1 ? 0 : first_end, first_end};
  }
  return {first_end, offsets.GetValue(base + 2)};
}

__aicore__ inline int32_t SegmentGapPrefix(
    const AscendC::GlobalTensor<int>& offsets,
    const AscendC::GlobalTensor<int>& rules,
    int32_t batch_id,
    int32_t max_segs,
    int32_t q_start,
    int32_t q_end) {
  if (max_segs < 3) return q_start;
  const int64_t base = (int64_t)batch_id * (max_segs + 1);
  const int32_t suffix_start = offsets.GetValue(base + max_segs - 1);
  if (q_start >= suffix_start) return suffix_start;
  if (q_start < offsets.GetValue(base + 2)) return q_start;
  int32_t lo = 0, hi = max_segs;
  while (lo < hi) {
    const int32_t mid = (lo + hi) / 2;
    if (offsets.GetValue(base + mid + 1) < q_end)
      lo = mid + 1;
    else
      hi = mid;
  }
  return rules.GetValue(lo) == 2 ? offsets.GetValue(base + lo) : q_start;
}

#endif
