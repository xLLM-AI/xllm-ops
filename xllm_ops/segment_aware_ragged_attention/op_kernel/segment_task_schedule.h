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

#ifndef SEGMENT_TASK_SCHEDULE_H
#define SEGMENT_TASK_SCHEDULE_H
#include <cstdint>

#if defined(__CCE__)
#define SARA_SCHEDULE_INLINE __aicore__ inline
#else
#define SARA_SCHEDULE_INLINE inline
#endif

namespace sara {
// Cores outside the final partial wave have less work. Assign the earliest,
// precision-compensated query tiles to those cores first. Only the first
// complete wave is rotated; all later task/head ordering stays unchanged.
SARA_SCHEDULE_INLINE int32_t TaskId(int32_t wave,
                                    int32_t core,
                                    int32_t cores,
                                    int32_t total) {
  if (wave == 0 && total >= cores)
    core = (core + cores - total % cores) % cores;
  return wave * cores + core;
}
}  // namespace sara
#undef SARA_SCHEDULE_INLINE
#endif
