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

#ifndef SEGMENT_AWARE_RAGGED_ATTENTION_TILING_H
#define SEGMENT_AWARE_RAGGED_ATTENTION_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {
constexpr uint32_t ScoreGuardWorkspaceBytes(uint32_t aicCores) {
  // Two AIV flags per AIC. Keep the following score workspace aligned.
  return ((aicCores * 2 + 511) / 512) * 512;
}

BEGIN_TILING_DATA_DEF(SegmentAwareRaggedAttentionTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batch)
TILING_DATA_FIELD_DEF(uint32_t, totalQ)
TILING_DATA_FIELD_DEF(uint32_t, numKVHeads)
TILING_DATA_FIELD_DEF(uint32_t, headDim)
TILING_DATA_FIELD_DEF(uint32_t, maxBlocks)
TILING_DATA_FIELD_DEF(uint32_t, maxSegs)
TILING_DATA_FIELD_DEF(uint32_t, numStages)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum)
TILING_DATA_FIELD_DEF(uint32_t, kvGroup)
TILING_DATA_FIELD_DEF(uint32_t, crossInterval)
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(SegmentAwareRaggedAttention,
                           SegmentAwareRaggedAttentionTilingData)
}  // namespace optiling

#endif
