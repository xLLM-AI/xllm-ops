/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_GATED_INJECT_GROUP_RMS_NORM_TILING_H
#define FUSED_GATED_INJECT_GROUP_RMS_NORM_TILING_H

#include <cstdint>
#include "register/tilingdata_base.h"

namespace optiling {
constexpr uint32_t TILING_DTYPE_FP16 = 1;
constexpr uint32_t TILING_DTYPE_FP32 = 2;
constexpr uint32_t TILING_DTYPE_BF16 = 3;

constexpr uint32_t TILING_MODE_FULL_FP32_WEIGHT = 0;
constexpr uint32_t TILING_MODE_FULL_RAW_WEIGHT = 1;
constexpr uint32_t TILING_MODE_FULL_STREAM_WEIGHT = 2;
constexpr uint32_t TILING_MODE_SPLIT_G_TWO_PASS = 3;

BEGIN_TILING_DATA_DEF(FusedGatedInjectGroupRmsNormTilingData)
    TILING_DATA_FIELD_DEF(uint64_t, numTokens);
    TILING_DATA_FIELD_DEF(uint64_t, totalTasks);
    TILING_DATA_FIELD_DEF(uint32_t, numStreams);
    TILING_DATA_FIELD_DEF(uint32_t, groupSize);
    TILING_DATA_FIELD_DEF(uint32_t, alignedGroupSize);
    TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
    TILING_DATA_FIELD_DEF(uint32_t, baseTasksPerCore);
    TILING_DATA_FIELD_DEF(uint32_t, bigCoreNum);
    TILING_DATA_FIELD_DEF(float, epsilon);
    TILING_DATA_FIELD_DEF(float, invGroupSize);
    TILING_DATA_FIELD_DEF(uint32_t, tileG);
    TILING_DATA_FIELD_DEF(uint32_t, gateBatchTokens);
    TILING_DATA_FIELD_DEF(uint32_t, gateRawBytes);
    TILING_DATA_FIELD_DEF(uint32_t, gateFp32Bytes);
    TILING_DATA_FIELD_DEF(uint32_t, dbFactor);
    TILING_DATA_FIELD_DEF(uint32_t, splitMode);
    TILING_DATA_FIELD_DEF(uint32_t, isAligned);
    TILING_DATA_FIELD_DEF(uint32_t, addGammaOffset);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedGatedInjectGroupRmsNorm, FusedGatedInjectGroupRmsNormTilingData)
} // namespace optiling

#endif // FUSED_GATED_INJECT_GROUP_RMS_NORM_TILING_H
