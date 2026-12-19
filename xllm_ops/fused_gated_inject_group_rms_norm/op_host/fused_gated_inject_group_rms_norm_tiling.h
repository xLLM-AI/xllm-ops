/**
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_gated_inject_group_rms_norm_tiling.h
 * \brief tiling data 字段定义与 CompileInfo
 */
#ifndef FUSED_GATED_INJECT_GROUP_RMS_NORM_TILING_H_
#define FUSED_GATED_INJECT_GROUP_RMS_NORM_TILING_H_

#include <cstdint>
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(FusedGatedInjectGroupRmsNormTilingData)
    // ---- shape ----
    TILING_DATA_FIELD_DEF(uint32_t, num_tokens);       // T = prod(residual.shape[:-1])
    TILING_DATA_FIELD_DEF(uint32_t, num_streams);      // H = gate.shape[-1]
    TILING_DATA_FIELD_DEF(uint32_t, group_size);       // G = output.shape[-1]
    TILING_DATA_FIELD_DEF(uint32_t, group_size_align); // ceil(G / 64) * 64 (fp32 64-lane 对齐)
    // ---- TOKEN / SPLIT_D 切核 ----
    TILING_DATA_FIELD_DEF(uint32_t, block_factor);      // 每核 token 数 = ceil(T / core_num)
    TILING_DATA_FIELD_DEF(uint32_t, last_block_factor); // 末核 token 数
    TILING_DATA_FIELD_DEF(uint32_t, use_core_num);      // 实际 BlockDim
    // ---- PAIR 切核 ----
    TILING_DATA_FIELD_DEF(uint32_t, pairs_per_core);     // 每核 (t,h) 对数 = ceil(T*H / core_num)
    TILING_DATA_FIELD_DEF(uint32_t, last_pairs_per_core); // 末核对数
    // ---- SPLIT_D ----
    TILING_DATA_FIELD_DEF(uint32_t, split_chunk); // 每遍列块长度（64 对齐）
    // ---- 属性 / 控制 ----
    TILING_DATA_FIELD_DEF(uint32_t, double_buffer);    // 1=流式队列深度 2
    TILING_DATA_FIELD_DEF(uint32_t, add_gamma_offset); // 0/1
    TILING_DATA_FIELD_DEF(float, epsilon);             // 防除零（fp32）
    TILING_DATA_FIELD_DEF(float, inv_group_size);      // 1.0f / G
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedGatedInjectGroupRmsNorm, FusedGatedInjectGroupRmsNormTilingData)

struct FusedGatedInjectGroupRmsNormCompileInfo {
    uint32_t totalCoreNum = 0;  // AIV 核数（ascend910_93: 48）
    uint64_t totalUbSize = 0;   // 每 AIV 的 UB 字节数（192 KB 级）
    uint32_t vecCoreNum = 0;
};
} // namespace optiling
#endif // FUSED_GATED_INJECT_GROUP_RMS_NORM_TILING_H_