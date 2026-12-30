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
 * \file fused_gdn_conv_qkv_gate_tiling.h
 * \brief tiling data 字段定义与 CompileInfo
 *
 * 说明：cu_seqlens / conv_read_indices / conv_write_indices / initial_state 为 device 侧输入，host tiling
 * 读不到其数值，因此块划分（按序列 + 每序列 tokensPerBlock 切块）在 kernel 内按同一确定性规则现场枚举：
 *   对 s = 0..numSeqs-1：nblk_s = ceil((cu[s+1]-cu[s]) / tokensPerBlock)，全局块序按 s 递增拼接；
 *   totalBlocks 由此得出；第 c 核处理全局块号 [c*totalBlocks/blockDim, (c+1)*totalBlocks/blockDim)。
 */
#ifndef FUSED_GDN_CONV_QKV_GATE_TILING_H_
#define FUSED_GDN_CONV_QKV_GATE_TILING_H_

#include <cstdint>
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(FusedGdnConvQkvGateTilingData)
    // ---- shape ----
    TILING_DATA_FIELD_DEF(uint32_t, total_tokens);    // num_tokens = qkv.shape[0]
    TILING_DATA_FIELD_DEF(uint32_t, num_seqs);        // cu_seqlens.shape[0] - 1
    TILING_DATA_FIELD_DEF(uint32_t, key_dim);
    TILING_DATA_FIELD_DEF(uint32_t, value_dim);
    TILING_DATA_FIELD_DEF(uint32_t, conv_dim);        // 2*key_dim + value_dim
    TILING_DATA_FIELD_DEF(uint32_t, num_value_heads);// a.shape[1]
    // ---- 卷积 / 缓存 ----
    TILING_DATA_FIELD_DEF(uint32_t, kernel_size);     // 1..8
    TILING_DATA_FIELD_DEF(uint32_t, hist);            // kernel_size - 1
    TILING_DATA_FIELD_DEF(uint32_t, cache_hist);      // conv_cache.shape[1]
    TILING_DATA_FIELD_DEF(uint32_t, cache_stride);    // conv_cache.shape[2]
    TILING_DATA_FIELD_DEF(uint32_t, col_offset);      // cache_col_offset
    TILING_DATA_FIELD_DEF(uint32_t, num_cache_slots); // conv_cache.shape[0]
    // ---- 调度 ----
    TILING_DATA_FIELD_DEF(uint32_t, aiv_num);         // 物理 AIV 核数
    TILING_DATA_FIELD_DEF(uint32_t, path);            // 0 GENERAL / 1 LATENCY
    TILING_DATA_FIELD_DEF(uint32_t, col_chunk);       // GENERAL 行内列分块 C（64 元素对齐）
    TILING_DATA_FIELD_DEF(uint32_t, tokens_per_block);// GENERAL 每块 token 数；LATENCY 时恒为 8（单核分块上限）
    // ---- 控制 ----
    TILING_DATA_FIELD_DEF(uint32_t, dtype_key);       // 1 FP16 / 2 FP32 / 3 BF16
    TILING_DATA_FIELD_DEF(uint32_t, compute_gate);    // 0/1
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedGdnConvQkvGate, FusedGdnConvQkvGateTilingData)

struct FusedGdnConvQkvGateCompileInfo {
    uint32_t totalCoreNum = 0;  // AIV 核数（ascend910_93: 48）
    uint64_t totalUbSize = 0;   // 每 AIV 的 UB 字节数（192 KB 级）
    uint32_t vecCoreNum = 0;
};
} // namespace optiling
#endif // FUSED_GDN_CONV_QKV_GATE_TILING_H_