/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_gdn_conv_qkv_gate.cpp
 * \brief Entry of FusedGdnConvQkvGate (AIV-only).
 */
#include "fused_gdn_conv_qkv_gate.h"

using namespace AscendC;

#define FUSED_GDN_CONV_QKV_GATE_OP_IMPL(TYPE)                                                             \
    do {                                                                                                  \
        fused_gdn_conv_qkv_gate_ns::FusedGdnConvQkvGateKernel<TYPE> op(&pipe, &tilingData);               \
        op.Init(qkv, convWeight, convCache, cuSeqlens, convReadIndices, convWriteIndices, initialState,   \
                a, b, aLog, dtBias, qOut, kOut, vOut, gOut, betaOut, convCacheOut);                       \
        op.Process();                                                                                     \
    } while (0)

extern "C" __global__ __aicore__ void fused_gdn_conv_qkv_gate(
    GM_ADDR qkv, GM_ADDR convWeight, GM_ADDR convCache, GM_ADDR cuSeqlens, GM_ADDR convReadIndices,
    GM_ADDR convWriteIndices, GM_ADDR initialState, GM_ADDR a, GM_ADDR b, GM_ADDR aLog, GM_ADDR dtBias,
    GM_ADDR qOut, GM_ADDR kOut, GM_ADDR vOut, GM_ADDR gOut, GM_ADDR betaOut, GM_ADDR convCacheOut,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(FusedGdnConvQkvGateTilingData);
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    if (tilingData.numTokens <= 0 || tilingData.numSeqs <= 0) {
        return;
    }
    TPipe pipe;
    if (TILING_KEY_IS(10)) {
        FUSED_GDN_CONV_QKV_GATE_OP_IMPL(half);
    } else if (TILING_KEY_IS(20)) {
        FUSED_GDN_CONV_QKV_GATE_OP_IMPL(float);
    } else if (TILING_KEY_IS(30)) {
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        FUSED_GDN_CONV_QKV_GATE_OP_IMPL(bfloat16_t);
#endif
    }
}
