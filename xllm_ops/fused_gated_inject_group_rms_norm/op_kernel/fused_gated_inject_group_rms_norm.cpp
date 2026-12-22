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
 * \file fused_gated_inject_group_rms_norm.cpp
 * \brief kernel 入口：按 tiling key（dtypeKey*10 + modeKey）分发 9 个实例。
 *        tiling key 10/20/30 -> TOKEN(half/float/bf16)
 *                   11/21/31 -> PAIR(half/float/bf16)
 *                   12/22/32 -> SPLIT_D(half/float/bf16)
 */
#include "fused_gated_inject_group_rms_norm.h"
#include "fused_gated_inject_group_rms_norm_pair.h"
#include "fused_gated_inject_group_rms_norm_split_d.h"

using namespace FusedGatedInjectGroupRmsNormKernel;

extern "C" __global__ __aicore__ void fused_gated_inject_group_rms_norm(
    GM_ADDR residual, GM_ADDR output, GM_ADDR gate, GM_ADDR weight,
    GM_ADDR normed, GM_ADDR residual_out, GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if (TILING_KEY_IS(10)) {           // TOKEN, FP16
        KernelFusedGatedInjectGroupRmsNorm<half> op(&pipe);
        op.Init(residual, output, gate, weight, normed, residual_out, workspace, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(20)) {    // TOKEN, FP32
        KernelFusedGatedInjectGroupRmsNorm<float> op(&pipe);
        op.Init(residual, output, gate, weight, normed, residual_out, workspace, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(30)) {    // TOKEN, BF16
        KernelFusedGatedInjectGroupRmsNorm<bfloat16_t> op(&pipe);
        op.Init(residual, output, gate, weight, normed, residual_out, workspace, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(11)) {    // PAIR, FP16
        KernelFusedGatedInjectGroupRmsNormPair<half> op(&pipe);
        op.Init(residual, output, gate, weight, normed, residual_out, workspace, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(21)) {    // PAIR, FP32
        KernelFusedGatedInjectGroupRmsNormPair<float> op(&pipe);
        op.Init(residual, output, gate, weight, normed, residual_out, workspace, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(31)) {    // PAIR, BF16
        KernelFusedGatedInjectGroupRmsNormPair<bfloat16_t> op(&pipe);
        op.Init(residual, output, gate, weight, normed, residual_out, workspace, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(12)) {    // SPLIT_D, FP16
        KernelFusedGatedInjectGroupRmsNormSplitD<half> op(&pipe);
        op.Init(residual, output, gate, weight, normed, residual_out, workspace, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(22)) {    // SPLIT_D, FP32
        KernelFusedGatedInjectGroupRmsNormSplitD<float> op(&pipe);
        op.Init(residual, output, gate, weight, normed, residual_out, workspace, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(32)) {    // SPLIT_D, BF16
        KernelFusedGatedInjectGroupRmsNormSplitD<bfloat16_t> op(&pipe);
        op.Init(residual, output, gate, weight, normed, residual_out, workspace, &tilingData);
        op.Process();
    }
}