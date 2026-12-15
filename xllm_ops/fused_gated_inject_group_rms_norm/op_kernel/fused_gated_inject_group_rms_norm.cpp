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

#include "fused_gated_inject_group_rms_norm_full_load.h"
#include "fused_gated_inject_group_rms_norm_split_g.h"

namespace {

template <typename T, uint32_t WEIGHT_MODE>
__aicore__ inline void RunFullLoadKernel(GM_ADDR residual, GM_ADDR output, GM_ADDR gate, GM_ADDR weight,
    GM_ADDR normed, GM_ADDR residualOut, const FusedGatedInjectGroupRmsNormTilingData& tilingData)
{
    AscendC::TPipe pipe;
    FusedGatedInjectGroupRmsNormKernel::KernelFullLoad<T, WEIGHT_MODE> op;
    op.Init(residual, output, gate, weight, normed, residualOut, tilingData, &pipe);
    op.Process();
}

template <typename T>
__aicore__ inline void RunSplitGKernel(GM_ADDR residual, GM_ADDR output, GM_ADDR gate, GM_ADDR weight,
    GM_ADDR normed, GM_ADDR residualOut, const FusedGatedInjectGroupRmsNormTilingData& tilingData)
{
    AscendC::TPipe pipe;
    FusedGatedInjectGroupRmsNormKernel::KernelSplitGTwoPass<T> op;
    op.Init(residual, output, gate, weight, normed, residualOut, tilingData, &pipe);
    op.Process();
}

} // namespace

extern "C" __global__ __aicore__ void fused_gated_inject_group_rms_norm(
    GM_ADDR residual, GM_ADDR output, GM_ADDR gate, GM_ADDR weight,
    GM_ADDR normed, GM_ADDR residual_out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    if (tilingData.numTokens == 0U) {
        return;
    }
    if (TILING_KEY_IS(10)) {
        RunFullLoadKernel<half, 0U>(residual, output, gate, weight, normed, residual_out, tilingData);
    } else if (TILING_KEY_IS(11)) {
        RunFullLoadKernel<half, 1U>(residual, output, gate, weight, normed, residual_out, tilingData);
    } else if (TILING_KEY_IS(12)) {
        RunFullLoadKernel<half, 2U>(residual, output, gate, weight, normed, residual_out, tilingData);
    } else if (TILING_KEY_IS(13)) {
        RunSplitGKernel<half>(residual, output, gate, weight, normed, residual_out, tilingData);
    } else if (TILING_KEY_IS(20)) {
        RunFullLoadKernel<float, 0U>(residual, output, gate, weight, normed, residual_out, tilingData);
    } else if (TILING_KEY_IS(22)) {
        RunFullLoadKernel<float, 2U>(residual, output, gate, weight, normed, residual_out, tilingData);
    } else if (TILING_KEY_IS(23)) {
        RunSplitGKernel<float>(residual, output, gate, weight, normed, residual_out, tilingData);
    } else if (TILING_KEY_IS(30)) {
        RunFullLoadKernel<bfloat16_t, 0U>(residual, output, gate, weight, normed, residual_out, tilingData);
    } else if (TILING_KEY_IS(31)) {
        RunFullLoadKernel<bfloat16_t, 1U>(residual, output, gate, weight, normed, residual_out, tilingData);
    } else if (TILING_KEY_IS(32)) {
        RunFullLoadKernel<bfloat16_t, 2U>(residual, output, gate, weight, normed, residual_out, tilingData);
    } else if (TILING_KEY_IS(33)) {
        RunSplitGKernel<bfloat16_t>(residual, output, gate, weight, normed, residual_out, tilingData);
    }
}
