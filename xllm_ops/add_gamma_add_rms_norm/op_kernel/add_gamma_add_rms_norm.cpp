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
 * \file add_gamma_add_rms_norm.cpp
 * \brief
 */
#include "add_gamma_add_rms_norm.h"
#include "add_gamma_add_rms_norm_split_d.h"
#include "add_gamma_add_rms_norm_merge_n.h"
#include "add_gamma_add_rms_norm_multi_n.h"
#include "add_gamma_add_rms_norm_single_n.h"

using namespace AscendC;

#define ADD_GAMMA_ADD_RMS_NORM_OP_IMPL(templateClass, ...)      \
    do {                                                       \
        templateClass<__VA_ARGS__> op(&pipe);                  \
        op.Init(x1, x2, x3, gamma, y, rstd, x, workspace, &tilingData); \
        op.Process();                                          \
    } while (0)

extern "C" __global__ __aicore__ void add_gamma_add_rms_norm(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x3, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd, GM_ADDR x, GM_ADDR workspace,
    GM_ADDR tiling)
{
    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(10)) {
        ADD_GAMMA_ADD_RMS_NORM_OP_IMPL(KernelAddGammaAddRmsNorm, half);
    } else if (TILING_KEY_IS(20)) {
        ADD_GAMMA_ADD_RMS_NORM_OP_IMPL(KernelAddGammaAddRmsNorm, float);
    } else if (TILING_KEY_IS(30)) {
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        ADD_GAMMA_ADD_RMS_NORM_OP_IMPL(KernelAddGammaAddRmsNorm, bfloat16_t);
#endif
    } else if (TILING_KEY_IS(11)) {
        ADD_GAMMA_ADD_RMS_NORM_OP_IMPL(KernelAddGammaAddRmsNormSplitD, half, ADD_GAMMA_ADD_RMS_NORM_MODE);
    } else if (TILING_KEY_IS(21)) {
        ADD_GAMMA_ADD_RMS_NORM_OP_IMPL(KernelAddGammaAddRmsNormSplitD, float, ADD_GAMMA_ADD_RMS_NORM_MODE);
    } else if (TILING_KEY_IS(31)) {
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        ADD_GAMMA_ADD_RMS_NORM_OP_IMPL(KernelAddGammaAddRmsNormSplitD, bfloat16_t, ADD_GAMMA_ADD_RMS_NORM_MODE);
#endif
    } else if (TILING_KEY_IS(12)) {
        ADD_GAMMA_ADD_RMS_NORM_OP_IMPL(KernelAddGammaAddRmsNormMergeN, half, ADD_GAMMA_ADD_RMS_NORM_MODE);
    } else if (TILING_KEY_IS(22)) {
        ADD_GAMMA_ADD_RMS_NORM_OP_IMPL(KernelAddGammaAddRmsNormMergeN, float, ADD_GAMMA_ADD_RMS_NORM_MODE);
    } else if (TILING_KEY_IS(32)) {
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        ADD_GAMMA_ADD_RMS_NORM_OP_IMPL(KernelAddGammaAddRmsNormMergeN, bfloat16_t, ADD_GAMMA_ADD_RMS_NORM_MODE);
#endif
    } else if (TILING_KEY_IS(13)) {
        ADD_GAMMA_ADD_RMS_NORM_OP_IMPL(KernelAddGammaAddRmsNormSingleN, half, ADD_GAMMA_ADD_RMS_NORM_MODE);
    } else if (TILING_KEY_IS(23)) {
        ADD_GAMMA_ADD_RMS_NORM_OP_IMPL(KernelAddGammaAddRmsNormSingleN, float, ADD_GAMMA_ADD_RMS_NORM_MODE);
    } else if (TILING_KEY_IS(33)) {
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        ADD_GAMMA_ADD_RMS_NORM_OP_IMPL(KernelAddGammaAddRmsNormSingleN, bfloat16_t, ADD_GAMMA_ADD_RMS_NORM_MODE);
#endif
    } else if (TILING_KEY_IS(14)) {
        ADD_GAMMA_ADD_RMS_NORM_OP_IMPL(KernelAddGammaAddRmsNormMultiN, half, ADD_GAMMA_ADD_RMS_NORM_MODE);
    } else if (TILING_KEY_IS(34)) {
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        ADD_GAMMA_ADD_RMS_NORM_OP_IMPL(KernelAddGammaAddRmsNormMultiN, bfloat16_t, ADD_GAMMA_ADD_RMS_NORM_MODE);
#endif
    }
}
