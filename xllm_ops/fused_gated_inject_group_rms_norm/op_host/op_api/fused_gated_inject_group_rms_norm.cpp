/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_gated_inject_group_rms_norm.cpp
 * \brief
 */
#include "fused_gated_inject_group_rms_norm.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/common_types.h"
#include "aclnn_kernels/cast.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(FusedGatedInjectGroupRmsNorm);

const std::array<aclTensor*, FUSED_GATED_INJECT_GROUP_RMS_NORM_OUT_NUM> FusedGatedInjectGroupRmsNorm(
    const aclTensor* residual, const aclTensor* output, const aclTensor* gate, const aclTensor* weight,
    double epsilon, bool addGammaOffset, aclTensor* normedOut, aclTensor* residualOutOut,
    aclOpExecutor* executor)
{
    L0_DFX(FusedGatedInjectGroupRmsNorm, residual, output, gate, weight, epsilon, addGammaOffset);

    auto normed = normedOut != nullptr ? normedOut :
        executor->AllocTensor(residual->GetViewShape(), residual->GetDataType(), residual->GetViewFormat());
    auto residualOut = residualOutOut != nullptr ? residualOutOut :
        executor->AllocTensor(residual->GetViewShape(), residual->GetDataType(), residual->GetViewFormat());

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        FusedGatedInjectGroupRmsNorm, OP_INPUT(residual, output, gate, weight), OP_OUTPUT(normed, residualOut),
        OP_ATTR(static_cast<float>(epsilon), addGammaOffset));
    if (ret != ACL_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "FusedGatedInjectGroupRmsNorm ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return {nullptr, nullptr};
    }
    return {normed, residualOut};
}
} // namespace l0op
