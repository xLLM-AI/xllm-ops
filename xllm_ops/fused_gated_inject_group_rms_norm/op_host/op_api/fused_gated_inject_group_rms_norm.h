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
 * \file fused_gated_inject_group_rms_norm.h
 * \brief L0 封装：l0op::FusedGatedInjectGroupRmsNorm（4 入 2 出 + 2 属性，无 workspace）
 */

#ifndef OP_API_INC_LEVEL0_FUSED_GATED_INJECT_GROUP_RMS_NORM_H_
#define OP_API_INC_LEVEL0_FUSED_GATED_INJECT_GROUP_RMS_NORM_H_

#include "opdev/op_executor.h"

namespace l0op {
constexpr size_t FUSED_GATED_INJECT_GROUP_RMS_NORM_OUT_NUM = 2;
const std::array<aclTensor*, FUSED_GATED_INJECT_GROUP_RMS_NORM_OUT_NUM> FusedGatedInjectGroupRmsNorm(
    const aclTensor* residual, const aclTensor* output, const aclTensor* gate, const aclTensor* weight,
    double epsilon, bool addGammaOffset, aclOpExecutor* executor);
} // namespace l0op

#endif // OP_API_INC_LEVEL0_FUSED_GATED_INJECT_GROUP_RMS_NORM_H_