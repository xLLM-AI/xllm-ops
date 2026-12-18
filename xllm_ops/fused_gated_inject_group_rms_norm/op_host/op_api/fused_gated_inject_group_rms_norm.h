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
 * \file fused_gated_inject_group_rms_norm.h
 * \brief
 */

#ifndef OP_API_INC_LEVEL0_FUSED_GATED_INJECT_GROUP_RMS_NORM_H_
#define OP_API_INC_LEVEL0_FUSED_GATED_INJECT_GROUP_RMS_NORM_H_

#include <array>
#include "opdev/op_executor.h"

namespace l0op {
constexpr size_t FUSED_GATED_INJECT_GROUP_RMS_NORM_OUT_NUM = 2;
// When normedOut / residualOutOut are non-null the kernel writes the caller's
// tensors directly (zero extra device copies). Passing null allocates internal
// tensors, in which case the caller is responsible for copying them out.
const std::array<aclTensor*, FUSED_GATED_INJECT_GROUP_RMS_NORM_OUT_NUM> FusedGatedInjectGroupRmsNorm(
    const aclTensor* residual, const aclTensor* output, const aclTensor* gate, const aclTensor* weight,
    double epsilon, bool addGammaOffset, aclTensor* normedOut, aclTensor* residualOutOut,
    aclOpExecutor* executor);
} // namespace l0op

#endif // OP_API_INC_LEVEL0_FUSED_GATED_INJECT_GROUP_RMS_NORM_H_
