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
#ifndef OP_API_INC_LEVEL2_ACLNN_FUSED_GATED_INJECT_GROUP_RMS_NORM_H_
#define OP_API_INC_LEVEL2_ACLNN_FUSED_GATED_INJECT_GROUP_RMS_NORM_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief First-stage aclnnFusedGatedInjectGroupRmsNorm API that calculates the required workspace size.
 * @domain aclnn_ops_infer
 *
 * Flattens all leading dimensions of residual into num_tokens, with width = num_streams * group_size,
 * and performs the gated residual injection together with per-stream RMSNorm:
 *     combined = residual + gate * output
 *     normed = combined * rsqrt(mean(combined^2) + epsilon) * (weight + (addGammaOffset ? 1 : 0))
 *     residual_out = combined
 * Both outputs are independent tensors with the same shape and dtype as residual.
 *
 * @param [in] residual:
 * Multi-stream residual state. Supports BFLOAT16, FLOAT16 and FLOAT32 with rank in [2, 8].
 * Leading dimensions are flattened into num_tokens; the last dimension is num_streams * group_size.
 * @param [in] output:
 * Sub-layer output injected into every residual stream. Same rank and leading dimensions as residual,
 * last dimension is group_size.
 * @param [in] gate:
 * Per-token, per-stream scalar gate. Same rank and leading dimensions as residual, last dimension is
 * num_streams.
 * @param [in] weight:
 * Per-stream, per-channel normalization weight. Must be a 1-D tensor of length num_streams * group_size.
 * @param [in] epsilon: Value added to the mean square before rsqrt; must be finite and greater than 0.
 * @param [in] addGammaOffset: Whether to use weight + 1 as the normalization gamma.
 * @param [in] normedOut:
 * Output normalized tensor. Must have the same shape and dtype as residual.
 * @param [in] residualOutOut:
 * Output combined residual tensor. Must have the same shape and dtype as residual.
 * @param [out] workspaceSize: Workspace size that the caller must allocate on the NPU device.
 * @param [out] executor: Operator executor containing the computation flow.
 * @return aclnnStatus: Status code.
 */
ACLNN_API aclnnStatus aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize(
    const aclTensor* residual, const aclTensor* output, const aclTensor* gate, const aclTensor* weight,
    double epsilon, bool addGammaOffset, aclTensor* normedOut, aclTensor* residualOutOut, uint64_t* workspaceSize,
    aclOpExecutor** executor);

/**
 * @brief Second-stage aclnnFusedGatedInjectGroupRmsNorm API that executes the computation.
 *
 * @param [in] workspace: Start address of the workspace allocated on the NPU device.
 * @param [in] workspaceSize: Workspace size returned by aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize.
 * @param [in] executor: Operator executor containing the computation flow.
 * @param [in] stream: ACL stream used to execute the operator.
 * @return aclnnStatus: Status code.
 */
ACLNN_API aclnnStatus aclnnFusedGatedInjectGroupRmsNorm(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_FUSED_GATED_INJECT_GROUP_RMS_NORM_H_
