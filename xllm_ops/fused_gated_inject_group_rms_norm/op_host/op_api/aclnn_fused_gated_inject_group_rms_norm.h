/**
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_LEVEL2_FUSED_GATED_INJECT_GROUP_RMS_NORM_H_
#define OP_API_INC_LEVEL2_FUSED_GATED_INJECT_GROUP_RMS_NORM_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief First-stage aclnnFusedGatedInjectGroupRmsNorm API that calculates the required workspace size.
 * @domain aclnn_ops_infer
 *
 * Fuses the multi-stream gated residual injection and per-stream group RMSNorm:
 *   residual_out[t,h,:] = residual[t,h,:] + gate[t,h] * output[t,:]
 *   normed[t,h,:]       = RMSNorm_group(residual_out[t,h,:]) * (weight[h,:] + (addGammaOffset ? 1 : 0))
 * where RMSNorm_group(x) = x / sqrt(mean(x^2) + epsilon), mean over the trailing group_size dimension.
 *
 * @param [in] residual: Input `residual` of shape [..., H*G] (rank >= 2). FLOAT16 / FLOAT / BFLOAT16, ND.
 * @param [in] output: Input `output` of shape [..., G], same dtype as residual; broadcast over streams H.
 * @param [in] gate: Input `gate` of shape [..., H], same dtype as residual; per-token per-stream scalar.
 * @param [in] weight: Input `weight` of shape [H*G] (1-D), same dtype as residual; affine gamma.
 * @param [in] epsilon: Double value used to prevent division by zero; must be finite and > 0.
 * @param [in] addGammaOffset: Whether gamma = weight + 1 (true) or gamma = weight (false).
 * @param [in] normedOut: Output `normed`, same shape/dtype as residual (independent allocation).
 * @param [in] residualOutOut: Output `residual_out`, same shape/dtype as residual (independent allocation).
 * @param [out] workspaceSize: Always 0 (zero HBM user workspace).
 * @param [out] executor: Operator executor containing the computation flow.
 * @return aclnnStatus: Status code.
 */
ACLNN_API aclnnStatus aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize(
    const aclTensor* residual, const aclTensor* output, const aclTensor* gate, const aclTensor* weight,
    double epsilon, bool addGammaOffset, const aclTensor* normedOut, const aclTensor* residualOutOut,
    uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief Second-stage aclnnFusedGatedInjectGroupRmsNorm API that executes the computation.
 *
 * @param [in] workspace: Workspace pointer (unused because workspaceSize == 0, may be nullptr).
 * @param [in] workspaceSize: Workspace size returned by aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize (0).
 * @param [in] executor: Operator executor containing the computation flow.
 * @param [in] stream: ACL stream used to execute the operator.
 * @return aclnnStatus: Status code.
 */
ACLNN_API aclnnStatus aclnnFusedGatedInjectGroupRmsNorm(void* workspace, uint64_t workspaceSize,
                                                        aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_FUSED_GATED_INJECT_GROUP_RMS_NORM_H_