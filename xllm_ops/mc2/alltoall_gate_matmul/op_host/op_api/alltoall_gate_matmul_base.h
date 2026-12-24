/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_alltoall_gate_matmul.h
 * \brief
 */
#ifndef OP_API_INC_ALLTOALL_GATE_MATMUL_BASE
#define OP_API_INC_ALLTOALL_GATE_MATMUL_BASE

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

__attribute__((visibility("default"))) aclnnStatus aclnnAlltoallGateMatmulBaseGetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* biasOptional, const aclIntArray* alltoAllAxesOptional,
    const char* group, const char* commMode, bool transposeX1, bool transposeX2, const aclTensor* output,
    const aclTensor* alltoAllOutOptional, uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default"))) aclnnStatus aclnnAlltoallGateMatmulBase(void* workspace, uint64_t workspaceSize,
                                                                           aclOpExecutor* executor, aclrtStream stream);

// xllm-ops 扩展（gate 功能）：带 gate 的两段式接口。
// y = (alltoall(x1) 转置后逐列乘 gate) @ x2 [+ bias]。
// gateOptional 为空时等价于 aclnnAlltoallGateMatmul（headsPerRank / headDim 必须为 0）。
// gate 形状 [ceil(x1.M / world_size), world_size * headsPerRank]，dtype 与 x1 相同；
// 每个系数沿 head_dim 连续重复（repeat_interleave），headsPerRank * headDim 必须等于 x1 的第二维。
// 仅 Ascend910_93 支持，通信模式固定为 ai_cpu。
__attribute__((visibility("default"))) aclnnStatus aclnnAlltoallGateMatmulWithGateGetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* biasOptional, const aclTensor* gateOptional,
    const aclIntArray* alltoAllAxesOptional, const char* group, bool transposeX2, int64_t headsPerRank,
    int64_t headDim, const aclTensor* output, const aclTensor* alltoAllOutOptional, uint64_t* workspaceSize,
    aclOpExecutor** executor);

__attribute__((visibility("default"))) aclnnStatus aclnnAlltoallGateMatmulWithGate(void* workspace, uint64_t workspaceSize,
                                                                           aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_ALLTOALL_GATE_MATMUL_BASE
