/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */

/*!
 * \file aclnn_qkv_projection_rmsnorm_rope_gate_alltoall.h
 * \brief QKV projection + RMSNorm + RoPE + gate with the Ulysses head-scatter all-to-all fused in.
 */
#ifndef OP_API_INC_QKV_PROJECTION_RMSNORM_ROPE_GATE_ALLTOALL_H_
#define OP_API_INC_QKV_PROJECTION_RMSNORM_ROPE_GATE_ALLTOALL_H_

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief First stage: computes the workspace size. Inputs are those of
 * aclnnQkvProjectionRmsnormRopeGate; `group` names the HCCL communicator of the all-to-all group,
 * `world_size` its rank count and `callTag` the label of this call, the same on every rank and
 * different from call to call (1..2^31-1).
 */
__attribute__((visibility("default"))) aclnnStatus aclnnQkvProjectionRmsnormRopeGateAlltoallGetWorkspaceSize(
    const aclTensor* x, const aclTensor* weight, const aclTensor* qGamma, const aclTensor* kGamma,
    const aclTensor* rope, const char* group, int64_t worldSize, int64_t kShift, int64_t callTag,
    const aclTensor* q, const aclTensor* k, const aclTensor* v, const aclTensor* gate,
    uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief Second stage: runs the operator on `stream`.
 */
__attribute__((visibility("default"))) aclnnStatus aclnnQkvProjectionRmsnormRopeGateAlltoall(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif
#endif  // OP_API_INC_QKV_PROJECTION_RMSNORM_ROPE_GATE_ALLTOALL_H_
