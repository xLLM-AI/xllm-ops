/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef XLLM_OPS_ACLNN_LASER_ATTENTION_H_
#define XLLM_OPS_ACLNN_LASER_ATTENTION_H_

#include "aclnn/acl_meta.h"

extern "C" {
// BNSD_V16 takes FP16 V with each [16, 8, 16] block permuted to [8, 16, 16]
// inside a BNSD-shaped buffer. Both packed layouts require aligned dense
// Q heads=3, KV heads=1, D=128 and equal positive Q/KV storage
// lengths aligned to 256 rows.
// BNSD_V16_TO_BSND restores the scale of V prepared with a 1/256 factor. It writes a
// contiguous [B, valid rows + nextTokens, 3, 128] result and zeros the final
// nextTokens rows (0 to 15) in each batch. preTokens specifies the input padding as in BNSD.
__attribute__((visibility("default"))) aclnnStatus aclnnLaserAttentionGetWorkspaceSize(
    const aclTensor* query, const aclTensor* key, const aclTensor* value,
    const aclTensor* attenMaskOptional, const aclTensor* alibiMaskOptional, const aclTensor* dropMaskOptional,
    double scaleValue, int64_t headNum, char* inputLayout, double keepProb, int64_t preTokens, int64_t nextTokens,
    bool isHighPrecision, const aclTensor* softmaxLogMaxSumOut, const aclTensor* attentionOutOut,
    uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default"))) aclnnStatus aclnnLaserAttention(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
}

#endif  // XLLM_OPS_ACLNN_LASER_ATTENTION_H_
