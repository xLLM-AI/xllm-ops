/**
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_LEVEL2_ACLNN_FUSED_GDN_CONV_QKV_GATE_H_
#define OP_API_INC_LEVEL2_ACLNN_FUSED_GDN_CONV_QKV_GATE_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief First-stage aclnnFusedGdnConvQkvGate API that validates parameters and calculates workspace size.
 * @domain aclnn_ops_infer
 *
 * Fused Gated-DeltaNet linear-attention frontend on packed variable-length sequences (Atlas 800T A3):
 *   - short causal depthwise conv (kernel_size taps) over qkv + prefix history from conv_cache[read_idx]
 *     columns [cacheColOffset, cacheColOffset + convDim), followed by SiLU;
 *   - split into qOut [T, keyDim], kOut [T, keyDim], vOut [T, valueDim];
 *   - write back latest (kernelSize-1) history rows in-place into conv_cache[write_idx] (alias convCacheOutOut),
 *     zeroing rows [hist, cacheHist) when cacheHist > hist; untouched slots / columns stay intact;
 *   - gate: gOut = -exp(aLog) * softplus(a + dtBias), betaOut = sigmoid(b) per token per value head
 *     (skipped when computeGate == false).
 *
 * @param [in] qkv: [num_tokens, conv_dim], FLOAT16 / FLOAT / BFLOAT16, ND contiguous.
 * @param [in] convWeight: [kernel_size, conv_dim], same dtype as qkv; 1 <= kernel_size <= 8.
 * @param [in] convCache: [num_cache_slots, cache_hist, cache_stride], same dtype; in-place alias of convCacheOutOut.
 * @param [in] cuSeqlens: [num_seqs + 1], INT32, non-decreasing, first 0, last num_tokens.
 * @param [in] convReadIndices: [num_seqs], INT32, in [0, num_cache_slots) or -1.
 * @param [in] convWriteIndices: [num_seqs], INT32, in [0, num_cache_slots) or -1.
 * @param [in] initialState: [num_seqs], BOOL.
 * @param [in] a: [num_tokens, num_value_heads], same dtype as qkv.
 * @param [in] b: [num_tokens, num_value_heads], same dtype as qkv.
 * @param [in] aLog: [num_value_heads], FLOAT32.
 * @param [in] dtBias: [num_value_heads], FLOAT32.
 * @param [in] keyDim: positive int64; 2*keyDim + valueDim == conv_dim.
 * @param [in] valueDim: positive int64.
 * @param [in] computeGate: default true; false skips g/beta computation.
 * @param [in] cacheColOffset: non-negative int64; cacheColOffset + conv_dim <= cache_stride.
 * @param [out] qOutOut / kOutOut / vOutOut: independent outputs.
 * @param [out] gOutOut / betaOutOut: independent outputs [num_tokens, num_value_heads].
 * @param [in] convCacheOutOut: must be the SAME tensor storage as convCache (in-place alias).
 * @param [out] workspaceSize: Always 0 (zero HBM user workspace).
 * @param [out] executor: Operator executor.
 * @return aclnnStatus
 */
ACLNN_API aclnnStatus aclnnFusedGdnConvQkvGateGetWorkspaceSize(
    const aclTensor* qkv, const aclTensor* convWeight, const aclTensor* convCache,
    const aclTensor* cuSeqlens, const aclTensor* convReadIndices, const aclTensor* convWriteIndices,
    const aclTensor* initialState, const aclTensor* a, const aclTensor* b,
    const aclTensor* aLog, const aclTensor* dtBias,
    int64_t keyDim, int64_t valueDim, bool computeGate, int64_t cacheColOffset,
    const aclTensor* qOutOut, const aclTensor* kOutOut, const aclTensor* vOutOut,
    const aclTensor* gOutOut, const aclTensor* betaOutOut, const aclTensor* convCacheOutOut,
    uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief Second-stage aclnnFusedGdnConvQkvGate API that executes the computation asynchronously on `stream`.
 */
ACLNN_API aclnnStatus aclnnFusedGdnConvQkvGate(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_FUSED_GDN_CONV_QKV_GATE_H_