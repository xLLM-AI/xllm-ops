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
 * \file aclnn_fused_gdn_conv_qkv_gate.cpp
 * \brief ACLNN 两段式入口：参数校验（含 convCache / convCacheOutOut 同地址原地别名校验）-> 调 L0 封装 -> 返回 0 workspace。
 */
#include "aclnn_fused_gdn_conv_qkv_gate.h"
#include "fused_gdn_conv_qkv_gate.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"

using namespace op;
using namespace l0op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {
inline bool IsSupportedTmpDtype(DataType dt)
{
    return dt == DataType::DT_FLOAT16 || dt == DataType::DT_FLOAT || dt == DataType::DT_BF16;
}
} // namespace

aclnnStatus aclnnFusedGdnConvQkvGateGetWorkspaceSize(
    const aclTensor* qkv, const aclTensor* convWeight, const aclTensor* convCache,
    const aclTensor* cuSeqlens, const aclTensor* convReadIndices, const aclTensor* convWriteIndices,
    const aclTensor* initialState, const aclTensor* a, const aclTensor* b,
    const aclTensor* aLog, const aclTensor* dtBias,
    int64_t keyDim, int64_t valueDim, bool computeGate, int64_t cacheColOffset,
    const aclTensor* qOutOut, const aclTensor* kOutOut, const aclTensor* vOutOut,
    const aclTensor* gOutOut, const aclTensor* betaOutOut, const aclTensor* convCacheOutOut,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnFusedGdnConvQkvGate, DFX_IN(qkv, convWeight, convCache, cuSeqlens, convReadIndices,
        convWriteIndices, initialState, a, b, aLog, dtBias, keyDim, valueDim, computeGate, cacheColOffset),
        DFX_OUT(qOutOut, kOutOut, vOutOut, gOutOut, betaOutOut, convCacheOutOut));
    OP_CHECK_NULL(qkv, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(convWeight, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(convCache, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(cuSeqlens, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(convReadIndices, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(convWriteIndices, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(initialState, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(a, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(b, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(aLog, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(dtBias, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(qOutOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(kOutOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(vOutOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gOutOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(betaOutOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(convCacheOutOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(workspaceSize, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(executor, return ACLNN_ERR_PARAM_NULLPTR);

    if (!IsSupportedTmpDtype(qkv->GetDataType())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "qkv dtype must be FLOAT16/FLOAT32/BFLOAT16.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (keyDim <= 0 || valueDim <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "keyDim/valueDim must be positive.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (cacheColOffset < 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "cacheColOffset must be non-negative.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    // 原地别名强校验：convCache 与 convCacheOutOut 必须指向同一块存储（地址相同）。
    if (convCache->GetData() != convCacheOutOut->GetData()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "convCache and convCacheOutOut must be the same in-place tensor (same data pointer).");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 执行器（CANN 9.2 opdev 规范：CREATE_EXECUTOR → l0op 传 uniqueExecutor.get() → ReleaseTo(executor)）。
    auto uniqueExecutor = CREATE_EXECUTOR();
    if (uniqueExecutor.get() == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_CREATE_EXECUTOR, "create executor failed.");
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    // L0 发射：仅做原型/属性绑定；conv_cache_out 以输入 convCache 的底层地址作为原地输出传入 launcher。
    auto ret = FusedGdnConvQkvGate(qkv, convWeight, convCache, cuSeqlens, convReadIndices, convWriteIndices,
                                   initialState, a, b, aLog, dtBias, keyDim, valueDim, computeGate, cacheColOffset,
                                   qOutOut, kOutOut, vOutOut, gOutOut, betaOutOut, convCacheOutOut, uniqueExecutor.get());
    if (ret == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "FusedGdnConvQkvGate launch failed.");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();  // 实测取执行器 workspace（期望 0：零 HBM workspace）
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFusedGdnConvQkvGate(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                     aclrtStream stream)
{
    (void)workspace;
    (void)workspaceSize;
    L2_DFX_PHASE_2(aclnnFusedGdnConvQkvGate);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif