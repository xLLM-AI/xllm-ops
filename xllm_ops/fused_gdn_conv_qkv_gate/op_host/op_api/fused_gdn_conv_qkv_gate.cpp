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
 * \file fused_gdn_conv_qkv_gate.cpp
 * \brief L0 封装实现：OP_TYPE_REGISTER + ADD_TO_LAUNCHER_LIST_AICORE（输出由调用方传入；convCacheOut 为原地别名）
 */
#include "fused_gdn_conv_qkv_gate.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/common_types.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(FusedGdnConvQkvGate);

const aclTensor* FusedGdnConvQkvGate(
    const aclTensor* qkv, const aclTensor* convWeight, const aclTensor* convCache,
    const aclTensor* cuSeqlens, const aclTensor* convReadIndices, const aclTensor* convWriteIndices,
    const aclTensor* initialState, const aclTensor* a, const aclTensor* b,
    const aclTensor* aLog, const aclTensor* dtBias,
    int64_t keyDim, int64_t valueDim, bool computeGate, int64_t cacheColOffset,
    const aclTensor* qOut, const aclTensor* kOut, const aclTensor* vOut,
    const aclTensor* gOut, const aclTensor* betaOut, const aclTensor* convCacheOut,
    aclOpExecutor* executor)
{
    L0_DFX(FusedGdnConvQkvGate, qkv, convWeight, convCache, cuSeqlens, convReadIndices, convWriteIndices,
           initialState, a, b, aLog, dtBias, keyDim, valueDim, computeGate, cacheColOffset,
           qOut, kOut, vOut, gOut, betaOut, convCacheOut);

    (void)executor;
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        FusedGdnConvQkvGate,
        OP_INPUT(qkv, convWeight, convCache, cuSeqlens, convReadIndices, convWriteIndices, initialState,
                 a, b, aLog, dtBias),
        OP_OUTPUT(qOut, kOut, vOut, gOut, betaOut, convCacheOut),
        OP_ATTR(keyDim, valueDim, computeGate, cacheColOffset));
    if (ret != ACL_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "FusedGdnConvQkvGate ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return nullptr;
    }
    return qOut;
}
} // namespace l0op