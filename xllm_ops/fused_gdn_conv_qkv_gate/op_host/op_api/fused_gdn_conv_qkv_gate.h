/**
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_FUSED_GDN_CONV_QKV_GATE_H_
#define OP_API_INC_FUSED_GDN_CONV_QKV_GATE_H_

#include "opdev/op_executor.h"

namespace l0op {
const aclTensor* FusedGdnConvQkvGate(
    const aclTensor* qkv, const aclTensor* convWeight, const aclTensor* convCache,
    const aclTensor* cuSeqlens, const aclTensor* convReadIndices, const aclTensor* convWriteIndices,
    const aclTensor* initialState, const aclTensor* a, const aclTensor* b,
    const aclTensor* aLog, const aclTensor* dtBias,
    int64_t keyDim, int64_t valueDim, bool computeGate, int64_t cacheColOffset,
    const aclTensor* qOut, const aclTensor* kOut, const aclTensor* vOut,
    const aclTensor* gOut, const aclTensor* betaOut, const aclTensor* convCacheOut,
    aclOpExecutor* executor);
} // namespace l0op

#endif // OP_API_INC_FUSED_GDN_CONV_QKV_GATE_H_