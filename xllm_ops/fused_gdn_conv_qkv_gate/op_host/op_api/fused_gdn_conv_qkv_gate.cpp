/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

/*!
 * \file fused_gdn_conv_qkv_gate.cpp
 * \brief Level-0 launch wrapper for FusedGdnConvQkvGate.
 */
#include "fused_gdn_conv_qkv_gate.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(FusedGdnConvQkvGate);

bool FusedGdnConvQkvGate(
    const aclTensor *qkv,
    const aclTensor *convWeight,
    const aclTensor *convCache,
    const aclTensor *cuSeqlens,
    const aclTensor *convReadIndices,
    const aclTensor *convWriteIndices,
    const aclTensor *initialState,
    const aclTensor *a,
    const aclTensor *b,
    const aclTensor *aLog,
    const aclTensor *dtBias,
    int64_t keyDim,
    int64_t valueDim,
    bool computeGate,
    int64_t cacheColOffset,
    const aclTensor *qOutOut,
    const aclTensor *kOutOut,
    const aclTensor *vOutOut,
    const aclTensor *gOutOut,
    const aclTensor *betaOutOut,
    const aclTensor *convCacheOutOut,
    aclOpExecutor *executor)
{
    L0_DFX(FusedGdnConvQkvGate, qkv, convWeight, convCache, cuSeqlens, convReadIndices, convWriteIndices, initialState,
           a, b, aLog, dtBias, keyDim, valueDim, computeGate, cacheColOffset, qOutOut, kOutOut, vOutOut, gOutOut,
           betaOutOut, convCacheOutOut);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        FusedGdnConvQkvGate,
        OP_INPUT(qkv, convWeight, convCache, cuSeqlens, convReadIndices, convWriteIndices, initialState, a, b, aLog,
                 dtBias),
        OP_OUTPUT(const_cast<aclTensor *>(qOutOut), const_cast<aclTensor *>(kOutOut),
                  const_cast<aclTensor *>(vOutOut), const_cast<aclTensor *>(gOutOut),
                  const_cast<aclTensor *>(betaOutOut), const_cast<aclTensor *>(convCacheOutOut)),
        OP_ATTR(keyDim, valueDim, computeGate, cacheColOffset));
    if (ret != ACL_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "FusedGdnConvQkvGate ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return false;
    }
    return true;
}

} // namespace l0op
