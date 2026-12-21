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
 * \file fused_gdn_conv_qkv_gate.h
 * \brief Level-0 launch wrapper declaration for FusedGdnConvQkvGate.
 */
#ifndef OP_API_INC_LEVEL0_FUSED_GDN_CONV_QKV_GATE_H_
#define OP_API_INC_LEVEL0_FUSED_GDN_CONV_QKV_GATE_H_

#include "opdev/op_executor.h"

namespace l0op {

constexpr size_t FUSED_GDN_CONV_QKV_GATE_OUT_NUM = 6;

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
    aclOpExecutor *executor);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_FUSED_GDN_CONV_QKV_GATE_H_
