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
 * \file aclnn_fused_gdn_conv_qkv_gate.h
 * \brief ACLNN L2 API declaration - FusedGdnConvQkvGate.
 */
#ifndef ACLNN_FUSED_GDN_CONV_QKV_GATE_H_
#define ACLNN_FUSED_GDN_CONV_QKV_GATE_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Get the workspace size for aclnnFusedGdnConvQkvGate.
 *
 * convCache and convCacheOutOut are in-place aliases: the caller must pass the
 * same underlying cache tensor storage for both arguments.
 */
ACLNN_API aclnnStatus aclnnFusedGdnConvQkvGateGetWorkspaceSize(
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
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/**
 * @brief Execute FusedGdnConvQkvGate on the given stream.
 */
ACLNN_API aclnnStatus aclnnFusedGdnConvQkvGate(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_FUSED_GDN_CONV_QKV_GATE_H_
