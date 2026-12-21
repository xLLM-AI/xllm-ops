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
 * \file aclnn_fused_gdn_conv_qkv_gate.cpp
 * \brief ACLNN L2 API implementation for FusedGdnConvQkvGate.
 */
#include "aclnn_fused_gdn_conv_qkv_gate.h"

#include <initializer_list>

#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"

#include "fused_gdn_conv_qkv_gate.h"

using namespace op;

namespace {

constexpr int64_t KERNEL_SIZE_MAX = 8;

struct FusedGdnConvQkvGateParams {
    const aclTensor *qkv;
    const aclTensor *convWeight;
    const aclTensor *convCache;
    const aclTensor *cuSeqlens;
    const aclTensor *convReadIndices;
    const aclTensor *convWriteIndices;
    const aclTensor *initialState;
    const aclTensor *a;
    const aclTensor *b;
    const aclTensor *aLog;
    const aclTensor *dtBias;
    int64_t keyDim;
    int64_t valueDim;
    bool computeGate;
    int64_t cacheColOffset;
    const aclTensor *qOutOut;
    const aclTensor *kOutOut;
    const aclTensor *vOutOut;
    const aclTensor *gOutOut;
    const aclTensor *betaOutOut;
    const aclTensor *convCacheOutOut;
    int64_t numTokens = 0;
    int64_t numSeqs = 0;
    int64_t convDim = 0;
    int64_t kernelSize = 0;
    int64_t numCacheSlots = 0;
    int64_t cacheHist = 0;
    int64_t cacheStride = 0;
    int64_t numValueHeads = 0;
};

inline bool IsFloatDtype(DataType dtype)
{
    return dtype == DataType::DT_BF16 || dtype == DataType::DT_FLOAT16 || dtype == DataType::DT_FLOAT;
}

inline aclnnStatus CheckTensorContiguous(const aclTensor *tensor, const char *name)
{
    CHECK_COND(tensor != nullptr, ACLNN_ERR_PARAM_NULLPTR, "FusedGdnConvQkvGate: %s must not be null.", name);
    CHECK_COND(IsContiguous(tensor), ACLNN_ERR_PARAM_INVALID, "FusedGdnConvQkvGate: %s must be contiguous ND.", name);
    return ACLNN_SUCCESS;
}

inline aclnnStatus CheckRank(const aclTensor *tensor, size_t expectedRank, const char *name)
{
    CHECK_COND(tensor->GetViewShape().GetDimNum() == expectedRank, ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: %s rank must be %zu, got %zu.", name, expectedRank,
               tensor->GetViewShape().GetDimNum());
    return ACLNN_SUCCESS;
}

inline bool CheckDimsEqual(const Shape &shape, std::initializer_list<int64_t> expected)
{
    if (shape.GetDimNum() != expected.size()) {
        return false;
    }
    size_t index = 0;
    for (int64_t dim : expected) {
        if (shape.GetDim(index) != dim) {
            return false;
        }
        ++index;
    }
    return true;
}

aclnnStatus CheckDtypes(const FusedGdnConvQkvGateParams &p)
{
    CHECK_COND(IsFloatDtype(p.qkv->GetDataType()), ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: qkv dtype must be BF16/FP16/FP32.");
    const DataType dtype = p.qkv->GetDataType();
    const aclTensor *sameDtypeIn[] = {p.convWeight, p.convCache, p.a, p.b};
    for (const aclTensor *tensor : sameDtypeIn) {
        CHECK_COND(tensor->GetDataType() == dtype, ACLNN_ERR_PARAM_INVALID,
                   "FusedGdnConvQkvGate: convWeight/convCache/a/b dtype must equal qkv dtype.");
    }
    CHECK_COND(p.cuSeqlens->GetDataType() == DataType::DT_INT32, ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: cuSeqlens must be INT32.");
    CHECK_COND(p.convReadIndices->GetDataType() == DataType::DT_INT32, ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: convReadIndices must be INT32.");
    CHECK_COND(p.convWriteIndices->GetDataType() == DataType::DT_INT32, ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: convWriteIndices must be INT32.");
    CHECK_COND(p.initialState->GetDataType() == DataType::DT_BOOL, ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: initialState must be BOOL.");
    CHECK_COND(p.aLog->GetDataType() == DataType::DT_FLOAT, ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: aLog must be FLOAT32.");
    CHECK_COND(p.dtBias->GetDataType() == DataType::DT_FLOAT, ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: dtBias must be FLOAT32.");

    const aclTensor *outputs[] = {p.qOutOut, p.kOutOut, p.vOutOut, p.gOutOut, p.betaOutOut, p.convCacheOutOut};
    for (const aclTensor *out : outputs) {
        CHECK_COND(out->GetDataType() == dtype, ACLNN_ERR_PARAM_INVALID,
                   "FusedGdnConvQkvGate: output dtype must equal qkv dtype.");
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckParams(FusedGdnConvQkvGateParams &p)
{
    const aclTensor *allIn[] = {p.qkv,        p.convWeight,      p.convCache, p.cuSeqlens,
                                p.convReadIndices, p.convWriteIndices, p.initialState, p.a,
                                p.b,          p.aLog,             p.dtBias};
    const char *inNames[] = {"qkv",        "convWeight",      "convCache", "cuSeqlens", "convReadIndices",
                             "convWriteIndices", "initialState", "a",         "b",         "aLog",
                             "dtBias"};
    for (size_t i = 0; i < sizeof(allIn) / sizeof(allIn[0]); ++i) {
        const aclnnStatus ret = CheckTensorContiguous(allIn[i], inNames[i]);
        if (ret != ACLNN_SUCCESS) {
            return ret;
        }
    }
    const aclTensor *allOut[] = {p.qOutOut, p.kOutOut, p.vOutOut, p.gOutOut, p.betaOutOut, p.convCacheOutOut};
    const char *outNames[] = {"qOutOut", "kOutOut", "vOutOut", "gOutOut", "betaOutOut", "convCacheOutOut"};
    for (size_t i = 0; i < sizeof(allOut) / sizeof(allOut[0]); ++i) {
        const aclnnStatus ret = CheckTensorContiguous(allOut[i], outNames[i]);
        if (ret != ACLNN_SUCCESS) {
            return ret;
        }
    }

    aclnnStatus status = CheckRank(p.qkv, 2, "qkv");
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    status = CheckRank(p.convWeight, 2, "convWeight");
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    status = CheckRank(p.convCache, 3, "convCache");
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    status = CheckRank(p.cuSeqlens, 1, "cuSeqlens");
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    status = CheckRank(p.convReadIndices, 1, "convReadIndices");
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    status = CheckRank(p.convWriteIndices, 1, "convWriteIndices");
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    status = CheckRank(p.initialState, 1, "initialState");
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    status = CheckRank(p.a, 2, "a");
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    status = CheckRank(p.b, 2, "b");
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    status = CheckRank(p.aLog, 1, "aLog");
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    status = CheckRank(p.dtBias, 1, "dtBias");
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    status = CheckRank(p.qOutOut, 2, "qOutOut");
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    status = CheckRank(p.kOutOut, 2, "kOutOut");
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    status = CheckRank(p.vOutOut, 2, "vOutOut");
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    status = CheckRank(p.gOutOut, 2, "gOutOut");
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    status = CheckRank(p.betaOutOut, 2, "betaOutOut");
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    status = CheckRank(p.convCacheOutOut, 3, "convCacheOutOut");
    if (status != ACLNN_SUCCESS) {
        return status;
    }

    status = CheckDtypes(p);
    if (status != ACLNN_SUCCESS) {
        return status;
    }

    CHECK_COND(p.keyDim > 0, ACLNN_ERR_PARAM_INVALID, "FusedGdnConvQkvGate: keyDim must be positive.");
    CHECK_COND(p.valueDim > 0, ACLNN_ERR_PARAM_INVALID, "FusedGdnConvQkvGate: valueDim must be positive.");
    CHECK_COND(p.cacheColOffset >= 0, ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: cacheColOffset must be non-negative.");

    const Shape &qkvShape = p.qkv->GetViewShape();
    const Shape &weightShape = p.convWeight->GetViewShape();
    const Shape &cacheShape = p.convCache->GetViewShape();
    const Shape &cuShape = p.cuSeqlens->GetViewShape();
    const Shape &readShape = p.convReadIndices->GetViewShape();
    const Shape &writeShape = p.convWriteIndices->GetViewShape();
    const Shape &initShape = p.initialState->GetViewShape();
    const Shape &aShape = p.a->GetViewShape();
    const Shape &bShape = p.b->GetViewShape();
    const Shape &aLogShape = p.aLog->GetViewShape();
    const Shape &dtBiasShape = p.dtBias->GetViewShape();

    p.numTokens = qkvShape.GetDim(0);
    p.convDim = qkvShape.GetDim(1);
    p.kernelSize = weightShape.GetDim(0);
    p.numCacheSlots = cacheShape.GetDim(0);
    p.cacheHist = cacheShape.GetDim(1);
    p.cacheStride = cacheShape.GetDim(2);
    p.numSeqs = cuShape.GetDim(0) - 1;
    p.numValueHeads = aShape.GetDim(1);

    CHECK_COND(p.numTokens >= 0, ACLNN_ERR_PARAM_INVALID, "FusedGdnConvQkvGate: numTokens must be non-negative.");
    CHECK_COND(p.numSeqs >= 0, ACLNN_ERR_PARAM_INVALID, "FusedGdnConvQkvGate: numSeqs must be non-negative.");
    CHECK_COND(p.convDim == 2 * p.keyDim + p.valueDim, ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: conv_dim(%ld) != 2*keyDim(%ld)+valueDim(%ld).", p.convDim, p.keyDim, p.valueDim);
    CHECK_COND(weightShape.GetDim(1) == p.convDim && p.kernelSize >= 1 && p.kernelSize <= KERNEL_SIZE_MAX,
               ACLNN_ERR_PARAM_INVALID, "FusedGdnConvQkvGate: convWeight shape/kernel_size invalid.");
    CHECK_COND(p.cacheHist >= p.kernelSize - 1, ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: cache_hist(%ld) < kernel_size-1(%ld).", p.cacheHist, p.kernelSize - 1);
    CHECK_COND(p.cacheColOffset + p.convDim <= p.cacheStride, ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: cache_col_offset+conv_dim > cache_stride.");
    CHECK_COND(readShape.GetDim(0) == p.numSeqs && writeShape.GetDim(0) == p.numSeqs &&
                   initShape.GetDim(0) == p.numSeqs,
               ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: convReadIndices/convWriteIndices/initialState length must equal numSeqs.");
    CHECK_COND(p.numValueHeads >= 0, ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: numValueHeads must be non-negative.");
    CHECK_COND(aShape.GetDim(0) == p.numTokens, ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: a dim0 must equal numTokens.");
    CHECK_COND(bShape.GetDim(0) == p.numTokens && bShape.GetDim(1) == p.numValueHeads, ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: b shape must equal a shape.");
    CHECK_COND(aLogShape.GetDim(0) == p.numValueHeads && dtBiasShape.GetDim(0) == p.numValueHeads,
               ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: aLog/dtBias length must equal numValueHeads.");

    CHECK_COND(CheckDimsEqual(p.qOutOut->GetViewShape(), {p.numTokens, p.keyDim}), ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: qOut shape mismatch.");
    CHECK_COND(CheckDimsEqual(p.kOutOut->GetViewShape(), {p.numTokens, p.keyDim}), ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: kOut shape mismatch.");
    CHECK_COND(CheckDimsEqual(p.vOutOut->GetViewShape(), {p.numTokens, p.valueDim}), ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: vOut shape mismatch.");
    CHECK_COND(CheckDimsEqual(p.gOutOut->GetViewShape(), {p.numTokens, p.numValueHeads}), ACLNN_ERR_PARAM_INVALID,
               "FusedGdnConvQkvGate: gOut shape mismatch.");
    CHECK_COND(CheckDimsEqual(p.betaOutOut->GetViewShape(), {p.numTokens, p.numValueHeads}),
               ACLNN_ERR_PARAM_INVALID, "FusedGdnConvQkvGate: betaOut shape mismatch.");
    CHECK_COND(CheckDimsEqual(p.convCacheOutOut->GetViewShape(), {p.numCacheSlots, p.cacheHist, p.cacheStride}),
               ACLNN_ERR_PARAM_INVALID, "FusedGdnConvQkvGate: convCacheOut shape mismatch.");

    return ACLNN_SUCCESS;
}

} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnFusedGdnConvQkvGateGetWorkspaceSize(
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
    aclOpExecutor **executor)
{
    CHECK_COND(workspaceSize != nullptr, ACLNN_ERR_PARAM_NULLPTR,
               "FusedGdnConvQkvGate: workspaceSize must not be null.");
    CHECK_COND(executor != nullptr, ACLNN_ERR_PARAM_NULLPTR, "FusedGdnConvQkvGate: executor must not be null.");

    L2_DFX_PHASE_1(aclnnFusedGdnConvQkvGate,
                   DFX_IN(qkv, convWeight, convCache, cuSeqlens, convReadIndices, convWriteIndices, initialState, a,
                          b, aLog, dtBias, keyDim, valueDim, computeGate, cacheColOffset),
                   DFX_OUT(qOutOut, kOutOut, vOutOut, gOutOut, betaOutOut, convCacheOutOut));

    FusedGdnConvQkvGateParams params{qkv,          convWeight,      convCache, cuSeqlens, convReadIndices,
                                     convWriteIndices, initialState, a,         b,         aLog,
                                     dtBias,        keyDim,          valueDim,  computeGate, cacheColOffset,
                                     qOutOut,       kOutOut,         vOutOut,   gOutOut,   betaOutOut,
                                     convCacheOutOut};

    aclnnStatus status = CheckParams(params);
    if (status != ACLNN_SUCCESS) {
        return status;
    }

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // Empty tensor fast path: safe return without launching the kernel.
    if (params.numTokens == 0 || params.numSeqs == 0) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    const bool ok = l0op::FusedGdnConvQkvGate(
        params.qkv, params.convWeight, params.convCache, params.cuSeqlens, params.convReadIndices,
        params.convWriteIndices, params.initialState, params.a, params.b, params.aLog, params.dtBias, params.keyDim,
        params.valueDim, params.computeGate, params.cacheColOffset, params.qOutOut, params.kOutOut, params.vOutOut,
        params.gOutOut, params.betaOutOut, params.convCacheOutOut, uniqueExecutor.get());
    CHECK_RET(ok, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFusedGdnConvQkvGate(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                     aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFusedGdnConvQkvGate);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
