/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cmath>
#include <cstdint>
#include <limits>

#include "aclnn/aclnn_base.h"
#include "op_api_def.h"

#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "fused_gated_inject_group_rms_norm.h"
#include "aclnn_fused_gated_inject_group_rms_norm.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

namespace FusedGatedInjectGroupRmsNormACLNN {
constexpr int IDX_0 = 0;
constexpr int IDX_1 = 1;
constexpr size_t MIN_SUPPORT_RANK = 2;
constexpr size_t MAX_SUPPORT_RANK = 8;

struct FusedGatedInjectGroupRmsNormInputTensor {
    const aclTensor* residual;
    const aclTensor* output;
    const aclTensor* gate;
    const aclTensor* weight;
};

struct FusedGatedInjectGroupRmsNormOutputTensor {
    aclTensor* normedOut;
    aclTensor* residualOutOut;
};

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static bool CheckNotNull(
    FusedGatedInjectGroupRmsNormInputTensor& inputTensor, FusedGatedInjectGroupRmsNormOutputTensor& outputTensor)
{
    OP_CHECK_NULL(inputTensor.residual, return false);
    OP_CHECK_NULL(inputTensor.output, return false);
    OP_CHECK_NULL(inputTensor.gate, return false);
    OP_CHECK_NULL(inputTensor.weight, return false);
    OP_CHECK_NULL(outputTensor.normedOut, return false);
    OP_CHECK_NULL(outputTensor.residualOutOut, return false);
    return true;
}

static bool CheckDtypeValid(
    FusedGatedInjectGroupRmsNormInputTensor& inputTensor, FusedGatedInjectGroupRmsNormOutputTensor& outputTensor)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.residual, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.output, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.gate, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.weight, DTYPE_SUPPORT_LIST, return false);

    OP_CHECK_DTYPE_NOT_SAME(inputTensor.output, inputTensor.residual, return false);
    OP_CHECK_DTYPE_NOT_SAME(inputTensor.gate, inputTensor.residual, return false);
    OP_CHECK_DTYPE_NOT_SAME(inputTensor.weight, inputTensor.residual, return false);

    OP_CHECK_DTYPE_NOT_SUPPORT(outputTensor.normedOut, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(outputTensor.residualOutOut, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SAME(outputTensor.normedOut, inputTensor.residual, return false);
    OP_CHECK_DTYPE_NOT_SAME(outputTensor.residualOutOut, inputTensor.residual, return false);
    return true;
}

static bool SameShape(const aclTensor* lhs, const aclTensor* rhs)
{
    const auto& lhsShape = lhs->GetViewShape();
    const auto& rhsShape = rhs->GetViewShape();
    if (lhsShape.GetDimNum() != rhsShape.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < lhsShape.GetDimNum(); ++i) {
        if (lhsShape.GetDim(i) != rhsShape.GetDim(i)) {
            return false;
        }
    }
    return true;
}

static bool CheckShapeValid(
    FusedGatedInjectGroupRmsNormInputTensor& inputTensor, FusedGatedInjectGroupRmsNormOutputTensor& outputTensor)
{
    const auto& residualShape = inputTensor.residual->GetViewShape();
    const size_t rank = residualShape.GetDimNum();
    if (rank < MIN_SUPPORT_RANK || rank > MAX_SUPPORT_RANK) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "residual rank %zu is out of range [2, 8].", rank);
        return false;
    }

    const auto& outputShape = inputTensor.output->GetViewShape();
    if (outputShape.GetDimNum() != rank) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "output rank %zu does not match residual rank %zu.", outputShape.GetDimNum(),
            rank);
        return false;
    }
    for (size_t i = 0; i + 1 < rank; ++i) {
        if (outputShape.GetDim(i) != residualShape.GetDim(i)) {
            OP_LOGE(
                ACLNN_ERR_PARAM_INVALID, "output leading dim %zu is %ld, expect %ld.", i, outputShape.GetDim(i),
                residualShape.GetDim(i));
            return false;
        }
    }
    const int64_t groupSize = outputShape.GetDim(rank - 1);
    if (groupSize <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "group_size must be positive, got %ld.", groupSize);
        return false;
    }

    const auto& gateShape = inputTensor.gate->GetViewShape();
    if (gateShape.GetDimNum() != rank) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "gate rank %zu does not match residual rank %zu.", gateShape.GetDimNum(), rank);
        return false;
    }
    for (size_t i = 0; i + 1 < rank; ++i) {
        if (gateShape.GetDim(i) != residualShape.GetDim(i)) {
            OP_LOGE(
                ACLNN_ERR_PARAM_INVALID, "gate leading dim %zu is %ld, expect %ld.", i, gateShape.GetDim(i),
                residualShape.GetDim(i));
            return false;
        }
    }
    const int64_t numStreams = gateShape.GetDim(rank - 1);
    if (numStreams <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "num_streams must be positive, got %ld.", numStreams);
        return false;
    }

    const auto& weightShape = inputTensor.weight->GetViewShape();
    const int64_t width = residualShape.GetDim(rank - 1);
    if (width <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "width must be positive, got %ld.", width);
        return false;
    }
    if (weightShape.GetDimNum() != 1) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "weight rank %zu does not match the expected rank 1.", weightShape.GetDimNum());
        return false;
    }
    if (weightShape.GetDim(0) != width) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "weight length %ld does not match width %ld.", weightShape.GetDim(0), width);
        return false;
    }
    const bool widthMatches =
        numStreams <= std::numeric_limits<int64_t>::max() / groupSize && width == numStreams * groupSize;
    if (!widthMatches) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "width %ld does not equal num_streams * group_size, num_streams=%ld group_size=%ld.", width, numStreams,
            groupSize);
        return false;
    }

    if (!SameShape(outputTensor.normedOut, inputTensor.residual)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "normed shape must be the same as residual shape.");
        return false;
    }
    if (!SameShape(outputTensor.residualOutOut, inputTensor.residual)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "residual_out shape must be the same as residual shape.");
        return false;
    }
    return true;
}

static bool CheckAttrsValid(double epsilon)
{
    if (!std::isfinite(epsilon) || epsilon <= 0.0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "epsilon must be finite and greater than 0, got %f.", epsilon);
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(
    FusedGatedInjectGroupRmsNormInputTensor& inputTensor, FusedGatedInjectGroupRmsNormOutputTensor& outputTensor,
    double epsilon)
{
    // 1. Check required input and output pointers.
    CHECK_RET(CheckNotNull(inputTensor, outputTensor), ACLNN_ERR_PARAM_NULLPTR);

    // 2. Validate input and output data types.
    CHECK_RET(CheckDtypeValid(inputTensor, outputTensor), ACLNN_ERR_PARAM_INVALID);

    // 3. Validate input and output shapes.
    CHECK_RET(CheckShapeValid(inputTensor, outputTensor), ACLNN_ERR_PARAM_INVALID);

    // 4. Validate attributes.
    CHECK_RET(CheckAttrsValid(epsilon), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

aclnnStatus ComputeFusedGatedInjectGroupRmsNorm(
    FusedGatedInjectGroupRmsNormInputTensor& inputTensor, FusedGatedInjectGroupRmsNormOutputTensor& outputTensor,
    double epsilon, bool addGammaOffset, aclOpExecutor* executor)
{
    // Contiguous outputs are written by the kernel directly: this keeps the
    // device-side traffic at one read + two writes per element (no ViewCopy).
    const bool directWrite =
        IsContiguous(outputTensor.normedOut) && IsContiguous(outputTensor.residualOutOut);
    auto outs = l0op::FusedGatedInjectGroupRmsNorm(
        inputTensor.residual, inputTensor.output, inputTensor.gate, inputTensor.weight, epsilon, addGammaOffset,
        directWrite ? outputTensor.normedOut : nullptr,
        directWrite ? outputTensor.residualOutOut : nullptr, executor);
    aclTensor* normedComputeOut = std::get<IDX_0>(outs);
    aclTensor* residualOutComputeOut = std::get<IDX_1>(outs);
    CHECK_RET(normedComputeOut != nullptr && residualOutComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    if (directWrite) {
        return ACLNN_SUCCESS;
    }

    auto viewCopyNormedResult = l0op::ViewCopy(normedComputeOut, outputTensor.normedOut, executor);
    CHECK_RET(viewCopyNormedResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResidualOutResult = l0op::ViewCopy(residualOutComputeOut, outputTensor.residualOutOut, executor);
    CHECK_RET(viewCopyResidualOutResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}
} // namespace FusedGatedInjectGroupRmsNormACLNN

aclnnStatus aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize(
    const aclTensor* residual, const aclTensor* output, const aclTensor* gate, const aclTensor* weight,
    double epsilon, bool addGammaOffset, aclTensor* normedOut, aclTensor* residualOutOut, uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    OP_LOGD("Enter aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize.");
    L2_DFX_PHASE_1(aclnnFusedGatedInjectGroupRmsNorm, DFX_IN(residual, output, gate, weight, epsilon, addGammaOffset),
        DFX_OUT(normedOut, residualOutOut));

    CHECK_RET(workspaceSize != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(executor != nullptr, ACLNN_ERR_PARAM_NULLPTR);

    // Create the operator executor.
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // Validate parameters.
    FusedGatedInjectGroupRmsNormACLNN::FusedGatedInjectGroupRmsNormInputTensor inputTensorOri = {
        residual, output, gate, weight};
    FusedGatedInjectGroupRmsNormACLNN::FusedGatedInjectGroupRmsNormOutputTensor outputTensor = {
        normedOut, residualOutOut};
    auto ret = FusedGatedInjectGroupRmsNormACLNN::CheckParams(inputTensorOri, outputTensor, epsilon);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // Support empty tensors without launching the AI Core kernel.
    if (residual->IsEmpty()) {
        OP_LOGW("Got empty residual tensor in aclnnFusedGatedInjectGroupRmsNorm!");
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // Convert inputs to contiguous tensors.
    auto residualCont = l0op::Contiguous(residual, uniqueExecutor.get());
    auto outputCont = l0op::Contiguous(output, uniqueExecutor.get());
    auto gateCont = l0op::Contiguous(gate, uniqueExecutor.get());
    auto weightCont = l0op::Contiguous(weight, uniqueExecutor.get());
    CHECK_RET(residualCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(outputCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(gateCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(weightCont != nullptr, ACLNN_ERR_INNER_NULLPTR);

    FusedGatedInjectGroupRmsNormACLNN::FusedGatedInjectGroupRmsNormInputTensor inputTensor = {
        residualCont, outputCont, gateCont, weightCont};

    ret = FusedGatedInjectGroupRmsNormACLNN::ComputeFusedGatedInjectGroupRmsNorm(
        inputTensor, outputTensor, epsilon, addGammaOffset, uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // Obtain the workspace size required for computation.
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    OP_LOGD("Finish aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize.");
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFusedGatedInjectGroupRmsNorm(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFusedGatedInjectGroupRmsNorm);
    // Execute the operator through the framework executor.
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
