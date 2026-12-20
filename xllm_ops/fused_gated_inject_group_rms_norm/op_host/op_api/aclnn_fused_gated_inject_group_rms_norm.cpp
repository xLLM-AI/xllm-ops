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
 * \file aclnn_fused_gated_inject_group_rms_norm.cpp
 * \brief 两段式 aclnn 接口实现：校验 -> 空 tensor 短路 -> Contiguous -> l0op -> ViewCopy；workspaceSize = 0
 */
#include "aclnn/aclnn_base.h"
#include "op_api_def.h"

#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_log.h"
#include "opdev/format_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "fused_gated_inject_group_rms_norm.h"
#include "aclnn_fused_gated_inject_group_rms_norm.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

namespace FusedGatedInjectGroupRmsNormACLNN {
constexpr size_t MAX_SUPPORT_DIMS_NUMS = 8;
constexpr size_t MIN_SUPPORT_DIMS_NUMS = 2;

struct FusedGatedInjectGroupRmsNormInputTensor {
    const aclTensor* residual;
    const aclTensor* output;
    const aclTensor* gate;
    const aclTensor* weight;
};

struct FusedGatedInjectGroupRmsNormOutputTensor {
    const aclTensor* normedOut;
    const aclTensor* residualOutOut;
};

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static bool CheckNotNull(const FusedGatedInjectGroupRmsNormInputTensor& inputTensor,
                         const FusedGatedInjectGroupRmsNormOutputTensor& outputTensor, uint64_t* workspaceSize,
                         aclOpExecutor** executor)
{
    OP_CHECK_NULL(inputTensor.residual, return false);
    OP_CHECK_NULL(inputTensor.output, return false);
    OP_CHECK_NULL(inputTensor.gate, return false);
    OP_CHECK_NULL(inputTensor.weight, return false);
    OP_CHECK_NULL(outputTensor.normedOut, return false);
    OP_CHECK_NULL(outputTensor.residualOutOut, return false);
    if (workspaceSize == nullptr || executor == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "workspaceSize or executor is nullptr.");
        return false;
    }
    return true;
}

static bool CheckDtypeValid(const FusedGatedInjectGroupRmsNormInputTensor& inputTensor,
                            const FusedGatedInjectGroupRmsNormOutputTensor& outputTensor)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.residual, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.output, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.gate, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.weight, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SAME(inputTensor.residual, inputTensor.output, return false);
    OP_CHECK_DTYPE_NOT_SAME(inputTensor.residual, inputTensor.gate, return false);
    OP_CHECK_DTYPE_NOT_SAME(inputTensor.residual, inputTensor.weight, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(outputTensor.normedOut, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(outputTensor.residualOutOut, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SAME(outputTensor.normedOut, inputTensor.residual, return false);
    OP_CHECK_DTYPE_NOT_SAME(outputTensor.residualOutOut, inputTensor.residual, return false);
    return true;
}

static bool CheckShape(const FusedGatedInjectGroupRmsNormInputTensor& inputTensor,
                       const FusedGatedInjectGroupRmsNormOutputTensor& outputTensor)
{
    const auto& resShape = inputTensor.residual->GetViewShape();
    const auto& outShape = inputTensor.output->GetViewShape();
    const auto& gateShape = inputTensor.gate->GetViewShape();
    const auto& wShape = inputTensor.weight->GetViewShape();
    const size_t rank = resShape.GetDimNum();
    OP_CHECK_MIN_DIM(inputTensor.residual, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(inputTensor.residual, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(inputTensor.output, outShape, return false);
    if (outShape.GetDimNum() != rank || gateShape.GetDimNum() != rank) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "rank of output/gate must equal rank of residual (%zu).", rank);
        return false;
    }
    if (wShape.GetDimNum() != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "weight must be 1-D, got rank %zu.", wShape.GetDimNum());
        return false;
    }
    for (size_t i = 0; i + 1 < rank; ++i) {
        if (resShape.GetDim(i) != outShape.GetDim(i) || resShape.GetDim(i) != gateShape.GetDim(i)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "leading dim[%zu] mismatch: residual=%ld output=%ld gate=%ld.", i,
                    resShape.GetDim(i), outShape.GetDim(i), gateShape.GetDim(i));
            return false;
        }
    }
    const int64_t width = resShape.GetDim(rank - 1);
    const int64_t streams = gateShape.GetDim(rank - 1);
    const int64_t group = outShape.GetDim(rank - 1);
    if (width <= 0 || streams <= 0 || group <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "width/num_streams/group_size must be > 0, got %ld/%ld/%ld.", width,
                streams, group);
        return false;
    }
    if (streams * group != width) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "residual.shape[-1](%ld) must equal gate.shape[-1](%ld)*output.shape[-1](%ld).",
                width, streams, group);
        return false;
    }
    if (wShape.GetDim(0) != width) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "weight.shape[0](%ld) must equal residual.shape[-1](%ld).",
                wShape.GetDim(0), width);
        return false;
    }
    OP_CHECK_SHAPE_NOT_EQUAL(outputTensor.normedOut, inputTensor.residual, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(outputTensor.residualOutOut, inputTensor.residual, return false);
    return true;
}

static bool CheckAttrValid(double epsilon)
{
    if (!(epsilon > 0.0) || (epsilon != epsilon) || (epsilon == 1.0 / 0.0) || (epsilon == -1.0 / 0.0)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "epsilon must be finite and > 0, got %g.", epsilon);
        return false;
    }
    return true;
}

static aclnnStatus CheckAndHandleEmptyTensor(const FusedGatedInjectGroupRmsNormInputTensor& inputTensor,
                                             uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (inputTensor.residual->Size() != 0) {
        return ACLNN_ERR_INNER;
    }
    // 空 tensor：不启动 kernel，workspace=0，executor 置空
    *workspaceSize = 0;
    *executor = nullptr;
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize(
    const aclTensor* residual, const aclTensor* output, const aclTensor* gate, const aclTensor* weight,
    double epsilon, bool addGammaOffset, const aclTensor* normedOut, const aclTensor* residualOutOut,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnFusedGatedInjectGroupRmsNorm, DFX_IN(residual, output, gate, weight, epsilon, addGammaOffset),
                   DFX_OUT(normedOut, residualOutOut));
    FusedGatedInjectGroupRmsNormInputTensor inputTensor{residual, output, gate, weight};
    FusedGatedInjectGroupRmsNormOutputTensor outputTensor{normedOut, residualOutOut};

    if (!CheckNotNull(inputTensor, outputTensor, workspaceSize, executor)) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (!CheckDtypeValid(inputTensor, outputTensor)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!CheckShape(inputTensor, outputTensor)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!CheckAttrValid(epsilon)) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    aclnnStatus emptyRet = CheckAndHandleEmptyTensor(inputTensor, workspaceSize, executor);
    if (emptyRet == ACLNN_SUCCESS) {
        return ACLNN_SUCCESS;
    }

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    const aclTensor* resContiguous = l0op::Contiguous(residual, uniqueExecutor.get());
    const aclTensor* outContiguous = l0op::Contiguous(output, uniqueExecutor.get());
    const aclTensor* gateContiguous = l0op::Contiguous(gate, uniqueExecutor.get());
    const aclTensor* wContiguous = l0op::Contiguous(weight, uniqueExecutor.get());
    CHECK_RET(resContiguous != nullptr && outContiguous != nullptr && gateContiguous != nullptr &&
                  wContiguous != nullptr,
              ACLNN_ERR_INNER_NULLPTR);

    auto outTensors = l0op::FusedGatedInjectGroupRmsNorm(resContiguous, outContiguous, gateContiguous, wContiguous,
                                                         epsilon, addGammaOffset, uniqueExecutor.get());
    const aclTensor* normedResult = outTensors[0];
    const aclTensor* residualOutResult = outTensors[1];
    CHECK_RET(normedResult != nullptr && residualOutResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyNormed = l0op::ViewCopy(normedResult, normedOut, uniqueExecutor.get());
    CHECK_RET(viewCopyNormed != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResidual = l0op::ViewCopy(residualOutResult, residualOutOut, uniqueExecutor.get());
    CHECK_RET(viewCopyResidual != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // R04: zero extra HBM workspace (kernel uses (void)workspace); was uniqueExecutor->GetWorkspaceSize()
    *workspaceSize = 0;
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFusedGatedInjectGroupRmsNorm(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                              aclrtStream stream)
{
    (void)workspace;
    (void)workspaceSize;
    if (executor == nullptr) {
        return ACLNN_SUCCESS;  // 空 tensor 快速路径
    }
    L2_DFX_PHASE_2(aclnnFusedGatedInjectGroupRmsNorm);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

}  // namespace FusedGatedInjectGroupRmsNormACLNN

#ifdef __cplusplus
}
#endif