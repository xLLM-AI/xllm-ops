/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <vector>
#include "common/utils/op_mc2.h"
#include "common/utils/op_mc2_def.h"
#include "opdev/op_log.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_executor.h"
#include "opdev/platform.h"
#include "op_host/util/op_const_def.h"
#include "aclnn/aclnn_base.h"
#include "common/op_host/op_api/mc2_3rd_matmul_util.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnnInner_mega_moe.h"

using namespace Ops::Transformer;
using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static void CreateEmptyTensor(aclDataType dataType, const aclTensorList*& ioList, aclTensorList*& outList,
                              aclOpExecutor* executor)
{
    if (ioList == nullptr) {
        std::vector<aclTensor*> emptyTensors;
        aclTensor* emptyTensor = executor->AllocTensor({0}, static_cast<op::DataType>(dataType));
        emptyTensors.emplace_back(emptyTensor);
        outList = executor->AllocTensorList(emptyTensors.data(), emptyTensors.size());
        ioList = outList;
    }
}

static void CreateEmptyTensorWithFormat(aclDataType dataType, ge::Format format, const aclTensorList*& ioList,
                                        aclTensorList*& outList, aclOpExecutor* executor)
{
    if (ioList == nullptr) {
        std::vector<aclTensor*> emptyTensors;
        aclTensor* emptyTensor = executor->AllocTensor({0}, static_cast<op::DataType>(dataType));
        emptyTensor->SetStorageFormat(format);
        emptyTensor->SetViewFormat(format);
        emptyTensors.emplace_back(emptyTensor);
        outList = executor->AllocTensorList(emptyTensors.data(), emptyTensors.size());
        ioList = outList;
    }
}

static void PrepareOptionalBiasAndScales(const aclTensorList*& bias1, const aclTensorList*& bias2,
                                         const aclTensorList*& sharedBias1, const aclTensorList*& sharedBias2,
                                         const aclTensorList*& weightScales1, const aclTensorList*& weightScales2,
                                         const aclTensorList*& sharedWeightScales1,
                                         const aclTensorList*& sharedWeightScales2, aclOpExecutor* executor)
{
    aclTensorList* tmpBiasList = nullptr;
    aclTensorList* tmpScaleList = nullptr;
    aclTensorList* tmpSharedBiasList = nullptr;
    aclTensorList* tmpSharedScaleList = nullptr;
    CreateEmptyTensor(ACL_FLOAT, bias1, tmpBiasList, executor);
    CreateEmptyTensor(ACL_FLOAT, bias2, tmpBiasList, executor);
    CreateEmptyTensor(ACL_FLOAT, sharedBias1, tmpSharedBiasList, executor);
    CreateEmptyTensor(ACL_FLOAT, sharedBias2, tmpSharedBiasList, executor);

    // Weight scales use E8M0 on arch35 and UINT64 on arch22.
    const bool isArch22 = GetCurrentPlatformInfo().GetCurNpuArch() == Ops::Base::DAV_2201;
    const aclDataType weightScalesDtype = isArch22 ? ACL_UINT64 : ACL_FLOAT8_E8M0;
    CreateEmptyTensor(weightScalesDtype, weightScales1, tmpScaleList, executor);
    CreateEmptyTensor(weightScalesDtype, weightScales2, tmpScaleList, executor);
    CreateEmptyTensor(weightScalesDtype, sharedWeightScales1, tmpSharedScaleList, executor);
    CreateEmptyTensor(weightScalesDtype, sharedWeightScales2, tmpSharedScaleList, executor);
}

static void PrepareOptionalSharedWeights(const aclTensorList* weight1, const aclTensorList* weight2,
                                         const aclTensorList*& sharedWeight1, const aclTensorList*& sharedWeight2,
                                         aclOpExecutor* executor)
{
    // Placeholder shared weights match the corresponding MoE weight dtype and format.
    const bool hasWeight1 = weight1 != nullptr && weight1->Size() > 0;
    const bool hasWeight2 = weight2 != nullptr && weight2->Size() > 0;
    const aclDataType weight1Dtype =
        hasWeight1 ? static_cast<aclDataType>((*weight1)[0]->GetDataType()) : ACL_FLOAT8_E4M3FN;
    const aclDataType weight2Dtype =
        hasWeight2 ? static_cast<aclDataType>((*weight2)[0]->GetDataType()) : ACL_FLOAT8_E4M3FN;
    const ge::Format weight1Format =
        hasWeight1 ? static_cast<ge::Format>((*weight1)[0]->GetViewFormat()) : ge::FORMAT_ND;
    const ge::Format weight2Format =
        hasWeight2 ? static_cast<ge::Format>((*weight2)[0]->GetViewFormat()) : ge::FORMAT_ND;
    aclTensorList* tmpSharedWeightList = nullptr;
    CreateEmptyTensorWithFormat(weight1Dtype, weight1Format, sharedWeight1, tmpSharedWeightList, executor);
    CreateEmptyTensorWithFormat(weight2Dtype, weight2Format, sharedWeight2, tmpSharedWeightList, executor);
}

// Activation parameter validation (count, finiteness, non-zero scale, etc.) is performed on the
// host/tiling side (see mega_moe_tiling_arch22.cpp::CheckActivationParamsAttr and the arch35 tiling
// checks), which every aclnn path goes through. It is intentionally not duplicated here.

aclnnStatus aclnnMegaMoeGetWorkspaceSize(
    const aclTensor* context, const aclTensor* x, const aclTensor* topkIds, const aclTensor* topkWeights,
    const aclTensorList* weight1, const aclTensorList* weight2, const aclTensorList* weightScales1Optional,
    const aclTensorList* weightScales2Optional, const aclTensorList* bias1Optional, const aclTensorList* bias2Optional,
    const aclTensor* xActiveMaskOptional, const aclTensor* scalesOptional, const aclTensorList* sharedWeight1Optional,
    const aclTensorList* sharedWeight2Optional, const aclTensorList* sharedWeightScales1Optional,
    const aclTensorList* sharedWeightScales2Optional, const aclTensorList* sharedBias1Optional,
    const aclTensorList* sharedBias2Optional, const aclTensor* maskBufferOptional, int64_t moeExpertNum,
    int64_t epWorldSize, int64_t cclBufferSize, int64_t maxRecvTokenNum, int64_t dispatchQuantMode,
    int64_t dispatchQuantOutDtype, int64_t sharedExpertQuantOutDtype, int64_t combineQuantMode, const char* commAlg,
    int64_t numMaxTokensPerRank, const char* activation, const aclFloatArray* activationParams, int64_t topoType,
    int64_t rankNumPerServer, int64_t topkWeightsType, int64_t combineCommMode, aclTensor* yOut,
    aclTensor* expertTokenNumsOut, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_LOGD("aclnn_mega_moe WorkspaceSize start");

    OP_CHECK_NULL(context, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(topkIds, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(topkWeights, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(weight1, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(weight2, return ACLNN_ERR_PARAM_NULLPTR);
    CHECK_COND(activation != nullptr, ACLNN_ERR_PARAM_NULLPTR, "activation must not be nullptr.");
    OP_CHECK_NULL(activationParams, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(yOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(expertTokenNumsOut, return ACLNN_ERR_PARAM_NULLPTR);

    CHECK_COND(moeExpertNum > 0, ACLNN_ERR_PARAM_INVALID, "moeExpertNum must be > 0, got %ld.", moeExpertNum);
    CHECK_COND(epWorldSize > 0, ACLNN_ERR_PARAM_INVALID, "epWorldSize must be > 0, got %ld.", epWorldSize);
    CHECK_COND(maxRecvTokenNum >= 0, ACLNN_ERR_PARAM_INVALID, "maxRecvTokenNum must be >= 0, got %ld.",
               maxRecvTokenNum);

    // 确保 executor 已创建，以便调用 CreateEmptyTensor
    if (*executor == nullptr) {
        auto uniqueExec = CREATE_EXECUTOR();
        uniqueExec.ReleaseTo(executor);
    }

    // 可选动态参数为 nullptr 时创建带指定数据类型的空张量列表，以满足原型匹配。
    PrepareOptionalBiasAndScales(bias1Optional, bias2Optional, sharedBias1Optional, sharedBias2Optional,
                                 weightScales1Optional, weightScales2Optional, sharedWeightScales1Optional,
                                 sharedWeightScales2Optional, *executor);
    PrepareOptionalSharedWeights(weight1, weight2, sharedWeight1Optional, sharedWeight2Optional, *executor);

    std::string commAlgValue = commAlg == nullptr ? std::string() : std::string(commAlg);
    std::string activationValue(activation);
    char* commAlgData = commAlg == nullptr ? nullptr : commAlgValue.data();

    aclnnStatus getWorkspaceSizesRes = aclnnInnerMegaMoeGetWorkspaceSize(
        context, x, topkIds, topkWeights, weight1, weight2, weightScales1Optional, weightScales2Optional, bias1Optional,
        bias2Optional, xActiveMaskOptional, scalesOptional, sharedWeight1Optional, sharedWeight2Optional,
        sharedWeightScales1Optional, sharedWeightScales2Optional, sharedBias1Optional, sharedBias2Optional,
        maskBufferOptional, moeExpertNum, epWorldSize, cclBufferSize, maxRecvTokenNum, dispatchQuantMode,
        dispatchQuantOutDtype, sharedExpertQuantOutDtype, combineQuantMode, commAlgData, numMaxTokensPerRank,
        activationValue.data(), activationParams, ge::DT_UNDEFINED, false, false, 0, topoType, rankNumPerServer,
        topkWeightsType, combineCommMode, yOut, expertTokenNumsOut, workspaceSize, executor);

    return getWorkspaceSizesRes;
}

aclnnStatus aclnnMegaMoe(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    OP_LOGD("aclnn_mega_moe start");
    return aclnnInnerMegaMoe(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
