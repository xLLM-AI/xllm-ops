/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */
#include "aclnn_grouped_matmul_weight_nz_qwen.h"

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "grouped_matmul_weight_nz_qwen_l0.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static constexpr int64_t K_LIMIT = 65536L;
static constexpr int64_t N_LIMIT = 10240L;
static constexpr int64_t NZ_DIM_4_BF16 = 16L;
static constexpr int64_t NZ_DIM_3 = 16L;
static constexpr int64_t DIM_IDX_0 = 0L;
static constexpr int64_t DIM_IDX_1 = 1L;
static constexpr int64_t DIM_IDX_2 = 2L;
static constexpr size_t X_DIM_LIMIT = 2UL;
static constexpr size_t WEIGHT_NZ_DIM_LIMIT = 5UL;
static constexpr size_t WEIGHT_ND_DIM_LIMIT = 3UL;
static constexpr size_t GROUP_LIST_DIM_LIMIT = 1UL;
static constexpr size_t OUT_DIM_LIMIT = 2UL;
static constexpr int64_t SPLIT_ITEM_NON_CONTIGUOUS = 2L;
static constexpr int64_t GROUP_TYPE_SPLIT_M = 0L;
static constexpr int64_t GROUP_LIST_TYPE_SPLIT_M = 1L;

static const std::initializer_list<DataType> X_DTYPE_SUPPORT_LIST = {
    DataType::DT_BF16};
static const std::initializer_list<DataType> WEIGHT_DTYPE_SUPPORT_LIST = {
    DataType::DT_BF16};
static const std::initializer_list<DataType> GROUP_LIST_DTYPE_SUPPORT_LIST = {
    DataType::DT_INT64};
static const std::initializer_list<DataType> OUT_DTYPE_SUPPORT_LIST = {
    DataType::DT_BF16};

static bool CheckNotNull(const aclTensor* x,
                         const aclTensor* weight,
                         const aclTensor* groupList,
                         const aclTensor* output) {
  OP_CHECK_NULL(x, return false);
  OP_CHECK_NULL(weight, return false);
  OP_CHECK_NULL(groupList, return false);
  OP_CHECK_NULL(output, return false);
  return true;
}

// 本算子只保 bf16/NZ/无量化/no-bias 形态，其它形态由调用方继续走原始算子
static bool CheckUnsupportedOptional(const aclTensor* bias,
                                     const aclTensor* scale,
                                     const aclTensor* offset,
                                     const aclTensor* antiquantScale,
                                     const aclTensor* antiquantOffset,
                                     const aclTensor* perTokenScale) {
  if (bias != nullptr || scale != nullptr || offset != nullptr ||
      antiquantScale != nullptr || antiquantOffset != nullptr ||
      perTokenScale != nullptr) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "aclnnGroupedMatmulWeightNzQwen does not support "
            "bias/scale/offset/antiquant/per_token_scale.");
    return false;
  }
  return true;
}

static bool CheckAttrs(int64_t splitItem,
                       int64_t groupType,
                       int64_t groupListType,
                       int64_t actType) {
  if (splitItem != SPLIT_ITEM_NON_CONTIGUOUS ||
      groupType != GROUP_TYPE_SPLIT_M ||
      groupListType > GROUP_LIST_TYPE_SPLIT_M || actType != 0) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "aclnnGroupedMatmulWeightNzQwen unsupported attrs splitItem=%ld "
            "groupType=%ld groupListType=%ld actType=%ld.",
            splitItem, groupType, groupListType, actType);
    return false;
  }
  return true;
}

static bool IsNzWeightView(const aclTensor* weight) {
  return IsPrivateFormat(weight->GetViewFormat()) &&
         weight->GetViewShape().GetDimNum() != WEIGHT_ND_DIM_LIMIT;
}

static bool CheckInputOutDims(const aclTensor* x,
                              const aclTensor* weight,
                              const aclTensor* groupList,
                              const aclTensor* output) {
  OP_CHECK_WRONG_DIMENSION(x, X_DIM_LIMIT, return false);
  if (IsNzWeightView(weight)) {
    OP_CHECK_WRONG_DIMENSION(weight, WEIGHT_NZ_DIM_LIMIT, return false);
  } else {
    OP_CHECK_WRONG_DIMENSION(weight, WEIGHT_ND_DIM_LIMIT, return false);
  }
  OP_CHECK_WRONG_DIMENSION(groupList, GROUP_LIST_DIM_LIMIT, return false);
  OP_CHECK_WRONG_DIMENSION(output, OUT_DIM_LIMIT, return false);
  return true;
}

static bool CheckInputOutShape(const aclTensor* x,
                               const aclTensor* weight,
                               const aclTensor* groupList,
                               const aclTensor* output) {
  int64_t m = x->GetViewShape().GetDim(DIM_IDX_0);
  int64_t k = x->GetViewShape().GetDim(DIM_IDX_1);
  int64_t e = weight->GetViewShape().GetDim(DIM_IDX_0);
  // NZ 视图是 [E, N/16, K/16, 16, 16]，逻辑展平时是 [E, K, N]
  const bool nzView = IsNzWeightView(weight);
  int64_t n = nzView ? weight->GetViewShape().GetDim(DIM_IDX_1) *
                           weight->GetViewShape().GetDim(4)
                     : weight->GetViewShape().GetDim(DIM_IDX_2);
  if (n <= 0) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "aclnnGroupedMatmulWeightNzQwen, N is %ld, must be positive.", n);
    return false;
  }
  op::Shape xExpectShape = {m, k};
  op::Shape weightNDExpectShape = {e, k, n};
  // bf16 NZ fractal: [E, N/16, K/16, 16, 16]
  op::Shape weightNZExpectShape = {e,
                                   static_cast<int64_t>(n / NZ_DIM_4_BF16),
                                   static_cast<int64_t>(k / NZ_DIM_3),
                                   NZ_DIM_3,
                                   NZ_DIM_4_BF16};
  op::Shape outputExpectShape = {m, n};
  OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(x, xExpectShape, return false);
  if (nzView) {
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(
        weight, weightNZExpectShape, return false);
  } else {
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(
        weight, weightNDExpectShape, return false);
  }
  OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(
      output, outputExpectShape, return false);

  int64_t groupListLen = groupList->GetViewShape().GetDim(0);
  if (groupListLen > e) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "aclnnGroupedMatmulWeightNzQwen, Length of 'groupList' out of "
            "range (expected to be in range of [1, %ld], but got %ld)",
            e, groupListLen);
    return false;
  }
  if (n > N_LIMIT) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "aclnnGroupedMatmulWeightNzQwen: N(%ld) is greater than %ld.", n,
            N_LIMIT);
    return false;
  }
  if (k >= K_LIMIT) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "aclnnGroupedMatmulWeightNzQwen: K(%ld) must be lower than %ld.", k,
            K_LIMIT);
    return false;
  }
  return true;
}

static bool CheckDtypeValid(const aclTensor* x,
                            const aclTensor* weight,
                            const aclTensor* groupList,
                            const aclTensor* output) {
  OP_CHECK_DTYPE_NOT_SUPPORT(x, X_DTYPE_SUPPORT_LIST, return false);
  OP_CHECK_DTYPE_NOT_SUPPORT(weight, WEIGHT_DTYPE_SUPPORT_LIST, return false);
  OP_CHECK_DTYPE_NOT_SUPPORT(
      groupList, GROUP_LIST_DTYPE_SUPPORT_LIST, return false);
  OP_CHECK_DTYPE_NOT_SUPPORT(output, OUT_DTYPE_SUPPORT_LIST, return false);
  return true;
}

static aclnnStatus CheckParams(const aclTensor* x,
                               const aclTensor* weight,
                               const aclTensor* groupList,
                               const aclTensor* output,
                               int64_t splitItem,
                               int64_t groupType,
                               int64_t groupListType,
                               int64_t actType) {
  CHECK_RET(CheckNotNull(x, weight, groupList, output),
            ACLNN_ERR_PARAM_NULLPTR);
  CHECK_RET(CheckAttrs(splitItem, groupType, groupListType, actType),
            ACLNN_ERR_PARAM_INVALID);
  CHECK_RET(CheckInputOutDims(x, weight, groupList, output),
            ACLNN_ERR_PARAM_INVALID);
  CHECK_RET(CheckInputOutShape(x, weight, groupList, output),
            ACLNN_ERR_PARAM_INVALID);
  CHECK_RET(CheckDtypeValid(x, weight, groupList, output),
            ACLNN_ERR_PARAM_INVALID);
  return ACLNN_SUCCESS;
}

static const aclTensor* SetTensorToNZFormat(const aclTensor* input,
                                            op::Shape& shape,
                                            aclOpExecutor* executor) {
  auto formatTensor =
      executor->CreateView(input, shape, input->GetViewOffset());
  formatTensor->SetStorageFormat(op::Format::FORMAT_FRACTAL_NZ);
  formatTensor->SetOriginalFormat(input->GetViewFormat());
  formatTensor->SetViewShape(input->GetViewShape());
  return formatTensor;
}

aclnnStatus aclnnGroupedMatmulWeightNzQwenGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* weight,
    const aclTensor* biasOptional,
    const aclTensor* scaleOptional,
    const aclTensor* offsetOptional,
    const aclTensor* antiquantScaleOptional,
    const aclTensor* antiquantOffsetOptional,
    const aclTensor* perTokenScaleOptional,
    const aclTensor* groupListOptional,
    int64_t splitItem,
    int64_t groupType,
    int64_t groupListType,
    int64_t actType,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor) {
  OP_CHECK_COMM_INPUT(workspaceSize, executor);
  L2_DFX_PHASE_1(aclnnGroupedMatmulWeightNzQwen,
                 DFX_IN(x, weight, biasOptional, scaleOptional, offsetOptional,
                        antiquantScaleOptional, antiquantOffsetOptional,
                        perTokenScaleOptional, groupListOptional,
                        splitItem, groupType, groupListType, actType),
                 DFX_OUT(out));
  auto uniqueExecutor = CREATE_EXECUTOR();
  CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

  CHECK_RET(CheckUnsupportedOptional(biasOptional, scaleOptional,
                                     offsetOptional, antiquantScaleOptional,
                                     antiquantOffsetOptional,
                                     perTokenScaleOptional),
            ACLNN_ERR_PARAM_INVALID);
  // 与 GroupedMatmulQwen 一致：调用方需保证 weight 已是 NZ 布局（torch 侧
  // npu_format_cast），这里只把视图标成 private format。aclTensor 的
  // storage format 对 NZ 输入仍报 NCL，无法在 host 侧复核。
  op::Shape weightNzShape = weight->GetViewShape();
  weight = SetTensorToNZFormat(weight, weightNzShape, uniqueExecutor.get());

  auto ret = CheckParams(x, weight, groupListOptional, out, splitItem,
                         groupType, groupListType, actType);
  CHECK_RET(ret == ACLNN_SUCCESS, ret);
  if (out->IsEmpty() || groupListOptional->IsEmpty()) {
    *workspaceSize = 0;
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
  }

  x = l0op::Contiguous(x, uniqueExecutor.get());
  CHECK_RET(x != nullptr, ACLNN_ERR_INNER_NULLPTR);
  // private format weight must not be converted to contiguous
  weight->SetOriginalShape(weight->GetViewShape());
  const aclTensor* groupList =
      l0op::Contiguous(groupListOptional, uniqueExecutor.get());
  CHECK_RET(groupList != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto out0 = l0op::GroupedMatmulWeightNzQwen(
      x, weight, groupList, splitItem, groupType, groupListType, actType,
      uniqueExecutor.get());
  CHECK_RET(out0 != nullptr, ACLNN_ERR_INNER_NULLPTR);
  auto retCopy = l0op::ViewCopy(out0, out, uniqueExecutor.get());
  CHECK_RET(retCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);
  *workspaceSize = uniqueExecutor->GetWorkspaceSize();
  uniqueExecutor.ReleaseTo(executor);
  return ACLNN_SUCCESS;
}

aclnnStatus aclnnGroupedMatmulWeightNzQwen(void* workspace,
                                           uint64_t workspaceSize,
                                           aclOpExecutor* executor,
                                           aclrtStream stream) {
  L2_DFX_PHASE_2(aclnnGroupedMatmulWeightNzQwen);
  CHECK_COND(CommonOpExecutorRun(workspace, workspaceSize, executor, stream) ==
                 ACLNN_SUCCESS,
             ACLNN_ERR_INNER,
             "This is an error in GroupedMatmulWeightNzQwen launch aicore");
  return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
