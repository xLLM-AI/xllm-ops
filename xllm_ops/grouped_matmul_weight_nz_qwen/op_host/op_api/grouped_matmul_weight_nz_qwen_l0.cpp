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

#include "grouped_matmul_weight_nz_qwen_l0.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(GroupedMatmulWeightNzQwen);

const aclTensor* GroupedMatmulWeightNzQwen(const aclTensor* x,
                                           const aclTensor* weight,
                                           const aclTensor* groupList,
                                           int64_t splitItem,
                                           int64_t groupType,
                                           int64_t groupListType,
                                           int64_t actType,
                                           aclOpExecutor* executor) {
  L0_DFX(GroupedMatmulWeightNzQwen, x, weight, groupList, splitItem, groupType,
         groupListType, actType);
  if (x == nullptr || weight == nullptr || groupList == nullptr) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x/weight/groupList is nullptr.");
    return nullptr;
  }
  int64_t m = x->GetViewShape().GetDim(0);
  // NZ 视图 [E, N/16, K/16, 16, 16]，逻辑展平 [E, K, N]
  int64_t n = 0;
  if (weight->GetViewShape().GetDimNum() == 3) {
    n = weight->GetViewShape().GetDim(2);
  } else {
    n = weight->GetViewShape().GetDim(1) * weight->GetViewShape().GetDim(4);
  }
  gert::Shape outShape({m, n});
  auto out = executor->AllocTensor(outShape, DataType::DT_BF16,
                                   ge::FORMAT_ND);
  auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
      GroupedMatmulWeightNzQwen, OP_INPUT(x, weight, groupList),
      OP_ATTR(splitItem, groupType, groupListType, actType), OP_OUTPUT(out));
  if (ret != ACLNN_SUCCESS) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ADD_TO_LAUNCHER_LIST_AICORE failed.");
    return nullptr;
  }
  return out;
}

}  // namespace l0op
