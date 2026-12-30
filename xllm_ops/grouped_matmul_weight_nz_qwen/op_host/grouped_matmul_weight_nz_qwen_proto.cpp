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
#include "register/op_impl_registry.h"
#include "platform/platform_info.h"

using namespace ge;
namespace ops {
const int64_t X_INDEX_PROTO = 0;
const int64_t WEIGHT_INDEX_PROTO = 1;
const int64_t M_DIM_INDEX = 0;
const int64_t DIM_LEN = 2;
const int64_t NZ_N_DIM_INDEX = 1;
const int64_t NZ_BLOCK_LAST_DIM_INDEX = 4;

static ge::graphStatus InferShape4GroupedMatmulWeightNzQwen(
    gert::InferShapeContext* context) {
  const gert::Shape* xShape = context->GetInputShape(X_INDEX_PROTO);
  const gert::Shape* weightShape = context->GetInputShape(WEIGHT_INDEX_PROTO);
  int64_t m = xShape->GetDim(M_DIM_INDEX);
  // weight: [E, N/16, K/16, 16, 16]
  int64_t n = weightShape->GetDim(NZ_N_DIM_INDEX) *
              weightShape->GetDim(NZ_BLOCK_LAST_DIM_INDEX);
  auto outShape = context->GetOutputShape(0);
  outShape->SetDimNum(DIM_LEN);
  outShape->SetDim(0, m);
  outShape->SetDim(1, n);
  return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4GroupedMatmulWeightNzQwen(
    gert::InferDataTypeContext* context) {
  context->SetOutputDataType(0, DataType::DT_BF16);
  return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(GroupedMatmulWeightNzQwen)
    .InferShape(InferShape4GroupedMatmulWeightNzQwen)
    .InferDataType(InferDataType4GroupedMatmulWeightNzQwen);
}  // namespace ops
