/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

namespace ops {
static ge::graphStatus InferShapeSegmentAwareRaggedAttention(
    gert::InferShapeContext* context) {
  const auto* query = context->GetInputShape(0);
  auto* output = context->GetOutputShape(0);
  if (query == nullptr || output == nullptr) {
    return ge::GRAPH_FAILED;
  }
  *output = *query;
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeSegmentAwareRaggedAttention(
    gert::InferDataTypeContext* context) {
  context->SetOutputDataType(0, ge::DT_BF16);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SegmentAwareRaggedAttention)
    .InferShape(InferShapeSegmentAwareRaggedAttention)
    .InferDataType(InferDataTypeSegmentAwareRaggedAttention);
}  // namespace ops
