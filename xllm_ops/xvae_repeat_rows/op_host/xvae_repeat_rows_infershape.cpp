// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "register/op_def_registry.h"

namespace ge {
static graphStatus InferShape(gert::InferShapeContext* ctx) {
  const auto* x = ctx->GetInputShape(0);
  if (x == nullptr) {
    return GRAPH_FAILED;
  }

  if (x->GetDimNum() != 5) {
    return GRAPH_FAILED;
  }
  auto* y = ctx->GetOutputShape(0);
  *y = *x;
  y->SetDim(2, 2 * x->GetDim(2));
  y->SetDim(3, 2 * x->GetDim(3));
  return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext* ctx) {
  ctx->SetOutputDataType(0, ge::DT_BF16);
  return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(XvaeRepeatRows)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ge
