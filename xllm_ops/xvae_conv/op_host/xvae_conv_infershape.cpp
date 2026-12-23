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
  const auto t = x->GetDim(0);
  if (t != -1 && t != 26 && t != 10 && t != 3) {
    return GRAPH_FAILED;
  }
  auto shape = *x;
  for (int i : {0, 2, 3}) {
    if (shape.GetDim(i) != -1) {
      if (shape.GetDim(i) < 3) return GRAPH_FAILED;
      shape.SetDim(i, shape.GetDim(i) - 2);
    }
  }
  *ctx->GetOutputShape(0) = shape;
  return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext* ctx) {
  ctx->SetOutputDataType(0, ge::DT_BF16);
  return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(XvaeConv)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ge
