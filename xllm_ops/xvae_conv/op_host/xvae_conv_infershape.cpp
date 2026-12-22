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
  *ctx->GetOutputShape(0) =
      gert::Shape({24, x->GetDim(1), x->GetDim(2) - 2, x->GetDim(3) - 2, 16});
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
