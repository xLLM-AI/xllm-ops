// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "register/op_def_registry.h"

namespace ge {
static graphStatus InferShape(gert::InferShapeContext* ctx) {
  const auto* x = ctx->GetInputShape(0);
  auto* y = ctx->GetOutputShape(0);
  if (!x || !y || x->GetDimNum() != 5) return GRAPH_FAILED;
  *y = *x;
  for (int i = 2; i < 5; ++i) y->SetDim(i, x->GetDim(i) - 2);
  return GRAPH_SUCCESS;
}
static graphStatus InferDataType(gert::InferDataTypeContext* ctx) {
  ctx->SetOutputDataType(0, ge::DT_BF16);
  return GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(XvaeConvNd)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ge
