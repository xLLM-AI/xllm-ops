// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "register/op_def_registry.h"

namespace ge {
static graphStatus InferShape(gert::InferShapeContext* ctx) {
  const auto* x = ctx->GetInputShape(0);
  auto* y = ctx->GetOutputShape(0);
  if (!x || !y || x->GetDimNum() != 5) return GRAPH_FAILED;
  *y = gert::Shape({x->GetDim(2), 2 * x->GetDim(3), 2 * x->GetDim(4), 3});
  return GRAPH_SUCCESS;
}
static graphStatus InferDataType(gert::InferDataTypeContext* ctx) {
  ctx->SetOutputDataType(0, ge::DT_UINT8);
  return GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(XvaePackRgbNd)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ge
