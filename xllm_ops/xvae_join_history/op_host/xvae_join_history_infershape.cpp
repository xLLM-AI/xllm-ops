// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "register/op_def_registry.h"

namespace ge {
static graphStatus InferShape(gert::InferShapeContext* ctx) {
  const auto* x = ctx->GetInputShape(0);
  auto* y = ctx->GetOutputShape(0);
  if (!x || !y || x->GetDimNum() != 5) return GRAPH_FAILED;
  const auto* past = ctx->GetInputShape(3);
  if (!past || past->GetDimNum() != 5) return GRAPH_FAILED;
  *y = *past;
  y->SetDim(2, x->GetDim(2) + 2);
  return GRAPH_SUCCESS;
}
static graphStatus InferDataType(gert::InferDataTypeContext* ctx) {
  ctx->SetOutputDataType(0, ge::DT_BF16);
  return GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(XvaeJoinHistory)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ge
