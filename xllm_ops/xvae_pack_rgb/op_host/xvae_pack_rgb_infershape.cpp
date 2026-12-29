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
  // Twelve dense planes on 950, one C0 block on 910_93.
  const bool dense = x->GetDim(1) == 12;
  const auto t = x->GetDim(dense ? 2 : 0);
  const auto h = x->GetDim(dense ? 3 : 2);
  const auto w = x->GetDim(dense ? 4 : 3);
  *ctx->GetOutputShape(0) = gert::Shape({t, 2 * h, 2 * w, 3});
  return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext* ctx) {
  ctx->SetOutputDataType(0, ge::DT_UINT8);
  return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(XvaePackRgb)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ge
