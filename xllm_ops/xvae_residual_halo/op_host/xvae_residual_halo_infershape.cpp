// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "register/op_def_registry.h"

namespace ge {
static graphStatus InferShape(gert::InferShapeContext* ctx) {
  const auto* x = ctx->GetInputShape(0);
  if (x == nullptr) {
    return GRAPH_FAILED;
  }

  const auto* value = ctx->GetAttrs()->GetAttrPointer<int64_t>(0);
  if (!value || (*value != 1 && *value != 2)) {
    return ge::GRAPH_FAILED;
  }
  const int64_t r = *value;

  if (x->GetDimNum() != 5) {
    return GRAPH_FAILED;
  }
  const auto t = x->GetDim(0), blocks = x->GetDim(1), h = x->GetDim(2),
             w = x->GetDim(3);
  *ctx->GetOutputShape(0) =
      gert::Shape({t + 2, blocks, h + 2 * r, w + 2 * r, 16});
  *ctx->GetOutputShape(1) = *x;
  *ctx->GetOutputShape(2) = gert::Shape({2, t, blocks, h, r, 16});
  *ctx->GetOutputShape(3) = gert::Shape({2, t, blocks, r, w, 16});
  return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext* ctx) {
  ctx->SetOutputDataType(0, ge::DT_BF16);
  ctx->SetOutputDataType(1, ge::DT_BF16);
  ctx->SetOutputDataType(2, ge::DT_BF16);
  ctx->SetOutputDataType(3, ge::DT_BF16);
  return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(XvaeResidualHalo)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ge
