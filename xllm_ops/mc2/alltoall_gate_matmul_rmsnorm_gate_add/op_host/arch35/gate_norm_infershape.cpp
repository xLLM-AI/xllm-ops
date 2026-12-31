// Copyright (c) 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0

#include "register/op_impl_registry.h"

namespace {
ge::graphStatus InferShape(gert::InferShapeContext* context) {
  const auto* x = context->GetInputShape(0);
  const auto* weight = context->GetInputShape(1);
  const auto* attrs = context->GetAttrs();
  if (!attrs || !x || !weight || x->GetDimNum() != 2 ||
      weight->GetDimNum() != 2) {
    return ge::GRAPH_FAILED;
  }
  const auto* transpose = attrs->GetAttrPointer<bool>(10);
  const auto* ranks = attrs->GetAttrPointer<int64_t>(1);
  if (!transpose || !ranks || *ranks <= 0 ||
      (x->GetDim(0) >= 0 && x->GetDim(0) % *ranks != 0)) {
    return ge::GRAPH_FAILED;
  }
  const int64_t rows = x->GetDim(0) < 0 ? -1 : x->GetDim(0) / *ranks;
  for (auto index : {0, 2, 3}) {
    auto* shape = context->GetOutputShape(index);
    if (!shape) {
      return ge::GRAPH_FAILED;
    }
    shape->SetDimNum(2);
    shape->SetDim(0, rows);
    shape->SetDim(1, weight->GetDim(*transpose ? 0 : 1));
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferType(gert::InferDataTypeContext* context) {
  for (auto index : {0, 2, 3}) {
    context->SetOutputDataType(index, ge::DT_BF16);
  }
  return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_INFERSHAPE(AlltoallGateMatmulRmsnormGateAdd)
    .InferShape(InferShape)
    .InferDataType(InferType);
