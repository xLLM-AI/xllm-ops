/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "register/op_impl_registry.h"

namespace ge {
namespace {
graphStatus infer_shape(gert::InferShapeContext* context) {
  const auto* target = context->GetInputShape(0);
  auto* out = context->GetOutputShape(0);
  if (target == nullptr || target->GetDimNum() != 3 || out == nullptr) {
    return GRAPH_FAILED;
  }
  *out = gert::Shape{target->GetDim(0), target->GetDim(1)};
  return GRAPH_SUCCESS;
}
graphStatus infer_dtype(gert::InferDataTypeContext* context) {
  context->SetOutputDataType(0, DT_INT64);
  return GRAPH_SUCCESS;
}
}  // namespace
IMPL_OP_INFERSHAPE(RejectionSample)
    .InferShape(infer_shape)
    .InferDataType(infer_dtype);
}  // namespace ge
