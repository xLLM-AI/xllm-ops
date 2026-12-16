/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#include "qkv_part_rmsnorm_rope_contract.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
using namespace qkvpart;

ge::graphStatus InferShape(gert::InferShapeContext* context) {
  const auto* x = context->GetInputShape(0);
  const auto* weight = context->GetInputShape(1);
  const auto* gamma = context->GetInputShape(2);
  const auto* rope = context->GetInputShape(3);
  const auto* attrs = context->GetAttrs();
  const auto* partPtr =
      attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(0);
  if (x == nullptr || weight == nullptr || gamma == nullptr ||
      rope == nullptr || partPtr == nullptr ||
      !CheckShapes(*x, *weight, *gamma, *rope, *partPtr, true)) {
    return ge::GRAPH_FAILED;
  }
  auto* y = context->GetOutputShape(0);
  if (y == nullptr) {
    return ge::GRAPH_FAILED;
  }
  *y = gert::Shape{1, x->GetDim(1), weight->GetDim(0)};
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
  context->SetOutputDataType(0, ge::DT_BF16);
  return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_INFERSHAPE(QkvPartRmsnormRope)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ops
