/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "joyo_moe_router_contract.h"

namespace ge {
namespace {

ge::graphStatus InferShape(gert::InferShapeContext* context) {
  using namespace ops::joyo_router;
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto* x = context->GetInputShape(0);
  const auto* weight = context->GetInputShape(1);
  auto* scores = context->GetOutputShape(0);
  auto* published = context->GetOutputShape(1);
  if (x == nullptr || weight == nullptr || scores == nullptr ||
      published == nullptr)
    return ge::GRAPH_FAILED;
  const int64_t rows = InputRows(*x);
  if (rows == 0 || !Matches(*x, rows, ::joyo::kHidden, true) ||
      !Matches(*weight, ::joyo::kExperts, ::joyo::kHidden, true)) {
    return ge::GRAPH_FAILED;
  }
  scores->SetDimNum(2);
  scores->SetDim(0, rows);
  scores->SetDim(1, ::joyo::kExperts);
  published->SetDimNum(2);
  published->SetDim(0, rows);
  published->SetDim(1, ::joyo::kHidden);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
  if (context == nullptr || context->GetInputDataType(0) != ge::DT_BF16 ||
      context->GetInputDataType(1) != ge::DT_BF16) {
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(0, ge::DT_BF16);
  context->SetOutputDataType(1, ge::DT_BF16);
  return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_INFERSHAPE(JoyoMoeRouter)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ge
