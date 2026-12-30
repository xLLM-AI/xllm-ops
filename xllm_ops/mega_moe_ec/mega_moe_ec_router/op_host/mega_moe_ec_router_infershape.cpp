/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 按本卡输入行数推导路由分数和待发布的 token 矩阵形状，两者均为 BF16。

#include "mega_moe_ec_router_contract.h"

namespace ge {
namespace {

ge::graphStatus InferShape(gert::InferShapeContext* context) {
  using namespace ops::mega_moe_ec_router;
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
  if (rows == 0 || !Matches(*x, rows, ::mega_moe_ec::kHidden, true) ||
      !Matches(
          *weight, ::mega_moe_ec::kExperts, ::mega_moe_ec::kHidden, true)) {
    return ge::GRAPH_FAILED;
  }
  scores->SetDimNum(2);
  scores->SetDim(0, rows);
  scores->SetDim(1, ::mega_moe_ec::kExperts);
  published->SetDimNum(2);
  published->SetDim(0, rows);
  published->SetDim(1, ::mega_moe_ec::kHidden);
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

IMPL_OP_INFERSHAPE(MegaMoeEcRouter)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ge
