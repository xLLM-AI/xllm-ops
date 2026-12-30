/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 校验融合专家算子的输入，推导与本卡 token 矩阵同形的 BF16 输出。

#include "mega_moe_ec_experts_contract.h"

namespace ge {
namespace {
using namespace ops::mega_moe_ec_experts;

ge::graphStatus InferShape(gert::InferShapeContext* context) {
  if (context == nullptr || context->GetOutputShape(0) == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const gert::Shape* inputs[kNumInputs];
  for (size_t i = 0; i < kNumInputs; ++i) {
    inputs[i] = context->GetInputShape(i);
  }
  if (!CheckShapes(inputs, true)) {
    return ge::GRAPH_FAILED;
  }
  auto* output = context->GetOutputShape(0);
  output->SetDimNum(2);
  output->SetDim(0, inputs[1]->GetDim(0));
  output->SetDim(1, kHidden);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  for (size_t i = 0; i < kNumInputs; ++i) {
    if (context->GetInputDataType(i) != kTypes[i]) {
      return ge::GRAPH_FAILED;
    }
  }
  context->SetOutputDataType(0, ge::DT_BF16);
  return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_INFERSHAPE(MegaMoeEcExperts)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ge
