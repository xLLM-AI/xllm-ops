/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 从样本偏移和保留列数推导本卡专家的索引表与本卡 token 的槽位、权重矩阵。

#include "mega_moe_ec_route_contract.h"

namespace ge {
namespace {
using namespace ops::mega_moe_ec_route;

ge::graphStatus InferShape(gert::InferShapeContext* context) {
  if (context == nullptr) return ge::GRAPH_FAILED;
  const gert::Shape* inputs[kNumInputs];
  for (size_t i = 0; i < kNumInputs; ++i) {
    inputs[i] = context->GetInputShape(i);
  }
  Geometry g{};
  if (!Resolve(inputs, context->GetAttrs(), true, g)) {
    return ge::GRAPH_FAILED;
  }
  for (size_t i = 0; i < kNumOutputs; ++i) {
    auto* output = context->GetOutputShape(i);
    if (output == nullptr) return ge::GRAPH_FAILED;
    output->SetDimNum(2);
    output->SetDim(0, g.OutputRows(i));
    output->SetDim(1, g.OutputCols(i));
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
  if (context == nullptr) return ge::GRAPH_FAILED;
  for (size_t i = 0; i < kNumInputs; ++i) {
    if (context->GetInputDataType(i) != kInputs[i]) {
      return ge::GRAPH_FAILED;
    }
  }
  for (size_t i = 0; i < kNumOutputs; ++i) {
    context->SetOutputDataType(i, kOutputs[i]);
  }
  return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_INFERSHAPE(MegaMoeEcRoute)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ge
