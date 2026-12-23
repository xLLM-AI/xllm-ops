/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#include "register/op_def_registry.h"

namespace ops {

static ge::graphStatus InferShapeFusedGatedInjectGroupRmsNorm(
    gert::InferShapeContext* context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const gert::Shape* residualShape = context->GetInputShape(0);
  const gert::Shape* outputShape = context->GetInputShape(1);
  const gert::Shape* gateShape = context->GetInputShape(2);
  const gert::Shape* weightShape = context->GetInputShape(3);
  gert::Shape* normedShape = context->GetOutputShape(0);
  gert::Shape* residualOutShape = context->GetOutputShape(1);

  if (residualShape == nullptr || outputShape == nullptr ||
      gateShape == nullptr || weightShape == nullptr ||
      normedShape == nullptr || residualOutShape == nullptr) {
    return ge::GRAPH_FAILED;
  }

  const size_t rank = residualShape->GetDimNum();
  if (rank < 2 || outputShape->GetDimNum() != rank ||
      gateShape->GetDimNum() != rank || weightShape->GetDimNum() != 1) {
    return ge::GRAPH_FAILED;
  }

  for (size_t i = 0; i + 1 < rank; ++i) {
    if (residualShape->GetDim(i) != outputShape->GetDim(i) ||
        residualShape->GetDim(i) != gateShape->GetDim(i)) {
      return ge::GRAPH_FAILED;
    }
  }

  const int64_t width = residualShape->GetDim(rank - 1);
  const int64_t hidden = outputShape->GetDim(rank - 1);
  const int64_t streams = gateShape->GetDim(rank - 1);
  const int64_t weightLen = weightShape->GetDim(0);
  if (hidden <= 0 || streams <= 0 || width != streams * hidden ||
      weightLen != width) {
    return ge::GRAPH_FAILED;
  }

  *normedShape = *residualShape;
  *residualOutShape = *residualShape;
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeFusedGatedInjectGroupRmsNorm(
    gert::InferDataTypeContext* context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const ge::DataType dtype = context->GetInputDataType(0);
  if (dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16 &&
      dtype != ge::DT_FLOAT) {
    return ge::GRAPH_FAILED;
  }
  if (context->GetInputDataType(1) != dtype ||
      context->GetInputDataType(2) != dtype ||
      context->GetInputDataType(3) != dtype) {
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(0, dtype);
  context->SetOutputDataType(1, dtype);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedGatedInjectGroupRmsNorm)
    .InferShape(InferShapeFusedGatedInjectGroupRmsNorm)
    .InferDataType(InferDataTypeFusedGatedInjectGroupRmsNorm);

}  // namespace ops
