/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "register/op_impl_registry.h"
#include "tiling_base/error_log.h"

namespace ops {

static ge::graphStatus InferShapeMegaGdnInprojNdMtpDecode(gert::InferShapeContext* context) {
  OP_CHECK_NULL_WITH_CONTEXT(context, context);
  const gert::Shape* hiddenShape = context->GetInputShape(0);
  const gert::Shape* convStateShape = context->GetInputShape(4);
  const gert::Shape* aLogShape = context->GetInputShape(5);
  const gert::Shape* ssmStateShape = context->GetInputShape(7);
  OP_CHECK_NULL_WITH_CONTEXT(context, hiddenShape);
  OP_CHECK_NULL_WITH_CONTEXT(context, convStateShape);
  OP_CHECK_NULL_WITH_CONTEXT(context, aLogShape);
  OP_CHECK_NULL_WITH_CONTEXT(context, ssmStateShape);
  if (hiddenShape->GetDimNum() < 3 || aLogShape->GetDimNum() < 1) {
    return ge::GRAPH_FAILED;
  }

  gert::Shape* convStateOutShape = context->GetOutputShape(0);
  gert::Shape* ssmStateOutShape = context->GetOutputShape(1);
  gert::Shape* outShape = context->GetOutputShape(2);
  OP_CHECK_NULL_WITH_CONTEXT(context, convStateOutShape);
  OP_CHECK_NULL_WITH_CONTEXT(context, ssmStateOutShape);
  OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

  *convStateOutShape = *convStateShape;
  *ssmStateOutShape = *ssmStateShape;
  outShape->SetDimNum(4);
  outShape->SetDim(0, hiddenShape->GetDim(0));
  outShape->SetDim(1, hiddenShape->GetDim(1));
  outShape->SetDim(2, aLogShape->GetDim(0));
  outShape->SetDim(3, 128);
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeMegaGdnInprojNdMtpDecode(gert::InferDataTypeContext* context) {
  const ge::DataType hiddenDtype = context->GetInputDataType(0);
  const ge::DataType convStateDtype = context->GetInputDataType(4);
  const ge::DataType ssmStateDtype = context->GetInputDataType(7);
  context->SetOutputDataType(0, convStateDtype);
  context->SetOutputDataType(1, ssmStateDtype);
  context->SetOutputDataType(2, hiddenDtype);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MegaGdnInprojNdMtpDecode)
    .InferShape(InferShapeMegaGdnInprojNdMtpDecode)
    .InferDataType(InferDataTypeMegaGdnInprojNdMtpDecode);

}  // namespace ops
