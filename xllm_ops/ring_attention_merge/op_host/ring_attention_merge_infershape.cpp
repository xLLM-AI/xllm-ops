/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#include "register/op_def_registry.h"
#include "graph/utils/type_utils.h"

namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* partialOut = context->GetInputShape(0);
    gert::Shape* out = context->GetOutputShape(0);
    if (partialOut == nullptr || out == nullptr || partialOut->GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }
    out->SetDimNum(3);
    out->SetDim(0, partialOut->GetDim(1));
    out->SetDim(1, partialOut->GetDim(2));
    out->SetDim(2, partialOut->GetDim(3));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(RingAttentionMerge).InferShape(InferShape).InferDataType(InferDataType);
} // namespace ops
