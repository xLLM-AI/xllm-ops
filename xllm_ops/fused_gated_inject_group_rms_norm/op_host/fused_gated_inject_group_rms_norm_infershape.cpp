/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#include <cstdint>
#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr int32_t RESIDUAL_INDEX = 0;
constexpr int32_t NORMED_INDEX = 0;
constexpr int32_t RESIDUAL_OUT_INDEX = 1;
constexpr size_t MIN_SUPPORT_RANK = 2;
constexpr size_t MAX_SUPPORT_RANK = 8;
constexpr int64_t UNKNOWN_RANK_DIM = -2;
} // namespace

static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* residual = context->GetInputShape(RESIDUAL_INDEX);
    gert::Shape* normed = context->GetOutputShape(NORMED_INDEX);
    gert::Shape* residualOut = context->GetOutputShape(RESIDUAL_OUT_INDEX);
    if (residual == nullptr || normed == nullptr || residualOut == nullptr) {
        OP_LOGE(context->GetNodeName(), "Input or output shape is null.");
        return ge::GRAPH_FAILED;
    }
    const size_t rank = residual->GetDimNum();
    const bool unknownRank = rank == 1 && residual->GetDim(0) == UNKNOWN_RANK_DIM;
    if (!unknownRank && (rank < MIN_SUPPORT_RANK || rank > MAX_SUPPORT_RANK)) {
        OP_LOGE(context->GetNodeName(), "residual rank %zu is out of range [2, 8].", rank);
        return ge::GRAPH_FAILED;
    }
    *normed = *residual;
    *residualOut = *residual;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType dtype = context->GetInputDataType(RESIDUAL_INDEX);
    if (dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16 && dtype != ge::DT_FLOAT) {
        OP_LOGE(
            context->GetNodeName(), "residual dtype %d is not supported, expect float16, bfloat16 or float32.",
            static_cast<int32_t>(dtype));
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(NORMED_INDEX, dtype);
    context->SetOutputDataType(RESIDUAL_OUT_INDEX, dtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedGatedInjectGroupRmsNorm).InferShape(InferShape).InferDataType(InferDataType);
} // namespace ops
