/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#include "register/op_impl_registry.h"
#include "fused_matmul_add_rms_norm_bias_contract.h"

namespace ops {
namespace {
using namespace fmarb;

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* x = context->GetInputShape(0);
    const auto* weight = context->GetInputShape(1);
    const auto* residual = context->GetInputShape(2);
    const auto* gamma = context->GetInputShape(3);
    const auto* beta = context->GetOptionalInputShape(4);
    if (x == nullptr || weight == nullptr || residual == nullptr || gamma == nullptr
        || !CheckShapes(*x, *weight, *residual, *gamma, beta, true)) {
        return ge::GRAPH_FAILED;
    }
    auto* y = context->GetOutputShape(0);
    auto* rstd = context->GetOutputShape(1);
    auto* xOut = context->GetOutputShape(2);
    if (y == nullptr || rstd == nullptr || xOut == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int64_t rows = 0;
    int64_t hidden = 0;
    if (!ResolveShape(*x, true, rows, hidden)) {
        return ge::GRAPH_FAILED;
    }
    const auto columns = weight->GetDim(0);
    *y = gert::Shape{rows, columns};
    *rstd = gert::Shape{rows, 1};
    *xOut = *y;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    context->SetOutputDataType(2, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_INFERSHAPE(FusedMatmulAddRmsNormBias)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ops
