/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#include "register/op_impl_registry.h"
#include "qkv_projection_rmsnorm_rope_gate_contract.h"

namespace ops {
namespace {
using namespace qkvrg;

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* x = context->GetInputShape(0);
    const auto* weight = context->GetInputShape(1);
    const auto* qGamma = context->GetInputShape(2);
    const auto* kGamma = context->GetInputShape(3);
    const auto* rope = context->GetInputShape(4);
    HeadGeometry heads{};
    if (x == nullptr || weight == nullptr || qGamma == nullptr || kGamma == nullptr || rope == nullptr
        || !CheckShapes(*x, *weight, *qGamma, *kGamma, *rope, true, heads)) {
        return ge::GRAPH_FAILED;
    }

    auto* q = context->GetOutputShape(0);
    auto* k = context->GetOutputShape(1);
    auto* v = context->GetOutputShape(2);
    auto* gate = context->GetOutputShape(3);
    if (q == nullptr || k == nullptr || v == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto rows = x->GetDim(1);
    *q = gert::Shape{rows, heads.qHeads, kHeadDim};
    *k = gert::Shape{rows, heads.kvHeads, kHeadDim};
    *v = *k;
    if (gate != nullptr) {
        *gate = gert::Shape{1, rows, heads.qHeads};
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    for (int index = 0; index < 4; ++index) {
        context->SetOutputDataType(index, ge::DT_BF16);
    }
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_INFERSHAPE(QkvProjectionRmsnormRopeGate).InferShape(InferShape).InferDataType(InferDataType);
}  // namespace ops
