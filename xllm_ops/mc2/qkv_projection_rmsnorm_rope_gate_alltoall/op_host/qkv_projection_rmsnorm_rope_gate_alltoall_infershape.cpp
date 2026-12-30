/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#include "register/op_impl_registry.h"
#include "../../../qkv_projection_rmsnorm_rope_gate/op_host/qkv_projection_rmsnorm_rope_gate_contract.h"

namespace ops {
namespace {
using namespace qkvrg;

// Attribute order of the prototype: group, world_size, k_shift.
constexpr int32_t ATTR_WORLD_SIZE_INDEX = 1;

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
    const auto* attrs = context->GetAttrs();
    const auto* world = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(ATTR_WORLD_SIZE_INDEX);
    auto* q = context->GetOutputShape(0);
    auto* k = context->GetOutputShape(1);
    auto* v = context->GetOutputShape(2);
    auto* gate = context->GetOutputShape(3);
    if (world == nullptr || q == nullptr || k == nullptr || v == nullptr || gate == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // The rank counts the kernel supports, the same set the tiling checks. Shape inference runs
    // before the tiling, so it has to reject them itself instead of dividing by zero.
    const int64_t worldSize = *world;
    if (worldSize != 2 && worldSize != 4 && worldSize != 8 && worldSize != 16) {
        return ge::GRAPH_FAILED;
    }

    // Every rank holds all rows and its share of the heads, as after the Ulysses all-to-all.
    const auto rows = x->GetDim(1);
    const auto totalRows = rows < 0 ? rows : rows * worldSize;
    const auto qHeads = heads.qHeads < 0 ? heads.qHeads : heads.qHeads / worldSize;
    const auto kvHeads = heads.kvHeads < 0 ? heads.kvHeads : heads.kvHeads / worldSize;
    *q = gert::Shape{totalRows, qHeads, kHeadDim};
    *k = gert::Shape{totalRows, kvHeads, kHeadDim};
    *v = *k;
    *gate = gert::Shape{1, rows, heads.qHeads};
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

IMPL_OP_INFERSHAPE(QkvProjectionRmsnormRopeGateAlltoall).InferShape(InferShape).InferDataType(InferDataType);
}  // namespace ops
