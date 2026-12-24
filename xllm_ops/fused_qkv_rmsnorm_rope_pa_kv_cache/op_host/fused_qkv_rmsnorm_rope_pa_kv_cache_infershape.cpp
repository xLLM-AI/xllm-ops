/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#include "register/op_impl_registry.h"
#include "fused_qkv_rmsnorm_rope_pa_kv_cache_contract.h"

namespace ops {
namespace {
using namespace fqrr;

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* x = context->GetInputShape(0);
    const auto* weight = context->GetInputShape(1);
    const auto* qGamma = context->GetInputShape(2);
    const auto* kGamma = context->GetInputShape(3);
    const auto* cosSinCache = context->GetInputShape(4);
    const auto* positions = context->GetInputShape(5);
    HeadGeometry heads{};
    if (x == nullptr || weight == nullptr || qGamma == nullptr || kGamma == nullptr
        || cosSinCache == nullptr || positions == nullptr
        || !CheckShapes(*x, *weight, *qGamma, *kGamma, *cosSinCache, *positions, true, heads)) {
        return ge::GRAPH_FAILED;
    }

    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* qHeadsPtr = attrs->GetAttrPointer<int64_t>(0);
    const auto* kvHeadsPtr = attrs->GetAttrPointer<int64_t>(1);
    if (qHeadsPtr == nullptr || kvHeadsPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto qHeads = *qHeadsPtr;
    const auto kvHeads = *kvHeadsPtr;
    if (qHeads <= 0 || kvHeads <= 0) {
        return ge::GRAPH_FAILED;
    }

    auto* q = context->GetOutputShape(0);
    auto* k = context->GetOutputShape(1);
    auto* v = context->GetOutputShape(2);
    if (q == nullptr || k == nullptr || v == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int64_t rows = 0;
    if (!ResolveRows(*x, true, rows)) {
        return ge::GRAPH_FAILED;
    }
    // 2D flattened output: [batch*seq, q_heads*128] / [batch*seq, kv_heads*128]
    *q = gert::Shape{rows, qHeads * kHeadDim};
    *k = gert::Shape{rows, kvHeads * kHeadDim};
    *v = *k;
    const auto* keyCache = context->GetOptionalInputShape(9);
    const auto* valueCache = context->GetOptionalInputShape(10);
    auto* keyCacheOut = context->GetOutputShape(3);
    auto* valueCacheOut = context->GetOutputShape(4);
    if (keyCacheOut != nullptr) {
        if (keyCache == nullptr) {
            keyCacheOut->SetDimNum(1);
            keyCacheOut->SetDim(0, 0);
        } else {
            *keyCacheOut = *keyCache;
        }
    }
    if (valueCacheOut != nullptr) {
        if (valueCache == nullptr) {
            valueCacheOut->SetDimNum(1);
            valueCacheOut->SetDim(0, 0);
        } else {
            *valueCacheOut = *valueCache;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    for (int index = 0; index < 3; ++index) {
        context->SetOutputDataType(index, ge::DT_BF16);
    }
    for (size_t index = 3; index < context->GetComputeNodeOutputNum(); ++index) {
        context->SetOutputDataType(index, ge::DT_BF16);
    }
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_INFERSHAPE(FusedQkvRmsnormRopePaKvCache).InferShape(InferShape).InferDataType(InferDataType);
}  // namespace ops