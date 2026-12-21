/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

/*!
 * \file fused_gdn_conv_qkv_gate_infershape.cpp
 * \brief InferShape / InferDataType for FusedGdnConvQkvGate.
 */
#include "log/log.h"
#include "util/shape_util.h"
#include "register/op_impl_registry.h"

namespace {

constexpr size_t IN_QKV = 0;
constexpr size_t IN_CONV_CACHE = 2;
constexpr size_t IN_A = 7;
constexpr size_t OUT_Q = 0;
constexpr size_t OUT_K = 1;
constexpr size_t OUT_V = 2;
constexpr size_t OUT_G = 3;
constexpr size_t OUT_BETA = 4;
constexpr size_t OUT_CACHE = 5;
constexpr size_t ATTR_KEY_DIM = 0;
constexpr size_t ATTR_VALUE_DIM = 1;

using namespace ge;
using namespace Ops::Base;

static ge::graphStatus InferShape4FusedGdnConvQkvGate(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin FusedGdnConvQkvGate InferShape.");
    const gert::Shape* qkvShape = context->GetInputShape(IN_QKV);
    const gert::Shape* cacheShape = context->GetInputShape(IN_CONV_CACHE);
    const gert::Shape* aShape = context->GetInputShape(IN_A);
    OP_CHECK_NULL_WITH_CONTEXT(context, qkvShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, cacheShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, aShape);

    gert::Shape* qOutShape = context->GetOutputShape(OUT_Q);
    gert::Shape* kOutShape = context->GetOutputShape(OUT_K);
    gert::Shape* vOutShape = context->GetOutputShape(OUT_V);
    gert::Shape* gOutShape = context->GetOutputShape(OUT_G);
    gert::Shape* betaOutShape = context->GetOutputShape(OUT_BETA);
    gert::Shape* cacheOutShape = context->GetOutputShape(OUT_CACHE);
    OP_CHECK_NULL_WITH_CONTEXT(context, qOutShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, kOutShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, vOutShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gOutShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, betaOutShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, cacheOutShape);

    if (IsUnknownRank(*qkvShape) || IsUnknownRank(*cacheShape) || IsUnknownRank(*aShape)) {
        SetUnknownRank(*qOutShape);
        SetUnknownRank(*kOutShape);
        SetUnknownRank(*vOutShape);
        SetUnknownRank(*gOutShape);
        SetUnknownRank(*betaOutShape);
        SetUnknownRank(*cacheOutShape);
        return GRAPH_SUCCESS;
    }

    OP_CHECK_IF(qkvShape->GetDimNum() != 2, OP_LOGE(context, "qkv must be 2-D."), return GRAPH_FAILED);
    OP_CHECK_IF(cacheShape->GetDimNum() != 3, OP_LOGE(context, "convCache must be 3-D."), return GRAPH_FAILED);
    OP_CHECK_IF(aShape->GetDimNum() != 2, OP_LOGE(context, "a must be 2-D."), return GRAPH_FAILED);

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* keyDimPtr = attrs->GetAttrPointer<int64_t>(ATTR_KEY_DIM);
    const int64_t* valueDimPtr = attrs->GetAttrPointer<int64_t>(ATTR_VALUE_DIM);
    OP_CHECK_NULL_WITH_CONTEXT(context, keyDimPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, valueDimPtr);
    const int64_t keyDim = *keyDimPtr;
    const int64_t valueDim = *valueDimPtr;
    const int64_t numTokens = qkvShape->GetDim(0);
    const int64_t numValueHeads = aShape->GetDim(1);

    qOutShape->SetDimNum(2);
    qOutShape->SetDim(0, numTokens);
    qOutShape->SetDim(1, keyDim);
    kOutShape->SetDimNum(2);
    kOutShape->SetDim(0, numTokens);
    kOutShape->SetDim(1, keyDim);
    vOutShape->SetDimNum(2);
    vOutShape->SetDim(0, numTokens);
    vOutShape->SetDim(1, valueDim);
    gOutShape->SetDimNum(2);
    gOutShape->SetDim(0, numTokens);
    gOutShape->SetDim(1, numValueHeads);
    betaOutShape->SetDimNum(2);
    betaOutShape->SetDim(0, numTokens);
    betaOutShape->SetDim(1, numValueHeads);
    *cacheOutShape = *cacheShape;

    OP_LOGD(context, "End FusedGdnConvQkvGate InferShape.");
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4FusedGdnConvQkvGate(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin FusedGdnConvQkvGate InferDataType.");
    const ge::DataType dtype = context->GetInputDataType(IN_QKV);
    context->SetOutputDataType(OUT_Q, dtype);
    context->SetOutputDataType(OUT_K, dtype);
    context->SetOutputDataType(OUT_V, dtype);
    context->SetOutputDataType(OUT_G, dtype);
    context->SetOutputDataType(OUT_BETA, dtype);
    context->SetOutputDataType(OUT_CACHE, dtype);
    OP_LOGD(context, "End FusedGdnConvQkvGate InferDataType.");
    return GRAPH_SUCCESS;
}

} // namespace

IMPL_OP_INFERSHAPE(FusedGdnConvQkvGate)
    .InferShape(InferShape4FusedGdnConvQkvGate)
    .InferDataType(InferDataType4FusedGdnConvQkvGate);
