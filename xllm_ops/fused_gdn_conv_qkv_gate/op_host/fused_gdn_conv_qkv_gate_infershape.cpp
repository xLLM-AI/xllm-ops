/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_gdn_conv_qkv_gate_infershape.cpp
 * \brief InferShape / InferDataType for FusedGdnConvQkvGate.
 */
#include "log/log.h"
#include "util/shape_util.h"
#include "register/op_impl_registry.h"

using namespace ge;
using namespace Ops::Base;

namespace ops {
namespace {
constexpr size_t IDX_QKV = 0;
constexpr size_t IDX_CONV_CACHE = 2;
constexpr size_t IDX_A = 7;

constexpr size_t OUT_Q_OUT = 0;
constexpr size_t OUT_K_OUT = 1;
constexpr size_t OUT_V_OUT = 2;
constexpr size_t OUT_G_OUT = 3;
constexpr size_t OUT_BETA_OUT = 4;
constexpr size_t OUT_CONV_CACHE_OUT = 5;
constexpr size_t OUT_NUM = 6;

constexpr size_t ATTR_KEY_DIM = 0;
constexpr size_t ATTR_VALUE_DIM = 1;

void SetShape2D(gert::Shape& shape, int64_t dim0, int64_t dim1)
{
    shape.SetDimNum(2);
    shape.SetDim(0, dim0);
    shape.SetDim(1, dim1);
}
} // namespace

static ge::graphStatus InferShape4FusedGdnConvQkvGate(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4FusedGdnConvQkvGate");

    const gert::Shape* qkvShape = context->GetInputShape(IDX_QKV);
    OP_CHECK_NULL_WITH_CONTEXT(context, qkvShape);
    const gert::Shape* convCacheShape = context->GetInputShape(IDX_CONV_CACHE);
    OP_CHECK_NULL_WITH_CONTEXT(context, convCacheShape);
    const gert::Shape* aShape = context->GetInputShape(IDX_A);
    OP_CHECK_NULL_WITH_CONTEXT(context, aShape);

    gert::Shape* qOutShape = context->GetOutputShape(OUT_Q_OUT);
    gert::Shape* kOutShape = context->GetOutputShape(OUT_K_OUT);
    gert::Shape* vOutShape = context->GetOutputShape(OUT_V_OUT);
    gert::Shape* gOutShape = context->GetOutputShape(OUT_G_OUT);
    gert::Shape* betaOutShape = context->GetOutputShape(OUT_BETA_OUT);
    gert::Shape* convCacheOutShape = context->GetOutputShape(OUT_CONV_CACHE_OUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, qOutShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, kOutShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, vOutShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gOutShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, betaOutShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, convCacheOutShape);

    if (IsUnknownRank(*qkvShape) || IsUnknownRank(*convCacheShape) || IsUnknownRank(*aShape)) {
        gert::Shape* outShapes[OUT_NUM] = {qOutShape, kOutShape, vOutShape, gOutShape, betaOutShape, convCacheOutShape};
        for (size_t i = 0; i < OUT_NUM; ++i) {
            SetUnknownRank(*outShapes[i]);
        }
        OP_LOGD(context, "End to do InferShape4FusedGdnConvQkvGate with unknown rank.");
        return GRAPH_SUCCESS;
    }

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* keyDimPtr = attrs->GetAttrPointer<int64_t>(ATTR_KEY_DIM);
    const int64_t* valueDimPtr = attrs->GetAttrPointer<int64_t>(ATTR_VALUE_DIM);
    if (keyDimPtr == nullptr || valueDimPtr == nullptr) {
        OP_LOGE(context, "FusedGdnConvQkvGate key_dim/value_dim attr is null.");
        return GRAPH_FAILED;
    }
    const int64_t keyDim = *keyDimPtr;
    const int64_t valueDim = *valueDimPtr;

    // T = qkv.shape[0]; H = a.shape[1]. Handles T == 0 and empty/degenerate shapes without failing.
    const size_t qkvDimNum = qkvShape->GetDimNum();
    const size_t aDimNum = aShape->GetDimNum();
    const int64_t numTokens = (qkvDimNum >= 1) ? qkvShape->GetDim(0) : 0;
    const int64_t numValueHeads = (aDimNum >= 2) ? aShape->GetDim(1) : 0;

    SetShape2D(*qOutShape, numTokens, keyDim);
    SetShape2D(*kOutShape, numTokens, keyDim);
    SetShape2D(*vOutShape, numTokens, valueDim);
    SetShape2D(*gOutShape, numTokens, numValueHeads);
    SetShape2D(*betaOutShape, numTokens, numValueHeads);
    *convCacheOutShape = *convCacheShape;

    OP_LOGD(context, "End to do InferShape4FusedGdnConvQkvGate");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4FusedGdnConvQkvGate(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4FusedGdnConvQkvGate");
    const ge::DataType mainDtype = context->GetInputDataType(IDX_QKV);
    const ge::DataType cacheDtype = context->GetInputDataType(IDX_CONV_CACHE);
    context->SetOutputDataType(OUT_Q_OUT, mainDtype);
    context->SetOutputDataType(OUT_K_OUT, mainDtype);
    context->SetOutputDataType(OUT_V_OUT, mainDtype);
    context->SetOutputDataType(OUT_G_OUT, mainDtype);
    context->SetOutputDataType(OUT_BETA_OUT, mainDtype);
    context->SetOutputDataType(OUT_CONV_CACHE_OUT, cacheDtype);
    OP_LOGD(context, "End to do InferDataType4FusedGdnConvQkvGate");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedGdnConvQkvGate)
    .InferShape(InferShape4FusedGdnConvQkvGate)
    .InferDataType(InferDataType4FusedGdnConvQkvGate);
} // namespace ops
