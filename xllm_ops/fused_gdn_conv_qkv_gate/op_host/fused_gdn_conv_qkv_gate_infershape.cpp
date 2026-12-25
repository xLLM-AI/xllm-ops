/**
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
 * \brief InferShape / InferDataType：
 *        q_out/k_out = [T, key_dim]；v_out = [T, value_dim]；g_out/beta_out = a.shape（[T, num_value_heads]）；
 *        conv_cache_out = conv_cache.shape。shape 的严格合法性在 tiling 阶段校验。
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"

namespace ops {
static constexpr size_t IDX_QKV = 0;
static constexpr size_t IDX_CONV_CACHE = 2;
static constexpr size_t IDX_A = 7;
static constexpr size_t OUT_Q = 0;
static constexpr size_t OUT_K = 1;
static constexpr size_t OUT_V = 2;
static constexpr size_t OUT_G = 3;
static constexpr size_t OUT_BETA = 4;
static constexpr size_t OUT_CACHE = 5;

static ge::graphStatus InferShape4FusedGdnConvQkvGate(gert::InferShapeContext* context)
{
    const gert::Shape* qkvShape = context->GetInputShape(IDX_QKV);
    OP_CHECK_NULL_WITH_CONTEXT(context, qkvShape);
    const gert::Shape* cacheShape = context->GetInputShape(IDX_CONV_CACHE);
    OP_CHECK_NULL_WITH_CONTEXT(context, cacheShape);
    const gert::Shape* aShape = context->GetInputShape(IDX_A);
    OP_CHECK_NULL_WITH_CONTEXT(context, aShape);
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* keyDim = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* valueDim = attrs->GetAttrPointer<int64_t>(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, keyDim);
    OP_CHECK_NULL_WITH_CONTEXT(context, valueDim);

    if (qkvShape->GetDimNum() == 0) {  // 动态 rank：无法推导
        return ge::GRAPH_SUCCESS;
    }
    const int64_t T = qkvShape->GetDim(0);
    const int64_t kd = *keyDim;
    const int64_t vd = *valueDim;

    gert::Shape* qShape = context->GetOutputShape(OUT_Q);
    gert::Shape* kShape = context->GetOutputShape(OUT_K);
    gert::Shape* vShape = context->GetOutputShape(OUT_V);
    gert::Shape* gShape = context->GetOutputShape(OUT_G);
    gert::Shape* betaShape = context->GetOutputShape(OUT_BETA);
    gert::Shape* cacheOutShape = context->GetOutputShape(OUT_CACHE);
    OP_CHECK_NULL_WITH_CONTEXT(context, qShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, kShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, vShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, betaShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, cacheOutShape);

    qShape->SetDimNum(2);
    qShape->SetDim(0, T);
    qShape->SetDim(1, kd);
    kShape->SetDimNum(2);
    kShape->SetDim(0, T);
    kShape->SetDim(1, kd);
    vShape->SetDimNum(2);
    vShape->SetDim(0, T);
    vShape->SetDim(1, vd);
    *gShape = *aShape;
    *betaShape = *aShape;
    *cacheOutShape = *cacheShape;
    OP_LOGD(context, "FusedGdnConvQkvGate InferShape: T=%ld key=%ld value=%ld", T, kd, vd);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4FusedGdnConvQkvGate(gert::InferDataTypeContext* context)
{
    const ge::DataType qkvDtype = context->GetInputDataType(IDX_QKV);
    context->SetOutputDataType(OUT_Q, qkvDtype);
    context->SetOutputDataType(OUT_K, qkvDtype);
    context->SetOutputDataType(OUT_V, qkvDtype);
    context->SetOutputDataType(OUT_G, qkvDtype);
    context->SetOutputDataType(OUT_BETA, qkvDtype);
    context->SetOutputDataType(OUT_CACHE, qkvDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedGdnConvQkvGate)
    .InferShape(InferShape4FusedGdnConvQkvGate)
    .InferDataType(InferDataType4FusedGdnConvQkvGate);
} // namespace ops