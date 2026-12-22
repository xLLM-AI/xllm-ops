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
 * \file fused_gated_inject_group_rms_norm_infershape.cpp
 * \brief InferShape / InferDataType：normed、residual_out 形状与 dtype 均与 residual 一致。
 *        形状合法性（rank/前导维/末维/weight）在 tiling 阶段做严格校验；此处只做可推导部分的传播。
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"

namespace ops {
static constexpr size_t RESIDUAL_IDX = 0;
static constexpr size_t OUTPUT_IDX = 1;
static constexpr size_t GATE_IDX = 2;
static constexpr size_t WEIGHT_IDX = 3;
static constexpr size_t NORMED_IDX = 0;
static constexpr size_t RESIDUAL_OUT_IDX = 1;

static ge::graphStatus InferShape4FusedGatedInjectGroupRmsNorm(gert::InferShapeContext* context)
{
    const gert::Shape* residualShape = context->GetInputShape(RESIDUAL_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, residualShape);
    const gert::Shape* gateShape = context->GetInputShape(GATE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gateShape);
    gert::Shape* normedShape = context->GetOutputShape(NORMED_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, normedShape);
    gert::Shape* residualOutShape = context->GetOutputShape(RESIDUAL_OUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, residualOutShape);

    *normedShape = *residualShape;
    *residualOutShape = *residualShape;

    // 动态 rank：无法检查维度关系，直接返回成功
    if (residualShape->GetDimNum() == 0 || gateShape->GetDimNum() == 0) {
        return ge::GRAPH_SUCCESS;
    }
    OP_LOGD(context, "FusedGatedInjectGroupRmsNorm InferShape: residual rank=%zu, gate rank=%zu",
            residualShape->GetDimNum(), gateShape->GetDimNum());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4FusedGatedInjectGroupRmsNorm(gert::InferDataTypeContext* context)
{
    const ge::DataType residualDtype = context->GetInputDataType(RESIDUAL_IDX);
    context->SetOutputDataType(NORMED_IDX, residualDtype);
    context->SetOutputDataType(RESIDUAL_OUT_IDX, residualDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedGatedInjectGroupRmsNorm)
    .InferShape(InferShape4FusedGatedInjectGroupRmsNorm)
    .InferDataType(InferDataType4FusedGatedInjectGroupRmsNorm);
} // namespace ops