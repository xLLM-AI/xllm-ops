/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits>
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t IDX_RESIDUAL = 0;
constexpr size_t IDX_OUTPUT = 1;
constexpr size_t IDX_GATE = 2;
constexpr size_t IDX_WEIGHT = 3;
constexpr size_t IDX_NORMED = 0;
constexpr size_t IDX_RESIDUAL_OUT = 1;

bool IsUnknownRank(const gert::Shape& shape)
{
    return shape.GetDimNum() == 1 && shape.GetDim(0) == -2;
}

bool ValidateKnownDims(const gert::Shape& res, const gert::Shape& out,
    const gert::Shape& gate, const gert::Shape& weight)
{
    const size_t rank = res.GetDimNum();
    if (rank < 2 || out.GetDimNum() != rank || gate.GetDimNum() != rank || weight.GetDimNum() != 1) {
        return false;
    }
    for (size_t i = 0; i + 1 < rank; ++i) {
        const int64_t rDim = res.GetDim(i);
        const int64_t oDim = out.GetDim(i);
        const int64_t gDim = gate.GetDim(i);
        if (rDim >= 0 && oDim >= 0 && rDim != oDim) {
            return false;
        }
        if (rDim >= 0 && gDim >= 0 && rDim != gDim) {
            return false;
        }
        if (oDim >= 0 && gDim >= 0 && oDim != gDim) {
            return false;
        }
    }
    const int64_t width = res.GetDim(rank - 1);
    const int64_t groupSize = out.GetDim(rank - 1);
    const int64_t numStreams = gate.GetDim(rank - 1);
    const int64_t wLen = weight.GetDim(0);
    if ((groupSize >= 0 && groupSize == 0) || (numStreams >= 0 && numStreams == 0)) {
        return false;
    }
    if (groupSize > 0 && numStreams > 0) {
        if (numStreams > std::numeric_limits<int64_t>::max() / groupSize) {
            return false;
        }
        const int64_t expectedWidth = numStreams * groupSize;
        if (width >= 0 && width != expectedWidth) {
            return false;
        }
        if (wLen >= 0 && wLen != expectedWidth) {
            return false;
        }
    }
    if (width >= 0 && wLen >= 0 && width != wLen) {
        return false;
    }
    return true;
}

bool IsSupportedDtype(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16 || dtype == ge::DT_FLOAT;
}
} // namespace

static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* res = context->GetInputShape(IDX_RESIDUAL);
    const auto* out = context->GetInputShape(IDX_OUTPUT);
    const auto* gate = context->GetInputShape(IDX_GATE);
    const auto* weight = context->GetInputShape(IDX_WEIGHT);
    auto* normedOut = context->GetOutputShape(IDX_NORMED);
    auto* resOut = context->GetOutputShape(IDX_RESIDUAL_OUT);
    if (res == nullptr || out == nullptr || gate == nullptr || weight == nullptr ||
        normedOut == nullptr || resOut == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (!IsUnknownRank(*res) && !IsUnknownRank(*out) &&
        !IsUnknownRank(*gate) && !IsUnknownRank(*weight)) {
        if (!ValidateKnownDims(*res, *out, *gate, *weight)) {
            return ge::GRAPH_FAILED;
        }
    }
    *normedOut = *res;
    *resOut = *res;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType dtype = context->GetInputDataType(IDX_RESIDUAL);
    if (!IsSupportedDtype(dtype)) {
        return ge::GRAPH_FAILED;
    }
    for (size_t idx = IDX_OUTPUT; idx <= IDX_WEIGHT; ++idx) {
        if (context->GetInputDataType(idx) != dtype) {
            return ge::GRAPH_FAILED;
        }
    }
    context->SetOutputDataType(IDX_NORMED, dtype);
    context->SetOutputDataType(IDX_RESIDUAL_OUT, dtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedGatedInjectGroupRmsNorm).InferShape(InferShape).InferDataType(InferDataType);
} // namespace ops
