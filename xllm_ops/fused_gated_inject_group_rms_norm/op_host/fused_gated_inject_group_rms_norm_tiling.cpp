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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "fused_gated_inject_group_rms_norm_tiling.h"

namespace optiling {
namespace {
constexpr uint32_t BLK_BYTES = 32;
constexpr uint32_t REDUCE_WORK_BYTES = 1024;
constexpr uint32_t REDUCE_AUX_BYTES = 256;
constexpr uint32_t UB_SAFETY_RESERVE = 4096;
constexpr uint32_t MAX_SINGLE_PASS_G = 16320;
constexpr uint32_t MAX_GATE_BATCH_TOKENS = 64;
constexpr uint32_t GATE_BATCH_TARGET_ELEMS = 512;
constexpr uint32_t TILE_G_ALIGN = 64;

struct ParsedMeta {
    uint64_t numTokens = 0;
    uint32_t numStreams = 0;
    uint32_t groupSize = 0;
    uint32_t dtypeKey = 0;
    uint32_t elemBytes = 0;
    float epsilon = 1e-6f;
    uint32_t addGammaOffset = 1;
};

struct ModePlan {
    uint32_t modeKey = TILING_MODE_SPLIT_G_TWO_PASS;
    uint32_t splitMode = 0;
    uint32_t dbFactor = 1;
    uint32_t tileG = 64;
    uint32_t gateBatchTokens = 1;
    uint32_t gateRawBytes = 32;
    uint32_t gateFp32Bytes = 32;
};

uint64_t AlignUpBytes(uint64_t value, uint64_t align)
{
    if (align == 0) {
        return value;
    }
    return ((value + align - 1) / align) * align;
}

bool ValidateLeadingDims(const gert::Shape& res, const gert::Shape& out,
    const gert::Shape& gate, const gert::Shape& normed, const gert::Shape& resOut,
    uint64_t& numTokens)
{
    const size_t rank = res.GetDimNum();
    if (rank < 2 || out.GetDimNum() != rank || gate.GetDimNum() != rank ||
        normed.GetDimNum() != rank || resOut.GetDimNum() != rank) {
        return false;
    }
    uint64_t tokens = 1;
    for (size_t i = 0; i + 1 < rank; ++i) {
        const int64_t d = res.GetDim(i);
        if (d < 0 || out.GetDim(i) != d || gate.GetDim(i) != d ||
            normed.GetDim(i) != d || resOut.GetDim(i) != d) {
            return false;
        }
        const uint64_t ud = static_cast<uint64_t>(d);
        if (ud > 0 && tokens > std::numeric_limits<uint64_t>::max() / ud) {
            return false;
        }
        tokens *= ud;
    }
    numTokens = tokens;
    return true;
}

bool ValidateShapesAndTokens(gert::TilingContext* context, ParsedMeta& meta)
{
    const auto& res = context->GetInputShape(0)->GetOriginShape();
    const auto& out = context->GetInputShape(1)->GetOriginShape();
    const auto& gate = context->GetInputShape(2)->GetOriginShape();
    const auto& weight = context->GetInputShape(3)->GetOriginShape();
    const auto& normed = context->GetOutputShape(0)->GetOriginShape();
    const auto& resOut = context->GetOutputShape(1)->GetOriginShape();
    if (weight.GetDimNum() != 1 || !ValidateLeadingDims(res, out, gate, normed, resOut, meta.numTokens)) {
        return false;
    }
    const size_t last = res.GetDimNum() - 1;
    const int64_t width = res.GetDim(last);
    const int64_t gSize = out.GetDim(last);
    const int64_t nStreams = gate.GetDim(last);
    if (gSize <= 0 || nStreams <= 0 || width <= 0 ||
        nStreams > std::numeric_limits<int64_t>::max() / gSize ||
        width != nStreams * gSize || weight.GetDim(0) != width ||
        normed.GetDim(last) != width || resOut.GetDim(last) != width) {
        return false;
    }
    if (gSize > std::numeric_limits<uint32_t>::max() ||
        nStreams > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    meta.numStreams = static_cast<uint32_t>(nStreams);
    meta.groupSize = static_cast<uint32_t>(gSize);
    return true;
}

bool ValidateDtypesAndAttrs(gert::TilingContext* context, ParsedMeta& meta)
{
    const auto dtype = context->GetInputDesc(0)->GetDataType();
    if (dtype == ge::DT_FLOAT16) {
        meta.dtypeKey = TILING_DTYPE_FP16;
        meta.elemBytes = 2;
    } else if (dtype == ge::DT_BF16) {
        meta.dtypeKey = TILING_DTYPE_BF16;
        meta.elemBytes = 2;
    } else if (dtype == ge::DT_FLOAT) {
        meta.dtypeKey = TILING_DTYPE_FP32;
        meta.elemBytes = 4;
    } else {
        return false;
    }
    for (size_t i = 1; i < 4; ++i) {
        if (context->GetInputDesc(i) == nullptr || context->GetInputDesc(i)->GetDataType() != dtype) {
            return false;
        }
    }
    for (size_t i = 0; i < 2; ++i) {
        if (context->GetOutputDesc(i) == nullptr || context->GetOutputDesc(i)->GetDataType() != dtype) {
            return false;
        }
    }
    const auto* epsPtr = context->GetAttrs()->GetAttrPointer<float>(0);
    if (epsPtr == nullptr || !std::isfinite(*epsPtr) || *epsPtr <= 0.0f) {
        return false;
    }
    const auto* offsetPtr = context->GetAttrs()->GetAttrPointer<bool>(1);
    meta.epsilon = *epsPtr;
    meta.addGammaOffset = (offsetPtr == nullptr || *offsetPtr) ? 1U : 0U;
    return true;
}

void ComputeGateBufPlan(uint32_t numStreams, uint32_t elemBytes, uint32_t splitMode, ModePlan& plan)
{
    if (splitMode != 0 || numStreams == 0) {
        plan.gateBatchTokens = 1;
        plan.gateRawBytes = static_cast<uint32_t>(AlignUpBytes(elemBytes, BLK_BYTES));
        plan.gateFp32Bytes = BLK_BYTES;
        return;
    }
    uint32_t batch = GATE_BATCH_TARGET_ELEMS / numStreams;
    batch = std::max<uint32_t>(1U, std::min<uint32_t>(batch, MAX_GATE_BATCH_TOKENS));
    const uint64_t rawBytes = AlignUpBytes(static_cast<uint64_t>(batch) * numStreams * elemBytes, BLK_BYTES);
    const uint64_t fp32Bytes = AlignUpBytes(static_cast<uint64_t>(batch) * numStreams * sizeof(float), BLK_BYTES);
    if (rawBytes + fp32Bytes > 4096) {
        batch = 1;
    }
    plan.gateBatchTokens = batch;
    plan.gateRawBytes = static_cast<uint32_t>(
        AlignUpBytes(static_cast<uint64_t>(batch) * numStreams * elemBytes, BLK_BYTES));
    plan.gateFp32Bytes = static_cast<uint32_t>(
        AlignUpBytes(static_cast<uint64_t>(batch) * numStreams * sizeof(float), BLK_BYTES));
}

bool SelectSplitGPlan(const ParsedMeta& meta, uint64_t ubSize, ModePlan& plan)
{
    plan.modeKey = TILING_MODE_SPLIT_G_TWO_PASS;
    plan.splitMode = 1;
    ComputeGateBufPlan(meta.numStreams, meta.elemBytes, 1, plan);
    const uint64_t fixedSplit = REDUCE_WORK_BYTES + REDUCE_AUX_BYTES +
        plan.gateRawBytes + plan.gateFp32Bytes + UB_SAFETY_RESERVE;
    if (ubSize <= fixedSplit) {
        return false;
    }
    const bool isFloat = (meta.dtypeKey == TILING_DTYPE_FP32);
    const uint64_t bytesPerElem = isFloat
        ? (7ULL * sizeof(float))
        : (3ULL * sizeof(float) + 4ULL * meta.elemBytes);
    if (bytesPerElem == 0) {
        return false;
    }
    const uint64_t maxElems = (ubSize - fixedSplit) / bytesPerElem;
    uint64_t tileG = (maxElems / TILE_G_ALIGN) * TILE_G_ALIGN;
    tileG = std::min<uint64_t>(tileG, 4096ULL);
    if (tileG < TILE_G_ALIGN) {
        return false;
    }
    plan.dbFactor = 1;
    plan.tileG = static_cast<uint32_t>(tileG);
    return true;
}

bool SelectExecutionPlan(const ParsedMeta& meta, uint32_t aivCoreNum, uint64_t ubSize, ModePlan& plan)
{
    const uint32_t elemAlign = (meta.elemBytes > 0) ? (BLK_BYTES / meta.elemBytes) : 16U;
    const uint64_t alignedG = AlignUpBytes(meta.groupSize, elemAlign);
    const uint64_t rawBytes = alignedG * meta.elemBytes;
    const uint64_t fp32Bytes = alignedG * sizeof(float);
    const bool isFloat = (meta.dtypeKey == TILING_DTYPE_FP32);
    plan.splitMode = (meta.numTokens < aivCoreNum && meta.numStreams > 1) ? 1U : 0U;
    ComputeGateBufPlan(meta.numStreams, meta.elemBytes, plan.splitMode, plan);
    const uint64_t fixedBytes = REDUCE_WORK_BYTES + REDUCE_AUX_BYTES +
        plan.gateRawBytes + plan.gateFp32Bytes + UB_SAFETY_RESERVE;
    if (ubSize <= fixedBytes) {
        return false;
    }
    const uint64_t availUb = ubSize - fixedBytes;
    if (meta.groupSize <= MAX_SINGLE_PASS_G) {
        if (plan.splitMode == 0) {
            const uint64_t mode0Bytes = isFloat
                ? (static_cast<uint64_t>(meta.numStreams) + 10ULL) * fp32Bytes
                : static_cast<uint64_t>(meta.numStreams) * fp32Bytes + 3ULL * fp32Bytes + 8ULL * rawBytes;
            if (mode0Bytes <= availUb) {
                plan.modeKey = TILING_MODE_FULL_FP32_WEIGHT;
                plan.dbFactor = 2;
                plan.tileG = static_cast<uint32_t>(alignedG);
                return true;
            }
            const uint64_t mode1Bytes =
                static_cast<uint64_t>(meta.numStreams) * rawBytes + 3ULL * fp32Bytes + 8ULL * rawBytes;
            if (!isFloat && mode1Bytes <= availUb) {
                plan.modeKey = TILING_MODE_FULL_RAW_WEIGHT;
                plan.dbFactor = 2;
                plan.tileG = static_cast<uint32_t>(alignedG);
                return true;
            }
        }
        const uint64_t mode2Db2 = isFloat ? (10ULL * fp32Bytes) : (3ULL * fp32Bytes + 7ULL * rawBytes);
        const uint64_t mode2Db1 = isFloat ? (7ULL * fp32Bytes) : (3ULL * fp32Bytes + 4ULL * rawBytes);
        if (mode2Db2 <= availUb || mode2Db1 <= availUb) {
            plan.modeKey = TILING_MODE_FULL_STREAM_WEIGHT;
            plan.dbFactor = (mode2Db2 <= availUb) ? 2U : 1U;
            plan.tileG = static_cast<uint32_t>(alignedG);
            return true;
        }
    }
    return SelectSplitGPlan(meta, ubSize, plan);
}

bool HasNullContext(gert::TilingContext* context)
{
    return context == nullptr || context->GetPlatformInfo() == nullptr ||
        context->GetAttrs() == nullptr || context->GetRawTilingData() == nullptr ||
        context->GetInputShape(0) == nullptr || context->GetInputShape(1) == nullptr ||
        context->GetInputShape(2) == nullptr || context->GetInputShape(3) == nullptr ||
        context->GetOutputShape(0) == nullptr || context->GetOutputShape(1) == nullptr ||
        context->GetInputDesc(0) == nullptr;
}

void FillTilingData(const ParsedMeta& meta, const ModePlan& plan, uint32_t aivCoreNum,
    FusedGatedInjectGroupRmsNormTilingData& tiling, uint32_t& blockDim)
{
    const uint32_t elemAlign = (meta.elemBytes > 0) ? (BLK_BYTES / meta.elemBytes) : 16U;
    const uint32_t alignedG = static_cast<uint32_t>(AlignUpBytes(meta.groupSize, elemAlign));
    const uint64_t totalTasks = (plan.splitMode != 0)
        ? (meta.numTokens * static_cast<uint64_t>(meta.numStreams))
        : meta.numTokens;
    const uint32_t usedCores = (totalTasks == 0)
        ? 1U
        : static_cast<uint32_t>(std::min<uint64_t>(totalTasks, aivCoreNum));
    const uint32_t baseTasks = (usedCores > 0) ? static_cast<uint32_t>(totalTasks / usedCores) : 0U;
    const uint32_t bigCores = (usedCores > 0) ? static_cast<uint32_t>(totalTasks % usedCores) : 0U;
    const uint32_t isAligned = ((static_cast<uint64_t>(meta.groupSize) * meta.elemBytes) % BLK_BYTES == 0) ? 1U : 0U;
    const double groupSizeF64 = static_cast<double>(meta.groupSize);

    tiling.set_numTokens(meta.numTokens);
    tiling.set_totalTasks(totalTasks);
    tiling.set_numStreams(meta.numStreams);
    tiling.set_groupSize(meta.groupSize);
    tiling.set_alignedGroupSize(alignedG);
    tiling.set_usedCoreNum(usedCores);
    tiling.set_baseTasksPerCore(baseTasks);
    tiling.set_bigCoreNum(bigCores);
    tiling.set_epsilon(meta.epsilon);
    tiling.set_invGroupSize((groupSizeF64 > 0.0) ? static_cast<float>(1.0 / groupSizeF64) : 0.0f);
    tiling.set_tileG(plan.tileG);
    tiling.set_gateBatchTokens(plan.gateBatchTokens);
    tiling.set_gateRawBytes(plan.gateRawBytes);
    tiling.set_gateFp32Bytes(plan.gateFp32Bytes);
    tiling.set_dbFactor(plan.dbFactor);
    tiling.set_splitMode(plan.splitMode);
    tiling.set_isAligned(isAligned);
    tiling.set_addGammaOffset(meta.addGammaOffset);
    blockDim = usedCores;
}
} // namespace

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (HasNullContext(context)) {
        return ge::GRAPH_FAILED;
    }
    ParsedMeta meta{};
    if (!ValidateShapesAndTokens(context, meta) || !ValidateDtypesAndAttrs(context, meta)) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t aivCoreNum = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (aivCoreNum == 0 || ubSize == 0 || meta.numStreams == 0) {
        return ge::GRAPH_FAILED;
    }
    ModePlan plan{};
    if (!SelectExecutionPlan(meta, aivCoreNum, ubSize, plan)) {
        return ge::GRAPH_FAILED;
    }
    if (plan.splitMode != 0 && meta.numTokens > std::numeric_limits<uint64_t>::max() / meta.numStreams) {
        return ge::GRAPH_FAILED;
    }
    FusedGatedInjectGroupRmsNormTilingData tiling;
    uint32_t blockDim = 1;
    FillTilingData(meta, plan, aivCoreNum, tiling, blockDim);
    context->SetBlockDim(blockDim);
    context->SetTilingKey(meta.dtypeKey * 10U + plan.modeKey);
    auto* rawBuf = context->GetRawTilingData();
    if (rawBuf->GetCapacity() < tiling.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(rawBuf->GetData(), rawBuf->GetCapacity());
    rawBuf->SetDataSize(tiling.GetDataSize());
    size_t* workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = 0;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedGatedInjectGroupRmsNorm).Tiling(TilingFunc);
} // namespace optiling
