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
 * \file fused_gated_inject_group_rms_norm_tiling.cpp
 * \brief tiling：参数校验 -> 模式选择（TOKEN/PAIR/SPLIT_D，依据 UB 预算与 T vs 核数）-> 切核 -> tilingKey。
 *
 * UB 预算公式（G_pad = ceil(G/64)*64，d = dtype 字节数）：
 *   single = 12*G_pad + 5*G_pad*d      // 3 个常驻 fp32 行 + 5 个单缓冲队列
 *   double = single + 5*G_pad*d        // 5 条流式队列（inOut/inRes/inW/outRes/outNorm）全部 ping-pong
 *   single + 2048 > ubSize            -> SPLIT_D（两遍零 workspace）
 *   else T >= coreNum                 -> TOKEN（modeKey=0）
 *   else                              -> PAIR （modeKey=1）
 *   tilingKey = dtypeKey*10 + modeKey；dtypeKey: FP16=1, FP32=2, BF16=3
 */
#include "fused_gated_inject_group_rms_norm_tiling.h"
#include "fused_gated_inject_group_rms_norm_error_log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <cmath>
#include <cstdint>

namespace optiling {
namespace {
constexpr const char* OP_NAME = "FusedGatedInjectGroupRmsNorm";

constexpr uint32_t DTYPE_KEY_FP16 = 1;
constexpr uint32_t DTYPE_KEY_FP32 = 2;
constexpr uint32_t DTYPE_KEY_BF16 = 3;

constexpr uint32_t MODE_TOKEN = 0;
constexpr uint32_t MODE_PAIR = 1;
constexpr uint32_t MODE_SPLIT_D = 2;

constexpr uint32_t FP32_LANES = 64;   // 256 B / sizeof(float)
constexpr uint32_t UB_RESERVED = 2048;
constexpr uint32_t SPLIT_RESERVED = 4096;
constexpr uint32_t MAX_RANK = 8;
constexpr uint32_t MIN_RANK = 2;

constexpr size_t IDX_RESIDUAL = 0;
constexpr size_t IDX_OUTPUT = 1;
constexpr size_t IDX_GATE = 2;
constexpr size_t IDX_WEIGHT = 3;
constexpr size_t IDX_NORMED = 0;
constexpr size_t IDX_RESIDUAL_OUT = 1;
constexpr size_t ATTR_EPSILON = 0;
constexpr size_t ATTR_ADD_GAMMA_OFFSET = 1;
constexpr size_t NUM_INPUTS = 4;
constexpr size_t NUM_OUTPUTS = 2;

inline uint64_t CeilDivU64(uint64_t x, uint64_t y)
{
    return y == 0 ? x : (x + y - 1) / y;
}

inline uint32_t AlignUp64(uint32_t x)
{
    return static_cast<uint32_t>(CeilDivU64(x, FP32_LANES) * FP32_LANES);
}

bool GetDtypeInfo(ge::DataType dt, uint32_t& dtypeKey, uint32_t& dtypeBytes)
{
    switch (dt) {
        case ge::DT_FLOAT16:
            dtypeKey = DTYPE_KEY_FP16;
            dtypeBytes = 2;
            return true;
        case ge::DT_FLOAT:
            dtypeKey = DTYPE_KEY_FP32;
            dtypeBytes = 4;
            return true;
        case ge::DT_BF16:
            dtypeKey = DTYPE_KEY_BF16;
            dtypeBytes = 2;
            return true;
        default:
            return false;
    }
}

ge::graphStatus CheckShapes(const gert::TilingContext* context, uint64_t& numTokens, uint32_t& numStreams,
                            uint32_t& groupSize)
{
    const auto* residualShape = context->GetInputShape(IDX_RESIDUAL);
    const auto* outputShape = context->GetInputShape(IDX_OUTPUT);
    const auto* gateShape = context->GetInputShape(IDX_GATE);
    const auto* weightShape = context->GetInputShape(IDX_WEIGHT);
    OP_CHECK_NULL_WITH_CONTEXT(context, residualShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gateShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, weightShape);

    const gert::Shape& res = residualShape->GetStorageShape();
    const gert::Shape& out = outputShape->GetStorageShape();
    const gert::Shape& gate = gateShape->GetStorageShape();
    const gert::Shape& w = weightShape->GetStorageShape();

    const size_t rank = res.GetDimNum();
    if (rank < MIN_RANK || rank > MAX_RANK) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(OP_NAME, "residual", std::to_string(rank).c_str(), "[2, 8]");
        return ge::GRAPH_FAILED;
    }
    if (out.GetDimNum() != rank || gate.GetDimNum() != rank) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(OP_NAME, "residual/output/gate",
            "rank mismatch", "rank(output) and rank(gate) must equal rank(residual)");
        return ge::GRAPH_FAILED;
    }
    if (w.GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(OP_NAME, "weight", std::to_string(w.GetDimNum()).c_str(), "1");
        return ge::GRAPH_FAILED;
    }
    uint64_t tokens = 1;
    for (size_t i = 0; i + 1 < rank; ++i) {
        if (res.GetDim(i) != out.GetDim(i) || res.GetDim(i) != gate.GetDim(i)) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(OP_NAME, "leading dims", "mismatch",
                "output.shape[:-1] and gate.shape[:-1] must equal residual.shape[:-1]");
            return ge::GRAPH_FAILED;
        }
        if (res.GetDim(i) < 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "residual.shape", "-1", "dynamic rank is not supported at runtime");
            return ge::GRAPH_FAILED;
        }
        tokens *= static_cast<uint64_t>(res.GetDim(i));
    }
    const int64_t width = res.GetDim(rank - 1);
    const int64_t streams = gate.GetDim(rank - 1);
    const int64_t group = out.GetDim(rank - 1);
    if (width <= 0 || streams <= 0 || group <= 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "shape", "non-positive", "width, num_streams, group_size must be > 0");
        return ge::GRAPH_FAILED;
    }
    if (static_cast<uint64_t>(streams) * static_cast<uint64_t>(group) != static_cast<uint64_t>(width)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "residual.shape[-1]", std::to_string(width).c_str(),
            "must equal gate.shape[-1] * output.shape[-1]");
        return ge::GRAPH_FAILED;
    }
    if (w.GetDim(0) != width) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "weight.shape[0]", std::to_string(w.GetDim(0)).c_str(),
            "must equal residual.shape[-1]");
        return ge::GRAPH_FAILED;
    }
    if (tokens > static_cast<uint64_t>(UINT32_MAX) || streams > static_cast<int64_t>(UINT32_MAX) ||
        group > static_cast<int64_t>(UINT32_MAX)) {
        OP_LOGE(OP_NAME, "shape too large: tokens=%lu streams=%ld group=%ld", tokens, streams, group);
        return ge::GRAPH_FAILED;
    }
    numTokens = tokens;
    numStreams = static_cast<uint32_t>(streams);
    groupSize = static_cast<uint32_t>(group);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckDtypes(const gert::TilingContext* context, ge::DataType& dtype, uint32_t& dtypeKey,
                            uint32_t& dtypeBytes)
{
    const ge::DataType resDtype = context->GetInputDesc(IDX_RESIDUAL)->GetDataType();
    for (size_t i = 1; i < NUM_INPUTS; ++i) {
        const auto* desc = context->GetInputDesc(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        if (desc->GetDataType() != resDtype) {
            OP_LOGE(OP_NAME, "input[%zu] dtype mismatch with residual", i);
            return ge::GRAPH_FAILED;
        }
    }
    for (size_t i = 0; i < NUM_OUTPUTS; ++i) {
        const auto* desc = context->GetOutputDesc(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        if (desc->GetDataType() != resDtype) {
            OP_LOGE(OP_NAME, "output[%zu] dtype must equal residual dtype", i);
            return ge::GRAPH_FAILED;
        }
    }
    if (!GetDtypeInfo(resDtype, dtypeKey, dtypeBytes)) {
        OP_LOGE(OP_NAME, "unsupported dtype %d", static_cast<int>(resDtype));
        return ge::GRAPH_FAILED;
    }
    dtype = resDtype;
    return ge::GRAPH_SUCCESS;
}
} // namespace

ge::graphStatus Tiling4FusedGatedInjectGroupRmsNorm(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    const auto* compileInfoPtr = context->GetCompileInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    const auto* compileInfo = reinterpret_cast<const FusedGatedInjectGroupRmsNormCompileInfo*>(compileInfoPtr);
    uint32_t coreNum = compileInfo->totalCoreNum;
    uint64_t ubSize = compileInfo->totalUbSize;
    if (coreNum == 0) {
        coreNum = 1;  // 防御：平台信息缺失时至少 1 核
    }
    if (ubSize == 0) {
        ubSize = 196608;  // 防御：910_93 名义 192 KB
    }

    uint64_t numTokens = 0;
    uint32_t numStreams = 0;
    uint32_t groupSize = 0;
    ge::graphStatus st = CheckShapes(context, numTokens, numStreams, groupSize);
    if (st != ge::GRAPH_SUCCESS) {
        return st;
    }
    ge::DataType dtype = ge::DT_FLOAT;
    uint32_t dtypeKey = 0;
    uint32_t dtypeBytes = 0;
    st = CheckDtypes(context, dtype, dtypeKey, dtypeBytes);
    if (st != ge::GRAPH_SUCCESS) {
        return st;
    }
    (void)dtype;

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* epsPtr = attrs->GetAttrPointer<float>(ATTR_EPSILON);
    const bool* addPtr = attrs->GetAttrPointer<bool>(ATTR_ADD_GAMMA_OFFSET);
    const float epsilon = epsPtr != nullptr ? *epsPtr : 1e-6f;
    const bool addGammaOffset = addPtr != nullptr ? *addPtr : true;
    if (!(epsilon > 0.0f) || std::isnan(epsilon) || std::isinf(epsilon)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "epsilon", std::to_string(epsilon).c_str(),
            "epsilon must be finite and > 0");
        return ge::GRAPH_FAILED;
    }

    const uint32_t groupPad = AlignUp64(groupSize);

    FusedGatedInjectGroupRmsNormTilingData tiling;
    tiling.set_num_tokens(static_cast<uint32_t>(numTokens));
    tiling.set_num_streams(numStreams);
    tiling.set_group_size(groupSize);
    tiling.set_group_size_align(groupPad);
    tiling.set_epsilon(epsilon);
    tiling.set_inv_group_size(groupSize != 0 ? 1.0f / static_cast<float>(groupSize) : 0.0f);
    tiling.set_add_gamma_offset(addGammaOffset ? 1U : 0U);

    // 空 tensor：不启动 kernel；BlockDim=1、tilingKey 用 TOKEN，kernel 入口按 num_tokens==0 直接返回
    if (numTokens == 0) {
        tiling.set_block_factor(0);
        tiling.set_last_block_factor(0);
        tiling.set_use_core_num(1);
        tiling.set_pairs_per_core(0);
        tiling.set_last_pairs_per_core(0);
        tiling.set_split_chunk(FP32_LANES);
        tiling.set_double_buffer(0);
        context->SetBlockDim(1);
        context->SetTilingKey(static_cast<uint64_t>(dtypeKey * 10 + MODE_TOKEN));
        OP_CHECK_NULL_WITH_CONTEXT(context, context->GetRawTilingData());
        tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
        context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
        size_t* workspaces = context->GetWorkspaceSizes(1);
        OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
        workspaces[0] = 0;
        return ge::GRAPH_SUCCESS;
    }

    // ---- UB 预算与模式选择 ----
    // 2026-12-19 列切分修正（G-5 判死根因）：平台上报的 UB 名义值高于实测可用上限（196608 B），
    // G5 直接拿上报值做 canDoubleBuffer 判据，导致 fp32 H=1 G=4096 (T=256) 被送进 TOKEN depth=2，
    // 实际 UB 需求 214080 B > 196608 B -> 507035 vector core exception。此处把预算压到实测可用上限。
    constexpr uint64_t USABLE_UB_BYTES = 196608ULL;
    const uint64_t ubBudget = ubSize > USABLE_UB_BYTES ? USABLE_UB_BYTES : ubSize;
    const uint64_t singleBytes = 12ULL * groupPad + 5ULL * groupPad * dtypeBytes;
    // TOKEN kernel 5 条流式队列（inOut/inRes/inW/outRes/outNorm）全部 depth=2 ping-pong：
    // 实际 UB = 12*G_pad + 5*G_pad*d*2 + ~1KB(work/gate) <= singleBytes + 5*G_pad*d + UB_RESERVED
    const uint64_t doubleBytes = singleBytes + 5ULL * groupPad * dtypeBytes;
    // G-5：TOKEN kernel 的 5 条流式队列在 kernel 内写死 depth=2（模板常量），tiling 的
    // double_buffer 标志不会改变 kernel 的真实 UB 占用。因此 UB 放不下双缓冲时不能再选 TOKEN
    // （random_13 fp32 G=4096 即因此踩 UB 越界），改走 PAIR（kernel 全部队列 depth=1）。
    const bool canDoubleBuffer = (doubleBytes + UB_RESERVED <= ubBudget);
    const bool canSingleBuffer = (singleBytes + UB_RESERVED <= ubBudget);
    uint32_t modeKey = MODE_TOKEN;
    if (!canSingleBuffer) {
        modeKey = MODE_SPLIT_D;                 // 连 depth=1 单缓冲都装不下：整行放不进 UB，列切分两遍
    } else if (numTokens >= coreNum && canDoubleBuffer) {
        modeKey = MODE_TOKEN;                   // depth=2 双缓冲装得下：走验证过的 TOKEN 快路
    } else if (numTokens >= coreNum) {
        modeKey = MODE_SPLIT_D;                 // 12-19 改：TOKEN depth=2 装不下（如 fp32 H=1 G=4096）-> 列切分两遍，
                                                //   不再回落 PAIR（判词：H=1 且 10*G_pad*d + 12*G_pad > UB 时 G 通道切段）
    } else {
        modeKey = MODE_PAIR;                    // 小 T（T < 核数）：PAIR 每对独立、全部 depth=1 队列，UB 需求=singleBytes
    }
    const bool doubleBuffer = (modeKey == MODE_TOKEN) && canDoubleBuffer;
    tiling.set_double_buffer(doubleBuffer ? 1U : 0U);

    uint32_t useCoreNum = 1;
    if (modeKey == MODE_PAIR) {
        const uint64_t totalPairs = numTokens * static_cast<uint64_t>(numStreams);
        const uint64_t pairsPerCore = CeilDivU64(totalPairs, coreNum);
        useCoreNum = static_cast<uint32_t>(CeilDivU64(totalPairs, pairsPerCore));
        tiling.set_pairs_per_core(static_cast<uint32_t>(pairsPerCore));
        tiling.set_last_pairs_per_core(static_cast<uint32_t>(totalPairs - pairsPerCore * (useCoreNum - 1)));
        tiling.set_block_factor(0);
        tiling.set_last_block_factor(0);
        tiling.set_split_chunk(FP32_LANES);
    } else {
        const uint64_t blockFactor = CeilDivU64(numTokens, coreNum);
        useCoreNum = static_cast<uint32_t>(CeilDivU64(numTokens, blockFactor));
        tiling.set_block_factor(static_cast<uint32_t>(blockFactor));
        tiling.set_last_block_factor(static_cast<uint32_t>(numTokens - blockFactor * (useCoreNum - 1)));
        tiling.set_pairs_per_core(0);
        tiling.set_last_pairs_per_core(0);
        if (modeKey == MODE_SPLIT_D) {
            const uint64_t perElem = 12ULL + 5ULL * dtypeBytes;  // 3 fp32 chunk rows + 5 单缓冲队列(inOut/inRes/inW/outRes/outNorm)
            const uint64_t avail = ubBudget > SPLIT_RESERVED ? (ubBudget - SPLIT_RESERVED) : FP32_LANES * perElem;
            uint64_t chunk = (avail / perElem) / FP32_LANES * FP32_LANES;
            if (chunk < FP32_LANES) {
                chunk = FP32_LANES;
            }
            tiling.set_split_chunk(static_cast<uint32_t>(chunk));
        } else {
            tiling.set_split_chunk(FP32_LANES);
        }
    }
    tiling.set_use_core_num(useCoreNum);

    context->SetBlockDim(useCoreNum);
    context->SetTilingKey(static_cast<uint64_t>(dtypeKey * 10 + modeKey));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetRawTilingData());
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = 0;  // 零用户 HBM workspace

    OP_LOGI(OP_NAME,
            "tiling: T=%u H=%u G=%u Gpad=%u dtypeKey=%u modeKey=%u coreNum=%u blockFactor=%u pairsPerCore=%u "
            "splitChunk=%u doubleBuffer=%u eps=%g addGamma=%d ubSize=%lu",
            tiling.get_num_tokens(), tiling.get_num_streams(), tiling.get_group_size(), groupPad, dtypeKey, modeKey,
            useCoreNum, tiling.get_block_factor(), tiling.get_pairs_per_core(), tiling.get_split_chunk(),
            tiling.get_double_buffer(), epsilon, addGammaOffset ? 1 : 0, ubSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4FusedGatedInjectGroupRmsNorm(gert::TilingParseContext* context)
{
    OP_LOGI(context, "TilingPrepare4FusedGatedInjectGroupRmsNorm running.");
    auto compileInfo = context->GetCompiledInfo<FusedGatedInjectGroupRmsNormCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    compileInfo->vecCoreNum = compileInfo->totalCoreNum;  // AIV 即本算子使用的向量核
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->totalUbSize);
    OP_LOGI(context, "Prepare: coreNum=%u vecCoreNum=%u ubSize=%lu", compileInfo->totalCoreNum,
            compileInfo->vecCoreNum, compileInfo->totalUbSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedGatedInjectGroupRmsNorm)
    .Tiling(Tiling4FusedGatedInjectGroupRmsNorm)
    .TilingParse<FusedGatedInjectGroupRmsNormCompileInfo>(TilingPrepare4FusedGatedInjectGroupRmsNorm);
} // namespace optiling