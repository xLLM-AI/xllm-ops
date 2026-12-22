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
 * \file fused_gdn_conv_qkv_gate_tiling.cpp
 * \brief Host tiling for FusedGdnConvQkvGate (plain struct tiling, zero workspace).
 */

#include "fused_gdn_conv_qkv_gate_tiling.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace optiling {
namespace {

// Input indices, matching FusedGdnConvQkvGate OpDef.
constexpr size_t INPUT_QKV = 0;
constexpr size_t INPUT_CONV_WEIGHT = 1;
constexpr size_t INPUT_CONV_CACHE = 2;
constexpr size_t INPUT_CU_SEQLENS = 3;
constexpr size_t INPUT_CONV_READ_INDICES = 4;
constexpr size_t INPUT_CONV_WRITE_INDICES = 5;
constexpr size_t INPUT_INITIAL_STATE = 6;
constexpr size_t INPUT_A = 7;
constexpr size_t INPUT_B = 8;
constexpr size_t INPUT_A_LOG = 9;
constexpr size_t INPUT_DT_BIAS = 10;

// Attribute indices, matching FusedGdnConvQkvGate OpDef.
constexpr size_t ATTR_KEY_DIM = 0;
constexpr size_t ATTR_VALUE_DIM = 1;
constexpr size_t ATTR_COMPUTE_GATE = 2;
constexpr size_t ATTR_CACHE_COL_OFFSET = 3;

constexpr int64_t TOKEN_BLOCK = 32;
constexpr int64_t CHANNEL_WIDTH_64 = 64;
constexpr int64_t CHANNEL_WIDTH_128 = 128;
constexpr int64_t MAX_KERNEL_SIZE = 8;

inline int64_t CeilDiv(int64_t x, int64_t y)
{
    return (x + y - 1) / y;
}

struct FusedGdnConvQkvGateShapeInfo {
    int64_t numTokens = 0;
    int64_t numSeqs = 0;
    int64_t convDim = 0;
    int64_t kernelSize = 0;
    int64_t numCacheSlots = 0;
    int64_t cacheHist = 0;
    int64_t cacheStride = 0;
    int64_t numValueHeads = 0;
};

ge::graphStatus GetInputStorageShape(
    gert::TilingContext* context, size_t index, size_t expectedDim, const gert::Shape*& shape, const char* name)
{
    auto storageShape = context->GetInputShape(index);
    OP_CHECK_NULL_WITH_CONTEXT(context, storageShape);
    shape = &storageShape->GetStorageShape();
    OP_CHECK_IF(shape->GetDimNum() != expectedDim,
                OP_LOGE(context, "%s must be %zuD, but got %zuD.", name, expectedDim, shape->GetDimNum()),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetInputDtype(gert::TilingContext* context, size_t index, ge::DataType& dtype)
{
    auto desc = context->GetInputDesc(index);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    dtype = desc->GetDataType();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckInputDtype(
    gert::TilingContext* context, size_t index, ge::DataType expected, const char* name)
{
    ge::DataType dtype = ge::DT_UNDEFINED;
    OP_CHECK_IF(GetInputDtype(context, index, dtype) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "Get dtype of %s failed.", name), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dtype != expected,
                OP_LOGE(context, "%s dtype mismatch: expected %d, got %d.", name, static_cast<int>(expected),
                        static_cast<int>(dtype)),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ParseShapeInfo(gert::TilingContext* context, FusedGdnConvQkvGateShapeInfo& info)
{
    const gert::Shape* qkvShape = nullptr;
    const gert::Shape* convWeightShape = nullptr;
    const gert::Shape* convCacheShape = nullptr;
    const gert::Shape* cuSeqlensShape = nullptr;
    const gert::Shape* readIdxShape = nullptr;
    const gert::Shape* writeIdxShape = nullptr;
    const gert::Shape* initStateShape = nullptr;
    const gert::Shape* aShape = nullptr;
    const gert::Shape* bShape = nullptr;
    const gert::Shape* aLogShape = nullptr;
    const gert::Shape* dtBiasShape = nullptr;

    if (GetInputStorageShape(context, INPUT_QKV, 2, qkvShape, "qkv") != ge::GRAPH_SUCCESS ||
        GetInputStorageShape(context, INPUT_CONV_WEIGHT, 2, convWeightShape, "conv_weight") != ge::GRAPH_SUCCESS ||
        GetInputStorageShape(context, INPUT_CONV_CACHE, 3, convCacheShape, "conv_cache") != ge::GRAPH_SUCCESS ||
        GetInputStorageShape(context, INPUT_CU_SEQLENS, 1, cuSeqlensShape, "cu_seqlens") != ge::GRAPH_SUCCESS ||
        GetInputStorageShape(context, INPUT_CONV_READ_INDICES, 1, readIdxShape, "conv_read_indices") !=
            ge::GRAPH_SUCCESS ||
        GetInputStorageShape(context, INPUT_CONV_WRITE_INDICES, 1, writeIdxShape, "conv_write_indices") !=
            ge::GRAPH_SUCCESS ||
        GetInputStorageShape(context, INPUT_INITIAL_STATE, 1, initStateShape, "initial_state") != ge::GRAPH_SUCCESS ||
        GetInputStorageShape(context, INPUT_A, 2, aShape, "a") != ge::GRAPH_SUCCESS ||
        GetInputStorageShape(context, INPUT_B, 2, bShape, "b") != ge::GRAPH_SUCCESS ||
        GetInputStorageShape(context, INPUT_A_LOG, 1, aLogShape, "a_log") != ge::GRAPH_SUCCESS ||
        GetInputStorageShape(context, INPUT_DT_BIAS, 1, dtBiasShape, "dt_bias") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    info.numTokens = qkvShape->GetDim(0);
    info.convDim = qkvShape->GetDim(1);
    info.kernelSize = convWeightShape->GetDim(0);
    const int64_t weightConvDim = convWeightShape->GetDim(1);
    info.numCacheSlots = convCacheShape->GetDim(0);
    info.cacheHist = convCacheShape->GetDim(1);
    info.cacheStride = convCacheShape->GetDim(2);
    const int64_t cuSeqlensDim = cuSeqlensShape->GetDim(0);
    info.numSeqs = cuSeqlensDim - 1;
    info.numValueHeads = aShape->GetDim(1);

    OP_CHECK_IF(info.numTokens < 0, OP_LOGE(context, "qkv dim0 (num_tokens) must be >= 0, got %ld.", info.numTokens),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(info.convDim <= 0, OP_LOGE(context, "conv_dim must be positive, got %ld.", info.convDim),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(weightConvDim != info.convDim,
                OP_LOGE(context, "conv_weight dim1 (%ld) must equal qkv dim1 conv_dim (%ld).", weightConvDim, info.convDim),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(info.kernelSize < 1 || info.kernelSize > MAX_KERNEL_SIZE,
                OP_LOGE(context, "kernel_size must be in [1, %ld], got %ld.", MAX_KERNEL_SIZE, info.kernelSize),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(info.numCacheSlots < 0, OP_LOGE(context, "conv_cache dim0 must be >= 0, got %ld.", info.numCacheSlots),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(info.cacheHist < info.kernelSize - 1,
                OP_LOGE(context, "cache_hist (%ld) must be >= kernel_size - 1 (%ld).", info.cacheHist,
                        info.kernelSize - 1),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(info.cacheStride < 0, OP_LOGE(context, "cache_stride must be >= 0, got %ld.", info.cacheStride),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(cuSeqlensDim < 1,
                OP_LOGE(context, "cu_seqlens must have shape [num_seqs + 1] with at least 1 element, got dim %ld.",
                        cuSeqlensDim),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(info.numSeqs < 0, OP_LOGE(context, "num_seqs must be >= 0, got %ld.", info.numSeqs),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(readIdxShape->GetDim(0) != info.numSeqs,
                OP_LOGE(context, "conv_read_indices dim0 (%ld) must equal num_seqs (%ld).", readIdxShape->GetDim(0),
                        info.numSeqs),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(writeIdxShape->GetDim(0) != info.numSeqs,
                OP_LOGE(context, "conv_write_indices dim0 (%ld) must equal num_seqs (%ld).", writeIdxShape->GetDim(0),
                        info.numSeqs),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(initStateShape->GetDim(0) != info.numSeqs,
                OP_LOGE(context, "initial_state dim0 (%ld) must equal num_seqs (%ld).", initStateShape->GetDim(0),
                        info.numSeqs),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(aShape->GetDim(0) != info.numTokens,
                OP_LOGE(context, "a dim0 (%ld) must equal qkv dim0 num_tokens (%ld).", aShape->GetDim(0), info.numTokens),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(bShape->GetDim(0) != aShape->GetDim(0) || bShape->GetDim(1) != aShape->GetDim(1),
                OP_LOGE(context, "b shape [%ld, %ld] must equal a shape [%ld, %ld].", bShape->GetDim(0),
                        bShape->GetDim(1), aShape->GetDim(0), aShape->GetDim(1)),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(info.numValueHeads < 0,
                OP_LOGE(context, "num_value_heads must be >= 0, got %ld.", info.numValueHeads),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(aLogShape->GetDim(0) != info.numValueHeads,
                OP_LOGE(context, "a_log dim0 (%ld) must equal num_value_heads (%ld).", aLogShape->GetDim(0),
                        info.numValueHeads),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dtBiasShape->GetDim(0) != info.numValueHeads,
                OP_LOGE(context, "dt_bias dim0 (%ld) must equal num_value_heads (%ld).", dtBiasShape->GetDim(0),
                        info.numValueHeads),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckInputDtypes(gert::TilingContext* context, uint64_t& tilingKey)
{
    ge::DataType mainDtype = ge::DT_UNDEFINED;
    if (GetInputDtype(context, INPUT_QKV, mainDtype) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "Get dtype of qkv failed.");
        return ge::GRAPH_FAILED;
    }
    switch (mainDtype) {
        case ge::DT_FLOAT16:
            tilingKey = FUSED_GDN_CONV_QKV_GATE_TILING_KEY_FP16;
            break;
        case ge::DT_FLOAT:
            tilingKey = FUSED_GDN_CONV_QKV_GATE_TILING_KEY_FP32;
            break;
        case ge::DT_BF16:
            tilingKey = FUSED_GDN_CONV_QKV_GATE_TILING_KEY_BF16;
            break;
        default:
            OP_LOGE(context, "qkv dtype %d is not supported, only FLOAT16/FLOAT32/BF16 are supported.",
                    static_cast<int>(mainDtype));
            return ge::GRAPH_FAILED;
    }

    if (CheckInputDtype(context, INPUT_CONV_WEIGHT, mainDtype, "conv_weight") != ge::GRAPH_SUCCESS ||
        CheckInputDtype(context, INPUT_CONV_CACHE, mainDtype, "conv_cache") != ge::GRAPH_SUCCESS ||
        CheckInputDtype(context, INPUT_CU_SEQLENS, ge::DT_INT32, "cu_seqlens") != ge::GRAPH_SUCCESS ||
        CheckInputDtype(context, INPUT_CONV_READ_INDICES, ge::DT_INT32, "conv_read_indices") != ge::GRAPH_SUCCESS ||
        CheckInputDtype(context, INPUT_CONV_WRITE_INDICES, ge::DT_INT32, "conv_write_indices") != ge::GRAPH_SUCCESS ||
        CheckInputDtype(context, INPUT_INITIAL_STATE, ge::DT_BOOL, "initial_state") != ge::GRAPH_SUCCESS ||
        CheckInputDtype(context, INPUT_A, mainDtype, "a") != ge::GRAPH_SUCCESS ||
        CheckInputDtype(context, INPUT_B, mainDtype, "b") != ge::GRAPH_SUCCESS ||
        CheckInputDtype(context, INPUT_A_LOG, ge::DT_FLOAT, "a_log") != ge::GRAPH_SUCCESS ||
        CheckInputDtype(context, INPUT_DT_BIAS, ge::DT_FLOAT, "dt_bias") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ParseAttrs(
    gert::TilingContext* context, int64_t& keyDim, int64_t& valueDim, bool& computeGate, int64_t& cacheColOffset)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const int64_t* keyDimPtr = attrs->GetAttrPointer<int64_t>(ATTR_KEY_DIM);
    const int64_t* valueDimPtr = attrs->GetAttrPointer<int64_t>(ATTR_VALUE_DIM);
    OP_CHECK_NULL_WITH_CONTEXT(context, keyDimPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, valueDimPtr);
    keyDim = *keyDimPtr;
    valueDim = *valueDimPtr;

    const bool* computeGatePtr = attrs->GetAttrPointer<bool>(ATTR_COMPUTE_GATE);
    const int64_t* cacheColOffsetPtr = attrs->GetAttrPointer<int64_t>(ATTR_CACHE_COL_OFFSET);
    computeGate = (computeGatePtr != nullptr) ? *computeGatePtr : true;
    cacheColOffset = (cacheColOffsetPtr != nullptr) ? *cacheColOffsetPtr : 0;
    return ge::GRAPH_SUCCESS;
}

} // namespace

ge::graphStatus TilingFusedGdnConvQkvGate(gert::TilingContext* context)
{
    OP_LOGI(context, "Enter TilingFusedGdnConvQkvGate");

    FusedGdnConvQkvGateShapeInfo shapeInfo;
    OP_CHECK_IF(ParseShapeInfo(context, shapeInfo) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "Parse/validate input shapes failed."), return ge::GRAPH_FAILED);

    uint64_t tilingKey = 0;
    OP_CHECK_IF(CheckInputDtypes(context, tilingKey) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "Validate input dtypes failed."), return ge::GRAPH_FAILED);

    int64_t keyDim = 0;
    int64_t valueDim = 0;
    bool computeGate = true;
    int64_t cacheColOffset = 0;
    OP_CHECK_IF(ParseAttrs(context, keyDim, valueDim, computeGate, cacheColOffset) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "Parse attrs failed."), return ge::GRAPH_FAILED);

    OP_CHECK_IF(keyDim <= 0 || valueDim <= 0,
                OP_LOGE(context, "key_dim (%ld) and value_dim (%ld) must be positive.", keyDim, valueDim),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(2 * keyDim + valueDim != shapeInfo.convDim,
                OP_LOGE(context, "2 * key_dim + value_dim (%ld) must equal conv_dim (%ld).", 2 * keyDim + valueDim,
                        shapeInfo.convDim),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(cacheColOffset < 0,
                OP_LOGE(context, "cache_col_offset must be >= 0, got %ld.", cacheColOffset),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(cacheColOffset + shapeInfo.convDim > shapeInfo.cacheStride,
                OP_LOGE(context, "cache_col_offset + conv_dim (%ld) must be <= cache_stride (%ld).",
                        cacheColOffset + shapeInfo.convDim, shapeInfo.cacheStride),
                return ge::GRAPH_FAILED);

    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t aivCoreNum = ascendcPlatform.GetCoreNumAiv();
    if (aivCoreNum == 0) {
        OP_LOGI(context, "GetCoreNumAiv returned 0, fall back to 1.");
        aivCoreNum = 1;
    }

    FusedGdnConvQkvGateTilingData* tiling = context->GetTilingData<FusedGdnConvQkvGateTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    std::memset(tiling, 0, sizeof(FusedGdnConvQkvGateTilingData));

    // Channel width heuristic: 64 for tiny batches (more parallelism), 128 otherwise.
    const int64_t tiles128 =
        2 * CeilDiv(keyDim, CHANNEL_WIDTH_128) + CeilDiv(valueDim, CHANNEL_WIDTH_128);
    const int64_t coreThreshold = std::max<int64_t>(1, static_cast<int64_t>(aivCoreNum) / 2);
    const int64_t channelWidth =
        (shapeInfo.numSeqs * tiles128 < coreThreshold) ? CHANNEL_WIDTH_64 : CHANNEL_WIDTH_128;

    const int64_t numTilesQ = CeilDiv(keyDim, channelWidth);
    const int64_t numTilesK = CeilDiv(keyDim, channelWidth);
    const int64_t numTilesV = CeilDiv(valueDim, channelWidth);
    const int64_t numChannelTiles = numTilesQ + numTilesK + numTilesV;

    const bool isEmpty = (shapeInfo.numTokens == 0 || shapeInfo.numSeqs == 0);
    int64_t blockDim = std::min<int64_t>(
        static_cast<int64_t>(aivCoreNum), std::max<int64_t>(shapeInfo.numSeqs * numChannelTiles, 1));
    if (isEmpty) {
        blockDim = 1;
    }

    tiling->numTokens = shapeInfo.numTokens;
    tiling->numSeqs = shapeInfo.numSeqs;
    tiling->keyDim = keyDim;
    tiling->valueDim = valueDim;
    tiling->convDim = shapeInfo.convDim;
    tiling->kernelSize = shapeInfo.kernelSize;
    tiling->hist = shapeInfo.kernelSize - 1;
    tiling->cacheHist = shapeInfo.cacheHist;
    tiling->cacheStride = shapeInfo.cacheStride;
    tiling->cacheColOffset = cacheColOffset;
    tiling->numCacheSlots = shapeInfo.numCacheSlots;
    tiling->numValueHeads = shapeInfo.numValueHeads;
    tiling->computeGate = computeGate ? 1 : 0;
    tiling->channelWidth = channelWidth;
    tiling->tokenBlock = TOKEN_BLOCK;
    tiling->numTilesQ = numTilesQ;
    tiling->numTilesK = numTilesK;
    tiling->numTilesV = numTilesV;
    tiling->numChannelTiles = numChannelTiles;
    tiling->blockDim = blockDim;

    auto rawTilingData = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTilingData);
    OP_CHECK_IF(rawTilingData->GetCapacity() < sizeof(FusedGdnConvQkvGateTilingData),
                OP_LOGE(context, "raw tiling capacity %zu is smaller than tiling struct size %zu.",
                        rawTilingData->GetCapacity(), sizeof(FusedGdnConvQkvGateTilingData)),
                return ge::GRAPH_FAILED);
    rawTilingData->SetDataSize(sizeof(FusedGdnConvQkvGateTilingData));

    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaceSizes);
    workspaceSizes[0] = 0;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetTilingKey(tilingKey);

    OP_LOGI(context,
            "Tiling result: tilingKey[%llu], numTokens[%ld], numSeqs[%ld], keyDim[%ld], valueDim[%ld], "
            "convDim[%ld], kernelSize[%ld], hist[%ld], cacheHist[%ld], cacheStride[%ld], cacheColOffset[%ld], "
            "numCacheSlots[%ld], numValueHeads[%ld], computeGate[%ld], channelWidth[%ld], tokenBlock[%ld], "
            "numChannelTiles[%ld], blockDim[%ld], aivCoreNum[%u].",
            static_cast<unsigned long long>(tilingKey), tiling->numTokens, tiling->numSeqs, tiling->keyDim,
            tiling->valueDim, tiling->convDim, tiling->kernelSize, tiling->hist, tiling->cacheHist,
            tiling->cacheStride, tiling->cacheColOffset, tiling->numCacheSlots, tiling->numValueHeads,
            tiling->computeGate, tiling->channelWidth, tiling->tokenBlock, tiling->numChannelTiles, tiling->blockDim,
            aivCoreNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingParseFusedGdnConvQkvGate(gert::TilingParseContext* context)
{
    OP_LOGD(context, "Enter TilingParseFusedGdnConvQkvGate.");
    auto compileInfo = context->GetCompiledInfo<FusedGdnConvQkvGateCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedGdnConvQkvGate)
    .Tiling(TilingFusedGdnConvQkvGate)
    .TilingParse<FusedGdnConvQkvGateCompileInfo>(TilingParseFusedGdnConvQkvGate);

} // namespace optiling
