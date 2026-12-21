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
 * \file fused_gdn_conv_qkv_gate_tiling.cpp
 * \brief Tiling for FusedGdnConvQkvGate (Ascend 910_93 / arch32).
 */
#include "fused_gdn_conv_qkv_gate_tiling.h"

#include <cstring>

#include "op_common/log/log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

constexpr size_t IN_QKV = 0;
constexpr size_t IN_CONV_WEIGHT = 1;
constexpr size_t IN_CONV_CACHE = 2;
constexpr size_t IN_CU_SEQLENS = 3;
constexpr size_t IN_READ_INDICES = 4;
constexpr size_t IN_WRITE_INDICES = 5;
constexpr size_t IN_INITIAL_STATE = 6;
constexpr size_t IN_A = 7;
constexpr size_t IN_B = 8;
constexpr size_t IN_A_LOG = 9;
constexpr size_t IN_DT_BIAS = 10;
constexpr size_t OUT_Q = 0;
constexpr size_t OUT_K = 1;
constexpr size_t OUT_V = 2;
constexpr size_t OUT_G = 3;
constexpr size_t OUT_BETA = 4;
constexpr size_t OUT_CACHE_OUT = 5;
constexpr size_t ATTR_KEY_DIM = 0;
constexpr size_t ATTR_VALUE_DIM = 1;
constexpr size_t ATTR_COMPUTE_GATE = 2;
constexpr size_t ATTR_CACHE_COL_OFFSET = 3;

constexpr int64_t INNER_DIM_LIMIT = 2147483647LL;
constexpr int64_t KERNEL_SIZE_MAX = 8;
constexpr int64_t NUM_WORKSPACE = 1;

inline int64_t CeilDiv(int64_t x, int64_t y)
{
    return (x + y - 1) / y;
}

inline bool IsFloatDtype(ge::DataType dtype)
{
    return dtype == ge::DT_BF16 || dtype == ge::DT_FLOAT16 || dtype == ge::DT_FLOAT;
}

ge::graphStatus CheckDtype(gert::TilingContext* context, ge::DataType* qkvDtype)
{
    auto qkvDesc = context->GetInputDesc(IN_QKV);
    OP_CHECK_NULL_WITH_CONTEXT(context, qkvDesc);
    const ge::DataType dtype = qkvDesc->GetDataType();
    OP_CHECK_IF(!IsFloatDtype(dtype), OP_LOGE(context, "FusedGdnConvQkvGate: qkv dtype not supported."),
                return ge::GRAPH_FAILED);
    *qkvDtype = dtype;

    const size_t sameDtypeIdx[] = {IN_CONV_WEIGHT, IN_CONV_CACHE, IN_A, IN_B};
    for (size_t idx : sameDtypeIdx) {
        auto desc = context->GetInputDesc(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        OP_CHECK_IF(desc->GetDataType() != dtype,
                    OP_LOGE(context, "FusedGdnConvQkvGate: input[%zu] dtype mismatch.", idx),
                    return ge::GRAPH_FAILED);
    }
    const size_t int32Idx[] = {IN_CU_SEQLENS, IN_READ_INDICES, IN_WRITE_INDICES};
    for (size_t idx : int32Idx) {
        auto desc = context->GetInputDesc(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        OP_CHECK_IF(desc->GetDataType() != ge::DT_INT32,
                    OP_LOGE(context, "FusedGdnConvQkvGate: input[%zu] must be INT32.", idx),
                    return ge::GRAPH_FAILED);
    }
    auto initDesc = context->GetInputDesc(IN_INITIAL_STATE);
    OP_CHECK_NULL_WITH_CONTEXT(context, initDesc);
    OP_CHECK_IF(initDesc->GetDataType() != ge::DT_BOOL,
                OP_LOGE(context, "FusedGdnConvQkvGate: initialState must be BOOL."), return ge::GRAPH_FAILED);
    const size_t fp32Idx[] = {IN_A_LOG, IN_DT_BIAS};
    for (size_t idx : fp32Idx) {
        auto desc = context->GetInputDesc(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        OP_CHECK_IF(desc->GetDataType() != ge::DT_FLOAT,
                    OP_LOGE(context, "FusedGdnConvQkvGate: input[%zu] must be FLOAT32.", idx),
                    return ge::GRAPH_FAILED);
    }
    const size_t outIdx[] = {OUT_Q, OUT_K, OUT_V, OUT_G, OUT_BETA, OUT_CACHE_OUT};
    for (size_t idx : outIdx) {
        auto desc = context->GetOutputDesc(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        OP_CHECK_IF(desc->GetDataType() != dtype,
                    OP_LOGE(context, "FusedGdnConvQkvGate: output[%zu] dtype mismatch.", idx),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckShapeAndAttrs(gert::TilingContext* context, FusedGdnConvQkvGateTilingData* td)
{
    auto qkvShapePtr = context->GetInputShape(IN_QKV);
    auto weightShapePtr = context->GetInputShape(IN_CONV_WEIGHT);
    auto cacheShapePtr = context->GetInputShape(IN_CONV_CACHE);
    auto cuShapePtr = context->GetInputShape(IN_CU_SEQLENS);
    auto readShapePtr = context->GetInputShape(IN_READ_INDICES);
    auto writeShapePtr = context->GetInputShape(IN_WRITE_INDICES);
    auto initShapePtr = context->GetInputShape(IN_INITIAL_STATE);
    auto aShapePtr = context->GetInputShape(IN_A);
    auto bShapePtr = context->GetInputShape(IN_B);
    auto aLogShapePtr = context->GetInputShape(IN_A_LOG);
    auto dtBiasShapePtr = context->GetInputShape(IN_DT_BIAS);
    OP_CHECK_NULL_WITH_CONTEXT(context, qkvShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, weightShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, cacheShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, cuShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, readShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, writeShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, initShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, aShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, bShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, aLogShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, dtBiasShapePtr);

    const gert::Shape& qkvShape = qkvShapePtr->GetStorageShape();
    const gert::Shape& weightShape = weightShapePtr->GetStorageShape();
    const gert::Shape& cacheShape = cacheShapePtr->GetStorageShape();
    const gert::Shape& cuShape = cuShapePtr->GetStorageShape();
    const gert::Shape& readShape = readShapePtr->GetStorageShape();
    const gert::Shape& writeShape = writeShapePtr->GetStorageShape();
    const gert::Shape& initShape = initShapePtr->GetStorageShape();
    const gert::Shape& aShape = aShapePtr->GetStorageShape();
    const gert::Shape& bShape = bShapePtr->GetStorageShape();
    const gert::Shape& aLogShape = aLogShapePtr->GetStorageShape();
    const gert::Shape& dtBiasShape = dtBiasShapePtr->GetStorageShape();

    OP_CHECK_IF(qkvShape.GetDimNum() != 2, OP_LOGE(context, "qkv rank must be 2."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(weightShape.GetDimNum() != 2, OP_LOGE(context, "convWeight rank must be 2."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(cacheShape.GetDimNum() != 3, OP_LOGE(context, "convCache rank must be 3."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(cuShape.GetDimNum() != 1, OP_LOGE(context, "cuSeqlens rank must be 1."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(readShape.GetDimNum() != 1, OP_LOGE(context, "convReadIndices rank must be 1."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(writeShape.GetDimNum() != 1, OP_LOGE(context, "convWriteIndices rank must be 1."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(initShape.GetDimNum() != 1, OP_LOGE(context, "initialState rank must be 1."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(aShape.GetDimNum() != 2, OP_LOGE(context, "a rank must be 2."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(bShape.GetDimNum() != 2, OP_LOGE(context, "b rank must be 2."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(aLogShape.GetDimNum() != 1, OP_LOGE(context, "aLog rank must be 1."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dtBiasShape.GetDimNum() != 1, OP_LOGE(context, "dtBias rank must be 1."), return ge::GRAPH_FAILED);

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* keyDimPtr = attrs->GetAttrPointer<int64_t>(ATTR_KEY_DIM);
    const int64_t* valueDimPtr = attrs->GetAttrPointer<int64_t>(ATTR_VALUE_DIM);
    const bool* computeGatePtr = attrs->GetAttrPointer<bool>(ATTR_COMPUTE_GATE);
    const int64_t* cacheColOffsetPtr = attrs->GetAttrPointer<int64_t>(ATTR_CACHE_COL_OFFSET);
    OP_CHECK_NULL_WITH_CONTEXT(context, keyDimPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, valueDimPtr);
    const int64_t keyDim = *keyDimPtr;
    const int64_t valueDim = *valueDimPtr;
    const bool computeGate = (computeGatePtr == nullptr) ? true : *computeGatePtr;
    const int64_t cacheColOffset = (cacheColOffsetPtr == nullptr) ? 0 : *cacheColOffsetPtr;

    OP_CHECK_IF(keyDim <= 0 || keyDim > INNER_DIM_LIMIT, OP_LOGE(context, "keyDim out of range."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(valueDim <= 0 || valueDim > INNER_DIM_LIMIT, OP_LOGE(context, "valueDim out of range."),
                return ge::GRAPH_FAILED);
    const int64_t convDim = 2 * keyDim + valueDim;
    OP_CHECK_IF(qkvShape.GetDim(1) != convDim, OP_LOGE(context, "qkv dim1 != 2*keyDim+valueDim."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(convDim > INNER_DIM_LIMIT, OP_LOGE(context, "convDim exceeds int32 limit."),
                return ge::GRAPH_FAILED);

    const int64_t numTokens = qkvShape.GetDim(0);
    const int64_t kernelSize = weightShape.GetDim(0);
    OP_CHECK_IF(weightShape.GetDim(1) != convDim, OP_LOGE(context, "convWeight dim1 != convDim."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(kernelSize < 1 || kernelSize > KERNEL_SIZE_MAX, OP_LOGE(context, "kernel_size out of [1, 8]."),
                return ge::GRAPH_FAILED);

    const int64_t numCacheSlots = cacheShape.GetDim(0);
    const int64_t cacheHist = cacheShape.GetDim(1);
    const int64_t cacheStride = cacheShape.GetDim(2);
    OP_CHECK_IF(cacheHist < kernelSize - 1, OP_LOGE(context, "cache_hist < kernel_size - 1."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(cacheColOffset < 0, OP_LOGE(context, "cache_col_offset must be non-negative."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(cacheColOffset + convDim > cacheStride,
                OP_LOGE(context, "cache_col_offset + conv_dim > cache_stride."), return ge::GRAPH_FAILED);

    const int64_t numSeqs = cuShape.GetDim(0) - 1;
    OP_CHECK_IF(numSeqs < 0, OP_LOGE(context, "cuSeqlens must have at least 1 element."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(readShape.GetDim(0) != numSeqs, OP_LOGE(context, "convReadIndices length != numSeqs."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(writeShape.GetDim(0) != numSeqs, OP_LOGE(context, "convWriteIndices length != numSeqs."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(initShape.GetDim(0) != numSeqs, OP_LOGE(context, "initialState length != numSeqs."),
                return ge::GRAPH_FAILED);

    const int64_t numValueHeads = aShape.GetDim(1);
    OP_CHECK_IF(numValueHeads < 0, OP_LOGE(context, "numValueHeads must be non-negative."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(aShape.GetDim(0) != numTokens, OP_LOGE(context, "a dim0 != numTokens."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(bShape.GetDim(0) != numTokens || bShape.GetDim(1) != numValueHeads,
                OP_LOGE(context, "b shape mismatch with a."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(aLogShape.GetDim(0) != numValueHeads, OP_LOGE(context, "aLog length != numValueHeads."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dtBiasShape.GetDim(0) != numValueHeads, OP_LOGE(context, "dtBias length != numValueHeads."),
                return ge::GRAPH_FAILED);

    // Output shape checks.
    const int64_t expectedOutDims[] = {2, 2, 2, 2, 2, 3};
    const int64_t expectedOutD1[] = {keyDim, keyDim, valueDim, numValueHeads, numValueHeads, cacheHist};
    const int64_t expectedOutD2[] = {0, 0, 0, 0, 0, cacheStride};
    const int64_t expectedOutD0[] = {numTokens, numTokens, numTokens, numTokens, numTokens, numCacheSlots};
    for (size_t i = 0; i < 6; ++i) {
        auto outShapePtr = context->GetOutputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outShapePtr);
        const gert::Shape& outShape = outShapePtr->GetStorageShape();
        OP_CHECK_IF(static_cast<int64_t>(outShape.GetDimNum()) != expectedOutDims[i],
                    OP_LOGE(context, "output[%zu] rank mismatch.", i), return ge::GRAPH_FAILED);
        OP_CHECK_IF(outShape.GetDim(0) != expectedOutD0[i] || outShape.GetDim(1) != expectedOutD1[i] ||
                        (expectedOutDims[i] == 3 && outShape.GetDim(2) != expectedOutD2[i]),
                    OP_LOGE(context, "output[%zu] shape mismatch.", i), return ge::GRAPH_FAILED);
    }

    td->numTokens = numTokens;
    td->numSeqs = numSeqs;
    td->keyDim = keyDim;
    td->valueDim = valueDim;
    td->convDim = convDim;
    td->kernelSize = kernelSize;
    td->cacheHist = cacheHist;
    td->cacheStride = cacheStride;
    td->numCacheSlots = numCacheSlots;
    td->cacheColOffset = cacheColOffset;
    td->numValueHeads = numValueHeads;
    td->computeGate = computeGate ? 1 : 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t* ubSize, int64_t* coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    const int64_t aivNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(aivNum <= 0, OP_LOGE(context, "FusedGdnConvQkvGate: invalid AIV core num."),
                return ge::GRAPH_FAILED);
    uint64_t ub = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    OP_CHECK_IF(ub == 0, OP_LOGE(context, "FusedGdnConvQkvGate: invalid UB size."), return ge::GRAPH_FAILED);
    *coreNum = aivNum;
    *ubSize = ub;
    return ge::GRAPH_SUCCESS;
}

} // namespace

ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, &ubSize, &coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "FusedGdnConvQkvGate: GetPlatformInfo failed."), return ge::GRAPH_FAILED);

    ge::DataType qkvDtype = ge::DT_BF16;
    OP_CHECK_IF(CheckDtype(context, &qkvDtype) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "FusedGdnConvQkvGate: dtype check failed."), return ge::GRAPH_FAILED);

    FusedGdnConvQkvGateTilingData* tiling = context->GetTilingData<FusedGdnConvQkvGateTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(FusedGdnConvQkvGateTilingData), 0, sizeof(FusedGdnConvQkvGateTilingData)) !=
                    EOK,
                OP_LOGE(context, "FusedGdnConvQkvGate: memset tiling data failed."), return ge::GRAPH_FAILED);

    OP_CHECK_IF(CheckShapeAndAttrs(context, tiling) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "FusedGdnConvQkvGate: shape/attr check failed."), return ge::GRAPH_FAILED);

    uint32_t tilingKey = DTYPE_KEY_BF16;
    if (qkvDtype == ge::DT_FLOAT16) {
        tilingKey = DTYPE_KEY_FP16;
    } else if (qkvDtype == ge::DT_FLOAT) {
        tilingKey = DTYPE_KEY_FP32;
    }
    tiling->tilingKey = static_cast<int32_t>(tilingKey);

    const int64_t numTokens = tiling->numTokens;
    const int64_t numSeqs = tiling->numSeqs;
    const int64_t numValueHeads = tiling->numValueHeads;
    const bool computeGate = tiling->computeGate != 0;

    tiling->tileCols = TILE_COLS;
    tiling->rowsPerBlock = ROWS_PER_BLOCK;
    tiling->gateRows = GATE_ROWS;
    tiling->gateTileCols = GATE_TILE_COLS;

    const int64_t numColTilesQ = CeilDiv(tiling->keyDim, TILE_COLS);
    const int64_t numColTilesK = CeilDiv(tiling->keyDim, TILE_COLS);
    const int64_t numColTilesV = CeilDiv(tiling->valueDim, TILE_COLS);
    tiling->numColTilesQ = numColTilesQ;
    tiling->numColTilesK = numColTilesK;
    tiling->numColTilesV = numColTilesV;
    tiling->numColTiles = numColTilesQ + numColTilesK + numColTilesV;

    const int64_t gateTasks = (computeGate && numValueHeads > 0) ? CeilDiv(numTokens, GATE_ROWS) : 0;
    const int64_t nbBound = numSeqs + numTokens / ROWS_PER_BLOCK;
    int64_t totalTasksBound = nbBound * tiling->numColTiles + gateTasks;
    if (totalTasksBound < 1) {
        totalTasksBound = 1;
    }
    int64_t blockDim = (totalTasksBound < coreNum) ? totalTasksBound : coreNum;
    if (blockDim < 1) {
        blockDim = 1;
    }
    tiling->blockDim = blockDim;

    size_t* ws = context->GetWorkspaceSizes(NUM_WORKSPACE);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = 0;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParse(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<FusedGdnConvQkvGateCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->totalUbSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedGdnConvQkvGate).Tiling(TilingFunc).TilingParse<FusedGdnConvQkvGateCompileInfo>(TilingParse);

} // namespace optiling
