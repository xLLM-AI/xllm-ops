/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "fused_gdn_conv_qkv_gate_tiling.h"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <vector>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/error_log.h"

namespace optiling {

namespace {

constexpr int64_t kMaxConvKernelSize = 8;
constexpr int64_t kMaxNumValueHeads = 2048;
constexpr int64_t kDefaultChanBlock = 128;   // channels per conv work item
constexpr int64_t kDefaultSegLen = 256;      // tokens per conv work item
constexpr int64_t kGateBlockElems = 2048;    // rows * heads per gate work item

inline int64_t CeilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

ge::graphStatus CheckInputShapes(gert::TilingContext *context, int64_t &numTokens, int64_t &numSeqs,
    int64_t &convDim, int64_t &kernelSize, int64_t &numValueHeads, int64_t cacheColOffset, int64_t keyDim,
    int64_t valueDim)
{
    const gert::StorageShape *qkv = context->GetInputShape(0);
    const gert::StorageShape *weight = context->GetInputShape(1);
    const gert::StorageShape *cache = context->GetInputShape(2);
    const gert::StorageShape *cu = context->GetInputShape(3);
    const gert::StorageShape *ri = context->GetInputShape(4);
    const gert::StorageShape *wi = context->GetInputShape(5);
    const gert::StorageShape *ini = context->GetInputShape(6);
    const gert::StorageShape *a = context->GetInputShape(7);
    const gert::StorageShape *b = context->GetInputShape(8);
    const gert::StorageShape *aLog = context->GetInputShape(9);
    const gert::StorageShape *dtBias = context->GetInputShape(10);
    if (qkv == nullptr || weight == nullptr || cache == nullptr || cu == nullptr || ri == nullptr || wi == nullptr ||
        ini == nullptr || a == nullptr || b == nullptr || aLog == nullptr || dtBias == nullptr) {
        OP_LOGE("FusedGdnConvQkvGate", "Input shape is null.");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &qkvS = qkv->GetStorageShape();
    const gert::Shape &weightS = weight->GetStorageShape();
    const gert::Shape &cacheS = cache->GetStorageShape();
    const gert::Shape &cuS = cu->GetStorageShape();
    const gert::Shape &riS = ri->GetStorageShape();
    const gert::Shape &wiS = wi->GetStorageShape();
    const gert::Shape &iniS = ini->GetStorageShape();
    const gert::Shape &aS = a->GetStorageShape();
    const gert::Shape &bS = b->GetStorageShape();
    const gert::Shape &aLogS = aLog->GetStorageShape();
    const gert::Shape &dtBiasS = dtBias->GetStorageShape();
    if (qkvS.GetDimNum() != 2 || weightS.GetDimNum() != 2 || cacheS.GetDimNum() != 3 || cuS.GetDimNum() != 1 ||
        riS.GetDimNum() != 1 || wiS.GetDimNum() != 1 || iniS.GetDimNum() != 1 || aS.GetDimNum() != 2 ||
        bS.GetDimNum() != 2 || aLogS.GetDimNum() != 1 || dtBiasS.GetDimNum() != 1) {
        OP_LOGE("FusedGdnConvQkvGate", "Unexpected input rank.");
        return ge::GRAPH_FAILED;
    }
    numTokens = qkvS.GetDim(0);
    numSeqs = cuS.GetDim(0) - 1;
    kernelSize = weightS.GetDim(0);
    numValueHeads = aS.GetDim(1);
    if (numSeqs < 0 || numTokens < 0) {
        OP_LOGE("FusedGdnConvQkvGate", "num_tokens/num_seqs must be non-negative.");
        return ge::GRAPH_FAILED;
    }
    if (kernelSize < 1 || kernelSize > kMaxConvKernelSize) {
        OP_LOGE("FusedGdnConvQkvGate", "conv kernel size must be in [1, %ld], got %ld.", (long)kMaxConvKernelSize,
            (long)kernelSize);
        return ge::GRAPH_FAILED;
    }
    if (keyDim < 1 || valueDim < 1) {
        OP_LOGE("FusedGdnConvQkvGate", "key_dim and value_dim must be positive.");
        return ge::GRAPH_FAILED;
    }
    // Form 2*key_dim + value_dim only after proving the sum cannot overflow.
    if (keyDim > (INT64_MAX - valueDim) / 2) {
        OP_LOGE("FusedGdnConvQkvGate", "2*key_dim + value_dim overflows int64, key_dim=%ld, value_dim=%ld.",
            (long)keyDim, (long)valueDim);
        return ge::GRAPH_FAILED;
    }
    convDim = 2 * keyDim + valueDim;
    // cache_col_offset selects the cache column window; reject negative
    // offsets here, before any cache address math, and bound the window with
    // subtraction because the sum form can overflow int64.
    if (cacheColOffset < 0) {
        OP_LOGE("FusedGdnConvQkvGate", "cache_col_offset must be non-negative, got %ld.", (long)cacheColOffset);
        return ge::GRAPH_FAILED;
    }
    if (cacheColOffset > cacheS.GetDim(2) || convDim > cacheS.GetDim(2) - cacheColOffset) {
        OP_LOGE("FusedGdnConvQkvGate", "conv_cache dim2 (%ld) too small for cache_col_offset (%ld) + conv_dim (%ld).",
            (long)cacheS.GetDim(2), (long)cacheColOffset, (long)convDim);
        return ge::GRAPH_FAILED;
    }
    if (weightS.GetDim(1) != convDim || qkvS.GetDim(1) != convDim) {
        OP_LOGE("FusedGdnConvQkvGate", "qkv/conv_weight last dim must equal 2*key_dim + value_dim = %ld.",
            (long)convDim);
        return ge::GRAPH_FAILED;
    }
    // kernel_size is already validated in [1, kMaxConvKernelSize], so the
    // subtraction form cannot underflow; the sum form could overflow.
    if (kernelSize - 1 > cacheS.GetDim(1)) {
        OP_LOGE("FusedGdnConvQkvGate", "conv_cache dim1 (%ld) must be >= kernel_size - 1 (%ld).",
            (long)cacheS.GetDim(1), (long)(kernelSize - 1));
        return ge::GRAPH_FAILED;
    }
    if (riS.GetDim(0) != numSeqs || wiS.GetDim(0) != numSeqs || iniS.GetDim(0) != numSeqs) {
        OP_LOGE("FusedGdnConvQkvGate", "index tensors must have num_seqs = %ld elements.", (long)numSeqs);
        return ge::GRAPH_FAILED;
    }
    if (numValueHeads < 1 || numValueHeads > kMaxNumValueHeads) {
        OP_LOGE("FusedGdnConvQkvGate", "num_value_heads must be in [1, %ld], got %ld.", (long)kMaxNumValueHeads,
            (long)numValueHeads);
        return ge::GRAPH_FAILED;
    }
    if (aS.GetDim(0) != numTokens || bS.GetDim(0) != numTokens || bS.GetDim(1) != numValueHeads ||
        aLogS.GetDim(0) != numValueHeads || dtBiasS.GetDim(0) != numValueHeads) {
        OP_LOGE("FusedGdnConvQkvGate", "a/b/a_log/dt_bias shapes mismatch.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

}  // namespace

static ge::graphStatus FusedGdnConvQkvGateTilingFunc(gert::TilingContext *context)
{
    const auto *attrs = context->GetAttrs();
    const int64_t *keyDimPtr = attrs != nullptr ? attrs->GetAttrPointer<int64_t>(0) : nullptr;
    const int64_t *valueDimPtr = attrs != nullptr ? attrs->GetAttrPointer<int64_t>(1) : nullptr;
    const bool *computeGatePtr = attrs != nullptr ? attrs->GetAttrPointer<bool>(2) : nullptr;
    const int64_t *colOffsetPtr = attrs != nullptr ? attrs->GetAttrPointer<int64_t>(3) : nullptr;
    if (keyDimPtr == nullptr || valueDimPtr == nullptr) {
        OP_LOGE("FusedGdnConvQkvGate", "key_dim/value_dim attrs are required.");
        return ge::GRAPH_FAILED;
    }
    const int64_t keyDim = *keyDimPtr;
    const int64_t valueDim = *valueDimPtr;
    const bool computeGate = computeGatePtr != nullptr ? *computeGatePtr : true;
    const int64_t cacheColOffset = colOffsetPtr != nullptr ? *colOffsetPtr : 0;

    int64_t numTokens = 0;
    int64_t numSeqs = 0;
    int64_t convDim = 0;
    int64_t kernelSize = 0;
    int64_t numValueHeads = 0;
    if (CheckInputShapes(context, numTokens, numSeqs, convDim, kernelSize, numValueHeads, cacheColOffset, keyDim,
        valueDim) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // Dtype consistency: every float tensor must share the qkv dtype so the
    // single-dtype kernel template covers all of them.
    const ge::DataType qkvDtype = context->GetInputDesc(0)->GetDataType();
    const std::vector<uint32_t> floatIdx = {0, 1, 2, 7, 8};
    for (uint32_t idx : floatIdx) {
        if (context->GetInputDesc(idx)->GetDataType() != qkvDtype) {
            OP_LOGE("FusedGdnConvQkvGate", "qkv/conv_weight/conv_cache/a/b must share the same dtype.");
            return ge::GRAPH_FAILED;
        }
    }
    for (uint32_t idx = 0; idx < 6; ++idx) {
        if (context->GetOutputDesc(idx)->GetDataType() != qkvDtype) {
            OP_LOGE("FusedGdnConvQkvGate", "outputs must share the qkv dtype.");
            return ge::GRAPH_FAILED;
        }
    }

    FgdTilingData *tilingData = context->GetTilingData<FgdTilingData>();
    if (tilingData == nullptr) {
        OP_LOGE("FusedGdnConvQkvGate", "Failed to acquire tiling data buffer.");
        return ge::GRAPH_FAILED;
    }
    tilingData->num_tokens = numTokens;
    tilingData->num_seqs = numSeqs;
    tilingData->conv_dim = convDim;
    tilingData->key_dim = keyDim;
    tilingData->value_dim = valueDim;
    tilingData->num_value_heads = numValueHeads;
    tilingData->kernel_size = kernelSize;
    const auto &cacheShape = context->GetInputShape(2)->GetStorageShape();
    tilingData->cache_hist = cacheShape.GetDim(1);
    tilingData->cache_stride = cacheShape.GetDim(2);
    tilingData->cache_col_offset = cacheColOffset;
    tilingData->num_cache_slots = cacheShape.GetDim(0);
    const int64_t chanBlock = std::min(convDim, kDefaultChanBlock);
    tilingData->chan_block = chanBlock;
    tilingData->blocks_per_seq = CeilDiv(convDim, chanBlock);
    tilingData->seg_len = kDefaultSegLen;
    tilingData->gate_rows_per_block = std::max((int64_t)1, kGateBlockElems / numValueHeads);
    tilingData->compute_gate = computeGate ? 1 : 0;

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t aivCoreNum = platform.GetCoreNumAiv();
    if (aivCoreNum == 0) {
        OP_LOGE("FusedGdnConvQkvGate", "No AIV cores on this platform.");
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(aivCoreNum);

    // This operator uses UB and caller-owned tensors only. No lib-API
    // scratch consumer, prefix snapshot, or cross-core barrier is launched.
    tilingData->sys_ws_size = 0;
    tilingData->needs_prefix_sync = 0;

    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        OP_LOGE("FusedGdnConvQkvGate", "Failed to acquire workspace sizes.");
        return ge::GRAPH_FAILED;
    }
    workspaceSizes[0] = 0;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedGdnConvQkvGate).Tiling(FusedGdnConvQkvGateTilingFunc);

}  // namespace optiling
