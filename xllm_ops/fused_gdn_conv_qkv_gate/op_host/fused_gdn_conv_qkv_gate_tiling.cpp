#include "fused_gdn_conv_qkv_gate_tiling.h"

#include <algorithm>
#include <cstdint>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

constexpr int64_t kStripeWidth = 64;
constexpr int64_t kMaxStripeCols = 256;
constexpr int64_t kGateMaxElems = 2048;
constexpr int64_t kUbMargin = 8192;

inline int64_t CeilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

inline int64_t AlignUp(int64_t v, int64_t a)
{
    return (v + a - 1) / a * a;
}

inline bool GetShape(const gert::TilingContext* context, size_t idx, gert::Shape& out)
{
    const gert::StorageShape* s = context->GetInputShape(idx);
    if (s == nullptr) {
        return false;
    }
    out = s->GetStorageShape();
    return true;
}

}  // namespace

static ge::graphStatus FusedGdnConvQkvGateTiling(gert::TilingContext* context)
{
    gert::Shape qkvShape;
    gert::Shape weightShape;
    gert::Shape cacheShape;
    gert::Shape cuShape;
    gert::Shape ridxShape;
    gert::Shape widxShape;
    gert::Shape initShape;
    gert::Shape aShape;
    gert::Shape bShape;
    gert::Shape aLogShape;
    gert::Shape dtBiasShape;
    if (!GetShape(context, 0, qkvShape) || !GetShape(context, 1, weightShape) ||
        !GetShape(context, 2, cacheShape) || !GetShape(context, 3, cuShape) ||
        !GetShape(context, 4, ridxShape) || !GetShape(context, 5, widxShape) ||
        !GetShape(context, 6, initShape) || !GetShape(context, 7, aShape) ||
        !GetShape(context, 8, bShape) || !GetShape(context, 9, aLogShape) ||
        !GetShape(context, 10, dtBiasShape)) {
        OP_LOGE(context, "FusedGdnConvQkvGate: input shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (qkvShape.GetDimNum() != 2 || weightShape.GetDimNum() != 2 || cacheShape.GetDimNum() != 3 ||
        cuShape.GetDimNum() != 1 || ridxShape.GetDimNum() != 1 || widxShape.GetDimNum() != 1 ||
        initShape.GetDimNum() != 1 || aShape.GetDimNum() != 2 || bShape.GetDimNum() != 2 ||
        aLogShape.GetDimNum() != 1 || dtBiasShape.GetDimNum() != 1) {
        OP_LOGE(context, "FusedGdnConvQkvGate: input rank mismatch");
        return ge::GRAPH_FAILED;
    }

    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGE(context, "FusedGdnConvQkvGate: attrs is nullptr");
        return ge::GRAPH_FAILED;
    }
    const int64_t* keyDimPtr = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* valueDimPtr = attrs->GetAttrPointer<int64_t>(1);
    if (keyDimPtr == nullptr || valueDimPtr == nullptr) {
        OP_LOGE(context, "FusedGdnConvQkvGate: key_dim/value_dim is nullptr");
        return ge::GRAPH_FAILED;
    }
    const int64_t keyDim = *keyDimPtr;
    const int64_t valueDim = *valueDimPtr;
    const bool* computeGatePtr = attrs->GetAttrPointer<bool>(2);
    const int64_t* colOffsetPtr = attrs->GetAttrPointer<int64_t>(3);
    const int64_t computeGate = (computeGatePtr != nullptr && *computeGatePtr) ? 1 : 0;
    const int64_t colOffset = (colOffsetPtr != nullptr) ? *colOffsetPtr : 0;

    const int64_t numTokens = qkvShape.GetDim(0);
    const int64_t convDim = qkvShape.GetDim(1);
    const int64_t kernelSize = weightShape.GetDim(0);
    const int64_t numSeqs = cuShape.GetDim(0) - 1;
    const int64_t numCacheSlots = cacheShape.GetDim(0);
    const int64_t cacheHist = cacheShape.GetDim(1);
    const int64_t cacheStride = cacheShape.GetDim(2);
    const int64_t numVHeads = aShape.GetDim(1);

    if (keyDim <= 0 || valueDim <= 0 || 2 * keyDim + valueDim != convDim) {
        OP_LOGE(context, "FusedGdnConvQkvGate: invalid key_dim/value_dim (%ld, %ld) for conv_dim %ld",
                keyDim, valueDim, convDim);
        return ge::GRAPH_FAILED;
    }
    if (kernelSize < 1 || kernelSize > 8) {
        OP_LOGE(context, "FusedGdnConvQkvGate: kernel_size %ld out of [1, 8]", kernelSize);
        return ge::GRAPH_FAILED;
    }
    if (cacheHist < kernelSize - 1) {
        OP_LOGE(context, "FusedGdnConvQkvGate: cache_hist %ld < kernel_size - 1", cacheHist);
        return ge::GRAPH_FAILED;
    }
    if (colOffset < 0 || colOffset + convDim > cacheStride) {
        OP_LOGE(context, "FusedGdnConvQkvGate: cache_col_offset %ld invalid for stride %ld conv_dim %ld",
                colOffset, cacheStride, convDim);
        return ge::GRAPH_FAILED;
    }
    if (weightShape.GetDim(1) != convDim || numSeqs < 0 ||
        ridxShape.GetDim(0) != numSeqs || widxShape.GetDim(0) != numSeqs ||
        initShape.GetDim(0) != numSeqs ||
        aShape.GetDim(0) != numTokens || bShape.GetDim(0) != numTokens ||
        bShape.GetDim(1) != numVHeads || numVHeads <= 0 ||
        aLogShape.GetDim(0) != numVHeads || dtBiasShape.GetDim(0) != numVHeads) {
        OP_LOGE(context, "FusedGdnConvQkvGate: inconsistent input shapes");
        return ge::GRAPH_FAILED;
    }

    const auto* qkvDesc = context->GetInputDesc(0);
    if (qkvDesc == nullptr) {
        OP_LOGE(context, "FusedGdnConvQkvGate: qkv desc is nullptr");
        return ge::GRAPH_FAILED;
    }
    const ge::DataType xType = qkvDesc->GetDataType();
    int64_t dtypeKey = 0;
    int64_t dtypeSize = 0;
    if (xType == ge::DT_BF16) {
        dtypeKey = 1;
        dtypeSize = 2;
    } else if (xType == ge::DT_FLOAT16) {
        dtypeKey = 2;
        dtypeSize = 2;
    } else if (xType == ge::DT_FLOAT) {
        dtypeKey = 3;
        dtypeSize = 4;
    } else {
        OP_LOGE(context, "FusedGdnConvQkvGate: unsupported qkv dtype");
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint32_t aivCoreNum = platform.GetCoreNumAiv();
    if (aivCoreNum == 0) {
        aivCoreNum = 1;
    }

    const int64_t colBlockAlign = 32 / dtypeSize;
    const int64_t totalColBlocks = CeilDiv(convDim, colBlockAlign);
    int64_t maxCores = aivCoreNum;
    if (numTokens > 0 && numTokens <= 64) {
        // Decode/MTP low-latency: fewer cores cut per-launch core startup overhead.
        maxCores = std::min<int64_t>(aivCoreNum, 16);
    }
    int64_t blockDim = std::min<int64_t>(maxCores, std::max<int64_t>(1, totalColBlocks));
    if (numTokens <= 0 || numSeqs <= 0) {
        blockDim = 1;
    }
    const int64_t maxBlocksPerCore = CeilDiv(totalColBlocks, blockDim);
    const int64_t maxCoreWidth = std::min<int64_t>(convDim, maxBlocksPerCore * colBlockAlign);
    int64_t pwfMax = AlignUp(std::max<int64_t>(1, maxCoreWidth), kStripeWidth);
    if (pwfMax > kMaxStripeCols) {
        // ProcessStripes works on at most kMaxStripeCols columns at a time.
        pwfMax = kMaxStripeCols;
    }

    const int64_t hist = kernelSize - 1;
    const int64_t gateHeadPadded = AlignUp(numVHeads, 16);
    const int64_t gateTt = std::max<int64_t>(1, kGateMaxElems / gateHeadPadded);
    const int64_t gateElems = gateTt * gateHeadPadded;
    const int64_t gateBytes = 6 * gateElems * 4 + 2 * gateElems * dtypeSize +
                              3 * gateHeadPadded * 4;
    const int64_t ubBudget = static_cast<int64_t>(ubSize) - kUbMargin;

    auto convBytes = [&](int64_t tt) -> int64_t {
        const int64_t rows = tt + hist;
        const int64_t inF32 = rows * pwfMax * 4;
        const int64_t inNative = (dtypeSize == 4) ? 0 : rows * pwfMax * dtypeSize;
        const int64_t acc = tt * pwfMax * 4;
        const int64_t outNative = (dtypeSize == 4) ? 0 : tt * pwfMax * dtypeSize;
        const int64_t weight = kernelSize * pwfMax * 4;
        const int64_t cacheStg = (hist + 1) * pwfMax * dtypeSize;
        return inF32 + inNative + acc + outNative + weight + cacheStg;
    };

    int64_t tokenTile = 0;
    const int64_t candidates[] = {128, 96, 64, 48, 32, 16, 8, 4};
    for (int64_t cand : candidates) {
        if (convBytes(cand) + gateBytes <= ubBudget) {
            tokenTile = cand;
            break;
        }
    }
    if (tokenTile == 0) {
        OP_LOGE(context,
                "FusedGdnConvQkvGate: UB budget exceeded (ub=%lu, budget=%ld, convBytes(4)=%ld, gateBytes=%ld)",
                static_cast<unsigned long>(ubSize), ubBudget, convBytes(4), gateBytes);
        return ge::GRAPH_FAILED;
    }

    FusedGdnConvQkvGateTilingData tiling;
    tiling.set_num_tokens(numTokens);
    tiling.set_num_seqs(numSeqs);
    tiling.set_conv_dim(convDim);
    tiling.set_key_dim(keyDim);
    tiling.set_value_dim(valueDim);
    tiling.set_num_v_heads(numVHeads);
    tiling.set_kernel_size(kernelSize);
    tiling.set_cache_hist(cacheHist);
    tiling.set_cache_stride(cacheStride);
    tiling.set_cache_col_offset(colOffset);
    tiling.set_num_cache_slots(numCacheSlots);
    tiling.set_dtype_key(dtypeKey);
    tiling.set_token_tile(tokenTile);
    tiling.set_gate_tile_tokens(gateTt);
    tiling.set_gate_tile_elems(gateElems);
    tiling.set_compute_gate(computeGate);
    tiling.set_block_dim(blockDim);
    tiling.set_pwf_max(pwfMax);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    size_t* workspaces = context->GetWorkspaceSizes(1);
    workspaces[0] = 0;

    OP_LOGI(context,
            "FusedGdnConvQkvGate tiling: T=%ld N=%ld C=%ld kd=%ld vd=%ld hv=%ld K=%ld H=%ld W=%ld off=%ld "
            "dtype=%ld TT=%ld GT=%ld gateElems=%ld gate=%ld blockDim=%ld ub=%lu",
            numTokens, numSeqs, convDim, keyDim, valueDim, numVHeads, kernelSize, cacheHist, cacheStride,
            colOffset, dtypeKey, tokenTile, gateTt, gateElems, computeGate, blockDim,
            static_cast<unsigned long>(ubSize));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedGdnConvQkvGate).Tiling(FusedGdnConvQkvGateTiling);

}  // namespace optiling
