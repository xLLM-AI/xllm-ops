/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#include <limits>

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "fused_qkv_rmsnorm_rope_pa_kv_cache_contract.h"
#include "fused_qkv_rmsnorm_rope_pa_kv_cache_tiling.h"
#include "log/ops_log.h"

namespace optiling {
namespace {
using namespace fqrr;

constexpr const char* kOpName = "FusedQkvRmsnormRopePaKvCache";
constexpr int64_t kMaxHeads =
    static_cast<int64_t>(std::numeric_limits<int32_t>::max()) / kHeadDim;

const char* DtypeName(ge::DataType type)
{
    switch (type) {
        case ge::DT_BF16:
            return "bfloat16";
        case ge::DT_FLOAT16:
            return "float16";
        case ge::DT_FLOAT:
            return "float32";
        case ge::DT_DOUBLE:
            return "float64";
        case ge::DT_INT64:
            return "int64";
        case ge::DT_INT32:
            return "int32";
        case ge::DT_INT16:
            return "int16";
        case ge::DT_INT8:
            return "int8";
        case ge::DT_UINT8:
            return "uint8";
        case ge::DT_BOOL:
            return "bool";
        default:
            return "unsupported";
    }
}

template <typename DescT>
ge::graphStatus CheckDtype(const DescT* desc, const char* name,
                           ge::DataType expected)
{
    if (desc == nullptr) {
        OPS_LOG_E(kOpName, "%s desc is null", name);
        return ge::GRAPH_FAILED;
    }
    const auto actual = desc->GetDataType();
    if (actual != expected) {
        OPS_LOG_E(kOpName, "%s dtype must be %s, got %s (%d)", name,
                  DtypeName(expected), DtypeName(actual),
                  static_cast<int32_t>(actual));
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// The kernel is compiled for A5 with fixed kBlocks/kTileM/kTileN, so the host
// validates the platform core counts and sets the matching tile shape:
// Ascend950 (32 AIC / 64 AIV) uses 256x256x256.
struct TileConfig {
    int32_t blocks;
    int32_t tileM;
    int32_t tileN;
};

ge::graphStatus Tiling(gert::TilingContext* context)
{
    const auto* x = context->GetInputShape(0);
    const auto* weight = context->GetInputShape(1);
    const auto* qGamma = context->GetInputShape(2);
    const auto* kGamma = context->GetInputShape(3);
    const auto* cosSinCache = context->GetInputShape(4);
    const auto* positions = context->GetInputShape(5);
    HeadGeometry heads{};
    if (x == nullptr || weight == nullptr || qGamma == nullptr || kGamma == nullptr
        || cosSinCache == nullptr || positions == nullptr) {
        OPS_LOG_E(kOpName, "input shape is null (x/weight/qGamma/kGamma/cosSinCache/positions)");
        return ge::GRAPH_FAILED;
    }
    if (CheckDtype(context->GetInputDesc(0), "input x", ge::DT_BF16) != ge::GRAPH_SUCCESS
        || CheckDtype(context->GetInputDesc(1), "input weight", ge::DT_BF16)
               != ge::GRAPH_SUCCESS
        || CheckDtype(context->GetInputDesc(2), "input q_gamma", ge::DT_BF16)
               != ge::GRAPH_SUCCESS
        || CheckDtype(context->GetInputDesc(3), "input k_gamma", ge::DT_BF16)
               != ge::GRAPH_SUCCESS
        || CheckDtype(context->GetInputDesc(4), "input cos_sin_cache", ge::DT_FLOAT)
               != ge::GRAPH_SUCCESS
        || CheckDtype(context->GetInputDesc(5), "input positions", ge::DT_INT64)
               != ge::GRAPH_SUCCESS
        || CheckDtype(context->GetOutputDesc(0), "output q", ge::DT_BF16)
               != ge::GRAPH_SUCCESS
        || CheckDtype(context->GetOutputDesc(1), "output k", ge::DT_BF16)
               != ge::GRAPH_SUCCESS
        || CheckDtype(context->GetOutputDesc(2), "output v", ge::DT_BF16)
               != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (x->GetStorageShape().GetDimNum() != 3) {
        OPS_LOG_E(kOpName, "x rank=%zu, expected 3 ([batch,seq,hidden])",
                  x->GetStorageShape().GetDimNum());
        return ge::GRAPH_FAILED;
    }
    const auto batch = x->GetStorageShape().GetDim(0);
    const auto seq = x->GetStorageShape().GetDim(1);
    const auto maxRows = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (batch <= 0 || seq <= 0 || batch > maxRows || seq > maxRows
        || batch > maxRows / seq) {
        OPS_LOG_E(kOpName,
                  "x batch=%lld seq=%lld, expected batch>0 seq>0 and batch*seq in [1,%lld]",
                  static_cast<long long>(batch), static_cast<long long>(seq),
                  static_cast<long long>(maxRows));
        return ge::GRAPH_FAILED;
    }
    const auto rows = batch * seq;
    if (weight->GetStorageShape().GetDimNum() != 2) {
        OPS_LOG_E(kOpName, "weight rank=%zu, expected 2 ([columns,hidden])",
                  weight->GetStorageShape().GetDimNum());
        return ge::GRAPH_FAILED;
    }
    const auto xHidden = x->GetStorageShape().GetDim(2);
    const auto weightHidden = weight->GetStorageShape().GetDim(1);
    if (xHidden != weightHidden) {
        OPS_LOG_E(kOpName, "x hidden=%lld, weight hidden=%lld, expected equal",
                  static_cast<long long>(xHidden),
                  static_cast<long long>(weightHidden));
        return ge::GRAPH_FAILED;
    }
    if (!CheckShapes(x->GetStorageShape(), weight->GetStorageShape(),
                     qGamma->GetStorageShape(), kGamma->GetStorageShape(),
                     cosSinCache->GetStorageShape(), positions->GetStorageShape(),
                     false, heads)) {
        OPS_LOG_E(kOpName,
                  "invalid input shapes: x dims=%zu weight dims=%zu qGamma dims=%zu "
                  "kGamma dims=%zu cosSinCache dims=%zu positions dims=%zu; expected "
                  "x[batch,seq,hidden], weight[cols,hidden], qGamma[128], kGamma[128], "
                  "cosSinCache[max_pos,rope_dim*2], positions[rows] or [batch,seq]",
                  x->GetStorageShape().GetDimNum(),
                  weight->GetStorageShape().GetDimNum(),
                  qGamma->GetStorageShape().GetDimNum(),
                  kGamma->GetStorageShape().GetDimNum(),
                  cosSinCache->GetStorageShape().GetDimNum(),
                  positions->GetStorageShape().GetDimNum());
        return ge::GRAPH_FAILED;
    }

    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        OPS_LOG_E(kOpName, "attrs is null");
        return ge::GRAPH_FAILED;
    }
    const auto* qHeadsPtr = attrs->GetAttrPointer<int64_t>(0);
    const auto* kvHeadsPtr = attrs->GetAttrPointer<int64_t>(1);
    const auto* ropeDimPtr = attrs->GetAttrPointer<int64_t>(2);
    const auto* hasBiasPtr = attrs->GetAttrPointer<int64_t>(3);
    if (qHeadsPtr == nullptr || kvHeadsPtr == nullptr || ropeDimPtr == nullptr) {
        OPS_LOG_E(kOpName, "required attr is null (qHeads/kvHeads/ropeDim)");
        return ge::GRAPH_FAILED;
    }
    const auto qHeads = *qHeadsPtr;
    const auto kvHeads = *kvHeadsPtr;
    const auto ropeDim = *ropeDimPtr;
    const auto hasBias = hasBiasPtr == nullptr ? 0 : *hasBiasPtr;
    if (qHeads <= 0 || kvHeads <= 0 || qHeads > kMaxHeads || kvHeads > kMaxHeads
        || ropeDim <= 0 || ropeDim > kHeadDim || ropeDim % 32 != 0
        || (hasBias != 0 && hasBias != 1)) {
        OPS_LOG_E(kOpName,
                  "invalid attrs: qHeads=%lld kvHeads=%lld ropeDim=%lld hasBias=%lld; "
                  "expected qHeads in [1,%lld], kvHeads in [1,%lld], "
                  "ropeDim in {32,64,96,128}, hasBias in {0,1}",
                  static_cast<long long>(qHeads), static_cast<long long>(kvHeads),
                  static_cast<long long>(ropeDim), static_cast<long long>(hasBias),
                  static_cast<long long>(kMaxHeads),
                  static_cast<long long>(kMaxHeads));
        return ge::GRAPH_FAILED;
    }

    const auto hiddenSize = weight->GetStorageShape().GetDim(1);
    if (hiddenSize <= 0 || hiddenSize > std::numeric_limits<int32_t>::max()) {
        OPS_LOG_E(kOpName, "weight hidden dim=%lld, expected in [1,%d]",
                  static_cast<long long>(hiddenSize),
                  std::numeric_limits<int32_t>::max());
        return ge::GRAPH_FAILED;
    }
    const auto maxPos = cosSinCache->GetStorageShape().GetDim(0);
    const auto cacheStride = cosSinCache->GetStorageShape().GetDim(1);
    if (maxPos <= 0 || cacheStride != ropeDim * 2) {
        OPS_LOG_E(kOpName,
                  "invalid cosSinCache shape: maxPos=%lld stride=%lld, expected "
                  "maxPos>0, stride=ropeDim*2=%lld",
                  static_cast<long long>(maxPos), static_cast<long long>(cacheStride),
                  static_cast<long long>(ropeDim * 2));
        return ge::GRAPH_FAILED;
    }

    if (hasBias == 1) {
        const auto* qBias = context->GetOptionalInputShape(6);
        const auto* kBias = context->GetOptionalInputShape(7);
        const auto expectedQBias = qHeads * kHeadDim;
        const auto expectedKBias = kvHeads * kHeadDim;
        if (qBias == nullptr || kBias == nullptr
            || qBias->GetStorageShape().GetDimNum() != 1
            || kBias->GetStorageShape().GetDimNum() != 1
            || qBias->GetStorageShape().GetDim(0) != expectedQBias
            || kBias->GetStorageShape().GetDim(0) != expectedKBias) {
            OPS_LOG_E(kOpName,
                      "invalid bias inputs with hasBias=1: qBias dims=%zu k_Bias dims=%zu; "
                      "expected qBias[%lld], kBias[%lld]",
                      qBias == nullptr ? 0 : qBias->GetStorageShape().GetDimNum(),
                      kBias == nullptr ? 0 : kBias->GetStorageShape().GetDimNum(),
                      static_cast<long long>(expectedQBias),
                      static_cast<long long>(expectedKBias));
            return ge::GRAPH_FAILED;
        }
        if (CheckDtype(context->GetOptionalInputDesc(6), "input q_bias", ge::DT_BF16)
                != ge::GRAPH_SUCCESS
            || CheckDtype(context->GetOptionalInputDesc(7), "input k_bias",
                          ge::DT_BF16) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }

    const auto columns = weight->GetStorageShape().GetDim(0);
    if (columns <= 0 || columns > std::numeric_limits<int32_t>::max()) {
        OPS_LOG_E(kOpName, "weight columns=%lld, expected in [1,%d]",
                  static_cast<long long>(columns),
                  std::numeric_limits<int32_t>::max());
        return ge::GRAPH_FAILED;
    }
    const auto expectedColumns = (qHeads + 2 * kvHeads) * kHeadDim;
    if (columns != expectedColumns) {
        OPS_LOG_E(kOpName, "weight columns=%lld, expected (qHeads+2*kvHeads)*128=%lld",
                  static_cast<long long>(columns),
                  static_cast<long long>(expectedColumns));
        return ge::GRAPH_FAILED;
    }

    int32_t hasCache = 0;
    int32_t slotDtype = 0;
    int64_t totalSlots = 0;
    int32_t cacheRowElements = 0;
    const auto* slotMapping = context->GetOptionalInputShape(8);
    const auto* keyCache = context->GetOptionalInputShape(9);
    const auto* valueCache = context->GetOptionalInputShape(10);
    if (slotMapping != nullptr || keyCache != nullptr || valueCache != nullptr) {
        if (slotMapping == nullptr || keyCache == nullptr || valueCache == nullptr) {
            OPS_LOG_E(kOpName,
                      "cache scatter inputs incomplete: slot_mapping=%s key_cache=%s "
                      "value_cache=%s; expected all three provided or all absent",
                      slotMapping == nullptr ? "absent" : "present",
                      keyCache == nullptr ? "absent" : "present",
                      valueCache == nullptr ? "absent" : "present");
            return ge::GRAPH_FAILED;
        }
        const auto* slotDesc = context->GetOptionalInputDesc(8);
        if (slotDesc == nullptr) {
            OPS_LOG_E(kOpName, "slot_mapping desc is null");
            return ge::GRAPH_FAILED;
        }
        const auto slotType = slotDesc->GetDataType();
        if (slotType == ge::DT_INT32) {
            slotDtype = 0;
        } else if (slotType == ge::DT_INT64) {
            slotDtype = 1;
        } else {
            OPS_LOG_E(kOpName, "slot_mapping dtype must be int32 or int64, got %s (%d)",
                      DtypeName(slotType), static_cast<int32_t>(slotType));
            return ge::GRAPH_FAILED;
        }
        if (CheckDtype(context->GetOptionalInputDesc(9), "input key_cache", ge::DT_BF16)
                != ge::GRAPH_SUCCESS
            || CheckDtype(context->GetOptionalInputDesc(10), "input value_cache",
                          ge::DT_BF16) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        const auto& slotShape = slotMapping->GetStorageShape();
        const bool slotFlat = slotShape.GetDimNum() == 1 && slotShape.GetDim(0) == rows;
        const bool slotBatched = slotShape.GetDimNum() == 2
            && slotShape.GetDim(0) == batch && slotShape.GetDim(1) == seq;
        if (!slotFlat && !slotBatched) {
            OPS_LOG_E(kOpName,
                      "slot_mapping rank=%zu dim0=%lld dim1=%lld, expected 1D [%lld] "
                      "or 2D [%lld,%lld]",
                      slotShape.GetDimNum(),
                      slotShape.GetDimNum() >= 1 ? static_cast<long long>(slotShape.GetDim(0)) : -1LL,
                      slotShape.GetDimNum() >= 2 ? static_cast<long long>(slotShape.GetDim(1)) : -1LL,
                      static_cast<long long>(rows),
                      static_cast<long long>(batch),
                      static_cast<long long>(seq));
            return ge::GRAPH_FAILED;
        }
        const auto& keyCacheShape = keyCache->GetStorageShape();
        const auto& valueCacheShape = valueCache->GetStorageShape();
        auto checkCacheShape = [&](const gert::Shape& shape, const char* name) -> ge::graphStatus {
            if (shape.GetDimNum() != 4) {
                OPS_LOG_E(kOpName, "%s rank=%zu, expected 4 ([num_blocks,block_size,kv_heads,128])",
                          name, shape.GetDimNum());
                return ge::GRAPH_FAILED;
            }
            const auto numBlocks = shape.GetDim(0);
            const auto blockSize = shape.GetDim(1);
            const auto cacheHeads = shape.GetDim(2);
            const auto headDim = shape.GetDim(3);
            if (numBlocks <= 0 || blockSize <= 0 || cacheHeads != kvHeads
                || headDim != kHeadDim) {
                OPS_LOG_E(kOpName,
                          "%s shape=[%lld,%lld,%lld,%lld], expected [num_blocks>0,"
                          "block_size>0,%lld,%d]",
                          name, static_cast<long long>(numBlocks),
                          static_cast<long long>(blockSize),
                          static_cast<long long>(cacheHeads),
                          static_cast<long long>(headDim),
                          static_cast<long long>(kvHeads), kHeadDim);
                return ge::GRAPH_FAILED;
            }
            return ge::GRAPH_SUCCESS;
        };
        if (checkCacheShape(keyCacheShape, "key_cache") != ge::GRAPH_SUCCESS
            || checkCacheShape(valueCacheShape, "value_cache") != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (keyCacheShape.GetDim(0) != valueCacheShape.GetDim(0)
            || keyCacheShape.GetDim(1) != valueCacheShape.GetDim(1)) {
            OPS_LOG_E(kOpName,
                      "key_cache shape=[%lld,%lld,%lld,%lld], value_cache shape=[%lld,%lld,%lld,%lld], "
                      "expected matching num_blocks/block_size",
                      static_cast<long long>(keyCacheShape.GetDim(0)),
                      static_cast<long long>(keyCacheShape.GetDim(1)),
                      static_cast<long long>(keyCacheShape.GetDim(2)),
                      static_cast<long long>(keyCacheShape.GetDim(3)),
                      static_cast<long long>(valueCacheShape.GetDim(0)),
                      static_cast<long long>(valueCacheShape.GetDim(1)),
                      static_cast<long long>(valueCacheShape.GetDim(2)),
                      static_cast<long long>(valueCacheShape.GetDim(3)));
            return ge::GRAPH_FAILED;
        }
        const auto* keyCacheOut = context->GetOutputShape(3);
        const auto* valueCacheOut = context->GetOutputShape(4);
        if (keyCacheOut == nullptr || valueCacheOut == nullptr) {
            OPS_LOG_E(kOpName,
                      "cache outputs missing: key_cache_out=%s value_cache_out=%s; "
                      "expected both [%lld,%lld,%lld,%lld]",
                      keyCacheOut == nullptr ? "absent" : "present",
                      valueCacheOut == nullptr ? "absent" : "present",
                      static_cast<long long>(keyCacheShape.GetDim(0)),
                      static_cast<long long>(keyCacheShape.GetDim(1)),
                      static_cast<long long>(keyCacheShape.GetDim(2)),
                      static_cast<long long>(keyCacheShape.GetDim(3)));
            return ge::GRAPH_FAILED;
        }
        const auto& keyCacheOutShape = keyCacheOut->GetStorageShape();
        const auto& valueCacheOutShape = valueCacheOut->GetStorageShape();
        if (!Matches(keyCacheOutShape, {keyCacheShape.GetDim(0), keyCacheShape.GetDim(1),
                                        keyCacheShape.GetDim(2), keyCacheShape.GetDim(3)}, false)
            || !Matches(valueCacheOutShape, {valueCacheShape.GetDim(0), valueCacheShape.GetDim(1),
                                             valueCacheShape.GetDim(2), valueCacheShape.GetDim(3)}, false)) {
            OPS_LOG_E(kOpName,
                      "cache outputs mismatched: key_cache_out rank=%zu value_cache_out rank=%zu; "
                      "expected [%lld,%lld,%lld,%lld]",
                      keyCacheOutShape.GetDimNum(), valueCacheOutShape.GetDimNum(),
                      static_cast<long long>(keyCacheShape.GetDim(0)),
                      static_cast<long long>(keyCacheShape.GetDim(1)),
                      static_cast<long long>(keyCacheShape.GetDim(2)),
                      static_cast<long long>(keyCacheShape.GetDim(3)));
            return ge::GRAPH_FAILED;
        }
        if (CheckDtype(context->GetOutputDesc(3), "output key_cache_out", ge::DT_BF16)
                != ge::GRAPH_SUCCESS
            || CheckDtype(context->GetOutputDesc(4), "output value_cache_out",
                          ge::DT_BF16) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (keyCacheShape.GetDim(0) > std::numeric_limits<int64_t>::max() / keyCacheShape.GetDim(1)) {
            OPS_LOG_E(kOpName, "cache num_blocks*block_size overflows int64: num_blocks=%lld block_size=%lld",
                      static_cast<long long>(keyCacheShape.GetDim(0)),
                      static_cast<long long>(keyCacheShape.GetDim(1)));
            return ge::GRAPH_FAILED;
        }
        totalSlots = keyCacheShape.GetDim(0) * keyCacheShape.GetDim(1);
        const int64_t rowElements = kvHeads * kHeadDim;
        if (totalSlots <= 0 || rowElements <= 0
            || rowElements > std::numeric_limits<int32_t>::max()) {
            OPS_LOG_E(kOpName, "invalid cache geometry: totalSlots=%lld rowElements=%lld",
                      static_cast<long long>(totalSlots),
                      static_cast<long long>(rowElements));
            return ge::GRAPH_FAILED;
        }
        cacheRowElements = static_cast<int32_t>(rowElements);
        hasCache = 1;
    }

    if (context->GetPlatformInfo() == nullptr) {
        OPS_LOG_E(kOpName, "platform info is null");
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int32_t aicNum = platform.GetCoreNumAic();
    const int32_t aivNum = platform.GetCoreNumAiv();
    TileConfig cfg{};
    if (aicNum >= 32 && aivNum >= 64) {
        cfg = {32, 256, 256};
    } else {
        OPS_LOG_E(kOpName, "unsupported platform: aicNum=%d aivNum=%d, expected aicNum>=32 aivNum>=64 (Ascend950)",
                  aicNum, aivNum);
        return ge::GRAPH_FAILED;
    }

    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (workspace == nullptr || raw == nullptr || raw->GetData() == nullptr) {
        OPS_LOG_E(kOpName, "workspace or raw tiling buffer is null");
        return ge::GRAPH_FAILED;
    }
    FusedQkvRmsnormRopePaKvCacheTilingData data;
    data.set_rows(static_cast<int32_t>(rows));
    data.set_hiddenSize(static_cast<int32_t>(weight->GetStorageShape().GetDim(1)));
    data.set_qHeads(static_cast<int32_t>(qHeads));
    data.set_kvHeads(static_cast<int32_t>(kvHeads));
    data.set_ropeDim(static_cast<int32_t>(ropeDim));
    data.set_hasBias(static_cast<int32_t>(hasBias));
    data.set_columns(static_cast<int32_t>(columns));
    data.set_hasCache(hasCache);
    data.set_slotDtype(slotDtype);
    data.set_totalSlots(totalSlots);
    data.set_cacheRowElements(cacheRowElements);
    if (data.GetDataSize() > raw->GetCapacity()) {
        OPS_LOG_E(kOpName, "tiling data size=%zu exceeds capacity=%zu",
                  data.GetDataSize(), raw->GetCapacity());
        return ge::GRAPH_FAILED;
    }
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    constexpr uint64_t workspaceSlots = 4ULL;
    const uint64_t userWorkspaceBytes =
        static_cast<uint64_t>(cfg.blocks) * workspaceSlots * cfg.tileM * cfg.tileN
        * sizeof(uint16_t);
    workspace[0] = platform.GetLibApiWorkSpaceSize() + userWorkspaceBytes;
    context->SetBlockDim(cfg.blocks);
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(FusedQkvRmsnormRopePaKvCache).Tiling(Tiling);
}  // namespace optiling
