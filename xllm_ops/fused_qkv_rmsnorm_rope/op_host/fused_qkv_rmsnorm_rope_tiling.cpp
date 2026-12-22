/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#include <limits>

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "fused_qkv_rmsnorm_rope_contract.h"
#include "fused_qkv_rmsnorm_rope_tiling.h"
#include "log/ops_log.h"

namespace optiling {
namespace {
using namespace fqrr;

constexpr const char* kOpName = "FusedQkvRmsnormRope";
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

// The kernel is compiled per-arch with fixed kBlocks/kTileM/kTileN, so the
// host selects the matching tile shape from the platform core counts:
// Ascend950 (32 AIC / 64 AIV) uses 256x256x256; 910_93 (24 AIC / 48 AIV)
// keeps 128x128x256.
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
        OPS_LOG_E(kOpName, "x rank=%zu, expected 3 ([1,rows,hidden])",
                  x->GetStorageShape().GetDimNum());
        return ge::GRAPH_FAILED;
    }
    if (x->GetStorageShape().GetDim(0) != 1) {
        OPS_LOG_E(kOpName, "x batch=%lld, expected 1",
                  static_cast<long long>(x->GetStorageShape().GetDim(0)));
        return ge::GRAPH_FAILED;
    }
    const auto rows = x->GetStorageShape().GetDim(1);
    if (rows <= 0 || rows > std::numeric_limits<int32_t>::max()) {
        OPS_LOG_E(kOpName, "x rows=%lld, expected in [1,%d]",
                  static_cast<long long>(rows),
                  std::numeric_limits<int32_t>::max());
        return ge::GRAPH_FAILED;
    }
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
                  "x[1,rows,hidden], weight[cols,hidden], qGamma[128], kGamma[128], "
                  "cosSinCache[max_pos,rope_dim*2], positions[rows]",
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
    } else if (aicNum >= 24 && aivNum >= 48) {
        cfg = {24, 128, 128};
    } else {
        OPS_LOG_E(kOpName, "unsupported platform: aicNum=%d aivNum=%d, expected aicNum>=24 aivNum>=48",
                  aicNum, aivNum);
        return ge::GRAPH_FAILED;
    }

    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (workspace == nullptr || raw == nullptr || raw->GetData() == nullptr) {
        OPS_LOG_E(kOpName, "workspace or raw tiling buffer is null");
        return ge::GRAPH_FAILED;
    }
    FusedQkvRmsnormRopeTilingData data;
    data.set_rows(static_cast<int32_t>(x->GetStorageShape().GetDim(1)));
    data.set_hiddenSize(static_cast<int32_t>(weight->GetStorageShape().GetDim(1)));
    data.set_qHeads(static_cast<int32_t>(qHeads));
    data.set_kvHeads(static_cast<int32_t>(kvHeads));
    data.set_ropeDim(static_cast<int32_t>(ropeDim));
    data.set_hasBias(static_cast<int32_t>(hasBias));
    data.set_columns(static_cast<int32_t>(columns));
    data.set_workspaceOffset(static_cast<int32_t>(platform.GetLibApiWorkSpaceSize()));
    if (data.GetDataSize() > raw->GetCapacity()) {
        OPS_LOG_E(kOpName, "tiling data size=%zu exceeds capacity=%zu",
                  data.GetDataSize(), raw->GetCapacity());
        return ge::GRAPH_FAILED;
    }
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    const uint64_t workspaceSlots = (cfg.blocks >= 32 ? 4ULL : 2ULL);
    const uint64_t userWorkspaceBytes =
        static_cast<uint64_t>(cfg.blocks) * workspaceSlots * cfg.tileM * cfg.tileN
        * sizeof(uint16_t);
    workspace[0] = platform.GetLibApiWorkSpaceSize() + userWorkspaceBytes;
    context->SetBlockDim(cfg.blocks);
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(FusedQkvRmsnormRope).Tiling(Tiling);
}  // namespace optiling
