/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#include <cmath>
#include <limits>

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "fused_matmul_add_rms_norm_bias_contract.h"
#include "fused_matmul_add_rms_norm_bias_tiling.h"
#include "log/ops_log.h"

namespace optiling {
namespace {
using namespace fmarb;

constexpr const char* kOpName = "FusedMatmulAddRmsNormBias";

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
    const auto* residual = context->GetInputShape(2);
    const auto* gamma = context->GetInputShape(3);
    const auto* beta = context->GetOptionalInputShape(4);
    if (x == nullptr || weight == nullptr || residual == nullptr || gamma == nullptr) {
        OPS_LOG_E(kOpName, "input shape is null (x/weight/residual/gamma)");
        return ge::GRAPH_FAILED;
    }
    if (CheckDtype(context->GetInputDesc(0), "input x", ge::DT_BF16) != ge::GRAPH_SUCCESS
        || CheckDtype(context->GetInputDesc(1), "input weight", ge::DT_BF16)
               != ge::GRAPH_SUCCESS
        || CheckDtype(context->GetInputDesc(2), "input residual", ge::DT_BF16)
               != ge::GRAPH_SUCCESS
        || CheckDtype(context->GetInputDesc(3), "input gamma", ge::DT_BF16)
               != ge::GRAPH_SUCCESS
        || CheckDtype(context->GetOutputDesc(0), "output y", ge::DT_BF16)
               != ge::GRAPH_SUCCESS
        || CheckDtype(context->GetOutputDesc(1), "output rstd", ge::DT_FLOAT)
               != ge::GRAPH_SUCCESS
        || CheckDtype(context->GetOutputDesc(2), "output x_out", ge::DT_BF16)
               != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (beta != nullptr
        && CheckDtype(context->GetOptionalInputDesc(4), "input beta", ge::DT_BF16)
               != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const auto* betaShape =
        beta == nullptr ? nullptr : &beta->GetStorageShape();
    if (!CheckShapes(x->GetStorageShape(), weight->GetStorageShape(),
                     residual->GetStorageShape(), gamma->GetStorageShape(),
                     betaShape, false)) {
        OPS_LOG_E(kOpName,
                  "invalid input shapes: x dims=%zu weight dims=%zu residual dims=%zu "
                  "gamma dims=%zu beta dims=%zu; expected x[rows,hidden] or "
                  "x[batch,seq,hidden], weight[columns,hidden], residual matching "
                  "x leading dims + [columns], gamma[columns], optional beta[columns] "
                  "with rows>0, hidden>0, columns in [1,%d]",
                  x->GetStorageShape().GetDimNum(),
                  weight->GetStorageShape().GetDimNum(),
                  residual->GetStorageShape().GetDimNum(),
                  gamma->GetStorageShape().GetDimNum(),
                  beta == nullptr ? 0 : beta->GetStorageShape().GetDimNum(),
                  kMaxColumns);
        return ge::GRAPH_FAILED;
    }

    int64_t rows = 0;
    int64_t hidden = 0;
    if (!ResolveShape(x->GetStorageShape(), false, rows, hidden)) {
        OPS_LOG_E(kOpName, "cannot resolve rows/hidden from x shape");
        return ge::GRAPH_FAILED;
    }
    const auto columns = weight->GetStorageShape().GetDim(0);
    if (columns > kMaxColumns) {
        OPS_LOG_E(kOpName, "weight columns=%lld exceeds vector UB capacity %d",
                  static_cast<long long>(columns), kMaxColumns);
        return ge::GRAPH_FAILED;
    }

    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        OPS_LOG_E(kOpName, "attrs is null");
        return ge::GRAPH_FAILED;
    }
    const auto* epsilonPtr = attrs->GetAttrPointer<float>(0);
    const float epsilon = epsilonPtr == nullptr ? 1e-6f : *epsilonPtr;
    if (!std::isfinite(epsilon) || epsilon < 0.0f) {
        OPS_LOG_E(kOpName, "invalid epsilon=%f, expected finite and >= 0",
                  static_cast<double>(epsilon));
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
    } else {
        OPS_LOG_E(kOpName,
                  "unsupported platform: aicNum=%d aivNum=%d, expected aicNum>=32 "
                  "aivNum>=64 (Ascend950)",
                  aicNum, aivNum);
        return ge::GRAPH_FAILED;
    }

    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (workspace == nullptr || raw == nullptr || raw->GetData() == nullptr) {
        OPS_LOG_E(kOpName, "workspace or raw tiling buffer is null");
        return ge::GRAPH_FAILED;
    }
    FusedMatmulAddRmsNormBiasTilingData data;
    data.set_rows(static_cast<int32_t>(rows));
    data.set_hiddenSize(static_cast<int32_t>(hidden));
    data.set_columns(static_cast<int32_t>(columns));
    data.set_epsilon(epsilon);
    data.set_hasBeta(beta != nullptr ? 1 : 0);
    // Use a 128-wide N tile when the 256-wide grid would not fill all 32 AICs
    // (e.g. decode rows=16, columns=4096: 1 row tile x 16 N tiles). AIV keeps
    // its column tile fixed across waves and holds a 256-column fp32 x tile in
    // UB, so the number of column tiles must not exceed kBlocks.
    const int64_t rowTiles = (rows + kTileM - 1) / kTileM;
    const int64_t colTiles256 = (columns + kTileN - 1) / kTileN;
    const int32_t tileN =
        (rowTiles * colTiles256 >= kBlocks ||
         columns > static_cast<int64_t>(kTileN128) * kBlocks)
            ? kTileN
            : kTileN128;
    const int64_t columnTiles = (columns + tileN - 1) / tileN;
    if (columnTiles > kBlocks) {
        OPS_LOG_E(kOpName, "column tiles=%lld exceeds kBlocks=%d",
                  static_cast<long long>(columnTiles), kBlocks);
        return ge::GRAPH_FAILED;
    }
    data.set_tileN(tileN);
    // Decode rows fit in a single 32-row tile: run the small vector tail on
    // 32 AIVs (CV 1:1) instead of 64. Larger shapes keep 1:2.
    const int32_t tilingKey =
        (tileN == kTileN128 && rows <= kDecodeTileM) ? 1 : 0;
    if (data.GetDataSize() > raw->GetCapacity()) {
        OPS_LOG_E(kOpName, "tiling data size=%zu exceeds capacity=%zu",
                  data.GetDataSize(), raw->GetCapacity());
        return ge::GRAPH_FAILED;
    }
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());

    // User workspace layout (matches the kernel): fp32 row partial sums stored
    // transposed as partial[row_tile][slot][col_tile][halfStride], followed by
    // a bf16 projection relay buffer [rows, columns] for CV 1:1 decode (L0C ->
    // GM Fixpipe, then AIV MTE2 -> UB). CV 1:2 writes the projection straight
    // from L0C into AIV UB and needs no relay buffer.
    const int64_t wsTileM = (tileN == kTileN128) ? kDecodeTileM : kTileM;
    const int64_t wsRowTiles = (rows + wsTileM - 1) / wsTileM;
    const int64_t wsSlots = (tilingKey == 1) ? 1 : 2;
    const int64_t wsSlotRows = wsTileM / wsSlots;
    const uint64_t halfRows =
        rows < wsSlotRows ? static_cast<uint64_t>(rows)
                          : static_cast<uint64_t>(wsSlotRows);
    const uint64_t halfStride =
        (halfRows + kPartialRowAlign - 1) / kPartialRowAlign * kPartialRowAlign;
    const uint64_t partialBytes = static_cast<uint64_t>(wsRowTiles) *
                                  static_cast<uint64_t>(wsSlots) *
                                  static_cast<uint64_t>(columnTiles) *
                                  halfStride * sizeof(float);
    const uint64_t partialRegionBytes =
        ((partialBytes + 512ULL) + 511ULL) / 512ULL * 512ULL;
    const uint64_t projBytes =
        (tilingKey == 1)
            ? ((static_cast<uint64_t>(rows) *
                    static_cast<uint64_t>(columns) * sizeof(uint16_t) +
                511ULL) /
               512ULL * 512ULL)
            : 0;
    const uint64_t userWorkspaceBytes = partialRegionBytes + projBytes;
    workspace[0] = platform.GetLibApiWorkSpaceSize() + userWorkspaceBytes;
    context->SetBlockDim(cfg.blocks);
    context->SetTilingKey(tilingKey);
    // SyncAll<false>() needs simultaneous scheduling of all AIC/AIV pairs.
    if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kOpName, "SetScheduleMode(1) failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(FusedMatmulAddRmsNormBias).Tiling(Tiling);
}  // namespace optiling
