/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#include <limits>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "ring_attention_merge_tiling.h"

namespace optiling {
namespace {
constexpr uint64_t kMaxRows = std::numeric_limits<int32_t>::max();  // the kernel indexes rows in int32

static bool CheckInput(const gert::TilingContext* context, uint32_t index, size_t rank, ge::DataType dtype)
{
    const gert::StorageShape* shape = context->GetInputShape(index);
    const gert::CompileTimeTensorDesc* desc = context->GetInputDesc(index);
    return shape != nullptr && desc != nullptr && shape->GetOriginShape().GetDimNum() == rank &&
           desc->GetDataType() == dtype;
}

// A [blocks, heads, padded_rows, cols] layout: the three leading sizes must agree on every input
// and the statistics drop the columns.
static bool CheckLayout(const gert::TilingContext* context, uint64_t& blocks, uint64_t& rows, uint64_t& cols)
{
    const gert::Shape& partialOut = context->GetInputShape(0)->GetOriginShape();
    const int64_t k = partialOut.GetDim(0);
    const int64_t h = partialOut.GetDim(1);
    const int64_t p = partialOut.GetDim(2);
    const int64_t d = partialOut.GetDim(3);
    if (k <= 0 || static_cast<uint64_t>(k) > RING_ATTENTION_MERGE_MAX_BLOCKS || h <= 0 || p <= 0 ||
        d < static_cast<int64_t>(RING_ATTENTION_MERGE_MIN_COLS) ||
        d > static_cast<int64_t>(RING_ATTENTION_MERGE_MAX_COLS) ||
        d % RING_ATTENTION_MERGE_MIN_COLS != 0) {
        return false;
    }
    for (uint32_t index = 1; index < 3; ++index) {
        const gert::Shape& stats = context->GetInputShape(index)->GetOriginShape();
        if (stats.GetDim(0) != k || stats.GetDim(1) != h || stats.GetDim(2) != p) {
            return false;
        }
    }
    const gert::Shape& out = context->GetOutputShape(0)->GetOriginShape();
    if (context->GetOutputDesc(0) == nullptr || context->GetOutputDesc(0)->GetDataType() != ge::DT_BF16 ||
        out.GetDimNum() != 3 || out.GetDim(0) != h || out.GetDim(1) != p || out.GetDim(2) != d) {
        return false;
    }
    const uint64_t flatRows = static_cast<uint64_t>(h) * static_cast<uint64_t>(p);
    if (flatRows == 0 || flatRows > kMaxRows) {
        return false;
    }
    blocks = static_cast<uint64_t>(k);
    rows = flatRows;
    cols = static_cast<uint64_t>(d);
    return true;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (!CheckInput(context, 0, 4, ge::DT_BF16) || !CheckInput(context, 1, 3, ge::DT_FLOAT) ||
        !CheckInput(context, 2, 3, ge::DT_FLOAT)) {
        return ge::GRAPH_FAILED;
    }
    uint64_t blocks = 0, rows = 0, cols = 0;
    if (!CheckLayout(context, blocks, rows, cols)) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t cores = platform.GetCoreNumAiv();
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    if (cores == 0 || ub < RING_ATTENTION_MERGE_UB_BYTES) {
        return ge::GRAPH_FAILED;
    }
    RingAttentionMergeTilingData tiling;
    tiling.set_rows(static_cast<uint32_t>(rows));
    tiling.set_cols(static_cast<uint32_t>(cols));
    tiling.set_blocks(static_cast<uint32_t>(blocks));
    // One AIV core strides over the row groups of its block; every partial of a group is read by it.
    context->SetBlockDim(cores);
    // The single unspecialized kernel is exported as function entry zero.
    context->SetTilingKey(0);
    auto* buffer = context->GetRawTilingData();
    if (buffer == nullptr || buffer->GetCapacity() < tiling.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(buffer->GetData(), buffer->GetCapacity());
    buffer->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_OPTILING(RingAttentionMerge).Tiling(TilingFunc);
} // namespace optiling
