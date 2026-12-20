/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <cstdio>
#include "log/log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "fused_gated_inject_group_rms_norm_tiling.h"

namespace optiling {
namespace {
constexpr int32_t RESIDUAL_INDEX = 0;
constexpr int32_t OUTPUT_INDEX = 1;
constexpr int32_t GATE_INDEX = 2;
constexpr int32_t WEIGHT_INDEX = 3;
constexpr int32_t NORMED_INDEX = 0;
constexpr int32_t RESIDUAL_OUT_INDEX = 1;
constexpr int32_t EPSILON_ATTR_INDEX = 0;
constexpr int32_t ADD_GAMMA_OFFSET_ATTR_INDEX = 1;
constexpr size_t MIN_SUPPORT_RANK = 2;
constexpr size_t MAX_SUPPORT_RANK = 8;
constexpr uint32_t MODE_ROW_FULL = 0;
constexpr uint32_t MODE_SPLIT_D = 1;
constexpr uint32_t DTYPE_KEY_FP16 = 1;
constexpr uint32_t DTYPE_KEY_FP32 = 2;
constexpr uint32_t DTYPE_KEY_BF16 = 3;
constexpr uint32_t TILING_KEY_STEP = 10;
constexpr uint64_t UB_RESERVE_BYTES = 8192;
constexpr uint64_t MISC_UB_BYTES = 4096;
constexpr uint64_t CHUNK_SIZE_ALIGN = 64;
constexpr uint64_t MAX_CHUNK_SIZE = 1024;
constexpr uint64_t ROW_SQ_TILE = 4096;
constexpr uint64_t BYTES_PER_FLOAT = 4;
constexpr uint64_t SCALAR_UB_BYTES = 64;

uint64_t CeilDivU64(uint64_t value, uint64_t divisor)
{
    return divisor == 0 ? 0 : value / divisor + (value % divisor != 0 ? 1 : 0);
}

bool MulU64(uint64_t a, uint64_t b, uint64_t& result)
{
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        result = std::numeric_limits<uint64_t>::max();
        return false;
    }
    result = a * b;
    return true;
}

bool AddU64(uint64_t a, uint64_t b, uint64_t& result)
{
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        result = std::numeric_limits<uint64_t>::max();
        return false;
    }
    result = a + b;
    return true;
}

struct ShapeParams {
    uint64_t numTokens = 0;
    uint64_t numStreams = 0;
    uint64_t groupSize = 0;
    uint64_t width = 0;
};

// ROW_BATCH mode UB budget: one token processes up to streamChunk streams at a
// time; residual/combined/out buffers are sized by Wc = streamChunk * G.
bool CalcRowUbBytes(uint64_t groupSize, uint64_t numStreams, uint64_t streamChunk,
    uint64_t elemBytes, uint32_t bufCount, bool includeResidentWeight, uint64_t& total)
{
    uint64_t width = 0;
    uint64_t wc = 0;
    if (!MulU64(groupSize, numStreams, width) || !MulU64(groupSize, streamChunk, wc)) {
        return false;
    }
    uint64_t inRes = 0;
    uint64_t outQ = 0;
    uint64_t outRowT = 0;
    uint64_t combined = 0;
    uint64_t outRowF = 0;
    uint64_t gamma = 0;
    uint64_t gate = 0;
    uint64_t reduce = 0;
    uint64_t sqBytes = 0;
    uint64_t weightBytes = 0;
    uint64_t tmp = 0;

    bool ok = MulU64(wc, elemBytes, inRes) && MulU64(inRes, bufCount, inRes);
    outQ = inRes;
    ok = ok && MulU64(groupSize, elemBytes, outRowT);
    ok = ok && MulU64(wc, BYTES_PER_FLOAT, combined);
    ok = ok && MulU64(groupSize, BYTES_PER_FLOAT, outRowF);
    const uint64_t sqChunk = std::min<uint64_t>(groupSize, ROW_SQ_TILE);
    ok = ok && MulU64(sqChunk, BYTES_PER_FLOAT, sqBytes);
    ok = ok && MulU64(numStreams, elemBytes, gate) &&
        AddU64(gate, SCALAR_UB_BYTES, gate);
    ok = ok && MulU64(numStreams, BYTES_PER_FLOAT, reduce) &&
        AddU64(reduce, SCALAR_UB_BYTES, reduce);
    ok = ok && MulU64(width, elemBytes, weightBytes);
    if (!ok) {
        return false;
    }
    // With two queue slots the kernel keeps one spare outRow buffer for the
    // next token (row prefetch), one spare S-element gate slot for the same
    // prefetch, and, when the weight is not resident, one G-sized staging
    // buffer for gamma. All of them must be reserved here.
    uint64_t prefetchExtra = 0;
    uint64_t gateExtra = 0;
    uint64_t gammaExtra = 0;
    if (bufCount == 2U) {
        ok = ok && MulU64(groupSize, elemBytes, prefetchExtra);
        ok = ok && MulU64(numStreams, elemBytes, gateExtra);
        if (!includeResidentWeight) {
            ok = ok && MulU64(groupSize, elemBytes, gammaExtra);
        }
    }
    const uint64_t terms[] = {inRes, outQ, outRowT, combined, outRowF,
                              sqBytes, gate, reduce, prefetchExtra, gateExtra,
                              gammaExtra};
    total = 0;
    for (uint64_t term : terms) {
        if (!AddU64(total, term, total)) {
            return false;
        }
    }
    if (includeResidentWeight && !AddU64(total, weightBytes, total)) {
        return false;
    }
    return AddU64(total, MISC_UB_BYTES, total);
}

// SPLIT_D mode UB budget for one (token, stream) chunk of chunkSize elements.
bool SplitUbBytesFits(uint64_t chunkSize, uint64_t elemBytes, uint64_t ubBudget)
{
    uint64_t residualBytes = 0;
    uint64_t outputBytes = 0;
    uint64_t combinedBytes = 0;
    uint64_t scratchBytes = 0;
    uint64_t outBytes = 0;
    uint64_t weightBytes = 0;
    uint64_t tmp = 0;
    bool ok = MulU64(chunkSize, 2, tmp) && MulU64(tmp, elemBytes, residualBytes);
    outputBytes = residualBytes;
    ok = ok && MulU64(chunkSize, BYTES_PER_FLOAT, combinedBytes);
    scratchBytes = combinedBytes;
    ok = ok && MulU64(chunkSize, 4, tmp) && MulU64(tmp, elemBytes, outBytes);
    ok = ok && MulU64(chunkSize, 2, tmp) && MulU64(tmp, elemBytes, weightBytes);
    if (!ok) {
        return false;
    }
    const uint64_t terms[] = {residualBytes, outputBytes, combinedBytes, scratchBytes, outBytes, weightBytes};
    uint64_t total = 0;
    for (uint64_t term : terms) {
        if (!AddU64(total, term, total)) {
            return false;
        }
    }
    return AddU64(total, MISC_UB_BYTES, total) && total <= ubBudget;
}

uint64_t SelectChunkSize(uint64_t groupSize, uint64_t elemBytes, uint64_t ubBudget)
{
    uint64_t chunkSize = groupSize;
    if (groupSize >= CHUNK_SIZE_ALIGN) {
        chunkSize = std::min(groupSize, MAX_CHUNK_SIZE);
        chunkSize = chunkSize / CHUNK_SIZE_ALIGN * CHUNK_SIZE_ALIGN;
        if (chunkSize < CHUNK_SIZE_ALIGN) {
            chunkSize = CHUNK_SIZE_ALIGN;
        }
    }
    while (chunkSize > CHUNK_SIZE_ALIGN && !SplitUbBytesFits(chunkSize, elemBytes, ubBudget)) {
        chunkSize -= CHUNK_SIZE_ALIGN;
    }
    if (!SplitUbBytesFits(chunkSize, elemBytes, ubBudget)) {
        return 0;
    }
    return chunkSize;
}

ge::graphStatus CheckShapes(gert::TilingContext* context, ShapeParams& shapes)
{
    const char* nodeName = context->GetNodeName();
    const gert::StorageShape* residualShapePtr = context->GetInputShape(RESIDUAL_INDEX);
    const gert::StorageShape* outputShapePtr = context->GetInputShape(OUTPUT_INDEX);
    const gert::StorageShape* gateShapePtr = context->GetInputShape(GATE_INDEX);
    const gert::StorageShape* weightShapePtr = context->GetInputShape(WEIGHT_INDEX);
    OP_CHECK_IF(
        residualShapePtr == nullptr || outputShapePtr == nullptr || gateShapePtr == nullptr ||
            weightShapePtr == nullptr,
        OP_LOGE(nodeName, "Input shape is null."), return ge::GRAPH_FAILED);

    const gert::Shape& residual = residualShapePtr->GetStorageShape();
    const size_t rank = residual.GetDimNum();
    OP_CHECK_IF(
        rank < MIN_SUPPORT_RANK || rank > MAX_SUPPORT_RANK,
        OP_LOGE(nodeName, "residual rank %zu is out of range [2, 8].", rank), return ge::GRAPH_FAILED);

    uint64_t numTokens = 1;
    for (size_t i = 0; i + 1 < rank; ++i) {
        const int64_t dim = residual.GetDim(i);
        OP_CHECK_IF(
            dim < 0, OP_LOGE(nodeName, "residual leading dim %zu is negative: %ld.", i, dim),
            return ge::GRAPH_FAILED);
        uint64_t next = 0;
        OP_CHECK_IF(
            !MulU64(numTokens, static_cast<uint64_t>(dim), next),
            OP_LOGE(nodeName, "residual leading dims product overflows uint64."), return ge::GRAPH_FAILED);
        numTokens = next;
    }
    const int64_t widthDim = residual.GetDim(rank - 1);
    OP_CHECK_IF(
        widthDim <= 0, OP_LOGE(nodeName, "residual last dim must be positive, got %ld.", widthDim),
        return ge::GRAPH_FAILED);

    const gert::Shape& output = outputShapePtr->GetStorageShape();
    OP_CHECK_IF(
        output.GetDimNum() != rank,
        OP_LOGE(
            nodeName, "output rank %zu does not match residual rank %zu.", output.GetDimNum(), rank),
        return ge::GRAPH_FAILED);
    for (size_t i = 0; i + 1 < rank; ++i) {
        OP_CHECK_IF(
            output.GetDim(i) != residual.GetDim(i),
            OP_LOGE(
                nodeName, "output leading dim %zu is %ld, expect %ld.", i, output.GetDim(i),
                residual.GetDim(i)),
            return ge::GRAPH_FAILED);
    }
    const int64_t groupSizeDim = output.GetDim(rank - 1);
    OP_CHECK_IF(
        groupSizeDim <= 0, OP_LOGE(nodeName, "output last dim must be positive, got %ld.", groupSizeDim),
        return ge::GRAPH_FAILED);

    const gert::Shape& gate = gateShapePtr->GetStorageShape();
    OP_CHECK_IF(
        gate.GetDimNum() != rank,
        OP_LOGE(nodeName, "gate rank %zu does not match residual rank %zu.", gate.GetDimNum(), rank),
        return ge::GRAPH_FAILED);
    for (size_t i = 0; i + 1 < rank; ++i) {
        OP_CHECK_IF(
            gate.GetDim(i) != residual.GetDim(i),
            OP_LOGE(
                nodeName, "gate leading dim %zu is %ld, expect %ld.", i, gate.GetDim(i), residual.GetDim(i)),
            return ge::GRAPH_FAILED);
    }
    const int64_t numStreamsDim = gate.GetDim(rank - 1);
    OP_CHECK_IF(
        numStreamsDim <= 0,
        OP_LOGE(nodeName, "gate last dim must be positive, got %ld.", numStreamsDim), return ge::GRAPH_FAILED);

    const gert::Shape& weight = weightShapePtr->GetStorageShape();
    OP_CHECK_IF(
        weight.GetDimNum() != 1,
        OP_LOGE(nodeName, "weight rank %zu does not match the expected rank 1.", weight.GetDimNum()),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        weight.GetDim(0) != widthDim,
        OP_LOGE(
            nodeName, "weight length %ld does not match residual last dim %ld.", weight.GetDim(0), widthDim),
        return ge::GRAPH_FAILED);

    uint64_t widthProduct = 0;
    OP_CHECK_IF(
        !MulU64(static_cast<uint64_t>(numStreamsDim), static_cast<uint64_t>(groupSizeDim), widthProduct),
        OP_LOGE(nodeName, "num_streams * group_size overflows uint64."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        widthProduct != static_cast<uint64_t>(widthDim),
        OP_LOGE(
            nodeName, "residual last dim %ld does not equal num_streams * group_size %lu.", widthDim,
            widthProduct),
        return ge::GRAPH_FAILED);

    shapes.numTokens = numTokens;
    shapes.numStreams = static_cast<uint64_t>(numStreamsDim);
    shapes.groupSize = static_cast<uint64_t>(groupSizeDim);
    shapes.width = static_cast<uint64_t>(widthDim);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckDtypes(gert::TilingContext* context, ge::DataType& dtype)
{
    const char* nodeName = context->GetNodeName();
    const gert::CompileTimeTensorDesc* inputDescs[] = {
        context->GetInputDesc(RESIDUAL_INDEX), context->GetInputDesc(OUTPUT_INDEX),
        context->GetInputDesc(GATE_INDEX), context->GetInputDesc(WEIGHT_INDEX)};
    constexpr size_t inputNum = sizeof(inputDescs) / sizeof(inputDescs[0]);
    for (size_t i = 0; i < inputNum; ++i) {
        OP_CHECK_IF(
            inputDescs[i] == nullptr, OP_LOGE(nodeName, "Input desc %zu is null.", i), return ge::GRAPH_FAILED);
    }
    dtype = inputDescs[0]->GetDataType();
    OP_CHECK_IF(
        dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT && dtype != ge::DT_BF16,
        OP_LOGE(
            nodeName, "residual dtype %d is not supported, expect float16, bfloat16 or float32.",
            static_cast<int32_t>(dtype)),
        return ge::GRAPH_FAILED);
    for (size_t i = 1; i < inputNum; ++i) {
        OP_CHECK_IF(
            inputDescs[i]->GetDataType() != dtype,
            OP_LOGE(nodeName, "Input %zu dtype does not match residual dtype.", i), return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckAttrs(gert::TilingContext* context, float& epsilon, uint32_t& addGammaOffset)
{
    const char* nodeName = context->GetNodeName();
    const auto* attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(nodeName, "Attrs is null."), return ge::GRAPH_FAILED);
    const float* epsilonPtr = attrs->GetFloat(EPSILON_ATTR_INDEX);
    OP_CHECK_IF(epsilonPtr == nullptr, OP_LOGE(nodeName, "Attr epsilon is null."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        !std::isfinite(*epsilonPtr) || *epsilonPtr <= 0.0f,
        OP_LOGE(nodeName, "epsilon must be finite and greater than 0, got %f.", *epsilonPtr),
        return ge::GRAPH_FAILED);
    const bool* addGammaOffsetPtr = attrs->GetBool(ADD_GAMMA_OFFSET_ATTR_INDEX);
    addGammaOffset = (addGammaOffsetPtr == nullptr || *addGammaOffsetPtr) ? 1U : 0U;
    epsilon = *epsilonPtr;
    return ge::GRAPH_SUCCESS;
}
} // namespace

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    OP_CHECK_IF(
        context == nullptr, OP_LOGE("FusedGatedInjectGroupRmsNorm", "Tiling context is null."),
        return ge::GRAPH_FAILED);
    const char* nodeName = context->GetNodeName();
    OP_CHECK_IF(
        context->GetPlatformInfo() == nullptr, OP_LOGE(nodeName, "Platform info is null."),
        return ge::GRAPH_FAILED);

    ShapeParams shapes;
    if (CheckShapes(context, shapes) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    ge::DataType dtype = ge::DT_FLOAT;
    if (CheckDtypes(context, dtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    float epsilon = 0.0f;
    uint32_t addGammaOffset = 0;
    if (CheckAttrs(context, epsilon, addGammaOffset) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t coreNum = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(coreNum == 0, OP_LOGE(nodeName, "AIV core num must be greater than 0."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        ubSize <= UB_RESERVE_BYTES,
        OP_LOGE(nodeName, "UB size %lu is too small, reserve %lu bytes.", ubSize, UB_RESERVE_BYTES),
        return ge::GRAPH_FAILED);
    const uint64_t ubBudget = ubSize - UB_RESERVE_BYTES;

    uint32_t dtypeKey = DTYPE_KEY_FP16;
    uint64_t elemBytes = 2;
    if (dtype == ge::DT_FLOAT) {
        dtypeKey = DTYPE_KEY_FP32;
        elemBytes = 4;
    } else if (dtype == ge::DT_BF16) {
        dtypeKey = DTYPE_KEY_BF16;
        elemBytes = 2;
    }

    // Pick the stream batch by lexicographic score:
    //   1) fewer stream chunks (residual/output traffic is per chunk),
    //   2) resident weight preferred (saves W bytes per token),
    //   3) double-buffered input/output queues preferred (overlap),
    //   4) larger batch on remaining ties.
    // For each batch size the best feasible (resident, double) combination is
    // used; stream_chunk == 0 means SPLIT_D must be used.
    uint64_t streamChunk = 0;
    uint32_t streamChunkDouble = 0;
    uint32_t streamChunkResident = 0;
    uint64_t bestChunks = std::numeric_limits<uint64_t>::max();
    bool bestResident = false;
    bool bestDouble = false;
    for (uint64_t sc = 1; sc <= shapes.numStreams; ++sc) {
        uint64_t bytes = 0;
        bool resident = false;
        uint32_t bufCount = 1;
        if (CalcRowUbBytes(shapes.groupSize, shapes.numStreams, sc, elemBytes, 2, true, bytes) &&
            bytes <= ubBudget) {
            resident = true;
            bufCount = 2;
        } else if (CalcRowUbBytes(shapes.groupSize, shapes.numStreams, sc, elemBytes, 2, false, bytes) &&
                   bytes <= ubBudget) {
            bufCount = 2;
        } else if (CalcRowUbBytes(shapes.groupSize, shapes.numStreams, sc, elemBytes, 1, true, bytes) &&
                   bytes <= ubBudget) {
            resident = true;
        } else if (!CalcRowUbBytes(shapes.groupSize, shapes.numStreams, sc, elemBytes, 1, false, bytes) ||
                   bytes > ubBudget) {
            continue;
        }
        const bool dbl = bufCount == 2;
        const uint64_t nChunks = (shapes.numStreams + sc - 1) / sc;
        const bool better = nChunks < bestChunks ||
            (nChunks == bestChunks && resident && !bestResident) ||
            (nChunks == bestChunks && resident == bestResident && dbl && !bestDouble) ||
            (nChunks == bestChunks && resident == bestResident && dbl == bestDouble && sc > streamChunk);
        if (better) {
            streamChunk = sc;
            streamChunkResident = resident ? 1U : 0U;
            streamChunkDouble = dbl ? 1U : 0U;
            bestChunks = nChunks;
            bestResident = resident;
            bestDouble = dbl;
        }
    }
    const uint32_t mode = streamChunk != 0 ? MODE_ROW_FULL : MODE_SPLIT_D;
    uint64_t chunkSize = 0;
    if (mode == MODE_SPLIT_D) {
        chunkSize = SelectChunkSize(shapes.groupSize, elemBytes, ubBudget);
        OP_CHECK_IF(
            chunkSize == 0,
            OP_LOGE(
                nodeName,
                "SPLIT_D chunk does not fit UB: group_size %lu, elem_bytes %lu, ub_budget %lu.",
                shapes.groupSize, elemBytes, ubBudget),
            return ge::GRAPH_FAILED);
    }

    uint32_t blockDim = 1;
    uint64_t tokensPerCore = 0;
    uint64_t unitsPerCore = 0;
    if (mode == MODE_ROW_FULL) {
        const uint64_t wanted = std::max<uint64_t>(1, shapes.numTokens);
        blockDim = static_cast<uint32_t>(std::min<uint64_t>(coreNum, wanted));
        blockDim = std::max<uint32_t>(blockDim, 1);
        tokensPerCore = shapes.numTokens == 0 ? 0 : CeilDivU64(shapes.numTokens, blockDim);
    } else {
        uint64_t units = 0;
        OP_CHECK_IF(
            !MulU64(shapes.numTokens, shapes.numStreams, units),
            OP_LOGE(nodeName, "num_tokens * num_streams overflows uint64."), return ge::GRAPH_FAILED);
        const uint64_t wanted = std::max<uint64_t>(1, units);
        blockDim = static_cast<uint32_t>(std::min<uint64_t>(coreNum, wanted));
        blockDim = std::max<uint32_t>(blockDim, 1);
        unitsPerCore = units == 0 ? 0 : CeilDivU64(units, blockDim);
    }

    uint32_t weightResident = 0;
    if (mode == MODE_ROW_FULL && tokensPerCore >= 2) {
        weightResident = streamChunkResident;
    }

    // Row prefetch needs one spare outRow slot and, when the weight is not
    // resident, one G-sized gamma staging slot on top of the chosen budget.
    uint32_t rowPrefetch = streamChunkDouble;
    if (mode == MODE_ROW_FULL && rowPrefetch == 0U) {
        uint64_t baseBytes = 0;
        if (CalcRowUbBytes(
                shapes.groupSize, shapes.numStreams, streamChunk, elemBytes, 1, weightResident != 0,
                baseBytes)) {
            uint64_t extra = 0;
            uint64_t oneRow = 0;
            uint64_t gateSlot = 0;
            const uint32_t rowSlots = weightResident != 0 ? 1U : 2U;
            if (MulU64(shapes.groupSize, elemBytes, oneRow) &&
                MulU64(oneRow, rowSlots, extra) &&
                MulU64(shapes.numStreams, elemBytes, gateSlot) &&
                AddU64(extra, gateSlot, extra) &&
                baseBytes + extra <= ubBudget) {
                rowPrefetch = 1;
            }
        }
    }

    FusedGatedInjectGroupRmsNormTilingData tiling;
    tiling.set_num_tokens(shapes.numTokens);
    tiling.set_num_streams(shapes.numStreams);
    tiling.set_group_size(shapes.groupSize);
    tiling.set_width(shapes.width);
    tiling.set_tokens_per_core(tokensPerCore);
    tiling.set_units_per_core(unitsPerCore);
    tiling.set_mode(mode);
    tiling.set_weight_resident(weightResident);
    tiling.set_core_num(coreNum);
    tiling.set_chunk_size(static_cast<uint32_t>(chunkSize));
    tiling.set_epsilon(epsilon);
    tiling.set_add_gamma_offset(addGammaOffset);
    tiling.set_stream_chunk(static_cast<uint32_t>(streamChunk));
    tiling.set_double_buffer(streamChunkDouble);
    tiling.set_row_prefetch(rowPrefetch);

    context->SetBlockDim(blockDim);
    const uint64_t tilingKey = static_cast<uint64_t>(dtypeKey) * TILING_KEY_STEP + mode;
    context->SetTilingKey(tilingKey);

    auto* rawTiling = context->GetRawTilingData();
    OP_CHECK_IF(rawTiling == nullptr, OP_LOGE(nodeName, "Raw tiling data is null."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        rawTiling->GetCapacity() < tiling.GetDataSize(),
        OP_LOGE(
            nodeName, "Raw tiling capacity %zu is smaller than tiling data size %zu.", rawTiling->GetCapacity(),
            tiling.GetDataSize()),
        return ge::GRAPH_FAILED);
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());

    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspaceSizes == nullptr, OP_LOGE(nodeName, "Workspace size buffer is null."), return ge::GRAPH_FAILED);
    workspaceSizes[0] = 0;

    OP_LOGI(
        nodeName,
        "FusedGatedInjectGroupRmsNorm tiling: tiling_key=%lu, block_dim=%u, mode=%u, num_tokens=%lu, "
        "num_streams=%lu, group_size=%lu, width=%lu, tokens_per_core=%lu, units_per_core=%lu, "
        "weight_resident=%u, core_num=%u, chunk_size=%u, epsilon=%f, add_gamma_offset=%u, "
        "ub_size=%lu, ub_budget=%lu, stream_chunk=%u, double_buffer=%u.",
        tilingKey, blockDim, mode, shapes.numTokens, shapes.numStreams, shapes.groupSize, shapes.width,
        tokensPerCore, unitsPerCore, weightResident, coreNum, static_cast<uint32_t>(chunkSize), epsilon,
        addGammaOffset, ubSize, ubBudget, static_cast<uint32_t>(streamChunk), streamChunkDouble);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingPrepare4FusedGatedInjectGroupRmsNorm(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<FusedGatedInjectGroupRmsNormCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);
    compileInfo->socVersion = ascendcPlatform.GetSocVersion();
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->totalUbSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedGatedInjectGroupRmsNorm)
    .Tiling(TilingFunc)
    .TilingParse<FusedGatedInjectGroupRmsNormCompileInfo>(TilingPrepare4FusedGatedInjectGroupRmsNorm);
} // namespace optiling
