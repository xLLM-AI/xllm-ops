/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_tiling_engine.cpp
 * \brief Conv3D Tiling Engine - Decoupled tiling decision and check module
 */

#include "conv3d_tiling_engine.h"
#include "conv3d_common_utils.h"
#include "conv3d_api_tiling_utils.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdlib>
#include <sstream>
#include <set>
#include <unordered_set>

namespace Ops {
namespace NN {
namespace Conv3dTilingEngineApi {

using namespace optiling::Conv3dOpsTiling;

namespace {
template <typename... Values>
std::string FormatValues(Values... values)
{
    const std::array<std::string, sizeof...(Values)> elements{std::to_string(values)...};
    std::ostringstream stream;
    stream << "[";
    const char* separator = "";
    for (const auto& value : elements) {
        stream << separator << value;
        separator = ", ";
    }
    stream << "]";
    return stream.str();
}
} // namespace

Conv3dTilingEngine::Conv3dTilingEngine(const std::string& logTag)
    : logTag_(logTag.empty() ? "Conv3DV2" : logTag), initOk_(false)
{
    numBlocksRes_.batchDim = 1;
    numBlocksRes_.mDim = 1;
    numBlocksRes_.nDim = 1;
    numBlocksRes_.doDim = 1;
    numBlocksRes_.groupDim = 1;
    numBlocksRes_.minCost = MAX_64_BIT_NUM;
    numBlocksResOpt_ = numBlocksRes_;

    isPointWise = false;
    kernelPointWise_ = false;
    outputBatch_ = -1;
    outputCOut_ = -1;
    outputOrder_ = static_cast<uint8_t>(Conv3dApiTiling::M_Mode);

    OP_LOGD(logTag_.c_str(), "Conv3dTilingEngine constructed, call Init() to initialize platform info");
}

bool Conv3dTilingEngine::Init()
{
    if (initOk_) {
        OP_LOGW(logTag_.c_str(), "Conv3dTilingEngine already initialized");
        return true;
    }

    if (!InitPlatformInfoFromAscendC()) {
        OP_LOGE_WITHOUT_REPORT(logTag_.c_str(), "Failed to initialize platform information");
        return false;
    }

    initOk_ = true;
    OP_LOGD(logTag_.c_str(), "Conv3dTilingEngine initialized successfully");
    return true;
}

bool Conv3dTilingEngine::IsInitialized() const { return initOk_; }

uint8_t Conv3dTilingEngine::GetOutputOrder() const { return outputOrder_; }

bool Conv3dTilingEngine::UsesPointWisePath() const
{
    return kernelPointWise_ && descInfo_.fMapFormat == Conv3dApiTiling::ConvFormat::NCDHW &&
           descInfo_.weightFormat == Conv3dApiTiling::ConvFormat::NCDHW &&
           descInfo_.outFormat == Conv3dApiTiling::ConvFormat::NCDHW;
}

void Conv3dTilingEngine::UpdatePointWiseMode() { isPointWise = UsesPointWisePath(); }

bool Conv3dTilingEngine::InitPlatformInfoFromAscendC()
{
    OP_LOGD(logTag_.c_str(), "Initializing Conv3dTilingEngine with PlatformAscendCManager");

    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (ascendcPlatform == nullptr) {
        OP_LOGE(logTag_.c_str(), "Failed to get PlatformAscendCManager instance");
        return false;
    }

    // Get core number
    platformInfo_.aicoreNum = static_cast<uint32_t>(ascendcPlatform->GetCoreNumAic());

    // Query core memory sizes from AscendC platform
    uint64_t l1Size = Conv3dApiTiling::INITIAL_SIZE;
    uint64_t l0aSize = Conv3dApiTiling::INITIAL_SIZE;
    uint64_t l0bSize = Conv3dApiTiling::INITIAL_SIZE;
    uint64_t l0cSize = Conv3dApiTiling::INITIAL_SIZE;
    uint64_t ubSize = Conv3dApiTiling::INITIAL_SIZE;
    uint64_t btSize = Conv3dApiTiling::INITIAL_SIZE;
    uint64_t l2Rate = INITIAL_L2_RATE_ZERO;

    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0aSize);
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0bSize);
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize);
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::BT, btSize);
    ascendcPlatform->GetCoreMemBw(platform_ascendc::CoreMemType::L2, l2Rate);

    if (l2Rate == 0) {
        OP_LOGW(logTag_.c_str(), "L2 bandwidth queried by PlatformAscendCManager is 0, "
                                 "set to 1 to avoid division by zero in cost calculation");
        l2Rate = 1;
    }

    platformInfo_.l1Size = l1Size;
    platformInfo_.l0aSize = l0aSize;
    platformInfo_.l0bSize = l0bSize;
    platformInfo_.l0cSize = l0cSize;
    platformInfo_.ubSize = ubSize;
    platformInfo_.btSize = btSize;
    platformInfo_.l2Rate = l2Rate;

    OP_LOGD(logTag_.c_str(),
            "Platform info initialized - AI cores: %u, "
            "L1: %lu, L0A: %lu, L0B: %lu, L0C: %lu, UB: %lu, BT: %lu, L2Rate: %lu",
            platformInfo_.aicoreNum, platformInfo_.l1Size, platformInfo_.l0aSize, platformInfo_.l0bSize,
            platformInfo_.l0cSize, platformInfo_.ubSize, platformInfo_.btSize, platformInfo_.l2Rate);

    return true;
}

void Conv3dTilingEngine::SetOrgWeightShape(const std::vector<int64_t>& orgWeightShapeList)
{
    if (orgWeightShapeList.size() != FORMAT_NCDHW_DIM) {
        OP_LOGE(logTag_.c_str(), "Conv3D AscendC: org weight shape dim num %zu, should be NCDHW dim num %u.",
                orgWeightShapeList.size(), FORMAT_NCDHW_DIM);
        return;
    }

    shapeInfo_.cOut = static_cast<uint32_t>(orgWeightShapeList[FORMAT_NCDHW_N_INDEX]);
    shapeInfo_.kd = static_cast<uint32_t>(orgWeightShapeList[FORMAT_NCDHW_D_INDEX]);
    shapeInfo_.kh = static_cast<uint32_t>(orgWeightShapeList[FORMAT_NCDHW_H_INDEX]);
    shapeInfo_.kw = static_cast<uint32_t>(orgWeightShapeList[FORMAT_NCDHW_W_INDEX]);

    // Pointwise path is only valid when both kernel shape and tensor formats match the pointwise contract.
    kernelPointWise_ = (shapeInfo_.kd == 1 && shapeInfo_.kh == 1 && shapeInfo_.kw == 1);
    UpdatePointWiseMode();
}

void Conv3dTilingEngine::SetOrgFmapShape(const std::vector<int64_t>& orgFmapShapeList)
{
    if (orgFmapShapeList.size() != FORMAT_NCDHW_DIM) {
        OP_LOGE(logTag_.c_str(), "Conv3D AscendC: org feature map shape dim num %zu, should be NCDHW dim num %u.",
                orgFmapShapeList.size(), FORMAT_NCDHW_DIM);
        return;
    }

    shapeInfo_.batch = static_cast<uint32_t>(orgFmapShapeList[FORMAT_NCDHW_N_INDEX]);
    shapeInfo_.cIn = static_cast<uint32_t>(orgFmapShapeList[FORMAT_NCDHW_C_INDEX]);
    shapeInfo_.di = static_cast<uint32_t>(orgFmapShapeList[FORMAT_NCDHW_D_INDEX]);
    shapeInfo_.hi = static_cast<uint64_t>(orgFmapShapeList[FORMAT_NCDHW_H_INDEX]);
    shapeInfo_.wi = static_cast<uint64_t>(orgFmapShapeList[FORMAT_NCDHW_W_INDEX]);
}

void Conv3dTilingEngine::SetOrgOutputShape(const std::vector<int64_t>& orgOutputShapeList)
{
    if (orgOutputShapeList.size() != FORMAT_NCDHW_DIM) {
        OP_LOGE(logTag_.c_str(), "Conv3D AscendC: org output shape dim num %zu, should be NCDHW dim num %u.",
                orgOutputShapeList.size(), FORMAT_NCDHW_DIM);
        return;
    }

    outputBatch_ = orgOutputShapeList[FORMAT_NCDHW_N_INDEX];
    outputCOut_ = orgOutputShapeList[FORMAT_NCDHW_C_INDEX];
    shapeInfo_.dOut = static_cast<uint32_t>(orgOutputShapeList[FORMAT_NCDHW_D_INDEX]);
    shapeInfo_.ho = static_cast<uint64_t>(orgOutputShapeList[FORMAT_NCDHW_H_INDEX]);
    shapeInfo_.wo = static_cast<uint64_t>(orgOutputShapeList[FORMAT_NCDHW_W_INDEX]);
}

void Conv3dTilingEngine::SetPadding(const std::vector<int64_t>& padList)
{
    if (padList.size() != FORMAT_PAD_DIM) {
        OP_LOGE(logTag_.c_str(), "Conv3D AscendC: pad list dim num %zu, should be at 6.", padList.size());
        return;
    }

    attrInfo_.padHead = static_cast<int64_t>(padList[PAD_HEAD_INDEX]);
    attrInfo_.padTail = static_cast<int64_t>(padList[PAD_TAIL_INDEX]);
    attrInfo_.padTop = static_cast<int64_t>(padList[PAD_UP_INDEX]);
    attrInfo_.padBottom = static_cast<int64_t>(padList[PAD_DOWN_INDEX]);
    attrInfo_.padLeft = static_cast<int64_t>(padList[PAD_LEFT_INDEX]);
    attrInfo_.padRight = static_cast<int64_t>(padList[PAD_RIGHT_INDEX]);
}

void Conv3dTilingEngine::SetStride(const std::vector<int64_t>& strideList)
{
    if (strideList.size() != CONV_ATTRS_DIM) {
        OP_LOGE(logTag_.c_str(), "Conv3D AscendC: stride list dim num %zu, should be at 3 (DHW).", strideList.size());
        return;
    }

    // External order is [D, H, W]; internal attrInfo_ keeps [H, W, D].
    attrInfo_.strideD = static_cast<int64_t>(strideList[ATTRS_D_DIM_IDX_NCDHW]);
    attrInfo_.strideH = static_cast<int64_t>(strideList[ATTRS_H_DIM_IDX_NCDHW]);
    attrInfo_.strideW = static_cast<int64_t>(strideList[ATTRS_W_DIM_IDX_NCDHW]);
}

void Conv3dTilingEngine::SetDilation(const std::vector<int64_t>& dilationList)
{
    if (dilationList.size() != CONV_ATTRS_DIM) {
        OP_LOGE(logTag_.c_str(), "Conv3D AscendC: dilation list dim num %zu, should be 3 (DHW).", dilationList.size());
        return;
    }

    // External order is [D, H, W]; internal attrInfo_ keeps [H, W, D].
    attrInfo_.dilationD = static_cast<int64_t>(dilationList[ATTRS_D_DIM_IDX_NCDHW]);
    attrInfo_.dilationH = static_cast<int64_t>(dilationList[ATTRS_H_DIM_IDX_NCDHW]);
    attrInfo_.dilationW = static_cast<int64_t>(dilationList[ATTRS_W_DIM_IDX_NCDHW]);
}

void Conv3dTilingEngine::SetGroups(int64_t groups) { attrInfo_.groups = static_cast<int64_t>(groups); }

void Conv3dTilingEngine::SetDataType(Conv3dApiTiling::ConvDtype fmapDtype, Conv3dApiTiling::ConvDtype weightDtype,
                                     Conv3dApiTiling::ConvDtype outDtype)
{
    descInfo_.fMapDtype = fmapDtype;
    descInfo_.weightDtype = weightDtype;
    descInfo_.outDtype = outDtype;

    OP_LOGD(logTag_.c_str(), "Set data types - fmap: %s, weight: %s, output: %s", g_convDtypeToStr[fmapDtype].c_str(),
            g_convDtypeToStr[weightDtype].c_str(), g_convDtypeToStr[outDtype].c_str());
}

void Conv3dTilingEngine::SetFormat(Conv3dApiTiling::ConvFormat fmapFormat, Conv3dApiTiling::ConvFormat weightFormat,
                                   Conv3dApiTiling::ConvFormat outFormat)
{
    descInfo_.fMapFormat = fmapFormat;
    descInfo_.weightFormat = weightFormat;
    descInfo_.outFormat = outFormat;

    OP_LOGD(logTag_.c_str(), "Set formats - fmap: %s, weight: %s, output: %s",
            Conv3dApiTiling::g_formatToStr.at(fmapFormat).c_str(),
            Conv3dApiTiling::g_formatToStr.at(weightFormat).c_str(),
            Conv3dApiTiling::g_formatToStr.at(outFormat).c_str());

    UpdatePointWiseMode();
}

void Conv3dTilingEngine::SetBias(bool hasBias, Conv3dApiTiling::ConvDtype biasDtype)
{
    flagInfo_.hasBias = hasBias;
    if (hasBias) {
        descInfo_.biasDtype = biasDtype;
    }

    OP_LOGD(logTag_.c_str(), "Set bias - hasBias: %s, dtype: %s", hasBias ? "true" : "false",
            hasBias ? g_convDtypeToStr[biasDtype].c_str() : "N/A");
}

void Conv3dTilingEngine::SetBiasShape(const std::vector<int64_t>& biasShape)
{
    biasShape_ = biasShape;
    OP_LOGD(logTag_.c_str(), "Set bias shape, dims=%zu", biasShape_.size());
}

void Conv3dTilingEngine::SetScale(bool hasScale, Conv3dApiTiling::ConvDtype scaleDtype)
{
    flagInfo_.hasScale = hasScale;
    if (hasScale) {
        descInfo_.scaleDtype = scaleDtype;
    }

    OP_LOGD(logTag_.c_str(), "Set scale - hasScale: %s, dtype: %s", hasScale ? "true" : "false",
            hasScale ? g_convDtypeToStr[scaleDtype].c_str() : "N/A");
}

void Conv3dTilingEngine::SetScaleShape(const std::vector<int64_t>& scaleShape)
{
    scaleShape_ = scaleShape;
    OP_LOGD(logTag_.c_str(), "Set scale shape, dims=%zu", scaleShape_.size());
}

void Conv3dTilingEngine::SetHF32(bool enable) { attrInfo_.hf32Enable = static_cast<uint8_t>(enable); }

bool Conv3dTilingEngine::GetConv3DV2TilingData(Ops::NN::Conv3dV2::Conv3DV2TilingData& tilingData)
{
    if (!IsInitialized()) {
        OP_LOGE(logTag_.c_str(), "GetConv3DV2TilingData failed: engine not properly initialized. Call Init() first.");
        return false;
    }

    if (!CheckAllParams()) {
        OP_LOGE_WITHOUT_REPORT(logTag_.c_str(), "GetConv3DV2TilingData failed: parameter check failed.");
        return false;
    }

    // Pointwise (1x1x1, stride 1, zero padding) never couples the temporal axis.
    // NCDHW stores D and H next to each other, so [N,C,D,H,W] is the same memory
    // as [N,C,1,D*H,W].  Folding D into H raises the matmul M axis from ho*wo to
    // D*H*Wo, which lets the thin-spatial shapes pick a much larger mAL1 tile.
    // CheckAllParams() has already validated the pointwise contract above.
    if (isPointWise && shapeInfo_.di > 1 && shapeInfo_.dOut == shapeInfo_.di &&
        shapeInfo_.ho == shapeInfo_.hi) {
        shapeInfo_.hi = static_cast<uint64_t>(shapeInfo_.di) * shapeInfo_.hi;
        shapeInfo_.di = 1;
        shapeInfo_.ho = static_cast<uint64_t>(shapeInfo_.dOut) * shapeInfo_.ho;
        shapeInfo_.dOut = 1;
    }

    // Time-into-M: stack the (d, h) axes into the matmul M axis so a thin spatial frame
    // is no longer capped at mAL1 = align(ho*wo, 16).  Unlike the graph-side rewrite this
    // does NOT fold kd into the channels: the Conv3DV2 K walk is (kd, c1, kh*kw, c0), so
    // merging kd into the channel axis would demand a (cin, kd) transposed weight, which
    // the op cannot get for free.  Keeping kd means the weight tensor is untouched and the
    // kernel only has to turn the kd tap into a row shift.  See shape1_fold_design.md.
    if (FoldTimeIntoMApplies()) {
        uint64_t mergedOutRows = static_cast<uint64_t>(shapeInfo_.dOut) * shapeInfo_.hi;
        OP_LOGD(logTag_.c_str(),
                "Conv3D AscendC: [FOLD-TIME-INTO-M] before merge di=%u hi=%lu wi=%lu ho=%lu wo=%lu do=%u cin=%u kd=%u head=%ld",
                shapeInfo_.di, shapeInfo_.hi, shapeInfo_.wi, shapeInfo_.ho, shapeInfo_.wo,
                shapeInfo_.dOut, shapeInfo_.cIn, shapeInfo_.kd, attrInfo_.padHead);
        mergedPlaneRows_ = static_cast<uint32_t>(static_cast<uint64_t>(shapeInfo_.di) * shapeInfo_.hi);
        mergedFrameRows_ = static_cast<uint32_t>(shapeInfo_.hi);
        mergedValidRows_ = static_cast<uint32_t>(shapeInfo_.ho);
        mergedFramesOut_ = shapeInfo_.dOut;
        mergedHeadPadRows_ = static_cast<uint32_t>(attrInfo_.padHead) * mergedFrameRows_;
        foldTimeIntoM_ = true;
        // Snapshot what the rewrite overwrites, so the fold can be withdrawn if the tiling afterwards
        // decides on HW_Mode: the frame-by-frame copy-out only exists in the M-mode tools.
        svDi_ = shapeInfo_.di;
        svHi_ = shapeInfo_.hi;
        svHo_ = shapeInfo_.ho;
        svDOut_ = shapeInfo_.dOut;
        svPadHead_ = attrInfo_.padHead;
        svPadTail_ = attrInfo_.padTail;
        // Report a shape that is self-consistent under the Conv3dApiTiling checks: the merged
        // axis is handed over as the H extent, with kh-1 trailing guard rows so that
        // orgHo = hi - kh + 1 comes out to Do*H on its own, and di = kd keeps the (now unused)
        // D extent legal.  The real channel-plane stride and the frame period travel in the
        // fold* fields instead, because the kernel addresses rows absolutely.
        shapeInfo_.hi = mergedOutRows + shapeInfo_.kh - 1;
        shapeInfo_.ho = mergedOutRows;
        shapeInfo_.di = shapeInfo_.kd;
        shapeInfo_.dOut = 1;
        // The temporal padding becomes a head shift of the merged row axis, applied per kd tap.
        attrInfo_.padHead = 0;
        attrInfo_.padTail = 0;
        OP_LOGD(logTag_.c_str(),
                "Conv3D AscendC: [FOLD-TIME-INTO-M] after  merge di=%u hi=%lu wi=%lu ho=%lu wo=%lu do=%u cin=%u kd=%u head=%u",
                shapeInfo_.di, shapeInfo_.hi, shapeInfo_.wi, shapeInfo_.ho, shapeInfo_.wo,
                shapeInfo_.dOut, shapeInfo_.cIn, shapeInfo_.kd, mergedHeadPadRows_);
    }

    if (!InitOutputOrder()) {
        OP_LOGE_WITHOUT_REPORT(logTag_.c_str(), "GetConv3DV2TilingData failed: InitOutputOrder failed.");
        return false;
    }

    if (foldTimeIntoM_ && outputOrder_ != static_cast<uint8_t>(Conv3dApiTiling::M_Mode)) {
        OP_LOGD(logTag_.c_str(), "Conv3D AscendC: [FOLD-TIME-INTO-M] withdrawn: tiling chose HW_Mode.");
        foldTimeIntoM_ = false;
        shapeInfo_.di = svDi_;
        shapeInfo_.hi = svHi_;
        shapeInfo_.ho = svHo_;
        shapeInfo_.dOut = svDOut_;
        attrInfo_.padHead = svPadHead_;
        attrInfo_.padTail = svPadTail_;
        if (!InitOutputOrder()) {
            OP_LOGE_WITHOUT_REPORT(logTag_.c_str(), "GetConv3DV2TilingData failed: InitOutputOrder retry failed.");
            return false;
        }
    }

    if (!ComputeNumBlocks()) {
        OP_LOGE(logTag_.c_str(), "GetConv3DV2TilingData failed: ComputeNumBlocks failed.");
        return false;
    }

    if (foldTimeIntoM_ && numBlocksResOpt_.mDim > 1) {
        /*
         * The merged axis is a run of rows and the frame-by-frame copy-out addresses whole rows, so every
         * M block has to start on a row boundary.  CeilDiv(ho*wo, mDim) does not guarantee that (1770/12 =
         * 148 with wo=5), so re-derive the split in rows: round the rows per block up, then let fewer
         * blocks cover the axis.
         */
        const uint64_t mergedRows = shapeInfo_.ho;
        const uint64_t rowsPerBlock = CeilDiv(mergedRows, static_cast<uint64_t>(numBlocksResOpt_.mDim));
        const uint64_t mDimAligned = CeilDiv(mergedRows, rowsPerBlock);
        OP_LOGD(logTag_.c_str(),
                "Conv3D AscendC: [FOLD-TIME-INTO-M] M split %u -> %lu blocks of %lu rows (merged rows=%lu).",
                numBlocksResOpt_.mDim, mDimAligned, rowsPerBlock, mergedRows);
        numBlocksResOpt_.mDim = static_cast<uint32_t>(mDimAligned);
    }

    GetConv3DRunInfo(tilingData);

    if (!ComputeApiTiling(tilingData)) {
        OP_LOGE_WITHOUT_REPORT(logTag_.c_str(), "GetConv3DV2TilingData failed: ComputeApiTiling failed.");
        return false;
    }

    if (foldTimeIntoM_) {
        ApplyFoldTimeIntoM(tilingData);
    }

    PrintOpTilingData(tilingData);
    PrintApiTilingDataShapeInfo(tilingData);
    PrintApiTilingDataDecisionInfo(tilingData);
    PrintApiTilingDataScalarInfo(tilingData);
    return true;
}

bool Conv3dTilingEngine::FoldTimeIntoMApplies() const
{
    // Escape hatch for the folded geometry: unset means enabled, "0" falls back to the
    // unfolded tiling for a shape that hits the gate below.
    const char* env = getenv("XLLM_CONV3D_THINM_FOLD");
    if (env != nullptr && atoi(env) == 0) {
        return false;
    }

    // mAL1 is capped by the output plane of one frame, that is the whole problem here.
    constexpr uint64_t kMaxThinOutputPlane = 32;
    // The fold trades FLOPs (H/Ho) and one extra output pass for a wider MMA tile.
    constexpr uint64_t kMinMergedOutputs = 512;

    if (isPointWise || shapeInfo_.kd < 2) {
        return false;
    }
    // The merged frame layout is only plumbed through the M-mode copy-out, whose per-batch stride comes
    // from the merged shape; batching would need the real y stride instead, so keep the fold to N==1.
    if (shapeInfo_.batch != 1) {
        return false;
    }
    if (shapeInfo_.ho * shapeInfo_.wo > kMaxThinOutputPlane) {
        return false;
    }
    if (static_cast<uint64_t>(shapeInfo_.dOut) * shapeInfo_.ho * shapeInfo_.wo < kMinMergedOutputs) {
        return false;
    }
    // Spatial padding would fall inside the merged row axis and the kd row shift would
    // have to carry it as well; temporal padding is fine because dOut already accounts for it.
    if (attrInfo_.padTop != 0 || attrInfo_.padBottom != 0 || attrInfo_.padLeft != 0 || attrInfo_.padRight != 0) {
        return false;
    }
    if (attrInfo_.strideH != 1 || attrInfo_.strideW != 1 || attrInfo_.strideD != 1 ||
        attrInfo_.dilationH != 1 || attrInfo_.dilationW != 1 || attrInfo_.dilationD != 1) {
        return false;
    }
    if (attrInfo_.groups > 1 || shapeInfo_.kh > shapeInfo_.hi || flagInfo_.hasScale) {
        return false;
    }
    // The merged addressing walks NDC1HWC0 channel planes; the NCDHW input path (fp32 in
    // practice) uses different LoadAL1 tools and must stay on the unfolded geometry.
    if (descInfo_.fMapFormat != Conv3dApiTiling::ConvFormat::NDC1HWC0 ||
        descInfo_.outFormat != Conv3dApiTiling::ConvFormat::NDC1HWC0) {
        return false;
    }
    return true;
}

// Describe the merged axis to the kernel and keep the K blocking compatible with it: one
// kAL1 block must stay inside one kd tap group, because the merged row origin (and with it
// the head/tail pad) is a per-kd-tap quantity that LoadAL1 assumes constant across a block.
void Conv3dTilingEngine::ApplyFoldTimeIntoM(Ops::NN::Conv3dV2::Conv3DV2TilingData& tilingData)
{
    auto& api = tilingData.convApiTiling;
    const uint64_t k0 = g_cubeMknMap.GetMKN(descInfo_.fMapDtype, MKN_K_IDX);
    uint64_t cin1 = CeilDiv(shapeInfo_.cinOpt, static_cast<uint32_t>(k0));
    uint64_t ci0HkWk = static_cast<uint64_t>(api.kernelH) * api.kernelW * k0;
    uint64_t alignCinKhKwKd = cin1 * ci0HkWk * api.kernelD;
    uint64_t cap = cin1 * ci0HkWk;
    uint64_t kAL1 = api.kAL1;

    if (cap == 0 || ci0HkWk == 0) {
        return;
    }
    /*
     * One kAL1 block has to stay inside one kd tap group: LoadAL1 carries the kd tap as a shift of the
     * merged row axis, so every channel plane of a block shares one padTopEff.  The plain K walk visits
     * cin1 planes per tap, hence the planes-per-block has to DIVIDE cin1 - a step of ci0HkWk down from
     * kAL1 can walk past every legal divisor, so pick the largest one that fits instead.  kL0 is aligned
     * below and is deliberately not a filter here.
     */
    uint64_t planes = kAL1 / ci0HkWk;
    if (planes < 1) {
        planes = 1;
    }
    if (planes > cin1) {
        planes = cin1;
    }
    while (planes > 1 && cin1 % planes != 0) {
        --planes;
    }
    kAL1 = planes * ci0HkWk;
    if (kAL1 != api.kAL1) {
        OP_LOGD(logTag_.c_str(), "Conv3D AscendC: [FOLD-TIME-INTO-M] kAL1 %u -> %lu to keep one kd group per AL1 block.",
                api.kAL1, static_cast<unsigned long>(kAL1));
        api.kAL1 = static_cast<uint32_t>(kAL1);
        api.kAL1Tail = alignCinKhKwKd % kAL1 == 0 ? static_cast<uint32_t>(kAL1)
                                                  : static_cast<uint32_t>(alignCinKhKwKd % kAL1);
    }
    api.cin1InAL1 = static_cast<uint32_t>(api.kAL1 / ci0HkWk);
    api.cin1InAL1Tail = static_cast<uint32_t>(api.kAL1Tail / ci0HkWk);

    // The kernel walks an AL1 block in kL0 chunks (multiKAL1 = kAL1 / kL0) and the B side in the
    // same chunks, so kL0 has to divide both.  The shrink above can land on a value that is a
    // multiple of kh*kw*k0 but not of kL0; follow ReCalculationKTilingWithGroups and drop kL0 to a
    // shared divisor rather than leave the L0 loop bounds inconsistent with the loaded tile.
    uint64_t kL0 = api.kL0;
    while (kL0 > k0 && (api.kAL1 % kL0 != 0 || api.kBL1 % kL0 != 0)) {
        kL0 -= k0;
    }
    if (kL0 != api.kL0) {
        OP_LOGD(logTag_.c_str(), "Conv3D AscendC: [FOLD-TIME-INTO-M] kL0 %u -> %lu to divide kAL1 and kBL1.",
                api.kL0, static_cast<unsigned long>(kL0));
        api.kL0 = static_cast<uint32_t>(kL0);
        uint64_t n0 = static_cast<uint64_t>(g_cubeMknMap.GetMKN(descInfo_.fMapDtype, MKN_N_IDX));
        api.kL0xorgCoAlignN0 = kL0 * AlignUp(static_cast<uint64_t>(api.orgCo), n0);
    }

    api.foldTimeIntoM = 1;
    api.mergedFrameRows = static_cast<uint16_t>(mergedFrameRows_);
    api.mergedValidRows = static_cast<uint16_t>(mergedValidRows_);
    api.mergedFramesOut = mergedFramesOut_;
    api.mergedHeadPadRows = mergedHeadPadRows_;
    api.mergedPlaneRows = mergedPlaneRows_;
}

// Map internal engine state into Conv3DV2TilingData::convRunInfo.
// Precondition: CheckAllParams() has passed and numBlocksResOpt_ has been selected.
void Conv3dTilingEngine::GetConv3DRunInfo(Ops::NN::Conv3dV2::Conv3DV2TilingData& tilingdata)
{
    OP_LOGD(logTag_.c_str(), "Filling Conv3DRunInfo from engine state.");

    auto& runInfo = tilingdata.convRunInfo;

    runInfo.batch = shapeInfo_.batch;
    runInfo.cin = shapeInfo_.cIn;
    runInfo.din = shapeInfo_.di;
    runInfo.hin = shapeInfo_.hi;
    runInfo.win = shapeInfo_.wi;
    runInfo.cout = shapeInfo_.cOut;
    runInfo.kd = shapeInfo_.kd;
    runInfo.kh = shapeInfo_.kh;
    runInfo.kw = shapeInfo_.kw;
    runInfo.dout = shapeInfo_.dOut;
    runInfo.hout = shapeInfo_.ho;
    runInfo.wout = shapeInfo_.wo;

    // Use the same selected block dimensions for convRunInfo and Conv3D API tiling.
    runInfo.batchDim = numBlocksResOpt_.batchDim;
    runInfo.mDim = numBlocksResOpt_.mDim;
    runInfo.nDim = numBlocksResOpt_.nDim;
    runInfo.doDim = numBlocksResOpt_.doDim;
    runInfo.groupDim = numBlocksResOpt_.groupDim;

    runInfo.strideH = static_cast<uint32_t>(attrInfo_.strideH);
    runInfo.strideW = static_cast<uint32_t>(attrInfo_.strideW);
    runInfo.strideD = static_cast<uint32_t>(attrInfo_.strideD);
    runInfo.dilationH = static_cast<uint32_t>(attrInfo_.dilationH);
    runInfo.dilationW = static_cast<uint32_t>(attrInfo_.dilationW);
    runInfo.dilationD = static_cast<uint32_t>(attrInfo_.dilationD);

    runInfo.padHead = static_cast<uint32_t>(attrInfo_.padHead);
    runInfo.padTail = static_cast<uint32_t>(attrInfo_.padTail);
    runInfo.padTop = static_cast<uint32_t>(attrInfo_.padTop);
    runInfo.padBottom = static_cast<uint32_t>(attrInfo_.padBottom);
    runInfo.padLeft = static_cast<uint32_t>(attrInfo_.padLeft);
    runInfo.padRight = static_cast<uint32_t>(attrInfo_.padRight);

    runInfo.hasBias = flagInfo_.hasBias ? 1U : 0U;
}

void Conv3dTilingEngine::PrintOpTilingData(const Ops::NN::Conv3dV2::Conv3DV2TilingData& tilingData) const
{
    const auto& runInfo = tilingData.convRunInfo;
    uint32_t k0 = g_cubeMknMap.GetMKN(descInfo_.fMapDtype, MKN_K_IDX);

    OP_LOGD(logTag_.c_str(),
            "GetConv3Dv2Tiling success, Tiling is: batch: %u, cin: %u, din: %u, hi: %lu, wi: %lu, cout: %u,"
            "kd: %u, kh: %u, kw: %u, dout: %u, hout: %lu, wout: %lu, batchDim: %u, doDim: %u,"
            "mDim: %u, nDim: %u, groupDim: %u, strideH: %u, strideW: %u, strideD: %u, dilationH: %u,"
            "dilationW: %u, dilationD: %u, padHead: %u, padTail: %u, padTop: %u, padBottom: %u,"
            "padLeft: %u, padRight: %u, hasBias: %u, k0: %u",
            runInfo.batch, runInfo.cin, runInfo.din, runInfo.hin, runInfo.win, runInfo.cout, runInfo.kd, runInfo.kh,
            runInfo.kw, runInfo.dout, runInfo.hout, runInfo.wout, runInfo.batchDim, runInfo.doDim, runInfo.mDim,
            runInfo.nDim, runInfo.groupDim, runInfo.strideH, runInfo.strideW, runInfo.strideD, runInfo.dilationH,
            runInfo.dilationW, runInfo.dilationD, runInfo.padHead, runInfo.padTail, runInfo.padTop, runInfo.padBottom,
            runInfo.padLeft, runInfo.padRight, runInfo.hasBias, k0);
}

void Conv3dTilingEngine::PrintApiTilingDataShapeInfo(const Ops::NN::Conv3dV2::Conv3DV2TilingData& tilingData) const
{
    const auto& api = tilingData.convApiTiling;
    OP_LOGD(logTag_.c_str(),
            "Conv3D AscendC: api tilingdata shapeInfo: groups: %u, orgDo: %lu, orgCo: %u, "
            "orgHo: %lu, orgWo: %lu, orgDi: %lu, orgCi: %u, orgHi: %lu, orgWi: %lu, kernelD: %u, "
            "kernelH: %u, kernelW: %u, groupOpt: %u, cinOpt: %u, coutOpt: %u, strideH: %u, "
            "strideW: %u, strideD: %u, dilationH: %u, dilationW: %u, dilationD: %u, "
            "padHead: %u, padTail: %u, padTop: %u, padBottom: %u, padLeft: %u, padRight: %u",
            api.groups, api.orgDo, api.orgCo, api.orgHo, api.orgWo, api.orgDi, api.orgCi, api.orgHi, api.orgWi,
            api.kernelD, api.kernelH, api.kernelW, api.groupOpt, api.cinOpt, api.coutOpt, api.strideH, api.strideW,
            api.strideD, api.dilationH, api.dilationW, api.dilationD, api.padHead, api.padTail, api.padTop,
            api.padBottom, api.padLeft, api.padRight);
}

void Conv3dTilingEngine::PrintApiTilingDataDecisionInfo(const Ops::NN::Conv3dV2::Conv3DV2TilingData& tilingData) const
{
    const auto& api = tilingData.convApiTiling;
    OP_LOGD(logTag_.c_str(),
            "Conv3D AscendC: api tilingdata shapeInfo: singleCoreCo: %u, singleCoreDo: %lu, "
            "singleCoreM: %lu, singleCoreGroupOpt: %u, mL0: %u, kL0: %u, nL0: %u, kAL1: %u, kBL1: %u, "
            "nBL1: %u, mAL1: %u, pBufferFlag: %u, offsetx: %d, bl1FullLoad: %u, al1FullLoad: %u, "
            "bl1BypassFlag: %u, iterateMNOrder: %u, biasFullLoadFlag: %u, fixpParamsFullLoadFlag: %u,"
            "hf32Enable: %u, hf32TransMode: %u, mUB: %u, nUB: %u, quantType: %u, scaleAndBiasLoadType: %u",
            api.singleCoreCo, api.singleCoreDo, api.singleCoreM, api.singleCoreGroupOpt, api.mL0, api.kL0, api.nL0,
            api.kAL1, api.kBL1, api.nBL1, api.mAL1, api.pBufferFlag, api.offsetx, api.bl1FullLoad, api.al1FullLoad,
            api.bl1BypassFlag, api.iterateMNOrder, api.biasFullLoadFlag, api.fixpParamsFullLoadFlag, api.hf32Enable,
            api.hf32TransMode, api.mUB, api.nUB, api.quantType, api.scaleAndBiasLoadType);
}

void Conv3dTilingEngine::PrintApiTilingDataScalarInfo(const Ops::NN::Conv3dV2::Conv3DV2TilingData& tilingData) const
{
    const auto& api = tilingData.convApiTiling;
    OP_LOGD(logTag_.c_str(),
            "Conv3D AscendC: api tilingdata scalarInfo: kernelHxkernelW: %lu, cin1xOriHixOriWixk0: %lu, "
            "oriHixOriWixk0: %lu, oriWixk0: %lu, orgHixWi: %lu, orgHoxWo: %lu, mAL1DivmL0: %u, "
            "nBL1DivnL0: %u, cin1InAL1: %u, kAL1Tail: %u, "
            "cin1InAL1Tail: %u, KBL1Divk0: %u, kBL1Tail: %u, KBL1TailDivk0: %u, nL0xk0: %u, kL0xorgCoAlignN0: %lu",
            api.kernelHxkernelW, api.cin1xOriHixOriWixk0, api.oriHixOriWixk0, api.oriWixk0, api.orgHixWi, api.orgHoxWo,
            api.mAL1DivmL0, api.nBL1DivnL0, api.cin1InAL1, api.kAL1Tail, api.cin1InAL1Tail, api.KBL1Divk0, api.kBL1Tail,
            api.KBL1TailDivk0, api.nL0xk0, api.kL0xorgCoAlignN0);
}

bool Conv3dTilingEngine::CheckDims(const std::vector<int64_t>& shape) const
{
    for (size_t i = 0; i < shape.size(); i++) {
        if (shape[i] <= 0) {
            return false;
        }
    }
    return true;
}

bool Conv3dTilingEngine::CheckStrideLegal()
{
    OP_LOGD(logTag_.c_str(), "Checking stride legality - D: %u, H: %u, W: %u", static_cast<uint32_t>(attrInfo_.strideD),
            static_cast<uint32_t>(attrInfo_.strideH), static_cast<uint32_t>(attrInfo_.strideW));

    if (attrInfo_.strideH <= 0 || attrInfo_.strideW <= 0 || attrInfo_.strideD <= 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(logTag_.c_str(), "strides",
                                              FormatValues(attrInfo_.strideD, attrInfo_.strideH, attrInfo_.strideW),
                                              "D, H and W strides must all be greater than zero");
        return false;
    }
    return true;
}

bool Conv3dTilingEngine::CheckDilationLegal()
{
    OP_LOGD(logTag_.c_str(), "Checking dilation legality - D: %u, H: %u, W: %u",
            static_cast<uint32_t>(attrInfo_.dilationD), static_cast<uint32_t>(attrInfo_.dilationH),
            static_cast<uint32_t>(attrInfo_.dilationW));

    if (attrInfo_.dilationH <= 0 || attrInfo_.dilationW <= 0 || attrInfo_.dilationD <= 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            logTag_.c_str(), "dilations", FormatValues(attrInfo_.dilationD, attrInfo_.dilationH, attrInfo_.dilationW),
            "D, H and W dilations must all be greater than zero");
        return false;
    }
    return true;
}

bool Conv3dTilingEngine::CheckPadLegal()
{
    OP_LOGD(logTag_.c_str(), "Checking padding legality - head: %u, tail: %u, up: %u, down: %u, left: %u, right: %u",
            static_cast<uint32_t>(attrInfo_.padHead), static_cast<uint32_t>(attrInfo_.padTail),
            static_cast<uint32_t>(attrInfo_.padTop), static_cast<uint32_t>(attrInfo_.padBottom),
            static_cast<uint32_t>(attrInfo_.padLeft), static_cast<uint32_t>(attrInfo_.padRight));

    // Check if padding values are non-negative (semantic legality only)
    if (attrInfo_.padHead < 0 || attrInfo_.padTail < 0 || attrInfo_.padTop < 0 || attrInfo_.padBottom < 0 ||
        attrInfo_.padLeft < 0 || attrInfo_.padRight < 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(logTag_.c_str(), "pads",
                                              FormatValues(attrInfo_.padHead, attrInfo_.padTail, attrInfo_.padTop,
                                                           attrInfo_.padBottom, attrInfo_.padLeft, attrInfo_.padRight),
                                              "all six padding values must be non-negative");
        return false;
    }
    return true;
}

bool Conv3dTilingEngine::CheckFmapShape()
{
    OP_LOGD(logTag_.c_str(), "Checking feature map shape - batch: %u, cIn: %u, di: %u, hi: %lu, wi: %lu",
            shapeInfo_.batch, shapeInfo_.cIn, shapeInfo_.di, shapeInfo_.hi, shapeInfo_.wi);

    // Check if all dimensions are positive
    if (shapeInfo_.batch <= 0 || shapeInfo_.cIn <= 0 || shapeInfo_.di <= 0 || shapeInfo_.hi <= 0 ||
        shapeInfo_.wi <= 0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            logTag_.c_str(), "x",
            FormatValues(shapeInfo_.batch, shapeInfo_.cIn, shapeInfo_.di, shapeInfo_.hi, shapeInfo_.wi),
            "N, C, D, H and W must all be greater than zero for the DAV_2201 tiling path");
        return false;
    }
    return true;
}

bool Conv3dTilingEngine::CheckWeightShape()
{
    OP_LOGD(logTag_.c_str(), "Checking weight shape - cOut: %u, kd: %u, kh: %u, kw: %u", shapeInfo_.cOut, shapeInfo_.kd,
            shapeInfo_.kh, shapeInfo_.kw);

    // Check if all dimensions are positive
    if (shapeInfo_.cOut <= 0 || shapeInfo_.kd <= 0 || shapeInfo_.kh <= 0 || shapeInfo_.kw <= 0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            logTag_.c_str(), "filter", FormatValues(shapeInfo_.cOut, shapeInfo_.kd, shapeInfo_.kh, shapeInfo_.kw),
            "reported N, D, H and W dimensions must all be greater than zero");
        return false;
    }

    // Check k0 validity
    auto k0 = g_cubeMknMap.GetMKN(descInfo_.fMapDtype, MKN_K_IDX);
    if (k0 == 0) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            logTag_.c_str(), "x", g_convDtypeToStr[descInfo_.fMapDtype],
            "the input dtype must have a nonzero Cube K0 mapping; supported types are FLOAT16, BF16, FLOAT32 and INT8");
        return false;
    }

    return true;
}

namespace {
using ConvDtype = Conv3dApiTiling::ConvDtype;

std::string FormatDtypes(const std::vector<ConvDtype>& types)
{
    std::string result = "[";
    const char* separator = "";
    for (const auto type : types) {
        result += separator;
        result += g_convDtypeToStr[type];
        separator = ", ";
    }
    return result + "]";
}

std::string FormatSupportedDtypes(const std::vector<std::vector<ConvDtype>>& combinations)
{
    std::string result;
    const char* separator = "";
    for (const auto& combination : combinations) {
        result += separator;
        result += FormatDtypes(combination);
        separator = ", ";
    }
    return result;
}

bool IsSupportedTypeCombo(const std::vector<ConvDtype>& paramsType,
                          const std::vector<std::vector<ConvDtype>>& supportedTypes, uint32_t paramsCnt)
{
    for (uint64_t kindsId = 0; kindsId < supportedTypes.size(); ++kindsId) {
        if (IsArrayEqual(paramsType, supportedTypes[kindsId], paramsCnt)) {
            return true;
        }
    }
    return false;
}

bool CheckPointWiseParamsDtypeWithBias(const char* logTag, const Conv3DEngineDescInfo& descInfo)
{
    std::vector<ConvDtype> paramsType = {descInfo.fMapDtype, descInfo.weightDtype, descInfo.biasDtype,
                                         descInfo.outDtype};

    OP_LOGD(logTag, "[PointWise] Checking data types with bias - fmap: %s, weight: %s, bias: %s, output: %s",
            g_convDtypeToStr[descInfo.fMapDtype].c_str(), g_convDtypeToStr[descInfo.weightDtype].c_str(),
            g_convDtypeToStr[descInfo.biasDtype].c_str(), g_convDtypeToStr[descInfo.outDtype].c_str());

    if (IsSupportedTypeCombo(paramsType, Conv3dApiTiling::POINTWISE_SUPPORTED_TYPES_WITH_BIAS,
                             Conv3dApiTiling::COUNT_PARAMS_BIAS)) {
        return true;
    }

    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
        logTag, "x, filter, bias, y",
        FormatDtypes({descInfo.fMapDtype, descInfo.weightDtype, descInfo.biasDtype, descInfo.outDtype}),
        "supported dtype tuples for pointwise convolution with bias are " +
            FormatSupportedDtypes(Conv3dApiTiling::POINTWISE_SUPPORTED_TYPES_WITH_BIAS));
    return false;
}

bool CheckPointWiseParamsDtypeWithoutBias(const char* logTag, const Conv3DEngineDescInfo& descInfo)
{
    std::vector<ConvDtype> paramsType = {descInfo.fMapDtype, descInfo.weightDtype, descInfo.outDtype};

    OP_LOGD(logTag, "[PointWise] Checking data types without bias - fmap: %s, weight: %s, output: %s",
            g_convDtypeToStr[descInfo.fMapDtype].c_str(), g_convDtypeToStr[descInfo.weightDtype].c_str(),
            g_convDtypeToStr[descInfo.outDtype].c_str());

    if (IsSupportedTypeCombo(paramsType, Conv3dApiTiling::POINTWISE_SUPPORTED_TYPES_WITHOUT_BIAS,
                             Conv3dApiTiling::COUNT_PARAMS_NO_BIAS)) {
        return true;
    }

    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
        logTag, "x, filter, y", FormatDtypes({descInfo.fMapDtype, descInfo.weightDtype, descInfo.outDtype}),
        "supported dtype tuples for pointwise convolution without bias are " +
            FormatSupportedDtypes(Conv3dApiTiling::POINTWISE_SUPPORTED_TYPES_WITHOUT_BIAS));
    return false;
}

bool CheckParamsDtypeWithScale(const char* logTag, const Conv3DEngineDescInfo& descInfo)
{
    std::vector<ConvDtype> paramsType = {descInfo.fMapDtype, descInfo.weightDtype, descInfo.biasDtype,
                                         descInfo.scaleDtype, descInfo.outDtype};

    OP_LOGD(logTag, "Checking data types with scale - fmap: %s, weight: %s, bias: %s, scale: %s, output: %s",
            g_convDtypeToStr[descInfo.fMapDtype].c_str(), g_convDtypeToStr[descInfo.weightDtype].c_str(),
            g_convDtypeToStr[descInfo.biasDtype].c_str(), g_convDtypeToStr[descInfo.scaleDtype].c_str(),
            g_convDtypeToStr[descInfo.outDtype].c_str());

    if (IsSupportedTypeCombo(paramsType, Conv3dApiTiling::SUPPORTED_TYPES_WITH_BIAS_SCALE,
                             Conv3dApiTiling::COUNT_PARAMS_BIAS_SCALE)) {
        return true;
    }

    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(logTag, "x, filter, bias, scale, y",
                                           FormatDtypes({descInfo.fMapDtype, descInfo.weightDtype, descInfo.biasDtype,
                                                         descInfo.scaleDtype, descInfo.outDtype}),
                                           "supported dtype tuples for quantized convolution with scale are " +
                                               FormatSupportedDtypes(Conv3dApiTiling::SUPPORTED_TYPES_WITH_BIAS_SCALE));
    return false;
}

bool CheckParamsDtypeWithBias(const char* logTag, const Conv3DEngineDescInfo& descInfo)
{
    std::vector<ConvDtype> paramsType = {descInfo.fMapDtype, descInfo.weightDtype, descInfo.biasDtype,
                                         descInfo.outDtype};

    OP_LOGD(logTag, "Checking data types with bias - fmap: %s, weight: %s, bias: %s, output: %s",
            g_convDtypeToStr[descInfo.fMapDtype].c_str(), g_convDtypeToStr[descInfo.weightDtype].c_str(),
            g_convDtypeToStr[descInfo.biasDtype].c_str(), g_convDtypeToStr[descInfo.outDtype].c_str());

    if (IsSupportedTypeCombo(paramsType, Conv3dApiTiling::SUPPORTED_TYPES_WITH_BIAS,
                             Conv3dApiTiling::COUNT_PARAMS_BIAS)) {
        return true;
    }

    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
        logTag, "x, filter, bias, y",
        FormatDtypes({descInfo.fMapDtype, descInfo.weightDtype, descInfo.biasDtype, descInfo.outDtype}),
        "supported dtype tuples for convolution with bias are " +
            FormatSupportedDtypes(Conv3dApiTiling::SUPPORTED_TYPES_WITH_BIAS));
    return false;
}

bool CheckParamsDtypeWithoutBias(const char* logTag, const Conv3DEngineDescInfo& descInfo)
{
    std::vector<ConvDtype> paramsType = {descInfo.fMapDtype, descInfo.weightDtype, descInfo.outDtype};

    OP_LOGD(logTag, "Checking data types without bias - fmap: %s, weight: %s, output: %s",
            g_convDtypeToStr[descInfo.fMapDtype].c_str(), g_convDtypeToStr[descInfo.weightDtype].c_str(),
            g_convDtypeToStr[descInfo.outDtype].c_str());

    if (IsSupportedTypeCombo(paramsType, Conv3dApiTiling::SUPPORTED_TYPES_WITHOUT_BIAS,
                             Conv3dApiTiling::COUNT_PARAMS_NO_BIAS)) {
        return true;
    }

    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(logTag, "x, filter, y",
                                           FormatDtypes({descInfo.fMapDtype, descInfo.weightDtype, descInfo.outDtype}),
                                           "supported dtype tuples for convolution without bias are " +
                                               FormatSupportedDtypes(Conv3dApiTiling::SUPPORTED_TYPES_WITHOUT_BIAS));
    return false;
}
} // namespace

bool Conv3dTilingEngine::CheckParamsDtype()
{
    // PointWise uses a different supported-type table (bias type differs for fp16).
    if (isPointWise) {
        // Scale is currently only supported by quant (INT8) kernels, which do not use pointwise tiling path.
        if (flagInfo_.hasScale) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                logTag_.c_str(), "scale",
                "scale is not supported by the pointwise convolution path; omit scale for this path");
            return false;
        }

        return flagInfo_.hasBias ? CheckPointWiseParamsDtypeWithBias(logTag_.c_str(), descInfo_) :
                                   CheckPointWiseParamsDtypeWithoutBias(logTag_.c_str(), descInfo_);
    }

    // Quant scale path: [fmap, weight, bias, scale, output].
    if (flagInfo_.hasScale) {
        return CheckParamsDtypeWithScale(logTag_.c_str(), descInfo_);
    }
    if (flagInfo_.hasBias) {
        return CheckParamsDtypeWithBias(logTag_.c_str(), descInfo_);
    }
    return CheckParamsDtypeWithoutBias(logTag_.c_str(), descInfo_);
}

bool Conv3dTilingEngine::CheckValidFormatCombo(Conv3dApiTiling::ConvFormat expectFmap,
                                               Conv3dApiTiling::ConvFormat expectWeight,
                                               Conv3dApiTiling::ConvFormat expectOut, const char* errMsg)
{
    if (descInfo_.fMapFormat != expectFmap || descInfo_.weightFormat != expectWeight ||
        descInfo_.outFormat != expectOut) {
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(logTag_.c_str(), "x, filter, y",
                                                Conv3dApiTiling::g_formatToStr.at(descInfo_.fMapFormat) + ", " +
                                                    Conv3dApiTiling::g_formatToStr.at(descInfo_.weightFormat) + ", " +
                                                    Conv3dApiTiling::g_formatToStr.at(descInfo_.outFormat),
                                                std::string(errMsg) + " Expected [x, filter, y] formats: [" +
                                                    Conv3dApiTiling::g_formatToStr.at(expectFmap) + ", " +
                                                    Conv3dApiTiling::g_formatToStr.at(expectWeight) + ", " +
                                                    Conv3dApiTiling::g_formatToStr.at(expectOut) + "]");
        return false;
    }
    return true;
}

bool Conv3dTilingEngine::CheckInputFormat()
{
    OP_LOGD(logTag_.c_str(), "Checking input format compatibility - mode: %s",
            isPointWise ? "Pointwise" : (flagInfo_.hasScale ? "Quant" : "Regular"));

    // Validate based on pointwise mode
    if (isPointWise) {
        // Pointwise mode: all tensors must be NCDHW
        if (!CheckValidFormatCombo(Conv3dApiTiling::ConvFormat::NCDHW, Conv3dApiTiling::ConvFormat::NCDHW,
                                   Conv3dApiTiling::ConvFormat::NCDHW,
                                   "Pointwise convolution (1x1x1 kernel) requires NCDHW format for all tensors.")) {
            return false;
        }
    } else if (flagInfo_.hasScale) {
        // Quant mode: NDC1HWC0 for fmap, FRACTAL_Z_3D for weight, NCDHW for output
        if (!CheckValidFormatCombo(Conv3dApiTiling::ConvFormat::NDC1HWC0, Conv3dApiTiling::ConvFormat::FRACTAL_Z_3D,
                                   Conv3dApiTiling::ConvFormat::NCDHW,
                                   "Quant convolution requires [NDC1HWC0, FRACTAL_Z_3D, NCDHW] formats.")) {
            return false;
        }
    } else if (!CheckValidFormatCombo(Conv3dApiTiling::ConvFormat::NDC1HWC0, Conv3dApiTiling::ConvFormat::FRACTAL_Z_3D,
                                      Conv3dApiTiling::ConvFormat::NDC1HWC0,
                                      "Regular convolution requires [NDC1HWC0, FRACTAL_Z_3D, NDC1HWC0] formats.")) {
        // Regular mode: NDC1HWC0 for fmap/output, FRACTAL_Z_3D for weight
        return false;
    }

    // Validate bias format if present
    if (flagInfo_.hasBias && descInfo_.biasFormat != Conv3dApiTiling::ConvFormat::ND) {
        OP_LOGE_FOR_INVALID_FORMAT(logTag_.c_str(), "bias", Conv3dApiTiling::g_formatToStr.at(descInfo_.biasFormat),
                                   "ND");
        return false;
    }

    // Validate scale format if present
    if (flagInfo_.hasScale && descInfo_.scaleFormat != Conv3dApiTiling::ConvFormat::ND) {
        OP_LOGE_FOR_INVALID_FORMAT(logTag_.c_str(), "scale", Conv3dApiTiling::g_formatToStr.at(descInfo_.scaleFormat),
                                   "ND");
        return false;
    }

    OP_LOGD(logTag_.c_str(), "Format validation passed");
    return true;
}

bool Conv3dTilingEngine::CheckPointWiseParams()
{
    if (!isPointWise) {
        return true;
    }

    if (attrInfo_.groups != 1) {
        OP_LOGE_FOR_INVALID_VALUE(logTag_.c_str(), "groups", std::to_string(attrInfo_.groups),
                                  "1 for pointwise convolution");
        return false;
    }

    if (attrInfo_.strideD != 1 || attrInfo_.strideH != 1 || attrInfo_.strideW != 1) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(logTag_.c_str(), "strides",
                                              FormatValues(attrInfo_.strideD, attrInfo_.strideH, attrInfo_.strideW),
                                              "D, H and W strides must all equal one for pointwise convolution");
        return false;
    }

    if (attrInfo_.dilationD != 1 || attrInfo_.dilationH != 1 || attrInfo_.dilationW != 1) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            logTag_.c_str(), "dilations", FormatValues(attrInfo_.dilationD, attrInfo_.dilationH, attrInfo_.dilationW),
            "D, H and W dilations must all equal one for pointwise convolution");
        return false;
    }

    if (attrInfo_.padHead != 0 || attrInfo_.padTail != 0 || attrInfo_.padTop != 0 || attrInfo_.padBottom != 0 ||
        attrInfo_.padLeft != 0 || attrInfo_.padRight != 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(logTag_.c_str(), "pads",
                                              FormatValues(attrInfo_.padHead, attrInfo_.padTail, attrInfo_.padTop,
                                                           attrInfo_.padBottom, attrInfo_.padLeft, attrInfo_.padRight),
                                              "all six padding values must equal zero for pointwise convolution");
        return false;
    }

    OP_LOGD(logTag_.c_str(), "Pointwise parameter validation passed");
    return true;
}

bool Conv3dTilingEngine::CheckLoad3DLimits()
{
    // LOAD3D limits for stride
    if (attrInfo_.strideH > LOAD3D_MAX_STRIDE_H_W || attrInfo_.strideW > LOAD3D_MAX_STRIDE_H_W) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            logTag_.c_str(), "strides", FormatValues(attrInfo_.strideH, attrInfo_.strideW),
            "H and W strides must not exceed " + std::to_string(LOAD3D_MAX_STRIDE_H_W) + " for LOAD3D");
        return false;
    }

    // LOAD3D limits for padding (only dimensions actually used by Load3D)
    if (attrInfo_.padTop > LOAD3D_MAX_PAD || attrInfo_.padBottom > LOAD3D_MAX_PAD ||
        attrInfo_.padLeft > LOAD3D_MAX_PAD || attrInfo_.padRight > LOAD3D_MAX_PAD) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            logTag_.c_str(), "pads",
            FormatValues(attrInfo_.padTop, attrInfo_.padBottom, attrInfo_.padLeft, attrInfo_.padRight),
            "top, bottom, left and right padding must not exceed " + std::to_string(LOAD3D_MAX_PAD) + " for LOAD3D");
        return false;
    }

    // LOAD3D limits for dilation
    if (attrInfo_.dilationH > LOAD3D_MAX_DILATION_H_W || attrInfo_.dilationW > LOAD3D_MAX_DILATION_H_W) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            logTag_.c_str(), "dilations", FormatValues(attrInfo_.dilationH, attrInfo_.dilationW),
            "H and W dilations must not exceed " + std::to_string(LOAD3D_MAX_DILATION_H_W) + " for LOAD3D");
        return false;
    }

    // LOAD3D limits for filter size
    if (shapeInfo_.kh > LOAD3D_MAX_FILTER_H_W || shapeInfo_.kw > LOAD3D_MAX_FILTER_H_W) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            logTag_.c_str(), "filter", FormatValues(shapeInfo_.kh, shapeInfo_.kw),
            "H and W dimensions must not exceed " + std::to_string(LOAD3D_MAX_FILTER_H_W) + " for LOAD3D");
        return false;
    }

    // Check LOAD3D posk limit
    uint32_t load3dPoskLimit = MAX_16_BIT_NUM;
    uint32_t k0 = g_cubeMknMap.GetMKN(descInfo_.fMapDtype, MKN_K_IDX);
    uint64_t load3dPosk = static_cast<uint64_t>(shapeInfo_.kh) * static_cast<uint64_t>(shapeInfo_.kw) *
                          static_cast<uint64_t>(k0);
    if (load3dPosk > load3dPoskLimit) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            logTag_.c_str(), "filter",
            "Kh * Kw * K0=" + std::to_string(load3dPosk) + " exceeds LOAD3D limit " + std::to_string(load3dPoskLimit));
        return false;
    }

    return true;
}

bool Conv3dTilingEngine::CheckInputShapeWithPad()
{
    int64_t idPad = static_cast<int64_t>(shapeInfo_.di) + static_cast<int64_t>(attrInfo_.padHead) +
                    static_cast<int64_t>(attrInfo_.padTail) -
                    static_cast<int64_t>(attrInfo_.dilationD) * (static_cast<int64_t>(shapeInfo_.kd) - 1LL) - 1LL;

    int64_t ihPad = static_cast<int64_t>(shapeInfo_.hi) + static_cast<int64_t>(attrInfo_.padTop) +
                    static_cast<int64_t>(attrInfo_.padBottom) -
                    static_cast<int64_t>(attrInfo_.dilationH) * (static_cast<int64_t>(shapeInfo_.kh) - 1LL) - 1LL;

    int64_t iwPad = static_cast<int64_t>(shapeInfo_.wi) + static_cast<int64_t>(attrInfo_.padLeft) +
                    static_cast<int64_t>(attrInfo_.padRight) -
                    static_cast<int64_t>(attrInfo_.dilationW) * (static_cast<int64_t>(shapeInfo_.kw) - 1LL) - 1LL;

    if (idPad < 0 || ihPad < 0 || iwPad < 0) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            logTag_.c_str(), "x, filter, pads, dilations",
            "x DHW=" + FormatValues(shapeInfo_.di, shapeInfo_.hi, shapeInfo_.wi) +
                "; filter DHW=" + FormatValues(shapeInfo_.kd, shapeInfo_.kh, shapeInfo_.kw) + "; pads=" +
                FormatValues(attrInfo_.padHead, attrInfo_.padTail, attrInfo_.padTop, attrInfo_.padBottom,
                             attrInfo_.padLeft, attrInfo_.padRight) +
                "; dilations DHW=" + FormatValues(attrInfo_.dilationD, attrInfo_.dilationH, attrInfo_.dilationW),
            "the padded input extent must be at least the dilated filter extent in every spatial dimension; "
            "computed differences=" +
                FormatValues(idPad, ihPad, iwPad));
        return false;
    }

    return true;
}

bool Conv3dTilingEngine::CheckOutputShapeConsistency()
{
    int64_t expectDo = (static_cast<int64_t>(shapeInfo_.di) + attrInfo_.padHead + attrInfo_.padTail -
                        attrInfo_.dilationD * (static_cast<int64_t>(shapeInfo_.kd) - 1LL) - 1LL) /
                           attrInfo_.strideD +
                       1LL;
    int64_t expectHo = (static_cast<int64_t>(shapeInfo_.hi) + attrInfo_.padTop + attrInfo_.padBottom -
                        attrInfo_.dilationH * (static_cast<int64_t>(shapeInfo_.kh) - 1LL) - 1LL) /
                           attrInfo_.strideH +
                       1LL;
    int64_t expectWo = (static_cast<int64_t>(shapeInfo_.wi) + attrInfo_.padLeft + attrInfo_.padRight -
                        attrInfo_.dilationW * (static_cast<int64_t>(shapeInfo_.kw) - 1LL) - 1LL) /
                           attrInfo_.strideW +
                       1LL;

    if (outputBatch_ != static_cast<int64_t>(shapeInfo_.batch) ||
        outputCOut_ != static_cast<int64_t>(shapeInfo_.cOut) || expectDo != static_cast<int64_t>(shapeInfo_.dOut) ||
        expectHo != static_cast<int64_t>(shapeInfo_.ho) || expectWo != static_cast<int64_t>(shapeInfo_.wo)) {
        OP_LOGE_FOR_INVALID_SHAPE(
            logTag_.c_str(), "y",
            FormatValues(outputBatch_, outputCOut_, shapeInfo_.dOut, shapeInfo_.ho, shapeInfo_.wo),
            FormatValues(shapeInfo_.batch, shapeInfo_.cOut, expectDo, expectHo, expectWo));
        return false;
    }

    return true;
}

bool Conv3dTilingEngine::CheckBiasShape()
{
    if (!flagInfo_.hasBias) {
        return true;
    }

    if (biasShape_.empty()) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(logTag_.c_str(), "bias", std::to_string(biasShape_.size()),
                                     std::to_string(FORMAT_ND_DIM));
        return false;
    }

    if (biasShape_.size() != FORMAT_ND_DIM) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(logTag_.c_str(), "bias", std::to_string(biasShape_.size()),
                                     std::to_string(FORMAT_ND_DIM));
        return false;
    }

    if (biasShape_[0] != static_cast<int64_t>(shapeInfo_.cOut)) {
        OP_LOGE_FOR_INVALID_SHAPE(logTag_.c_str(), "bias", FormatValues(biasShape_[0]), FormatValues(shapeInfo_.cOut));
        return false;
    }

    return true;
}

bool Conv3dTilingEngine::CheckScaleShape()
{
    if (!flagInfo_.hasScale) {
        return true;
    }

    if (scaleShape_.empty()) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(logTag_.c_str(), "scale", std::to_string(scaleShape_.size()),
                                     std::to_string(FORMAT_ND_DIM));
        return false;
    }

    if (scaleShape_.size() != FORMAT_ND_DIM) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(logTag_.c_str(), "scale", std::to_string(scaleShape_.size()),
                                     std::to_string(FORMAT_ND_DIM));
        return false;
    }

    if (scaleShape_[0] != static_cast<int64_t>(shapeInfo_.cOut)) {
        OP_LOGE_FOR_INVALID_SHAPE(logTag_.c_str(), "scale", FormatValues(scaleShape_[0]),
                                  FormatValues(shapeInfo_.cOut));
        return false;
    }

    return true;
}

bool Conv3dTilingEngine::CheckParamsOverflow()
{
    uint64_t k0 = g_cubeMknMap.GetMKN(descInfo_.fMapDtype, MKN_K_IDX);
    uint64_t n0 = g_cubeMknMap.GetMKN(descInfo_.fMapDtype, MKN_N_IDX);
    uint64_t prod = 0;

    bool isOverflow = Conv3dCommon::MulWithOverflowCheck(
                          prod, static_cast<uint64_t>(shapeInfo_.batch), static_cast<uint64_t>(shapeInfo_.di),
                          static_cast<uint64_t>(attrInfo_.groupOpt), CeilDiv(shapeInfo_.cinOpt, k0),
                          static_cast<uint64_t>(shapeInfo_.hi), static_cast<uint64_t>(shapeInfo_.wi),
                          k0 * Conv3dApiTiling::g_dtypeSizeTab.at(descInfo_.fMapDtype)) ||
                      Conv3dCommon::MulWithOverflowCheck(
                          prod, static_cast<uint64_t>(attrInfo_.groupOpt), static_cast<uint64_t>(shapeInfo_.kd),
                          CeilDiv(shapeInfo_.cinOpt, k0), static_cast<uint64_t>(shapeInfo_.kh),
                          static_cast<uint64_t>(shapeInfo_.kw), CeilDiv(shapeInfo_.coutOpt, n0),
                          n0 * k0 * Conv3dApiTiling::g_dtypeSizeTab.at(descInfo_.weightDtype)) ||
                      Conv3dCommon::MulWithOverflowCheck(
                          prod, static_cast<uint64_t>(shapeInfo_.batch), static_cast<uint64_t>(shapeInfo_.dOut),
                          static_cast<uint64_t>(attrInfo_.groupOpt), CeilDiv(shapeInfo_.coutOpt, k0),
                          static_cast<uint64_t>(shapeInfo_.ho), static_cast<uint64_t>(shapeInfo_.wo),
                          k0 * Conv3dApiTiling::g_dtypeSizeTab.at(descInfo_.outDtype));
    if (isOverflow) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            logTag_.c_str(), "x, filter, y",
            "x NCDHW=" + FormatValues(shapeInfo_.batch, shapeInfo_.cIn, shapeInfo_.di, shapeInfo_.hi, shapeInfo_.wi) +
                "; filter N,D,H,W=" + FormatValues(shapeInfo_.cOut, shapeInfo_.kd, shapeInfo_.kh, shapeInfo_.kw) +
                "; y DHW=" + FormatValues(shapeInfo_.dOut, shapeInfo_.ho, shapeInfo_.wo),
            "the products of aligned storage dimensions and dtype byte size must fit in uint64_t");
        return false;
    }

    return true;
}

void Conv3dTilingEngine::CheckShapeSizeLimits()
{
    OP_LOGD(logTag_.c_str(), "Checking shape size limits (warnings only)");

    // Check all shape dimensions against MAX_ORI_ONE_DIM_SIZE (1,000,000)
    CheckFmapShapeSizeLimits();
    CheckWeightShapeSizeLimits();
    CheckOutputShapeSizeLimits();
    CheckAttrShapeSizeLimits();
}

void Conv3dTilingEngine::CheckFmapShapeSizeLimits()
{
    // Check input feature map dimensions
    if (shapeInfo_.batch > MAX_ORI_ONE_DIM_SIZE) {
        OP_LOGW(logTag_.c_str(), "Conv3D AscendC: Batch (%u) is out of range[1, %lu].", shapeInfo_.batch,
                MAX_ORI_ONE_DIM_SIZE);
    }
    if (shapeInfo_.cIn > MAX_ORI_ONE_DIM_SIZE) {
        OP_LOGW(logTag_.c_str(), "Conv3D AscendC: Cin (%u) is out of range[1, %lu].", shapeInfo_.cIn,
                MAX_ORI_ONE_DIM_SIZE);
    }
    if (shapeInfo_.di > MAX_ORI_ONE_DIM_SIZE) {
        OP_LOGW(logTag_.c_str(), "Conv3D AscendC: Din (%u) is out of range[1, %lu].", shapeInfo_.di,
                MAX_ORI_ONE_DIM_SIZE);
    }
    if (shapeInfo_.hi > MAX_ORI_ONE_DIM_SIZE) {
        OP_LOGW(logTag_.c_str(), "Conv3D AscendC: Hin (%lu) is out of range[1, %lu].", shapeInfo_.hi,
                MAX_ORI_ONE_DIM_SIZE);
    }
    if (shapeInfo_.wi > MAX_ORI_ONE_DIM_SIZE) {
        OP_LOGW(logTag_.c_str(), "Conv3D AscendC: Win (%lu) is out of range[1, %lu].", shapeInfo_.wi,
                MAX_ORI_ONE_DIM_SIZE);
    }

    // Check total feature map size
    uint64_t fmapSize = static_cast<uint64_t>(shapeInfo_.batch) * static_cast<uint64_t>(shapeInfo_.cIn) *
                        static_cast<uint64_t>(shapeInfo_.di) * shapeInfo_.hi * shapeInfo_.wi;
    if (fmapSize > MAX_ORI_FMAP_SIZE) {
        OP_LOGW(logTag_.c_str(), "Conv3D AscendC: Batch*Cin*Din*Hin*Win (%lu) is out of range[1, %lu].", fmapSize,
                MAX_ORI_FMAP_SIZE);
    }
}

void Conv3dTilingEngine::CheckWeightShapeSizeLimits()
{
    // Check weight dimensions
    if (shapeInfo_.cOut > MAX_ORI_ONE_DIM_SIZE) {
        OP_LOGW(logTag_.c_str(), "Conv3D AscendC: Cout (%u) is out of range[1, %lu].", shapeInfo_.cOut,
                MAX_ORI_ONE_DIM_SIZE);
    }
    if (shapeInfo_.kd > MAX_ORI_ONE_DIM_SIZE) {
        OP_LOGW(logTag_.c_str(), "Conv3D AscendC: KD (%u) is out of range[1, %lu].", shapeInfo_.kd,
                MAX_ORI_ONE_DIM_SIZE);
    }
    if (shapeInfo_.kh > MAX_ORI_ONE_DIM_SIZE) {
        OP_LOGW(logTag_.c_str(), "Conv3D AscendC: KH (%u) is out of range[1, %lu].", shapeInfo_.kh,
                MAX_ORI_ONE_DIM_SIZE);
    }
    if (shapeInfo_.kw > MAX_ORI_ONE_DIM_SIZE) {
        OP_LOGW(logTag_.c_str(), "Conv3D AscendC: KW (%u) is out of range[1, %lu].", shapeInfo_.kw,
                MAX_ORI_ONE_DIM_SIZE);
    }
}

void Conv3dTilingEngine::CheckOutputShapeSizeLimits()
{
    // Check output dimensions
    if (shapeInfo_.ho > MAX_ORI_ONE_DIM_SIZE) {
        OP_LOGW(logTag_.c_str(), "Conv3D AscendC: Hout (%lu) is out of range[1, %lu].", shapeInfo_.ho,
                MAX_ORI_ONE_DIM_SIZE);
    }
    if (shapeInfo_.wo > MAX_ORI_ONE_DIM_SIZE) {
        OP_LOGW(logTag_.c_str(), "Conv3D AscendC: Wout (%lu) is out of range[1, %lu].", shapeInfo_.wo,
                MAX_ORI_ONE_DIM_SIZE);
    }
    if (shapeInfo_.dOut > MAX_ORI_ONE_DIM_SIZE) {
        OP_LOGW(logTag_.c_str(), "Conv3D AscendC: Dout (%u) is out of range[1, %lu].", shapeInfo_.dOut,
                MAX_ORI_ONE_DIM_SIZE);
    }
}

void Conv3dTilingEngine::CheckAttrShapeSizeLimits()
{
    // Check stride and dilation dimensions (legacy code checks these)
    if (attrInfo_.strideD > static_cast<int64_t>(MAX_ORI_ONE_DIM_SIZE)) {
        OP_LOGW(logTag_.c_str(), "Conv3D AscendC: StrideD (%ld) is out of range[1, %lu].", attrInfo_.strideD,
                MAX_ORI_ONE_DIM_SIZE);
    }
    if (attrInfo_.dilationD > static_cast<int64_t>(MAX_ORI_ONE_DIM_SIZE)) {
        OP_LOGW(logTag_.c_str(), "Conv3D AscendC: DilationD (%ld) is out of range[1, %lu].", attrInfo_.dilationD,
                MAX_ORI_ONE_DIM_SIZE);
    }
    if (attrInfo_.padHead > static_cast<int64_t>(MAX_ORI_ONE_DIM_SIZE) ||
        attrInfo_.padTail > static_cast<int64_t>(MAX_ORI_ONE_DIM_SIZE)) {
        OP_LOGW(logTag_.c_str(), "Conv3D AscendC: PadHead/PadTail (%ld/%ld) is out of range[1, %lu].",
                attrInfo_.padHead, attrInfo_.padTail, MAX_ORI_ONE_DIM_SIZE);
    }
}

bool Conv3dTilingEngine::CheckAllParams()
{
    struct CheckItem {
        bool (Conv3dTilingEngine::*func)();
        const char* errMsg;
    };

    static const CheckItem kAttrTensorAndConstraintChecks[] = {

        // Attribute legality checks.
        {&Conv3dTilingEngine::CheckStrideLegal, "CheckAllParams failed: invalid stride configuration."},
        {&Conv3dTilingEngine::CheckDilationLegal, "CheckAllParams failed: invalid dilation configuration."},
        {&Conv3dTilingEngine::CheckPadLegal, "CheckAllParams failed: invalid padding configuration."},

        // Tensor shape/dtype/format checks.
        {&Conv3dTilingEngine::CheckFmapShape, "CheckAllParams failed: invalid feature map shape."},
        {&Conv3dTilingEngine::CheckWeightShape, "CheckAllParams failed: invalid weight shape."},
        {&Conv3dTilingEngine::CheckParamsDtype, "CheckAllParams failed: unsupported parameter data type combination."},
        {&Conv3dTilingEngine::CheckInputFormat, "CheckAllParams failed: invalid format configuration."},
        {&Conv3dTilingEngine::CheckPointWiseParams, "CheckAllParams failed: invalid pointwise convolution parameters."},
        {&Conv3dTilingEngine::CheckBiasShape, "CheckAllParams failed: invalid bias shape."},
        {&Conv3dTilingEngine::CheckScaleShape, "CheckAllParams failed: invalid scale shape."},

        // Cross-parameter consistency + hardware limit checks.
        {&Conv3dTilingEngine::CheckInputShapeWithPad,
         "CheckAllParams failed: input shape incompatible with pad/dilation/stride."},
        {&Conv3dTilingEngine::CheckOutputShapeConsistency,
         "CheckAllParams failed: output shape is inconsistent with input/weight/attrs."},
        {&Conv3dTilingEngine::CheckLoad3DLimits,
         "CheckAllParams failed: configuration violates LOAD3D hardware limits."},
    };

    for (const auto& check : kAttrTensorAndConstraintChecks) {
        if (!(this->*check.func)()) {
            OP_LOGE_WITHOUT_REPORT(logTag_.c_str(), "%s", check.errMsg);
            return false;
        }
    }

    CheckShapeSizeLimits(); // Warning-only checks, doesn't fail validation

    static const CheckItem kGroupOverflowChecks[] = {

        // Group/overflow checks.
        {&Conv3dTilingEngine::GetGroupConvOpt, "CheckAllParams failed: failed to compute optimal group parameters."},
        {&Conv3dTilingEngine::CheckParamsOverflow, "CheckAllParams failed: parameter size overflow detected."},
    };

    for (const auto& check : kGroupOverflowChecks) {
        if (!(this->*check.func)()) {
            OP_LOGE_WITHOUT_REPORT(logTag_.c_str(), "%s", check.errMsg);
            return false;
        }
    }

    return true;
}

bool Conv3dTilingEngine::GetGroupConvOpt()
{
    OP_LOGD(logTag_.c_str(), "Computing group optimization parameters");

    Conv3dApiTiling::Conv3DOriGroupInfo oriGroupInfo;
    oriGroupInfo.groups = static_cast<int32_t>(attrInfo_.groups);
    oriGroupInfo.cin = static_cast<int32_t>(shapeInfo_.cIn);
    oriGroupInfo.cout = static_cast<int32_t>(shapeInfo_.cOut);
    oriGroupInfo.dtype = descInfo_.fMapDtype;

    Conv3dApiTiling::Conv3DGroupOptInfo groupOptInfo;
    conv3dApiTiling_ = Conv3dApiTiling::Conv3dTiling();
    if (!conv3dApiTiling_.CalOptGroupParams(oriGroupInfo, groupOptInfo)) {
        OP_LOGE(logTag_.c_str(), "Conv3D AscendC: only support groups, cIn, cOut greater than zero; "
                                 "cIn and cOut should be multiple of groups when groups greater than one; "
                                 "cinOpt and coutOpt should not exceed INT64_MAX.");
        return false;
    }

    attrInfo_.groupOpt = static_cast<uint64_t>(groupOptInfo.groupOpt);
    shapeInfo_.cinOpt = static_cast<uint64_t>(groupOptInfo.cinOpt);
    shapeInfo_.coutOpt = static_cast<uint64_t>(groupOptInfo.coutOpt);

    return true;
}

bool Conv3dTilingEngine::ComputeNumBlocks()
{
    OP_LOGD(logTag_.c_str(), "Computing block dimension decisions");

    // Get block dimension ranges
    GetNumBlocksRange();

    // Initialize block dimension
    GetNumBlocksInit();

    // Perform core block dimension decision
    CoreNumBlocksDecision();

    OP_LOGD(logTag_.c_str(), "Block dimension computed - batch: %u, m: %u, n: %u, do: %u, group: %u",
            numBlocksResOpt_.batchDim, numBlocksResOpt_.mDim, numBlocksResOpt_.nDim, numBlocksResOpt_.doDim,
            numBlocksResOpt_.groupDim);

    return true;
}

bool Conv3dTilingEngine::ComputeApiTiling(Ops::NN::Conv3dV2::Conv3DV2TilingData& tilingdata)
{
    OP_LOGD(logTag_.c_str(), "Computing API tiling data");

    bool status = GetConv3dApiTiling(tilingdata);
    if (!status) {
        OP_LOGE_WITHOUT_REPORT(logTag_.c_str(), "Failed to compute API tiling");
        return false;
    }

    OP_LOGD(logTag_.c_str(), "API tiling computed successfully");
    return true;
}

void Conv3dTilingEngine::NumBlocksDecision()
{
    OP_LOGD(logTag_.c_str(), "Starting block dimension decision");

    (void)ComputeNumBlocks();
}

void Conv3dTilingEngine::GetNumBlocksRange()
{
    OP_LOGD(logTag_.c_str(), "Getting block dimension ranges");

    CalcCommFactor(platformInfo_.aicoreNum, platformInfo_.aicoreNum, numBlocksRanges_.aicNumRange);
    // batchRange
    CalcCommFactor(shapeInfo_.batch, platformInfo_.aicoreNum, numBlocksRanges_.batchRange);
    if (shapeInfo_.batch >= BATCH_AICORE_COF * platformInfo_.aicoreNum) {
        numBlocksRanges_.batchRange = numBlocksRanges_.aicNumRange;
    } else {
        NumBlocksFactorMix(shapeInfo_.batch, numBlocksRanges_.batchRange, numBlocksRanges_.aicNumRange);
    }
    // nRange
    uint32_t n0 = g_cubeMknMap.GetMKN(descInfo_.fMapDtype, MKN_N_IDX);
    CalcCommFactor(CeilDiv(shapeInfo_.coutOpt, n0), platformInfo_.aicoreNum, numBlocksRanges_.nRange);
    if (outputOrder_ == Conv3dApiTiling::M_Mode) {
        // mRange
        uint32_t m0 = g_cubeMknMap.GetMKN(descInfo_.fMapDtype, MKN_M_IDX);
        uint64_t m1 = CeilDiv(shapeInfo_.ho * shapeInfo_.wo, m0);
        CalcCommFactor(m1, platformInfo_.aicoreNum, numBlocksRanges_.mRange);
        NumBlocksFactorMix(m1, numBlocksRanges_.mRange, numBlocksRanges_.aicNumRange);
    } else {
        // hoRange
        CalcCommFactor(shapeInfo_.ho, platformInfo_.aicoreNum, numBlocksRanges_.mRange);
        NumBlocksFactorMix(shapeInfo_.ho, numBlocksRanges_.mRange, numBlocksRanges_.aicNumRange);
    }
    // doRange
    CalcCommFactor(shapeInfo_.dOut, platformInfo_.aicoreNum, numBlocksRanges_.doRange);
    NumBlocksFactorMix(shapeInfo_.dOut, numBlocksRanges_.doRange, numBlocksRanges_.aicNumRange);
    // groupRange
    if (attrInfo_.groups == 1) {
        GetNumBlocksRangeforGroupRange(numBlocksRanges_.groupRange);
    } else {
        CalcCommFactor(attrInfo_.groupOpt, platformInfo_.aicoreNum, numBlocksRanges_.groupRange);
    }
}

void Conv3dTilingEngine::GetNumBlocksInit()
{
    OP_LOGD(logTag_.c_str(), "Initializing block dimensions");

    numBlocksInit_.resize(NUMBLOCKS_DEC_NUM, 1);
    if (!numBlocksRanges_.batchRange.empty()) {
        numBlocksInit_[NUMBLOCKS_BATCH_IDX] = numBlocksRanges_.batchRange[0];
    }
    if (!numBlocksRanges_.mRange.empty()) {
        numBlocksInit_[NUMBLOCKS_M_IDX] = numBlocksRanges_.mRange[0];
    }
    if (!numBlocksRanges_.nRange.empty()) {
        numBlocksInit_[NUMBLOCKS_N_IDX] = numBlocksRanges_.nRange[0];
    }
    if (!numBlocksRanges_.doRange.empty()) {
        numBlocksInit_[NUMBLOCKS_DO_IDX] = numBlocksRanges_.doRange[0];
    }
    if (!numBlocksRanges_.groupRange.empty()) {
        numBlocksInit_[NUMBLOCKS_GROUP_IDX] = numBlocksRanges_.groupRange[0];
    }

    numBlocksConst_.m0 = g_cubeMknMap.GetMKN(descInfo_.fMapDtype, MKN_M_IDX);
    numBlocksConst_.k0 = g_cubeMknMap.GetMKN(descInfo_.fMapDtype, MKN_K_IDX);
    numBlocksConst_.n0 = g_cubeMknMap.GetMKN(descInfo_.fMapDtype, MKN_N_IDX);
    numBlocksConst_.ci1 = CeilDiv(shapeInfo_.cinOpt, numBlocksConst_.k0);
    numBlocksConst_.co1 = CeilDiv(shapeInfo_.coutOpt, numBlocksConst_.n0);
}

void Conv3dTilingEngine::CoreNumBlocksDecision()
{
    OP_LOGD(logTag_.c_str(), "Performing core block dimension decision");

    optiling::Conv3dOpsTiling::NumBlocksRes numBlocksResTmp;
    InitNumBlocksRes(numBlocksResTmp);
    std::vector<std::vector<uint32_t>> allRanges(NUMBLOCKS_DEC_NUM, std::vector<uint32_t>(1, 1));
    allRanges[NUMBLOCKS_BATCH_IDX] = numBlocksRanges_.batchRange;
    allRanges[NUMBLOCKS_M_IDX] = numBlocksRanges_.mRange;
    allRanges[NUMBLOCKS_N_IDX] = numBlocksRanges_.nRange;
    allRanges[NUMBLOCKS_DO_IDX] = numBlocksRanges_.doRange;
    allRanges[NUMBLOCKS_GROUP_IDX] = numBlocksRanges_.groupRange;
    std::vector<uint32_t> dimsRecord;
    NumBlocksDecisionBackTrack(numBlocksResTmp, allRanges, NUMBLOCKS_BATCH_IDX, dimsRecord);
    numBlocksRes_ = numBlocksResTmp;
    numBlocksResOpt_ = numBlocksRes_;

    /**
     * Re-run the search after filtering doRange, but accept the multi-axis result only if it is a valid selected
     * tiling contract and does not regress the host cost model. The selected dims will be used by both convRunInfo and
     * Conv3D API tiling, so baseline/optimized single-core shapes must not be mixed later.
     */
    InitNumBlocksRes(numBlocksResTmp);
    // filter the d-axis aicore partitioning range to avoid unused idle-core scenarios in its candidate values
    NumBlocksRangesFilter(shapeInfo_.dOut, numBlocksRanges_.doRange);
    allRanges[NUMBLOCKS_DO_IDX] = numBlocksRanges_.doRange;
    dimsRecord.clear();
    NumBlocksDecisionBackTrack(numBlocksResTmp, allRanges, NUMBLOCKS_BATCH_IDX, dimsRecord);
    if (numBlocksRes_.doDim > DO_DIM_FILTER_THRESHOLD) {
        OP_LOGD(logTag_.c_str(),
                "Using original block dimensions: doDim (%u) > threshold (%u), keeping original block dimensions",
                numBlocksRes_.doDim, DO_DIM_FILTER_THRESHOLD);
    } else if (numBlocksResTmp.minCost > numBlocksRes_.minCost) {
        OP_LOGD(logTag_.c_str(),
                "Rejecting optimized block dimensions: optimized cost (%lu) is greater than baseline cost (%lu)",
                numBlocksResTmp.minCost, numBlocksRes_.minCost);
    } else if (!ValidateOptimizedTilingContract(numBlocksResTmp)) {
        OP_LOGD(logTag_.c_str(), "Rejecting optimized block dimensions because selected tiling contract is invalid.");
    } else {
        OP_LOGD(logTag_.c_str(), "Accepting optimized block dimensions: batch %u, m %u, n %u, do %u, group %u",
                numBlocksResTmp.batchDim, numBlocksResTmp.mDim, numBlocksResTmp.nDim, numBlocksResTmp.doDim,
                numBlocksResTmp.groupDim);
        numBlocksResOpt_ = numBlocksResTmp;
    }

    // The legacy average-cost model can leave remainder imbalance on the critical core. Evaluate the same
    // bounded factor space with an exact ceil-divided critical-core proxy, and adopt it only for the arch22
    // BF16 regular M-mode path after the frozen critical-work and data-movement gates pass.
    const bool exactBalanceEligible =
        !UsesPointWisePath() && outputOrder_ == Conv3dApiTiling::M_Mode && attrInfo_.groups == 1 &&
        !flagInfo_.hasScale && descInfo_.fMapDtype == Conv3dApiTiling::ConvDtype::BF16 &&
        descInfo_.weightDtype == Conv3dApiTiling::ConvDtype::BF16 &&
        descInfo_.outDtype == Conv3dApiTiling::ConvDtype::BF16 &&
        descInfo_.fMapFormat == Conv3dApiTiling::ConvFormat::NDC1HWC0 &&
        descInfo_.weightFormat == Conv3dApiTiling::ConvFormat::FRACTAL_Z_3D &&
        descInfo_.outFormat == Conv3dApiTiling::ConvFormat::NDC1HWC0;
    if (!exactBalanceEligible) {
        return;
    }

    struct ExactBalanceCost {
        long double cost = static_cast<long double>(MAX_64_BIT_NUM);
        uint64_t criticalUnits = 0;
        uint64_t aggregateRead = 0;
        uint64_t perCoreBytes = 0;
    };

    const uint64_t batch = shapeInfo_.batch;
    const uint64_t dout = shapeInfo_.dOut;
    const uint64_t spatial = shapeInfo_.ho * shapeInfo_.wo;
    const uint64_t cout = shapeInfo_.coutOpt;
    const uint64_t cin = shapeInfo_.cinOpt;
    const uint64_t kd = shapeInfo_.kd;
    const uint64_t kh = shapeInfo_.kh;
    const uint64_t kw = shapeInfo_.kw;
    const uint64_t ci1 = numBlocksConst_.ci1;
    const uint64_t co1 = numBlocksConst_.co1;
    const uint64_t k0 = numBlocksConst_.k0;
    const uint64_t xBytes = 2ULL * batch * cin * shapeInfo_.di * shapeInfo_.hi * shapeInfo_.wi;
    const uint64_t weightBytes = 2ULL * cout * cin * kd * kh * kw;
    const uint64_t l2Rate = platformInfo_.l2Rate == 0 ? 1 : platformInfo_.l2Rate;

    auto evalExactBalance = [&](uint32_t batchDim, uint32_t mDim, uint32_t nDim, uint32_t doDim,
                                uint32_t groupDim) {
        ExactBalanceCost result;
        if (batchDim == 0 || mDim == 0 || nDim == 0 || doDim == 0) {
            return result;
        }
        // Samples handled by the busiest core on the batch axis; without this factor a candidate that
        // drops the legacy batch split is credited with only one sample while it actually runs all of them.
        const uint64_t batchPerCore = CeilDiv(batch, static_cast<uint64_t>(batchDim));
        const uint64_t maxDo = CeilDiv(dout, static_cast<uint64_t>(doDim));
        const uint64_t maxN = CeilDiv(cout, static_cast<uint64_t>(nDim));
        const uint64_t maxM = CeilDiv(spatial, static_cast<uint64_t>(mDim));
        const uint64_t sm1 = CeilDiv(maxM, k0);
        uint64_t loadFmap = batchPerCore * maxDo * maxM * kd * ci1 * k0;
        uint64_t loadWeight = batchPerCore * maxN * kd * ci1 * kh * kw * k0;
        uint64_t loadOutput = batchPerCore * maxDo * maxN * maxM;
        uint64_t cube = batchPerCore * maxDo * co1 * kd * ci1 * kh * kw * sm1;
        if (attrInfo_.groups != 1) {
            loadFmap = loadFmap * static_cast<uint64_t>(attrInfo_.groupOpt) / groupDim;
            loadWeight = loadWeight * static_cast<uint64_t>(attrInfo_.groupOpt) / groupDim;
            loadOutput = loadOutput * static_cast<uint64_t>(attrInfo_.groupOpt) / groupDim;
            cube = cube * static_cast<uint64_t>(attrInfo_.groupOpt) / groupDim;
        }
        result.cost = static_cast<long double>(loadFmap + loadWeight + loadOutput) /
                          static_cast<long double>(l2Rate) +
                      static_cast<long double>(cube);
        result.criticalUnits = batchPerCore * maxDo * maxN * maxM;
        result.aggregateRead = static_cast<uint64_t>(nDim) * xBytes +
                               static_cast<uint64_t>(batchDim) * static_cast<uint64_t>(mDim) *
                                   static_cast<uint64_t>(doDim) * weightBytes;
        result.perCoreBytes = batchPerCore * (maxDo * maxM * cin + maxDo * maxN * maxM) +
                              maxN * cin * kd * kh * kw;
        return result;
    };

    auto makeCandidateRange = [&](const std::vector<uint32_t>& range, uint32_t rangeIdx) {
        std::vector<uint32_t> result;
        if (range.empty()) {
            result.emplace_back(1);
            return result;
        }
        for (size_t i = 0; i < range.size(); ++i) {
            if (range[i] < numBlocksInit_[rangeIdx] && i < range.size() - 1) {
                continue;
            }
            result.emplace_back(range[i] < numBlocksInit_[rangeIdx] && i == range.size() - 1 ? 1 : range[i]);
        }
        return result;
    };

    const std::vector<uint32_t> batchRange = makeCandidateRange(allRanges[NUMBLOCKS_BATCH_IDX], NUMBLOCKS_BATCH_IDX);
    const std::vector<uint32_t> mRange = makeCandidateRange(allRanges[NUMBLOCKS_M_IDX], NUMBLOCKS_M_IDX);
    const std::vector<uint32_t> nRange = makeCandidateRange(allRanges[NUMBLOCKS_N_IDX], NUMBLOCKS_N_IDX);
    const std::vector<uint32_t> doRange = makeCandidateRange(allRanges[NUMBLOCKS_DO_IDX], NUMBLOCKS_DO_IDX);
    const std::vector<uint32_t> groupRange = makeCandidateRange(allRanges[NUMBLOCKS_GROUP_IDX], NUMBLOCKS_GROUP_IDX);

    const optiling::Conv3dOpsTiling::NumBlocksRes& legacyBest = numBlocksResOpt_;
    const ExactBalanceCost legacyCost =
        evalExactBalance(legacyBest.batchDim, legacyBest.mDim, legacyBest.nDim, legacyBest.doDim, legacyBest.groupDim);

    optiling::Conv3dOpsTiling::NumBlocksRes exactBest;
    InitNumBlocksRes(exactBest);
    ExactBalanceCost exactBestCost;
    for (uint32_t batchDim : batchRange) {
        for (uint32_t mDim : mRange) {
            if (mDim > 1 && spatial / mDim < 128) {
                continue;
            }
            for (uint32_t nDim : nRange) {
                for (uint32_t doDim : doRange) {
                    for (uint32_t groupDim : groupRange) {
                        uint64_t totalBlocks = static_cast<uint64_t>(batchDim) * mDim * nDim * doDim * groupDim;
                        if (totalBlocks == 0 || totalBlocks > platformInfo_.aicoreNum) {
                            continue;
                        }
                        const ExactBalanceCost current = evalExactBalance(batchDim, mDim, nDim, doDim, groupDim);
                        // Keep the search inside the frozen data-movement envelope so a low-cost candidate that
                        // blows up per-core weight/fmap traffic cannot hide a feasible balanced candidate.
                        if (current.perCoreBytes * 100ULL > legacyCost.perCoreBytes * 102ULL ||
                            current.aggregateRead * 100ULL > legacyCost.aggregateRead * 102ULL) {
                            continue;
                        }
                        optiling::Conv3dOpsTiling::NumBlocksRes candidate;
                        candidate.batchDim = batchDim;
                        candidate.mDim = mDim;
                        candidate.nDim = nDim;
                        candidate.doDim = doDim;
                        candidate.groupDim = groupDim;
                        if (!ValidateOptimizedTilingContract(candidate)) {
                            continue;
                        }
                        const bool better =
                            current.cost < exactBestCost.cost ||
                            (current.cost == exactBestCost.cost &&
                             (current.criticalUnits < exactBestCost.criticalUnits ||
                              (current.criticalUnits == exactBestCost.criticalUnits &&
                               current.aggregateRead < exactBestCost.aggregateRead)));
                        if (!better) {
                            continue;
                        }
                        exactBest = candidate;
                        exactBest.minCost = static_cast<uint64_t>(current.cost);
                        exactBestCost = current;
                    }
                }
            }
        }
    }

    const bool criticalImproved =
        legacyCost.criticalUnits > 0 && exactBestCost.criticalUnits * 100ULL <= legacyCost.criticalUnits * 95ULL;
    const bool movementBounded = exactBestCost.perCoreBytes * 100ULL <= legacyCost.perCoreBytes * 102ULL &&
                                 exactBestCost.aggregateRead * 100ULL <= legacyCost.aggregateRead * 102ULL;
    if (!criticalImproved || !movementBounded || !ValidateOptimizedTilingContract(exactBest)) {
        OP_LOGD(logTag_.c_str(),
                "Keeping legacy block dimensions: exact critical %lu, legacy %lu, per-core %lu/%lu, "
                "aggregate %lu/%lu",
                exactBestCost.criticalUnits, legacyCost.criticalUnits, exactBestCost.perCoreBytes,
                legacyCost.perCoreBytes, exactBestCost.aggregateRead, legacyCost.aggregateRead);
        return;
    }

    // Precision-safe gate: changing only host block dimensions is admissible when the unchanged API tiling
    // algorithm produces the same numeric tiling signature. The legacy kernel then sees the same K/L0/L1
    // accumulation grouping for the admitted shapes; M/D boundary tails do not alter the per-output K order.
    // Keeping the legacy N split preserves singleCoreCo so only M/D partitioning changes.
    const bool precisionSafeSplit =
        exactBest.batchDim == 1 && exactBest.mDim > 1 && exactBest.nDim == legacyBest.nDim &&
        exactBest.groupDim == 1;
    if (!precisionSafeSplit) {
        OP_LOGD(logTag_.c_str(),
                "Keeping legacy block dimensions: precision-safe split rejected kd %lu, candidate batch %u, "
                "m %u, n %u, do %u, group %u",
                kd, exactBest.batchDim, exactBest.mDim, exactBest.nDim, exactBest.doDim, exactBest.groupDim);
        return;
    }

    struct NumericTilingSignature {
        uint64_t mL0 = 0;
        uint64_t nL0 = 0;
        uint64_t kL0 = 0;
        uint64_t kAL1 = 0;
        uint64_t kBL1 = 0;
        uint64_t kAL1Tail = 0;
        uint64_t kBL1Tail = 0;
        uint64_t mAL1 = 0;
        uint64_t nBL1 = 0;
        uint64_t mAL1DivmL0 = 0;
        uint64_t nBL1DivnL0 = 0;
        uint64_t iterateMNOrder = 0;
        uint64_t pBufferFlag = 0;
        uint64_t bl1BypassFlag = 0;
        uint64_t bl1FullLoad = 0;
    };

    auto computeNumericTilingSignature =
        [&](const optiling::Conv3dOpsTiling::NumBlocksRes& blocks,
            NumericTilingSignature& signature) -> bool {
        if (blocks.batchDim == 0 || blocks.mDim == 0 || blocks.nDim == 0 || blocks.doDim == 0 ||
            blocks.groupDim == 0) {
            return false;
        }

        Conv3dApiTiling::PlatformInfo platform{};
        platform.l1Size = platformInfo_.l1Size;
        platform.l0CSize = platformInfo_.l0cSize;
        platform.ubSize = platformInfo_.ubSize;
        platform.l0ASize = platformInfo_.l0aSize;
        platform.l0BSize = platformInfo_.l0bSize;
        platform.btSize = platformInfo_.btSize;

        Conv3dApiTiling::Conv3dTiling isolatedTiling(platform);
        isolatedTiling.SetOrgWeightShape(static_cast<int64_t>(shapeInfo_.cOut),
                                         static_cast<int64_t>(shapeInfo_.kd),
                                         static_cast<int64_t>(shapeInfo_.kh),
                                         static_cast<int64_t>(shapeInfo_.kw));
        isolatedTiling.SetOrgFmapShape(static_cast<int64_t>(shapeInfo_.cIn),
                                       static_cast<int64_t>(shapeInfo_.di),
                                       static_cast<int64_t>(shapeInfo_.hi),
                                       static_cast<int64_t>(shapeInfo_.wi));
        std::vector<int64_t> padList = {
            static_cast<int64_t>(attrInfo_.padHead), static_cast<int64_t>(attrInfo_.padTail),
            static_cast<int64_t>(attrInfo_.padTop), static_cast<int64_t>(attrInfo_.padBottom),
            static_cast<int64_t>(attrInfo_.padLeft), static_cast<int64_t>(attrInfo_.padRight)};
        isolatedTiling.SetPadding(padList);
        isolatedTiling.SetDilation(static_cast<int64_t>(attrInfo_.dilationH),
                                   static_cast<int64_t>(attrInfo_.dilationW),
                                   static_cast<int64_t>(attrInfo_.dilationD));
        isolatedTiling.SetStride(static_cast<int64_t>(attrInfo_.strideH),
                                 static_cast<int64_t>(attrInfo_.strideW),
                                 static_cast<int64_t>(attrInfo_.strideD));
        isolatedTiling.SetSingleWeightShape(static_cast<int64_t>(shapeInfo_.cinOpt),
                                            static_cast<int64_t>(shapeInfo_.kd),
                                            static_cast<int64_t>(shapeInfo_.kh),
                                            static_cast<int64_t>(shapeInfo_.kw));

        isolatedTiling.SetGroups(static_cast<int64_t>(attrInfo_.groups));
        const int64_t singleCoreGroupOpt =
            static_cast<int64_t>(CeilDiv(attrInfo_.groupOpt, static_cast<uint64_t>(blocks.groupDim)));
        isolatedTiling.SetOptGroupInfo(static_cast<int64_t>(attrInfo_.groupOpt), singleCoreGroupOpt,
                                       static_cast<int64_t>(shapeInfo_.cinOpt),
                                       static_cast<int64_t>(shapeInfo_.coutOpt));
        const uint32_t n0 = g_cubeMknMap.GetMKN(descInfo_.fMapDtype, MKN_N_IDX);
        const int64_t singleCoreCo =
            blocks.nDim == 1 ?
                static_cast<int64_t>(shapeInfo_.coutOpt) :
                static_cast<int64_t>(AlignUp(shapeInfo_.coutOpt, n0) / static_cast<uint64_t>(blocks.nDim));
        const int64_t singleCoreDo =
            static_cast<int64_t>(CeilDiv(shapeInfo_.dOut, static_cast<uint64_t>(blocks.doDim)));
        const int64_t singleCoreMo =
            static_cast<int64_t>(CeilDiv(spatial, static_cast<uint64_t>(blocks.mDim)));
        isolatedTiling.SetSingleOutputShape(singleCoreCo, singleCoreDo, singleCoreMo);
        isolatedTiling.SetOutputOrder(static_cast<int8_t>(outputOrder_));
        isolatedTiling.SetWeightType(Conv3dApiTiling::TPosition::GM, descInfo_.weightFormat,
                                     descInfo_.weightDtype);
        isolatedTiling.SetFmapType(Conv3dApiTiling::TPosition::GM, descInfo_.fMapFormat, descInfo_.fMapDtype);
        isolatedTiling.SetOutputType(Conv3dApiTiling::TPosition::CO1, descInfo_.outFormat, descInfo_.outDtype);
        if (flagInfo_.hasScale) {
            isolatedTiling.SetScaleType(Conv3dApiTiling::TPosition::GM, descInfo_.scaleFormat,
                                         descInfo_.scaleDtype);
            isolatedTiling.SetQuantType();
        }
        if (flagInfo_.hasBias) {
            isolatedTiling.SetBiasType(Conv3dApiTiling::TPosition::GM, descInfo_.biasFormat,
                                        descInfo_.biasDtype);
            if (flagInfo_.hasScale) {
                isolatedTiling.hasBias = false;
            }
        }
        if (attrInfo_.hf32Enable != 0) {
            isolatedTiling.SetHF32(true, false);
        }

        Ops::NN::Conv3dV2::TConv3DTiling isolatedOutput{};
        if (isolatedTiling.GetTiling(isolatedOutput) == Conv3dApiTiling::INVALID_VALUE) {
            return false;
        }
        signature.mL0 = isolatedOutput.mL0;
        signature.nL0 = isolatedOutput.nL0;
        signature.kL0 = isolatedOutput.kL0;
        signature.kAL1 = isolatedOutput.kAL1;
        signature.kBL1 = isolatedOutput.kBL1;
        signature.kAL1Tail = isolatedOutput.kAL1Tail;
        signature.kBL1Tail = isolatedOutput.kBL1Tail;
        signature.mAL1 = isolatedOutput.mAL1;
        signature.nBL1 = isolatedOutput.nBL1;
        signature.mAL1DivmL0 = isolatedOutput.mAL1DivmL0;
        signature.nBL1DivnL0 = isolatedOutput.nBL1DivnL0;
        signature.iterateMNOrder = isolatedOutput.iterateMNOrder;
        signature.pBufferFlag = isolatedOutput.pBufferFlag;
        signature.bl1BypassFlag = isolatedOutput.bl1BypassFlag;
        signature.bl1FullLoad = isolatedOutput.bl1FullLoad ? 1ULL : 0ULL;
        return true;
    };

    NumericTilingSignature legacySignature;
    NumericTilingSignature exactSignature;
    const bool legacySignatureValid = computeNumericTilingSignature(legacyBest, legacySignature);
    const bool exactSignatureValid = computeNumericTilingSignature(exactBest, exactSignature);
    const bool signatureEqual =
        legacySignatureValid && exactSignatureValid &&
        legacySignature.mL0 == exactSignature.mL0 && legacySignature.nL0 == exactSignature.nL0 &&
        legacySignature.kL0 == exactSignature.kL0 && legacySignature.kAL1 == exactSignature.kAL1 &&
        legacySignature.kBL1 == exactSignature.kBL1 && legacySignature.kAL1Tail == exactSignature.kAL1Tail &&
        legacySignature.kBL1Tail == exactSignature.kBL1Tail && legacySignature.mAL1 == exactSignature.mAL1 &&
        legacySignature.nBL1 == exactSignature.nBL1 &&
        legacySignature.mAL1DivmL0 == exactSignature.mAL1DivmL0 &&
        legacySignature.nBL1DivnL0 == exactSignature.nBL1DivnL0 &&
        legacySignature.iterateMNOrder == exactSignature.iterateMNOrder &&
        legacySignature.pBufferFlag == exactSignature.pBufferFlag &&
        legacySignature.bl1BypassFlag == exactSignature.bl1BypassFlag &&
        legacySignature.bl1FullLoad == exactSignature.bl1FullLoad;
    if (!signatureEqual) {
        OP_LOGD(logTag_.c_str(),
                "Keeping legacy block dimensions: numeric tiling signature mismatch or unavailable "
                "(legacy valid %d, candidate valid %d, mL0 %lu/%lu, nL0 %lu/%lu, kL0 %lu/%lu, "
                "kAL1Tail %lu/%lu, kBL1Tail %lu/%lu, pBufferFlag %lu/%lu, weightBypass %lu/%lu, "
                "bl1FullLoad %lu/%lu)",
                static_cast<int32_t>(legacySignatureValid), static_cast<int32_t>(exactSignatureValid),
                legacySignature.mL0, exactSignature.mL0, legacySignature.nL0, exactSignature.nL0,
                legacySignature.kL0, exactSignature.kL0, legacySignature.kAL1Tail, exactSignature.kAL1Tail,
                legacySignature.kBL1Tail, exactSignature.kBL1Tail, legacySignature.pBufferFlag,
                exactSignature.pBufferFlag, legacySignature.bl1BypassFlag, exactSignature.bl1BypassFlag,
                legacySignature.bl1FullLoad, exactSignature.bl1FullLoad);
        return;
    }

    OP_LOGD(logTag_.c_str(), "Accepting exact balanced block dimensions: batch %u, m %u, n %u, do %u, group %u",
            exactBest.batchDim, exactBest.mDim, exactBest.nDim, exactBest.doDim, exactBest.groupDim);
    numBlocksResOpt_ = exactBest;
}

void Conv3dTilingEngine::InitNumBlocksRes(optiling::Conv3dOpsTiling::NumBlocksRes& numBlocksRes) const
{
    numBlocksRes.batchDim = 1;
    numBlocksRes.mDim = 1;
    numBlocksRes.nDim = 1;
    numBlocksRes.doDim = 1;
    numBlocksRes.groupDim = 1;
    numBlocksRes.minCost = MAX_64_BIT_NUM;
}

bool Conv3dTilingEngine::ValidateAxisContract(uint64_t wholeDim, uint64_t realWholeDim, uint32_t dim,
                                              const char* axisName) const
{
    if (wholeDim == 0 || realWholeDim == 0) {
        OP_LOGD(logTag_.c_str(), "Invalid selected dims: %s has zero shape.", axisName);
        return false;
    }
    const uint64_t maxDimPerCore = CeilDiv(wholeDim, static_cast<uint64_t>(dim));
    if (maxDimPerCore == 0) {
        OP_LOGD(logTag_.c_str(), "Invalid selected dims: %s maxDimPerCore is zero.", axisName);
        return false;
    }
    const uint64_t realDim = CeilDiv(wholeDim, maxDimPerCore);
    const uint64_t tailStart = (realDim - 1) * maxDimPerCore;
    if (tailStart >= realWholeDim) {
        OP_LOGD(logTag_.c_str(), "Invalid selected dims: %s tailStart %lu exceeds realWholeDim %lu.", axisName,
                tailStart, realWholeDim);
        return false;
    }
    return true;
}

bool Conv3dTilingEngine::ValidateOptimizedTilingContract(
    const optiling::Conv3dOpsTiling::NumBlocksRes& numBlocksRes) const
{
    if (numBlocksRes.batchDim == 0 || numBlocksRes.mDim == 0 || numBlocksRes.nDim == 0 || numBlocksRes.doDim == 0 ||
        numBlocksRes.groupDim == 0) {
        OP_LOGD(logTag_.c_str(), "Invalid selected dims: zero dimension.");
        return false;
    }

    uint64_t totalBlocks = 0;
    if (Conv3dCommon::MulWithOverflowCheck(
            totalBlocks, static_cast<uint64_t>(numBlocksRes.batchDim), static_cast<uint64_t>(numBlocksRes.mDim),
            static_cast<uint64_t>(numBlocksRes.nDim), static_cast<uint64_t>(numBlocksRes.doDim),
            static_cast<uint64_t>(numBlocksRes.groupDim)) ||
        totalBlocks > static_cast<uint64_t>(platformInfo_.aicoreNum)) {
        OP_LOGD(logTag_.c_str(), "Invalid selected dims: total blocks %lu overflow or exceed aicoreNum %u.",
                totalBlocks, platformInfo_.aicoreNum);
        return false;
    }

    const uint32_t n0 = g_cubeMknMap.GetMKN(descInfo_.fMapDtype, MKN_N_IDX);
    const uint64_t alignedCout = AlignUp(shapeInfo_.coutOpt, n0);
    const uint64_t totalM = outputOrder_ == Conv3dApiTiling::M_Mode ? shapeInfo_.ho * shapeInfo_.wo : shapeInfo_.ho;
    return ValidateAxisContract(shapeInfo_.batch, shapeInfo_.batch, numBlocksRes.batchDim, "batch") &&
           ValidateAxisContract(shapeInfo_.dOut, shapeInfo_.dOut, numBlocksRes.doDim, "dout") &&
           ValidateAxisContract(alignedCout, shapeInfo_.coutOpt, numBlocksRes.nDim, "cout") &&
           ValidateAxisContract(totalM, totalM, numBlocksRes.mDim, "m") &&
           ValidateAxisContract(static_cast<uint64_t>(attrInfo_.groupOpt), static_cast<uint64_t>(attrInfo_.groupOpt),
                                numBlocksRes.groupDim, "group");
}

void Conv3dTilingEngine::NumBlocksDecisionBackTrack(optiling::Conv3dOpsTiling::NumBlocksRes& numBlocksResTmp,
                                                    const std::vector<std::vector<uint32_t>>& inputRanges,
                                                    uint32_t rangeIdx, std::vector<uint32_t>& record)
{
    if (record.size() == inputRanges.size()) {
        uint32_t curNumBlocks = record[NUMBLOCKS_BATCH_IDX] * record[NUMBLOCKS_M_IDX] * record[NUMBLOCKS_N_IDX] *
                                record[NUMBLOCKS_DO_IDX] * record[NUMBLOCKS_GROUP_IDX];
        if (curNumBlocks > platformInfo_.aicoreNum) {
            return;
        }
        bool updateFlag = false;
        uint64_t curCost = CalcTotalCost(record[NUMBLOCKS_BATCH_IDX], record[NUMBLOCKS_M_IDX], record[NUMBLOCKS_N_IDX],
                                         record[NUMBLOCKS_DO_IDX], record[NUMBLOCKS_GROUP_IDX]);
        if (curCost < numBlocksResTmp.minCost) {
            updateFlag = true;
        } else if (curCost == numBlocksResTmp.minCost) {
            // for same cost, preference: batch > group > dout
            if (numBlocksResTmp.batchDim < record[NUMBLOCKS_BATCH_IDX]) {
                updateFlag = true;
            } else if ((numBlocksResTmp.batchDim == record[NUMBLOCKS_BATCH_IDX]) &&
                       (numBlocksResTmp.groupDim < record[NUMBLOCKS_GROUP_IDX])) {
                updateFlag = true;
            } else if ((numBlocksResTmp.batchDim == record[NUMBLOCKS_BATCH_IDX]) &&
                       (numBlocksResTmp.groupDim == record[NUMBLOCKS_GROUP_IDX]) &&
                       (numBlocksResTmp.doDim < record[NUMBLOCKS_DO_IDX])) {
                updateFlag = true;
            }
        }
        if (updateFlag) {
            numBlocksResTmp.batchDim = record[NUMBLOCKS_BATCH_IDX];
            numBlocksResTmp.mDim = record[NUMBLOCKS_M_IDX];
            numBlocksResTmp.nDim = record[NUMBLOCKS_N_IDX];
            numBlocksResTmp.doDim = record[NUMBLOCKS_DO_IDX];
            numBlocksResTmp.groupDim = record[NUMBLOCKS_GROUP_IDX];
            numBlocksResTmp.minCost = curCost;
        }
        return;
    }

    if (rangeIdx >= inputRanges.size() || rangeIdx >= numBlocksInit_.size()) {
        return;
    }

    for (uint32_t i = 0; i < inputRanges[rangeIdx].size(); i++) {
        if (inputRanges[rangeIdx][i] < numBlocksInit_[rangeIdx] && i < inputRanges[rangeIdx].size() - 1) {
            continue;
        }

        if (inputRanges[rangeIdx][i] < numBlocksInit_[rangeIdx] && i == inputRanges[rangeIdx].size() - 1) {
            record.emplace_back(1);
        } else {
            record.emplace_back(inputRanges[rangeIdx][i]);
        }

        NumBlocksDecisionBackTrack(numBlocksResTmp, inputRanges, rangeIdx + 1, record);
        record.pop_back();
    }
}

uint64_t Conv3dTilingEngine::CalcTotalCost(uint32_t batchDim, uint32_t mDim, uint32_t nDim, uint32_t doDim,
                                           uint32_t groupDim)
{
    double loadFeatureMapCost = static_cast<double>(shapeInfo_.batch) / static_cast<double>(batchDim) *
                                static_cast<double>(shapeInfo_.dOut) / static_cast<double>(doDim) *
                                static_cast<double>(shapeInfo_.hi * shapeInfo_.wi) / static_cast<double>(mDim) *
                                static_cast<double>(shapeInfo_.kd * numBlocksConst_.ci1 * numBlocksConst_.k0) /
                                static_cast<double>(platformInfo_.l2Rate);
    double loadWeightCost = static_cast<double>(numBlocksConst_.co1 * numBlocksConst_.n0) / static_cast<double>(nDim) *
                            static_cast<double>(shapeInfo_.kd * numBlocksConst_.ci1 * shapeInfo_.kh * shapeInfo_.kw *
                                                numBlocksConst_.k0) *
                            static_cast<double>(shapeInfo_.batch) / static_cast<double>(batchDim) /
                            static_cast<double>(platformInfo_.l2Rate);
    double loadOutputCost = static_cast<double>(shapeInfo_.batch) / static_cast<double>(batchDim) *
                            static_cast<double>(numBlocksConst_.co1 * numBlocksConst_.n0) / static_cast<double>(nDim) *
                            static_cast<double>(shapeInfo_.dOut) / static_cast<double>(doDim) *
                            static_cast<double>(shapeInfo_.ho * shapeInfo_.wo) / static_cast<double>(mDim) /
                            static_cast<double>(platformInfo_.l2Rate);
    double singleM1 = outputOrder_ == Conv3dApiTiling::M_Mode ?
                          static_cast<double>(CeilDiv(shapeInfo_.ho * shapeInfo_.wo, numBlocksConst_.m0)) /
                              static_cast<double>(mDim) :
                          static_cast<double>(
                              CeilDiv(CeilDiv(shapeInfo_.ho, mDim) * shapeInfo_.wo, numBlocksConst_.m0));
    double cubeCalcCost = static_cast<double>(shapeInfo_.batch) / static_cast<double>(batchDim) *
                          static_cast<double>(numBlocksConst_.co1) / static_cast<double>(nDim) *
                          static_cast<double>(shapeInfo_.dOut) / static_cast<double>(doDim) *
                          static_cast<double>(shapeInfo_.kd * numBlocksConst_.ci1 * shapeInfo_.kh * shapeInfo_.kw) *
                          singleM1;
    if (attrInfo_.groups != 1) {
        loadFeatureMapCost = loadFeatureMapCost * static_cast<double>(attrInfo_.groupOpt) /
                             static_cast<double>(groupDim);
        loadWeightCost = loadWeightCost * static_cast<double>(attrInfo_.groupOpt) / static_cast<double>(groupDim);
        loadOutputCost = loadOutputCost * static_cast<double>(attrInfo_.groupOpt) / static_cast<double>(groupDim);
        cubeCalcCost = cubeCalcCost * static_cast<double>(attrInfo_.groupOpt) / static_cast<double>(groupDim);
    }
    return static_cast<uint64_t>(loadFeatureMapCost + loadWeightCost + loadOutputCost + cubeCalcCost);
}

bool Conv3dTilingEngine::GetConv3dApiTiling(Ops::NN::Conv3dV2::Conv3DV2TilingData& tilingdata)
{
    OP_LOGD(logTag_.c_str(), "Getting Conv3D API tiling");

    // Create platform information structure
    Conv3dApiTiling::PlatformInfo platform;
    platform.l1Size = platformInfo_.l1Size;
    platform.l0CSize = platformInfo_.l0cSize;
    platform.ubSize = platformInfo_.ubSize;
    platform.l0ASize = platformInfo_.l0aSize;
    platform.l0BSize = platformInfo_.l0bSize;
    platform.btSize = platformInfo_.btSize;

    // Create Conv3dTiling object with platform info
    conv3dApiTiling_ = Conv3dApiTiling::Conv3dTiling(platform);

    // Set attributes and shapes using helper functions
    GetConv3dApiTilingPartSetAttrAndShape();
    GetConv3dApiTilingSetGroupsInfo();

    // Handle scale and bias types
    if (flagInfo_.hasScale) {
        conv3dApiTiling_.SetScaleType(Conv3dApiTiling::TPosition::GM, descInfo_.scaleFormat, descInfo_.scaleDtype);
        conv3dApiTiling_.SetQuantType();
    }

    if (flagInfo_.hasBias) {
        conv3dApiTiling_.SetBiasType(Conv3dApiTiling::TPosition::GM, descInfo_.biasFormat, descInfo_.biasDtype);
        if (flagInfo_.hasScale) {
            conv3dApiTiling_.hasBias = false;
        }
    }

    // Set HF32 mode
    bool isHF32 = (attrInfo_.hf32Enable != 0);
    if (isHF32) {
        conv3dApiTiling_.SetHF32(isHF32, false);
    }

    // Get the actual tiling data
    if (conv3dApiTiling_.GetTiling(tilingdata.convApiTiling) == Conv3dApiTiling::INVALID_VALUE) {
        OP_LOGE(logTag_.c_str(), "Conv3D AscendC: get api tiling wrong");
        return false;
    }

    if (flagInfo_.hasBias && !conv3dApiTiling_.hasBias) {
        conv3dApiTiling_.hasBias = true;
    }

    tilingdata.convApiTiling.outputOrder = outputOrder_;

    OP_LOGD(logTag_.c_str(), "API tiling retrieved successfully");
    return true;
}

void Conv3dTilingEngine::SetSingleOutputShapeByMode(const optiling::Conv3dOpsTiling::NumBlocksRes& numBlocksRes)
{
    OP_LOGD(logTag_.c_str(), "Setting single output shape by selected block dims");

    int32_t singleCoreCo = numBlocksRes.nDim == 1 ?
                               shapeInfo_.coutOpt :
                               AlignUp(shapeInfo_.coutOpt, g_cubeMknMap.GetMKN(descInfo_.fMapDtype, MKN_N_IDX)) /
                                   numBlocksRes.nDim;
    int32_t singleCoreDo = CeilDiv(static_cast<uint32_t>(shapeInfo_.dOut), numBlocksRes.doDim);

    if (outputOrder_ == Conv3dApiTiling::M_Mode) {
        int64_t singleCoreMo = CeilDiv(static_cast<uint64_t>(shapeInfo_.ho * shapeInfo_.wo),
                                       static_cast<uint64_t>(numBlocksRes.mDim));
        conv3dApiTiling_.SetSingleOutputShape(singleCoreCo, singleCoreDo, singleCoreMo);
    } else {
        int64_t singleCoreHo = CeilDiv(static_cast<uint64_t>(shapeInfo_.ho), static_cast<uint64_t>(numBlocksRes.mDim));
        conv3dApiTiling_.SetSingleOutputShape(singleCoreCo, singleCoreDo, singleCoreHo, shapeInfo_.wo);
    }
}

void Conv3dTilingEngine::GetConv3dApiTilingPartSetAttrAndShape()
{
    OP_LOGD(logTag_.c_str(), "Setting API tiling attributes and shapes");

    conv3dApiTiling_.SetOrgWeightShape(static_cast<int32_t>(shapeInfo_.cOut), static_cast<int32_t>(shapeInfo_.kd),
                                       static_cast<int32_t>(shapeInfo_.kh), static_cast<int32_t>(shapeInfo_.kw));
    conv3dApiTiling_.SetOrgFmapShape(static_cast<int32_t>(shapeInfo_.cIn), static_cast<int32_t>(shapeInfo_.di),
                                     static_cast<int64_t>(shapeInfo_.hi), static_cast<int64_t>(shapeInfo_.wi));
    std::vector<int64_t> padList = {static_cast<int64_t>(attrInfo_.padHead), static_cast<int64_t>(attrInfo_.padTail),
                                    static_cast<int64_t>(attrInfo_.padTop),  static_cast<int64_t>(attrInfo_.padBottom),
                                    static_cast<int64_t>(attrInfo_.padLeft), static_cast<int64_t>(attrInfo_.padRight)};
    conv3dApiTiling_.SetPadding(padList);
    conv3dApiTiling_.SetDilation(static_cast<int32_t>(attrInfo_.dilationH), static_cast<int32_t>(attrInfo_.dilationW),
                                 static_cast<int32_t>(attrInfo_.dilationD));
    conv3dApiTiling_.SetStride(static_cast<int32_t>(attrInfo_.strideH), static_cast<int32_t>(attrInfo_.strideW),
                               static_cast<int32_t>(attrInfo_.strideD));

    conv3dApiTiling_.SetSingleWeightShape(static_cast<int32_t>(shapeInfo_.cinOpt), static_cast<int32_t>(shapeInfo_.kd),
                                          static_cast<int32_t>(shapeInfo_.kh), static_cast<int32_t>(shapeInfo_.kw));
}

void Conv3dTilingEngine::GetConv3dApiTilingSetGroupsInfo()
{
    OP_LOGD(logTag_.c_str(), "Setting API tiling groups information");

    conv3dApiTiling_.SetGroups(static_cast<int64_t>(attrInfo_.groups));

    int64_t singleCoreGroupOpt = static_cast<int64_t>(CeilDiv(attrInfo_.groupOpt, numBlocksResOpt_.groupDim));
    conv3dApiTiling_.SetOptGroupInfo(static_cast<int64_t>(attrInfo_.groupOpt), singleCoreGroupOpt,
                                     static_cast<int64_t>(shapeInfo_.cinOpt), static_cast<int64_t>(shapeInfo_.coutOpt));
    SetSingleOutputShapeByMode(numBlocksResOpt_);
    conv3dApiTiling_.SetOutputOrder(outputOrder_);

    conv3dApiTiling_.SetWeightType(Conv3dApiTiling::TPosition::GM, descInfo_.weightFormat, descInfo_.weightDtype);
    conv3dApiTiling_.SetFmapType(Conv3dApiTiling::TPosition::GM, descInfo_.fMapFormat, descInfo_.fMapDtype);
    conv3dApiTiling_.SetOutputType(Conv3dApiTiling::TPosition::CO1, descInfo_.outFormat, descInfo_.outDtype);
}

bool Conv3dTilingEngine::InitOutputOrder()
{
    OP_LOGD(logTag_.c_str(), "Initializing output order");

    std::string diagnostic;
    uint64_t minL1LoadSize = CalcMinL1LoadSize(static_cast<uint8_t>(Conv3dApiTiling::M_Mode), &diagnostic);
    const uint64_t mModeRequired = minL1LoadSize;
    if (minL1LoadSize <= platformInfo_.l1Size) {
        outputOrder_ = static_cast<uint8_t>(Conv3dApiTiling::M_Mode);
        return true;
    } else if (isPointWise) {
        OP_LOGE(logTag_.c_str(),
                "%s\n"
                "  HW_Mode: not attempted (pointwise)\n"
                "  Suggest: reduce input H/W if model semantics allow.",
                diagnostic.c_str());
        return false;
    } else {
        OP_LOGD(logTag_.c_str(), "%s\n  Next   : checking HW_Mode eligibility.", diagnostic.c_str());
    }

    if (!CheckInputLimitsHwMode()) {
        return false;
    }

    minL1LoadSize = CalcMinL1LoadSize(static_cast<uint8_t>(Conv3dApiTiling::HW_Mode), &diagnostic);
    if (minL1LoadSize > platformInfo_.l1Size) {
        OP_LOGE(logTag_.c_str(),
                "%s\n  M_Mode : also exceeded L1; required=%" PRIu64 " B\n"
                "  Suggest: reduce dilationH/W or Kh/Kw if model semantics allow.",
                diagnostic.c_str(), mModeRequired);
        return false;
    }

    OP_LOGD(logTag_.c_str(), "Conv3D AscendC: Entering HW_Mode.");
    outputOrder_ = static_cast<uint8_t>(Conv3dApiTiling::HW_Mode);
    return true;
}

uint64_t Conv3dTilingEngine::CalcMinL1LoadSize(uint8_t outputOrder, std::string* diagnostic)
{
    OP_LOGD(logTag_.c_str(), "Calculating minimum L1 load size for order %d", static_cast<int32_t>(outputOrder));

    uint64_t m0 = static_cast<uint64_t>(g_cubeMknMap.GetMKN(descInfo_.fMapDtype, MKN_M_IDX));
    uint32_t k0 = static_cast<uint32_t>(g_cubeMknMap.GetMKN(descInfo_.fMapDtype, MKN_K_IDX));
    uint64_t n0 = static_cast<uint64_t>(g_cubeMknMap.GetMKN(descInfo_.fMapDtype, MKN_N_IDX));
    uint32_t fMapDtypeSize = static_cast<uint32_t>(Conv3dApiTiling::g_dtypeSizeTab.at(descInfo_.fMapDtype));
    uint32_t biasDtypeSize = static_cast<uint32_t>(Conv3dApiTiling::g_dtypeSizeTab.at(descInfo_.biasDtype));

    uint32_t minBiasSize = flagInfo_.hasBias ? AlignUp(n0 * biasDtypeSize, C0_SIZE) : 0;
    uint64_t minAL1Size = 0;
    uint64_t hoAL1min = 0;
    uint64_t tmpHiAL1 = 0;
    uint64_t tmpWiAL1 = shapeInfo_.wi;
    if (outputOrder == Conv3dApiTiling::M_Mode) {
        // An M tile may start and end inside output rows.
        // Reserve two boundary rows beyond m0 / Wo for a conservative AL1 output-height estimate.
        constexpr uint64_t AL1_OUTPUT_BOUNDARY_ROWS = 2;
        hoAL1min = m0 / shapeInfo_.wo + AL1_OUTPUT_BOUNDARY_ROWS;
        tmpHiAL1 = InferHiL1(hoAL1min, shapeInfo_.hi, shapeInfo_.kh, attrInfo_.dilationH, attrInfo_.strideH);
        minAL1Size = tmpHiAL1 * shapeInfo_.wi * k0 * fMapDtypeSize;
    } else {
        tmpHiAL1 = InferHiL1(Conv3dApiTiling::CONST_HO_1, shapeInfo_.hi, shapeInfo_.kh, attrInfo_.dilationH,
                             attrInfo_.strideH);
        tmpWiAL1 = InferWiL1(m0, shapeInfo_.wi, shapeInfo_.kw, attrInfo_.dilationW, attrInfo_.strideW);
        minAL1Size = tmpHiAL1 * tmpWiAL1 * k0 * fMapDtypeSize;
    }
    const uint64_t required = minBiasSize + minAL1Size;
    const bool isMMode = outputOrder == Conv3dApiTiling::M_Mode;
    // Only format an exceeded check that will actually be logged.
    if (diagnostic != nullptr && required > platformInfo_.l1Size &&
        (!isMMode || isPointWise || CheckLogLevel(OP_MODULE_ID, DLOG_DEBUG) == 1)) {
        std::stringstream ss;
        ss << "Conv3DV2: L1 capacity check " << (isMMode && !isPointWise ? "exceeded" : "failed") << " in "
           << (isMMode ? "M_Mode" : "HW_Mode") << ".\n"
           << "  Input  : dtype=" << g_convDtypeToStr.at(descInfo_.fMapDtype) << ", Hi=" << shapeInfo_.hi
           << ", Wi=" << shapeInfo_.wi << ", Ho=" << shapeInfo_.ho << ", Wo=" << shapeInfo_.wo << "\n"
           << "  Kernel : Kh=" << shapeInfo_.kh << ", Kw=" << shapeInfo_.kw << ", dilationH=" << attrInfo_.dilationH
           << ", dilationW=" << attrInfo_.dilationW << ", strideH=" << attrInfo_.strideH
           << ", strideW=" << attrInfo_.strideW << ", groups=" << attrInfo_.groups << "\n"
           << "  EffK   : KeffH=" << (static_cast<uint64_t>(shapeInfo_.kh) - 1) * attrInfo_.dilationH + 1
           << ", KeffW=" << (static_cast<uint64_t>(shapeInfo_.kw) - 1) * attrInfo_.dilationW + 1 << "\n"
           << "  Cube   : M0=" << m0 << ", K0=" << k0 << ", N0=" << n0 << ", fmapBytes=" << fMapDtypeSize
           << ", biasBytes=" << (flagInfo_.hasBias ? biasDtypeSize : 0)
           << ", hasBias=" << (flagInfo_.hasBias ? "true" : "false") << "\n"
           << "  MinTile: " << (isMMode ? "hoAL1Min=" : "HoTile=1, WoTile=") << (isMMode ? hoAL1min : m0)
           << ", HiL1=" << tmpHiAL1 << ", WiL1=" << tmpWiAL1 << (isMMode ? " (full width)" : "") << "\n"
           << "  AL1    : HiL1*WiL1*K0*fmapBytes = " << tmpHiAL1 << "*" << tmpWiAL1 << "*" << k0 << "*" << fMapDtypeSize
           << " = " << minAL1Size << " B\n"
           << "  Bias   : minBias=" << minBiasSize << " B\n"
           << "  L1     : required=" << minAL1Size << "+" << minBiasSize << "=" << required
           << " B, available=" << platformInfo_.l1Size << " B, excess=" << required - platformInfo_.l1Size << " B";
        *diagnostic = ss.str();
    }
    return required;
}

bool Conv3dTilingEngine::CheckInputLimitsHwMode()
{
    OP_LOGD(logTag_.c_str(), "Checking input limits for HW mode");

    const std::unordered_set<Conv3dApiTiling::ConvDtype> supportedDtypes{
        Conv3dApiTiling::ConvDtype::FLOAT16, Conv3dApiTiling::ConvDtype::BF16, Conv3dApiTiling::ConvDtype::FLOAT32,
        Conv3dApiTiling::ConvDtype::INT8};
    if (supportedDtypes.find(descInfo_.fMapDtype) == supportedDtypes.end()) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(logTag_.c_str(), "x", g_convDtypeToStr[descInfo_.fMapDtype],
                                              "HW_Mode supports FLOAT16, BF16, FLOAT32 and INT8");
        return false;
    }
    if (attrInfo_.groups != 1) {
        OP_LOGE_FOR_INVALID_VALUE(logTag_.c_str(), "groups", std::to_string(attrInfo_.groups), "1 for HW_Mode");
        return false;
    }
    return true;
}

void Conv3dTilingEngine::NumBlocksFactorMix(uint32_t orgDim, std::vector<uint32_t>& inputRange,
                                            const std::vector<uint32_t>& mixRange)
{
    OP_LOGD(logTag_.c_str(), "Mixing block dimension factors");

    std::vector<uint32_t> tmpSelectMixRange;
    for (auto v : mixRange) {
        if (v <= orgDim) {
            tmpSelectMixRange.push_back(v);
        }
    }
    std::set<uint32_t> tmpRanges(inputRange.begin(), inputRange.end());
    tmpRanges.insert(tmpSelectMixRange.begin(), tmpSelectMixRange.end());
    inputRange.assign(tmpRanges.begin(), tmpRanges.end());
}

void Conv3dTilingEngine::NumBlocksRangesFilter(uint32_t orgDim, std::vector<uint32_t>& inputRange) const
{
    std::vector<uint32_t> tmpSelectRange;
    for (auto numBlocks : inputRange) {
        uint32_t elemPerCore = CeilDiv(orgDim, numBlocks);
        uint32_t realNumBlocks = CeilDiv(orgDim, elemPerCore);
        if (numBlocks == realNumBlocks) {
            tmpSelectRange.emplace_back(numBlocks);
        }
    }
    if (!tmpSelectRange.empty()) {
        inputRange.assign(tmpSelectRange.begin(), tmpSelectRange.end());
    }
}

void Conv3dTilingEngine::GetNumBlocksRangeforGroupRange(std::vector<uint32_t>& groupRange) const
{
    // groupDim = 1, groupRange = {1}
    groupRange.assign(1, 1);
}

} // namespace Conv3dTilingEngineApi
} // namespace NN
} // namespace Ops
