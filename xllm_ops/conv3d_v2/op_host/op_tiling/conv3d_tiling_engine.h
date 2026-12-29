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
 * \file conv3d_tiling_engine.h
 * \brief Conv3D Tiling Engine - Decoupled tiling decision and check module
 */

#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_CONV3D_TILING_ENGINE_H
#define OPS_BUILT_IN_OP_TILING_RUNTIME_CONV3D_TILING_ENGINE_H

#include <vector>
#include <string>
#include <cstdint>
#include "conv3d_api_tiling.h"
#include "conv3d_tiling_utils.h"
#include "conv3d_common_utils.h"
#include "log/log.h"
#include "../../op_kernel/conv3d_v2_tiling_data.h"

namespace Ops {
namespace NN {
namespace Conv3dTilingEngineApi {

constexpr uint8_t ATTRS_D_DIM_IDX_NCDHW = 0;
constexpr uint8_t ATTRS_H_DIM_IDX_NCDHW = 1;
constexpr uint8_t ATTRS_W_DIM_IDX_NCDHW = 2;
// Threshold for doDim to determine whether to use filtered block dimensions
// When doDim > 6, filtered result helps avoid idle cores; otherwise use original result
constexpr uint32_t DO_DIM_FILTER_THRESHOLD = 6;

using ::Conv3dCommon::MAX_64_BIT_NUM;
constexpr uint8_t CONV_ATTRS_DIM = 3;

struct Conv3dPlatformInfo {
    uint64_t l1Size = 0;
    uint64_t l0aSize = 0;
    uint64_t l0bSize = 0;
    uint64_t l0cSize = 0;
    uint64_t ubSize = 0;
    uint64_t btSize = 0;
    uint64_t l2Rate = 0;
    uint32_t aicoreNum = 0;
    std::string socVersion = "";
};

struct Conv3DEngineDescInfo {
    Conv3dApiTiling::ConvDtype weightDtype = Conv3dApiTiling::ConvDtype::BF16;
    Conv3dApiTiling::ConvDtype fMapDtype = Conv3dApiTiling::ConvDtype::BF16;
    Conv3dApiTiling::ConvDtype biasDtype = Conv3dApiTiling::ConvDtype::FLOAT32;
    Conv3dApiTiling::ConvDtype scaleDtype = Conv3dApiTiling::ConvDtype::FLOAT32;
    Conv3dApiTiling::ConvDtype outDtype = Conv3dApiTiling::ConvDtype::BF16;

    Conv3dApiTiling::ConvFormat weightFormat = Conv3dApiTiling::ConvFormat::FRACTAL_Z_3D;
    Conv3dApiTiling::ConvFormat fMapFormat = Conv3dApiTiling::ConvFormat::NDC1HWC0;
    Conv3dApiTiling::ConvFormat biasFormat = Conv3dApiTiling::ConvFormat::ND;
    Conv3dApiTiling::ConvFormat scaleFormat = Conv3dApiTiling::ConvFormat::ND;
    Conv3dApiTiling::ConvFormat outFormat = Conv3dApiTiling::ConvFormat::NDC1HWC0;
};

/*!
 * \brief Conv3D Tiling Engine - Decoupled tiling decision module
 */
class Conv3dTilingEngine {
public:
    explicit Conv3dTilingEngine(const std::string& logTag = "Conv3DV2");

    bool Init();
    bool IsInitialized() const;
    void SetInitialized(bool value) { initOk_ = value; }
    uint8_t GetOutputOrder() const;

    Conv3dPlatformInfo platformInfo_;

    optiling::Conv3dOpsTiling::Conv3DAscendcShapesInfo shapeInfo_;
    Conv3dApiTiling::Conv3DInputAttr attrInfo_;
    Conv3DEngineDescInfo descInfo_;
    optiling::Conv3dOpsTiling::Conv3DTilingFlag flagInfo_;

    bool isPointWise = false;

    optiling::Conv3dOpsTiling::NumBlocksRange numBlocksRanges_;
    optiling::Conv3dOpsTiling::NumBlocksConstParas numBlocksConst_;
    std::vector<uint32_t> numBlocksInit_;
    optiling::Conv3dOpsTiling::NumBlocksRes numBlocksRes_;
    optiling::Conv3dOpsTiling::NumBlocksRes numBlocksResOpt_;

    Conv3dApiTiling::Conv3dTiling conv3dApiTiling_;

    uint8_t outputOrder_ = static_cast<uint8_t>(Conv3dApiTiling::M_Mode);

    void SetOrgWeightShape(const std::vector<int64_t>& orgWeightShapeList);
    void SetOrgFmapShape(const std::vector<int64_t>& orgFmapShapeList);
    void SetOrgOutputShape(const std::vector<int64_t>& orgOutputShapeList);
    void SetPadding(const std::vector<int64_t>& padList);
    // Stride and dilation are passed in DHW order: [D, H, W]
    void SetStride(const std::vector<int64_t>& strideList);
    void SetDilation(const std::vector<int64_t>& dilationList);
    void SetGroups(int64_t groups);
    void SetDataType(Conv3dApiTiling::ConvDtype fmapDtype, Conv3dApiTiling::ConvDtype weightDtype,
                     Conv3dApiTiling::ConvDtype outDtype);
    void SetFormat(Conv3dApiTiling::ConvFormat fmapFormat, Conv3dApiTiling::ConvFormat weightFormat,
                   Conv3dApiTiling::ConvFormat outFormat);
    void SetBias(bool hasBias, Conv3dApiTiling::ConvDtype biasDtype);
    void SetBiasShape(const std::vector<int64_t>& biasShape);
    void SetScale(bool hasScale, Conv3dApiTiling::ConvDtype scaleDtype);
    void SetScaleShape(const std::vector<int64_t>& scaleShape);
    void SetHF32(bool enable);

    bool GetConv3DV2TilingData(Ops::NN::Conv3dV2::Conv3DV2TilingData& tilingData);

    void PrintOpTilingData(const Ops::NN::Conv3dV2::Conv3DV2TilingData& tilingData) const;
    void PrintApiTilingDataShapeInfo(const Ops::NN::Conv3dV2::Conv3DV2TilingData& tilingData) const;
    void PrintApiTilingDataDecisionInfo(const Ops::NN::Conv3dV2::Conv3DV2TilingData& tilingData) const;
    void PrintApiTilingDataScalarInfo(const Ops::NN::Conv3dV2::Conv3DV2TilingData& tilingData) const;

    // Decision pipeline pieces
    void GetNumBlocksRange();
    void GetNumBlocksInit();
    void NumBlocksDecision();
    void CoreNumBlocksDecision();
    void InitNumBlocksRes(optiling::Conv3dOpsTiling::NumBlocksRes& numBlocksRes) const;
    void NumBlocksDecisionBackTrack(optiling::Conv3dOpsTiling::NumBlocksRes& numBlocksResTmp,
                                    const std::vector<std::vector<uint32_t>>& inputRanges, uint32_t rangeIdx,
                                    std::vector<uint32_t>& record);
    bool ValidateOptimizedTilingContract(const optiling::Conv3dOpsTiling::NumBlocksRes& numBlocksRes) const;
    bool ValidateAxisContract(uint64_t wholeDim, uint64_t realWholeDim, uint32_t dim, const char* axisName) const;
    uint64_t CalcTotalCost(uint32_t batchDim, uint32_t mDim, uint32_t nDim, uint32_t doDim, uint32_t groupDim);
    void NumBlocksFactorMix(uint32_t orgDim, std::vector<uint32_t>& inputRange, const std::vector<uint32_t>& mixRange);
    void NumBlocksRangesFilter(uint32_t orgDim, std::vector<uint32_t>& inputRange) const;
    void GetNumBlocksRangeforGroupRange(std::vector<uint32_t>& groupRange) const;
    void GetConv3DRunInfo(Ops::NN::Conv3dV2::Conv3DV2TilingData& tilingdata);

    // Checks and computations (return bool for success/failure)
    bool GetGroupConvOpt();
    bool ComputeNumBlocks();
    bool ComputeApiTiling(Ops::NN::Conv3dV2::Conv3DV2TilingData& tilingdata);
    bool GetConv3dApiTiling(Ops::NN::Conv3dV2::Conv3DV2TilingData& tilingdata);
    void SetSingleOutputShapeByMode(const optiling::Conv3dOpsTiling::NumBlocksRes& numBlocksRes);
    void GetConv3dApiTilingPartSetAttrAndShape();
    void GetConv3dApiTilingSetGroupsInfo();
    bool InitOutputOrder();
    uint64_t CalcMinL1LoadSize(uint8_t outputOrder, std::string* diagnostic = nullptr);
    bool CheckInputLimitsHwMode();
    // Folded thin-M geometry: gate check, rewrite, and the fields the kernel needs.
    bool FoldTimeIntoMApplies() const;
    void ApplyFoldTimeIntoM(Ops::NN::Conv3dV2::Conv3DV2TilingData& tilingData);
    bool CheckDims(const std::vector<int64_t>& shape) const;
    bool CheckValidFormatCombo(Conv3dApiTiling::ConvFormat expectFmap, Conv3dApiTiling::ConvFormat expectWeight,
                               Conv3dApiTiling::ConvFormat expectOut, const char* errMsg);

private:
    std::string logTag_{"Conv3DV2"};
    bool initOk_ = false;
    bool kernelPointWise_ = false;
    int64_t outputBatch_ = -1;
    int64_t outputCOut_ = -1;
    std::vector<int64_t> biasShape_;
    std::vector<int64_t> scaleShape_;
    // Snapshot of the pre-fold geometry, filled by the gate so ApplyFoldTimeIntoM can describe
    // the merged axis to the kernel after shapeInfo_ has been rewritten.
    bool foldTimeIntoM_ = false;
    uint32_t mergedFrameRows_ = 0;
    uint32_t mergedValidRows_ = 0;
    uint32_t mergedFramesOut_ = 0;
    uint32_t mergedHeadPadRows_ = 0;
    uint32_t mergedPlaneRows_ = 0;
    uint32_t svDi_ = 0;
    uint64_t svHi_ = 0;
    uint64_t svHo_ = 0;
    uint32_t svDOut_ = 0;
    int64_t svPadHead_ = 0;
    int64_t svPadTail_ = 0;

    bool InitPlatformInfoFromAscendC();
    void UpdatePointWiseMode();
    bool UsesPointWisePath() const;

public:
    bool CheckStrideLegal();
    bool CheckDilationLegal();
    bool CheckPadLegal();
    bool CheckFmapShape();
    bool CheckWeightShape();
    bool CheckParamsDtype();
    bool CheckInputFormat();
    bool CheckPointWiseParams();
    bool CheckLoad3DLimits();
    bool CheckInputShapeWithPad();
    bool CheckOutputShapeConsistency();
    bool CheckBiasShape();
    bool CheckScaleShape();
    bool CheckParamsOverflow();
    void CheckShapeSizeLimits();
    void CheckFmapShapeSizeLimits();
    void CheckWeightShapeSizeLimits();
    void CheckOutputShapeSizeLimits();
    void CheckAttrShapeSizeLimits();
    bool CheckAllParams();
};

} // namespace Conv3dTilingEngineApi
} // namespace NN
} // namespace Ops

#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_CONV3D_TILING_ENGINE_H
