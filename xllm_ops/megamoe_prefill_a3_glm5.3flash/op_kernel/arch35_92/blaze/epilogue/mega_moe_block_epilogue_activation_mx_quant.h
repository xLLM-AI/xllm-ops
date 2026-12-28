/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mega_moe_block_epilogue_activation_mx_quant.h
 * \brief
 */

#ifndef BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_H
#define BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_H

#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "../../common/mega_moe_sync.h"
#include "../../common/mega_moe_copy.h"
#include "quantize_functions.h"
#include "../../common/mega_moe_constants.h"
#include "../../common/mega_moe_utils.h"
#include "activation/activation_common.h"
#include "activation/activation_assign.h"
#include "block_epilogue_ub_layout.h"
#include "rowwise_mx_quant.h"

#define BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_TEMPLATE_PARAMS \
    template <typename DataTypeOut, typename DataTypeIn, uint32_t TileN>
#define BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_SPECIALIZATION BlockEpilogueActivationMxQuant<DataTypeOut, DataTypeIn, TileN>

namespace ActivationQuantMsg {
using ActMode = MegaMoeImpl::MegaMoeActMode;
using ActSubMode = MegaMoeImpl::MegaMoeActSubMode;

constexpr uint32_t Y_IDX = 0;
constexpr uint32_t Y_SCALE_IDX = 1;
} // namespace ActivationQuantMsg

namespace MegaMoeImpl {

using namespace AscendC;
using namespace ActivationQuantMsg;

// 两种提前乘权模式共用缓冲状态，仅在 tile 执行入口选择局部计算特化。
template <typename DataTypeOut, typename DataTypeIn, uint32_t TileN = 256>
class BlockEpilogueActivationMxQuant {
public:
    using BlockShape = Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = Coord<int64_t, int64_t>;
    using ProblemShape = Shape<int64_t, int64_t, int64_t, int64_t>;

    struct Arguments {
        GM_ADDR yGmAddr{nullptr};
        GM_ADDR yScaleGmAddr{nullptr};
        float clampLimit{0.0f};
        uint8_t actMode{static_cast<uint8_t>(ActMode::SWIGLU)};
        uint8_t actSubMode{static_cast<uint8_t>(ActSubMode::DEFAULT)};
        float activationAlpha{1.0f};
        float activationBeta{1.0f};
        bool topkWeightsPrefetch{false};
        Arguments() = default;
    };

    using Params = Arguments;

    __aicore__ inline BlockEpilogueActivationMxQuant() {}

    __aicore__ inline void Init(Params const& params);
    __aicore__ inline void UpdateGlobalAddr(const BlockCoord& baseOffset);
    __aicore__ inline void UpdateNextProblem(const ProblemShape& problemShape);
    __aicore__ inline auto GetTopkWeightTensor();

    // 计算并写回一个激活/量化 tile，不包含流水通知。
    __aicore__ inline void operator()(bool topkWeightsPrefetch, const BlockShape& blockShape,
                                      const BlockCoord& blockCoord, uint16_t pingpongIdx = 0);

private:
    using UbPointers = ActivationMxQuantUbPointers<DataTypeIn>;

    struct TileGeometry {
        uint32_t rowCount;
        uint32_t columnCount;
        uint32_t outputRowStrideElements;
    };

    struct TileExecutionContext {
        TileGeometry geometry;
        UbPointers buffers;
        uint64_t outputOffset;
        uint64_t scaleOffset;
    };

    __aicore__ inline TileExecutionContext PrepareTileExecutionContext(const BlockShape& blockShape,
                                                                       const BlockCoord& blockCoord,
                                                                       uint16_t pingpongIdx);

    template <bool IsTopkWeightsPrefetch>
    __aicore__ inline Activation::GatedActivationTileContext<DataTypeIn> BuildGatedActivationContext(
        const TileExecutionContext& tileContext);

    template <bool IsTopkWeightsPrefetch>
    __aicore__ inline void RunGatedActivationTile(const TileExecutionContext& tileContext);

    template <bool IsTopkWeightsPrefetch>
    __aicore__ inline void RunGeluActivationTile(const TileExecutionContext& tileContext);

    __aicore__ inline void RunGatedMxQuantTile(const TileExecutionContext& tileContext);

    template <bool IsTopkWeightsPrefetch>
    __aicore__ inline void RunGeluMxQuantTile(const TileExecutionContext& tileContext);

    template <bool IsTopkWeightsPrefetch>
    __aicore__ inline void RunActivationMxQuantTile(const TileExecutionContext& tileContext);

    __aicore__ inline void StoreQuantTile(const TileExecutionContext& tileContext);

    __aicore__ inline void StoreGeluQuantTile(const TileExecutionContext& tileContext);

    __aicore__ inline void StoreQuantOutput(__gm__ int8_t* dst, __ubuf__ int8_t* src, uint64_t blockCount,
                                            uint64_t offset, uint64_t n, uint64_t singleN);

    __aicore__ inline void StoreQuantScaleCompact(__gm__ int8_t* dst, __ubuf__ int8_t* src, uint64_t blockCount,
                                                  uint64_t offset, uint64_t scaleN, uint64_t singleN);

    // GM base addresses and typed pointers
    GM_ADDR yGmAddr_{nullptr};
    GM_ADDR yScaleGmAddr_{nullptr};
    __gm__ int8_t* quantOutputGlobal_ = nullptr;
    __gm__ int8_t* quantScaleGlobal_ = nullptr;

    // UB pointers ordered by physical layout
    __ubuf__ DataTypeIn* activationInputUb_ = nullptr;
    __ubuf__ bfloat16_t* gluRes_ = nullptr;
    __ubuf__ int8_t* quantOutput_ = nullptr;
    __ubuf__ int8_t* quantScaleOutput_ = nullptr;
    __ubuf__ uint16_t* maxExp_ = nullptr;
    __ubuf__ uint16_t* inverseMxScale_ = nullptr;
    __ubuf__ float* weightUb_ = nullptr;

    // 当前计算形状。
    int64_t intermediateHiddenSize_;
    int64_t intermediateHiddenScaleElements_;

    // 激活配置。
    float clampLimit_{0.0f};
    uint8_t actMode_{static_cast<uint8_t>(ActMode::SWIGLU)};
    uint8_t actSubMode_{static_cast<uint8_t>(ActSubMode::DEFAULT)};
    float activationAlpha_{1.0f};
    float activationBeta_{1.0f};
    uint32_t tileM_{L1_TILE_M_256};
};

BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_TEMPLATE_PARAMS
__aicore__ inline void BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_SPECIALIZATION::Init(Params const& params)
{
    if constexpr (g_coreType == AIC) {
        return;
    }
    // Params 的生命周期可能短于 Epilogue 对象，因此保存输出 GM 地址。
    yGmAddr_ = params.yGmAddr;
    yScaleGmAddr_ = params.yScaleGmAddr;
    clampLimit_ = params.clampLimit;
    actMode_ = params.actMode;
    actSubMode_ = params.actSubMode;
    activationAlpha_ = params.activationAlpha;
    activationBeta_ = params.activationBeta;
    tileM_ = params.topkWeightsPrefetch ? L1_TILE_M_128 : L1_TILE_M_256;

    const bool isGelu = actMode_ == static_cast<uint8_t>(ActMode::GELU);
    const auto ubLayout =
        BuildActivationMxQuantUbOffsets<DataTypeIn>(isGelu, tileM_, TileN, params.topkWeightsPrefetch);
    activationInputUb_ = reinterpret_cast<__ubuf__ DataTypeIn*>(ubLayout.firstInputOffsetBytes);
    gluRes_ = reinterpret_cast<__ubuf__ bfloat16_t*>(ubLayout.activationOutputOffsetBytes);
    quantOutput_ = reinterpret_cast<__ubuf__ int8_t*>(ubLayout.quantOutputOffsetBytes);
    quantScaleOutput_ = reinterpret_cast<__ubuf__ int8_t*>(ubLayout.quantScaleOffsetBytes);
    if (!isGelu) {
        maxExp_ = reinterpret_cast<__ubuf__ uint16_t*>(ubLayout.maxExpOffsetBytes);
        inverseMxScale_ = reinterpret_cast<__ubuf__ uint16_t*>(ubLayout.inverseMxScaleOffsetBytes);
    }

    // 激活量化阶段同步计算的 topk 权重放在公共工作区之后，仅启用时绑定。
    if (params.topkWeightsPrefetch) {
        weightUb_ = reinterpret_cast<__ubuf__ float*>(ubLayout.topkWeightOffsetBytes);
    }
}

BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_TEMPLATE_PARAMS
__aicore__ inline void BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_SPECIALIZATION::UpdateGlobalAddr(const BlockCoord& baseOffset)
{
    if constexpr (g_coreType == AIV) {
        quantOutputGlobal_ = (__gm__ int8_t*)yGmAddr_ + Get<Y_IDX>(baseOffset);
        quantScaleGlobal_ = (__gm__ int8_t*)yScaleGmAddr_ + Get<Y_SCALE_IDX>(baseOffset);
    }
}

BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_TEMPLATE_PARAMS
__aicore__ inline void BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_SPECIALIZATION::UpdateNextProblem(
    const ProblemShape& problemShape)
{
    intermediateHiddenSize_ = Get<N_VALUE>(problemShape);
    intermediateHiddenScaleElements_ =
        Ops::Base::CeilDiv(static_cast<uint64_t>(intermediateHiddenSize_), static_cast<uint64_t>(MXFP_DIVISOR_SIZE)) *
        MXFP_MULTI_BASE_SIZE;
}

BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_TEMPLATE_PARAMS
__aicore__ inline auto BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_SPECIALIZATION::GetTopkWeightTensor()
{
    return weightUb_;
}

BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_TEMPLATE_PARAMS
__aicore__ inline typename BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_SPECIALIZATION::TileExecutionContext
BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_SPECIALIZATION::PrepareTileExecutionContext(const BlockShape& blockShape,
                                                                               const BlockCoord& blockCoord,
                                                                               uint16_t pingpongIdx)
{
    TileExecutionContext tileContext{};
    tileContext.geometry.rowCount = Get<M_VALUE>(blockShape);
    tileContext.geometry.columnCount = Get<N_VALUE>(blockShape);

    tileContext.outputOffset = Get<Y_IDX>(blockCoord);
    tileContext.scaleOffset = Get<Y_SCALE_IDX>(blockCoord);

    const bool isGelu = actMode_ == static_cast<uint8_t>(ActMode::GELU);
    tileContext.buffers = ResolveActivationMxQuantUbPointers<DataTypeIn>(
        activationInputUb_, gluRes_, quantOutput_, reinterpret_cast<__ubuf__ uint16_t*>(quantScaleOutput_),
        isGelu ? nullptr : maxExp_, isGelu ? nullptr : inverseMxScale_, tileContext.geometry.columnCount, pingpongIdx,
        isGelu, tileM_ * TileN);
    if (isGelu) {
        tileContext.geometry.outputRowStrideElements = TileN;
    } else {
        tileContext.geometry.outputRowStrideElements =
            Ops::Base::CeilAlign(tileContext.geometry.columnCount, static_cast<uint32_t>(ONE_BLK_SIZE));
    }
    return tileContext;
}

BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_TEMPLATE_PARAMS
template <bool IsTopkWeightsPrefetch>
__aicore__ inline Activation::GatedActivationTileContext<DataTypeIn>
BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_SPECIALIZATION::BuildGatedActivationContext(const TileExecutionContext& tileContext)
{
    const UbPointers& ubPointers = tileContext.buffers;
    const uint16_t validColumnCount = static_cast<uint16_t>(tileContext.geometry.columnCount);
    Activation::GatedActivationTileContext<DataTypeIn> gatedActivationContext{};
    gatedActivationContext.gate = ubPointers.firstInput;
    gatedActivationContext.up = ubPointers.secondInput;
    gatedActivationContext.output = ubPointers.activationOutput;
    // 每行输入由 gate、up 两段组成，validColumnCount 为其中一段的宽度。
    // 当前 tiling 要求完整的 N tile，hiddenDim 按 256 对齐。
    gatedActivationContext.inputRowStrideElements = static_cast<uint32_t>(validColumnCount) * ACTIVATION_N_HALF;
    gatedActivationContext.outputRowStrideElements = tileContext.geometry.outputRowStrideElements;
    gatedActivationContext.rowLoopCount = static_cast<uint16_t>(tileContext.geometry.rowCount);
    Activation::ConfigureGatedActivationTail(gatedActivationContext, validColumnCount);
    if constexpr (IsTopkWeightsPrefetch) {
        gatedActivationContext.topkWeights = weightUb_;
    } else {
        gatedActivationContext.topkWeights = nullptr;
    }
    return gatedActivationContext;
}

BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_TEMPLATE_PARAMS
template <bool IsTopkWeightsPrefetch>
__aicore__ inline void BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_SPECIALIZATION::RunGatedActivationTile(
    const TileExecutionContext& tileContext)
{
    auto context = BuildGatedActivationContext<IsTopkWeightsPrefetch>(tileContext);
    Activation::RunGatedActivation<DataTypeIn, IsTopkWeightsPrefetch>(context, actMode_, actSubMode_, clampLimit_,
                                                                      activationAlpha_, activationBeta_);
}

BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_TEMPLATE_PARAMS
template <bool IsTopkWeightsPrefetch>
__aicore__ inline void BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_SPECIALIZATION::RunGeluActivationTile(
    const TileExecutionContext& tileContext)
{
    Activation::GeluActivationTileContext<DataTypeIn> context{};
    context.input = tileContext.buffers.firstInput;
    context.output = tileContext.buffers.activationOutput;
    context.topkWeights = IsTopkWeightsPrefetch ? weightUb_ : nullptr;
    context.rowStrideElements = TileN;
    context.rowCount = static_cast<uint16_t>(tileContext.geometry.rowCount);
    context.validColumnCount = static_cast<uint16_t>(tileContext.geometry.columnCount);
    Activation::RunGeluActivation<DataTypeIn, IsTopkWeightsPrefetch>(context);
}

BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_TEMPLATE_PARAMS
template <bool IsTopkWeightsPrefetch>
__aicore__ inline void BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_SPECIALIZATION::RunGeluMxQuantTile(
    const TileExecutionContext& tileContext)
{
    constexpr bool isFp4 = IsSameType<DataTypeOut, fp4x2_e2m1_t>::value || IsSameType<DataTypeOut, fp4x2_e1m2_t>::value;
    const UbPointers& ubPointers = tileContext.buffers;
    GeluQuant::TileContext context{};
    context.activation = ubPointers.activationOutput;
    context.quantOutput = ubPointers.quantOutput;
    context.scaleOutput = (__ubuf__ uint8_t*)ubPointers.quantScale;
    context.rowCount = static_cast<uint16_t>(tileContext.geometry.rowCount);
    context.activationRowStrideElements = TileN;
    context.quantRowStrideBytes = IsTopkWeightsPrefetch ? (isFp4 ? TileN / 2U : TileN) : TileN * sizeof(DataTypeIn);
    context.scaleRowStrideBytes =
        IsTopkWeightsPrefetch ? (TileN / MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE : TileN * sizeof(DataTypeIn);
    GeluQuant::RunGeluMxQuant<DataTypeOut, TileN>(context);
}

BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_TEMPLATE_PARAMS
__aicore__ inline void BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_SPECIALIZATION::RunGatedMxQuantTile(
    const TileExecutionContext& tileContext)
{
    const UbPointers& ubPointers = tileContext.buffers;
    const uint16_t validRowCount = static_cast<uint16_t>(tileContext.geometry.rowCount);
    const uint32_t outputRowStrideElements = tileContext.geometry.outputRowStrideElements;
    const uint32_t dataCount = validRowCount * outputRowStrideElements;
    const uint32_t scaleCount = dataCount / ONE_BLK_SIZE;

    Quant::ComputeMaxExp<bfloat16_t>(ubPointers.activationOutput, ubPointers.maxExp, dataCount);
    Quant::ComputeScale<DataTypeOut>(ubPointers.maxExp, ubPointers.quantScale, ubPointers.inverseMxScale, scaleCount);
    if constexpr (IsSameType<DataTypeOut, fp8_e4m3fn_t>::value || IsSameType<DataTypeOut, fp8_e5m2_t>::value) {
        Quant::ComputeFp8Data<bfloat16_t, DataTypeOut, AscendC::RoundMode::CAST_TRUNC, AscendC::RoundMode::CAST_RINT>(
            ubPointers.activationOutput, ubPointers.inverseMxScale, ubPointers.quantOutput, dataCount);
    }
    if constexpr (IsSameType<DataTypeOut, fp4x2_e2m1_t>::value || IsSameType<DataTypeOut, fp4x2_e1m2_t>::value) {
        Quant::ComputeFp4Data<bfloat16_t, DataTypeOut, AscendC::RoundMode::CAST_TRUNC, AscendC::RoundMode::CAST_RINT>(
            ubPointers.activationOutput, ubPointers.inverseMxScale, ubPointers.quantOutput, dataCount);
    }
}

BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_TEMPLATE_PARAMS
__aicore__ inline void BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_SPECIALIZATION::StoreQuantTile(
    const TileExecutionContext& tileContext)
{
    const TileGeometry& tileGeometry = tileContext.geometry;
    const uint32_t bufferOffset = tileContext.buffers.selectedSlotOffsetBytes;
    __ubuf__ int8_t* quantOutputTile = quantOutput_ + bufferOffset;
    __ubuf__ int8_t* quantScaleTile = quantScaleOutput_ + bufferOffset;

    StoreQuantOutput(quantOutputGlobal_, quantOutputTile, tileGeometry.rowCount, tileContext.outputOffset,
                     intermediateHiddenSize_, tileGeometry.columnCount);
    // scale已按compact布局生成，直接copy到GM，省掉原先TransMxScaleLayout重排scale。
    StoreQuantScaleCompact(quantScaleGlobal_, quantScaleTile, tileGeometry.rowCount, tileContext.scaleOffset,
                           intermediateHiddenScaleElements_, tileGeometry.columnCount);
}

BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_TEMPLATE_PARAMS
__aicore__ inline void BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_SPECIALIZATION::StoreGeluQuantTile(
    const TileExecutionContext& tileContext)
{
    constexpr bool isFp4 = IsSameType<DataTypeOut, fp4x2_e2m1_t>::value || IsSameType<DataTypeOut, fp4x2_e1m2_t>::value;
    const uint32_t validColumns = tileContext.geometry.columnCount;
    const uint32_t inputRowBytes = TileN * sizeof(DataTypeIn);
    const uint32_t quantRowBytes = isFp4 ? validColumns / 2U : validColumns;
    const uint32_t alignedQuantRowBytes = Ops::Base::CeilAlign(quantRowBytes, static_cast<uint32_t>(ONE_BLK_SIZE));
    const uint32_t scaleRowBytes =
        Ops::Base::CeilDiv(validColumns, static_cast<uint32_t>(MXFP_DIVISOR_SIZE)) * MXFP_MULTI_BASE_SIZE;
    const uint32_t bufferOffset = tileContext.buffers.selectedSlotOffsetBytes;
    __ubuf__ int8_t* quantOutputTile = quantOutput_ + bufferOffset;
    __ubuf__ int8_t* quantScaleTile = quantScaleOutput_ + bufferOffset;

    const uint16_t rowCount = static_cast<uint16_t>(tileContext.geometry.rowCount);
    const uint64_t quantGmPitchBytes = isFp4 ? intermediateHiddenSize_ / 2U : intermediateHiddenSize_;
    const uint32_t quantUbPitchBytes =
        alignedQuantRowBytes + ((inputRowBytes - alignedQuantRowBytes) / ONE_BLK_SIZE) * ONE_BLK_SIZE;
    const uint64_t quantOffset = isFp4 ? tileContext.outputOffset / 2U : tileContext.outputOffset;
    MegaMoeImpl::CopyUbToGm(quantOutputGlobal_ + quantOffset, quantOutputTile,
                            MegaMoeImpl::CopyRows{rowCount, quantRowBytes, quantGmPitchBytes, quantUbPitchBytes});

    const uint32_t scaleUbPitchBytes = Ops::Base::CeilAlign(scaleRowBytes, static_cast<uint32_t>(ONE_BLK_SIZE)) +
                                       ((inputRowBytes - ONE_BLK_SIZE) / ONE_BLK_SIZE) * ONE_BLK_SIZE;
    MegaMoeImpl::CopyUbToGm(
        quantScaleGlobal_ + tileContext.scaleOffset, quantScaleTile,
        MegaMoeImpl::CopyRows{rowCount, scaleRowBytes, static_cast<uint64_t>(intermediateHiddenScaleElements_),
                              scaleUbPitchBytes});
}

BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_TEMPLATE_PARAMS
__aicore__ inline void BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_SPECIALIZATION::StoreQuantOutput(
    __gm__ int8_t* dst, __ubuf__ int8_t* src, uint64_t blockCount, uint64_t offset, uint64_t n, uint64_t singleN)
{
    uint32_t rowBytes = static_cast<uint32_t>(singleN);
    uint64_t gmPitchBytes = n;
    if constexpr (AscendC::IsSameType<DataTypeOut, fp4x2_e2m1_t>::value ||
                  AscendC::IsSameType<DataTypeOut, fp4x2_e1m2_t>::value) {
        rowBytes >>= 1;
        gmPitchBytes >>= 1;
        offset >>= 1;
    }
    const uint32_t ubPitchBytes = Ops::Base::CeilAlign(rowBytes, uint32_t{32});
    MegaMoeImpl::CopyUbToGm(
        dst + offset, src,
        MegaMoeImpl::CopyRows{static_cast<uint16_t>(blockCount), rowBytes, gmPitchBytes, ubPitchBytes});
}

BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_TEMPLATE_PARAMS
__aicore__ inline void BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_SPECIALIZATION::StoreQuantScaleCompact(
    __gm__ int8_t* dst, __ubuf__ int8_t* src, uint64_t blockCount, uint64_t offset, uint64_t scaleN, uint64_t singleN)
{
    const uint32_t rowBytes =
        Ops::Base::CeilDiv(singleN, static_cast<uint64_t>(MXFP_DIVISOR_SIZE)) * MXFP_MULTI_BASE_SIZE;
    // scale 在 UB 中紧凑存放，按有效 scale 字节数推进，不按 32B 对齐步长推进。
    MegaMoeImpl::CopyUbToGm(dst + offset, src,
                            MegaMoeImpl::CopyRows{static_cast<uint16_t>(blockCount), rowBytes, scaleN, rowBytes});
}

BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_TEMPLATE_PARAMS
template <bool IsTopkWeightsPrefetch>
__aicore__ inline void BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_SPECIALIZATION::RunActivationMxQuantTile(
    const TileExecutionContext& tileContext)
{
    const bool isGelu = actMode_ == static_cast<uint8_t>(ActMode::GELU);
    if (isGelu) {
        RunGeluActivationTile<IsTopkWeightsPrefetch>(tileContext);
        RunGeluMxQuantTile<IsTopkWeightsPrefetch>(tileContext);
    } else {
        RunGatedActivationTile<IsTopkWeightsPrefetch>(tileContext);
        RunGatedMxQuantTile(tileContext);
    }
    MegaMoeImpl::PipeNotify<PIPE_V, PIPE_MTE3>(0);
    MegaMoeImpl::PipeWait<PIPE_V, PIPE_MTE3>(0);
    if constexpr (IsTopkWeightsPrefetch) {
        StoreQuantTile(tileContext);
    } else {
        if (isGelu) {
            StoreGeluQuantTile(tileContext);
        } else {
            StoreQuantTile(tileContext);
        }
    }
    MegaMoeImpl::PipeNotify<PIPE_MTE3, PIPE_V>(0);
    MegaMoeImpl::PipeWait<PIPE_MTE3, PIPE_V>(0);
    MegaMoeImpl::PipeNotify<PIPE_MTE3, PIPE_S>(0);
    MegaMoeImpl::PipeWait<PIPE_MTE3, PIPE_S>(0);
}

BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_TEMPLATE_PARAMS
__aicore__ inline void BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_SPECIALIZATION::operator()(bool topkWeightsPrefetch,
                                                                                     const BlockShape& blockShape,
                                                                                     const BlockCoord& blockCoord,
                                                                                     uint16_t pingpongIdx)
{
    if (Get<M_VALUE>(blockShape) == 0) {
        return;
    }

    const TileExecutionContext tileContext = PrepareTileExecutionContext(blockShape, blockCoord, pingpongIdx);
    SelectRuntimeBool(
        topkWeightsPrefetch, [&](auto prefetchTag) __attribute__((always_inline, cce_aicore)) {
            RunActivationMxQuantTile<decltype(prefetchTag)::value>(tileContext);
        });
}

} // namespace MegaMoeImpl

#undef BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_SPECIALIZATION
#undef BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_TEMPLATE_PARAMS

#endif // Arch35/Arch92 激活核函数
#endif // BLOCK_EPILOGUE_ACTIVATION_MX_QUANT_H
