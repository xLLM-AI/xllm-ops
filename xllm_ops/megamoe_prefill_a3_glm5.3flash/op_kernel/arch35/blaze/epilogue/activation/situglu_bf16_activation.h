/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_ARCH35_SITUGLU_BF16_ACTIVATION_H
#define MEGA_MOE_ARCH35_SITUGLU_BF16_ACTIVATION_H

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "../../../../arch35_92/blaze/epilogue/activation/activation_common.h"

namespace MegaMoeImpl {
namespace Activation {

#if !defined(__ASC_FTZ__)
namespace Reg = AscendC::Reg;

// 对齐 Ascend950 SiTUGlu 调用的默认 Tanh 算法，保留截断范围及 Exp、Add、Div 的执行顺序。
__simd_callee__ inline void ComputeSiTUGluBf16Tanh(Reg::RegTensor<float>& value, Reg::MaskReg mask)
{
    Reg::RegTensor<float> denominator;
    Reg::Mins(value, value, 8.8F, mask);
    Reg::Maxs(value, value, -8.8F, mask);
    Reg::Muls(value, value, 2.0F, mask);
    Reg::Exp(value, value, mask);
    Reg::Adds(denominator, value, 1.0F, mask);
    Reg::Adds(value, value, -1.0F, mask);
    Reg::Div(value, value, denominator, mask);
}

template <bool IsLinear>
__simd_callee__ inline void ComputeSiTUGluBf16(Reg::RegTensor<float>& result, Reg::RegTensor<float>& gate,
                                               Reg::RegTensor<float>& up, Reg::RegTensor<float>& one, Reg::MaskReg mask,
                                               float beta, float invBeta, float linearBeta, float invLinearBeta)
{
    Reg::Muls(result, gate, invBeta, mask);
    ComputeSiTUGluBf16Tanh(result, mask);
    Reg::Muls(result, result, beta, mask);

    Reg::RegTensor<float> sigmoid;
    Reg::Muls(sigmoid, gate, -1.0F, mask);
    Reg::Exp(sigmoid, sigmoid, mask);
    Reg::Adds(sigmoid, sigmoid, 1.0F, mask);
    Reg::Div(sigmoid, one, sigmoid, mask);
    Reg::Mul(result, result, sigmoid, mask);

    if constexpr (IsLinear) {
        Reg::Muls(up, up, invLinearBeta, mask);
        ComputeSiTUGluBf16Tanh(up, mask);
        Reg::Muls(up, up, linearBeta, mask);
    }
    Reg::Mul(result, result, up, mask);
}

template <bool TopkWeightsPrefetch, bool IsLinear>
__simd_vf__ inline void RunSiTUGluBf16(GatedActivationTileContext<bfloat16_t> context, float beta, float invBeta,
                                       float linearBeta, float invLinearBeta)
{
    Reg::RegTensor<bfloat16_t> inputReg, outputReg;
    Reg::RegTensor<float> gateReg, upReg, resultReg, weightReg, oneReg;
    Reg::MaskReg fullMask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::Duplicate(oneReg, 1.0F);
    uint32_t tailComputeCount = context.tailComputeMaskElementCount;
    uint32_t tailStoreCount = context.tailStoreMaskElementCount;
    uint32_t paddingCount = context.additionalPaddingStoreMaskElementCount;
    Reg::MaskReg tailComputeMask = Reg::UpdateMask<float>(tailComputeCount);
    Reg::MaskReg tailStoreMask = Reg::UpdateMask<float>(tailStoreCount);
    Reg::MaskReg paddingMask = Reg::UpdateMask<bfloat16_t>(paddingCount);
    for (uint16_t rowIndex = 0U; rowIndex < context.rowLoopCount; ++rowIndex) {
        if constexpr (TopkWeightsPrefetch) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(
                weightReg, context.topkWeights + rowIndex * INT32_PER_256B + WEIGHT_INDEX);
        }
        const uint32_t inputRowOffset = static_cast<uint32_t>(rowIndex) * context.inputRowStrideElements;
        const uint32_t outputRowOffset = static_cast<uint32_t>(rowIndex) * context.outputRowStrideElements;
        for (uint16_t vectorIndex = 0U; vectorIndex < context.fullVectorLoopCount + context.needTailVectorCompute;
             ++vectorIndex) {
            Reg::MaskReg computeMask = fullMask, storeMask = fullMask;
            if (vectorIndex == context.fullVectorLoopCount) {
                computeMask = tailComputeMask;
                storeMask = tailStoreMask;
            }
            const uint32_t offset = static_cast<uint32_t>(vectorIndex) * VECTOR_LENGTH_FP32;
            Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(inputReg,
                                                                       context.gate + inputRowOffset + offset);
            Reg::Cast<float, bfloat16_t, CAST_INPUT_TO_FP32>(gateReg, inputReg, computeMask);
            Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(inputReg, context.up + inputRowOffset + offset);
            Reg::Cast<float, bfloat16_t, CAST_INPUT_TO_FP32>(upReg, inputReg, computeMask);
            ComputeSiTUGluBf16<IsLinear>(resultReg, gateReg, upReg, oneReg, computeMask, beta, invBeta, linearBeta,
                                         invLinearBeta);
            if constexpr (TopkWeightsPrefetch) {
                Reg::Mul(resultReg, resultReg, weightReg, computeMask);
            }
            Reg::Cast<bfloat16_t, float, CAST_FP32_TO_BF16>(outputReg, resultReg, computeMask);
            Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(context.output + outputRowOffset + offset,
                                                                       outputReg, storeMask);
        }
        if (context.needAdditionalPaddingStore != 0U) {
            Reg::Duplicate(outputReg, static_cast<bfloat16_t>(0));
            Reg::StoreAlign<bfloat16_t>(context.additionalPaddingOutput + outputRowOffset, outputReg, paddingMask);
        }
    }
}

#else
__simd_callee__ inline void ComputeSiTUGluBf16Tanh(vector_float& value, vector_bool mask)
{
    vector_float denominator;
    asc_min_scalar(value, value, 8.8F, mask);
    asc_max_scalar(value, value, -8.8F, mask);
    asc_mul_scalar(value, value, 2.0F, mask);
    asc_exp(value, value, mask);
    asc_add_scalar(denominator, value, 1.0F, mask);
    asc_add_scalar(value, value, -1.0F, mask);
    asc_div(value, value, denominator, mask);
}

template <bool IsLinear>
__simd_callee__ inline void ComputeSiTUGluBf16(vector_float& result, vector_float& gate, vector_float& up,
                                               vector_float& one, vector_bool mask, float beta, float invBeta,
                                               float linearBeta, float invLinearBeta)
{
    asc_mul_scalar(result, gate, invBeta, mask);
    ComputeSiTUGluBf16Tanh(result, mask);
    asc_mul_scalar(result, result, beta, mask);

    vector_float sigmoid;
    asc_mul_scalar(sigmoid, gate, -1.0F, mask);
    asc_exp(sigmoid, sigmoid, mask);
    asc_add_scalar(sigmoid, sigmoid, 1.0F, mask);
    asc_div(sigmoid, one, sigmoid, mask);
    asc_mul(result, result, sigmoid, mask);

    if constexpr (IsLinear) {
        asc_mul_scalar(up, up, invLinearBeta, mask);
        ComputeSiTUGluBf16Tanh(up, mask);
        asc_mul_scalar(up, up, linearBeta, mask);
    }
    asc_mul(result, result, up, mask);
}

template <bool TopkWeightsPrefetch, bool IsLinear>
__simd_vf__ inline void RunSiTUGluBf16(GatedActivationTileContext<bfloat16_t> context, float beta, float invBeta,
                                       float linearBeta, float invLinearBeta)
{
    vector_bool fullMask = asc_create_mask_b32(PAT_ALL);
    uint32_t tailComputeCount = context.tailComputeMaskElementCount;
    uint32_t tailStoreCount = context.tailStoreMaskElementCount;
    uint32_t paddingCount = context.additionalPaddingStoreMaskElementCount;
    vector_bool tailComputeMask = asc_update_mask_b32(tailComputeCount);
    vector_bool tailStoreMask = asc_update_mask_b32(tailStoreCount);
    vector_bool paddingMask = asc_update_mask_b16(paddingCount);
    vector_float oneReg;
    asc_duplicate_scalar(oneReg, 1.0F, fullMask);
    __ubuf__ float* topkWeights = context.topkWeights;
    if constexpr (TopkWeightsPrefetch) {
        topkWeights += WEIGHT_INDEX;
    }
    for (uint16_t rowIndex = 0U; rowIndex < context.rowLoopCount; ++rowIndex) {
        vector_float gateReg, upReg, resultReg, weightReg;
        if constexpr (TopkWeightsPrefetch) {
            asc_loadalign_brc_elem_postupdate(weightReg, topkWeights, INT32_PER_256B);
        }
        const uint32_t inputRowOffset = static_cast<uint32_t>(rowIndex) * context.inputRowStrideElements;
        const uint32_t outputRowOffset = static_cast<uint32_t>(rowIndex) * context.outputRowStrideElements;
        __ubuf__ bfloat16_t* gate = context.gate + inputRowOffset;
        __ubuf__ bfloat16_t* up = context.up + inputRowOffset;
        __ubuf__ uint32_t* output = reinterpret_cast<__ubuf__ uint32_t*>(context.output + outputRowOffset);
        for (uint16_t vectorIndex = 0U; vectorIndex < context.fullVectorLoopCount + context.needTailVectorCompute;
             ++vectorIndex) {
            vector_bool computeMask = fullMask, storeMask = fullMask;
            if (vectorIndex == context.fullVectorLoopCount) {
                computeMask = tailComputeMask;
                storeMask = tailStoreMask;
            }
            LoadActivationInput<bfloat16_t>(gateReg, gate, computeMask);
            LoadActivationInput<bfloat16_t>(upReg, up, computeMask);
            ComputeSiTUGluBf16<IsLinear>(resultReg, gateReg, upReg, oneReg, computeMask, beta, invBeta, linearBeta,
                                         invLinearBeta);
            if constexpr (TopkWeightsPrefetch) {
                asc_mul(resultReg, resultReg, weightReg, computeMask);
            }
            StoreActivationOutput(output, resultReg, computeMask, storeMask);
        }
        if (context.needAdditionalPaddingStore != 0U) {
            vector_bfloat16_t zeroReg;
            asc_duplicate_scalar(zeroReg, static_cast<bfloat16_t>(0), paddingMask);
            asc_storealign(reinterpret_cast<__ubuf__ bfloat16_t*>(output), zeroReg, paddingMask);
        }
    }
}

#endif

} // namespace Activation
} // namespace MegaMoeImpl

#endif
#endif
