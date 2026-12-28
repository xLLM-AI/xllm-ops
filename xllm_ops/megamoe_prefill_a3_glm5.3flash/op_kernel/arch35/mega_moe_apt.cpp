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
 * \file mega_moe_apt.cpp
 */

#include "../arch35_92/common/mega_moe_hcomm_version.h"

#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#ifdef ENABLE_TENSOR_API
#include "mega_moe_wave_a8w8.h"
#include "mega_moe_wave_a4w4.h"
#include "mega_moe_wave_a8w4.h"
#include "mega_moe_wave_a16w16.h"
#endif

#if defined(ENABLE_MEGA_MOE_LAYERED_KERNEL)
#include "mega_moe_layered.h"
#endif

#include "../arch35_92/mega_moe_tiling.h"
#include "../arch35_92/mega_moe_arch35_92_tiling_key.h"
#include <type_traits>

using namespace AscendC;

// FORMAT_WEIGHT* 由算子输入签名注入。部分 device 编译环境未声明 NZ_C0_32 枚举名，
// 此处补充其协议值，仅用于编译期 format 模板参数。
#ifndef FORMAT_FRACTAL_NZ_C0_32
#define FORMAT_FRACTAL_NZ_C0_32 51
#endif

#ifdef ENABLE_TENSOR_API
namespace MegaMoeImpl {

template <typename XType, typename OutputType, typename TopkWeightsType, typename MoeWeightType,
          int32_t MoeWeight1Format, int32_t MoeWeight2Format, typename SharedWeightType, int32_t SharedWeight1Format,
          int32_t SharedWeight2Format, int32_t MoeQuantMode, int32_t SharedQuantMode>
class MegaMoeMteWave : public MegaMoeA8W8Wave<XType, OutputType, TopkWeightsType, MoeWeightType, MoeQuantMode,
                                              SharedWeightType, SharedQuantMode, MoeWeight1Format, MoeWeight2Format,
                                              SharedWeight1Format, SharedWeight2Format> {};

template <typename XType, typename OutputType, typename TopkWeightsType, int32_t MoeWeight1Format,
          int32_t MoeWeight2Format, typename SharedWeightType, int32_t SharedWeight1Format, int32_t SharedWeight2Format,
          int32_t SharedQuantMode>
class MegaMoeMteWave<XType, OutputType, TopkWeightsType, fp4x2_e2m1_t, MoeWeight1Format, MoeWeight2Format,
                     SharedWeightType, SharedWeight1Format, SharedWeight2Format, EXPERT_QUANT_OUT_DTYPE_E4M3FN,
                     SharedQuantMode>
    : public MegaMoeA8W4Wave<XType, OutputType, TopkWeightsType, fp4x2_e2m1_t, EXPERT_QUANT_OUT_DTYPE_E4M3FN,
                             SharedWeightType, SharedQuantMode, MoeWeight1Format, MoeWeight2Format, SharedWeight1Format,
                             SharedWeight2Format> {};

template <typename XType, typename OutputType, typename TopkWeightsType, int32_t MoeWeight1Format,
          int32_t MoeWeight2Format, typename SharedWeightType, int32_t SharedWeight1Format, int32_t SharedWeight2Format,
          int32_t SharedQuantMode>
class MegaMoeMteWave<XType, OutputType, TopkWeightsType, fp4x2_e2m1_t, MoeWeight1Format, MoeWeight2Format,
                     SharedWeightType, SharedWeight1Format, SharedWeight2Format, EXPERT_QUANT_OUT_DTYPE_E2M1,
                     SharedQuantMode>
    : public MegaMoeA4W4Wave<XType, OutputType, TopkWeightsType, fp4x2_e2m1_t, EXPERT_QUANT_OUT_DTYPE_E2M1,
                             SharedWeightType, SharedQuantMode, MoeWeight1Format, MoeWeight2Format, SharedWeight1Format,
                             SharedWeight2Format> {};

#ifdef MEGA_MOE_ARCH35_DEVICE
// BF16 直通固定为两级 BF16 计算和非量化 Combine，其余参数沿用原入口。
template <typename TopkWeightsType, int32_t MoeWeight1Format, int32_t MoeWeight2Format, int32_t SharedWeight1Format,
          int32_t SharedWeight2Format>
class MegaMoeMteWave<bfloat16_t, bfloat16_t, TopkWeightsType, bfloat16_t, MoeWeight1Format, MoeWeight2Format,
                     bfloat16_t, SharedWeight1Format, SharedWeight2Format, EXPERT_QUANT_OUT_DTYPE_BF16,
                     EXPERT_QUANT_OUT_DTYPE_BF16>
    : public MegaMoeA16W16Wave<TopkWeightsType, MoeWeight1Format, MoeWeight2Format, SharedWeight1Format,
                               SharedWeight2Format> {};
#endif

#ifdef ENABLE_MEGA_MOE_LAYERED_KERNEL
template <typename XType, typename OutputType, typename TopkWeightsType, typename MoeWeightType,
          uint8_t DispatchQuantOutType, int32_t MoeWeight1Format, int32_t MoeWeight2Format, typename RunOp>
__aicore__ inline void RunLayeredMoeByTopology(GM_ADDR context, int64_t topoType, const RunOp& runOp)
{
#ifdef ENABLE_MEGA_MOE_LAYERED_ROCE_KERNEL
    if (topoType == TOPO_TYPE_UBOE) {
        MegaMoeLayered<XType, OutputType, TopkWeightsType, MoeWeightType, DispatchQuantOutType, MoeWeight1Format,
                       MoeWeight2Format, LayeredUboeComm>
            op(context);
        runOp(op);
        return;
    }
    if (topoType == TOPO_TYPE_URMA_ROCE) {
        MegaMoeLayered<XType, OutputType, TopkWeightsType, MoeWeightType, DispatchQuantOutType, MoeWeight1Format,
                       MoeWeight2Format, LayeredUbxComm>
            op(context);
        runOp(op);
        return;
    }
#endif
    if (topoType == TOPO_TYPE_URMA) {
        MegaMoeLayered<XType, OutputType, TopkWeightsType, MoeWeightType, DispatchQuantOutType, MoeWeight1Format,
                       MoeWeight2Format>
            op(context);
        runOp(op);
    }
}
#endif

} // namespace MegaMoeImpl
#endif

template <typename MoeWeightType, typename SharedWeightType, uint8_t DispatchQuantOutType, uint8_t SharedQuantOutType,
          uint8_t CommModeType>
__global__ __aicore__ void mega_moe(GM_ADDR context, GM_ADDR x, GM_ADDR topkIds, GM_ADDR topkWeights, GM_ADDR weight1,
                                    GM_ADDR weight2, GM_ADDR weightScales1, GM_ADDR weightScales2, GM_ADDR bias1,
                                    GM_ADDR bias2, GM_ADDR xActiveMask, GM_ADDR scales, GM_ADDR sharedWeight1,
                                    GM_ADDR sharedWeight2, GM_ADDR sharedWeightScales1, GM_ADDR sharedWeightScales2,
                                    GM_ADDR sharedBias1, GM_ADDR sharedBias2, GM_ADDR maskBuffer, GM_ADDR yOut,
                                    GM_ADDR expertTokenNumsOut, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    InitSocState();
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(MegaMoeTilingData);
    GET_TILING_DATA_WITH_STRUCT(MegaMoeTilingData, tilingData, tilingGM);
#if defined(ENABLE_TENSOR_API) && defined(ORIG_DTYPE_X) && defined(ORIG_DTYPE_Y) && (ORIG_DTYPE_Y == DT_BF16) && \
    defined(ORIG_DTYPE_WEIGHT1) && \
    ((ORIG_DTYPE_WEIGHT1 == DT_FLOAT8_E5M2) || (ORIG_DTYPE_WEIGHT1 == DT_FLOAT8_E4M3FN) || \
     (ORIG_DTYPE_WEIGHT1 == DT_FLOAT4_E2M1) || (ORIG_DTYPE_WEIGHT1 == DT_BF16)) && \
    defined(ORIG_DTYPE_WEIGHT2) && (ORIG_DTYPE_WEIGHT2 == ORIG_DTYPE_WEIGHT1)
    // def 的 x 类型列表共用；BF16 权重组合仅实例化 BF16 x 对应的执行入口。
    if constexpr (CommModeType == TILINGKEY_TPL_MTE &&
                  (!std::is_same<MoeWeightType, bfloat16_t>::value || std::is_same<DTYPE_X, bfloat16_t>::value)) {
        MegaMoeImpl::MegaMoeMteWave<DTYPE_X, DTYPE_Y, DTYPE_TOPK_WEIGHTS, MoeWeightType, FORMAT_WEIGHT1, FORMAT_WEIGHT2,
                                    SharedWeightType, FORMAT_SHARED_WEIGHT1, FORMAT_SHARED_WEIGHT2,
                                    DispatchQuantOutType, SharedQuantOutType>
            op;
        op.Init(context, x, topkIds, topkWeights, weight1, weight2, xActiveMask, weightScales1, weightScales2, scales,
                sharedWeight1, sharedWeight2, sharedWeightScales1, sharedWeightScales2, yOut, expertTokenNumsOut,
                workspaceGM, &tilingData, tilingGM);
        op.Process();
    } else if constexpr (CommModeType == TILINGKEY_TPL_URMA) {
#if defined(ENABLE_MEGA_MOE_LAYERED_KERNEL) && (ORIG_DTYPE_X == DT_BF16)
        if (tilingData.dispatchQuantMode == DISPATCH_QUANT_MODE_MXFP) {
            const auto runOp = [&](auto& op) __attribute__((cce_aicore))
            {
                op.Init(x, topkIds, topkWeights, weight1, weight2, xActiveMask, weightScales1, weightScales2, scales,
                        sharedWeight1, sharedWeight2, sharedWeightScales1, sharedWeightScales2, yOut,
                        expertTokenNumsOut, workspaceGM, &tilingData);
                op.Process();
            };
            MegaMoeImpl::RunLayeredMoeByTopology<DTYPE_X, DTYPE_Y, DTYPE_TOPK_WEIGHTS, DTYPE_WEIGHT1,
                                                 DispatchQuantOutType, FORMAT_WEIGHT1, FORMAT_WEIGHT2>(
                context, tilingData.compute.topoType, runOp);
        }
#endif
    }
#endif
}
