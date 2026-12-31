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
 * \file conv3d_v2_intf.h
 * \brief
 */

#ifndef CONV3D_V2_INTF_H
#define CONV3D_V2_INTF_H

#include "../../common/arch35/conv_common_func_arch35.h"
#include "../../common/arch35/conv_framework_util_arch35.h"
#include "conv3d_v2_common_func.h"
#include "conv3d_v2_config.h"
#include "conv3d_v2_util.h"

namespace conv3d {
using namespace conv;

template <class Config, template <typename, class> class Impl>
struct Conv3dIntf {
    using Ext = Impl<Conv3dIntf, Config>;
    using FmapT = typename Config::FmapT;
    using WeightT = typename Config::WeightT;
    using OutputT = typename Config::OutputT;
    using Output1T = half;
    using BiasT = typename Config::BiasT;
    using ScaleT = typename Config::ScaleT;
    using L0cT = typename Config::L0cT;
    using ContextType = typename Ext::ContextData;
    using ImplDataType = typename Ext::ImplDataType;
    using ConvParam = typename Config::ConvParam;
    using ReluWeightT = typename Config::ReluWeightT;

    constexpr static bool isExtendConv2d = false;
    constexpr static int8_t outputOrder = ConvParam::outputOrder;
    constexpr static int8_t groupType = ConvParam::groupType;
    constexpr static bool bigKernelFlag = ConvParam::bigKernel == 1;
    constexpr static int8_t l0PingPong = ConvParam::l0PingPong;
    constexpr static int8_t l1PingPong = ConvParam::l1PingPong;
    constexpr static bool bL1DBFlag = ConvParam::l1PingPong == static_cast<int8_t>(ConvL1PingPong::BL1_OPEN) ||
                                      ConvParam::l1PingPong == static_cast<int8_t>(ConvL1PingPong::ALL_OPEN);
    constexpr static bool hasHL1IterFlag = true;
    constexpr static bool hasWL1IterFlag = true;
    constexpr static bool hasHL0IterFlag = true;
    constexpr static bool hasWL0IterFlag = true;
    constexpr static bool hasNL0IterFlag = true;
    constexpr static bool hasNL1IterFlag = true;
    constexpr static bool hasML1IterFlag = true;
    constexpr static bool hasML0IterFlag = true;
    // In bigKernel(kernel-split) cases, totalK is far beyond kL0, so K reduction must go
    // through the multi-K ReduceK loop: ReduceOneK pins kIter=0, which breaks the
    // M_MTE1 event 0/1 rotation pairing of ReduceKOpenL0APingPong (l0PingPong==1) and
    // ReduceKOpenL0BPingPong (l0PingPong==2, same flag^1 wait pattern), leaving the
    // BL0 branch WaitFlag(M_MTE1, flag^1) blocked forever and hanging all AIC cores
    // without errcode. Hence bigKernel is excluded from kl0FullLoadFlag for both
    // l0PingPong values.
    constexpr static bool kl0FullLoadFlag = (ConvParam::l0PingPong == 1 || ConvParam::l0PingPong == 2) &&
                                            ConvParam::groupType !=
                                                static_cast<int8_t>(ConvGroupType::ORI_GROUP_CONV) &&
                                            !bigKernelFlag;
    constexpr static bool preFusionFlag = false;

    constexpr static bool kPreLoadAFlag = false;
    constexpr static bool kPreLoadBFlag = false;
    constexpr static bool kPreLoadABFlag = false;
    constexpr static bool kPreLoadFlag = kPreLoadAFlag || kPreLoadBFlag || kPreLoadABFlag;
    // IterOrder removed from tilingkey: read from tilingData->iterateMNOrder at runtime
    bool iterateMFirstRT = true;

    constexpr static auto formatFmap = Config::formatFmap;
    constexpr static auto formatWeight = Config::formatWeight;
    constexpr static auto formatOutput = Config::formatOutput;
    constexpr static auto posOutput = Config::posOutput;
    constexpr static bool WEIGHT_NZ_FLAG = Config::WEIGHT_NZ_FLAG;
    constexpr static bool isFixedPoint = false;
    constexpr static uint64_t k0 = C0_SIZE / sizeof(WeightT);
    constexpr static uint64_t k0FmapTail = C0_SIZE / sizeof(FmapT);
    constexpr static bool isDeQuantFlag = AscendC::IsSameType<FmapT, int8_t>::value &&
                                          (AscendC::IsSameType<BiasT, half>::value ||
                                           AscendC::IsSameType<BiasT, bfloat16_t>::value ||
                                           AscendC::IsSameType<BiasT, float>::value);
    constexpr static bool isQuantScene = !isDeQuantFlag && (AscendC::IsSameType<L0cT, int32_t>::value &&
                                                            AscendC::IsSameType<OutputT, half>::value) ||
                                         AscendC::IsSameType<FmapT, hifloat8_t>::value ||
                                         AscendC::IsSameType<FmapT, fp8_e4m3fn_t>::value;
    constexpr static bool c04Flag = false;
    constexpr static bool c04NDFlag = false;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    constexpr static bool weightUbTrans = false;
    constexpr static bool weight5HDFlag = ConvParam::weightUbTrans == static_cast<int8_t>(ConvWeightUbTrans::OPEN) &&
                                          formatWeight == ConvFormat::NCDHW;
#else
    constexpr static bool weightUbTrans = false;
    constexpr static bool weight5HDFlag = false;
#endif
    constexpr static bool isDmaFlag = false;
    constexpr static bool isInnerBatchFlag = false;
    constexpr static bool groupOptFlag = ConvParam::groupType == static_cast<int8_t>(ConvGroupType::OPT_GROUP_CONV);
    constexpr static bool groupOptNDFlag = ConvParam::groupType == static_cast<int8_t>(ConvGroupType::OPT_GROUP_CONV) &&
                                           formatWeight != ConvFormat::FRACTAL_Z;
    constexpr static bool groupOptNZFlag = false;
    constexpr static bool isConv3D = true;
    constexpr static bool groupOptPreloadFlag = false;
    constexpr static int8_t convToL1Mode = static_cast<int8_t>(ConvToL1::CLOSE);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    constexpr static bool preAllocateFlag = !(ConvParam::groupType ==
                                              static_cast<int8_t>(ConvGroupType::OPT_GROUP_CONV));
#else
    constexpr static bool preAllocateFlag = false;
#endif

    constexpr static uint8_t sizeOfFmap = sizeof(FmapT);
    constexpr static uint8_t sizeOfWeight = sizeof(WeightT);
    constexpr static uint8_t sizeOfBias = sizeof(BiasT);
    constexpr static uint8_t sizeOfScale = sizeof(ScaleT);
    constexpr static uint8_t sizeOfL0c = sizeof(L0cT);
    constexpr static uint8_t sizeOfOutput = sizeof(OutputT);
    constexpr static uint8_t sizeOfReluWeight = sizeof(ReluWeightT);

    constexpr static bool isOneBatch = false;
    constexpr static bool isNoPad = false;
    constexpr static bool isKL1NL0FullLoad = false;
    constexpr static bool isL0BFullLoadable = false;
    constexpr static bool isMPreLoad = false;

public:
    ContextType ctx;
    ImplDataType impl;

    __aicore__ inline Conv3dIntf() {}

    __aicore__ inline void Init(const void* __restrict cubeTiling)
    {
        using local = typename Ext::Init;
        if constexpr (CONV_CHECK_FUN(local, Conv3dFunc, this, cubeTiling)) {
            local::call(this, cubeTiling);
        }
    }

    __aicore__ inline void SetFmap(const GlobalTensor<FmapT>& fmap)
    {
        using local = typename Ext::SetFmap;
        if constexpr (CONV_CHECK_FUN(local, ConvFunc, this, fmap)) {
            local::call(this, fmap);
        }
    }

    __aicore__ inline void SetWeight(const GlobalTensor<WeightT>& weight)
    {
        using local = typename Ext::SetWeight;
        if constexpr (CONV_CHECK_FUN(local, ConvFunc, this, weight)) {
            local::call(this, weight);
        }
    }

    __aicore__ inline void SetBias(const GlobalTensor<BiasT>& bias)
    {
        using local = typename Ext::SetBias;
        if constexpr (CONV_CHECK_FUN(local, ConvFunc, this, bias)) {
            local::call(this, bias);
        }
    }

    __aicore__ inline void SetScale(const GlobalTensor<ScaleT>& scale)
    {
        using local = typename Ext::SetScale;
        if constexpr (CONV_CHECK_FUN(local, ConvFunc, this, scale)) {
            local::call(this, scale);
        }
    }

    __aicore__ inline void SetSingleOutputShape(uint64_t singleCo, uint64_t singleDo, uint64_t singleHo,
                                                uint64_t singleWo, uint64_t singleCoreBatch)
    {
        using local = typename Ext::SetSingleOutputShape;
        if constexpr (CONV_CHECK_FUN(local, Conv3dFunc, this, singleCo, singleDo, singleHo, singleWo,
                                     singleCoreBatch)) {
            local::call(this, singleCo, singleDo, singleHo, singleWo, singleCoreBatch);
        }
    }
    __aicore__ inline void SetSingleOutputShape(uint64_t singleCo, uint64_t singleDo, uint64_t singleM,
                                                uint64_t singleCoreBatch)
    {
        using local = typename Ext::SetSingleOutputShape;
        if constexpr (CONV_CHECK_FUN(local, Conv3dFunc, this, singleCo, singleDo, singleM, singleCoreBatch)) {
            local::call(this, singleCo, singleDo, singleM, singleCoreBatch);
        }
    }

    __aicore__ inline void SetOptGroupParams(uint64_t singleGroups, uint64_t singleGroupOpt, uint64_t singleCoOpt)
    {
        using local = typename Ext::SetOptGroupParams;
        if constexpr (CONV_CHECK_FUN(local, ConvFunc, this, singleGroups, singleGroupOpt, singleCoOpt)) {
            local::call(this, singleGroups, singleGroupOpt, singleCoOpt);
        }
    }

    __aicore__ inline void SetFmapStartPosition(int64_t diStartPos, int64_t hiStartPos, int64_t wiStartPos,
                                                int64_t ciStartPos)
    {
        using local = typename Ext::SetFmapStartPosition;
        if constexpr (CONV_CHECK_FUN(local, Conv3dFunc, this, diStartPos, hiStartPos, wiStartPos, ciStartPos)) {
            local::call(this, diStartPos, hiStartPos, wiStartPos, ciStartPos);
        }
    }

    __aicore__ inline void SetFmapStartPosition(int64_t diStartPos, int64_t mStartPos, int64_t ciStartPos)
    {
        using local = typename Ext::SetFmapStartPosition;
        if constexpr (CONV_CHECK_FUN(local, Conv3dFunc, this, diStartPos, mStartPos, ciStartPos)) {
            local::call(this, diStartPos, mStartPos, ciStartPos);
        }
    }

    __aicore__ inline void SetWeightStartPosition(int64_t coStartPos, int64_t ciStartPos = 0)
    {
        using local = typename Ext::SetWeightStartPosition;
        if constexpr (CONV_CHECK_FUN(local, ConvFunc, this, coStartPos, ciStartPos)) {
            local::call(this, coStartPos, ciStartPos);
        }
    }

    __aicore__ inline void SetWeight5HD(const GlobalTensor<WeightT>& weight5HD)
    {
        if constexpr (weight5HDFlag) {
            using local = typename Ext::SetWeight5HD;
            if constexpr (CONV_CHECK_FUN(local, ConvFunc, this, weight5HD)) {
                local::call(this, weight5HD);
            }
        }
    }

    __aicore__ inline void SetIterIndex(uint64_t groupOptIter)
    {
        using local = typename Ext::SetIterIndex;
        if constexpr (CONV_CHECK_FUN(local, ConvFunc, this, groupOptIter)) {
            local::call(this, groupOptIter);
        }
    }

    __aicore__ inline void ConvPreProcess()
    {
        using local = typename Ext::ConvPreProcess;
        if constexpr (CONV_CHECK_FUN(local, ConvFunc, this)) {
            local::call(this);
        }
    }

    __aicore__ inline void ConvPostProcess()
    {
        using local = typename Ext::ConvPostProcess;
        if constexpr (CONV_CHECK_FUN(local, ConvFunc, this)) {
            local::call(this);
        }
    }

    template <bool sync = true>
    __aicore__ inline void IterateAll(const GlobalTensor<OutputT>& output, bool enPartialSum = false)
    {
        using local = typename Ext::IterateAll;
        if constexpr (CONV_CHECK_FUN_TEMPLATE(local, ConvFunc, sync, this, output, enPartialSum)) {
            local::template call<sync>(this, output, enPartialSum);
        }
    }

    __aicore__ inline void End()
    {
        using local = typename Ext::End;
        if constexpr (CONV_CHECK_FUN(local, ConvFunc, this)) {
            local::call(this);
        }
    }

private:
    template <bool sync = true>
    __aicore__ inline bool Iterate(bool enPartialSum = false)
    {
        using local = typename Ext::Iterate;
        if constexpr (CONV_CHECK_FUN_TEMPLATE(local, ConvFunc, sync, this, enPartialSum)) {
            return local::template call<sync>(this, enPartialSum);
        }
        return false;
    }

    template <bool sync = true>
    __aicore__ inline void GetTensorC(const GlobalTensor<OutputT>& output, bool enSequentialWrite = false)
    {
        using local = typename Ext::GetTensorC;
        if constexpr (CONV_CHECK_FUN_TEMPLATE(local, ConvFunc, sync, this, output, enSequentialWrite)) {
            local::template call<sync>(this, output, enSequentialWrite);
        }
    }
};

} // namespace conv3d

#endif // CONV3D_V2_INTF_H
