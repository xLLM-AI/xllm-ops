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
 * \file conv3d_mte1_sub_api.h
 * \brief
 */

#ifndef CONV3D_MTE1_SUB_API_H
#define CONV3D_MTE1_SUB_API_H

#include "conv3d_mte2_sub_api.h"

using namespace AscendC;
using namespace conv;
using namespace conv3d;

namespace Conv3dFunc {

static constexpr IsResetLoad3dConfig CONV3D_LOAD3DV2_DEFAULT_CONFIG = {false, false};
template <class Intf>
class LoadAL0Tools {
public:
    __aicore__ inline LoadAL0Tools() {}

    __aicore__ inline uint64_t GetCurrentML0() const { return currentML0_; }
    __aicore__ inline uint64_t GetMStartPt() const { return mStartPt_; }

    __aicore__ inline void SetParams(Intf* self, LoadAL1Tools<Intf>* aL1Tools)
    {
        self_ = self;
        aL1Tools_ = aL1Tools;
    }

    // M-mode Load3D accepts the real tail; aligning it can cross the L0A tile boundary.
    __aicore__ inline void SetM(uint64_t m)
    {
        currentML0_ = m;
        // mStartPos/mAL0Iter/mAL1Iter are fixed for the whole K loop; compute once per tile.
        if (self_->ctx.orgWo != 0) {
            mStartPt_ = self_->ctx.mL0IsDivisibleByWo ?
                            self_->ctx.mAL0Iter * self_->ctx.conv3dTiling->mL0 +
                                self_->ctx.mStartPos % self_->ctx.orgWo :
                            self_->ctx.mAL0Iter * self_->ctx.conv3dTiling->mL0 +
                                (self_->ctx.mStartPos + self_->ctx.mAL1Iter * self_->ctx.conv3dTiling->mAL1) %
                                    self_->ctx.orgWo;
        } else {
            mStartPt_ = 0;
        }
    }

    __aicore__ inline void LoadAL0()
    {
        currentKL0_ = self_->ctx.kIter == self_->ctx.maxKL0Iter ? self_->ctx.kL0Tail : self_->ctx.singleCoreKL0;
        // get if set 2d flag from L1load tools
        if (aL1Tools_->GetSet2dFlag()) {
            SetAl02d();
            return;
        }

        // img2col fmap param info, which set in each ddr->L1
        LoadData3DParamsV2<typename Intf::FmapT>& loadData3Dv2Params = aL1Tools_->GetLoadData3DParams();
        SetLoadData3DParamsV2(loadData3Dv2Params);

        LoadData<typename Intf::FmapT, CONV3D_LOAD3DV2_DEFAULT_CONFIG>(self_->ctx.al0, self_->ctx.al1,
                                                                       loadData3Dv2Params);
    };

    __aicore__ inline void SetAl02d()
    {
        // InitConstValue clears in 512B fractal units. M-mode Load3D receives the real tail m
        // (see SetM), so align M up to a full M0 fractal before computing the clear size.
        // Otherwise the tail M0 fractal keeps stale L0A data and leaks into MAD.
        uint64_t alignedML0 = AlignB(currentML0_, BLOCK_L0_M);
        // only support bf16 now, set pad value to be 0
        if constexpr (Intf::quantType == static_cast<int8_t>(QuantType::PER_CHANNEL_NO_OFFSET)) {
            LocalTensor<int16_t> clearLocal = self_->ctx.al0.template ReinterpretCast<int16_t>();
            al0Set2dSpacesize_ = alignedML0 * currentKL0_ * self_->ctx.sizeOfFmap / BLOCK_SIZE;
            InitConstValueParams<int16_t> initConstValueParams(1, (uint16_t)al0Set2dSpacesize_, 0, 0);
            InitConstValue<int16_t>(clearLocal, initConstValueParams);
        } else {
            al0Set2dSpacesize_ = alignedML0 * currentKL0_ * self_->ctx.sizeOfFmap / BLOCK_SIZE;
            InitConstValueParams<typename Intf::FmapT> initConstValueParams(1, (uint16_t)al0Set2dSpacesize_, 0, 0);
            InitConstValue<typename Intf::FmapT>(self_->ctx.al0, initConstValueParams);
        }
    }

private:
    __aicore__ inline void SetLoadData3DParamsV2(LoadData3DParamsV2<typename Intf::FmapT>& loadData3Dv2Params)
    {
        // params about k dicision
        loadData3Dv2Params.kExtension = currentKL0_;
        loadData3Dv2Params.kStartPt = self_->ctx.kAL0Iter * self_->ctx.singleCoreKL0;
        // params about m dicision
        loadData3Dv2Params.mExtension = currentML0_;
        loadData3Dv2Params.mStartPt = mStartPt_;
        ASC_OP_LOGD(
            "[LoadAL0] loadData3Dv2Params.channelSize %d, loadData3Dv2Params.kExtension %d, "
            "loadData3Dv2Params.kStartPt %d, loadData3Dv2Params.mExtension %d, loadData3Dv2Params.mStartPt %d.\n",
            loadData3Dv2Params.channelSize, loadData3Dv2Params.kExtension, loadData3Dv2Params.kStartPt,
            loadData3Dv2Params.mExtension, loadData3Dv2Params.mStartPt);
    }

private:
    Intf* self_ = nullptr;
    LoadAL1Tools<Intf>* aL1Tools_;
    uint64_t currentML0_ = 0;
    uint64_t currentKL0_ = 0;
    uint64_t al0Set2dSpacesize_ = 0;
    uint64_t mStartPt_ = 0;
};

template <class Intf>
class LoadBL0Tools {
public:
    __aicore__ inline LoadBL0Tools() {}

    __aicore__ inline void SetParams(Intf* self)
    {
        self_ = self;
        k0_ = ONE_BLK_SIZE / self_->ctx.sizeOfWeight;
    }

    __aicore__ inline void SetN(uint64_t n)
    {
        currentNL0_ = n;
        numNL0Block_ = currentNL0_ / BLOCK_L0_N;
    }

    __aicore__ inline uint64_t GetNumNL0Block() const { return numNL0Block_; }
    __aicore__ inline uint64_t GetK0() const { return k0_; }
    __aicore__ inline uint64_t GetCurrentNL0() const { return currentNL0_; }

    __aicore__ inline void LoadBL0()
    {
        if constexpr (Intf::bl1bypass) {
            tilingNBSrc_ = self_->ctx.orgCoAlignN0;
        } else {
            tilingNBSrc_ = self_->ctx.nBL1Iter == self_->ctx.maxNBL1Iter ? self_->ctx.nBL1TailAlign :
                                                                           self_->ctx.conv3dTiling->nBL1;
        }
        uint64_t currentKL0 = self_->ctx.kIter == self_->ctx.maxKL0Iter ? self_->ctx.kL0Tail : self_->ctx.singleCoreKL0;
        // set LoadData2DParamsV2
        LoadData2DParams loadData2dParams;
        load2dSrcOffset = self_->ctx.kBL0Iter * self_->ctx.singleCoreKL0 * tilingNBSrc_ +
                          self_->ctx.nBL0Iter * self_->ctx.conv3dTiling->nL0xk0;
        ASC_OP_LOGD("[LoadBL0] currentKL0: %u\n", currentKL0);
        if constexpr (!Intf::bl1bypass) {
            if (self_->ctx.conv3dTiling->nBL1 == self_->ctx.conv3dTiling->nL0) {
                SetLoadData2DParams(loadData2dParams, numNL0Block_ * (currentKL0 / k0_));
                LoadData<typename Intf::WeightT>(self_->ctx.bl0, self_->ctx.bl1[load2dSrcOffset], loadData2dParams);
            } else {
                SetLoadData2DParams(loadData2dParams, numNL0Block_);
                uint64_t tmp1 = currentNL0_ * k0_;
                uint64_t tmp2 = tilingNBSrc_ * k0_;
                for (uint32_t copy_part = 0; copy_part < currentKL0 / k0_; ++copy_part) {
                    LoadData<typename Intf::WeightT>(self_->ctx.bl0[copy_part * tmp1],
                                                     self_->ctx.bl1[load2dSrcOffset + copy_part * tmp2],
                                                     loadData2dParams);
                }
            }
        } else {
            if (self_->ctx.conv3dTiling->nL0 >= self_->ctx.orgCo) {
                SetLoadData2DParams(loadData2dParams, numNL0Block_ * (currentKL0 / k0_));
                LoadData<typename Intf::WeightT>(self_->ctx.bl0, self_->ctx.bgm[load2dSrcOffset], loadData2dParams);
            } else {
                SetLoadData2DParams(loadData2dParams, numNL0Block_);
                uint64_t tmp1 = currentNL0_ * k0_;
                uint64_t tmp2 = tilingNBSrc_ * k0_;
                for (uint32_t copy_part = 0; copy_part < currentKL0 / k0_; ++copy_part) {
                    LoadData<typename Intf::WeightT>(self_->ctx.bl0[copy_part * tmp1],
                                                     self_->ctx.bgm[load2dSrcOffset + copy_part * tmp2],
                                                     loadData2dParams);
                }
            }
        }
    }

private:
    __aicore__ inline void SetLoadData2DParams(LoadData2DParams& loadData2dParams, const uint64_t& repeatTimes)
    {
        loadData2dParams.repeatTimes = repeatTimes;
        loadData2dParams.srcStride = 1;
        ASC_OP_LOGD("[LoadBL0] loadData2dParams.repeatTimes %d.\n", loadData2dParams.repeatTimes);
    }

private:
    Intf* self_ = nullptr;
    uint64_t tilingNBSrc_ = 0;
    uint64_t k0_ = 16;
    uint64_t currentNL0_ = 0;
    uint64_t numNL0Block_ = 0;
    uint64_t ratioOfNToN0_ = 0;
    uint64_t load2dSrcOffset = 0;
};

// Fast-path helpers for the register-localized K loop (ALL_OPEN, non-bypass, M-mode, NO_QUANT).
// All tile invariants are passed by value so the hot loop does not reload ctx fields every iteration.
template <class Intf>
__aicore__ inline void FastLoadAL0(const LocalTensor<typename Intf::FmapT>& al0,
                                   const LocalTensor<typename Intf::FmapT>& al1,
                                   LoadData3DParamsV2<typename Intf::FmapT>& loadData3Dv2Params, uint64_t kL0,
                                   uint64_t kStartPt, uint64_t mExtension, uint64_t mStartPt, bool fullPad)
{
    if (fullPad) [[unlikely]] {
        uint64_t alignedML0 = AlignB(mExtension, BLOCK_L0_M);
        uint64_t spacesize = alignedML0 * kL0 * sizeof(typename Intf::FmapT) / BLOCK_SIZE;
        if constexpr (Intf::quantType == static_cast<int8_t>(QuantType::PER_CHANNEL_NO_OFFSET)) {
            LocalTensor<int16_t> clearLocal = al0.template ReinterpretCast<int16_t>();
            InitConstValueParams<int16_t> initConstValueParams(1, (uint16_t)spacesize, 0, 0);
            InitConstValue<int16_t>(clearLocal, initConstValueParams);
        } else {
            InitConstValueParams<typename Intf::FmapT> initConstValueParams(1, (uint16_t)spacesize, 0, 0);
            InitConstValue<typename Intf::FmapT>(al0, initConstValueParams);
        }
        return;
    }
    loadData3Dv2Params.kExtension = kL0;
    loadData3Dv2Params.kStartPt = kStartPt;
    loadData3Dv2Params.mExtension = mExtension;
    loadData3Dv2Params.mStartPt = mStartPt;
    LoadData<typename Intf::FmapT, CONV3D_LOAD3DV2_DEFAULT_CONFIG>(al0, al1, loadData3Dv2Params);
}

template <class Intf>
__aicore__ inline void FastLoadBL0(const LocalTensor<typename Intf::WeightT>& bl0,
                                   const LocalTensor<typename Intf::WeightT>& bl1, LoadData2DParams& loadData2dParams,
                                   uint64_t kL0, uint64_t offset, uint64_t numNL0Block, uint64_t currentNL0,
                                   uint64_t tilingNBSrc, uint64_t k0, bool nBL1EqNL0)
{
    if (nBL1EqNL0) {
        loadData2dParams.repeatTimes = numNL0Block * (kL0 / k0);
        LoadData<typename Intf::WeightT>(bl0, bl1[offset], loadData2dParams);
    } else {
        loadData2dParams.repeatTimes = numNL0Block;
        const uint64_t tmp1 = currentNL0 * k0;
        const uint64_t tmp2 = tilingNBSrc * k0;
        const uint32_t copies = static_cast<uint32_t>(kL0 / k0);
        for (uint32_t copy_part = 0; copy_part < copies; ++copy_part) {
            LoadData<typename Intf::WeightT>(bl0[copy_part * tmp1], bl1[offset + copy_part * tmp2],
                                             loadData2dParams);
        }
    }
}

}; // namespace Conv3dFunc

#endif // __CcONV3D_MTE1_SUB_API_H__
