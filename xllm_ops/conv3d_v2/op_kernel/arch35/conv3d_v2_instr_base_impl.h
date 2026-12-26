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
 * \file conv3d_v2_instr_base_impl.h
 * \brief
 */

#ifndef CONV3D_V2_INSTR_BASE_IMPL_H
#define CONV3D_V2_INSTR_BASE_IMPL_H

#include "conv3d_v2_config.h"
#include "conv3d_v2_util.h"
#include "../../common/arch35/conv_instr_fz_impl.h"
#include "../conv3d_v2_tiling_data.h"

namespace Conv3dFunc {
using namespace AscendC;
using namespace conv;

template <class Intf>
class LoadAL1ToolsBase {
public:
    __aicore__ inline LoadAL1ToolsBase() {}

    __aicore__ inline void SetIntf(Intf* self)
    {
        self_ = self;
        buffAddr.logicPos = static_cast<uint8_t>(QuePosition::A1);
    }

    __aicore__ inline void Al1PadHeadSet2d(uint64_t hiLoadL1, uint64_t wiLoadL1)
    {
        uint32_t padHeadSize = cin1LoadL1PadHead * hiLoadL1 * wiLoadL1;
        if constexpr (Intf::isQuantScene || Intf::isDeQuantFlag) {
            uint16_t paddingValue = (static_cast<uint16_t>(self_->ctx.convTilingData->offsetx)) << BIT_OFFSET_8 |
                                    (static_cast<uint16_t>(self_->ctx.convTilingData->offsetx));
            uint16_t b16PadHeadblockNum = padHeadSize / Intf::k0;
            InitConstValueParams<uint16_t> initConstValueParams(1, b16PadHeadblockNum, 0, paddingValue);
            buffAddr.dataLen = b16PadHeadblockNum * C0_SIZE;
            buffAddr.bufferAddr = self_->ctx.al1.GetPhyAddr();
            al1tmp.SetAddr(buffAddr);
            InitConstValue<uint16_t>(al1tmp, initConstValueParams);
            aL1Pos += padHeadSize;
        } else {
            InitConstValueParams<typename Intf::FmapT> initConstValueParams;
            initConstValueParams.repeatTimes = 1;
            initConstValueParams.blockNum = padHeadSize / Intf::k0;
            InitConstValue<typename Intf::FmapT>(self_->ctx.al1, initConstValueParams);
            aL1Pos += padHeadSize;
        }
    }

    __aicore__ inline void Al1PadTailSet2d(uint64_t hiLoadL1, uint64_t wiLoadL1)
    {
        uint32_t padTailSize = cin1LoadL1PadTail * hiLoadL1 * wiLoadL1;
        if constexpr (Intf::isQuantScene || Intf::isDeQuantFlag) {
            uint16_t paddingValue = (static_cast<uint16_t>(self_->ctx.convTilingData->offsetx)) << BIT_OFFSET_8 |
                                    (static_cast<uint16_t>(self_->ctx.convTilingData->offsetx));
            uint16_t b16PadTailblockNum = padTailSize / Intf::k0;
            InitConstValueParams<uint16_t> initConstValueParams(1, b16PadTailblockNum, 0, paddingValue);
            buffAddr.dataLen = b16PadTailblockNum * C0_SIZE;
            buffAddr.bufferAddr = self_->ctx.al1[aL1Pos].GetPhyAddr();
            al1tmp.SetAddr(buffAddr);
            InitConstValue<uint16_t>(al1tmp, initConstValueParams);
        } else {
            InitConstValueParams<typename Intf::FmapT> initConstValueParams;
            initConstValueParams.repeatTimes = 1;
            initConstValueParams.blockNum = padTailSize / Intf::k0;
            InitConstValue<typename Intf::FmapT>(self_->ctx.al1[aL1Pos], initConstValueParams);
        }
    }

    __aicore__ inline void SetPadData()
    {
        if constexpr (Intf::isQuantScene || Intf::isDeQuantFlag) {
            uint16_t padValue = (static_cast<uint16_t>(self_->ctx.convTilingData->offsetx)) << BIT_OFFSET_8 |
                                (static_cast<uint16_t>(self_->ctx.convTilingData->offsetx));
            InitConstValueParams<uint16_t> params(
                1, static_cast<uint16_t>(self_->ctx.convTilingData->aL1SpaceSize / C0_SIZE), 0, padValue);
            buffAddr.dataLen = self_->ctx.convTilingData->aL1SpaceSize;
            buffAddr.bufferAddr = self_->ctx.al1.GetPhyAddr();
            al1tmp.SetAddr(buffAddr);
            InitConstValue<uint16_t>(al1tmp, params);
        } else {
            InitConstValueParams<typename Intf::FmapT> params(
                1, static_cast<uint16_t>(self_->ctx.convTilingData->aL1SpaceSize / C0_SIZE), 0, 0);
            InitConstValue<typename Intf::FmapT>(self_->ctx.al1, params);
        }
    }

    __aicore__ inline void CalcCiL1Pad()
    {
        dkLoadL1 = IsKAL1Tail() ? self_->ctx.aL1DkTail : self_->ctx.aL1Dk;
        if constexpr (Intf::bigKernelFlag) {
            uint64_t cinChunkDiv = self_->ctx.kAL1Iter / self_->ctx.ddr2L1LoopKh / self_->ctx.ddr2L1LoopKw;
            bool cinTail = (self_->ctx.aL1CinLoadNum != 0) &&
                           ((cinChunkDiv % self_->ctx.aL1CinLoadNum) == (self_->ctx.aL1CinLoadNum - 1));
            cinLoadL1 = cinTail ? self_->ctx.aL1CinTail : self_->ctx.aL1Cin;
        } else {
            cinLoadL1 = IsKAL1Tail() ? self_->ctx.aL1CinTail : self_->ctx.aL1Cin;
        }

        uint64_t kdL1Idx = 0;
        if (self_->ctx.aL1CinLoadNum == 1) {
            cinLoadL1 = self_->ctx.singleCoreCi;
            cinIdx = 0;
            if constexpr (Intf::bigKernelFlag) {
                kdL1Idx = (self_->ctx.kAL1Iter / self_->ctx.ddr2L1LoopKh / self_->ctx.ddr2L1LoopKw) * self_->ctx.aL1Dk;
            } else {
                kdL1Idx = self_->ctx.kAL1Iter * self_->ctx.aL1Dk;
            }
        } else {
            if constexpr (Intf::bigKernelFlag) {
                cinIdx = ((self_->ctx.kAL1Iter / self_->ctx.ddr2L1LoopKh / self_->ctx.ddr2L1LoopKw) %
                          self_->ctx.aL1CinLoadNum) *
                         self_->ctx.aL1Cin;
                kdL1Idx = (self_->ctx.kAL1Iter / self_->ctx.ddr2L1LoopKh / self_->ctx.ddr2L1LoopKw /
                           self_->ctx.aL1CinLoadNum) *
                          self_->ctx.aL1Dk;
            } else {
                cinIdx = (self_->ctx.kAL1Iter % self_->ctx.aL1CinLoadNum) * self_->ctx.aL1Cin;
                kdL1Idx = (self_->ctx.kAL1Iter / self_->ctx.aL1CinLoadNum) * self_->ctx.aL1Dk;
            }
        }

        uint64_t diStartWithPad = self_->ctx.diStartPos + self_->ctx.dOutIter * self_->ctx.convTilingData->strideD +
                                  kdL1Idx * self_->ctx.convTilingData->dilationD;
        diIdx = self_->ctx.diStartPos <= self_->ctx.convTilingData->padHead ?
                    diStartWithPad - self_->ctx.convTilingData->padHead :
                    diStartWithPad - self_->ctx.diStartPos;

        uint64_t diEndWithPad = diStartWithPad + (dkLoadL1 - 1) * self_->ctx.convTilingData->dilationD + 1;

        cin1LoadL1PadHead = 0;
        cin1LoadL1PadTail = 0;

        if (diStartWithPad < self_->ctx.convTilingData->padHead) {
            uint64_t kdTmp = CeilDiv((self_->ctx.convTilingData->padHead - diStartWithPad),
                                     self_->ctx.convTilingData->dilationD);
            kdTmp = kdTmp > dkLoadL1 ? dkLoadL1 : kdTmp;
            diIdx = self_->ctx.convTilingData->dilationD == 1 ? 0 :
                                                                kdTmp * self_->ctx.convTilingData->dilationD -
                                                                    self_->ctx.convTilingData->padHead + diStartWithPad;
            cin1LoadL1PadHead = kdTmp * AlignB(cinLoadL1, Intf::k0);
            dkLoadL1 -= kdTmp;
        }

        if (diEndWithPad > self_->ctx.convTilingData->orgDi + self_->ctx.convTilingData->padHead) {
            uint64_t kdTmp = CeilDiv(
                diEndWithPad - (self_->ctx.convTilingData->orgDi + self_->ctx.convTilingData->padHead),
                self_->ctx.convTilingData->dilationD);
            kdTmp = kdTmp > dkLoadL1 ? dkLoadL1 : kdTmp;
            cin1LoadL1PadTail = kdTmp * AlignB(cinLoadL1, Intf::k0);
            dkLoadL1 -= kdTmp;
        }
    }

    __aicore__ inline bool IsKAL1Tail()
    {
        if constexpr (Intf::bigKernelFlag) {
            return (self_->ctx.kAL1Iter / self_->ctx.ddr2L1LoopKw / self_->ctx.ddr2L1LoopKh) ==
                   self_->ctx.aL1CinLoadNum - 1;
        } else {
            if (self_->ctx.aL1CinLoadNum == 1) {
                return self_->ctx.kAL1Iter == self_->ctx.maxKAL1Iter;
            } else {
                return (self_->ctx.kAL1Iter + 1) % self_->ctx.aL1CinLoadNum == 0;
            }
        }
    }

    __aicore__ inline void SetLoad3dFMatrix(uint64_t padLeftL1, uint64_t padRightL1, uint64_t padTopL1,
                                            uint64_t hiLoadL1, uint64_t wiLoadL1)
    {
        uint8_t padList[PAD_SIZE] = {MAX_PAD_R, MAX_PAD_R, MAX_PAD_R, MAX_PAD_R};
        if (unlikely(allPadFlag)) {
            Load3DSetFMatrixCal(MIN_HI_WI, MIN_HI_WI, padList);
        } else {
            padList[PAD_IDX_L] = padLeftL1;
            padList[PAD_IDX_R] = padRightL1;
            padList[PAD_IDX_T] = padTopL1;
            Load3DSetFMatrixCal(hiLoadL1, wiLoadL1, padList);
        }
        Load3DSetPaddingCal(self_->ctx.convTilingData->offsetx);
    }

public:
    Intf* self_ = nullptr;
    uint64_t dkLoadL1 = 0;
    uint64_t cinLoadL1 = 0;
    uint64_t diIdx = 0;
    uint64_t cinIdx = 0;
    uint64_t cin1LoadL1PadHead = 0;
    uint64_t cin1LoadL1PadTail = 0;
    uint64_t aL1Pos = 0;
    bool allPadFlag = false;
    LocalTensor<uint16_t> al1tmp;
    TBuffAddr buffAddr;
};

template <class Intf>
class LoadBL1Tools {
public:
    __aicore__ inline LoadBL1Tools() {}

    __aicore__ inline void SetParams(Intf* self)
    {
        self_ = self;

        // kd*kh*kw == 1 时权重在 GM 上退化为 [cout, cin] 的 ND 矩阵，BL1 可直接用 Nd2Nz 搬运，无需 Dn2Nz 绕行
        isOneByOneKernelScenario = self_->ctx.convTilingData->kernelHxkernelWxkernelD == 1 &&
                                   !(AscendC::IsSameType<typename Intf::WeightT, hifloat8_t>::value) &&
                                   !(AscendC::IsSameType<typename Intf::WeightT, fp8_e4m3fn_t>::value) &&
                                   self_->ctx.singleCoreCi <= ND2NZ_SRC_DVALUE_MAX;
    }

    __aicore__ inline void LoadBL1()
    {
        if constexpr (Intf::bigKernelFlag) {
            LoadBigKernelToBL1();
        } else {
            LoadBL1Normal();
        }
    }

    __aicore__ inline void LoadBL1Normal()
    {
        uint64_t currentBL1Dk = IsKBL1Tail() ? self_->ctx.bL1DkTail : self_->ctx.bL1Dk;

        uint64_t dkIdx = 0;
        uint64_t cinIdx = 0;
        uint64_t coutIdx = self_->ctx.nBL1Iter * self_->ctx.convTilingData->nBL1;

        currentBL1Cin1 = IsKBL1Tail() ? self_->ctx.bL1CinTail : self_->ctx.bL1Cin;
        if (self_->ctx.bL1CinLoadNum == 1) {
            currentBL1Cin1 = self_->ctx.singleCoreCi;
            dkIdx = self_->ctx.kBL1Iter * self_->ctx.bL1Dk;
        } else {
            cinIdx = (self_->ctx.kBL1Iter % self_->ctx.bL1CinLoadNum) * self_->ctx.bL1Cin;
            dkIdx = (self_->ctx.kBL1Iter / self_->ctx.bL1CinLoadNum) * self_->ctx.bL1Dk;
        }

        uint64_t currentNBL1 = IsNBL1Tail() ? self_->ctx.nBL1Tail : self_->ctx.convTilingData->nBL1;

        if constexpr (Intf::formatWeight == ConvFormat::NDHWC) {
            LoadBL1DataNd2nz(cinIdx, dkIdx, coutIdx, currentNBL1, currentBL1Dk);
        } else if constexpr (Intf::formatWeight == ConvFormat::NCDHW) {
            if (isOneByOneKernelScenario) {
                LoadBL1DataOneByOne(cinIdx, coutIdx, currentNBL1);
            } else {
                LoadBL1DataDn2nz(cinIdx, dkIdx, coutIdx, currentNBL1, currentBL1Dk);
            }
        } else {
            LoadBL1DataDn2nz(cinIdx, dkIdx, coutIdx, currentNBL1, currentBL1Dk);
        }
    }

    __aicore__ inline void LoadBigKernelToBL1()
    {
        uint64_t currentNBL1 = IsNBL1Tail() ? self_->ctx.nBL1Tail : self_->ctx.convTilingData->nBL1;
        currentBL1Cin1 = IsBigKernelCiBL1Tail() ? self_->ctx.bL1CinTail : self_->ctx.bL1Cin;
        uint64_t dkIter = self_->ctx.kBL1Iter / self_->ctx.ddr2L1LoopKw / self_->ctx.ddr2L1LoopKh /
                          self_->ctx.cinBL1LoopTimes;
        uint64_t bL1Pos = 0;
        uint64_t bL1Offset = Intf::k0 * self_->ctx.convTilingData->kwL1 * self_->ctx.convTilingData->nBL1;
        if constexpr (Intf::formatWeight == ConvFormat::NDHWC) {
            LoadBigKernelToBL1NDHWC(currentNBL1, dkIter, bL1Pos, bL1Offset);
        } else {
            LoadBigKernelToBL1Dn2nz(currentNBL1, dkIter, bL1Pos, bL1Offset);
        }
    }

    __aicore__ inline void LoadBL1From5HD(uint64_t kBL1Iter, uint64_t nBL1Iter)
    {
        const Ops::NN::Conv3dV2::Conv3DV2TilingDataV2* td = self_->ctx.convTilingData;
        const uint64_t hw = td->kernelHxkernelW;
        const uint64_t kd = td->kernelD;
        const uint64_t k0 = Intf::k0;
        const uint64_t c1Total = CeilDiv(static_cast<uint64_t>(td->cin), k0);
        const uint64_t totalK = c1Total * kd * hw * k0;

        uint64_t curNBL1;
        if constexpr (Intf::hasNL1IterFlag) {
            curNBL1 = (nBL1Iter == self_->ctx.maxNBL1Iter) ? self_->ctx.nBL1Tail : td->nBL1;
        } else {
            curNBL1 = self_->ctx.nBL1Tail;
        }
        const uint64_t alignTail = (c1Total * kd * hw * k0) % static_cast<uint64_t>(td->kBL1);
        const uint64_t kBL1TailAligned = (alignTail == 0) ? static_cast<uint64_t>(td->kBL1) : alignTail;
        const uint64_t curKBL1 = (kBL1Iter == self_->ctx.maxKBL1Iter) ? kBL1TailAligned :
                                                                        static_cast<uint64_t>(td->kBL1);

        const uint64_t nBase = nBL1Iter * td->nBL1 * totalK + kBL1Iter * td->kBL1;

        Nd2NzParams nd2nzParams;
        nd2nzParams.dValue = curKBL1;
        nd2nzParams.dstNzC0Stride = td->nBL1;
        if (totalK <= ND2NZ_SRC_DVALUE_MAX) {
            nd2nzParams.ndNum = 1;
            nd2nzParams.nValue = curNBL1;
            nd2nzParams.srcNdMatrixStride = 0;
            nd2nzParams.srcDValue = totalK;
            nd2nzParams.dstNzNStride = 1;
            nd2nzParams.dstNzMatrixStride = 0;
        } else {
            // totalK 超 srcDValue 16 位上限：n 行距转移到 srcNdMatrixStride（B=n、N=1），dst 与常规形态一致
            nd2nzParams.ndNum = curNBL1;
            nd2nzParams.srcNdMatrixStride = totalK;
            nd2nzParams.dstNzMatrixStride = k0;
            nd2nzParams.nValue = 1;
            nd2nzParams.srcDValue = curKBL1;
            nd2nzParams.dstNzNStride = 1;
        }
        DataCopy<typename Intf::WeightT>(self_->ctx.bl1, self_->ctx.weight5HDGM[nBase], nd2nzParams);
    }

private:
    __aicore__ inline void LoadBL1DataNd2nz(const uint64_t cinIdx, const uint64_t dkIdx, const uint64_t coutIdx,
                                            const uint64_t currentNBL1, const uint64_t currentBL1Dk)
    {
        Nd2NzParams intriParams;
        SetNd2NzIntriParams(intriParams, currentNBL1);

        uint64_t bL1GmPos = cinIdx + dkIdx * self_->ctx.convTilingData->kernelHxkernelW * self_->ctx.singleCoreCi +
                            coutIdx * self_->ctx.singleCoreCi * self_->ctx.convTilingData->kernelHxkernelWxkernelD;
        uint64_t bL1GmOffset = self_->ctx.convTilingData->kernelHxkernelW * self_->ctx.convTilingData->orgCi;
        uint64_t bL1Offset = AlignB(currentBL1Cin1, Intf::k0) * self_->ctx.convTilingData->kernelHxkernelW *
                             self_->ctx.convTilingData->nBL1;

        for (uint64_t i = 0; i < currentBL1Dk; ++i) {
            DataCopy<typename Intf::WeightT>(self_->ctx.bl1[bL1Offset * i], self_->ctx.bgm[bL1GmPos], intriParams);
            bL1GmPos += bL1GmOffset;
        }
    }

    __aicore__ inline void LoadBL1DataOneByOne(const uint64_t cinIdx, const uint64_t coutIdx,
                                               const uint64_t currentNBL1)
    {
        Nd2NzParams intriParams;
        intriParams.ndNum = 1;
        intriParams.nValue = static_cast<uint16_t>(currentNBL1);
        intriParams.dValue = static_cast<uint32_t>(currentBL1Cin1);
        intriParams.srcNdMatrixStride = 0;
        intriParams.srcDValue = static_cast<uint16_t>(self_->ctx.singleCoreCi);
        intriParams.dstNzC0Stride = static_cast<uint16_t>(self_->ctx.convTilingData->nBL1);
        intriParams.dstNzNStride = 1;
        intriParams.dstNzMatrixStride = 0;
        const uint64_t bL1GmPos = coutIdx * self_->ctx.singleCoreCi + cinIdx;
        DataCopy<typename Intf::WeightT>(self_->ctx.bl1, self_->ctx.bgm[bL1GmPos], intriParams);
    }

    __aicore__ inline void LoadBL1DataDn2nz(const uint64_t cinIdx, const uint64_t dkIdx, const uint64_t coutIdx,
                                            const uint64_t currentNBL1, const uint64_t currentBL1Dk)
    {
        Dn2NzParams intriParams;
        SetDn2NzIntriParams(intriParams, currentNBL1);

        uint64_t bL1GmPos = 0;
        uint64_t bL1GmOffset = 0;
        if constexpr (Intf::formatWeight == ConvFormat::NCDHW) {
            bL1GmPos = dkIdx * self_->ctx.convTilingData->kernelHxkernelW +
                       cinIdx * self_->ctx.convTilingData->kernelHxkernelWxkernelD +
                       coutIdx * self_->ctx.singleCoreCi * self_->ctx.convTilingData->kernelHxkernelWxkernelD;
            bL1GmOffset = self_->ctx.convTilingData->kernelHxkernelW;
        } else {
            bL1GmPos = dkIdx * self_->ctx.convTilingData->kernelHxkernelW * self_->ctx.singleCoreCi *
                           self_->ctx.convTilingData->orgCo +
                       cinIdx * self_->ctx.convTilingData->orgCo + coutIdx;
            bL1GmOffset = self_->ctx.convTilingData->kernelHxkernelW * self_->ctx.singleCoreCi *
                          self_->ctx.convTilingData->orgCo;
        }
        uint64_t bL1Pos = 0;
        uint64_t bL1Offset = AlignB(currentBL1Cin1, Intf::k0) * self_->ctx.convTilingData->kernelHxkernelW *
                             self_->ctx.convTilingData->nBL1;

        for (uint64_t dkIter = 0; dkIter < currentBL1Dk; ++dkIter) {
            DataCopy<typename Intf::WeightT>(self_->ctx.bl1[bL1Pos], self_->ctx.bgm[bL1GmPos], intriParams);
            bL1Pos += bL1Offset;
            bL1GmPos += bL1GmOffset;
        }
    }

    __aicore__ inline void LoadBigKernelToBL1Dn2nz(const uint64_t currentNBL1, const uint64_t dkIter, uint64_t bL1Pos,
                                                   const uint64_t bL1Offset)
    {
        Dn2NzParams intriParams;
        SetDn2NzIntriParamsBigKernel(intriParams, currentNBL1);

        uint64_t bL1GmPos = 0;
        uint64_t bL1GmOffset = 0;
        if constexpr (Intf::formatWeight == ConvFormat::NCDHW) {
            bL1GmPos = self_->ctx.nBL1Iter * self_->ctx.convTilingData->nBL1 * self_->ctx.singleCoreCi *
                           self_->ctx.convTilingData->kernelHxkernelWxkernelD +
                       self_->ctx.cinBL1Iter * self_->ctx.bL1Cin * self_->ctx.convTilingData->kernelHxkernelWxkernelD +
                       dkIter * self_->ctx.bL1Dk * self_->ctx.convTilingData->kernelHxkernelW +
                       self_->ctx.khBL1Iter * self_->ctx.convTilingData->khL1 * self_->ctx.convTilingData->kernelW +
                       self_->ctx.kwBL1Iter * self_->ctx.convTilingData->kwL1;
            bL1GmOffset = self_->ctx.convTilingData->kernelW;
        } else {
            bL1GmPos = dkIter * self_->ctx.bL1Dk * self_->ctx.convTilingData->kernelHxkernelW *
                           self_->ctx.singleCoreCi * self_->ctx.convTilingData->orgCo +
                       self_->ctx.khBL1Iter * self_->ctx.convTilingData->khL1 * self_->ctx.convTilingData->kernelW *
                           self_->ctx.singleCoreCi * self_->ctx.convTilingData->orgCo +
                       self_->ctx.kwBL1Iter * self_->ctx.convTilingData->kwL1 * self_->ctx.singleCoreCi *
                           self_->ctx.convTilingData->orgCo +
                       self_->ctx.cinBL1Iter * self_->ctx.bL1Cin * self_->ctx.convTilingData->orgCo +
                       self_->ctx.nBL1Iter * self_->ctx.convTilingData->nBL1;
            bL1GmOffset = self_->ctx.convTilingData->kernelW * self_->ctx.singleCoreCi *
                          self_->ctx.convTilingData->orgCo;
        }

        for (uint64_t hkIter = 0; hkIter < self_->ctx.convTilingData->khL1; ++hkIter) {
            DataCopy<typename Intf::WeightT>(self_->ctx.bl1[bL1Pos], self_->ctx.bgm[bL1GmPos], intriParams);
            bL1Pos += bL1Offset;
            bL1GmPos += bL1GmOffset;
        }
    }

    __aicore__ inline void LoadBigKernelToBL1NDHWC(const uint64_t currentNBL1, const uint64_t dkIter, uint64_t bL1Pos,
                                                   const uint64_t bL1Offset)
    {
        Nd2NzParams intriParams;
        SetNd2NzIntriParamsBigKernel(intriParams, currentNBL1);

        uint64_t bL1GmPos = dkIter * self_->ctx.bL1Dk * self_->ctx.convTilingData->kernelHxkernelW *
                                self_->ctx.singleCoreCi +
                            self_->ctx.cinBL1Iter * self_->ctx.bL1Cin +
                            self_->ctx.khBL1Iter * self_->ctx.convTilingData->khL1 *
                                self_->ctx.convTilingData->kernelW * self_->ctx.singleCoreCi +
                            self_->ctx.kwBL1Iter * self_->ctx.convTilingData->kwL1 * self_->ctx.singleCoreCi +
                            self_->ctx.nBL1Iter * self_->ctx.convTilingData->nBL1;
        uint64_t bL1GmOffset = self_->ctx.convTilingData->kernelW * self_->ctx.singleCoreCi;

        for (uint64_t hkIter = 0; hkIter < self_->ctx.convTilingData->khL1; ++hkIter) {
            DataCopy<typename Intf::WeightT>(self_->ctx.bl1[bL1Pos], self_->ctx.bgm[bL1GmPos], intriParams);
            bL1Pos += bL1Offset;
            bL1GmPos += bL1GmOffset;
        }
    }

    __aicore__ inline void SetDn2NzIntriParams(Dn2NzParams& intriParams, const uint64_t currentNBL1)
    {
        intriParams.dValue = currentBL1Cin1;
        intriParams.dstNzC0Stride = self_->ctx.convTilingData->nBL1 * self_->ctx.convTilingData->kernelHxkernelW;
        if constexpr (Intf::formatWeight == ConvFormat::NCDHW) {
            intriParams.srcDValue = self_->ctx.convTilingData->kernelHxkernelWxkernelD;
            intriParams.dnNum = currentNBL1;
            intriParams.nValue = self_->ctx.convTilingData->kernelHxkernelW;
            intriParams.srcDnMatrixStride = self_->ctx.singleCoreCi *
                                            self_->ctx.convTilingData->kernelHxkernelWxkernelD;
            intriParams.dstNzNStride = self_->ctx.convTilingData->nBL1;
            intriParams.dstNzMatrixStride = C0_SIZE / Intf::sizeOfWeight;
        } else {
            intriParams.dnNum = self_->ctx.convTilingData->kernelHxkernelW;
            intriParams.nValue = currentNBL1;
            intriParams.srcDnMatrixStride = self_->ctx.singleCoreCi * self_->ctx.convTilingData->orgCo;
            intriParams.srcDValue = self_->ctx.convTilingData->orgCo;
            intriParams.dstNzNStride = 1;
            intriParams.dstNzMatrixStride = self_->ctx.convTilingData->nBL1 * C0_SIZE / Intf::sizeOfWeight;
        }
    }

    __aicore__ inline void SetDn2NzIntriParamsBigKernel(Dn2NzParams& intriParams, const uint64_t currentNBL1)
    {
        intriParams.dValue = currentBL1Cin1;
        intriParams.dstNzC0Stride = self_->ctx.convTilingData->nBL1 * self_->ctx.convTilingData->khL1 *
                                    self_->ctx.convTilingData->kwL1;
        if constexpr (Intf::formatWeight == ConvFormat::NCDHW) {
            intriParams.srcDValue = self_->ctx.convTilingData->kernelHxkernelWxkernelD;
            intriParams.dnNum = currentNBL1;
            intriParams.nValue = self_->ctx.convTilingData->kwL1;
            intriParams.srcDnMatrixStride = self_->ctx.singleCoreCi *
                                            self_->ctx.convTilingData->kernelHxkernelWxkernelD;
            intriParams.dstNzNStride = self_->ctx.convTilingData->nBL1;
            intriParams.dstNzMatrixStride = C0_SIZE / Intf::sizeOfWeight;
        } else {
            intriParams.dnNum = self_->ctx.convTilingData->kwL1;
            intriParams.nValue = currentNBL1;
            intriParams.srcDnMatrixStride = self_->ctx.singleCoreCi * self_->ctx.convTilingData->orgCo;
            intriParams.srcDValue = self_->ctx.convTilingData->orgCo;
            intriParams.dstNzNStride = 1;
            intriParams.dstNzMatrixStride = self_->ctx.convTilingData->nBL1 * C0_SIZE / Intf::sizeOfWeight;
        }
    }

    __aicore__ inline void SetNd2NzIntriParams(Nd2NzParams& intriParams, const uint64_t currentNBL1)
    {
        intriParams.ndNum = self_->ctx.convTilingData->kernelHxkernelW;
        intriParams.nValue = currentNBL1;
        intriParams.dValue = currentBL1Cin1;
        intriParams.srcNdMatrixStride = self_->ctx.singleCoreCi;
        intriParams.srcDValue = self_->ctx.convTilingData->kernelHxkernelWxkernelD * self_->ctx.singleCoreCi;
        intriParams.dstNzC0Stride = self_->ctx.convTilingData->kernelHxkernelW * self_->ctx.convTilingData->nBL1;
        intriParams.dstNzNStride = 1;
        intriParams.dstNzMatrixStride = self_->ctx.convTilingData->nBL1 * Intf::k0;
    }

    __aicore__ inline void SetNd2NzIntriParamsBigKernel(Nd2NzParams& intriParams, const uint64_t currentNBL1)
    {
        intriParams.ndNum = self_->ctx.convTilingData->kwL1;
        intriParams.nValue = currentNBL1;
        intriParams.dValue = currentBL1Cin1;
        intriParams.srcNdMatrixStride = self_->ctx.singleCoreCi;
        intriParams.srcDValue = self_->ctx.convTilingData->kernelHxkernelWxkernelD * self_->ctx.singleCoreCi;
        intriParams.dstNzC0Stride = self_->ctx.convTilingData->nBL1 * self_->ctx.convTilingData->khL1 *
                                    self_->ctx.convTilingData->kwL1;
        intriParams.dstNzNStride = 1;
        intriParams.dstNzMatrixStride = self_->ctx.convTilingData->nBL1 * Intf::k0;
    }

    __aicore__ inline bool IsNBL1Tail() { return self_->ctx.nBL1Iter == self_->ctx.maxNBL1Iter; }

    __aicore__ inline bool IsKBL1Tail()
    {
        if (self_->ctx.bL1CinLoadNum == 1) {
            return self_->ctx.kBL1Iter == self_->ctx.maxKBL1Iter;
        } else {
            return (self_->ctx.kBL1Iter + 1) % self_->ctx.bL1CinLoadNum == 0;
        }
    }
    __aicore__ inline bool IsBigKernelCiBL1Tail()
    {
        return (self_->ctx.kBL1Iter / self_->ctx.ddr2L1LoopKw / self_->ctx.ddr2L1LoopKh + 1) %
                   self_->ctx.cinBL1LoopTimes ==
               0;
    }

private:
    Intf* self_ = nullptr;
    uint64_t currentBL1Cin1 = 0;
    bool isOneByOneKernelScenario = false;
};

}; // namespace Conv3dFunc

#endif // CONV3D_V2_INSTR_BASE_IMPL_H
