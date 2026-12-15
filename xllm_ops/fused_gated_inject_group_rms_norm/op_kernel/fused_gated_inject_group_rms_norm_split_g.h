/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_GATED_INJECT_GROUP_RMS_NORM_SPLIT_G_H
#define FUSED_GATED_INJECT_GROUP_RMS_NORM_SPLIT_G_H

#include <type_traits>
#include "fused_gated_inject_group_rms_norm_common.h"

namespace FusedGatedInjectGroupRmsNormKernel {

template <typename T>
class KernelSplitGTwoPass : public KernelBase<T> {
public:
    using Base = KernelBase<T>;
    using Base::IS_FLOAT;
    static constexpr uint32_t ELEM_ALIGN = IS_FLOAT ? 8U : 16U;

    __aicore__ inline KernelSplitGTwoPass() = default;

    __aicore__ inline void Init(GM_ADDR residual, GM_ADDR output, GM_ADDR gate, GM_ADDR weight,
        GM_ADDR normed, GM_ADDR residualOut, const FusedGatedInjectGroupRmsNormTilingData& tiling,
        AscendC::TPipe* pipe)
    {
        this->InitCommon(residual, output, gate, weight, normed, residualOut, tiling, pipe);
        const uint32_t rawBytes = this->tiling_.tileG * static_cast<uint32_t>(sizeof(T));
        const uint32_t fp32Bytes = this->tiling_.tileG * static_cast<uint32_t>(sizeof(float));
        this->InitCommonSmallBufs(fp32Bytes);
        this->pipe_->InitBuffer(outFp32Buf_, fp32Bytes);
        this->pipe_->InitBuffer(inResBuf_, rawBytes);
        this->pipe_->InitBuffer(inOutBuf_, rawBytes);
        this->pipe_->InitBuffer(inWeightBuf_, rawBytes);
        this->pipe_->InitBuffer(outChunkBuf_, rawBytes);
    }

    __aicore__ inline void Process()
    {
        const uint32_t nStreams = this->tiling_.numStreams;
        if (this->taskCount_ == 0U || this->tiling_.numTokens == 0U ||
            nStreams == 0U || this->tiling_.tileG == 0U) {
            return;
        }
        for (uint32_t i = 0U; i < this->taskCount_; ++i) {
            const uint64_t row = static_cast<uint64_t>(this->taskStart_ + i);
            const uint64_t tokenIdx = row / nStreams;
            const uint32_t streamIdx = static_cast<uint32_t>(row % nStreams);
            ProcessRowTwoPass(tokenIdx, streamIdx, row);
        }
    }

private:
    __aicore__ inline float RunPassOneChunk(uint64_t resOff, uint64_t outOff,
        uint32_t curLen, uint32_t alignedLen, uint32_t chunkAligned, float alpha)
    {
        auto inRes = inResBuf_.Get<T>();
        auto inOut = inOutBuf_.Get<T>();
        auto outChunk = outChunkBuf_.Get<T>();
        auto combFp32 = this->combFp32Buf_.template Get<float>();
        auto outFp32 = outFp32Buf_.Get<float>();
        auto tmpFp32 = this->tmpFp32Buf_.template Get<float>();
        auto reduceWork = this->reduceWorkBuf_.template Get<float>();
        auto scalarOut = this->reduceAuxBuf_.template Get<float>()[2U * FP32_BLK_ELEMS];

        CopyGmToUb(inRes, this->resGm_[resOff], curLen, alignedLen, chunkAligned);
        CopyGmToUb(inOut, this->outGm_[outOff], curLen, alignedLen, chunkAligned);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        CastToFp32<T>(combFp32, inRes, alignedLen);
        CastToFp32<T>(outFp32, inOut, alignedLen);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Axpy(combFp32, outFp32, alpha, alignedLen);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(tmpFp32, combFp32, combFp32, curLen);
        AscendC::PipeBarrier<PIPE_V>();
        ReduceSumFp32(scalarOut, reduceWork, tmpFp32, curLen);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        CastFromFp32<T>(outChunk, combFp32, alignedLen);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        CopyUbToGm(this->resOutGm_[resOff], outChunk, curLen, alignedLen, chunkAligned);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        const float partialSum = scalarOut.GetValue(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::PipeBarrier<PIPE_V>();
        return partialSum;
    }

    __aicore__ inline void RunPassTwoChunk(uint64_t resOff, uint64_t outOff, uint64_t weightOff,
        uint32_t curLen, uint32_t alignedLen, uint32_t chunkAligned, float alpha,
        const AscendC::LocalTensor<float>& brcbBuf)
    {
        auto inRes = inResBuf_.Get<T>();
        auto inOut = inOutBuf_.Get<T>();
        auto inWeight = inWeightBuf_.Get<T>();
        auto outChunk = outChunkBuf_.Get<T>();
        auto combFp32 = this->combFp32Buf_.template Get<float>();
        auto outFp32 = outFp32Buf_.Get<float>();
        auto tmpFp32 = this->tmpFp32Buf_.template Get<float>();

        CopyGmToUb(inRes, this->resGm_[resOff], curLen, alignedLen, chunkAligned);
        CopyGmToUb(inOut, this->outGm_[outOff], curLen, alignedLen, chunkAligned);
        CopyGmToUb(inWeight, this->weightGm_[weightOff], curLen, alignedLen, chunkAligned);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        CastToFp32<T>(combFp32, inRes, alignedLen);
        CastToFp32<T>(outFp32, inOut, alignedLen);
        CastToFp32<T>(tmpFp32, inWeight, alignedLen);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::PipeBarrier<PIPE_V>();
        if (this->tiling_.addGammaOffset != 0U) {
            AscendC::Adds(tmpFp32, tmpFp32, 1.0f, static_cast<int32_t>(alignedLen));
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Axpy(combFp32, outFp32, alpha, alignedLen);
        AscendC::PipeBarrier<PIPE_V>();
        MulBroadcastBlock(combFp32, combFp32, brcbBuf, alignedLen);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(combFp32, combFp32, tmpFp32, alignedLen);
        AscendC::PipeBarrier<PIPE_V>();
        CastFromFp32<T>(outChunk, combFp32, alignedLen);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        CopyUbToGm(this->normedGm_[resOff], outChunk, curLen, alignedLen, chunkAligned);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ProcessRowTwoPass(uint64_t tokenIdx, uint32_t streamIdx, uint64_t globalRowIdx)
    {
        auto gateFp32 = this->gateFp32Buf_.template Get<float>();
        if constexpr (IS_FLOAT) {
            LoadGateSlice<T>(gateFp32, gateFp32, this->gateGm_, globalRowIdx, 1U);
        } else {
            LoadGateSlice<T>(gateFp32, this->gateRawBuf_.template Get<T>(), this->gateGm_, globalRowIdx, 1U);
        }
        const float alpha = gateFp32.GetValue(0);
        const uint32_t g = this->tiling_.groupSize;
        const uint32_t tileG = this->tiling_.tileG;
        const uint64_t resBase = globalRowIdx * g;
        const uint64_t outBase = tokenIdx * g;
        const uint64_t weightBase = static_cast<uint64_t>(streamIdx) * g;

        float totalSumSq = 0.0f;
        for (uint32_t off = 0U; off < g; off += tileG) {
            const uint32_t curLen = (g - off < tileG) ? (g - off) : tileG;
            const uint32_t alignedLen = ((curLen + ELEM_ALIGN - 1U) / ELEM_ALIGN) * ELEM_ALIGN;
            const uint32_t chunkAligned = ((curLen * static_cast<uint32_t>(sizeof(T))) % BLK_BYTES == 0U &&
                this->tiling_.isAligned != 0U) ? 1U : 0U;
            totalSumSq += RunPassOneChunk(resBase + off, outBase + off, curLen, alignedLen, chunkAligned, alpha);
        }
        auto reduceAux = this->reduceAuxBuf_.template Get<float>();
        auto brcbBuf = this->reduceWorkBuf_.template Get<float>();
        auto scalarOut = reduceAux[2U * FP32_BLK_ELEMS];
        AscendC::Duplicate(scalarOut, totalSumSq, 1);
        AscendC::PipeBarrier<PIPE_V>();
        ComputeInvRmsBroadcast<true>(brcbBuf, scalarOut, reduceAux[3U * FP32_BLK_ELEMS],
            this->tiling_.invGroupSize, this->tiling_.epsilon);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t off = 0U; off < g; off += tileG) {
            const uint32_t curLen = (g - off < tileG) ? (g - off) : tileG;
            const uint32_t alignedLen = ((curLen + ELEM_ALIGN - 1U) / ELEM_ALIGN) * ELEM_ALIGN;
            const uint32_t chunkAligned = ((curLen * static_cast<uint32_t>(sizeof(T))) % BLK_BYTES == 0U &&
                this->tiling_.isAligned != 0U) ? 1U : 0U;
            RunPassTwoChunk(resBase + off, outBase + off, weightBase + off,
                curLen, alignedLen, chunkAligned, alpha, brcbBuf);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID4);
    }

    AscendC::TBuf<AscendC::TPosition::VECCALC> outFp32Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inResBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inOutBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inWeightBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outChunkBuf_;
};

} // namespace FusedGatedInjectGroupRmsNormKernel

#endif // FUSED_GATED_INJECT_GROUP_RMS_NORM_SPLIT_G_H
