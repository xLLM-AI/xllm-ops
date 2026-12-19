/**
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_gated_inject_group_rms_norm_pair.h
 * \brief PAIR 模式 kernel（modeKey=1，tiling key 11/21/31）：小 T（T < AIV 核数）时把 T*H 个 (t,h) 对
 *        均匀铺到全部 AIV 核；每对独立完成，无跨核通信。output 行按 token 在 L2 内被 H 对复用。
 */
#ifndef FUSED_GATED_INJECT_GROUP_RMS_NORM_PAIR_H_
#define FUSED_GATED_INJECT_GROUP_RMS_NORM_PAIR_H_

#include "fused_gated_inject_group_rms_norm_base.h"

namespace FusedGatedInjectGroupRmsNormKernel {

template <typename T>
class KernelFusedGatedInjectGroupRmsNormPair {
public:
    __aicore__ inline KernelFusedGatedInjectGroupRmsNormPair(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR residual, GM_ADDR output, GM_ADDR gate, GM_ADDR weight,
                                GM_ADDR normed, GM_ADDR residualOut, GM_ADDR workspace,
                                const FusedGatedInjectGroupRmsNormTilingData* tiling)
    {
        (void)workspace;
        ASSERT(GetBlockNum() != 0 && "Block dim can not be zero!");
        numTokens = tiling->num_tokens;
        numStreams = tiling->num_streams;
        groupSize = tiling->group_size;
        groupAlign = tiling->group_size_align;
        pairsPerCore = tiling->pairs_per_core;
        epsilon = tiling->epsilon;
        invGroupSize = tiling->inv_group_size;
        addGammaOffset = (tiling->add_gamma_offset != 0);
        gateAlign = AlignUpU32(numStreams, FP32_PER_BLOCK);

        blockIdx = GetBlockIdx();
        totalPairs = numTokens * numStreams;
        if (blockIdx < GetBlockNum() - 1) {
            pairsThisCore = pairsPerCore;
        } else {
            pairsThisCore = totalPairs - (GetBlockNum() - 1) * pairsPerCore;
        }
        pairStart = blockIdx * pairsPerCore;

        const uint64_t width = static_cast<uint64_t>(numStreams) * groupSize;
        resGm.SetGlobalBuffer((__gm__ T*)residual, static_cast<uint64_t>(numTokens) * width);
        outGm.SetGlobalBuffer((__gm__ T*)output, static_cast<uint64_t>(numTokens) * groupSize);
        gateGm.SetGlobalBuffer((__gm__ T*)gate, static_cast<uint64_t>(numTokens) * numStreams);
        wGm.SetGlobalBuffer((__gm__ T*)weight, width);
        normGm.SetGlobalBuffer((__gm__ T*)normed, static_cast<uint64_t>(numTokens) * width);
        resOutGm.SetGlobalBuffer((__gm__ T*)residualOut, static_cast<uint64_t>(numTokens) * width);

        pipe_->InitBuffer(outRowBuf, groupAlign * sizeof(float));
        pipe_->InitBuffer(combRowBuf, groupAlign * sizeof(float));
        pipe_->InitBuffer(wRowBuf, groupAlign * sizeof(float));
        pipe_->InitBuffer(workBuf, REDUCE_WORK_FLOATS * sizeof(float));
        pipe_->InitBuffer(gateFp32Buf, gateAlign * sizeof(float));
        pipe_->InitBuffer(inOutQ, 1, groupAlign * sizeof(T));
        pipe_->InitBuffer(inResQ, 1, groupAlign * sizeof(T));
        pipe_->InitBuffer(inWQ, 1, groupAlign * sizeof(T));
        pipe_->InitBuffer(inGateQ, 1, gateAlign * sizeof(T));
        pipe_->InitBuffer(outResQ, 1, groupAlign * sizeof(T));
        pipe_->InitBuffer(outNormQ, 1, groupAlign * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        if (numTokens == 0 || pairsThisCore == 0) {
            return;
        }
        LocalTensor<float> outRow = outRowBuf.Get<float>();
        LocalTensor<float> combRow = combRowBuf.Get<float>();
        LocalTensor<float> wRow = wRowBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> gateF32 = gateFp32Buf.Get<float>();

        for (uint32_t p = 0; p < pairsThisCore; ++p) {
            const uint64_t pairIdx = static_cast<uint64_t>(pairStart) + p;
            const uint32_t t = static_cast<uint32_t>(pairIdx / numStreams);
            const uint32_t h = static_cast<uint32_t>(pairIdx % numStreams);
            const uint64_t rowOffset = pairIdx * groupSize;

            LoadOutputRow(outRow, t);
            const float g = LoadOneGateScalar(gateF32, t, h);
            ProcessOnePair(outRow, combRow, wRow, work, rowOffset, h, g);
            PipeBarrier<PIPE_ALL>();  // fixC: wait MTE3 out before next pair reuses UB
        }
    }

private:
    __aicore__ inline void LoadOutputRow(const LocalTensor<float>& outRow, uint32_t t)
    {
        LocalTensor<T> raw = inOutQ.AllocTensor<T>();
        CopyInRow<T>(raw, outGm[static_cast<uint64_t>(t) * groupSize], groupSize, groupAlign);
        inOutQ.EnQue(raw);
        raw = inOutQ.DeQue<T>();
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(outRow, raw, groupAlign);
        } else {
            Cast(outRow, raw, RoundMode::CAST_NONE, groupAlign);
        }
        PipeBarrier<PIPE_V>();
        ZeroTail(outRow, groupSize, groupAlign);
        inOutQ.FreeTensor(raw);
    }

    __aicore__ inline float LoadOneGateScalar(const LocalTensor<float>& gateF32, uint32_t t, uint32_t h)
    {
        LocalTensor<T> raw = inGateQ.AllocTensor<T>();
        CopyInRow<T>(raw, gateGm[static_cast<uint64_t>(t) * numStreams], numStreams, gateAlign);
        inGateQ.EnQue(raw);
        raw = inGateQ.DeQue<T>();
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(gateF32, raw, gateAlign);
        } else {
            Cast(gateF32, raw, RoundMode::CAST_NONE, gateAlign);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID1);
        WaitFlag<HardEvent::V_S>(EVENT_ID1);
        const float g = gateF32.GetValue(h);
        inGateQ.FreeTensor(raw);
        return g;
    }

    __aicore__ inline void ProcessOnePair(const LocalTensor<float>& outRow, const LocalTensor<float>& combRow,
                                          const LocalTensor<float>& wRow, const LocalTensor<float>& work,
                                          uint64_t rowOffset, uint32_t h, float gateValue)
    {
        LocalTensor<T> resRaw = inResQ.AllocTensor<T>();
        CopyInRow<T>(resRaw, resGm[rowOffset], groupSize, groupAlign);
        inResQ.EnQue(resRaw);
        resRaw = inResQ.DeQue<T>();
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(combRow, resRaw, groupAlign);
        } else {
            Cast(combRow, resRaw, RoundMode::CAST_NONE, groupAlign);
        }
        PipeBarrier<PIPE_V>();
        ZeroTail(combRow, groupSize, groupAlign);
        inResQ.FreeTensor(resRaw);

        LocalTensor<T> wRaw = inWQ.AllocTensor<T>();
        CopyInRow<T>(wRaw, wGm[static_cast<uint64_t>(h) * groupSize], groupSize, groupAlign);
        inWQ.EnQue(wRaw);

        GatedInject(combRow, outRow, wRow, gateValue, groupAlign);

        LocalTensor<T> resOut = outResQ.AllocTensor<T>();
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(resOut, combRow, groupAlign);
        } else {
            Cast(resOut, combRow, RoundMode::CAST_RINT, groupAlign);
        }
        outResQ.EnQue(resOut);
        resOut = outResQ.DeQue<T>();
        CopyOutRow<T>(resOutGm[rowOffset], resOut, groupSize);
        outResQ.FreeTensor(resOut);

        Mul(wRow, combRow, combRow, groupAlign);
        PipeBarrier<PIPE_V>();
        float sumSq = 0.0f;
        ReduceSumRow(wRow, work, groupAlign, sumSq);
        const float invRms = ComputeInvRms(work, sumSq, invGroupSize, epsilon);

        wRaw = inWQ.DeQue<T>();
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(wRow, wRaw, groupAlign);
        } else {
            Cast(wRow, wRaw, RoundMode::CAST_NONE, groupAlign);
        }
        PipeBarrier<PIPE_V>();
        ZeroTail(wRow, groupSize, groupAlign);
        inWQ.FreeTensor(wRaw);
        BuildGamma(wRow, addGammaOffset, groupAlign);

        Muls(combRow, combRow, invRms, groupAlign);
        PipeBarrier<PIPE_V>();
        Mul(combRow, combRow, wRow, groupAlign);
        PipeBarrier<PIPE_V>();

        LocalTensor<T> norm = outNormQ.AllocTensor<T>();
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(norm, combRow, groupAlign);
        } else {
            Cast(norm, combRow, RoundMode::CAST_RINT, groupAlign);
        }
        outNormQ.EnQue(norm);
        norm = outNormQ.DeQue<T>();
        CopyOutRow<T>(normGm[rowOffset], norm, groupSize);
        outNormQ.FreeTensor(norm);
    }

    TPipe* pipe_;
    GlobalTensor<T> resGm, outGm, gateGm, wGm, normGm, resOutGm;
    TBuf<TPosition::VECCALC> outRowBuf, combRowBuf, wRowBuf, workBuf, gateFp32Buf;
    TQue<QuePosition::VECIN, 1> inOutQ, inResQ, inWQ, inGateQ;
    TQue<QuePosition::VECOUT, 1> outResQ, outNormQ;

    uint32_t numTokens = 0;
    uint32_t numStreams = 0;
    uint32_t groupSize = 0;
    uint32_t groupAlign = 0;
    uint32_t gateAlign = 0;
    uint32_t pairsPerCore = 0;
    uint32_t blockIdx = 0;
    uint32_t pairsThisCore = 0;
    uint32_t pairStart = 0;
    uint64_t totalPairs = 0;
    float epsilon = 1e-6f;
    float invGroupSize = 0.0f;
    bool addGammaOffset = true;
};

} // namespace FusedGatedInjectGroupRmsNormKernel
#endif // FUSED_GATED_INJECT_GROUP_RMS_NORM_PAIR_H_