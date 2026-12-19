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
 * \file fused_gated_inject_group_rms_norm_split_d.h
 * \brief SPLIT_D 模式 kernel（modeKey=2，tiling key 12/22/32）：整行放不进 UB 时（如 fp32 G=8192 或动态
 *        shape 超宽 G）按列分块两遍：遍 1 只累加平方和，遍 2 重读输入重算并写出；零 HBM workspace。
 */
#ifndef FUSED_GATED_INJECT_GROUP_RMS_NORM_SPLIT_D_H_
#define FUSED_GATED_INJECT_GROUP_RMS_NORM_SPLIT_D_H_

#include "fused_gated_inject_group_rms_norm_base.h"

namespace FusedGatedInjectGroupRmsNormKernel {

template <typename T>
class KernelFusedGatedInjectGroupRmsNormSplitD {
public:
    __aicore__ inline KernelFusedGatedInjectGroupRmsNormSplitD(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR residual, GM_ADDR output, GM_ADDR gate, GM_ADDR weight,
                                GM_ADDR normed, GM_ADDR residualOut, GM_ADDR workspace,
                                const FusedGatedInjectGroupRmsNormTilingData* tiling)
    {
        (void)workspace;
        ASSERT(GetBlockNum() != 0 && "Block dim can not be zero!");
        numTokens = tiling->num_tokens;
        numStreams = tiling->num_streams;
        groupSize = tiling->group_size;
        chunkSize = tiling->split_chunk;
        blockFactor = tiling->block_factor;
        epsilon = tiling->epsilon;
        invGroupSize = tiling->inv_group_size;
        addGammaOffset = (tiling->add_gamma_offset != 0);
        gateAlign = AlignUpU32(numStreams, FP32_PER_BLOCK);

        blockIdx = GetBlockIdx();
        if (blockIdx < GetBlockNum() - 1) {
            tokensThisCore = blockFactor;
        } else {
            tokensThisCore = numTokens - (GetBlockNum() - 1) * blockFactor;
        }
        tokenStart = blockIdx * blockFactor;

        const uint64_t width = static_cast<uint64_t>(numStreams) * groupSize;
        resGm.SetGlobalBuffer((__gm__ T*)residual + tokenStart * width, static_cast<uint64_t>(tokensThisCore) * width);
        outGm.SetGlobalBuffer((__gm__ T*)output + tokenStart * groupSize, static_cast<uint64_t>(tokensThisCore) * groupSize);
        gateGm.SetGlobalBuffer((__gm__ T*)gate + tokenStart * numStreams, static_cast<uint64_t>(tokensThisCore) * numStreams);
        wGm.SetGlobalBuffer((__gm__ T*)weight, width);
        normGm.SetGlobalBuffer((__gm__ T*)normed + tokenStart * width, static_cast<uint64_t>(tokensThisCore) * width);
        resOutGm.SetGlobalBuffer((__gm__ T*)residualOut + tokenStart * width, static_cast<uint64_t>(tokensThisCore) * width);

        pipe_->InitBuffer(outRowBuf, chunkSize * sizeof(float));
        pipe_->InitBuffer(combRowBuf, chunkSize * sizeof(float));
        pipe_->InitBuffer(wRowBuf, chunkSize * sizeof(float));
        pipe_->InitBuffer(workBuf, REDUCE_WORK_FLOATS * sizeof(float));
        pipe_->InitBuffer(gateFp32Buf, gateAlign * sizeof(float));
        pipe_->InitBuffer(inOutQ, 1, chunkSize * sizeof(T));
        pipe_->InitBuffer(inResQ, 1, chunkSize * sizeof(T));
        pipe_->InitBuffer(inWQ, 1, chunkSize * sizeof(T));
        pipe_->InitBuffer(inGateQ, 1, gateAlign * sizeof(T));
        pipe_->InitBuffer(outResQ, 1, chunkSize * sizeof(T));
        pipe_->InitBuffer(outNormQ, 1, chunkSize * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        if (numTokens == 0 || tokensThisCore == 0) {
            return;
        }
        LocalTensor<float> outRow = outRowBuf.Get<float>();
        LocalTensor<float> combRow = combRowBuf.Get<float>();
        LocalTensor<float> wRow = wRowBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> gateF32 = gateFp32Buf.Get<float>();

        for (uint32_t t = 0; t < tokensThisCore; ++t) {
            LoadGateScalars(gateF32, t);
            for (uint32_t h = 0; h < numStreams; ++h) {
                const float g = gateF32.GetValue(h);
                const uint64_t rowOffset = (static_cast<uint64_t>(t) * numStreams + h) * groupSize;

                // pass 1: sum of squares over column chunks (no GM writes)
                float sumSq = 0.0f;
                for (uint32_t c = 0; c < groupSize; c += chunkSize) {
                    const uint32_t len = MinU32(chunkSize, groupSize - c);
                    const uint32_t align = AlignUpU32(len, FP32_LANES_PER_REPEAT);
                    LoadOutputChunk(outRow, t, c, len, align);
                    LoadResidualChunk(combRow, rowOffset + c, len, align);
                    GatedInject(combRow, outRow, wRow, g, align);
                    Mul(wRow, combRow, combRow, align);
                    PipeBarrier<PIPE_V>();
                    float partSum = 0.0f;
                    ReduceSumRow(wRow, work, align, partSum);
                    sumSq += partSum;
                }
                const float invRms = ComputeInvRms(work, sumSq, invGroupSize, epsilon);

                // pass 2: recompute and write residual_out / normed
                for (uint32_t c = 0; c < groupSize; c += chunkSize) {
                    const uint32_t len = MinU32(chunkSize, groupSize - c);
                    const uint32_t align = AlignUpU32(len, FP32_LANES_PER_REPEAT);
                    LoadOutputChunk(outRow, t, c, len, align);
                    LoadResidualChunk(combRow, rowOffset + c, len, align);
                    GatedInject(combRow, outRow, wRow, g, align);
                    StoreResidualOut(combRow, rowOffset + c, len, align);

                    LoadWeightChunk(wRow, static_cast<uint64_t>(h) * groupSize + c, len, align);
                    BuildGamma(wRow, addGammaOffset, align);
                    Muls(combRow, combRow, invRms, align);
                    PipeBarrier<PIPE_V>();
                    Mul(combRow, combRow, wRow, align);
                    PipeBarrier<PIPE_V>();
                    StoreNormed(combRow, rowOffset + c, len, align);
                }
            }
        }
    }

private:
    __aicore__ inline void LoadGateScalars(const LocalTensor<float>& gateF32, uint32_t t)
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
        inGateQ.FreeTensor(raw);
    }

    __aicore__ inline void LoadOutputChunk(const LocalTensor<float>& dst, uint32_t t, uint32_t c, uint32_t len,
                                           uint32_t align)
    {
        LocalTensor<T> raw = inOutQ.AllocTensor<T>();
        CopyInRow<T>(raw, outGm[static_cast<uint64_t>(t) * groupSize + c], len, align);
        inOutQ.EnQue(raw);
        raw = inOutQ.DeQue<T>();
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(dst, raw, align);
        } else {
            Cast(dst, raw, RoundMode::CAST_NONE, align);
        }
        PipeBarrier<PIPE_V>();
        ZeroTail(dst, len, align);
        inOutQ.FreeTensor(raw);
    }

    __aicore__ inline void LoadResidualChunk(const LocalTensor<float>& dst, uint64_t offset, uint32_t len,
                                             uint32_t align)
    {
        LocalTensor<T> raw = inResQ.AllocTensor<T>();
        CopyInRow<T>(raw, resGm[offset], len, align);
        inResQ.EnQue(raw);
        raw = inResQ.DeQue<T>();
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(dst, raw, align);
        } else {
            Cast(dst, raw, RoundMode::CAST_NONE, align);
        }
        PipeBarrier<PIPE_V>();
        ZeroTail(dst, len, align);
        inResQ.FreeTensor(raw);
    }

    __aicore__ inline void LoadWeightChunk(const LocalTensor<float>& dst, uint64_t offset, uint32_t len,
                                           uint32_t align)
    {
        LocalTensor<T> raw = inWQ.AllocTensor<T>();
        CopyInRow<T>(raw, wGm[offset], len, align);
        inWQ.EnQue(raw);
        raw = inWQ.DeQue<T>();
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(dst, raw, align);
        } else {
            Cast(dst, raw, RoundMode::CAST_NONE, align);
        }
        PipeBarrier<PIPE_V>();
        ZeroTail(dst, len, align);
        inWQ.FreeTensor(raw);
    }

    __aicore__ inline void StoreResidualOut(const LocalTensor<float>& src, uint64_t offset, uint32_t len,
                                            uint32_t align)
    {
        LocalTensor<T> out = outResQ.AllocTensor<T>();
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(out, src, align);
        } else {
            Cast(out, src, RoundMode::CAST_RINT, align);
        }
        outResQ.EnQue(out);
        out = outResQ.DeQue<T>();
        CopyOutRow<T>(resOutGm[offset], out, len);
        outResQ.FreeTensor(out);
    }

    __aicore__ inline void StoreNormed(const LocalTensor<float>& src, uint64_t offset, uint32_t len, uint32_t align)
    {
        LocalTensor<T> out = outNormQ.AllocTensor<T>();
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(out, src, align);
        } else {
            Cast(out, src, RoundMode::CAST_RINT, align);
        }
        outNormQ.EnQue(out);
        out = outNormQ.DeQue<T>();
        CopyOutRow<T>(normGm[offset], out, len);
        outNormQ.FreeTensor(out);
    }

    TPipe* pipe_;
    GlobalTensor<T> resGm, outGm, gateGm, wGm, normGm, resOutGm;
    TBuf<TPosition::VECCALC> outRowBuf, combRowBuf, wRowBuf, workBuf, gateFp32Buf;
    TQue<QuePosition::VECIN, 1> inOutQ, inResQ, inWQ, inGateQ;
    TQue<QuePosition::VECOUT, 1> outResQ, outNormQ;

    uint32_t numTokens = 0;
    uint32_t numStreams = 0;
    uint32_t groupSize = 0;
    uint32_t chunkSize = 0;
    uint32_t gateAlign = 0;
    uint32_t blockFactor = 0;
    uint32_t blockIdx = 0;
    uint32_t tokensThisCore = 0;
    uint32_t tokenStart = 0;
    float epsilon = 1e-6f;
    float invGroupSize = 0.0f;
    bool addGammaOffset = true;
};

} // namespace FusedGatedInjectGroupRmsNormKernel
#endif // FUSED_GATED_INJECT_GROUP_RMS_NORM_SPLIT_D_H_