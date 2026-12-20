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
 * \file fused_gated_inject_group_rms_norm.h
 * \brief TOKEN 模式 kernel（modeKey=0，tiling key 10/20/30）：一核负责连续 token 区间；
 *        output 行每 token 读 1 次常驻 UB，供 H 条流复用；weight 行 per-(t,h) 载入（L2 热）。
 */
#ifndef FUSED_GATED_INJECT_GROUP_RMS_NORM_H_
#define FUSED_GATED_INJECT_GROUP_RMS_NORM_H_

#include "fused_gated_inject_group_rms_norm_base.h"

namespace FusedGatedInjectGroupRmsNormKernel {

template <typename T>
class KernelFusedGatedInjectGroupRmsNorm {
public:
    __aicore__ inline KernelFusedGatedInjectGroupRmsNorm(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR residual, GM_ADDR output, GM_ADDR gate, GM_ADDR weight,
                                GM_ADDR normed, GM_ADDR residualOut, GM_ADDR workspace,
                                const FusedGatedInjectGroupRmsNormTilingData* tiling)
    {
        (void)workspace;  // 零 HBM workspace：不使用
        ASSERT(GetBlockNum() != 0 && "Block dim can not be zero!");
        numTokens = tiling->num_tokens;
        numStreams = tiling->num_streams;
        groupSize = tiling->group_size;
        groupAlign = tiling->group_size_align;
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

        pipe_->InitBuffer(outRowBuf, groupAlign * sizeof(float));
        pipe_->InitBuffer(combRowBuf, groupAlign * sizeof(float));
        pipe_->InitBuffer(wRowBuf, groupAlign * sizeof(float));
        pipe_->InitBuffer(workBuf, REDUCE_WORK_FLOATS * sizeof(float));
        pipe_->InitBuffer(gateFp32Buf, gateAlign * sizeof(float));
        pipe_->InitBuffer(inOutQ, QUEUE_DEPTH, groupAlign * sizeof(T));
        pipe_->InitBuffer(inResQ, QUEUE_DEPTH, groupAlign * sizeof(T));
        pipe_->InitBuffer(inWQ, QUEUE_DEPTH, groupAlign * sizeof(T));
        pipe_->InitBuffer(inGateQ, 1, gateAlign * sizeof(T));
        pipe_->InitBuffer(outResQ, QUEUE_DEPTH, groupAlign * sizeof(T));
        pipe_->InitBuffer(outNormQ, QUEUE_DEPTH, groupAlign * sizeof(T));
        gammaCacheFloats = static_cast<uint64_t>(numStreams) * groupAlign;
        {
            // R11-A: UB 预算按真实固定占用扣减（3 行 fp32 + work 256f + gateFp32 1 行 + 5 条 depth-2 队列 + gate 1 队列 + 1024B 余量），取消 49152 封顶
            uint64_t fixedExact = 3ull * groupAlign * sizeof(float) + REDUCE_WORK_FLOATS * sizeof(float) + gateAlign * sizeof(float) + (10ull * groupAlign + gateAlign) * sizeof(T) + 1024ull;
            uint64_t limit = (static_cast<uint64_t>(GAMMA_UB_BUDGET) > fixedExact) ? (static_cast<uint64_t>(GAMMA_UB_BUDGET) - fixedExact) : 0ull;
            cacheGamma = (gammaCacheFloats * sizeof(float) <= limit);
        }
        pipe_->InitBuffer(gammaCacheBuf, cacheGamma ? gammaCacheFloats * sizeof(float) : 32);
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
        if (cacheGamma) {
            PreloadGamma();
        }

        for (uint32_t t = 0; t < tokensThisCore; ++t) {
            LoadOutputRow(outRow, t);
            LoadGateScalars(gateF32, t);
            for (uint32_t h = 0; h < numStreams; ++h) {
                const float g = gateF32.GetValue(h);
                ProcessOneStream(outRow, combRow, wRow, work, t, h, g);
                // R07: per-stream PipeBarrier<PIPE_ALL> removed; rely on TQue depth-2 event sync
            }
        }
    }

private:
    static constexpr uint32_t QUEUE_DEPTH = 2;
    static constexpr uint32_t GAMMA_CACHE_MAX_BYTES = 49152;
    static constexpr uint32_t GAMMA_UB_BUDGET = 163840;

    // R09: 每核只读一次 weight（按 stream），gamma 驻 UB 供全部 token 复用
    __aicore__ inline void PreloadGamma()
    {
        LocalTensor<float> cache = gammaCacheBuf.Get<float>();
        for (uint32_t h = 0; h < numStreams; ++h) {
            LocalTensor<T> wRaw = inWQ.AllocTensor<T>();
            CopyInRow<T>(wRaw, wGm[h * groupSize], groupSize, groupAlign);
            inWQ.EnQue(wRaw);
            wRaw = inWQ.DeQue<T>();
            LocalTensor<float> gRow = cache[h * groupAlign];
            if constexpr (std::is_same<T, float>::value) {
                DataCopy(gRow, wRaw, groupAlign);
            } else {
                Cast(gRow, wRaw, RoundMode::CAST_NONE, groupAlign);
            }
            PipeBarrier<PIPE_V>();
            ZeroTail(gRow, groupSize, groupAlign);
            inWQ.FreeTensor(wRaw);
            BuildGamma(gRow, addGammaOffset, groupAlign);
            PipeBarrier<PIPE_V>();
        }
    }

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

    __aicore__ inline void ProcessOneStream(const LocalTensor<float>& outRow, const LocalTensor<float>& combRow,
                                            const LocalTensor<float>& wRow, const LocalTensor<float>& work,
                                            uint32_t t, uint32_t h, float gateValue)
    {
        const uint64_t rowOffset = (static_cast<uint64_t>(t) * numStreams + h) * groupSize;

        // 1) residual row -> combRow (fp32)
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

        // 2) weight row -> wRaw (queue), 先在 wRow 上做门控注入临时区（R09: gamma 已缓存则跳过）
        LocalTensor<T> wRaw;
        if (!cacheGamma) {
            wRaw = inWQ.AllocTensor<T>();
            CopyInRow<T>(wRaw, wGm[h * groupSize], groupSize, groupAlign);
            inWQ.EnQue(wRaw);
        }

        // 3) combRow = residual + gate * output
        GatedInject(combRow, outRow, wRow, gateValue, groupAlign);

        // 4) residual_out = cast(combRow) -> GM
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

        // 5) sum of squares -> inv_rms
        Mul(wRow, combRow, combRow, groupAlign);
        PipeBarrier<PIPE_V>();
        float sumSq = 0.0f;
        ReduceSumRow(wRow, work, groupAlign, sumSq);
        const float invRms = ComputeInvRms(work, sumSq, invGroupSize, epsilon);

        // 6) gamma row: R09 缓存路径直接取 UB 驻留行，否则逐 token 载入
        LocalTensor<float> gRow = wRow;
        if (cacheGamma) {
            gRow = gammaCacheBuf.Get<float>()[h * groupAlign];
        } else {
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
        }

        // 7) normed = combRow * invRms * gamma -> cast -> GM
        Muls(combRow, combRow, invRms, groupAlign);
        PipeBarrier<PIPE_V>();
        Mul(combRow, combRow, gRow, groupAlign);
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
    TBuf<TPosition::VECCALC> outRowBuf, combRowBuf, wRowBuf, workBuf, gateFp32Buf, gammaCacheBuf;
    bool cacheGamma = false;
    uint64_t gammaCacheFloats = 0;
    TQue<QuePosition::VECIN, 2> inOutQ, inResQ, inWQ, inGateQ;
    TQue<QuePosition::VECOUT, 2> outResQ, outNormQ;

    uint32_t numTokens = 0;
    uint32_t numStreams = 0;
    uint32_t groupSize = 0;
    uint32_t groupAlign = 0;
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
#endif // FUSED_GATED_INJECT_GROUP_RMS_NORM_H_