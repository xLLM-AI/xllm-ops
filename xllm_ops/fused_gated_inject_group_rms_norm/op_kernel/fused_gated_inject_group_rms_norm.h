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
        pipe_->InitBuffer(inWQ, 1, groupAlign * sizeof(T));  // R13 C1: inWQ depth 2→1（省 groupAlign*sizeof(T) B）
        pipe_->InitBuffer(inGateQ, 2, gateAlign * sizeof(T));  // R13 S1: inGateQ depth 1→2（token 级 gate 预取；TQue 模板实参本为 2）
        pipe_->InitBuffer(outResQ, QUEUE_DEPTH, groupAlign * sizeof(T));
        pipe_->InitBuffer(outNormQ, QUEUE_DEPTH, groupAlign * sizeof(T));
        gammaCacheFloats = static_cast<uint64_t>(numStreams) * groupAlign;
        {
            // R11-A: UB 预算按真实固定占用扣减（3 行 fp32 + work 256f + gateFp32 1 行 + 4 条 depth-2 队列 + inWQ depth-1 队列 + gate depth-2 队列（S1；按 32B 块取整 fp16 实占 +32B）+ 1024B 余量），取消 49152 封顶
            uint64_t fixedExact = 3ull * groupAlign * sizeof(float) + REDUCE_WORK_FLOATS * sizeof(float) + gateAlign * sizeof(float) + (9ull * groupAlign + 2ull * gateAlign) * sizeof(T) + 1024ull;  // R13 S1: inGateQ depth 1→2 → gate 项 ×2
            uint64_t limit = (static_cast<uint64_t>(GAMMA_UB_BUDGET) > fixedExact) ? (static_cast<uint64_t>(GAMMA_UB_BUDGET) - fixedExact) : 0ull;
            cacheGamma = (gammaCacheFloats * sizeof(float) <= limit);
        }
        // R13 S6(A20): 归约折叠泛化——groupAlign∈(2048,8192]（repeatTimes∈(32,128]，P=64/128）走 WRS 折叠快路径；其余形状沿用 S3 路径
        foldReduce = (groupAlign > 32 * FP32_LANES_PER_REPEAT) && (groupAlign <= 2 * FP32_LANES_PER_REPEAT * FP32_LANES_PER_REPEAT);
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

        // R13 S2: token 级（outRow/gate）+ stream 级（残差行 res）双预取——(t+1) 的 outRow/gate 与
        //         (t,h+1) 的残差行 MTE2 均与当前 stream 的向量计算重叠（inResQ 既有 depth=2，零新增 UB）
        if (tokensThisCore > 0) {
            IssueOutRow(0);
            IssueGate(0);
            IssueRes(0, 0);
        }
        for (uint32_t t = 0; t < tokensThisCore; ++t) {
            FinishOutRow(outRow);
            FinishGate(gateF32, t);
            if (t + 1 < tokensThisCore) {
                IssueOutRow(t + 1);
                IssueGate(t + 1);
            }
            for (uint32_t h = 0; h < numStreams; ++h) {
                FinishRes(combRow);
                if (h + 1 < numStreams) {
                    IssueRes(t, h + 1);
                } else if (t + 1 < tokensThisCore) {
                    IssueRes(t + 1, 0);
                }
                const float g = gateF32.GetValue(h);
                ProcessOneStream(outRow, combRow, wRow, work, t, h, g);
                // R07: per-stream PipeBarrier<PIPE_ALL> removed; rely on TQue depth-2 event sync
            }
        }
    }

private:
    static constexpr uint32_t QUEUE_DEPTH = 2;
    static constexpr uint32_t GAMMA_CACHE_MAX_BYTES = 49152;
    static constexpr uint32_t GAMMA_UB_BUDGET = 196608;  // R13 C1: 对齐 tiling USABLE_UB_BYTES=196608（原 163840 软件保守帽）
    static constexpr uint32_t REDUCE_TOTAL_SLOT = 64;   // R13 S5(A20): 64-repeat 快路径总和槽 = work[64]（< REDUCE_WORK_FLOATS=256）
    static constexpr uint32_t REDUCE_SLOT_128 = 128;    // R13 S6(A20): P==128 折叠块 0 总和槽 = work[128]（32B 对齐）
    static constexpr uint32_t REDUCE_SLOT_136 = 136;    // R13 S6(A20): P==128 折叠块 1 总和槽 = work[136]（32B 对齐）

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

    // R13 S1: token 级预取拆分——Issue 只发 MTE2（Alloc→CopyIn→EnQue），Finish 才 DeQue/Cast/ZeroTail/Free
    __aicore__ inline void IssueOutRow(uint32_t t)
    {
        LocalTensor<T> raw = inOutQ.AllocTensor<T>();
        CopyInRow<T>(raw, outGm[static_cast<uint64_t>(t) * groupSize], groupSize, groupAlign);
        inOutQ.EnQue(raw);
    }

    __aicore__ inline void FinishOutRow(const LocalTensor<float>& outRow)
    {
        LocalTensor<T> raw = inOutQ.DeQue<T>();
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(outRow, raw, groupAlign);
        } else {
            Cast(outRow, raw, RoundMode::CAST_NONE, groupAlign);
        }
        PipeBarrier<PIPE_V>();
        ZeroTail(outRow, groupSize, groupAlign);
        inOutQ.FreeTensor(raw);
    }

    // R13 S2: stream 级残差行预取——Issue 只发 MTE2（Alloc→CopyIn→EnQue），Finish 才 DeQue/Cast/ZeroTail/Free
    __aicore__ inline void IssueRes(uint32_t t, uint32_t h)
    {
        LocalTensor<T> raw = inResQ.AllocTensor<T>();
        CopyInRow<T>(raw, resGm[(static_cast<uint64_t>(t) * numStreams + h) * groupSize], groupSize, groupAlign);
        inResQ.EnQue(raw);
    }

    __aicore__ inline void FinishRes(const LocalTensor<float>& combRow)
    {
        LocalTensor<T> resRaw = inResQ.DeQue<T>();
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(combRow, resRaw, groupAlign);
        } else {
            Cast(combRow, resRaw, RoundMode::CAST_NONE, groupAlign);
        }
        PipeBarrier<PIPE_V>();
        ZeroTail(combRow, groupSize, groupAlign);
        inResQ.FreeTensor(resRaw);
    }

    // R13 S1: gate 预取拆分（V_S EVENT_ID1 锚在本 token Cast 之后、Free 之前不动）
    __aicore__ inline void IssueGate(uint32_t t)
    {
        LocalTensor<T> raw = inGateQ.AllocTensor<T>();
        CopyInRow<T>(raw, gateGm[static_cast<uint64_t>(t) * numStreams], numStreams, gateAlign);
        inGateQ.EnQue(raw);
    }

    __aicore__ inline void FinishGate(const LocalTensor<float>& gateF32, uint32_t t)
    {
        (void)t;
        LocalTensor<T> raw = inGateQ.DeQue<T>();
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(gateF32, raw, gateAlign);
        } else {
            Cast(gateF32, raw, RoundMode::CAST_NONE, gateAlign);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID1);
        WaitFlag<HardEvent::V_S>(EVENT_ID1);
        inGateQ.FreeTensor(raw);
    }

    // R13 S3: ReduceSumRow 拆成「向量段 / 标量段」，供 ProcessOneStream 把 V_S 等待锚在归约树之后，
    //         让 residual_out 的 Cast+拷出落在 V_S 等待阴影内。算术次序与 base::ReduceSumRow 逐句相同（bit-exact）。
    __aicore__ inline void ReduceSumRowVec(const LocalTensor<float>& src, const LocalTensor<float>& work, uint32_t count)
    {
        uint32_t repeatTimes = count / FP32_LANES_PER_REPEAT;
        if (repeatTimes == 0) {
            repeatTimes = 1;
        }
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        uint32_t P = 8;
        while (P < repeatTimes) {
            P <<= 1;
        }
        if (repeatTimes > 32 && P <= 2 * FP32_LANES_PER_REPEAT) {
            // R13 S6(A20): 归约折叠泛化——rt∈(32,128]（P=64 或 128）→ WRS 折叠取代 3~4×(PB+Add) 树：
            //   rt<P 才 Duplicate 补零（rt==P 时 WRS1 写满 P 槽，Duplicate 是死写）；WRS1 写 work[0..rt-1]；
            //   P==64：WRS2(mask=64, repeat=1) 折 work[0..63] → work[64]（＝S5 原样）；
            //   P==128：WRS2a(mask=64) 折 work[0..63] → work[128]，PB 后 WRS2b(mask=64) 折 work[64..127] → work[136]；标量加 2 槽。
            //   非 bit-exact：求和结合序变为 WRS 内部 64-lane 归约（fp32，相对差 ≤ 几 ulp）。
            if (repeatTimes < P) {
                Duplicate(work, 0.0f, P);
                PipeBarrier<PIPE_V>();
            }
            WholeReduceSum<float, false>(work, src, FP32_LANES_PER_REPEAT, static_cast<int32_t>(repeatTimes), 1, 1,
                                         FP32_PER_BLOCK);
            PipeBarrier<PIPE_V>();
            if (P == FP32_LANES_PER_REPEAT) {
                WholeReduceSum<float, false>(work[REDUCE_TOTAL_SLOT], work, FP32_LANES_PER_REPEAT,
                                             static_cast<int32_t>(1), 1, 1, FP32_PER_BLOCK);
            } else {
                WholeReduceSum<float, false>(work[REDUCE_SLOT_128], work, FP32_LANES_PER_REPEAT,
                                             static_cast<int32_t>(1), 1, 1, FP32_PER_BLOCK);
                PipeBarrier<PIPE_V>();
                WholeReduceSum<float, false>(work[REDUCE_SLOT_136], work[FP32_LANES_PER_REPEAT], FP32_LANES_PER_REPEAT,
                                             static_cast<int32_t>(1), 1, 1, FP32_PER_BLOCK);
            }
            return;
        }
        Duplicate(work, 0.0f, P);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float, false>(work, src, FP32_LANES_PER_REPEAT, static_cast<int32_t>(repeatTimes), 1, 1,
                                     FP32_PER_BLOCK);
        for (uint32_t step = 8; step < P; step <<= 1) {
            PipeBarrier<PIPE_V>();
            Add(work, work, work[step], P - step);
        }
#else
        (void)src; (void)work; (void)count;
#endif
    }

    __aicore__ inline void ReduceSumRowScalar(const LocalTensor<float>& work, uint32_t count, float& sumOut)
    {
        uint32_t repeatTimes = count / FP32_LANES_PER_REPEAT;
        if (repeatTimes == 0) {
            repeatTimes = 1;
        }
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        if (repeatTimes > 32 && repeatTimes <= 2 * FP32_LANES_PER_REPEAT) {
            // R13 S6(A20): 与 ReduceSumRowVec 折叠闸同条件（rt∈(32,128]）——P==64 读 work[64]；P==128 读 work[128]+work[136]
            if (repeatTimes <= FP32_LANES_PER_REPEAT) {
                sumOut = work.GetValue(REDUCE_TOTAL_SLOT);
            } else {
                sumOut = work.GetValue(REDUCE_SLOT_128) + work.GetValue(REDUCE_SLOT_136);
            }
            return;
        }
        float acc = 0.0f;
        const uint32_t lanes = 8 < repeatTimes ? 8 : repeatTimes;
        for (uint32_t i = 0; i < lanes; ++i) {
            acc += work.GetValue(i);
        }
        sumOut = acc;
#else
        float acc = 0.0f;
        for (uint32_t i = 0; i < repeatTimes; ++i) {
            acc += work.GetValue(i);
        }
        sumOut = acc;
#endif
    }
    __aicore__ inline void ProcessOneStream(const LocalTensor<float>& outRow, const LocalTensor<float>& combRow,
                                            const LocalTensor<float>& wRow, const LocalTensor<float>& work,
                                            uint32_t t, uint32_t h, float gateValue)
    {
        const uint64_t rowOffset = (static_cast<uint64_t>(t) * numStreams + h) * groupSize;

        // 1) residual row -> combRow (fp32)：R13 S2 已上移到 Process() 的 IssueRes/FinishRes 预取对；本函数只消费已就位的 combRow

        // 2) weight row -> wRaw (queue), 先在 wRow 上做门控注入临时区（R09: gamma 已缓存则跳过）
        LocalTensor<T> wRaw;
        if (!cacheGamma) {
            wRaw = inWQ.AllocTensor<T>();
            CopyInRow<T>(wRaw, wGm[h * groupSize], groupSize, groupAlign);
            inWQ.EnQue(wRaw);
        }

        // 3) combRow = residual + gate * output
        GatedInject(combRow, outRow, wRow, gateValue, groupAlign);

        // 5a) sum of squares 的向量段（R13 S3: 上移到 residual_out 之前，Mul/归约树与 base::ReduceSumRow 逐句同）
        Mul(wRow, combRow, combRow, groupAlign);
        PipeBarrier<PIPE_V>();
        ReduceSumRowVec(wRow, work, groupAlign);

        // R13 S3: V_S 等待锚在归约树之后；resOut 的 Cast/拷出排在其后进入 V/MTE3 流水（bit-exact：只改时序，不改算术）
        SetFlag<HardEvent::V_S>(EVENT_ID0);

        // 4) residual_out = cast(combRow) -> GM（落在 V_S 等待阴影内）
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

        // R13 S5(A20): gamma 行句柄提前取（cacheGamma 路径只是取 UB 切片，0 条指令）
        LocalTensor<float> gRow = wRow;
        if (cacheGamma) {
            gRow = gammaCacheBuf.Get<float>()[h * groupAlign];
        }
        // R13 S5(A20): 快路径（groupAlign==4096 且 cacheGamma）把 gamma 乘提前进 V_S 等待阴影：
        //   旗标之后 V 队列依次 Cast(resOut) → Mul(combRow,combRow,gRow)，标量醒来做 1 次 GetValue+sqrt/div 时 V 仍在跑；
        //   normed = (combRow*gamma)*invRms：乘结合序由 (c*inv)*g 改为 (c*g)*inv（fp32 ≤2 ulp）。仅 foldReduce 形状生效。
        const bool shadowGamma = foldReduce && cacheGamma;
        if (shadowGamma) {
            Mul(combRow, combRow, gRow, groupAlign);
            PipeBarrier<PIPE_V>();
        }

        // 5b) sum of squares 的标量段 -> inv_rms（标量读数/开方与 S2 同序，bit-exact）
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        float sumSq = 0.0f;
        ReduceSumRowScalar(work, groupAlign, sumSq);
        const float invRms = ComputeInvRms(work, sumSq, invGroupSize, epsilon);

        // 6) gamma row: R09 缓存路径直接取 UB 驻留行，否则逐 token 载入（快路径已在阴影内乘完 gamma）
        if (!cacheGamma) {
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
            gRow = wRow;
        }

        // 7) normed = combRow * invRms * gamma -> cast -> GM
        Muls(combRow, combRow, invRms, groupAlign);
        PipeBarrier<PIPE_V>();
        if (!shadowGamma) {
            Mul(combRow, combRow, gRow, groupAlign);
            PipeBarrier<PIPE_V>();
        }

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
    bool foldReduce = false;   // R13 S6(A20): groupAlign∈(2048,8192]（rt∈(32,128]）→ 归约走 WRS 折叠快路径（其余形状走 S3 原路径）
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