/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_UNPERMUTE_H
#define MEGA_MOE_UNPERMUTE_H

#include "../common/mega_moe_sync.h"
#include "../common/mega_moe_mxfp8_utils.h"
#include "../common/mega_moe_utils.h"
#include "../common/mega_moe_copy.h"

namespace MegaMoeImpl {

using namespace AscendC;

constexpr int32_t INVALID_TOPK_EXPERT_ID = -1;

struct TokenUnpermuteConfig {
    AivJobContext job;
    uint32_t quantTokenSizeBytes;
    uint32_t fullTokenChunkJobCount;
    MegaMoeUnpermuteBufferConfig fullTokenChunkConfig;
    MegaMoeUnpermuteBufferConfig tailTokenChunkConfig;
};

struct TokenUnpermuteScratch {
    __ubuf__ bfloat16_t* dataResTensor = nullptr;
    __ubuf__ float* dataResFp32Tensor = nullptr;
    __ubuf__ float* topKWeightsTensor = nullptr;
    __ubuf__ float* fp32ScaleTensor = nullptr;
    __ubuf__ bfloat16_t* bf16ScaleTensor = nullptr;
    __ubuf__ bfloat16_t* topKWeightsBf16Tensor = nullptr;
    __ubuf__ int32_t* expertRanksUb = nullptr;
};

// 加载并转换一批 top-k 权重。
template <typename TopkWeightsType>
__aicore__ inline void LoadTokenUnpermuteWeights(const MoeStageCommonConfig& common, const Params& params,
                                                 TokenUnpermuteScratch& scratch, int32_t jobOffset,
                                                 int32_t batchTokenOffset, int32_t batchTokenCount)
{
    if constexpr (Std::IsSame<TopkWeightsType, float>::value) {
        __gm__ float* topKWeightsGm = reinterpret_cast<__gm__ float*>(params.probsGmAddr);
        CopyGmToUb(scratch.topKWeightsTensor,
                   (topKWeightsGm + (static_cast<uint64_t>(jobOffset + batchTokenOffset) * common.topK)),
                   static_cast<uint32_t>(batchTokenCount * common.topK * sizeof(float)));
        PipeNotify<PIPE_MTE2, PIPE_S>(EVENT_ID0);
        PipeWait<PIPE_MTE2, PIPE_S>(EVENT_ID0);
    }
    if constexpr (Std::IsSame<TopkWeightsType, bfloat16_t>::value) {
        __gm__ bfloat16_t* topKWeightsGm = reinterpret_cast<__gm__ bfloat16_t*>(params.probsGmAddr);
        CopyGmToUb(scratch.topKWeightsBf16Tensor,
                   (topKWeightsGm + (static_cast<uint64_t>(jobOffset + batchTokenOffset) * common.topK)),
                   static_cast<uint32_t>(batchTokenCount * common.topK * sizeof(bfloat16_t)));
        PipeFence<PIPE_MTE2, PIPE_V, SYNC_EVENT_ID2>();
#if defined(MEGA_MOE_ARCH92_DEVICE)
        {
            LocalTensor<float> dst(TPosition::VECCALC, reinterpret_cast<uint64_t>(scratch.topKWeightsTensor),
                                   batchTokenCount * common.topK);
            LocalTensor<bfloat16_t> src(TPosition::VECCALC, reinterpret_cast<uint64_t>(scratch.topKWeightsBf16Tensor),
                                        batchTokenCount * common.topK);
            Cast(dst, src, RoundMode::CAST_NONE, batchTokenCount * common.topK);
        }
#else
        CastBf16ToFp32VF(scratch.topKWeightsTensor, scratch.topKWeightsBf16Tensor,
                         static_cast<uint32_t>(batchTokenCount * common.topK));
#endif
        PipeNotify<PIPE_V, PIPE_S>(EVENT_ID0);
        PipeWait<PIPE_V, PIPE_S>(EVENT_ID0);
    }
}

#if defined(MEGA_MOE_ARCH92_DEVICE)
__aicore__ inline void LoadMoeExpertInput(uint8_t combineMode, const TokenUnpermuteConfig& context,
                                          const MoeStageCommonConfig& common, TokenUnpermuteScratch& scratch,
                                          __gm__ bfloat16_t* expandedX, uint64_t expertInputIndex,
                                          uint32_t rowStrideElements, TEventID event, __ubuf__ bfloat16_t* dataInBf16,
                                          __ubuf__ float* dataInFp32)
{
    PipeWait<PIPE_V, PIPE_MTE2>(event);
    if (combineMode == COMBINE_NO_QUANT) {
        CopyGmToUb(dataInBf16, (expandedX + (expertInputIndex * rowStrideElements)),
                   (common.tokenHiddenDim) * sizeof(bfloat16_t));
        PipeNotify<PIPE_MTE2, PIPE_V>(event);
        PipeWait<PIPE_MTE2, PIPE_V>(event);
        LocalTensor<float> dst(TPosition::VECCALC, reinterpret_cast<uint64_t>(dataInFp32), common.tokenHiddenDim);
        LocalTensor<bfloat16_t> src(TPosition::VECCALC, reinterpret_cast<uint64_t>(dataInBf16), common.tokenHiddenDim);
        Cast(dst, src, RoundMode::CAST_NONE, common.tokenHiddenDim);
    } else {
        uint32_t quantTokenElementCount = context.quantTokenSizeBytes / sizeof(bfloat16_t);
        CopyGmToUb(dataInBf16, (expandedX + (expertInputIndex * quantTokenElementCount)),
                   (quantTokenElementCount) * sizeof(bfloat16_t));
        PipeNotify<PIPE_MTE2, PIPE_V>(event);
        PipeWait<PIPE_MTE2, PIPE_V>(event);
        uint32_t nScale = Ops::Base::CeilDiv(common.tokenHiddenDim, static_cast<uint32_t>(MXFP_SCALE_GROUP_NUM));
        if (combineMode == MXFP8_E4M3_COMM_QUANT) {
            Mxfp8::DeQuantMxFp8<fp8_e4m3fn_t, bfloat16_t>(dataInBf16, dataInFp32, scratch.bf16ScaleTensor,
                                                          scratch.fp32ScaleTensor, nScale, common.tokenHiddenDim);
        } else {
            Mxfp8::DeQuantMxFp8<fp8_e5m2_t, bfloat16_t>(dataInBf16, dataInFp32, scratch.bf16ScaleTensor,
                                                        scratch.fp32ScaleTensor, nScale, common.tokenHiddenDim);
        }
    }
}

__aicore__ inline void AccumulateExpertSlotInput(bool applyWeight, const MoeStageCommonConfig& common,
                                                 TokenUnpermuteScratch& scratch, __ubuf__ float* dataInFp32,
                                                 int32_t localIdx, int32_t expertIdx, bool accumStarted)
{
    auto* accum = scratch.dataResFp32Tensor;
    if (applyWeight) {
        float expertScale = scratch.topKWeightsTensor[localIdx * common.topK + expertIdx];
        auto* dst = accumStarted ? dataInFp32 : accum;
        LocalTensor<float> dstTensor(TPosition::VECCALC, reinterpret_cast<uint64_t>(dst), common.tokenHiddenDim);
        LocalTensor<float> srcTensor(TPosition::VECCALC, reinterpret_cast<uint64_t>(dataInFp32), common.tokenHiddenDim);
        Muls(dstTensor, srcTensor, expertScale, common.tokenHiddenDim);
    } else {
        if (!accumStarted) {
            CopyUbToUb(accum, dataInFp32, common.tokenHiddenDim * sizeof(float));
        }
    }
    if (accumStarted) {
        LocalTensor<float> accumTensor(TPosition::VECCALC, reinterpret_cast<uint64_t>(accum), common.tokenHiddenDim);
        LocalTensor<float> inputTensor(TPosition::VECCALC, reinterpret_cast<uint64_t>(dataInFp32),
                                       common.tokenHiddenDim);
        Add(accumTensor, accumTensor, inputTensor, common.tokenHiddenDim);
    }
}

#else
__aicore__ inline void AccumulateBf16ExpertSlotInput(bool applyWeight, const MoeStageCommonConfig& common,
                                                     TokenUnpermuteScratch& scratch, __ubuf__ bfloat16_t* dataInBf16,
                                                     int32_t localIdx, int32_t expertIdx, bool accumStarted)
{
    auto* accumUb = scratch.dataResFp32Tensor;
    auto* inputUb = dataInBf16;
    if (applyWeight) {
        float expertScale = scratch.topKWeightsTensor[localIdx * common.topK + expertIdx];
        if (accumStarted) {
            AccumulateBf16ExpertSlotVF<false, true>(accumUb, inputUb, expertScale, common.tokenHiddenDim);
        } else {
            AccumulateBf16ExpertSlotVF<true, true>(accumUb, inputUb, expertScale, common.tokenHiddenDim);
        }
    } else {
        if (accumStarted) {
            AccumulateBf16ExpertSlotVF<false, false>(accumUb, inputUb, 0.0f, common.tokenHiddenDim);
        } else {
            AccumulateBf16ExpertSlotVF<true, false>(accumUb, inputUb, 0.0f, common.tokenHiddenDim);
        }
    }
}

template <typename Fp8Type>
__aicore__ inline void AccumulateMxFp8ExpertSlot(bool applyWeight, const MoeStageCommonConfig& common,
                                                 TokenUnpermuteScratch& scratch, __ubuf__ bfloat16_t* dataInBf16,
                                                 int32_t localIdx, int32_t expertIdx, bool accumStarted)
{
    auto* tokenPtr = reinterpret_cast<__ubuf__ Fp8Type*>(dataInBf16);
    uint32_t dataBytes = Ops::Base::CeilAlign(common.tokenHiddenDim, static_cast<uint32_t>(ALIGN_256));
    auto* scalePtr = reinterpret_cast<__ubuf__ fp8_e8m0_t*>(tokenPtr + dataBytes);
    uint32_t scaleLen = Ops::Base::CeilDiv(common.tokenHiddenDim, static_cast<uint32_t>(MXFP_SCALE_GROUP_NUM));
    if (applyWeight) {
        float weight = scratch.topKWeightsTensor[localIdx * common.topK + expertIdx];
        if (accumStarted) {
            Mxfp8::AccumulateMxFp8VF<Fp8Type, false, true>(tokenPtr, scalePtr, scratch.dataResFp32Tensor, scaleLen,
                                                           common.tokenHiddenDim, weight);
        } else {
            Mxfp8::AccumulateMxFp8VF<Fp8Type, true, true>(tokenPtr, scalePtr, scratch.dataResFp32Tensor, scaleLen,
                                                          common.tokenHiddenDim, weight);
        }
    } else {
        if (accumStarted) {
            Mxfp8::AccumulateMxFp8VF<Fp8Type, false, false>(tokenPtr, scalePtr, scratch.dataResFp32Tensor, scaleLen,
                                                            common.tokenHiddenDim, 0.0f);
        } else {
            Mxfp8::AccumulateMxFp8VF<Fp8Type, true, false>(tokenPtr, scalePtr, scratch.dataResFp32Tensor, scaleLen,
                                                           common.tokenHiddenDim, 0.0f);
        }
    }
}

__aicore__ inline void ProcessMoeExpertSlot(uint8_t combineMode, bool applyWeight, const TokenUnpermuteConfig& context,
                                            const MoeStageCommonConfig& common, TokenUnpermuteScratch& scratch,
                                            __gm__ bfloat16_t* expandedX,
                                            const MegaMoeUnpermuteBufferConfig& bufferConfig, int32_t tokenIdx,
                                            int32_t localIdx, int32_t expertIdx, bool accumStarted)
{
    int32_t accumulationItemIdx = localIdx * static_cast<int32_t>(common.topK + common.sharedExpertNum) + expertIdx;
    int32_t inputBufferIdx = accumulationItemIdx % bufferConfig.inputBufferCount;
    TEventID event = static_cast<TEventID>(inputBufferIdx);
    __ubuf__ bfloat16_t* dataInBf16 = scratch.dataResTensor + (inputBufferIdx + 1) * bufferConfig.bf16SlotElementCount;
    uint64_t expertInputIndex = static_cast<uint64_t>(tokenIdx) * common.topK + expertIdx;
    PipeWait<PIPE_V, PIPE_MTE2>(event);
    if (combineMode == COMBINE_NO_QUANT) {
        CopyGmToUb(dataInBf16, expandedX + expertInputIndex * common.tokenHiddenDim,
                   common.tokenHiddenDim * sizeof(bfloat16_t));
        PipeNotify<PIPE_MTE2, PIPE_V>(event);
        PipeWait<PIPE_MTE2, PIPE_V>(event);
        AccumulateBf16ExpertSlotInput(applyWeight, common, scratch, dataInBf16, localIdx, expertIdx, accumStarted);
    } else {
        uint32_t quantTokenElementCount = context.quantTokenSizeBytes / sizeof(bfloat16_t);
        CopyGmToUb(dataInBf16, expandedX + expertInputIndex * quantTokenElementCount,
                   quantTokenElementCount * sizeof(bfloat16_t));
        PipeNotify<PIPE_MTE2, PIPE_V>(event);
        PipeWait<PIPE_MTE2, PIPE_V>(event);
        PipeNotify<PIPE_S, PIPE_V>(event);
        PipeWait<PIPE_S, PIPE_V>(event);
        if (combineMode == MXFP8_E4M3_COMM_QUANT) {
            AccumulateMxFp8ExpertSlot<fp8_e4m3fn_t>(applyWeight, common, scratch, dataInBf16, localIdx, expertIdx,
                                                    accumStarted);
        } else {
            AccumulateMxFp8ExpertSlot<fp8_e5m2_t>(applyWeight, common, scratch, dataInBf16, localIdx, expertIdx,
                                                  accumStarted);
        }
    }
    PipeNotify<PIPE_V, PIPE_MTE2>(event);
}
#endif

// 读回本 token 的 topK 目标卡号（专家→卡 = expertId / moeExpertPerRank）。
// topK≤32 有 host 校验；当前 token 的转换结果写入独立的 128B UB 区域。
__aicore__ inline void LoadTokenExpertRanks(const MoeStageCommonConfig& common, const Params& params, int32_t tokenIdx,
                                            __ubuf__ int32_t* expertRanksUb)
{
    __gm__ int32_t* topkIdsBase =
        reinterpret_cast<__gm__ int32_t*>(params.expertIdxGmAddr) + static_cast<uint64_t>(tokenIdx) * common.topK;
    for (int32_t k = 0; k < static_cast<int32_t>(common.topK); ++k) {
        const int32_t expertId = GmRead(topkIdsBase + k);
        // -1 不属于任何 rank，必须在整数除法前保留无效标记。
        *(expertRanksUb + k) = expertId == INVALID_TOPK_EXPERT_ID ?
                                   INVALID_TOPK_EXPERT_ID :
                                   expertId / static_cast<int32_t>(common.moeExpertPerRank);
    }
}

// canonical 槽判定：该槽是其目标卡在本 token topK 里的首个 k 才会到达（与生产卡 minTopkIdx 约定
// 一致）。返回 false = 该槽已并入同卡首槽、不会到达；sameRankCount 顺手数同卡命中数，tkw=0 下
// 决定该槽是否还需本端乘权（==1 是 PLAIN 行、发送端未乘；>=2 是合并行、发送端已按成员权重乘加）。
__aicore__ inline bool JudgeDedupCanonicalSlot(const __ubuf__ int32_t* expertRanksUb, int32_t topK, int32_t expertIdx,
                                               int32_t& sameRankCount)
{
    const int32_t currentRank = *(expertRanksUb + expertIdx);
    if (currentRank == INVALID_TOPK_EXPERT_ID) {
        sameRankCount = 0;
        return false;
    }
    sameRankCount = 1;
    for (int32_t otherIdx = 0; otherIdx < topK; ++otherIdx) {
        if (otherIdx != expertIdx && *(expertRanksUb + otherIdx) == currentRank) {
            if (otherIdx < expertIdx) {
                return false;
            }
            ++sameRankCount;
        }
    }
    return true;
}

// 累加一个 token 对应的全部 MoE 专家输入。
// combine 去重模式：生产卡已按卡合并（同卡多专家的贡献落在该卡首个 topk 槽、其余槽不再到达），
// 归属卡只累加 canonical 槽。
// 返回是否存在有效 MoE 路由，控制后续共享专家贡献。
__aicore__ inline bool AccumulateMoeExpertsForToken(uint8_t combineMode, bool topkWeightsPrefetch,
                                                    const TokenUnpermuteConfig& context,
                                                    const MoeStageCommonConfig& common, const Params& params,
                                                    TokenUnpermuteScratch& scratch, int32_t tokenIdx, int32_t localIdx,
                                                    __gm__ bfloat16_t* expandedX,
                                                    const MegaMoeUnpermuteBufferConfig& bufferConfig)
{
    const bool dedupCombineActive = IsCombineDedupOn(params.tilingData->compute.dedupMode);
    auto* expertRanksUb = scratch.expertRanksUb;
    if (dedupCombineActive) {
        LoadTokenExpertRanks(common, params, tokenIdx, expertRanksUb);
    }
    __gm__ int32_t* topkIdsBase =
        reinterpret_cast<__gm__ int32_t*>(params.expertIdxGmAddr) + static_cast<uint64_t>(tokenIdx) * common.topK;
    bool accumStarted = false;
    for (int32_t expertIdx = 0; expertIdx < static_cast<int32_t>(common.topK); ++expertIdx) {
        // 无效路由不会回传，读取返回槽之前跳过，避免消费未写入或上一轮残留的数据。
        const bool invalidRoute = dedupCombineActive ? *(expertRanksUb + expertIdx) == INVALID_TOPK_EXPERT_ID :
                                                       GmRead(topkIdsBase + expertIdx) == INVALID_TOPK_EXPERT_ID;
        if (invalidRoute) {
            continue;
        }
        int32_t sameRankCount = 1;
        if (dedupCombineActive &&
            !JudgeDedupCanonicalSlot(expertRanksUb, static_cast<int32_t>(common.topK), expertIdx, sameRankCount)) {
            continue; // 该槽不会到达（已并入同卡首槽）
        }
#if defined(MEGA_MOE_ARCH92_DEVICE)
        int32_t accumulationItemIdx = localIdx * static_cast<int32_t>(common.topK + common.sharedExpertNum) + expertIdx;
        int32_t inputBufferIdx = accumulationItemIdx % bufferConfig.inputBufferCount;
        TEventID event = static_cast<TEventID>(inputBufferIdx);
        __ubuf__ bfloat16_t* dataInBf16 =
            (scratch.dataResTensor + ((inputBufferIdx + 1) * bufferConfig.bf16SlotElementCount));
        __ubuf__ float* dataInFp32 = nullptr;
        {
            dataInFp32 = scratch.dataResFp32Tensor + (inputBufferIdx + 1) * bufferConfig.fp32SlotElementCount;
        }
        uint64_t expertInputIndex = static_cast<uint64_t>(tokenIdx) * common.topK + expertIdx;
        const uint32_t rowStrideElements = params.communication.layout.combineRowStrideBytes / sizeof(bfloat16_t);
        LoadMoeExpertInput(combineMode, context, common, scratch, expandedX, expertInputIndex, rowStrideElements, event,
                           dataInBf16, dataInFp32);
        const bool applyWeight = (!topkWeightsPrefetch) && (!dedupCombineActive || sameRankCount == 1);
        {
            PipeNotify<PIPE_S, PIPE_V>(event);
            PipeWait<PIPE_S, PIPE_V>(event);
            AccumulateExpertSlotInput(applyWeight, common, scratch, dataInFp32, localIdx, expertIdx, accumStarted);
        }
        accumStarted = true;
        PipeNotify<PIPE_V, PIPE_MTE2>(event);
#else
        const bool applyWeight = (!topkWeightsPrefetch) && (!dedupCombineActive || sameRankCount == 1);
        ProcessMoeExpertSlot(combineMode, applyWeight, context, common, scratch, expandedX, bufferConfig, tokenIdx,
                             localIdx, expertIdx, accumStarted);
        accumStarted = true;
#endif
    }
    if (!accumStarted) {
        // 全无效行输出 FP32 +0，避免使用上一 token 的累加结果。
#if defined(MEGA_MOE_ARCH92_DEVICE)
        LocalTensor<float> accum(TPosition::VECCALC, reinterpret_cast<uint64_t>(scratch.dataResFp32Tensor),
                                 common.tokenHiddenDim);
        Duplicate(accum, 0.0f, common.tokenHiddenDim);
#else
        FillUbVF<int32_t>(reinterpret_cast<__ubuf__ int32_t*>(scratch.dataResFp32Tensor), int32_t{0},
                          common.tokenHiddenDim);
#endif
    }
    return accumStarted;
}

// 逐个等待共享专家的 GMM2 结果就绪，累加当前 token 对应的全部共享专家输入。
template <uint32_t Gmm1TileM>
__aicore__ inline void AccumulateSharedExpertsForToken(const MoeStageCommonConfig& common, const Params& params,
                                                       TokenUnpermuteScratch& scratch, int32_t tokenIdx,
                                                       int32_t localIdx,
                                                       const MegaMoeUnpermuteBufferConfig& bufferConfig,
                                                       bool rowGroupConfirmed = false)
{
    const auto& workspace = params.workspace.layout;
    const auto& buffer = params.workspace.base;
    uint32_t tokenGroupIndex = static_cast<uint32_t>(tokenIdx) / Gmm1TileM;
    uint32_t tokenGroupCount = Ops::Base::CeilDiv(common.tokenNum, Gmm1TileM);
    uint64_t sharedExpertStride = static_cast<uint64_t>(tokenGroupCount) * INT_CACHELINE;
    uint32_t gmm2NTilesPerGroup = Ops::Base::CeilDiv(common.tokenHiddenDim, L1_TILE_N);
    __gm__ bfloat16_t* sharedResult = workspace.shared.gmm2Output.get_ptr<bfloat16_t>(buffer);
    for (uint32_t sharedExpertIdx = 0; sharedExpertIdx < common.sharedExpertNum; ++sharedExpertIdx) {
        __gm__ int32_t* counterAddr =
            GetCombineSyncCounterAddress(workspace.mte.sync.sharedGmm2Tiles.get_ptr<int32_t>(buffer) +
                                             static_cast<uint64_t>(sharedExpertIdx) * sharedExpertStride,
                                         tokenGroupIndex);
        if (!rowGroupConfirmed) {
            // 行组优先路径上，调用方已在行组循环顶部确认过本行组达标，且本批 token 全属该行组，
            // 计数又只增不减，故此处不再逐 token 重读。其余路径仍逐 token 各等一次。
            WaitUntilGmFlagEquals(counterAddr, static_cast<int32_t>(gmm2NTilesPerGroup));
        }

        int32_t accumulationItemIdx = localIdx * static_cast<int32_t>(common.topK + common.sharedExpertNum) +
                                      static_cast<int32_t>(common.topK + sharedExpertIdx);
        int32_t inputBufferIdx = accumulationItemIdx % bufferConfig.inputBufferCount;
        TEventID event = static_cast<TEventID>(inputBufferIdx);
        __ubuf__ bfloat16_t* dataInBf16 =
            (scratch.dataResTensor + ((inputBufferIdx + 1) * bufferConfig.bf16SlotElementCount));
        PipeWait<PIPE_V, PIPE_MTE2>(event);
        CopyGmToUb(dataInBf16,
                   (sharedResult +
                    ((static_cast<uint64_t>(sharedExpertIdx) * common.tokenNum + tokenIdx) * common.tokenHiddenDim)),
                   (common.tokenHiddenDim) * sizeof(bfloat16_t));
        PipeNotify<PIPE_MTE2, PIPE_V>(event);
        PipeWait<PIPE_MTE2, PIPE_V>(event);
        PipeNotify<PIPE_S, PIPE_V>(event);
        PipeWait<PIPE_S, PIPE_V>(event);
#if defined(MEGA_MOE_ARCH92_DEVICE)
        __ubuf__ float* dataInFp32 =
            scratch.dataResFp32Tensor + (inputBufferIdx + 1) * bufferConfig.fp32SlotElementCount;
        {
            LocalTensor<float> dst(TPosition::VECCALC, reinterpret_cast<uint64_t>(dataInFp32), common.tokenHiddenDim);
            LocalTensor<bfloat16_t> src(TPosition::VECCALC, reinterpret_cast<uint64_t>(dataInBf16),
                                        common.tokenHiddenDim);
            Cast(dst, src, RoundMode::CAST_NONE, common.tokenHiddenDim);
        }

        {
            LocalTensor<float> dst(TPosition::VECCALC, reinterpret_cast<uint64_t>(scratch.dataResFp32Tensor),
                                   common.tokenHiddenDim);
            LocalTensor<float> rhs(TPosition::VECCALC, reinterpret_cast<uint64_t>(dataInFp32), common.tokenHiddenDim);
            Add(dst, dst, rhs, common.tokenHiddenDim);
        }

#else
        AccumulateBf16ExpertSlotVF<false, false>(scratch.dataResFp32Tensor, dataInBf16, 0.0f, common.tokenHiddenDim);
#endif
        PipeNotify<PIPE_V, PIPE_MTE2>(event);
    }
}

template <typename TopkWeightsType, uint32_t Gmm1TileM>
__aicore__ inline void ProcessTokenUnpermuteBatch(uint8_t combineMode, bool topkWeightsPrefetch,
                                                  const TokenUnpermuteConfig& context,
                                                  const MoeStageCommonConfig& common, const Params& params,
                                                  TokenUnpermuteScratch& scratch,
                                                  const MegaMoeUnpermuteBufferConfig& bufferConfig,
                                                  __gm__ bfloat16_t* expandedX, __gm__ bfloat16_t* output,
                                                  int32_t jobOffset, int32_t batchTokenOffset, int32_t batchTokenCount,
                                                  TEventID outputBufferEvent, bool rowGroupConfirmed = false)
{
    if (!topkWeightsPrefetch) {
        LoadTokenUnpermuteWeights<TopkWeightsType>(common, params, scratch, jobOffset, batchTokenOffset,
                                                   batchTokenCount);
    }
    for (int32_t bufferIdx = 0; bufferIdx < bufferConfig.inputBufferCount; ++bufferIdx) {
        PipeNotify<PIPE_V, PIPE_MTE2>(static_cast<TEventID>(bufferIdx));
    }
    for (int32_t localIdx = 0; localIdx < batchTokenCount; ++localIdx) {
        int32_t tokenIdx = jobOffset + batchTokenOffset + localIdx;
        if (AccumulateMoeExpertsForToken(combineMode, topkWeightsPrefetch, context, common, params, scratch, tokenIdx,
                                         localIdx, expandedX, bufferConfig)) {
            AccumulateSharedExpertsForToken<Gmm1TileM>(common, params, scratch, tokenIdx, localIdx, bufferConfig,
                                                       rowGroupConfirmed);
        }
        PipeWait<PIPE_MTE3, PIPE_V>(outputBufferEvent);
#if defined(MEGA_MOE_ARCH92_DEVICE)
        {
            LocalTensor<bfloat16_t> dst(TPosition::VECCALC, reinterpret_cast<uint64_t>(scratch.dataResTensor),
                                        common.tokenHiddenDim);
            LocalTensor<float> src(TPosition::VECCALC, reinterpret_cast<uint64_t>(scratch.dataResFp32Tensor),
                                   common.tokenHiddenDim);
            Cast(dst, src, RoundMode::CAST_RINT, common.tokenHiddenDim);
        }
#else
        CastFp32ToBf16VF(scratch.dataResTensor, scratch.dataResFp32Tensor, common.tokenHiddenDim);
#endif
        PipeFence<PIPE_V, PIPE_MTE3, SYNC_EVENT_ID3>();
        CopyUbToGm((output + (static_cast<uint64_t>(tokenIdx) * common.tokenHiddenDim)), scratch.dataResTensor,
                   (common.tokenHiddenDim) * sizeof(bfloat16_t));
        PipeNotify<PIPE_MTE3, PIPE_V>(outputBufferEvent);
    }
    for (int32_t bufferIdx = 0; bufferIdx < bufferConfig.inputBufferCount; ++bufferIdx) {
        PipeWait<PIPE_V, PIPE_MTE2>(static_cast<TEventID>(bufferIdx));
    }
}

/*
 * 构造 Unpermute 使用的 UB 视图，并返回当前 AIV 对应的 buffer 配置（普通/wave/a8w4 编排共用）。
 * UB 从地址 0 起按下列顺序连续排布（N = inputBufferCount，每段起点=上一段末尾）：
 *   [dataRes    ] (N+1) 个 bf16 槽 × bf16SlotElementCount —— 累加结果 bf16 输出
 *   [dataResFp32] 1 个 fp32 累加槽；仅 Arch92 另有 N 个 fp32 输入临时槽
 *   [topKWeights] topKWeightsBufferBytes —— 本批 token 的 topk 权重（fp32）
 *   [权重转换区 ] 仅 TopkWeightsType==bf16 时存在（topKWeightsConversionBufferBytes）
 *   [bf16Scale  ] 仅 Arch92 量化 combine 时存在，Align32(ceil(H/32)·2B·扩展系数)
 *   [fp32Scale  ] 仅 Arch92 量化 combine 时存在，Align32(ceil(H/32)·4B·扩展系数)
 *   [expertRanks] 当前 token 的 topK 目标卡号，固定预留 128B，仅 Combine 去重时读写
 */
template <typename TopkWeightsType>
__aicore__ inline MegaMoeUnpermuteBufferConfig CreateTokenUnpermuteBuffers(uint8_t combineMode,
                                                                           const TokenUnpermuteConfig& context,
                                                                           uint32_t tokenHiddenDim,
                                                                           TokenUnpermuteScratch& scratch)
{
    MegaMoeUnpermuteBufferConfig bufferConfig = context.job.jobIndex < context.fullTokenChunkJobCount ?
                                                    context.fullTokenChunkConfig :
                                                    context.tailTokenChunkConfig;

#if defined(MEGA_MOE_ARCH92_DEVICE)
    uint32_t bf16ScaleBufAlign = 0U;
    uint32_t fp32ScaleBufAlign = 0U;
    if (combineMode != COMBINE_NO_QUANT) {
        uint32_t scaleNum = Ops::Base::CeilDiv(tokenHiddenDim, static_cast<uint32_t>(ALIGN_32));
        bf16ScaleBufAlign = Ops::Base::CeilAlign(
            scaleNum * static_cast<uint32_t>(sizeof(bfloat16_t)) * static_cast<uint32_t>(DEQUANT_BF16_SCALE_EXPANSION),
            static_cast<uint32_t>(ALIGN_32));
        fp32ScaleBufAlign = Ops::Base::CeilAlign(
            scaleNum * static_cast<uint32_t>(sizeof(float)) * static_cast<uint32_t>(DEQUANT_FP32_SCALE_EXPANSION),
            static_cast<uint32_t>(ALIGN_32));
    }
#endif

    uint32_t bf16SlotBytes = bufferConfig.bf16SlotElementCount * sizeof(bfloat16_t);
    uint32_t fp32SlotBytes = bufferConfig.fp32SlotElementCount * sizeof(float);
    uint32_t dataResBufBytes = (bufferConfig.inputBufferCount + 1) * bf16SlotBytes;
#if defined(MEGA_MOE_ARCH92_DEVICE)
    uint32_t dataResFp32BufBytes = (bufferConfig.inputBufferCount + 1) * fp32SlotBytes;
#else
    uint32_t dataResFp32BufBytes = fp32SlotBytes;
#endif
    uint32_t dataResAddr = 0U;
    scratch.dataResTensor = reinterpret_cast<__ubuf__ bfloat16_t*>(dataResAddr);
    uint32_t dataResFp32Addr = dataResAddr + dataResBufBytes;
    scratch.dataResFp32Tensor = reinterpret_cast<__ubuf__ float*>(dataResFp32Addr);
    uint32_t tempAddr = dataResFp32Addr + dataResFp32BufBytes;

    scratch.topKWeightsTensor = reinterpret_cast<__ubuf__ float*>(tempAddr);
    tempAddr += bufferConfig.topKWeightsBufferBytes;
    if constexpr (Std::IsSame<TopkWeightsType, bfloat16_t>::value) {
        scratch.topKWeightsBf16Tensor = reinterpret_cast<__ubuf__ bfloat16_t*>(tempAddr);
        tempAddr += bufferConfig.topKWeightsConversionBufferBytes;
    }
#if defined(MEGA_MOE_ARCH92_DEVICE)
    if (combineMode != COMBINE_NO_QUANT) {
        scratch.bf16ScaleTensor = reinterpret_cast<__ubuf__ bfloat16_t*>(tempAddr);
        tempAddr += bf16ScaleBufAlign;
        scratch.fp32ScaleTensor = reinterpret_cast<__ubuf__ float*>(tempAddr);
        tempAddr += fp32ScaleBufAlign;
    }
#endif
    scratch.expertRanksUb = reinterpret_cast<__ubuf__ int32_t*>(tempAddr);
    return bufferConfig;
}
// 等一个行组的共享后一级计数达标。目标值与地址算法与逐组等待处相同，
// 由聚合主循环按行组推进时调用，使本行组达标即可开始处理、不必等全卡尾串收工。
template <uint32_t Gmm1TileM>
__aicore__ inline void WaitSharedExpertRowGroupReady(const MoeStageCommonConfig& common, const Params& params,
                                                     uint32_t rowGroup)
{
    if (common.sharedExpertNum == 0U) {
        return;
    }
    const auto& workspace = params.workspace.layout;
    const auto& buffer = params.workspace.base;
    __gm__ int32_t* base = workspace.mte.sync.sharedGmm2Tiles.template get_ptr<int32_t>(buffer);
    if (base == nullptr) {
        return;
    }
    uint32_t tokenGroupCount = Ops::Base::CeilDiv(common.tokenNum, Gmm1TileM);
    uint64_t sharedExpertStride = static_cast<uint64_t>(tokenGroupCount) * INT_CACHELINE;
    uint32_t gmm2NTilesPerGroup = Ops::Base::CeilDiv(common.tokenHiddenDim, L1_TILE_N);
    for (uint32_t sharedExpertIdx = 0; sharedExpertIdx < common.sharedExpertNum; ++sharedExpertIdx) {
        WaitUntilGmFlagEquals(
            GetCombineSyncCounterAddress(base + static_cast<uint64_t>(sharedExpertIdx) * sharedExpertStride, rowGroup),
            static_cast<int32_t>(gmm2NTilesPerGroup));
    }
}

// 执行当前 token 分区的完整 Unpermute 流水。
template <typename TopkWeightsType, uint32_t Gmm1TileM>
__aicore__ inline void UnpermuteTokens(uint8_t combineMode, bool topkWeightsPrefetch,
                                       const TokenUnpermuteConfig& context, const MoeStageCommonConfig& common,
                                       const Params& params, TokenUnpermuteScratch& scratch,
                                       const MegaMoeUnpermuteBufferConfig& bufferConfig, bool rowGroupFirst,
                                       uint32_t coresPerGroupHint)
{
    const auto& peermem = params.communication.layout;
    const auto& commBuffer = params.communication.base;
    if constexpr (g_coreType == AIC) {
        return;
    }
    __gm__ bfloat16_t* expandedX = peermem.combineSend.template get_ptr<bfloat16_t>(commBuffer);
    __gm__ bfloat16_t* output = reinterpret_cast<__gm__ bfloat16_t*>(params.y2GmAddr);

    constexpr TEventID outputBufferEvent = EVENT_ID0;
    PipeNotify<PIPE_MTE3, PIPE_V>(outputBufferEvent);
    if (rowGroupFirst) {
        // 命中实测形状族：外层按行组推进，等该行组计数达标后只处理本核在该行组内的那一份。
        // 分工用的还是上面那个函数，只换总量入参；各行组内覆盖且不重叠、行组并集为全部 token。
        uint32_t rowGroupCount = Ops::Base::CeilDiv(common.tokenNum, Gmm1TileM);
        // 聚合分工粒度：非 0 时每个行组只由 coresPerGroup 个核处理、每核取一整批，核按行组号轮转
        // （周期＝聚合核数÷粒度，核与行组对周期同余才处理它）。为 0 或不能整除时退回细分。
        uint32_t coresPerGroup = coresPerGroupHint;
        // 细分（粒度 0 或不能整除而退回）时跳过组内逐 token 重读；粗分工时照旧逐 token 重读。
        // 两种分法下跳过都是安全的（循环顶部已确认本行组、本批 token 全属该行组、计数只增不减），
        // 此处按实测取最优：粗分工搭配重读更快。
        const bool fineFallback = (coresPerGroup == 0U || context.job.totalJobs % coresPerGroup != 0U);
        if (fineFallback) {
            coresPerGroup = context.job.totalJobs;
        }
        const uint32_t groupPeriod = context.job.totalJobs / coresPerGroup;
        const uint32_t myPhase = context.job.jobIndex % groupPeriod;
        const uint32_t myShareIdx = context.job.jobIndex / groupPeriod;
        for (uint32_t rowGroup = 0; rowGroup < rowGroupCount; ++rowGroup) {
            if (rowGroup % groupPeriod != myPhase) {
                continue; // 本核不处理该行组：不等它的计数、不处理它的 token
            }
            uint32_t groupStart = rowGroup * Gmm1TileM;
            uint32_t groupCount = common.tokenNum - groupStart < Gmm1TileM ? common.tokenNum - groupStart : Gmm1TileM;
            WaitSharedExpertRowGroupReady<Gmm1TileM>(common, params, rowGroup);
            WorkRange own = TilingByJobContext(groupCount, myShareIdx, coresPerGroup, 1U);
            if (own.count == 0U) {
                continue; // 本核在该行组内无份额（token 数少于核数时出现）
            }
            int32_t groupJobLen = static_cast<int32_t>(own.count);
            int32_t groupJobOffset = static_cast<int32_t>(groupStart + own.start);
            for (int32_t batchTokenOffset = 0; batchTokenOffset < groupJobLen;
                 batchTokenOffset += bufferConfig.tokensPerBatch) {
                int32_t batchTokenCount = batchTokenOffset + bufferConfig.tokensPerBatch > groupJobLen ?
                                              groupJobLen - batchTokenOffset :
                                              bufferConfig.tokensPerBatch;
                ProcessTokenUnpermuteBatch<TopkWeightsType, Gmm1TileM>(
                    combineMode, topkWeightsPrefetch, context, common, params, scratch, bufferConfig, expandedX, output,
                    groupJobOffset, batchTokenOffset, batchTokenCount, outputBufferEvent, fineFallback);
            }
        }
        PipeWait<PIPE_MTE3, PIPE_V>(outputBufferEvent);
        return;
    }
    // 原分法的份额只有非行组优先路径才用；行组优先路径按行组内分法自行取份额，
    // 故这次计算与空份返回放在此处，避免 token 数少于聚合核数时提前返回漏掉行组内的份额。
    WorkRange tokenRange = TilingByJobContext(common.tokenNum, context.job.jobIndex, context.job.totalJobs, 1U);
    if (tokenRange.count == 0U) {
        PipeWait<PIPE_MTE3, PIPE_V>(outputBufferEvent);
        return;
    }
    int32_t jobLen = static_cast<int32_t>(tokenRange.count);
    int32_t jobOffset = static_cast<int32_t>(tokenRange.start);
    for (int32_t batchTokenOffset = 0; batchTokenOffset < jobLen; batchTokenOffset += bufferConfig.tokensPerBatch) {
        int32_t batchTokenCount = batchTokenOffset + bufferConfig.tokensPerBatch > jobLen ? jobLen - batchTokenOffset :
                                                                                            bufferConfig.tokensPerBatch;
        ProcessTokenUnpermuteBatch<TopkWeightsType, Gmm1TileM>(
            combineMode, topkWeightsPrefetch, context, common, params, scratch, bufferConfig, expandedX, output,
            jobOffset, batchTokenOffset, batchTokenCount, outputBufferEvent);
    }
    PipeWait<PIPE_MTE3, PIPE_V>(outputBufferEvent);
}

} // namespace MegaMoeImpl

#endif // MEGA_MOE_UNPERMUTE_H
