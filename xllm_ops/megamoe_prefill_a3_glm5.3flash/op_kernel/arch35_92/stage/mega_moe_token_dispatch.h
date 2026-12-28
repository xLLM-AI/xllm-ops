/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_TOKEN_DISPATCH_H
#define MEGA_MOE_TOKEN_DISPATCH_H

#include "../common/mega_moe_sync.h"
#include "mega_moe_expert_count.h"
#include "../common/mega_moe_utils.h"
#include "../common/mega_moe_copy.h"
#include "mega_moe_token_quant.h"
#include "mega_moe_token_dedup.h"

namespace MegaMoeImpl {

using namespace AscendC;

// Token Dispatch 的阶段私有配置。任务分工(BlockJobContext)与 count 槽位(BlockWorkspaceContext)
// 与 GMM 阶段共用编排层的同一份实例，不在此重复持有。
struct TokenDispatchConfig {
    uint64_t maxOutputSize;
    MegaMoeDispatchBufferConfig bufferConfig;
    uint64_t routeIndexAlignSize;
    uint64_t quantWinOffset;
    uint32_t quantTokenAlignBytes;
    uint32_t quantScaleAlignBytes;
    uint32_t quantTokenScaleAlignBytes;
    DedupConfig dedup;      // dedupMode==0 时所有去重字段为空，走基线路径
    uint32_t rowInterleave; // 专家内源行交织开关；见 CalcRowInterleaveEnable
};

template <typename ActivationType>
struct TokenDispatchScratch {
    __gm__ int32_t* expertRecvCountsGm = nullptr;
    __gm__ int32_t* cumsumGm = nullptr;
    TopkIndexUbView validTopkIndexTensor;
    __ubuf__ int32_t* cumsumInfoTensor = nullptr;
    uint32_t copyTmpBaseAddr;
    __ubuf__ int32_t* metaInfoTensor = nullptr;
    __ubuf__ int32_t* expertTokenNumsOutTensor = nullptr;
    int64_t recvTokenDataBytes; // 单个 token 有效数据的字节数，不含 scale、路由权重及填充。
    int64_t revScaleElemCnt;
    // 去重暂存区动态基址：紧跟 dispatch 固定 UB 区尾（host 已按 DEDUP_DISPATCH_UB_RESERVE_BYTES 预留）。
    uint32_t dedupUbBaseAddr = 0U;
};

// 当前物理 AIV1 在单个专家内负责的左闭右开 row 区间。
struct ExpertDispatchCoreRange {
    uint32_t expertGlobalRowBegin;
    uint32_t localExpertRowBegin;
    uint32_t localExpertRowEnd;
    uint64_t paddedExpertRowBegin = 0U;
};

// 基线 dispatch 落地目标的 GM 视图集合（按段起始行 rowDstOffset 偏置）。
template <typename ActivationType, typename QuantScaleType>
struct DispatchCopyTargets {
    __gm__ ActivationType* remoteRank = nullptr;
    __gm__ ActivationType* tokenRev = nullptr;
    __gm__ QuantScaleType* scaleRev = nullptr;
    __gm__ int32_t* metaInfo = nullptr;
    __gm__ int32_t* revWeights = nullptr;
};

// 单个 source rank 在当前专家内的行数：cumsum 相邻差。
template <typename ActivationType>
__aicore__ inline int32_t GetDispatchRankRowCount(const TokenDispatchScratch<ActivationType>& scratch,
                                                  uint32_t prefixBase, int32_t rankIdx)
{
    const uint32_t cumsumIdx = prefixBase + static_cast<uint32_t>(rankIdx);
    const uint32_t rowEnd = static_cast<uint32_t>(scratch.cumsumInfoTensor[cumsumIdx]);
    const uint32_t rowBegin = cumsumIdx == 0U ? 0U : static_cast<uint32_t>(scratch.cumsumInfoTensor[cumsumIdx - 1U]);
    return static_cast<int32_t>(rowEnd - rowBegin);
}

// 负数按 0 处理的向上取整，用于把行区间边界换算成整步的 ordinal 边界。
__aicore__ inline int32_t CeilDivNonNegative(int32_t value, int32_t divisor)
{
    return value > 0 ? (value + divisor - 1) / divisor : 0;
}

// 交织分支按源卡展开到栈上数组 ranksBefore[]，本常量是该数组的定长，
// 即交织路径自身能展开的源卡数上界，不是算子支持的 EP 卡数上限
// （算子本身支持更大卡数，超过本上界时交织关闭、走原连续布局，见 CalcRowInterleaveEnable）。
// 取 64 是栈空间与覆盖面的折中：再大需改用动态分配或分段展开。
constexpr int32_t MAX_DISPATCH_RANK_COUNT = 64;

/* 专家内源行交织准入。
 * 开：全局专家 128 ∧ h 4096 ∧ 每卡 token ∈ {2048, 4096, ≥8192} ∧ 卡数 ≤ 上界 ∧ 去重关 ∧ 预取关。
 * 关的理由各不同：全局专家 192 的形状实测为负收益；其余档位未实测，一律走原连续布局以保证零劣化；
 * 去重与预取两种情形是正确性约束，见下方分支注释。
 * 判据只读静态 tiling 字段，同一窗口各次调用行为恒定。
 */
__aicore__ inline uint32_t CalcRowInterleaveEnable(int64_t numMaxTokensPerRank, int64_t globalExpertCount, int64_t h,
                                                   int64_t rankCount, uint32_t dedupMode, bool topkWeightsPrefetch)
{
    // 去重或 topk 权重预取开启时一律不启用交织：去重侧的权重段读端按稠密行号连续定位
    // （LoadDedupMergeWeightBits 用 desc 的 lastRow × 对齐字节），与交织散布的写出行号不配对；
    // 预取开启时权重段的写读条件本身也不配对。两种情形均退回上游连续布局（已实机验过精度全过）。
    if (IsCombineDedupOn(dedupMode) || IsServerCombineDedupOn(dedupMode) || topkWeightsPrefetch) {
        return 0U;
    }
    // 交织路径按源卡展开并用固定上界的栈上数组，卡数超上界时一律关闭、走原连续布局。
    if (rankCount > MAX_DISPATCH_RANK_COUNT) {
        return 0U;
    }
    constexpr int64_t ROW_INTERLEAVE_TOKENS_SMALL = 2048;
    constexpr int64_t ROW_INTERLEAVE_TOKENS_MID = 4096;
    constexpr int64_t ROW_INTERLEAVE_TOKENS_LARGE_MIN = 8192;
    if (globalExpertCount != 128 || h != 4096) {
        return 0U;
    }
    // 只开实测过的档位：每卡 2048 / 4096 / ≥8192；其余（含 1024 与 2048~8192 之间的非实测值）一律关闭。
    return (numMaxTokensPerRank == ROW_INTERLEAVE_TOKENS_SMALL || numMaxTokensPerRank == ROW_INTERLEAVE_TOKENS_MID ||
            numMaxTokensPerRank >= ROW_INTERLEAVE_TOKENS_LARGE_MIN) ?
               1U :
               0U;
}

// 由 tiling/peermem/quant 配置装配 Token Dispatch 阶段配置（普通与 wave 编排模板共用）。
__aicore__ inline TokenDispatchConfig CreateTokenDispatchConfig(const Params& params,
                                                                const QuantProcessConfig& quantProcessConfig)
{
    const auto& peermem = params.communication.layout;
    uint64_t quantWinOffset = static_cast<uint64_t>(peermem.quantTokenScale.offsetBytes);
    return {.maxOutputSize = static_cast<uint64_t>(params.tilingData->compute.maxOutputSize),
            .bufferConfig = params.tilingData->dispatchBufferConfig,
            .routeIndexAlignSize = static_cast<uint64_t>(CalcDispatchRouteIndexAlignSize(params.tilingData->compute)),
            .quantWinOffset = quantWinOffset,
            .quantTokenAlignBytes = quantProcessConfig.quantTokenAlignBytes,
            .quantScaleAlignBytes = quantProcessConfig.quantScaleAlignBytes,
            .quantTokenScaleAlignBytes = quantProcessConfig.quantTokenScaleAlignBytes,
            .dedup = CreateDedupConfig(params),
            .rowInterleave = CalcRowInterleaveEnable(
                static_cast<int64_t>(params.tilingData->compute.numMaxTokensPerRank),
                params.tilingData->compute.moeExpertPerRank * params.tilingData->compute.epWorldSize,
                params.tilingData->compute.h, static_cast<int64_t>(params.tilingData->compute.epWorldSize),
                params.tilingData->compute.dedupMode, params.tilingData->isTopkWeightsPrefetch)};
}

template <typename ActivationType>
__aicore__ inline __ubuf__ ActivationType* GetDispatchCopyBuffer(const TokenDispatchConfig& context,
                                                                 const TokenDispatchScratch<ActivationType>& scratch,
                                                                 int32_t bufferIdx)
{
    return reinterpret_cast<__ubuf__ ActivationType*>(scratch.copyTmpBaseAddr + static_cast<uint32_t>(bufferIdx) *
                                                                                    context.quantTokenScaleAlignBytes);
}

template <bool IsBufferReuse, typename ActivationType>
__aicore__ inline void FetchDispatchTokenAndMetaInfo(bool topkWeightsPrefetch, const TokenDispatchConfig& context,
                                                     const Params& params,
                                                     TokenDispatchScratch<ActivationType>& scratch, int32_t bufferIdx,
                                                     int32_t topkIndex, int32_t remoteRankIdx,
                                                     __gm__ ActivationType* remoteRecordsGm)
{
    TEventID eventId = static_cast<TEventID>(bufferIdx);
    __ubuf__ ActivationType* copyTmpTensor = GetDispatchCopyBuffer(context, scratch, bufferIdx);
    int32_t tokenIndex = topkIndex / static_cast<int32_t>(params.tilingData->compute.topK);
    uint64_t remoteCopyOffset =
        static_cast<uint64_t>(tokenIndex) * static_cast<uint64_t>(context.quantTokenScaleAlignBytes);
    if constexpr (IsBufferReuse) {
        PipeWait<PIPE_MTE3, PIPE_MTE2>(eventId);
    }
    CopyGmToUb(copyTmpTensor, reinterpret_cast<__gm__ uint8_t*>(remoteRecordsGm) + remoteCopyOffset,
               context.quantTokenScaleAlignBytes);
    PipeNotify<PIPE_MTE2, PIPE_MTE3>(eventId);

    if constexpr (IsBufferReuse) {
        PipeWait<PIPE_MTE3, PIPE_S>(eventId);
    }
    scratch.metaInfoTensor[bufferIdx * INT32_PER_256B + RANK_ID] = remoteRankIdx;
    scratch.metaInfoTensor[bufferIdx * INT32_PER_256B + TOKEN_ID] = tokenIndex;
    // 记录的第 5 个 int32（下标 4，记录共 8 个、0~3 已占、4~7 原先无人读写）存本核算出的
    // 原始展平路由下标。Combine 侧直接用它定位回写行，省掉逐行「读两字段 + 重建下标」。
    // 下标 4 必须与读取端严格配对；条件两端同式，读端另加「仅普通 Wave」。
    if (IsFlatRouteIndexReuseShape(params)) {
        scratch.metaInfoTensor[bufferIdx * INT32_PER_256B + 4U] = topkIndex;
    }
    scratch.metaInfoTensor[(bufferIdx * INT32_PER_256B) + (TOPK_INDEX)] =
        topkIndex % static_cast<int32_t>(params.tilingData->compute.topK);
    // 事件分叉与 Store 侧的消费条件同式：记录带权重段（topk 提前乘权或 tkw=0 combine 去重）时
    // Store 要标量读权重，走 MTE2_S；否则直接放行 S_MTE3。
    if (topkWeightsPrefetch || IsCombineDedupOn(params.tilingData->compute.dedupMode)) {
        PipeNotify<PIPE_MTE2, PIPE_S>(eventId);
    } else {
        PipeNotify<PIPE_S, PIPE_MTE3>(eventId);
    }
}

// copyIdx 同时是段内目标行号：三个调用点的 ring 排空顺序保证写出行与匹配序恒一一对应。
template <typename ActivationType, typename QuantScaleType>
__aicore__ inline void StoreDispatchTokenAndMetaInfo(bool topkWeightsPrefetch, const TokenDispatchConfig& context,
                                                     const Params& params,
                                                     TokenDispatchScratch<ActivationType>& scratch, int32_t bufferIdx,
                                                     __gm__ ActivationType* recvDataGm,
                                                     __gm__ QuantScaleType* recvScaleGm, __gm__ int32_t* metadataGm,
                                                     __gm__ int32_t* recvWeightsGm, int32_t copyStartIdx,
                                                     int32_t copyIdx, int32_t dstStride = 1)
{
    TEventID eventId = static_cast<TEventID>(bufferIdx);
    PipeWait<PIPE_MTE2, PIPE_MTE3>(eventId);
    __ubuf__ ActivationType* tokenScaleBuffer = GetDispatchCopyBuffer(context, scratch, bufferIdx);
    // void 表示报文没有 scale 段，仅搬运 token 和可选路由权重。
    __ubuf__ QuantScaleType* scaleBuffer = nullptr;
    if constexpr (!Std::IsSame<QuantScaleType, void>::value) {
        scaleBuffer = reinterpret_cast<__ubuf__ QuantScaleType*>(reinterpret_cast<__ubuf__ uint8_t*>(tokenScaleBuffer) +
                                                                 context.quantTokenAlignBytes);
    }
    if (topkWeightsPrefetch || IsCombineDedupOn(params.tilingData->compute.dedupMode)) {
        PipeWait<PIPE_MTE2, PIPE_S>(eventId);
        const uint32_t weightOffsetInElements =
            (context.quantTokenAlignBytes + context.quantScaleAlignBytes) / sizeof(ActivationType);
        auto* weightBitsTensor = reinterpret_cast<__ubuf__ int32_t*>(tokenScaleBuffer + weightOffsetInElements);
        int32_t topkIndex = static_cast<int32_t>(scratch.validTopkIndexTensor.Read(copyStartIdx + copyIdx));
        int32_t weightBits =
            weightBitsTensor[static_cast<uint32_t>(topkIndex % static_cast<int32_t>(params.tilingData->compute.topK))];
        scratch.metaInfoTensor[(bufferIdx * INT32_PER_256B) + (WEIGHT_INDEX)] = weightBits;
        PipeNotify<PIPE_S, PIPE_MTE3>(eventId);
        // dc 单开（combine 去重 + dispatch 去重关）时本路径是唯一落地入口：每行把整 token
        // 权重段落到自己的 revWeights 槽，供 merge 在 LAST 行一次连续读回乘权。
        if (!topkWeightsPrefetch) {
            if (IsCombineDedupOn(params.tilingData->compute.dedupMode)) {
                const uint32_t topK = static_cast<uint32_t>(params.tilingData->compute.topK);
                const uint32_t weightAlignInt32 =
                    Ops::Base::CeilAlign(topK * static_cast<uint32_t>(sizeof(float)), static_cast<uint32_t>(ALIGN_32)) /
                    static_cast<uint32_t>(sizeof(int32_t));
                CopyUbToGm((recvWeightsGm +
                            (static_cast<uint64_t>(copyIdx) * static_cast<uint64_t>(dstStride) * weightAlignInt32)),
                           weightBitsTensor, topK * static_cast<uint32_t>(sizeof(float)));
            }
        }
    }
    auto* recvDataBytes = reinterpret_cast<__gm__ uint8_t*>(recvDataGm);
    CopyUbToGm(recvDataBytes + static_cast<int64_t>(copyIdx) * dstStride * scratch.recvTokenDataBytes, tokenScaleBuffer,
               static_cast<uint16_t>(scratch.recvTokenDataBytes));
    if constexpr (!Std::IsSame<QuantScaleType, void>::value) {
        CopyUbToGm((recvScaleGm + (static_cast<int64_t>(copyIdx) * dstStride * scratch.revScaleElemCnt)), scaleBuffer,
                   static_cast<uint16_t>(scratch.revScaleElemCnt * sizeof(QuantScaleType)));
    }
    PipeWait<PIPE_S, PIPE_MTE3>(eventId);
    CopyUbToGm((metadataGm + (static_cast<int64_t>(copyIdx) * dstStride * INT32_PER_256B)),
               (scratch.metaInfoTensor + (bufferIdx * INT32_PER_256B)), (INT32_PER_256B) * sizeof(int32_t));
    PipeNotify<PIPE_MTE3, PIPE_MTE2>(eventId);
    PipeNotify<PIPE_MTE3, PIPE_S>(eventId);
}

template <typename ActivationType, typename QuantScaleType>
__aicore__ inline DispatchCopyTargets<ActivationType, QuantScaleType> CreateDispatchCopyTargets(
    bool topkWeightsPrefetch, const TokenDispatchConfig& context, const Params& params, GM_ADDR* winRankAddr,
    const TokenDispatchScratch<ActivationType>& scratch, int32_t rowDstOffset, int32_t remoteRankIdx,
    uint64_t physicalRowOffset)
{
    const auto& workspace = params.workspace.layout;
    const auto& buffer = params.workspace.base;
    DispatchCopyTargets<ActivationType, QuantScaleType> targets;
    targets.tokenRev = reinterpret_cast<__gm__ ActivationType*>(workspace.routed.gmm1Input.data.get_ptr(buffer) +
                                                                physicalRowOffset * scratch.recvTokenDataBytes);
    if constexpr (!Std::IsSame<QuantScaleType, void>::value) {
        targets.scaleRev = reinterpret_cast<__gm__ QuantScaleType*>(workspace.routed.gmm1Input.scale.get_ptr(buffer) +
                                                                    physicalRowOffset * scratch.revScaleElemCnt *
                                                                        sizeof(QuantScaleType));
    }
    targets.remoteRank = reinterpret_cast<__gm__ ActivationType*>(winRankAddr[remoteRankIdx] + context.quantWinOffset);
    targets.metaInfo = reinterpret_cast<__gm__ int32_t*>(workspace.routing.receivedTokenMetadata.get_ptr(buffer) +
                                                         rowDstOffset * INT32_PER_256B * sizeof(int32_t));
    // tkw=0 的 combine 去重且 dispatch 去重未开（dc 单开）：本基线路径是唯一落地入口，每行把
    // 整 token 权重段写到自己的 revWeights 槽（merge 在 LAST 行上读，LAST 行也经本路径写过）。
    // full 模式走 DispatchOwnedExpertRowsDedup/StoreDedupEntry，由那边写 LAST 槽，与此互斥。
    if (!topkWeightsPrefetch) {
        if (IsCombineDedupOn(params.tilingData->compute.dedupMode)) {
            uint32_t weightAlignInt32 = Ops::Base::CeilAlign(static_cast<uint32_t>(params.tilingData->compute.topK) *
                                                                 static_cast<uint32_t>(sizeof(float)),
                                                             static_cast<uint32_t>(ALIGN_32)) /
                                        static_cast<uint32_t>(sizeof(int32_t));
            targets.revWeights = reinterpret_cast<__gm__ int32_t*>(workspace.routing.tokenWeights.get_ptr(buffer) +
                                                                   static_cast<uint64_t>(rowDstOffset) *
                                                                       weightAlignInt32 * sizeof(int32_t));
        }
    }
    return targets;
}

template <typename ActivationType, typename QuantScaleType>
__aicore__ inline void CopyTokensAndMetaForDispatch(bool topkWeightsPrefetch, const TokenDispatchConfig& context,
                                                    const Params& params, GM_ADDR* winRankAddr,
                                                    TokenDispatchScratch<ActivationType>& scratch, int32_t rowDstOffset,
                                                    int32_t remoteRankIdx, int32_t copyStartIdx, int32_t copyNum,
                                                    uint64_t physicalRowOffset, int32_t dstStride = 1)
{
    int32_t bufferCount = context.bufferConfig.bufferCount;
    DispatchCopyTargets<ActivationType, QuantScaleType> targets =
        CreateDispatchCopyTargets<ActivationType, QuantScaleType>(
            topkWeightsPrefetch, context, params, winRankAddr, scratch, rowDstOffset, remoteRankIdx, physicalRowOffset);

    int32_t firstTopkIndex = static_cast<int32_t>(scratch.validTopkIndexTensor.Read(copyStartIdx));
    FetchDispatchTokenAndMetaInfo<false>(topkWeightsPrefetch, context, params, scratch, 0, firstTopkIndex,
                                         remoteRankIdx, targets.remoteRank);

    int32_t firstUseEnd = copyNum < bufferCount ? copyNum : bufferCount;
    for (int32_t issueIdx = 1; issueIdx < firstUseEnd; ++issueIdx) {
        int32_t copyIdx = issueIdx - 1;
        int32_t topkIndex = static_cast<int32_t>(scratch.validTopkIndexTensor.Read(copyStartIdx + issueIdx));
        FetchDispatchTokenAndMetaInfo<false>(topkWeightsPrefetch, context, params, scratch, issueIdx, topkIndex,
                                             remoteRankIdx, targets.remoteRank);
        StoreDispatchTokenAndMetaInfo<ActivationType, QuantScaleType>(
            topkWeightsPrefetch, context, params, scratch, copyIdx, targets.tokenRev, targets.scaleRev,
            targets.metaInfo, targets.revWeights, copyStartIdx, copyIdx, dstStride);
    }

    for (int32_t issueIdx = bufferCount; issueIdx < copyNum; ++issueIdx) {
        int32_t copyIdx = issueIdx - 1;
        int32_t issueBufferIdx = issueIdx % bufferCount;
        int32_t copyBufferIdx = copyIdx % bufferCount;
        int32_t topkIndex = static_cast<int32_t>(scratch.validTopkIndexTensor.Read(copyStartIdx + issueIdx));
        FetchDispatchTokenAndMetaInfo<true>(topkWeightsPrefetch, context, params, scratch, issueBufferIdx, topkIndex,
                                            remoteRankIdx, targets.remoteRank);
        StoreDispatchTokenAndMetaInfo<ActivationType, QuantScaleType>(
            topkWeightsPrefetch, context, params, scratch, copyBufferIdx, targets.tokenRev, targets.scaleRev,
            targets.metaInfo, targets.revWeights, copyStartIdx, copyIdx, dstStride);
    }

    StoreDispatchTokenAndMetaInfo<ActivationType, QuantScaleType>(
        topkWeightsPrefetch, context, params, scratch, (copyNum - 1) % bufferCount, targets.tokenRev, targets.scaleRev,
        targets.metaInfo, targets.revWeights, copyStartIdx, copyNum - 1, dstStride);

    for (int32_t bufferIdx = 0; bufferIdx < firstUseEnd; ++bufferIdx) {
        TEventID eventId = static_cast<TEventID>(bufferIdx);
        PipeWait<PIPE_MTE3, PIPE_MTE2>(eventId);
        PipeWait<PIPE_MTE3, PIPE_S>(eventId);
    }
}

// 发布一个 source-rank 段覆盖到的 GMM1 tile ready 计数。
__aicore__ inline void PublishGmm1TileReady(const MoeSyncWorkspaceLayout& syncLayout, const Params& params,
                                            uint32_t localExpertId, int32_t gmm1TileRowCount,
                                            int32_t segmentExpertRowBegin, int32_t segmentExpertRowEnd)
{
    const auto& workspace = params.workspace.layout;
    const auto& buffer = params.workspace.base;
    if (segmentExpertRowBegin >= segmentExpertRowEnd) {
        return;
    }
    PipeFence<PIPE_MTE3, PIPE_S, SYNC_EVENT_ID5>();
    __gm__ int32_t* gmm1TileReadyCount =
        workspace.sync.dispatchReady.get_ptr<int32_t>(buffer) +
        static_cast<uint64_t>(localExpertId) * syncLayout.dispatchFlagSlotCountPerExpert;
    int32_t firstTileIdx = segmentExpertRowBegin / gmm1TileRowCount;
    int32_t lastTileIdx = (segmentExpertRowEnd - 1) / gmm1TileRowCount;
    for (int32_t tileIdx = firstTileIdx; tileIdx <= lastTileIdx; ++tileIdx) {
        int32_t tileExpertRowBegin = tileIdx * gmm1TileRowCount;
        int32_t tileExpertRowEnd = tileExpertRowBegin + gmm1TileRowCount;
        int32_t overlapRowBegin =
            segmentExpertRowBegin > tileExpertRowBegin ? segmentExpertRowBegin : tileExpertRowBegin;
        int32_t overlapRowEnd = segmentExpertRowEnd < tileExpertRowEnd ? segmentExpertRowEnd : tileExpertRowEnd;
        atomicAdd(gmm1TileReadyCount + static_cast<int64_t>(tileIdx) * INT_CACHELINE, overlapRowEnd - overlapRowBegin);
    }
}

// 每个 GMM1 N tile 读取完整的 Dispatch 行及 scale。
// 复用行的全部写入者观察到旧代消费计数后，新代 ready 计数才能达到目标值。
__aicore__ inline void WaitForDispatchRingRowsReuse(const Params& params, uint64_t logicalRow, uint32_t rows)
{
    const auto& compute = params.tilingData->compute;
    auto* consumed = params.workspace.layout.mte.sync.gmm1ConsumedRowTiles.get_ptr<int32_t>(params.workspace.base);
    if (unlikely(consumed == nullptr || rows == 0U)) {
        return;
    }
    const uint64_t nTiles =
        Ops::Base::CeilDiv(static_cast<uint64_t>(compute.hiddenDim), static_cast<uint64_t>(L1_TILE_N));
    const uint64_t end = logicalRow + rows;
    while (logicalRow < end) {
        const uint64_t epoch = logicalRow / compute.ring.rows;
        if (epoch != 0U) {
            const uint64_t slot = logicalRow % compute.ring.rows / L1_TILE_M_256;
            WaitUntilGmFlagEquals(consumed + slot * INT_CACHELINE,
                                  static_cast<int32_t>(static_cast<uint32_t>(epoch * nTiles)));
        }
        logicalRow = (logicalRow / L1_TILE_M_256 + 1U) * L1_TILE_M_256;
    }
}

/*
 * 按单个 source rank 的 compact route-index ordinal 区间搬运 token 和 metadata。
 * compact index 已按 [expert][source rank] 分槽保存，因此这里只需按 ordinal 分批顺序读取，无需再次筛选 mask。
 */
template <typename ActivationType, typename QuantScaleType>
__aicore__ inline int32_t DispatchRankTokens(bool topkWeightsPrefetch, uint32_t indexBytes,
                                             const TokenDispatchConfig& context, const MoeStageCommonConfig& common,
                                             const Params& params, GM_ADDR* winRankAddr,
                                             TokenDispatchScratch<ActivationType>& scratch, uint32_t localExpertId,
                                             int32_t expertGlobalRowBegin, uint32_t remoteRankIdx,
                                             int32_t rankSegmentRowBegin, int32_t segmentMatchOrdinalBegin,
                                             int32_t segmentMatchOrdinalEnd, uint64_t paddedExpertRowBegin,
                                             int32_t dstStride = 1)
{
    // rankSegmentRowBegin 是 segmentMatchOrdinalBegin 那一条 route 的专家内目标行基；
    // 第 j 条 route 的目标行 = rankSegmentRowBegin + (j - segmentMatchOrdinalBegin) * dstStride。
    // dstStride=1 即原连续布局；行交织开启时首行与 stride 由调用方的 phase 公式给出。
    const auto& peermem = params.communication.layout;
    const auto& commBuffer = params.communication.base;
    const MegaMoeDispatchBufferConfig& bufferConfig = context.bufferConfig;
    int32_t processedRouteCount = 0;
    int32_t dispatchedRowCount = 0;
    __gm__ uint8_t* routeIndicesGm = nullptr;
    while (processedRouteCount < segmentMatchOrdinalEnd - segmentMatchOrdinalBegin) {
        int32_t remainingRouteCount = segmentMatchOrdinalEnd - segmentMatchOrdinalBegin - processedRouteCount;
        int32_t batchDispatchRowCount = remainingRouteCount < bufferConfig.routeItemsPerBatch ?
                                            remainingRouteCount :
                                            bufferConfig.routeItemsPerBatch;
        int32_t routeOrdinal = segmentMatchOrdinalBegin + processedRouteCount;
        // 直接定位当前专家、source rank 的 route ordinal，不再扫描完整 topK mask。
        uint64_t slotOffset =
            (static_cast<uint64_t>(localExpertId) * common.worldSize + remoteRankIdx) * context.routeIndexAlignSize;
        routeIndicesGm = reinterpret_cast<__gm__ uint8_t*>(peermem.maskRecv.get_ptr(commBuffer) + slotOffset +
                                                           static_cast<uint64_t>(routeOrdinal) * indexBytes);

        CopyGmToUb(scratch.validTopkIndexTensor.data, routeIndicesGm,
                   static_cast<uint32_t>(batchDispatchRowCount) * scratch.validTopkIndexTensor.elementBytes);
        PipeFence<PIPE_MTE2, PIPE_S, SYNC_EVENT_ID4>();
        // route ordinal 决定专家输出行位置；源 ordinal 仍连续分批读，只有写出目标按 stride 散布。
        int32_t rowInExpert = rankSegmentRowBegin + (routeOrdinal - segmentMatchOrdinalBegin) * dstStride;
        int32_t dispatchDstRowBegin = rowInExpert + expertGlobalRowBegin;
        const bool dispatchRingEnabled =
            MegaMoeHardwarePolicy::VECTOR_CORE_COUNT_PER_CUBE == 2U && params.tilingData->compute.ring.dispatch;
        const uint64_t logicalRowBegin = paddedExpertRowBegin + static_cast<uint64_t>(rowInExpert);
        uint64_t physicalRowOffset = static_cast<uint64_t>(dispatchDstRowBegin);
        if (dispatchRingEnabled) {
            const uint64_t ringRows = params.tilingData->compute.ring.rows;
            physicalRowOffset = CalcMteRingPhysicalRow(logicalRowBegin, ringRows);
            if (dstStride > 1) {
                // 散布批不得越过 ring 末尾：按首行物理位置收缩批长，下一批重新取模。
                int32_t ringBatchCap =
                    static_cast<int32_t>((ringRows - 1U - physicalRowOffset) / static_cast<uint64_t>(dstStride)) + 1;
                batchDispatchRowCount = batchDispatchRowCount < ringBatchCap ? batchDispatchRowCount : ringBatchCap;
            }
        }
        // ring 复用等待按本批实际跨越的行区间：散布批的跨度是 (批长-1)*stride+1，
        // 必须覆盖批内每个 256 行槽，否则会写进上一圈尚未被 GMM1 消费的槽。
        const uint32_t reuseRowSpan = dstStride > 1 ?
                                          static_cast<uint32_t>((batchDispatchRowCount - 1) * dstStride + 1) :
                                          static_cast<uint32_t>(batchDispatchRowCount);
        WaitForDispatchRingRowsReuse(params, logicalRowBegin, reuseRowSpan);
        CopyTokensAndMetaForDispatch<ActivationType, QuantScaleType>(
            topkWeightsPrefetch, context, params, winRankAddr, scratch, dispatchDstRowBegin, remoteRankIdx, 0,
            batchDispatchRowCount, physicalRowOffset, dstStride);
        processedRouteCount += batchDispatchRowCount;
        dispatchedRowCount += batchDispatchRowCount;
    }

    return dispatchedRowCount;
}

/*
 * 在当前专家的 source-rank 累计行数中二分查找 globalRowIdx 所属的首个 rank。
 * 返回值作为 DispatchOwnedExpertRows 的扫描起点，后续只访问与本核范围相交的连续 rank 段。
 */
template <typename ActivationType>
__aicore__ inline uint32_t FindDispatchSourceRank(const MoeStageCommonConfig& common,
                                                  const TokenDispatchScratch<ActivationType>& scratch,
                                                  uint32_t localExpertId, uint32_t globalRowIdx)
{
    uint32_t expertRankBegin = localExpertId * common.worldSize;
    uint32_t searchBegin = expertRankBegin;
    uint32_t searchEnd = expertRankBegin + common.worldSize;
    while (searchBegin < searchEnd) {
        uint32_t middle = searchBegin + (searchEnd - searchBegin) / 2U;
        uint32_t rankGlobalRowEnd = static_cast<uint32_t>(scratch.cumsumInfoTensor[middle]);
        if (rankGlobalRowEnd <= globalRowIdx) {
            searchBegin = middle + 1U;
        } else {
            searchEnd = middle;
        }
    }
    return searchBegin - expertRankBegin;
}

/*
 * 搬运当前物理 AIV1 在一个专家内负责的连续 row。
 * 该范围先按 source-rank prefix 拆段，再从 compact index 槽搬运 token/metadata；全部 rank 段完成后，
 * 按实际覆盖行数累加 GMM1 tile ready。AtomicAdd 允许同一 tile 被多个 range 分段发布。
 */
template <typename ActivationType, typename QuantScaleType, uint32_t PipelineTileM>
__aicore__ inline void DispatchOwnedExpertRows(bool topkWeightsPrefetch, uint32_t indexBytes,
                                               const TokenDispatchConfig& context, const MoeStageCommonConfig& common,
                                               const MoeSyncWorkspaceLayout& syncLayout, const Params& params,
                                               GM_ADDR* winRankAddr, TokenDispatchScratch<ActivationType>& scratch,
                                               uint32_t localExpertId, const ExpertDispatchCoreRange& coreRange)
{
    constexpr int32_t gmm1TileRowCount = static_cast<int32_t>(PipelineTileM);
    uint32_t coreGlobalRowBegin = coreRange.expertGlobalRowBegin + coreRange.localExpertRowBegin;
    uint32_t coreGlobalRowEnd = coreRange.expertGlobalRowBegin + coreRange.localExpertRowEnd;
    int32_t dispatchedRowCount = 0;
    if (context.rowInterleave != 0U) {
        // 专家内源行交织：写出顺序改为同一 route ordinal 的各源依次相邻（j0:r0,r1,…，j1:r0,…），
        // 让相邻行来自不同源卡，摊平单源读取的局部热点。本核的逻辑行区间 [a,b) 仍连续独占，
        // 只有写出位置按 stride 散布；行集合、metadata 与就绪计数总和与交织关闭时逐行相同。
        // 按"源耗尽"断点把 ordinal 轴切成若干 phase：phase 内活跃源数恒定，stride 即活跃源数。
        const int32_t rowBeginInExpert = static_cast<int32_t>(coreRange.localExpertRowBegin);
        const int32_t rowEndInExpert = static_cast<int32_t>(coreRange.localExpertRowEnd);
        const uint32_t prefixBase = localExpertId * common.worldSize;
        const int32_t rankCount = static_cast<int32_t>(common.worldSize);
        int32_t ordinalBase = 0;   // 当前 phase 的 ordinal 下界
        int32_t phaseRowBegin = 0; // 当前 phase 的首行（专家内）
        while (phaseRowBegin < rowEndInExpert) {
            int32_t activeRankCount = 0;
            int32_t ordinalLimit = INT32_MAX; // 当前 phase 的 ordinal 上界＝最小剩余源计数
            for (int32_t rankIdx = 0; rankIdx < rankCount; ++rankIdx) {
                const int32_t rankRows = GetDispatchRankRowCount(scratch, prefixBase, rankIdx);
                if (rankRows > ordinalBase) {
                    ++activeRankCount;
                    ordinalLimit = rankRows < ordinalLimit ? rankRows : ordinalLimit;
                }
            }
            if (activeRankCount == 0) {
                break;
            }
            const int32_t phaseRowEnd = phaseRowBegin + (ordinalLimit - ordinalBase) * activeRankCount;
            const int32_t clipBegin = rowBeginInExpert > phaseRowBegin ? rowBeginInExpert : phaseRowBegin;
            const int32_t clipEnd = rowEndInExpert < phaseRowEnd ? rowEndInExpert : phaseRowEnd;
            if (clipBegin < clipEnd && rankCount <= MAX_DISPATCH_RANK_COUNT) {
                // 读源错峰：各核服务源的先后顺序按核号轮转，位置仍按数值序表，写出位置不受影响。
                const int32_t rotate = static_cast<int32_t>(MegaMoeHardwarePolicy::GetAivBlockIdx()) % rankCount;
                int32_t ranksBefore[MAX_DISPATCH_RANK_COUNT];
                int32_t activeBefore = 0;
                for (int32_t rankIdx = 0; rankIdx < rankCount; ++rankIdx) {
                    ranksBefore[rankIdx] = activeBefore;
                    if (GetDispatchRankRowCount(scratch, prefixBase, rankIdx) > ordinalBase) {
                        ++activeBefore;
                    }
                }
                for (int32_t served = 0; served < rankCount; ++served) {
                    const int32_t rankIdx = (served + rotate) % rankCount;
                    const int32_t rankRows = GetDispatchRankRowCount(scratch, prefixBase, rankIdx);
                    if (rankRows <= ordinalBase) {
                        continue;
                    }
                    // 本源在本 phase 的首行，及与本核行区间相交的 ordinal 子区间（向上取整到整步）。
                    const int32_t rankFirstRow = phaseRowBegin + ranksBefore[rankIdx];
                    int32_t ordinalBeginInRank =
                        ordinalBase + CeilDivNonNegative(clipBegin - rankFirstRow, activeRankCount);
                    int32_t ordinalEndInRank =
                        ordinalBase + CeilDivNonNegative(clipEnd - rankFirstRow, activeRankCount);
                    ordinalBeginInRank = ordinalBeginInRank < ordinalLimit ? ordinalBeginInRank : ordinalLimit;
                    ordinalEndInRank = ordinalEndInRank < ordinalLimit ? ordinalEndInRank : ordinalLimit;
                    if (ordinalBeginInRank >= ordinalEndInRank) {
                        continue;
                    }
                    const int32_t dstFirstRow = rankFirstRow + (ordinalBeginInRank - ordinalBase) * activeRankCount;
                    dispatchedRowCount += DispatchRankTokens<ActivationType, QuantScaleType>(
                        topkWeightsPrefetch, indexBytes, context, common, params, winRankAddr, scratch, localExpertId,
                        static_cast<int32_t>(coreRange.expertGlobalRowBegin), static_cast<uint32_t>(rankIdx),
                        dstFirstRow, ordinalBeginInRank, ordinalEndInRank, coreRange.paddedExpertRowBegin,
                        activeRankCount);
                }
            }
            phaseRowBegin = phaseRowEnd;
            ordinalBase = ordinalLimit;
        }
        PublishGmm1TileReady(syncLayout, params, localExpertId, gmm1TileRowCount,
                             static_cast<int32_t>(coreRange.localExpertRowBegin),
                             static_cast<int32_t>(coreRange.localExpertRowBegin) + dispatchedRowCount);
        return;
    }
    // prefix 单调递增，二分找到与本核首行相交的第一个 source rank，避免从 rank 0 线性扫描。
    uint32_t sourceRankIdx = FindDispatchSourceRank(common, scratch, localExpertId, coreGlobalRowBegin);

    while (sourceRankIdx < common.worldSize) {
        uint32_t prefixIndex = localExpertId * common.worldSize + sourceRankIdx;
        uint32_t rankGlobalRowEnd = static_cast<uint32_t>(scratch.cumsumInfoTensor[prefixIndex]);
        uint32_t rankGlobalRowBegin =
            prefixIndex == 0U ? 0U : static_cast<uint32_t>(scratch.cumsumInfoTensor[prefixIndex - 1U]);
        if (rankGlobalRowBegin >= coreGlobalRowEnd) {
            break;
        }

        uint32_t overlapGlobalRowBegin =
            coreGlobalRowBegin > rankGlobalRowBegin ? coreGlobalRowBegin : rankGlobalRowBegin;
        uint32_t overlapGlobalRowEnd = coreGlobalRowEnd < rankGlobalRowEnd ? coreGlobalRowEnd : rankGlobalRowEnd;
        if (overlapGlobalRowBegin < overlapGlobalRowEnd) {
            int32_t rankDispatchedRowCount = DispatchRankTokens<ActivationType, QuantScaleType>(
                topkWeightsPrefetch, indexBytes, context, common, params, winRankAddr, scratch, localExpertId,
                static_cast<int32_t>(coreRange.expertGlobalRowBegin), sourceRankIdx,
                static_cast<int32_t>(overlapGlobalRowBegin - coreRange.expertGlobalRowBegin),
                static_cast<int32_t>(overlapGlobalRowBegin - rankGlobalRowBegin),
                static_cast<int32_t>(overlapGlobalRowEnd - rankGlobalRowBegin), coreRange.paddedExpertRowBegin);
            dispatchedRowCount += rankDispatchedRowCount;
        }
        ++sourceRankIdx;
    }
    // 所有 source-rank 子段完成后统一发布本核贡献；GMM1 按 tile 累计到完整行数后即可启动。
    PublishGmm1TileReady(syncLayout, params, localExpertId, gmm1TileRowCount,
                         static_cast<int32_t>(coreRange.localExpertRowBegin),
                         static_cast<int32_t>(coreRange.localExpertRowBegin) + dispatchedRowCount);
}

/*
 * Dispatch 唯一执行入口：搬运调用方给定的左闭右开专家 token 范围，并发布 GMM1 tile ready。
 * 调用方负责提前规划范围、推进 WAVE/专家位置以及在必要时恢复 prefix；本函数只做范围裁剪、AIV1 分工、
 * 专家/source-rank 拆段和数据发送。A8W8 可传整 WAVE，W4 也可传单个专家 slice，执行路径完全一致。
 */
// 计算本核负责的全局行区间：先按 maxOutputSize（Dispatch workspace 硬边界）统一裁剪，再对整个
// 输入范围一次连续均分；按全局起点轮转首 owner，避免余数长期集中在低编号 AIV1。
// 返回 false = 本核无行可做。
__aicore__ inline bool CalcDispatchCoreRowRange(const TokenDispatchConfig& context, const BlockJobContext& blockJob,
                                                const ExpertTokenRange& range, uint32_t& coreGlobalRowBegin,
                                                uint32_t& coreGlobalRowEnd)
{
    uint32_t dispatchGlobalRowBegin = static_cast<uint32_t>(
        range.begin.globalTokenIndex < context.maxOutputSize ? range.begin.globalTokenIndex : context.maxOutputSize);
    uint32_t dispatchGlobalRowEnd = static_cast<uint32_t>(
        range.end.globalTokenIndex < context.maxOutputSize ? range.end.globalTokenIndex : context.maxOutputSize);
    if (dispatchGlobalRowEnd <= dispatchGlobalRowBegin) {
        return false;
    }
    uint32_t dispatchRowCount = dispatchGlobalRowEnd - dispatchGlobalRowBegin;
    WorkRange ownedRange =
        GetRotatedBalancedWorkRange(dispatchRowCount, blockJob.jobIndex, blockJob.totalJobs, dispatchGlobalRowBegin);
    if (ownedRange.count == 0U) {
        return false;
    }
    coreGlobalRowBegin = dispatchGlobalRowBegin + ownedRange.start;
    coreGlobalRowEnd = coreGlobalRowBegin + ownedRange.count;
    return true;
}

// dispatch 发布 gate：AIV0 参与建表档，发布任何 tile 前等全体 AIV0 建表完成。

/*
 * count 表的装载与本地计算段（从 PrepareMoeExpertTokenCountTable 提取，语义逐字不变）：
 * 装载原始 count → 逐槽 epoch 到达校验 → 前缀和。不含 GM 发布与 ready 标志。
 * AIV1 经 PrepareMoeExpertTokenCountTable 调用；AIV0 参与去重 prepass 建表时直接调用本函数，
 * 在自己的 UB 里得到一份本地前缀表（发布仍由 AIV1 独担；count 槽只被读，无并发写）。
 */
template <typename ActivationType>
__aicore__ inline void LoadAndComputeExpertCountTable(const MoeStageCommonConfig& common, const Params& params,
                                                      TokenDispatchScratch<ActivationType>& scratch)
{
    const auto& peermem = params.communication.layout;
    const auto& commBuffer = params.communication.base;
    uint32_t rawCountElementCount = common.worldSize * common.moeExpertPerRank;

    /*
     * count 的本轮 epoch 代替入口跨卡握手：发送前已等待全部 MoE 量化和对应 index 写回。
     * 本核已在输入准备阶段更新同步计数，直接读取本核计数生成预期标签。
     * 整表搬入 UB 后批量检查本轮标签，包括零 count；失败退避重试，成功快照直接用于 cumsum。
     */
    auto* syncCountAddr =
        GetSyncCountAddress(peermem.rankSync.get_ptr(commBuffer), MegaMoeHardwarePolicy::GetAivBlockIdx());
    const int32_t syncCount = GmRead(syncCountAddr);
    const uint32_t expectedSyncRoundTag = GetSyncRoundTag(syncCount);
    __gm__ int32_t* peerCountsGm = peermem.expertCountRecv.template get_ptr<int32_t>(commBuffer);
    // MoE 阶段入口已通过 MTE3_MTE2 完成这段 UB 的交接。
    // expertTokenNumsOutTensor 尚未保存输出，首项暂存整表检查结果，不增加 UB 分配。
    WaitForCountTable(peerCountsGm, scratch.cumsumInfoTensor, scratch.expertTokenNumsOutTensor, rawCountElementCount,
                      expectedSyncRoundTag);
    ComputeExpertCountTables(scratch.cumsumInfoTensor, scratch.expertTokenNumsOutTensor, common.moeExpertPerRank,
                             common.worldSize, static_cast<uint32_t>(params.tilingData->compute.maxOutputSize));
    // 后续只使用 UB 结果及 workspace 副本，不再读取 peermem 原始 count 表。
    SyncInterArrive<PIPE_V>(COUNT_TABLE_READ_DONE_FLAG);
    PipeFence<PIPE_V, PIPE_S, SYNC_EVENT_ID2>();
}

} // namespace MegaMoeImpl

#endif // MEGA_MOE_TOKEN_DISPATCH_H
