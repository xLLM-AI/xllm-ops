/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mega_moe_wave_a8w4.h
 * \brief MegaMoe A8W4 动态 Wave 调度
 */

#ifndef MEGA_MOE_WAVE_A8W4_H
#define MEGA_MOE_WAVE_A8W4_H

#include "../arch35_92/common/mega_moe_utils.h"
#include "mega_moe_arch35.h"

namespace MegaMoeImpl {

// a8w4 的 GMM2 滞后一拍门槛：比 A8W8/arch92 的 4096 低一档，2048 档实测同享滞后收益。
constexpr uint32_t GMM2_LAG_MIN_TOKEN_NUM_A8W4 = 2048U;
// 未命中实测形状族时沿用上游门槛。
constexpr uint32_t GMM2_LAG_MIN_TOKEN_NUM_DEFAULT = 4096U;
constexpr int64_t TAIL_WAVE_SPLIT_PARTS = 2;

#define TemplateMegaMoeA8W4WaveTypeClass \
    typename XType, typename OutputType, typename TopkWeightsType, typename MoeWeightType, int32_t MoeQuantMode, \
        typename SharedWeightType, int32_t SharedQuantMode, int32_t MoeWeight1Format, int32_t MoeWeight2Format, \
        int32_t SharedWeight1Format, int32_t SharedWeight2Format
#define TemplateMegaMoeA8W4WaveTypeFunc \
    XType, OutputType, TopkWeightsType, MoeWeightType, MoeQuantMode, SharedWeightType, SharedQuantMode, \
        MoeWeight1Format, MoeWeight2Format, SharedWeight1Format, SharedWeight2Format

template <TemplateMegaMoeA8W4WaveTypeClass>
class MegaMoeA8W4Wave : public MegaMoe<TemplateMegaMoeA8W4WaveTypeFunc> {
private:
    using MegaMoeBase = MegaMoe<TemplateMegaMoeA8W4WaveTypeFunc>;
    friend MegaMoeBase;

public:
    using MegaMoeBase::Init;
    __aicore__ inline void Process();

private:
    using MoeQuantConfig = typename MegaMoeBase::MoeQuantConfig;
    using ActivationType = typename MegaMoeBase::ActivationType;
    using QuantScaleOutType = typename MoeQuantConfig::QuantScaleType;
    using BlockContext = typename MegaMoeBase::A8W4BlockContext;

    static constexpr uint32_t GMM1_TILE_M = MegaMoeBase::GMM1_TILE_M;

    using MegaMoeBase::DispatchBuffInit;
    using MegaMoeBase::InitMoeRingReuseBuffers;
    using MegaMoeBase::PrepareW4MoeCountAndDedupTables;
    using MegaMoeBase::InitW4MoeCombineBuffers;
    using MegaMoeBase::ReloadDispatchCumsumRange;
    using MegaMoeBase::EnterSteadyDispatch;
    using MegaMoeBase::RunGmm2CombineForExpert;
    using MegaMoeBase::exceptionDump_;
    using MegaMoeBase::gmmLoopCount_;
    using MegaMoeBase::epilogueOp_;
    using MegaMoeBase::commonConfig_;
    using MegaMoeBase::countWorkspace_;
    using MegaMoeBase::gmmExecutionConfig_;
    using MegaMoeBase::mGroupsPerWave_;
    using MegaMoeBase::syncWorkspaceLayout_;
    using MegaMoeBase::moeWeightTensorListAddrs_;
    using MegaMoeBase::params_;
    using MegaMoeBase::startBlockIdx_;
    using MegaMoeBase::gmm2StartBlockIdx_;
    using MegaMoeBase::waveTuningActive_;
    using MegaMoeBase::waveLagMode_;
    using MegaMoeBase::wavePrefetchMode_;

    // 核组号奇偶：滞后门与先拉门同源使用，避免两处各写一份判定。
    __aicore__ inline bool IsOddCoreGroup() const
    {
        return (this->blockIdx_ & 1U) != 0U;
    }
    using MegaMoeBase::tokenDispatchConfig_;
    using MegaMoeBase::tokenDispatchScratch_;
    using MegaMoeBase::waveCombineScratch_;
    using MegaMoeBase::waveCombineDedupScratch_;
    __aicore__ inline bool IsPositionWithinWave(const ExpertTokenPosition& position, uint32_t waveMGroupCount) const
    {
        return position.expertIdx < commonConfig_.moeExpertPerRank && waveMGroupCount < mGroupsPerWave_;
    }
    // 本波目标容量（末波按拆半方式判定）。只在命中调优档时调用——调用侧用 if constexpr 守卫，
    // 故本函数不再需要 kTuned 模板参数，少一份模板实例。
    // forDispatch 用于拆半方式 2：该方式只拆 GMM 消费视角，dispatch 视角恒按整波推进。
    __aicore__ inline uint32_t WaveTargetAt(const ExpertTokenPosition& waveBegin, bool forDispatch = false)
    {
        // 整波容量的三个出口：未开拆半；拆半方式 2 且本次是 dispatch 视角（该方式只拆 GMM 消费视角）；首波。
        if (this->waveTailSplitMode_ == 0U || (forDispatch && this->waveTailSplitMode_ == 2U) ||
            waveBegin.paddedTokenIndex == 0U) {
            return mGroupsPerWave_;
        }
        if (totalMGroupCount_ < 0) {
            int64_t total = 0;
            for (uint32_t expertIdx = 0U; expertIdx < commonConfig_.moeExpertPerRank; ++expertIdx) {
                uint32_t rows = GetExpertTokenCountFromWorkspace(
                    params_.workspace.layout.routing.recvCounts.get_ptr(params_.workspace.base), countWorkspace_,
                    commonConfig_.moeExpertPerRank, expertIdx);
                total += static_cast<int64_t>(Ops::Base::CeilDiv(rows, static_cast<uint32_t>(L1_TILE_M_256)));
            }
            totalMGroupCount_ = total;
        }
        const int64_t usedMGroups = static_cast<int64_t>(waveBegin.paddedTokenIndex / L1_TILE_M_256);
        const int64_t remainMGroups = totalMGroupCount_ - usedMGroups;
        const int64_t capacity = static_cast<int64_t>(mGroupsPerWave_);
        // 只拆最后一个整波：容量/2 < 剩余 <= 容量 且剩余 >= 4 才拆；拆出的后半不再满足条件，不会连续折半。
        if (remainMGroups >= 4 && remainMGroups <= capacity && remainMGroups * TAIL_WAVE_SPLIT_PARTS > capacity) {
            return static_cast<uint32_t>((remainMGroups + TAIL_WAVE_SPLIT_PARTS - 1) / TAIL_WAVE_SPLIT_PARTS);
        }
        return mGroupsPerWave_;
    }
    // 本卡 MGroup 总数缓存（-1＝未算）：拆半判定需要剩余量，按 count 表一次算出。
    int64_t totalMGroupCount_ = -1;

    __aicore__ inline void RunGmm1ActivationForExpert(ExpertLoopState& state, GMMAddrInfo& gmmAddrInfo,
                                                      uint32_t& startBlockIdx, uint32_t tokenStartIndexInExpert,
                                                      uint32_t sliceTokenCount, uint32_t gmm1TilesPerMGroup,
                                                      const BlockContext& pipeline);
    __aicore__ inline ExpertTokenPosition DispatchFirstWave();
    __aicore__ inline void DispatchNextWaveExpertSlice(ExpertTokenPosition& dispatchPosition,
                                                       uint32_t& nextDispatchWaveMGroupCount,
                                                       uint32_t waveMGroupTarget);
    template <bool kTuned>
    __aicore__ inline ExpertTokenRange ProcessNextDispatchAndCurrentGmm1(
        const ExpertTokenPosition& waveBeginPosition, ExpertTokenPosition& dispatchPosition, ExpertLoopState& gmm1State,
        GMMAddrInfo& gmm1AddrInfo, uint32_t& startBlockIdx, uint32_t gmm1TilesPerMGroup, const BlockContext& pipeline);
    __aicore__ inline void RunGmm2CombineForWaveRange(const ExpertTokenRange& waveRange, ExpertLoopState& gmm2State,
                                                      GMMAddrInfo& gmm2AddrInfo,
                                                      WaveCombineBufferConfig& combineBufferConfig,
                                                      uint32_t& combineRowSequence, uint64_t& gmm2Count,
                                                      const BlockContext& pipeline);
    // 按 Init 选定的波序参数分派到对应实例，三角色共用一份分派逻辑。
    __aicore__ inline void RunMoeExpertLoopDispatched(GMMAddrInfo& gmm1AddrInfo, GMMAddrInfo& gmm2AddrInfo,
                                                      ExpertTokenPosition dispatchPosition,
                                                      WaveCombineBufferConfig& combineBufferConfig,
                                                      const BlockContext& pipeline)
    {
        if (this->waveTuningActive_ && this->waveFirstGmm2Direct_) {
            RunMoeExpertLoop<true, true>(gmm1AddrInfo, gmm2AddrInfo, dispatchPosition, combineBufferConfig, pipeline);
        } else if (this->waveTuningActive_) {
            RunMoeExpertLoop<true, false>(gmm1AddrInfo, gmm2AddrInfo, dispatchPosition, combineBufferConfig, pipeline);
        } else {
            RunMoeExpertLoop<false, false>(gmm1AddrInfo, gmm2AddrInfo, dispatchPosition, combineBufferConfig, pipeline);
        }
    }
    // 波序实例分派：kTuned＝命中调优档（拆半/容量），kDirect＝首波 GMM2 直发。<false,false> 与调优前同码。
    template <bool kTuned, bool kDirect>
    __aicore__ inline void RunMoeExpertLoop(GMMAddrInfo& gmm1AddrInfo, GMMAddrInfo& gmm2AddrInfo,
                                            ExpertTokenPosition dispatchPosition,
                                            WaveCombineBufferConfig& combineBufferConfig, const BlockContext& pipeline);
    __aicore__ inline void SyncBeforeMoeExpertStages();
    __aicore__ inline void ProcessMoeExpertStages(Gmm1ActivationSync& gmm1ActivationSync,
                                                  Gmm2CombineSync& gmm2CombineSync);
};

// 更新当前专家切片的输入、输出及同步地址，并执行 GMM1 和 Activation。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::RunGmm1ActivationForExpert(
    ExpertLoopState& state, GMMAddrInfo& gmmAddrInfo, uint32_t& startBlockIdx, uint32_t tokenStartIndexInExpert,
    uint32_t sliceTokenCount, uint32_t gmm1TilesPerMGroup, const BlockContext& pipeline)
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    uint32_t problemTileCount = GetMGroupCountForRows(sliceTokenCount, GMM1_TILE_M) * gmm1TilesPerMGroup;
    if (HandleWaveProblemWithoutWork(problemTileCount, gmmExecutionConfig_.blockJob, startBlockIdx)) {
        return;
    }
    const bool TopkWeightsPrefetch = params_.tilingData->isTopkWeightsPrefetch;
    UpdateMoeExpertGmm1GlobalBuffer<typename MoeQuantConfig::QuantStorageType, MoeWeightType,
                                    typename MoeQuantConfig::ActivationQuantOutType,
                                    typename MoeQuantConfig::QuantScaleType, MoeQuantConfig::A_ELEMS_PER_BYTE, true>(
        TopkWeightsPrefetch, gmmExecutionConfig_, syncWorkspaceLayout_, workspace, buffer, moeWeightTensorListAddrs_,
        epilogueOp_, gmmAddrInfo, state, commonConfig_.gmm1OutputDim / commonConfig_.activationOutputDivisor,
        tokenStartIndexInExpert);
    ProblemShape sliceProblemShape = state.problemShape;
    Get<M_VALUE>(sliceProblemShape) = sliceTokenCount;
    RunGmm1A8W4<typename MoeQuantConfig::QuantOutType, MoeWeightType, bfloat16_t,
                typename MoeQuantConfig::QuantScaleType, typename MoeQuantConfig::QuantScaleType, GMM1_TILE_M, false,
                true>(TopkWeightsPrefetch, pipeline, epilogueOp_, params_, sliceProblemShape, gmmAddrInfo,
                      startBlockIdx, gmmExecutionConfig_.blockJob,
                      static_cast<uint32_t>(state.globalTokenStartIndex) + tokenStartIndexInExpert, state.expertIdx,
                      commonConfig_.activationOutputDivisor);
}

template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline ExpertTokenPosition MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::DispatchFirstWave()
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    ExpertTokenPosition dispatchPosition{};
    // 启动阶段：GMM1 开始消费输入前，由 AIV1 先 Dispatch 第一个完整 Wave。
    if constexpr (g_coreType == AIV) {
        if (MegaMoeHardwarePolicy::GetSubBlockIdx() != 1U) {
            return dispatchPosition;
        }
        ExpertTokenPosition plannedDispatchPosition = dispatchPosition;
        uint32_t firstDispatchWaveMGroupCount = 0U;
        // 首 WAVE 按专家 slice 逐个发送：行集合、metadata 与就绪计数总和与整波一次发完全相同，
        // 只改发送次序，使 MGroup 随专家渐进就绪、GMM1 可提前启动。
        // count-table 准备刚完成，UB prefix 仍有效；首 WAVE 无需从 GM 备份重复恢复。
        while (IsPositionWithinWave(plannedDispatchPosition, firstDispatchWaveMGroupCount)) {
            ExpertTokenRange nextDispatchRange = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(
                workspace.routing.recvCounts.get_ptr(buffer), countWorkspace_, commonConfig_.moeExpertPerRank,
                mGroupsPerWave_, firstDispatchWaveMGroupCount, plannedDispatchPosition);
            plannedDispatchPosition = nextDispatchRange.end;
            if (nextDispatchRange.end.globalTokenIndex > nextDispatchRange.begin.globalTokenIndex) {
                DispatchTokenRange<ActivationType, QuantScaleOutType, GMM1_TILE_M>(
                    params_.tilingData->isTopkWeightsPrefetch, params_.tilingData->topkIndexTypeBytes,
                    tokenDispatchConfig_, commonConfig_, gmmExecutionConfig_.blockJob, syncWorkspaceLayout_, params_,
                    g_winRankAddr_, tokenDispatchScratch_, nextDispatchRange);
            }
        }
        // 首 WAVE 的全部数据和 ready flag 发布完成后，再提交 Dispatch 进度。
        dispatchPosition = plannedDispatchPosition;
    }
    return dispatchPosition;
}

template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::DispatchNextWaveExpertSlice(
    ExpertTokenPosition& dispatchPosition, uint32_t& nextDispatchWaveMGroupCount, uint32_t waveMGroupTarget)
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    if constexpr (g_coreType == AIV) {
        if (MegaMoeHardwarePolicy::GetSubBlockIdx() != 1U) {
            return;
        }
        ExpertTokenRange nextExpertDispatchRange = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(
            workspace.routing.recvCounts.get_ptr(buffer), countWorkspace_, commonConfig_.moeExpertPerRank,
            waveMGroupTarget, nextDispatchWaveMGroupCount, dispatchPosition);
        // 规划完成后再判断是否得到有效专家 slice，调度函数本身不参与流程分支。
        if (nextExpertDispatchRange.end.globalTokenIndex > nextExpertDispatchRange.begin.globalTokenIndex) {
            // 当前 WAVE 的 Activation 可能覆盖 prefix UB；只恢复本专家 slice 所需的前缀。
            ReloadDispatchCumsumRange(nextExpertDispatchRange.begin.expertIdx, nextExpertDispatchRange.begin.expertIdx);
            DispatchTokenRange<ActivationType, QuantScaleOutType, GMM1_TILE_M>(
                params_.tilingData->isTopkWeightsPrefetch, params_.tilingData->topkIndexTypeBytes, tokenDispatchConfig_,
                commonConfig_, gmmExecutionConfig_.blockJob, syncWorkspaceLayout_, params_, g_winRankAddr_,
                tokenDispatchScratch_, nextExpertDispatchRange);
        }
        // 有效 slice 完成 Dispatch，或仅跳过空专家后，提交本次规划的末尾位置。
        dispatchPosition = nextExpertDispatchRange.end;
    }
}

template <TemplateMegaMoeA8W4WaveTypeClass>
template <bool kTuned>
__aicore__ inline ExpertTokenRange MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::ProcessNextDispatchAndCurrentGmm1(
    const ExpertTokenPosition& waveBeginPosition, ExpertTokenPosition& dispatchPosition, ExpertLoopState& gmm1State,
    GMMAddrInfo& gmm1AddrInfo, uint32_t& startBlockIdx, uint32_t gmm1TilesPerMGroup, const BlockContext& pipeline)
{
    ExpertTokenRange waveRange{waveBeginPosition, waveBeginPosition};
    uint32_t currentWaveMGroupCount = 0U;
    bool currentWaveNeedsGmm1 = true;
    uint32_t nextDispatchWaveMGroupCount = 0U;
    bool nextWaveNeedsDispatch = false;
    // 本波与下一波各自判定目标容量：末波拆半时两者可能不同，拆半方式 2 下 dispatch 视角恒整波。
    // kTuned=false 恒取档位容量（与调优前逐语句等价），故守卫放在此处而非函数内。
    uint32_t currentWaveTarget = mGroupsPerWave_;
    uint32_t nextWaveTarget = mGroupsPerWave_;
    if constexpr (kTuned) {
        currentWaveTarget = WaveTargetAt(waveBeginPosition);
        nextWaveTarget = WaveTargetAt(dispatchPosition, true);
    }
    if constexpr (g_coreType == AIV) {
        if (MegaMoeHardwarePolicy::GetSubBlockIdx() == 1U) {
            nextWaveNeedsDispatch = dispatchPosition.expertIdx < commonConfig_.moeExpertPerRank &&
                                    nextDispatchWaveMGroupCount < nextWaveTarget;
        }
    }
    // 先拉方式按档位表取：先把下一波切片整波拉完再进交替循环（循环本身不动；此时拉取
    // 判定已为假，循环只做激活）。取值 1 只让「不滞后」的那一半核组先拉，与滞后方式同源判定。
    // 回压等待的判据是本槽在上一圈已被前一级消费完，环深三波，故集中先拉仍余一整波，不自堵。
    const bool prefetchFirst = (wavePrefetchMode_ == 2U) || (wavePrefetchMode_ == 1U && IsOddCoreGroup());
    if (prefetchFirst) {
        while (nextWaveNeedsDispatch) {
            DispatchNextWaveExpertSlice(dispatchPosition, nextDispatchWaveMGroupCount, nextWaveTarget);
            nextWaveNeedsDispatch = dispatchPosition.expertIdx < commonConfig_.moeExpertPerRank &&
                                    nextDispatchWaveMGroupCount < nextWaveTarget;
        }
    }
    while (currentWaveNeedsGmm1 || nextWaveNeedsDispatch) {
        // AIV1 每轮先发送下一 Wave 的一个专家 slice，再处理当前 Wave 的一个专家 slice。
        if (nextWaveNeedsDispatch) {
            DispatchNextWaveExpertSlice(dispatchPosition, nextDispatchWaveMGroupCount, nextWaveTarget);
            nextWaveNeedsDispatch = dispatchPosition.expertIdx < commonConfig_.moeExpertPerRank &&
                                    nextDispatchWaveMGroupCount < nextWaveTarget;
        }
        if (currentWaveNeedsGmm1) {
            if (waveRange.end.tokenIndexInExpert == 0U) {
                this->template PrepareGmmExpertState<true>(gmm1State, waveRange.end.expertIdx);
            }
            uint32_t expertTokenCount = static_cast<uint32_t>(Get<M_VALUE>(gmm1State.problemShape));
            uint32_t sliceTokenStartIndexInExpert = waveRange.end.tokenIndexInExpert;
            uint32_t sliceTokenCount = AdvanceExpertTokenPositionInWave<GMM1_TILE_M>(
                expertTokenCount, currentWaveTarget, currentWaveMGroupCount, waveRange.end);
            if (sliceTokenCount != 0U) {
                RunGmm1ActivationForExpert(gmm1State, gmm1AddrInfo, startBlockIdx, sliceTokenStartIndexInExpert,
                                           sliceTokenCount, gmm1TilesPerMGroup, pipeline);
            }
            currentWaveNeedsGmm1 =
                waveRange.end.expertIdx < commonConfig_.moeExpertPerRank && currentWaveMGroupCount < currentWaveTarget;
        }
    }
    return waveRange;
}

// 消费一个已完成 Wave 的 GMM2/Combine（内联循环的逐字提取；调度本体在基类 RunGmm2CombineForExpert）。
// Wave 在专家内结束时需包含该专家；在专家边界结束时，range.end 已指向下一专家。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::RunGmm2CombineForWaveRange(
    const ExpertTokenRange& waveRange, ExpertLoopState& gmm2State, GMMAddrInfo& gmm2AddrInfo,
    WaveCombineBufferConfig& combineBufferConfig, uint32_t& combineRowSequence, uint64_t& gmm2Count,
    const BlockContext& pipeline)
{
    const uint8_t combineQuantMode = params_.tilingData->combineQuantMode;
    // 去重 combine：进 wave 前预挂事件（与函数尾的 Drain 配对，条件逐字一致）。
    if (combineQuantMode == COMBINE_NO_QUANT) {
        if (IsCombineDedupOn(params_.tilingData->compute.dedupMode)) {
            ArmWaveCombineDedupEvents();
        }
    }
    uint32_t waveGmm2ExpertEndExclusive = waveRange.end.expertIdx + (waveRange.end.tokenIndexInExpert == 0U ? 0U : 1U);
    for (uint32_t expertIdx = waveRange.begin.expertIdx; expertIdx < waveGmm2ExpertEndExclusive; ++expertIdx) {
        uint32_t sliceTokenStartIndexInExpert =
            expertIdx == waveRange.begin.expertIdx ? waveRange.begin.tokenIndexInExpert : 0U;
        // WAVE 从专家起点开始时，准备该专家的 GMM2 状态；跨 WAVE slice 沿用已有状态。
        if (sliceTokenStartIndexInExpert == 0U) {
            this->template PrepareGmmExpertState<false>(gmm2State, expertIdx);
        }
        uint32_t expertTokenCount = static_cast<uint32_t>(Get<M_VALUE>(gmm2State.problemShape));
        uint32_t sliceTokenEndIndexInExpert =
            expertIdx == waveRange.end.expertIdx ? waveRange.end.tokenIndexInExpert : expertTokenCount;
        uint32_t sliceTokenCount = sliceTokenEndIndexInExpert - sliceTokenStartIndexInExpert;
        if (sliceTokenCount != 0U) {
            uint64_t sliceGlobalEndIndex =
                static_cast<uint64_t>(gmm2State.globalTokenStartIndex) + sliceTokenEndIndexInExpert;
            bool isFinalCombine = waveRange.end.expertIdx >= commonConfig_.moeExpertPerRank &&
                                  sliceGlobalEndIndex >= waveRange.end.globalTokenIndex;
            // W4 的 GMM2/Combine 调度集中在基类，派生模板只负责提供当前专家 slice。
            // 后一级独立发牌游标只在命中实测形状族时启用；不命中时与前一级共用原来那个起点，
            // 推进方式与上游逐句相同。两级共用时后一级的推进会改变下一轮前一级的发牌起点。
            uint32_t& gmm2Cursor = waveTuningActive_ ? gmm2StartBlockIdx_ : startBlockIdx_;
            RunGmm2CombineForExpert(gmm2State, gmm2AddrInfo, gmm2Cursor, sliceTokenStartIndexInExpert, sliceTokenCount,
                                    combineBufferConfig, combineRowSequence, isFinalCombine, pipeline);
        }
    }
    if (combineQuantMode != COMBINE_NO_QUANT) {
        DrainCombineRowBuffers(combineRowSequence, combineBufferConfig.rowBufferCount);
    } else if (IsCombineDedupOn(params_.tilingData->compute.dedupMode)) {
        DrainCombineRowBuffersDedup(combineRowSequence, combineBufferConfig.rowBufferCount);
    }
    UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM2, ++gmm2Count);
}

// 由 arch35 在 AIV0 上调用：等待输入准备或共享计算的搬出完成，再由 MoE 复用 UB。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::SyncBeforeMoeExpertStages()
{
    // 权重转换先由 MTE2 搬入权重，需等待前序搬出完成后再覆盖 UB。
    PipeFence<PIPE_MTE3, PIPE_MTE2, SYNC_EVENT_ID3>();
}

/*
 * 按 GMM1 调度负载将专家划分为动态 Wave。启动阶段先 Dispatch 第一个完整 Wave；稳态阶段由 AIV1
 * 按专家 slice 交替执行下一 Wave 的 Dispatch 和当前 Wave 的 Activation，同时 AIC/AIV0 执行当前 Wave 的 GMM1。
 * 整 Wave 与专家 slice 都向 DispatchTokenRange 传入显式 [begin, end) 范围。当前 Wave 完成后立即启动
 * GMM2/Combine，无需等待所有专家的 GMM1。
 * 大 bs 下 GMM2 滞后一拍：wave w 的 GMM2/Combine 延至 GMM1(w+1) 之后，用下一 Wave 的 GMM1
 * 覆盖 AIC 等激活的自旋（对齐 A8W8 的 gmm2LaggedTarget 设计；A8W4 的 AIV0 prologue 与
 * AIV1 combine 在 GMM2 调用内均有实活，故三角色整调用同序滞后）。
 */
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::ProcessMoeExpertStages(
    Gmm1ActivationSync& gmm1ActivationSync, Gmm2CombineSync& gmm2CombineSync)
{
    const uint8_t combineQuantMode = params_.tilingData->combineQuantMode;
    // GMM1/GMM2 交错流水只记录一次阶段入口，各 Wave 完成轮次由独立计数记录。
    exceptionDump_.UpdateStage(MegaMoeImpl::Stage::MOE_GMM1_ACTIVATION);
    DispatchBuffInit();
    PrepareW4MoeCountAndDedupTables();
    WaveCombineBufferConfig combineBufferConfig = InitW4MoeCombineBuffers(combineQuantMode);

    GMMAddrInfo gmm1AddrInfo{};
    GMMAddrInfo gmm2AddrInfo{};
    InitMoeRingReuseBuffers(gmm1AddrInfo);
    InitMoeRingReuseBuffers(gmm2AddrInfo);
    gmm1AddrInfo.gmm1ActivationSync = &gmm1ActivationSync;
    if (combineQuantMode == COMBINE_NO_QUANT) {
        // combine 去重开时不挂握手对象：W4 路径的握手启用位在非量化 combine 下为真
        // （见 gmm2_combine.h 对编译器问题的说明），AIC 是否真握手靠这里挂/不挂 + mmad 处判空决定；
        // 去重开时 AIV1 不做逐 tile 消费，挂上 AIC 会死等 credit。
        if (!IsCombineDedupOn(params_.tilingData->compute.dedupMode)) {
            gmm2AddrInfo.gmm2CombineSync = &gmm2CombineSync;
        }
    }

    ExpertTokenPosition dispatchPosition = DispatchFirstWave();
    EnterSteadyDispatch();
    using Config = GmmKernel::Config<true, typename MoeQuantConfig::QuantOutType, MoeWeightType, bfloat16_t,
                                     typename MoeQuantConfig::QuantScaleType, typename MoeQuantConfig::QuantScaleType,
                                     false, false, false, true>;
    if constexpr (g_coreType == AIC) {
        typename Config::BlockMmad blockMmad(params_.tilingData->a8w4L1Layout);
        RunMoeExpertLoopDispatched(gmm1AddrInfo, gmm2AddrInfo, dispatchPosition, combineBufferConfig,
                                   BlockContext{&blockMmad});
    } else if (MegaMoeHardwarePolicy::GetSubBlockIdx() == 0U) {
        typename Config::BlockPrologue blockPrologue(params_.tilingData->a8w4L1Layout);
        RunMoeExpertLoopDispatched(gmm1AddrInfo, gmm2AddrInfo, dispatchPosition, combineBufferConfig,
                                   BlockContext{&blockPrologue});
    } else {
        RunMoeExpertLoopDispatched(gmm1AddrInfo, gmm2AddrInfo, dispatchPosition, combineBufferConfig, BlockContext{});
    }
}

template <TemplateMegaMoeA8W4WaveTypeClass>
template <bool kTuned, bool kDirect>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::RunMoeExpertLoop(
    GMMAddrInfo& gmm1AddrInfo, GMMAddrInfo& gmm2AddrInfo, ExpertTokenPosition dispatchPosition,
    WaveCombineBufferConfig& combineBufferConfig, const BlockContext& pipeline)
{
    uint64_t gmm1Count = 0U;
    uint64_t gmm2Count = 0U;
    uint32_t combineRowSequence = 0U;
    ExpertLoopState gmm1State = CreateExpertLoopState(commonConfig_);
    ExpertLoopState gmm2State = CreateExpertLoopState(commonConfig_);
    const uint32_t gmm1TilesPerMGroup =
        Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim, static_cast<uint32_t>(L1_TILE_N));
    // GMM2 滞后一拍门控：a8w4 自 GMM2_LAG_MIN_TOKEN_NUM_A8W4 起启用（A8W8 与 arch92 仍是 4096）；
    // 2048 档实测同享滞后收益。关闭态与"当前 Wave 完成后立即消费"逐语句等价。
    // 滞后方式按档位表取：0＝全部核组滞后（原行为）；1＝奇数号核组不滞后，两半全程错开。
    // 判据用矩阵核块号（＝核组号），故同组三角色取值一致。
    // 降到 2048 的门槛只给命中实测形状族的实例；未命中的实例保留上游 4096，
    // 使「未命中走原有路径」对波序也成立。
    const uint32_t lagMinTokenNum = waveTuningActive_ ? GMM2_LAG_MIN_TOKEN_NUM_A8W4 : GMM2_LAG_MIN_TOKEN_NUM_DEFAULT;
    const bool lagByShape = commonConfig_.tokenNum >= lagMinTokenNum;
    const bool oddCoreGroup = IsOddCoreGroup();
    const bool gmm2LagActive = (waveLagMode_ == 1U && oddCoreGroup) ? false : lagByShape;
    bool hasPendingWave = false;
    ExpertTokenRange pendingWaveRange{};
    ExpertTokenPosition gmm1Position{};
    while (gmm1Position.expertIdx < commonConfig_.moeExpertPerRank) {
        ExpertTokenRange waveRange = this->template ProcessNextDispatchAndCurrentGmm1<kTuned>(
            gmm1Position, dispatchPosition, gmm1State, gmm1AddrInfo, startBlockIdx_, gmm1TilesPerMGroup, pipeline);
        gmm1Position = waveRange.end;
        UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM1, ++gmm1Count);
        if (!gmm2LagActive) {
            RunGmm2CombineForWaveRange(waveRange, gmm2State, gmm2AddrInfo, combineBufferConfig, combineRowSequence,
                                       gmm2Count, pipeline);
        } else {
            if (hasPendingWave) {
                RunGmm2CombineForWaveRange(pendingWaveRange, gmm2State, gmm2AddrInfo, combineBufferConfig,
                                           combineRowSequence, gmm2Count, pipeline);
            }
            if constexpr (kDirect) {
                // 首波 GMM2/Combine 当轮直发，不进滞后链（首波 GMM1 之后设备已有可消费的激活，
                // 直发省掉首波在滞后链上多等一拍）；其余波照旧登记。
                if (waveRange.begin.paddedTokenIndex == 0U) {
                    RunGmm2CombineForWaveRange(waveRange, gmm2State, gmm2AddrInfo, combineBufferConfig,
                                               combineRowSequence, gmm2Count, pipeline);
                } else {
                    pendingWaveRange = waveRange;
                    hasPendingWave = true;
                }
            } else {
                pendingWaveRange = waveRange;
                hasPendingWave = true;
            }
        }
    }
    // 滞后流水收尾：三角色共同补跑最后一个 Wave 的 GMM2/Combine。
    if (hasPendingWave) {
        RunGmm2CombineForWaveRange(pendingWaveRange, gmm2State, gmm2AddrInfo, combineBufferConfig, combineRowSequence,
                                   gmm2Count, pipeline);
    }
}

template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::Process()
{
    this->ProcessWave(*this);
}

} // namespace MegaMoeImpl

#undef TemplateMegaMoeA8W4WaveTypeClass
#undef TemplateMegaMoeA8W4WaveTypeFunc

#endif
