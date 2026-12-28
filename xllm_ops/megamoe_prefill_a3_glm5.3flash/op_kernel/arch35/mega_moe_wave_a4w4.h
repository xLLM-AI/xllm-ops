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
 * \file mega_moe_wave_a4w4.h
 * \brief MegaMoe A4W4 动态 Wave 调度
 */

#ifndef MEGA_MOE_WAVE_A4W4_H
#define MEGA_MOE_WAVE_A4W4_H

#include "../arch35_92/common/mega_moe_utils.h"
#include "mega_moe_arch35.h"

namespace MegaMoeImpl {

#define TemplateMegaMoeA4W4WaveTypeClass \
    typename XType, typename OutputType, typename TopkWeightsType, typename MoeWeightType, int32_t MoeQuantMode, \
        typename SharedWeightType, int32_t SharedQuantMode, int32_t MoeWeight1Format, int32_t MoeWeight2Format, \
        int32_t SharedWeight1Format, int32_t SharedWeight2Format
#define TemplateMegaMoeA4W4WaveTypeFunc \
    XType, OutputType, TopkWeightsType, MoeWeightType, MoeQuantMode, SharedWeightType, SharedQuantMode, \
        MoeWeight1Format, MoeWeight2Format, SharedWeight1Format, SharedWeight2Format

template <TemplateMegaMoeA4W4WaveTypeClass>
class MegaMoeA4W4Wave : public MegaMoe<TemplateMegaMoeA4W4WaveTypeFunc> {
private:
    using MegaMoeBase = MegaMoe<TemplateMegaMoeA4W4WaveTypeFunc>;
    friend MegaMoeBase;

public:
    using MegaMoeBase::Init;
    __aicore__ inline void Process();

private:
    using MoeQuantConfig = typename MegaMoeBase::MoeQuantConfig;
    using ActivationType = typename MegaMoeBase::ActivationType;
    using QuantScaleOutType = typename MoeQuantConfig::QuantScaleType;
    using Gmm1Config =
        GmmKernel::Config<false, typename MoeQuantConfig::QuantOutType, typename MoeQuantConfig::QuantOutType,
                          bfloat16_t, typename MoeQuantConfig::QuantScaleType, typename MoeQuantConfig::QuantScaleType,
                          MoeWeight1Format != FORMAT_ND, false, false, true>;
    using Gmm1Context = typename Gmm1Config::MmadContext;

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
    using MegaMoeBase::commonConfig_;
    using MegaMoeBase::countWorkspace_;
    using MegaMoeBase::epilogueOp_;
    using MegaMoeBase::gmmExecutionConfig_;
    using MegaMoeBase::mGroupsPerWave_;
    using MegaMoeBase::moeWeightTensorListAddrs_;
    using MegaMoeBase::params_;
    using MegaMoeBase::startBlockIdx_;
    using MegaMoeBase::tokenDispatchConfig_;
    using MegaMoeBase::tokenDispatchScratch_;
    using MegaMoeBase::waveCombineScratch_;
    using MegaMoeBase::waveCombineDedupScratch_;
    using MegaMoeBase::syncWorkspaceLayout_;

    __aicore__ inline bool IsPositionWithinWave(const ExpertTokenPosition& position, uint32_t waveMGroupCount) const
    {
        return position.expertIdx < commonConfig_.moeExpertPerRank && waveMGroupCount < mGroupsPerWave_;
    }

    __aicore__ inline void RunGmm1ActivationForExpert(ExpertLoopState& state, GMMAddrInfo& gmmAddrInfo,
                                                      GmmRuntimeState& runtimeState, uint32_t tokenStartIndexInExpert,
                                                      uint32_t sliceTokenCount, uint32_t gmm1TilesPerMGroup,
                                                      Gmm1Context& context);
    __aicore__ inline ExpertTokenPosition DispatchFirstWave();
    __aicore__ inline void DispatchNextWaveExpertSlice(ExpertTokenPosition& dispatchPosition,
                                                       uint32_t& nextDispatchWaveMGroupCount);
    __aicore__ inline ExpertTokenRange ProcessNextDispatchAndCurrentGmm1(
        const ExpertTokenPosition& waveBeginPosition, ExpertTokenPosition& dispatchPosition, ExpertLoopState& gmm1State,
        GMMAddrInfo& gmm1AddrInfo, GmmRuntimeState& runtimeState, uint32_t gmm1TilesPerMGroup);
    __aicore__ inline void ProcessCurrentWaveGmm2Loop(const ExpertTokenRange& waveRange, ExpertLoopState& gmm2State,
                                                      GMMAddrInfo& gmm2AddrInfo,
                                                      WaveCombineBufferConfig& combineBufferConfig,
                                                      uint32_t& combineRowSequence,
                                                      const typename MegaMoeBase::A8W4BlockContext& context);
    __aicore__ inline void ProcessCurrentWaveGmm2(const ExpertTokenRange& waveRange, ExpertLoopState& gmm2State,
                                                  GMMAddrInfo& gmm2AddrInfo,
                                                  WaveCombineBufferConfig& combineBufferConfig,
                                                  uint32_t& combineRowSequence);
    __aicore__ inline void SyncBeforeMoeExpertStages();
    __aicore__ inline void ProcessMoeExpertStages(Gmm1ActivationSync& gmm1ActivationSync,
                                                  Gmm2CombineSync& gmm2CombineSync);
};

// A4W4 的 GMM1 使用 generic kernel，Activation 将中间结果提升为 FP8 后供 GMM2 使用。
template <TemplateMegaMoeA4W4WaveTypeClass>
__aicore__ inline void MegaMoeA4W4Wave<TemplateMegaMoeA4W4WaveTypeFunc>::RunGmm1ActivationForExpert(
    ExpertLoopState& state, GMMAddrInfo& gmmAddrInfo, GmmRuntimeState& runtimeState, uint32_t tokenStartIndexInExpert,
    uint32_t sliceTokenCount, uint32_t gmm1TilesPerMGroup, Gmm1Context& context)
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    uint32_t problemTileCount = GetMGroupCountForRows(sliceTokenCount, GMM1_TILE_M) * gmm1TilesPerMGroup;
    if (HandleWaveProblemWithoutWork(problemTileCount, gmmExecutionConfig_.blockJob, runtimeState.startBlockIdx)) {
        return;
    }
    const bool TopkWeightsPrefetch = params_.tilingData->isTopkWeightsPrefetch;
    UpdateMoeExpertGmm1GlobalBuffer<typename MoeQuantConfig::QuantStorageType, MoeWeightType,
                                    typename MoeQuantConfig::ActivationQuantOutType,
                                    typename MoeQuantConfig::QuantScaleType, MoeQuantConfig::A_ELEMS_PER_BYTE, false>(
        TopkWeightsPrefetch, gmmExecutionConfig_, syncWorkspaceLayout_, workspace, buffer, moeWeightTensorListAddrs_,
        epilogueOp_, gmmAddrInfo, state, commonConfig_.gmm1OutputDim / commonConfig_.activationOutputDivisor,
        tokenStartIndexInExpert);
    ProblemShape sliceProblemShape = state.problemShape;
    Get<M_VALUE>(sliceProblemShape) = sliceTokenCount;
    // 仅允许完整专家绕过 L2，MMAD 还会检查单 M tile 和搬入对齐。
    // 输出总宽度与 N tile 对齐，保证门控拼接时 gate/up 两段起点对齐。
    const bool allowWeightL2Bypass = tokenStartIndexInExpert == 0U &&
                                     sliceTokenCount == static_cast<uint32_t>(Get<M_VALUE>(state.problemShape)) &&
                                     commonConfig_.gmm1OutputDim % L1_TILE_N == 0U;
    RunGmm1Generic<typename MoeQuantConfig::QuantOutType, typename MoeQuantConfig::ActivationQuantOutType,
                   typename MoeQuantConfig::QuantOutType, bfloat16_t, typename MoeQuantConfig::QuantScaleType,
                   typename MoeQuantConfig::QuantScaleType, MoeWeight1Format != FORMAT_ND, GMM1_TILE_M, false, true>(
        TopkWeightsPrefetch, epilogueOp_, params_, sliceProblemShape, gmmAddrInfo, runtimeState.startBlockIdx,
        runtimeState.vecSetSyncCom, gmmExecutionConfig_.blockJob,
        static_cast<uint32_t>(state.globalTokenStartIndex) + tokenStartIndexInExpert, state.expertIdx,
        runtimeState.pingpongIdx, commonConfig_.activationOutputDivisor, allowWeightL2Bypass, &context);
}

template <TemplateMegaMoeA4W4WaveTypeClass>
__aicore__ inline ExpertTokenPosition MegaMoeA4W4Wave<TemplateMegaMoeA4W4WaveTypeFunc>::DispatchFirstWave()
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    ExpertTokenPosition dispatchPosition{};
    // 启动阶段：GMM1 开始消费输入前，由 AIV1 先 Dispatch 第一个完整 Wave。
    if constexpr (g_coreType == AIV) {
        if (MegaMoeHardwarePolicy::GetSubBlockIdx() != 1U) {
            return dispatchPosition;
        }
        ExpertTokenRange firstDispatchRange{dispatchPosition, dispatchPosition};
        ExpertTokenPosition plannedDispatchPosition = dispatchPosition;
        uint32_t firstDispatchWaveMGroupCount = 0U;
        while (IsPositionWithinWave(plannedDispatchPosition, firstDispatchWaveMGroupCount)) {
            ExpertTokenRange nextDispatchRange = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(
                workspace.routing.recvCounts.get_ptr(buffer), countWorkspace_, commonConfig_.moeExpertPerRank,
                mGroupsPerWave_, firstDispatchWaveMGroupCount, plannedDispatchPosition);
            plannedDispatchPosition = nextDispatchRange.end;
            firstDispatchRange.end = nextDispatchRange.end;
        }
        // count-table 准备刚完成，UB prefix 仍有效；首 WAVE 无需从 GM 备份重复恢复。
        DispatchTokenRange<ActivationType, QuantScaleOutType, GMM1_TILE_M>(
            params_.tilingData->isTopkWeightsPrefetch, params_.tilingData->topkIndexTypeBytes, tokenDispatchConfig_,
            commonConfig_, gmmExecutionConfig_.blockJob, syncWorkspaceLayout_, params_, g_winRankAddr_,
            tokenDispatchScratch_, firstDispatchRange);
        // 首 WAVE 的全部数据和 ready flag 发布完成后，再提交 Dispatch 进度。
        dispatchPosition = plannedDispatchPosition;
    }
    return dispatchPosition;
}

template <TemplateMegaMoeA4W4WaveTypeClass>
__aicore__ inline void MegaMoeA4W4Wave<TemplateMegaMoeA4W4WaveTypeFunc>::DispatchNextWaveExpertSlice(
    ExpertTokenPosition& dispatchPosition, uint32_t& nextDispatchWaveMGroupCount)
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    if constexpr (g_coreType == AIV) {
        if (MegaMoeHardwarePolicy::GetSubBlockIdx() != 1U) {
            return;
        }
        ExpertTokenRange nextExpertDispatchRange = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(
            workspace.routing.recvCounts.get_ptr(buffer), countWorkspace_, commonConfig_.moeExpertPerRank,
            mGroupsPerWave_, nextDispatchWaveMGroupCount, dispatchPosition);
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

template <TemplateMegaMoeA4W4WaveTypeClass>
__aicore__ inline ExpertTokenRange MegaMoeA4W4Wave<TemplateMegaMoeA4W4WaveTypeFunc>::ProcessNextDispatchAndCurrentGmm1(
    const ExpertTokenPosition& waveBeginPosition, ExpertTokenPosition& dispatchPosition, ExpertLoopState& gmm1State,
    GMMAddrInfo& gmm1AddrInfo, GmmRuntimeState& runtimeState, uint32_t gmm1TilesPerMGroup)
{
    // 波内复用 GMM1 的 L1 和事件，析构时归还给 GMM2。
    Gmm1Context context;
    ExpertTokenRange waveRange{waveBeginPosition, waveBeginPosition};
    uint32_t currentWaveMGroupCount = 0U;
    bool currentWaveNeedsGmm1 = true;
    uint32_t nextDispatchWaveMGroupCount = 0U;
    bool nextWaveNeedsDispatch = false;
    if constexpr (g_coreType == AIV) {
        if (MegaMoeHardwarePolicy::GetSubBlockIdx() == 1U) {
            nextWaveNeedsDispatch = IsPositionWithinWave(dispatchPosition, nextDispatchWaveMGroupCount);
        }
    }
    // 两侧进度可能不同：只有当前计算和下一 Wave 的 Dispatch 都结束后，才能切换到当前 Wave 的 GMM2。
    while (currentWaveNeedsGmm1 || nextWaveNeedsDispatch) {
        // AIV1 每轮先发送下一 Wave 的一个专家 slice，再处理当前 Wave 的一个专家 slice。
        if (nextWaveNeedsDispatch) {
            DispatchNextWaveExpertSlice(dispatchPosition, nextDispatchWaveMGroupCount);
            nextWaveNeedsDispatch = IsPositionWithinWave(dispatchPosition, nextDispatchWaveMGroupCount);
        }
        if (currentWaveNeedsGmm1) {
            if (waveRange.end.tokenIndexInExpert == 0U) {
                this->template PrepareGmmExpertState<true>(gmm1State, waveRange.end.expertIdx);
            }
            uint32_t expertTokenCount = static_cast<uint32_t>(Get<M_VALUE>(gmm1State.problemShape));
            uint32_t sliceTokenStartIndexInExpert = waveRange.end.tokenIndexInExpert;
            uint32_t sliceTokenCount = AdvanceExpertTokenPositionInWave<GMM1_TILE_M>(
                expertTokenCount, mGroupsPerWave_, currentWaveMGroupCount, waveRange.end);
            if (sliceTokenCount != 0U) {
                RunGmm1ActivationForExpert(gmm1State, gmm1AddrInfo, runtimeState, sliceTokenStartIndexInExpert,
                                           sliceTokenCount, gmm1TilesPerMGroup, context);
            }
            currentWaveNeedsGmm1 = IsPositionWithinWave(waveRange.end, currentWaveMGroupCount);
        }
    }
    return waveRange;
}

template <TemplateMegaMoeA4W4WaveTypeClass>
__aicore__ inline void MegaMoeA4W4Wave<TemplateMegaMoeA4W4WaveTypeFunc>::ProcessCurrentWaveGmm2Loop(
    const ExpertTokenRange& waveRange, ExpertLoopState& gmm2State, GMMAddrInfo& gmm2AddrInfo,
    WaveCombineBufferConfig& combineBufferConfig, uint32_t& combineRowSequence,
    const typename MegaMoeBase::A8W4BlockContext& context)
{
    uint32_t waveGmm2ExpertEndExclusive = waveRange.end.expertIdx + (waveRange.end.tokenIndexInExpert == 0U ? 0U : 1U);
    for (uint32_t expertIdx = waveRange.begin.expertIdx; expertIdx < waveGmm2ExpertEndExclusive; ++expertIdx) {
        uint32_t sliceTokenStartIndexInExpert =
            expertIdx == waveRange.begin.expertIdx ? waveRange.begin.tokenIndexInExpert : 0U;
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
            RunGmm2CombineForExpert(gmm2State, gmm2AddrInfo, startBlockIdx_, sliceTokenStartIndexInExpert,
                                    sliceTokenCount, combineBufferConfig, combineRowSequence, isFinalCombine, context);
        }
    }
}

template <TemplateMegaMoeA4W4WaveTypeClass>
__aicore__ inline void MegaMoeA4W4Wave<TemplateMegaMoeA4W4WaveTypeFunc>::ProcessCurrentWaveGmm2(
    const ExpertTokenRange& waveRange, ExpertLoopState& gmm2State, GMMAddrInfo& gmm2AddrInfo,
    WaveCombineBufferConfig& combineBufferConfig, uint32_t& combineRowSequence)
{
    const uint8_t combineQuantMode = params_.tilingData->combineQuantMode;
    // 去重 combine：进 wave 前预挂事件（与函数尾的 Drain 配对，条件逐字一致）。
    if (combineQuantMode == COMBINE_NO_QUANT) {
        if (IsCombineDedupOn(params_.tilingData->compute.dedupMode)) {
            ArmWaveCombineDedupEvents();
        }
    }
    // GMM2 调度与 Combine 量化模式无关：统一按当前 WAVE 覆盖的专家 slice 顺序推进。
    using Config = GmmKernel::Config<true, typename MoeQuantConfig::ActivationQuantOutType, MoeWeightType, bfloat16_t,
                                     typename MoeQuantConfig::QuantScaleType, typename MoeQuantConfig::QuantScaleType>;
    if (g_coreType == AscendC::AIC || MegaMoeHardwarePolicy::GetSubBlockIdx() == 0U) {
        typename Config::BlockContext::Block block(params_.tilingData->a8w4L1Layout);
        ProcessCurrentWaveGmm2Loop(waveRange, gmm2State, gmm2AddrInfo, combineBufferConfig, combineRowSequence,
                                   {&block});
    } else {
        ProcessCurrentWaveGmm2Loop(waveRange, gmm2State, gmm2AddrInfo, combineBufferConfig, combineRowSequence, {});
    }
    if (combineQuantMode != COMBINE_NO_QUANT) {
        DrainCombineRowBuffers(combineRowSequence, combineBufferConfig.rowBufferCount);
    } else if (IsCombineDedupOn(params_.tilingData->compute.dedupMode)) {
        DrainCombineRowBuffersDedup(combineRowSequence, combineBufferConfig.rowBufferCount);
    }
}

// 由 arch35 在 AIV0 上调用：等待输入准备或共享计算的搬出完成，再由 MoE 复用 UB。
template <TemplateMegaMoeA4W4WaveTypeClass>
__aicore__ inline void MegaMoeA4W4Wave<TemplateMegaMoeA4W4WaveTypeFunc>::SyncBeforeMoeExpertStages()
{
    if (params_.tilingData->isTopkWeightsPrefetch) {
        // topk 权重在激活量化阶段同步计算时，从 GM 搬入 GMM1 结果，MTE2 写 UB 前等待前序搬出完成。
        PipeFence<PIPE_MTE3, PIPE_MTE2, SYNC_EVENT_ID3>();
    } else {
        // 直接 UB 激活由 Vector 写入中间值，需等待前序搬出完成。
        PipeFence<PIPE_MTE3, PIPE_V, SYNC_EVENT_ID3>();
    }
}

/*
 * 按专家顺序将 token 划分为连续 Wave。Wave 以 256 行 M group 为单位，根据 GMM1 的 N tile 数
 * 控制总负载；空间不足时可在专家内部切分，但同一 Wave 的 GMM1 和 GMM2 始终处理相同的 token 范围。
 *
 * Dispatch 预取用于提前准备下一 Wave 的 GMM1 输入。启动阶段先 Dispatch 第一个完整 Wave；稳态阶段
 * 由 AIV1 按专家 slice 交替执行下一 Wave 的 Dispatch 和当前 Wave 的 Activation，同时 AIC/AIV0 执行当前
 * Wave 的 GMM1。整 Wave 与专家 slice 都向 DispatchTokenRange 传入显式 [begin, end) 范围。当前 Wave
 * 完成后执行其 GMM2/Combine，再切换到已经准备好的下一 Wave。
 */
template <TemplateMegaMoeA4W4WaveTypeClass>
__aicore__ inline void MegaMoeA4W4Wave<TemplateMegaMoeA4W4WaveTypeFunc>::ProcessMoeExpertStages(
    Gmm1ActivationSync& gmm1ActivationSync, Gmm2CombineSync& gmm2CombineSync)
{
    const uint8_t combineQuantMode = params_.tilingData->combineQuantMode;
    const bool topkWeightsPrefetch = params_.tilingData->isTopkWeightsPrefetch;
    // GMM1/GMM2 交错流水只记录一次阶段入口，各 Wave 完成轮次由独立计数记录。
    exceptionDump_.UpdateStage(MegaMoeImpl::Stage::MOE_GMM1_ACTIVATION);
    uint64_t gmm1Count = 0U;
    uint64_t gmm2Count = 0U;
    DispatchBuffInit();
    PrepareW4MoeCountAndDedupTables();
    WaveCombineBufferConfig combineBufferConfig = InitW4MoeCombineBuffers(combineQuantMode);
    uint32_t combineRowSequence = 0U;

    ExpertLoopState gmm1State = CreateExpertLoopState(commonConfig_);
    ExpertLoopState gmm2State = CreateExpertLoopState(commonConfig_);
    GMMAddrInfo gmm1AddrInfo{};
    GMMAddrInfo gmm2AddrInfo{};
    InitMoeRingReuseBuffers(gmm1AddrInfo);
    InitMoeRingReuseBuffers(gmm2AddrInfo);
    if (topkWeightsPrefetch) {
        gmm1AddrInfo.gmm1ActivationSync = &gmm1ActivationSync;
    }
    if (combineQuantMode == COMBINE_NO_QUANT) {
        // combine 去重开时不挂握手对象：W4 路径的握手启用位在非量化 combine 下为真
        // （见 gmm2_combine.h 对编译器问题的说明），AIC 是否真握手靠这里挂/不挂 + mmad 处判空决定；
        // 去重开时 AIV1 不做逐 tile 消费，挂上 AIC 会死等 credit。
        if (!IsCombineDedupOn(params_.tilingData->compute.dedupMode)) {
            gmm2AddrInfo.gmm2CombineSync = &gmm2CombineSync;
        }
    }

    // 同一 Block 内绑定的 1C2V 各自持有分核游标，按相同调用顺序推进并始终保持一致；
    // MoE GMM1 与 GMM2 沿用该游标持续滚动。
    int32_t vecSetSyncCom = 0;
    uint16_t gmm1PingPongIdx = 0U;
    GmmRuntimeState gmm1RuntimeState{startBlockIdx_, vecSetSyncCom, gmm1PingPongIdx};

    const uint32_t gmm1TilesPerMGroup =
        Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim, static_cast<uint32_t>(L1_TILE_N));

    ExpertTokenPosition dispatchPosition = DispatchFirstWave();
    EnterSteadyDispatch();
    ExpertTokenPosition gmm1Position{};
    while (gmm1Position.expertIdx < commonConfig_.moeExpertPerRank) {
        ExpertTokenRange waveRange = ProcessNextDispatchAndCurrentGmm1(
            gmm1Position, dispatchPosition, gmm1State, gmm1AddrInfo, gmm1RuntimeState, gmm1TilesPerMGroup);
        gmm1Position = waveRange.end;
        UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM1, ++gmm1Count);
        ProcessCurrentWaveGmm2(waveRange, gmm2State, gmm2AddrInfo, combineBufferConfig, combineRowSequence);
        UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM2, ++gmm2Count);
    }

    if (!topkWeightsPrefetch) {
        Gmm1UbActivationSync::EndSync(gmm1RuntimeState.vecSetSyncCom, gmm1RuntimeState.pingpongIdx);
    }
}

template <TemplateMegaMoeA4W4WaveTypeClass>
__aicore__ inline void MegaMoeA4W4Wave<TemplateMegaMoeA4W4WaveTypeFunc>::Process()
{
    this->ProcessWave(*this);
}

} // namespace MegaMoeImpl

#undef TemplateMegaMoeA4W4WaveTypeClass
#undef TemplateMegaMoeA4W4WaveTypeFunc

#endif
