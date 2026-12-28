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
 * \file mega_moe_arch35.h
 * \brief
 */

#ifndef MEGA_MOE_ARCH35_H
#define MEGA_MOE_ARCH35_H

#include "../arch35_92/common/mega_moe_sync.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "mc2_kernel_utils.h"
#include "kernel_operator_list_tensor_intf.h"
#include "../arch35_92/common/mega_moe_types.h"
#include "../arch35_92/common/mega_moe_gm_layout.h"
#include "mega_moe_vf/mega_moe_vf.h"
#include "../arch35_92/common/mega_moe_utils.h"
#include "../arch35_92/common/mega_moe_arch35_92_exception_dump_policy.h"
#include "../arch35_92/blaze/epilogue/mega_moe_block_epilogue_activation_mx_quant.h"
#include "blaze/epilogue/mega_moe_block_epilogue_activation_bf16.h"
#include "../arch35_92/stage/mega_moe_token_quant.h"
#include "../arch35_92/stage/mega_moe_send_mask.h"
#include "../arch35_92/stage/mega_moe_workspace_reset.h"
#include "../arch35_92/stage/mega_moe_token_dispatch_dedup.h"
#include "../arch35_92/stage/mega_moe_gmm2_combine_dedup.h"
#include "../arch35_92/stage/mega_moe_unpermute.h"
#include "quantize_functions.h"
#include "stage/mega_moe_gmm1_activation_arch35.h"
#include "stage/mega_moe_gmm2_combine_arch35.h"
#include "stage/mega_moe_gmm_bf16.h"

namespace MegaMoeImpl {
using namespace AscendC;

template <typename StorageType>
struct InputPrepareSelector {
    using Config = QuantProcessConfig;
    using Scratch = QuantProcessScratch<StorageType>;
};

template <>
struct InputPrepareSelector<bfloat16_t> {
    using Config = Bf16InputConfig;
    using Scratch = Bf16InputScratch;
};

template <typename OutType, typename InType>
struct ActivationEpilogueSelector {
    using Type = BlockEpilogueActivationMxQuant<OutType, InType>;
};

template <>
struct ActivationEpilogueSelector<bfloat16_t, bfloat16_t> {
    using Type = Bf16ActivationEpilogue;
};

template <typename WeightType, int32_t QuantMode>
struct GmmBlockContextSelector {
    using Quant = QuantConfig<WeightType, QuantMode>;
    using Config = GmmKernel::Config<true, typename Quant::ActivationQuantOutType, WeightType, bfloat16_t,
                                     typename Quant::QuantScaleType, typename Quant::QuantScaleType>;
    using Type = typename Config::BlockContext;
};

template <>
struct GmmBlockContextSelector<bfloat16_t, BF16_PASSTHROUGH> {
    using Type = Bf16GmmBlockContext;
};

#define TemplateMegaMoeTypeClass \
    typename XType, typename OutputType, typename TopkWeightsType, typename MoeWeightType, int32_t MoeQuantMode, \
        typename SharedWeightType, int32_t SharedQuantMode, int32_t MoeWeight1Format, int32_t MoeWeight2Format, \
        int32_t SharedWeight1Format, int32_t SharedWeight2Format
#define TemplateMegaMoeTypeFunc \
    XType, OutputType, TopkWeightsType, MoeWeightType, MoeQuantMode, SharedWeightType, SharedQuantMode, \
        MoeWeight1Format, MoeWeight2Format, SharedWeight1Format, SharedWeight2Format

template <TemplateMegaMoeTypeClass>
class MegaMoe {
public:
    using MoeQuantConfig = QuantConfig<MoeWeightType, MoeQuantMode>;
    using SharedQuantConfig = QuantConfig<SharedWeightType, SharedQuantMode>;
    using QuantOutType = typename MoeQuantConfig::QuantOutType;
    using ActivationType = typename MoeQuantConfig::QuantStorageType;
    using SharedActivationType = typename SharedQuantConfig::QuantStorageType;
    using SharedActivationOutType = typename SharedQuantConfig::ActivationQuantOutType;
    __aicore__ inline MegaMoe(){};
    __aicore__ inline void Init(GM_ADDR context, GM_ADDR x, GM_ADDR topkIds, GM_ADDR topkWeights, GM_ADDR weight1,
                                GM_ADDR weight2, GM_ADDR xActiveMask, GM_ADDR weightScales1, GM_ADDR weightScales2,
                                GM_ADDR scales, GM_ADDR sharedWeight1, GM_ADDR sharedWeight2,
                                GM_ADDR sharedWeightScales1, GM_ADDR sharedWeightScales2, GM_ADDR yOut,
                                GM_ADDR expertTokenNumsOut, GM_ADDR workspaceGM, const MegaMoeTilingData* tilingData,
                                GM_ADDR tilingGM);

private:
    using SendMaskBufferConfig = MegaMoeSendMaskBufferConfig;

    __aicore__ inline GM_ADDR InitRuntimeContext(GM_ADDR context, const MegaMoeTilingData* tilingData);
    __aicore__ inline void InitTensorAddresses(GM_ADDR x, GM_ADDR topkIds, GM_ADDR topkWeights, GM_ADDR weight1,
                                               GM_ADDR weight2, GM_ADDR weightScales1, GM_ADDR weightScales2,
                                               GM_ADDR scales, GM_ADDR sharedWeight1, GM_ADDR sharedWeight2,
                                               GM_ADDR sharedWeightScales1, GM_ADDR sharedWeightScales2, GM_ADDR yOut,
                                               GM_ADDR expertTokenNumsOut);
    __aicore__ inline void InitMemoryLayouts(const MegaMoeTilingData* tilingData);
    __aicore__ inline void InitCommonStageConfigs(const MegaMoeTilingData* tilingData);
    __aicore__ inline void InitInputPrepareConfigs();
    __aicore__ inline uint32_t InitPreQuantScratchTensors(uint32_t scratchAddr);
    __aicore__ inline uint32_t InitQuantScratchTensors(uint32_t mxTempTensorAddr);

protected:
    using A8W4BlockContext = typename GmmBlockContextSelector<MoeWeightType, MoeQuantMode>::Type;

    __aicore__ inline void InitBaseState(GM_ADDR context, GM_ADDR x, GM_ADDR topkIds, GM_ADDR topkWeights,
                                         GM_ADDR weight1, GM_ADDR weight2, GM_ADDR weightScales1, GM_ADDR weightScales2,
                                         GM_ADDR scales, GM_ADDR sharedWeight1, GM_ADDR sharedWeight2,
                                         GM_ADDR sharedWeightScales1, GM_ADDR sharedWeightScales2, GM_ADDR yOut,
                                         GM_ADDR expertTokenNumsOut, const MegaMoeTilingData* tilingData,
                                         GM_ADDR tilingGM);
    // A16W16 经 Wave Init 的 GetImpl() 调用 MegaMoeA16W16Wave 同名实现，初始化 BF16 各阶段配置。
    __aicore__ inline void InitStageConfigs(const MegaMoeTilingData* tilingData);

    // A16W16 经 derived 调用派生类同名实现，初始化 BF16 双缓冲打包槽。
    __aicore__ inline uint32_t InitInputScratchTensors(uint32_t mxTempTensorAddr);
    __aicore__ inline void QuantizeInputTokens(const WorkRange& tokenRange);
    template <typename Derived>
    __aicore__ inline void SendAndQuantBuffInit(Derived& derived);
    template <typename Derived>
    __aicore__ inline void PrepareLocalInput(Derived& derived);
    template <typename Derived>
    __aicore__ inline void ProcessInputPreparationStage(Derived& derived,
                                                        SharedGmmStartCondition sharedGmmStartCondition);
    __aicore__ inline void WaitForInputPreparation(SharedGmmStartCondition sharedGmmStartCondition);

    __aicore__ inline void InitMoeRingReuseBuffers(GMMAddrInfo& gmmAddrInfo) const;
    __aicore__ inline void DispatchBuffInit();
    template <bool NeedCumsumReload = false>
    __aicore__ inline void PrepareMoeExpertTokenCountTable();
    __aicore__ inline void BuildMoeDedupRowDescTable();
    __aicore__ inline void PrepareW4MoeCountAndDedupTables();
    __aicore__ inline WaveCombineBufferConfig InitW4MoeCombineBuffers(uint8_t combineQuantMode);
    __aicore__ inline void ReloadDispatchCumsumRange(uint32_t firstExpertIdx, uint32_t lastExpertIdx);
    __aicore__ inline void ExportExpertTokenCounts();
    __aicore__ inline void EnterSteadyDispatch();
    __aicore__ inline void ExportAndResetExpertCounts();

    // 配置共享 GMM1 输入；A16W16 直接使用原始 BF16 输入，scale 地址置空。
    __aicore__ inline void ConfigureSharedGmm1Input(GMMAddrInfo& gmmAddrInfo, GmmExecutionConfig& gmmConfig,
                                                    Gmm1ActivationSync& sharedGmm1ActivationSync) const;
    // A16W16 经 derived 调用派生类同名实现，执行 BF16 共享 GMM1 与激活，激活输出不量化。
    __aicore__ inline void RunSharedExpertGmm1Activation(GMMAddrInfo& gmmAddrInfo, const ProblemShape& problemShape,
                                                         const GmmExecutionConfig& gmmConfig,
                                                         GmmRuntimeState& runtimeState, uint32_t sharedExpertIdx);
    // A16W16 经 derived 调用派生类同名实现，使用 BF16 激活和权重执行共享 GMM2。
    __aicore__ inline void RunSharedExpertGmm2(GMMAddrInfo& gmmAddrInfo, const ProblemShape& problemShape,
                                               uint32_t sharedExpertIdx);
    template <typename Derived>
    __aicore__ inline void ProcessSharedExpertGmm1Loop(Derived& derived, GMMAddrInfo& gmmAddrInfo,
                                                       const ProblemShape& problemShape,
                                                       const GmmExecutionConfig& sharedGmmConfig,
                                                       GmmRuntimeState& runtimeState);
    template <typename Derived>
    __aicore__ inline void ProcessSharedExpertGmm1(Derived& derived, Gmm1ActivationSync& sharedGmm1ActivationSync);
    template <typename Derived>
    __aicore__ inline void ProcessSharedExpertGmm2Loop(Derived& derived, GMMAddrInfo& gmmAddrInfo,
                                                       const ProblemShape& problemShape);
    template <typename Derived>
    __aicore__ inline void ProcessSharedExpertGmm2(Derived& derived);
    __aicore__ inline void SyncBeforeSharedExpertGmm1();

    __aicore__ inline void RunGmm2CombineForExpert(ExpertLoopState& state, GMMAddrInfo& gmmAddrInfo,
                                                   uint32_t& startBlockIdx, uint32_t tokenStartIndexInExpert,
                                                   uint32_t sliceTokenCount,
                                                   WaveCombineBufferConfig& combineBufferConfig,
                                                   uint32_t& combineRowSequence, bool isFinalCombine,
                                                   const A8W4BlockContext& pipeline);
    __aicore__ inline void CombineCompletedW4ExpertDedup(ExpertLoopState& state,
                                                         WaveCombineBufferConfig& combineBufferConfig,
                                                         uint32_t& combineRowSequence, bool isFinalCombine);
    __aicore__ inline void WaitBeforeFinalW4Combine();
    template <bool WaitForTokenCountReady>
    __aicore__ inline void PrepareGmmExpertState(ExpertLoopState& state, uint32_t expertIdx);
    template <typename Derived>
    __aicore__ inline void SyncBeforeMoeExpertStages(Derived& derived, SharedGmmStartCondition sharedGmmStartCondition);
    __aicore__ inline void ProcessTokenUnpermuteStage();
    template <typename Derived>
    __aicore__ inline void ProcessWave(Derived& derived);

    // A16W16 经 derived 调用派生类同名实现，共享专家使用直接输入启动条件。
    __aicore__ inline SharedGmmStartCondition GetSharedGmmStartCondition() const;

    typename GmmBlockContextSelector<SharedWeightType, SharedQuantMode>::Type sharedBlockContext_{};
    __gm__ Mc2MoeContext* mc2Context_{nullptr};
    Params params_{};
    ExpertWeightTensorListAddrs moeWeightTensorListAddrs_{};
    ExpertWeightTensorListAddrs sharedWeightTensorListAddrs_{};
    MoeStageCommonConfig commonConfig_{};
    GmmExecutionConfig gmmExecutionConfig_{};
    BlockWorkspaceContext countWorkspace_{};
    MoeSyncWorkspaceLayout syncWorkspaceLayout_{};
    // 单次 reset 批量元素数（与 syncWorkspaceLayout_ 描述的清零区域配套）。
    int32_t resetBatchElementCount_ = 0;
    // 输入准备各 stage（quant/mask/reset/shared-prepare/unpermute）共用的逐 AIV 任务分工。
    AivJobContext aivJob_{};
    TokenDispatchConfig tokenDispatchConfig_;
    SendMaskConfig sendMaskConfig_;
    typename InputPrepareSelector<ActivationType>::Config quantProcessConfig_;
    typename InputPrepareSelector<SharedActivationType>::Config sharedQuantProcessConfig_;
    QuantTokenBufferConfig quantTokenBufferConfig_{};
    // Wave Combine 的逻辑任务分工（block 粒度，AIV1 门控在函数内）。
    AivJobContext waveCombineJob_{};
    TokenUnpermuteConfig tokenUnpermuteConfig_;

    uint32_t k_ = 0;
    uint32_t rankId_ = 0;
    uint32_t worldSize_ = 0;
    uint32_t blockNum_ = MegaMoeHardwarePolicy::GetBlockNum();
    uint32_t blockAivNum_ = MegaMoeHardwarePolicy::GetAivBlockNum();
    uint32_t blockIdx_ = MegaMoeHardwarePolicy::GetAicBlockIdx();
    uint32_t aivCoreIdx_ = MegaMoeHardwarePolicy::GetAivBlockIdx();
    uint16_t gmm1PingPongIdx_ = 0;
    // MoE GMM1/GMM2 共用分核游标；A8W8 的共享专家 GMM2 继续沿用该游标。
    uint32_t startBlockIdx_ = 0;
    // 后一级专用发牌游标：与前一级分开，使后一级的调用时机不再影响前一级的发牌起点
    // （波序按核组奇偶分叉时，两类核组的后一级时机不同，共用一份会让前一级分叉）。
    uint32_t gmm2StartBlockIdx_ = 0;
    uint32_t sharedExpertNum_ = 0;
    uint32_t moeExpertPerRank_ = 0;
    uint32_t mGroupsPerWave_ = 1U;
    // 波序调优参数缓存（Init 内按形状选定一次；派生 wave 模板经 this-> 读）。
    uint32_t waveTailSplitMode_ = 0U;
    bool waveFirstGmm2Direct_ = false;
    uint32_t waveLagMode_ = 0;
    uint32_t wavePrefetchMode_ = 0;
    // 行组优先（共享后一级取块次序 ＋ 聚合按行组分工）是否生效：有共享专家且命中实测形状族。
    // 两处只读这一个成员，不各自求值，避免将来一处改条件而另一处没改。
    bool rowGroupFirstActive_ = false;
    // 聚合分工粒度（0＝细分）；与上面的开关同源，一轮取一次。
    uint32_t unpermuteCoresPerGroup_ = 0;
    bool waveTuningActive_ = false;

    static constexpr bool SHARED_INPUT_REUSES_MOE_QUANT =
        Std::IsSame<typename MoeQuantConfig::QuantOutType, typename SharedQuantConfig::QuantOutType>::value;
    static constexpr uint32_t GMM1_TILE_M = L1_TILE_M_256;
    typename InputPrepareSelector<ActivationType>::Scratch quantScratch_;
    typename InputPrepareSelector<SharedActivationType>::Scratch sharedQuantScratch_;
    PreQuantScratch preQuantScratch_;
    SendMaskScratch sendMaskScratch_;
    __ubuf__ int32_t* resetTensor_ = nullptr;

    using ActivationQuantOutType = typename MoeQuantConfig::ActivationQuantOutType;

    using BlockEpilogue = typename ActivationEpilogueSelector<ActivationQuantOutType, bfloat16_t>::Type;

    using SharedBlockEpilogue =
        typename ActivationEpilogueSelector<typename SharedQuantConfig::ActivationQuantOutType, bfloat16_t>::Type;
    BlockEpilogue epilogueOp_;
    SharedBlockEpilogue sharedEpilogueOp_;
    TokenDispatchScratch<ActivationType> tokenDispatchScratch_;
    WaveCombineScratch waveCombineScratch_;
    // 非量化 combine 去重的追加 UB 视图与跨行事件武装状态（排空时消费）。
    WaveCombineDedupScratch waveCombineDedupScratch_;
    TokenUnpermuteScratch tokenUnpermuteScratch_;
    MegaMoeImpl::ExceptionDumpEngine exceptionDump_;
    __gm__ MegaMoeImpl::GmmLoopCount* gmmLoopCount_{nullptr};
};

template <TemplateMegaMoeTypeClass>
__aicore__ inline uint32_t MegaMoe<TemplateMegaMoeTypeFunc>::InitInputScratchTensors(uint32_t mxTempTensorAddr)
{
    if constexpr (Std::IsSame<XType, bfloat16_t>::value) {
        return InitQuantScratchTensors(mxTempTensorAddr);
    } else {
        return InitPreQuantScratchTensors(mxTempTensorAddr);
    }
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::InitInputPrepareConfigs()
{
    quantProcessConfig_ =
        CreateQuantProcessConfig<typename MoeQuantConfig::QuantStorageType, typename MoeQuantConfig::QuantScaleType,
                                 MoeQuantConfig::A_ELEMS_PER_BYTE>(k_, params_);
    if constexpr (SHARED_INPUT_REUSES_MOE_QUANT) {
        sharedQuantProcessConfig_ = quantProcessConfig_;
    } else {
        sharedQuantProcessConfig_ = CreateQuantProcessConfig<typename SharedQuantConfig::QuantStorageType,
                                                             typename SharedQuantConfig::QuantScaleType,
                                                             SharedQuantConfig::A_ELEMS_PER_BYTE, false>(k_, params_);
    }
}

/*
 * 初始化量化路径专属的激活 Epilogue、输入准备和 Dispatch 配置。
 * A16W16 在 MegaMoeA16W16Wave 中提供同名实现，由 Wave 的 Init 通过
 * GetImpl().InitStageConfigs 调用其对应版本。
 */
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::InitStageConfigs(const MegaMoeTilingData* tilingData)
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    epilogueOp_.Init({.yGmAddr = workspace.routed.gmm2Input.data.get_ptr(buffer),
                      .yScaleGmAddr = workspace.routed.gmm2Input.scale.get_ptr(buffer),
                      .clampLimit = tilingData->clampLimit,
                      .actMode = tilingData->actMode,
                      .actSubMode = tilingData->actSubMode,
                      .activationAlpha = tilingData->activationAlpha,
                      .activationBeta = tilingData->activationBeta,
                      .topkWeightsPrefetch = tilingData->isTopkWeightsPrefetch});
    InitInputPrepareConfigs();
    tokenDispatchConfig_ = CreateTokenDispatchConfig(params_, quantProcessConfig_);
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::InitMoeRingReuseBuffers(GMMAddrInfo& gmmAddrInfo) const
{
    const auto& workspace = params_.workspace;
    gmmAddrInfo.ringReuse = {workspace.layout.mte.sync.gmm1ConsumedEpoch.template get_ptr<int32_t>(workspace.base),
                             workspace.layout.mte.sync.gmm1ConsumedRowTiles.template get_ptr<int32_t>(workspace.base),
                             workspace.layout.mte.sync.gmm2ConsumedRowTiles.template get_ptr<int32_t>(workspace.base),
                             gmmExecutionConfig_.ring.rows};
}
// ========================
// Init：初始化 & 偏移计算
// ========================
template <TemplateMegaMoeTypeClass>
__aicore__ inline GM_ADDR MegaMoe<TemplateMegaMoeTypeFunc>::InitRuntimeContext(GM_ADDR context,
                                                                               const MegaMoeTilingData* tilingData)
{
    if constexpr (g_coreType == AIV) {
        InitCopyPadding();
    }
    k_ = static_cast<uint32_t>(tilingData->compute.h);
    worldSize_ = static_cast<uint32_t>(tilingData->compute.epWorldSize);
    moeExpertPerRank_ = static_cast<uint32_t>(tilingData->compute.moeExpertPerRank);
    sharedExpertNum_ = static_cast<uint32_t>(tilingData->compute.sharedExpertNum);
    mGroupsPerWave_ = static_cast<uint32_t>(tilingData->compute.mGroupsPerWave);
    gmm1PingPongIdx_ = 0;
    startBlockIdx_ = 0;
    gmm2StartBlockIdx_ = 0;
    const WaveTuningConfig waveTuning = SelectWaveTuning(tilingData->compute, tilingData->moeGmmMode);
    waveTailSplitMode_ = waveTuning.tailSplitMode;
    waveFirstGmm2Direct_ = waveTuning.firstWaveGmm2Direct;
    waveLagMode_ = waveTuning.lagMode;
    wavePrefetchMode_ = waveTuning.prefetchMode;
    rowGroupFirstActive_ = waveTuning.active && sharedExpertNum_ > 0U;
    unpermuteCoresPerGroup_ = waveTuning.unpermuteCoresPerGroup;
    waveTuningActive_ = waveTuning.active;
    if (waveTuning.capOverride != 0U && waveTuning.capOverride < mGroupsPerWave_) {
        mGroupsPerWave_ = waveTuning.capOverride; // 只准向下覆盖；布局与环几何仍按 tiling 档位
    }
    mc2Context_ = reinterpret_cast<__gm__ Mc2MoeContext*>(context);
    rankId_ = mc2Context_->epRankId;
    GM_ADDR dumpBase = reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[rankId_]);
    for (int i = 0; i < worldSize_; i++) {
        // g_winRankAddr_从win区地址偏移60K开始用，前面60K是异常dump区
        g_winRankAddr_[i] = reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[i]) +
                            (tilingData->compute.topoType == TOPO_TYPE_MTE ? EXCEPTION_DUMP_REGION_SIZE : 0);
    }
    return dumpBase;
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::InitTensorAddresses(
    GM_ADDR x, GM_ADDR topkIds, GM_ADDR topkWeights, GM_ADDR weight1, GM_ADDR weight2, GM_ADDR weightScales1,
    GM_ADDR weightScales2, GM_ADDR scales, GM_ADDR sharedWeight1, GM_ADDR sharedWeight2, GM_ADDR sharedWeightScales1,
    GM_ADDR sharedWeightScales2, GM_ADDR yOut, GM_ADDR expertTokenNumsOut)
{
    params_.aGmAddr = x;
    params_.xScaleGmAddr = scales;
    params_.expertIdxGmAddr = topkIds;
    moeWeightTensorListAddrs_ = {
        .weight1 = weight1, .weightScales1 = weightScales1, .weight2 = weight2, .weightScales2 = weightScales2};
    if (sharedExpertNum_ > 0U) {
        sharedWeightTensorListAddrs_ = {.weight1 = sharedWeight1,
                                        .weightScales1 = sharedWeightScales1,
                                        .weight2 = sharedWeight2,
                                        .weightScales2 = sharedWeightScales2};
    }
    params_.y2GmAddr = yOut;
    params_.expertTokenNumsOutGmAddr = expertTokenNumsOut;
    params_.probsGmAddr = topkWeights;
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::InitMemoryLayouts(const MegaMoeTilingData* tilingData)
{
    params_.communication.base = g_winRankAddr_[rankId_];
    params_.workspace.layout = WorkspaceLayout(tilingData->compute);
    params_.communication.layout = PeermemInfo(tilingData->comm, params_.workspace.layout.workspaceSize);
    params_.workspace.base = params_.communication.layout.workspace.get_ptr(params_.communication.base);
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::InitCommonStageConfigs(const MegaMoeTilingData* tilingData)
{
    const auto& compute = tilingData->compute;
    aivJob_ = {.jobIndex = aivCoreIdx_, .totalJobs = blockAivNum_};
    const uint32_t activationOutputDivisor = GetActivationOutputDivisor(tilingData->actMode);
    commonConfig_ = {.rankId = rankId_,
                     .worldSize = worldSize_,
                     .moeExpertPerRank = moeExpertPerRank_,
                     .sharedExpertNum = sharedExpertNum_,
                     .tokenNum = static_cast<uint32_t>(tilingData->compute.bs),
                     .topK = static_cast<uint32_t>(tilingData->compute.topK),
                     .tokenHiddenDim = k_,
                     .gmm1OutputDim = static_cast<uint32_t>(tilingData->compute.hiddenDim),
                     .activationOutputDivisor = activationOutputDivisor};
    // 共享专家启用时仅 AIV1 发送，按核组连续编号；其余情况按全体 AIV 编号。
    const uint32_t sendJobIdx = sharedExpertNum_ > 0U ? blockIdx_ : aivCoreIdx_;
    sendMaskConfig_ = CreateSendMaskConfig(params_, sendJobIdx);

    const int64_t maxOutput = static_cast<int64_t>(compute.maxOutputSize);
    const int32_t dispatchFlagSlotsPerExpert =
        static_cast<int32_t>(Ops::Base::CeilDiv(maxOutput, static_cast<int64_t>(GMM1_TILE_M))) * INT_CACHELINE;
    const int32_t activationFlagSlotsPerExpert =
        static_cast<int32_t>(Ops::Base::CeilDiv(maxOutput, static_cast<int64_t>(L1_TILE_M_256))) * INT_CACHELINE;
    countWorkspace_ = {.blockIdx = blockIdx_, .blockNum = static_cast<uint32_t>(compute.aicNum)};
    syncWorkspaceLayout_ = {.dispatchFlagSlotCountPerExpert = dispatchFlagSlotsPerExpert,
                            .activationFlagSlotCountPerExpert = activationFlagSlotsPerExpert};
    gmmExecutionConfig_ = {.ring = compute.ring,
                           .blockJob = {.jobIndex = blockIdx_, .totalJobs = blockNum_},
                           .isPerExpertWeightTensor = tilingData->isPerExpertWeightTensor};
    waveCombineJob_ = {.jobIndex = blockIdx_, .totalJobs = blockNum_};
    quantTokenBufferConfig_ = {.quantTokenSizeBytes = 0U};
    if constexpr (g_coreType == AIV) {
        if (tilingData->combineQuantMode != COMBINE_NO_QUANT) {
            quantTokenBufferConfig_ = CreateQuantTokenBufferConfig(k_);
        }
    }
    tokenUnpermuteConfig_ = {.job = {.jobIndex = aivCoreIdx_, .totalJobs = blockAivNum_},
                             .quantTokenSizeBytes = quantTokenBufferConfig_.quantTokenSizeBytes,
                             .fullTokenChunkJobCount = tilingData->unpermuteFullTokenChunkCoreCount,
                             .fullTokenChunkConfig = tilingData->unpermuteConfigForFullTokenChunk,
                             .tailTokenChunkConfig = tilingData->unpermuteConfigForTailTokenChunk};
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::InitBaseState(
    GM_ADDR context, GM_ADDR x, GM_ADDR topkIds, GM_ADDR topkWeights, GM_ADDR weight1, GM_ADDR weight2,
    GM_ADDR weightScales1, GM_ADDR weightScales2, GM_ADDR scales, GM_ADDR sharedWeight1, GM_ADDR sharedWeight2,
    GM_ADDR sharedWeightScales1, GM_ADDR sharedWeightScales2, GM_ADDR yOut, GM_ADDR expertTokenNumsOut,
    const MegaMoeTilingData* tilingData, GM_ADDR tilingGM)
{
    GM_ADDR dumpBase = InitRuntimeContext(context, tilingData);
    params_.tilingData = tilingData;
    InitTensorAddresses(x, topkIds, topkWeights, weight1, weight2, weightScales1, weightScales2, scales, sharedWeight1,
                        sharedWeight2, sharedWeightScales1, sharedWeightScales2, yOut, expertTokenNumsOut);
    InitMemoryLayouts(tilingData);
#if defined(ASCENDC_OOM) && ASCENDC_OOM == 1
    // HCCL 窗口: 逐 rank 登记整窗(ccl_buffer_size), 覆盖头部异常 dump 区、通信布局区与 workspace 区
    for (int i = 0; i < worldSize_; i++) {
        OOMRegisterRange(reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[i]), tilingData->cclBufferSize);
    }
    // tiling 常驻 GM: 本算子 tiling 大, 会被 DataCopy 搬入 UB, 不在框架登记集
    OOMRegisterRange(tilingGM, sizeof(MegaMoeTilingData));
#endif
    InitCommonStageConfigs(tilingData);

    gmmLoopCount_ = MegaMoeImpl::RegisterMegaMoeExceptionDump(exceptionDump_, dumpBase, tilingGM, params_.tilingData,
                                                              params_.communication.layout, params_.communication.base,
                                                              reinterpret_cast<GM_ADDR>(&mc2Context_->epRankId));
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::Init(
    GM_ADDR context, GM_ADDR x, GM_ADDR topkIds, GM_ADDR topkWeights, GM_ADDR weight1, GM_ADDR weight2,
    GM_ADDR xActiveMask, GM_ADDR weightScales1, GM_ADDR weightScales2, GM_ADDR scales, GM_ADDR sharedWeight1,
    GM_ADDR sharedWeight2, GM_ADDR sharedWeightScales1, GM_ADDR sharedWeightScales2, GM_ADDR yOut,
    GM_ADDR expertTokenNumsOut, GM_ADDR workspaceGM, const MegaMoeTilingData* tilingData, GM_ADDR tilingGM)
{
    InitBaseState(context, x, topkIds, topkWeights, weight1, weight2, weightScales1, weightScales2, scales,
                  sharedWeight1, sharedWeight2, sharedWeightScales1, sharedWeightScales2, yOut, expertTokenNumsOut,
                  tilingData, tilingGM);
    InitStageConfigs(tilingData);
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::EnterSteadyDispatch()
{
    if (MegaMoeHardwarePolicy::GetSubBlockIdx() == 1U) {
        // 稳态 dispatch 在途槽数：加深 MTE2/MTE3 软流水在途，取 min(调优值, host 布局槽数)。
        const int32_t steadySlots = static_cast<int32_t>(STEADY_DISPATCH_BUFFER_COUNT);
        if (steadySlots < tokenDispatchConfig_.bufferConfig.bufferCount) {
            tokenDispatchConfig_.bufferConfig.bufferCount = steadySlots;
        }
    }
}

// 普通模板 Token Dispatch 使用的 UB/GM 视图。
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::DispatchBuffInit()
{
    const uint32_t indexBytes = params_.tilingData->topkIndexTypeBytes;
    const auto& workspace = params_.workspace;
    TokenDispatchScratch<ActivationType>& scratch = tokenDispatchScratch_;
    scratch.expertRecvCountsGm = workspace.layout.routing.recvCounts.template get_ptr<int32_t>(workspace.base);
    if constexpr (g_coreType == AIC) {
        return;
    }
    if (MegaMoeHardwarePolicy::GetSubBlockIdx() != 1U) {
        return;
    }
    const MegaMoeDispatchBufferConfig& bufferConfig = tokenDispatchConfig_.bufferConfig;
    if constexpr (MoeQuantConfig::AXW_MODE == AxWMode::A16W16) {
        scratch.recvTokenDataBytes = commonConfig_.tokenHiddenDim * sizeof(ActivationType);
        scratch.revScaleElemCnt = 0U;
    } else {
        scratch.recvTokenDataBytes =
            commonConfig_.tokenHiddenDim / MoeQuantConfig::A_ELEMS_PER_BYTE * sizeof(ActivationType);
        scratch.revScaleElemCnt =
            Ops::Base::CeilDiv(commonConfig_.tokenHiddenDim, static_cast<uint32_t>(MXFP_DIVISOR_SIZE)) *
            MXFP_MULTI_BASE_SIZE;
    }
    uint32_t cumsumInfoTensorSize = Ops::Base::CeilAlign(
        static_cast<int64_t>(commonConfig_.worldSize * commonConfig_.moeExpertPerRank * sizeof(int32_t)),
        static_cast<int64_t>(ALIGN_32));
    if constexpr (MoeQuantConfig::AXW_MODE == AxWMode::A8W4 || MoeQuantConfig::AXW_MODE == AxWMode::A4W4) {
        scratch.cumsumGm =
            reinterpret_cast<__gm__ int32_t*>(workspace.layout.routing.recvPrefixBackup.get_ptr(workspace.base) +
                                              static_cast<uint64_t>(cumsumInfoTensorSize) * countWorkspace_.blockIdx);
    }
    // 按既定顺序落地址。Tensor 保存所有 [expert][source rank] count 的前缀和。
    // Tensor 大小：worldSize_ * moeExpertPerRank_ * sizeof(int32_t)，向上对齐至 32 字节；
    uint32_t cumsumInfoTensorAddr = 0U;
    scratch.cumsumInfoTensor = reinterpret_cast<__ubuf__ int32_t*>(cumsumInfoTensorAddr);
    // topK 有效下标 route 已消除 mask 扫描，只保留一份接收 index batch。
    // Tensor 用途：接收 topkIndex 的当前 batch。
    uint32_t validTopkIndexTensorAddr = cumsumInfoTensorAddr + cumsumInfoTensorSize;
    uint32_t validTopkIndexTensorSize =
        Ops::Base::CeilAlign(static_cast<int64_t>(bufferConfig.routeItemsPerBatch) * static_cast<int64_t>(indexBytes),
                             static_cast<int64_t>(ALIGN_32));
    scratch.validTopkIndexTensor = {reinterpret_cast<__ubuf__ uint8_t*>(validTopkIndexTensorAddr), indexBytes};
    /*
     * 路由批次 Tensor 后放置 copyTmp 环形缓冲区，专家计数 Tensor 后放置 32B metaInfo 环形缓冲区。
     * Tensor 用途：CopyTokensAndMetaForDispatch 中的动态 dispatch 环形缓冲区，配合
     * EVENT_ID0..EVENT_ID(bufferCount-1) 形成软流水；
     * 只记基址：槽视图在热路径由 GetDispatchCopyBuffer 现场构造，
     * Tensor 大小：bufferConfig.bufferCount 块（Host 自适应分配 2~6 槽，启动轮与稳态同用，不重新布局），
     * 每块 tokenDispatchConfig_.quantTokenScaleAlignBytes；
     * 量化路径为 Align256(token) + Align32(scale) + optional Align32(weight)，BF16 路径不含 scale 段。
     * 该值与 host 预算中的每槽 copyBufferBytes 保持一致，故连续 ring 中每个槽位均保持 32B 对齐。
     */
    scratch.copyTmpBaseAddr = validTopkIndexTensorAddr + validTopkIndexTensorSize;
    uint32_t expertTokenNumsOutTensorAddr =
        scratch.copyTmpBaseAddr +
        static_cast<uint32_t>(bufferConfig.bufferCount) * tokenDispatchConfig_.quantTokenScaleAlignBytes;
    uint32_t expertTokenNumsOutTensorSize = Ops::Base::CeilAlign(
        static_cast<int64_t>(commonConfig_.moeExpertPerRank * sizeof(int32_t)), static_cast<int64_t>(ALIGN_32));
    scratch.expertTokenNumsOutTensor = reinterpret_cast<__ubuf__ int32_t*>(expertTokenNumsOutTensorAddr);
    // Tensor 用途：CopyTokensAndMetaForDispatch 中的 metaInfo 环形缓冲区，逐 token 即时写入 GM；
    // Tensor 大小：bufferCount * 32B，与 copyTmp 槽位和事件编号一一对应。
    uint32_t metaInfoTensorAddr = expertTokenNumsOutTensorAddr + expertTokenNumsOutTensorSize;
    uint32_t metaInfoTensorSize = static_cast<uint32_t>(bufferConfig.bufferCount) * INT32_PER_256B * sizeof(int32_t);
    scratch.metaInfoTensor = reinterpret_cast<__ubuf__ int32_t*>(metaInfoTensorAddr);
    scratch.dedupUbBaseAddr = static_cast<uint32_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(metaInfoTensorAddr + metaInfoTensorSize), static_cast<uint64_t>(ALIGN_512)));
}

// A5 按原有模式保存前缀表，发布专家计数和准备完成标志。
template <TemplateMegaMoeTypeClass>
template <bool NeedCumsumReload>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::PrepareMoeExpertTokenCountTable()
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    if constexpr (g_coreType == AIC) {
        return;
    }
    if (MegaMoeHardwarePolicy::GetSubBlockIdx() != 1U) {
        // AIV0 不读取 count，但 mode 0 需要全部 AIV 每轮各上报一次；参与去重建表的 AIV0
        // 经 PrepareDedupPrepassAiv0Local -> LoadAndComputeExpertCountTable 已上报，此处不得重复。
        // 条件必须与 PrepareDedupPrepassAiv0Local 的启用门严格互补（含 hiddenDim 档位），
        // 否则计算主导档的 AIV0 无人上报，ExportAndResetExpertCounts 等 read-done 挂死。
        if (params_.tilingData->compute.dedupMode == 0 ||
            params_.tilingData->compute.hiddenDim > DEDUP_AIV0_PREPASS_MAX_HIDDEN_DIM) {
            SyncInterArrive<PIPE_V>(COUNT_TABLE_READ_DONE_FLAG);
        }
        return;
    }
    LoadAndComputeExpertCountTable(commonConfig_, params_, tokenDispatchScratch_);
    uint32_t rawCountElementCount = commonConfig_.worldSize * commonConfig_.moeExpertPerRank;
    uint64_t countOffset = GetExpertCountWorkspaceOffset(countWorkspace_, commonConfig_.moeExpertPerRank, 0U, true);
    PipeFence<PIPE_V, PIPE_MTE3, SYNC_EVENT_ID2>();
    CopyUbToGm((tokenDispatchScratch_.expertRecvCountsGm + (countOffset)),
               tokenDispatchScratch_.expertTokenNumsOutTensor,
               commonConfig_.moeExpertPerRank * static_cast<uint32_t>(sizeof(int32_t)));
    if constexpr (NeedCumsumReload) {
        CopyUbToGm(tokenDispatchScratch_.cumsumGm, tokenDispatchScratch_.cumsumInfoTensor,
                   rawCountElementCount * static_cast<uint32_t>(sizeof(int32_t)));
    }
    PipeFence<PIPE_MTE3, PIPE_S, SYNC_EVENT_ID2>();

    __gm__ int32_t* countTableReady = reinterpret_cast<__gm__ int32_t*>(workspace.sync.countsReady.get_ptr(buffer)) +
                                      static_cast<uint64_t>(countWorkspace_.blockIdx) * INT_CACHELINE;
    GmWrite(countTableReady, static_cast<int32_t>(1));
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::BuildMoeDedupRowDescTable()
{
    const auto& blockJob = gmmExecutionConfig_.blockJob;
    const bool aiv0Joins = params_.tilingData->compute.hiddenDim <= DEDUP_AIV0_PREPASS_MAX_HIDDEN_DIM;
    const bool isAiv1 = MegaMoeHardwarePolicy::GetSubBlockIdx() == 1U;
    if (!isAiv1 && !aiv0Joins) {
        return;
    }
    BlockJobContext workerJob{isAiv1 ? blockJob.jobIndex : blockJob.jobIndex + blockJob.totalJobs,
                              aiv0Joins ? blockJob.totalJobs * 2U : blockJob.totalJobs};
    // AIV1 计低 16 位，AIV0 计高 16 位；保持 dispatch/combine 的既有等待协议。
    const int32_t doneIncrement =
        isAiv1 ? static_cast<int32_t>(1) : static_cast<int32_t>(1) << DEDUP_PREPASS_DONE_AIV0_SHIFT;
    BuildDedupRowDescTable(params_.tilingData->topkIndexTypeBytes, tokenDispatchConfig_.dedup, commonConfig_, workerJob,
                           doneIncrement, syncWorkspaceLayout_, params_, tokenDispatchScratch_);
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::PrepareW4MoeCountAndDedupTables()
{
    PrepareMoeExpertTokenCountTable<true>();
    if (tokenDispatchConfig_.dedup.dedupMode != 0) {
        // Route 槽与 count epoch 就绪后，准备 AIV0 的本地前缀并建 rowDesc 表。
        PrepareDedupPrepassAiv0Local(tokenDispatchConfig_.dedup, commonConfig_, params_, tokenDispatchScratch_);
        if constexpr (g_coreType == AIV) {
            BuildMoeDedupRowDescTable();
        }
    }
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline WaveCombineBufferConfig MegaMoe<TemplateMegaMoeTypeFunc>::InitW4MoeCombineBuffers(
    uint8_t combineQuantMode)
{
    WaveCombineBufferConfig combineBufferConfig{};
    if (combineQuantMode != COMBINE_NO_QUANT) {
        if constexpr (g_coreType == AIV) {
            if (MegaMoeHardwarePolicy::GetSubBlockIdx() == 1U) {
                combineBufferConfig = InitWaveCombineBuffers(combineQuantMode, commonConfig_, waveCombineScratch_);
            }
        }
    } else if (IsCombineDedupOn(params_.tilingData->compute.dedupMode)) {
        // 非量化 Combine 去重按专家独立消费。
        if constexpr (g_coreType == AIV) {
            if (MegaMoeHardwarePolicy::GetSubBlockIdx() == 1U) {
                combineBufferConfig =
                    InitWaveCombineBuffersDedup(commonConfig_, waveCombineScratch_, waveCombineDedupScratch_);
            }
        }
    }
    return combineBufferConfig;
}

// Activation 可能覆盖前缀表，Dispatch 前恢复所需专家范围。
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ReloadDispatchCumsumRange(uint32_t firstExpertIdx,
                                                                                   uint32_t lastExpertIdx)
{
    if constexpr (g_coreType == AIC) {
        return;
    }
    if (MegaMoeHardwarePolicy::GetSubBlockIdx() != 1U) {
        return;
    }

    if (firstExpertIdx >= commonConfig_.moeExpertPerRank || firstExpertIdx > lastExpertIdx) {
        return;
    }
    if (lastExpertIdx >= commonConfig_.moeExpertPerRank) {
        lastExpertIdx = commonConfig_.moeExpertPerRank - 1U;
    }
    constexpr uint32_t INT32_PER_32B = ALIGN_32 / sizeof(int32_t);
    uint32_t requiredBeginIndex = firstExpertIdx == 0U ? 0U : firstExpertIdx * commonConfig_.worldSize - 1U;
    uint32_t alignedBeginIndex = requiredBeginIndex / INT32_PER_32B * INT32_PER_32B;
    uint32_t requiredEndIndex = (lastExpertIdx + 1U) * commonConfig_.worldSize;
    uint32_t reloadElementCount = requiredEndIndex - alignedBeginIndex;
    CopyGmToUb((tokenDispatchScratch_.cumsumInfoTensor + (alignedBeginIndex)),
               (tokenDispatchScratch_.cumsumGm + (alignedBeginIndex)),
               reloadElementCount * static_cast<uint32_t>(sizeof(int32_t)), GmLoadCacheMode::NORMAL_FIRST_VICTIM, true);
    PipeFence<PIPE_MTE2, PIPE_S, SYNC_EVENT_ID2>();
}

// 调用方已限定为 block 0 的 AIV1；A5 导出前从 GM 恢复专家计数表。
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ExportExpertTokenCounts()
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    if constexpr (g_coreType == AIC) {
        return;
    }
    if (countWorkspace_.blockIdx != 0U) {
        return;
    }

    {
        uint64_t countOffset = GetExpertCountWorkspaceOffset(countWorkspace_, commonConfig_.moeExpertPerRank, 0U, true);
        __gm__ int32_t* expertRecvTokenCount = nullptr;
        expertRecvTokenCount = reinterpret_cast<__gm__ int32_t*>(workspace.routing.recvCounts.get_ptr(buffer));
        CopyGmToUb(tokenDispatchScratch_.expertTokenNumsOutTensor, (expertRecvTokenCount + (countOffset)),
                   commonConfig_.moeExpertPerRank * static_cast<uint32_t>(sizeof(int32_t)),
                   GmLoadCacheMode::NORMAL_FIRST_VICTIM, true);
        PipeFence<PIPE_MTE2, PIPE_MTE3, SYNC_EVENT_ID2>();
    }

    __gm__ int32_t* expertTokenNumsOut = nullptr;
    expertTokenNumsOut = reinterpret_cast<__gm__ int32_t*>(params_.expertTokenNumsOutGmAddr);
    CopyUbToGm(expertTokenNumsOut, tokenDispatchScratch_.expertTokenNumsOutTensor,
               commonConfig_.moeExpertPerRank * static_cast<uint32_t>(sizeof(int32_t)));
    PipeFence<PIPE_MTE3, PIPE_S, SYNC_EVENT_ID2>();
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline uint32_t MegaMoe<TemplateMegaMoeTypeFunc>::InitPreQuantScratchTensors(uint32_t scratchAddr)
{
    const uint32_t stageBytes = params_.tilingData->preQuantStageBytes;
    preQuantScratch_.preQuantStage0 = reinterpret_cast<__ubuf__ uint8_t*>(scratchAddr);
    preQuantScratch_.preQuantStage1 = reinterpret_cast<__ubuf__ uint8_t*>(scratchAddr + stageBytes);
    return scratchAddr + DOUBLE_BUFFER * stageBytes;
}

// 动态量化 scratch：MoE/shared 共用输入和 mxTemp，输出分别分配。
template <TemplateMegaMoeTypeClass>
__aicore__ inline uint32_t MegaMoe<TemplateMegaMoeTypeFunc>::InitQuantScratchTensors(uint32_t mxTempTensorAddr)
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    const auto& peermem = params_.communication.layout;
    const auto& commBuffer = params_.communication.base;
    uint32_t mxTempTensorSize = 2 * 1024;
    uint32_t xOutTensorSize = quantProcessConfig_.quantTokenScaleAlignBytes;
    uint32_t xInAlignSize = Ops::Base::CeilAlign(k_, static_cast<uint32_t>(ALIGN_128)) * sizeof(bfloat16_t);

    quantScratch_.inputGm = reinterpret_cast<__gm__ bfloat16_t*>(params_.aGmAddr);
    quantScratch_.outputGm = peermem.quantTokenScale.template get_ptr<uint8_t>(commBuffer);
    quantScratch_.mxTempTensor = reinterpret_cast<__ubuf__ uint16_t*>(mxTempTensorAddr);
    uint32_t xOutTensorAddr1 = mxTempTensorAddr + mxTempTensorSize;
    quantScratch_.xOutTensor0 = reinterpret_cast<__ubuf__ ActivationType*>(xOutTensorAddr1);
    uint32_t xOutTensorAddr2 = xOutTensorAddr1 + xOutTensorSize;
    quantScratch_.xOutTensor1 = reinterpret_cast<__ubuf__ ActivationType*>(xOutTensorAddr2);
    uint32_t xInAlignAddr1 = xOutTensorAddr2 + xOutTensorSize;
    quantScratch_.xInTensor0 = reinterpret_cast<__ubuf__ bfloat16_t*>(xInAlignAddr1);
    uint32_t xInAlignAddr2 = xInAlignAddr1 + xInAlignSize;
    quantScratch_.xInTensor1 = reinterpret_cast<__ubuf__ bfloat16_t*>(xInAlignAddr2);
    uint32_t quantEndAddr = xInAlignAddr2 + xInAlignSize;
    if constexpr (!SHARED_INPUT_REUSES_MOE_QUANT) {
        if (sharedExpertNum_ > 0U) {
            sharedQuantScratch_.outputGm = workspace.shared.gmm1Input.data.template get_ptr<uint8_t>(buffer);
            sharedQuantScratch_.inputGm = quantScratch_.inputGm;
            sharedQuantScratch_.xInTensor0 = quantScratch_.xInTensor0;
            sharedQuantScratch_.xInTensor1 = quantScratch_.xInTensor1;
            sharedQuantScratch_.mxTempTensor = quantScratch_.mxTempTensor;
            uint32_t sharedOutputBytes = sharedQuantProcessConfig_.quantTokenScaleAlignBytes;
            sharedQuantScratch_.xOutTensor0 = reinterpret_cast<__ubuf__ SharedActivationType*>(quantEndAddr);
            quantEndAddr += sharedOutputBytes;
            sharedQuantScratch_.xOutTensor1 = reinterpret_cast<__ubuf__ SharedActivationType*>(quantEndAddr);
            quantEndAddr += sharedOutputBytes;
        }
    }

    /*
     * 输入尾部、临时乘法 scale 尾部和输出 scale 补偶槽必须保持为零，保护 H%64==32 的尾块。
     * 两种量化共用 mxTemp，有效 scale 数相同；独立输出避免不同格式覆盖彼此的 padding。
     * 每个 AIV 在每次 launch 初始化一次，临时 scale 的 padding 在两次量化中均不写入。
     */
    __ubuf__ int16_t* quantScratchSpan = reinterpret_cast<__ubuf__ int16_t*>(mxTempTensorAddr);
    FillUbVF<int16_t>(quantScratchSpan, int16_t{0},
                      static_cast<uint32_t>((quantEndAddr - mxTempTensorAddr) / sizeof(int16_t)));
    PipeFence<PIPE_V, PIPE_MTE2, SYNC_EVENT_ID2>();
    return quantEndAddr;
}

template <TemplateMegaMoeTypeClass>
template <typename Derived>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::SendAndQuantBuffInit(Derived& derived)
{
    const uint32_t indexBytes = params_.tilingData->topkIndexTypeBytes;
    const auto& workspace = params_.workspace.layout;
    sendMaskScratch_.topkIdsGm = reinterpret_cast<__gm__ int32_t*>(params_.expertIdxGmAddr);

    // 与 route batch 无关的固定占用
    uint64_t totalFlagInt32 = static_cast<uint64_t>(workspace.reset.flags.sizeBytes / SIZE_INT_32);
    uint32_t resetElementCountPerCore = Ops::Base::CeilDiv(totalFlagInt32, static_cast<uint64_t>(blockAivNum_));
    int32_t resetBatchElementCount = resetElementCountPerCore < static_cast<uint32_t>(DISPATCH_RESET_BATCH) ?
                                         static_cast<int32_t>(resetElementCountPerCore) :
                                         DISPATCH_RESET_BATCH;
    uint32_t resetTensorSize =
        Ops::Base::CeilAlign(static_cast<uint64_t>(resetBatchElementCount), static_cast<uint64_t>(INT32_PER_256B)) *
        sizeof(int32_t);

    const uint32_t topkValidIndexCoreNum = sharedExpertNum_ > 0U ? blockNum_ : blockAivNum_;
    uint32_t expertPerCoreMax = Ops::Base::CeilDiv(worldSize_ * moeExpertPerRank_, topkValidIndexCoreNum);
    uint32_t sendCntAccSize =
        Ops::Base::CeilAlign(static_cast<int64_t>(expertPerCoreMax * sizeof(int32_t)), static_cast<int64_t>(ALIGN_32));

    // 必须与 host SetAdaptiveBufferConfigs 的 quotient/remainder 分核保持一致。route 按连续专家段
    // 分核，因此前 remainder 个 core 多处理一个 expert。
    const SendMaskBufferConfig& bufferConfig = sendMaskConfig_.bufferConfig;
    int32_t routeItemsPerBatch = bufferConfig.routeItemsPerBatch;

    // 按既定顺序落地址。routeItemsPerBatch 按 256 个 item 对齐，两种 index 编码均满足 256B 对齐。
    uint32_t topkIdsTensorAddr = 0;
    uint32_t topkIdsTensorSize = static_cast<uint32_t>(routeItemsPerBatch) * static_cast<uint32_t>(sizeof(int32_t));
    sendMaskScratch_.topkIdsTensor = reinterpret_cast<__ubuf__ int32_t*>(topkIdsTensorAddr);

    uint32_t topkIdsIndexTensorAddr = topkIdsTensorAddr + topkIdsTensorSize;
    uint32_t topkIdsIndexTensorSize = static_cast<uint32_t>(routeItemsPerBatch) * static_cast<uint32_t>(indexBytes);
    sendMaskScratch_.topkIdsIndexTensor = {reinterpret_cast<__ubuf__ uint8_t*>(topkIdsIndexTensorAddr), indexBytes};

    uint32_t resetAddrActual = topkIdsIndexTensorAddr + topkIdsIndexTensorSize;
    resetTensor_ = reinterpret_cast<__ubuf__ int32_t*>(resetAddrActual);
    FillUbVF<int32_t>(resetTensor_, 0, resetTensorSize / sizeof(int32_t));
    resetBatchElementCount_ = resetBatchElementCount;

    uint32_t mxTempTensorAddr = resetAddrActual + resetTensorSize;
    uint32_t routeRingAddr = derived.InitInputScratchTensors(mxTempTensorAddr);
    uint32_t routeRingBytes = static_cast<uint32_t>(bufferConfig.bufferCount) * bufferConfig.bufferBytes;
    sendMaskScratch_.routeRingTensor = reinterpret_cast<__ubuf__ uint8_t*>(routeRingAddr);
    uint32_t sendCntAccAddr = routeRingAddr + routeRingBytes;
    // count 发送阶段，量化、reset 和下标发送已完成，可复用累计 count 之前的工作区。
    // 仅双 xIn 就至少占 4096B，足以容纳一张卡最多 1024 个专家的 count。
    sendMaskScratch_.countSendScratchElements = sendCntAccAddr / sizeof(int32_t);
    sendMaskScratch_.countSendScratchTensor = reinterpret_cast<__ubuf__ int32_t*>(0);
    sendMaskScratch_.sendCntAccTensor = reinterpret_cast<__ubuf__ int32_t*>(sendCntAccAddr);
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ConfigureSharedGmm1Input(
    GMMAddrInfo& gmmAddrInfo, GmmExecutionConfig& gmmConfig, Gmm1ActivationSync& sharedGmm1ActivationSync) const
{
    if constexpr (SharedQuantConfig::AXW_MODE == AxWMode::A16W16) {
        gmmAddrInfo.aGlobal = params_.aGmAddr;
        gmmAddrInfo.aScaleGlobal = nullptr;
    } else {
        using SharedQuantScaleType = typename SharedQuantConfig::QuantScaleType;

        const auto& workspace = params_.workspace.layout;
        const auto& buffer = params_.workspace.base;
        const auto& peermem = params_.communication.layout;
        const auto& commBuffer = params_.communication.base;
        const bool useInputDirectly =
            !Std::IsSame<XType, bfloat16_t>::value && commonConfig_.tokenHiddenDim % MXFP_DIVISOR_SIZE == 0U;
        gmmConfig.useStridedInput = !useInputDirectly;
        if (useInputDirectly) {
            // External input: retain the matrix API's existing default layout.
            gmmAddrInfo.aGlobal = params_.aGmAddr;
            gmmAddrInfo.aScaleGlobal = params_.xScaleGmAddr;
        } else {
            // Prepared input: either reuse the local window or use workspace GMM1 input storage.
            // Workspace only provides storage; this path owns the data/scale offsets and strides.
            GM_ADDR sharedInputBase = SHARED_INPUT_REUSES_MOE_QUANT ? peermem.quantTokenScale.get_ptr(commBuffer) :
                                                                      workspace.shared.gmm1Input.data.get_ptr(buffer);
            gmmAddrInfo.aGlobal = sharedInputBase;
            gmmAddrInfo.aScaleGlobal = sharedInputBase + sharedQuantProcessConfig_.quantTokenAlignBytes;
            // Tensor API boundary: convert the existing record byte stride to logical elements.
            gmmConfig.inputLayout = {
                sharedQuantProcessConfig_.quantTokenScaleAlignBytes * SharedQuantConfig::A_ELEMS_PER_BYTE,
                sharedQuantProcessConfig_.quantTokenScaleAlignBytes /
                    static_cast<uint32_t>(sizeof(SharedQuantScaleType))};
        }
        if constexpr (SharedQuantConfig::AXW_MODE == AxWMode::A8W4) {
            gmmAddrInfo.gmm1ActivationSync = &sharedGmm1ActivationSync;
        }
    }
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::RunSharedExpertGmm1Activation(
    GMMAddrInfo& gmmAddrInfo, const ProblemShape& problemShape, const GmmExecutionConfig& gmmConfig,
    GmmRuntimeState& runtimeState, uint32_t sharedExpertIdx)
{
    using SharedQuantScaleType = typename SharedQuantConfig::QuantScaleType;

    // 共享专家不使用路由专家的 topk 权重。
    constexpr bool sharedTopkWeightsPrefetch = false;
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    UpdateSharedExpertGmm1GlobalBuffer<SharedWeightType, SharedActivationOutType, SharedQuantScaleType,
                                       SharedQuantConfig::AXW_MODE == AxWMode::A8W4>(
        commonConfig_, gmmConfig, workspace, buffer, sharedWeightTensorListAddrs_, sharedEpilogueOp_, gmmAddrInfo,
        sharedExpertIdx);

    uint32_t expertBeforeCnt = sharedExpertIdx * commonConfig_.tokenNum;
    auto runGmm = [&](const auto&... layoutArgs) __attribute__((cce_aicore))
    {
        if constexpr (SharedQuantConfig::AXW_MODE == AxWMode::A8W4) {
            RunGmm1A8W4<typename SharedQuantConfig::QuantOutType, SharedWeightType, bfloat16_t, SharedQuantScaleType,
                        SharedQuantScaleType, GMM1_TILE_M, true, true>(
                sharedTopkWeightsPrefetch, sharedBlockContext_, sharedEpilogueOp_, params_, problemShape, gmmAddrInfo,
                runtimeState.startBlockIdx, gmmConfig.blockJob, expertBeforeCnt, sharedExpertIdx,
                commonConfig_.activationOutputDivisor, layoutArgs...);
        } else {
            RunGmm1Generic<typename SharedQuantConfig::QuantOutType, SharedActivationOutType, SharedWeightType,
                           bfloat16_t, SharedQuantScaleType, SharedQuantScaleType, SharedWeight1Format != FORMAT_ND,
                           GMM1_TILE_M, true, true>(
                sharedTopkWeightsPrefetch, sharedEpilogueOp_, params_, problemShape, gmmAddrInfo,
                runtimeState.startBlockIdx, runtimeState.vecSetSyncCom, gmmConfig.blockJob, expertBeforeCnt,
                sharedExpertIdx, runtimeState.pingpongIdx, commonConfig_.activationOutputDivisor,
                SharedQuantConfig::AXW_MODE == AxWMode::A8W8, nullptr, layoutArgs...);
        }
    };
    if (gmmConfig.useStridedInput) {
        runGmm(gmmConfig.inputLayout);
    } else {
        runGmm();
    }
}

template <TemplateMegaMoeTypeClass>
template <typename Derived>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessSharedExpertGmm1Loop(
    Derived& derived, GMMAddrInfo& gmmAddrInfo, const ProblemShape& problemShape,
    const GmmExecutionConfig& sharedGmmConfig, GmmRuntimeState& runtimeState)
{
    for (uint32_t sharedExpertIdx = 0U; sharedExpertIdx < sharedExpertNum_; ++sharedExpertIdx) {
        derived.RunSharedExpertGmm1Activation(gmmAddrInfo, problemShape, sharedGmmConfig, runtimeState,
                                              sharedExpertIdx);
    }
}

// 等待本核输入准备的 MTE3 搬出完成，再允许共享计算覆盖同一段 UB。
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::SyncBeforeSharedExpertGmm1()
{
    if constexpr (g_coreType == AIV) {
        if (MegaMoeHardwarePolicy::GetSubBlockIdx() == 0U) {
            if constexpr (SharedQuantConfig::AXW_MODE == AxWMode::A8W4) {
                // AIV0 通过 MTE2 搬入待转换的权重，等待本核 quant/pack 搬出完成后复用 UB。
                PipeFence<PIPE_MTE3, PIPE_MTE2, SYNC_EVENT_ID3>();
            } else {
                // AIV0 通过 Vector 执行共享激活，等待本核 quant/pack 搬出完成后复用 UB。
                PipeFence<PIPE_MTE3, PIPE_V, SYNC_EVENT_ID3>();
            }
        } else {
            if constexpr (SharedQuantConfig::AXW_MODE == AxWMode::A8W4) {
                // AIV1 通过 MTE2 搬入待激活的 GMM1 结果，等待下标/count 搬出完成后复用 UB。
                PipeFence<PIPE_MTE3, PIPE_MTE2, SYNC_EVENT_ID3>();
            }
        }
    }
}

// 在 MoE 阶段开始前，AIV 承接前序搬出以复用 UB；AIC 承接 reset 完成以读取 GM 状态。
template <TemplateMegaMoeTypeClass>
template <typename Derived>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::SyncBeforeMoeExpertStages(
    Derived& derived, SharedGmmStartCondition sharedGmmStartCondition)
{
    if constexpr (g_coreType == AIV) {
        if (MegaMoeHardwarePolicy::GetSubBlockIdx() == 1U) {
            // AIV1 即将通过 MTE2 搬入 count 表；等待下标/count 发送或共享 A8W4 激活搬出完成。
            PipeFence<PIPE_MTE3, PIPE_MTE2, SYNC_EVENT_ID3>();
        } else {
            if (sharedGmmStartCondition == SharedGmmStartCondition::InputDirectly) {
                // 共享直接读取输入时，AIV0 在进入 MoE 前等待全部 quant/pack 完成。
                SyncInterWait<PIPE_MTE3>(TOKEN_DATA_READY_FLAG);
            }
            if (params_.tilingData->compute.dedupMode != 0 &&
                params_.tilingData->compute.hiddenDim <= DEDUP_AIV0_PREPASS_MAX_HIDDEN_DIM) {
                // AIV0 参与去重建表，先通过 MTE2 搬入 count 表，等待前序搬出读完 UB。
                PipeFence<PIPE_MTE3, PIPE_MTE2, SYNC_EVENT_ID3>();
            } else {
                // AIV0 直接进入 MoE 计算，由具体实现确定后继写 UB 的流水。
                derived.SyncBeforeMoeExpertStages();
            }
        }
    } else {
        if (sharedExpertNum_ > 0U) {
            if (sharedGmmStartCondition == SharedGmmStartCondition::InputDirectly) {
                // Scalar 直接等待全部 reset 完成，再读取 MoE 的 GM 状态。
                SyncIntraWait<PIPE_S>(INPUT_PREPARE_DONE_FLAG);
            } else {
                // 共享使用 quant/pack 结果：BF16 输入，或预量化输入的 H 仅满足 32 对齐。
                // 输入准备通知已在共享 GMM 前由 MTE2 消费，此处将完成条件传递给 Scalar。
                // 此同步也会等待此前共享 GMM 的 MTE2 搬入完成。
                PipeFence<PIPE_MTE2, PIPE_S, SYNC_EVENT_ID3>();
            }
        }
    }
}

template <TemplateMegaMoeTypeClass>
template <typename Derived>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessSharedExpertGmm1(
    Derived& derived, Gmm1ActivationSync& sharedGmm1ActivationSync)
{
    if (gmmExecutionConfig_.blockJob.totalJobs == 0U ||
        gmmExecutionConfig_.blockJob.jobIndex >= gmmExecutionConfig_.blockJob.totalJobs) {
        return;
    }
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    typename SharedBlockEpilogue::Params epilogueParams{.yGmAddr = workspace.shared.gmm2Input.data.get_ptr(buffer),
                                                        .clampLimit = params_.tilingData->clampLimit,
                                                        .actMode = params_.tilingData->actMode,
                                                        .actSubMode = params_.tilingData->actSubMode,
                                                        .activationAlpha = params_.tilingData->activationAlpha,
                                                        .activationBeta = params_.tilingData->activationBeta};
    if constexpr (SharedQuantConfig::AXW_MODE != AxWMode::A16W16) {
        epilogueParams.yScaleGmAddr = workspace.shared.gmm2Input.scale.get_ptr(buffer);
    }
    sharedEpilogueOp_.Init(epilogueParams);

    ProblemShape problemShape;
    Get<M_VALUE>(problemShape) = commonConfig_.tokenNum;
    Get<N_VALUE>(problemShape) = commonConfig_.gmm1OutputDim;
    Get<K_VALUE>(problemShape) = commonConfig_.tokenHiddenDim;
    GMMAddrInfo gmmAddrInfo{};
    GmmExecutionConfig sharedGmmConfig = gmmExecutionConfig_;
    ConfigureSharedGmm1Input(gmmAddrInfo, sharedGmmConfig, sharedGmm1ActivationSync);
    int32_t vecSetSyncCom = 0;
    GmmRuntimeState runtimeState{startBlockIdx_, vecSetSyncCom, gmm1PingPongIdx_};
    if constexpr (SharedQuantConfig::AXW_MODE == AxWMode::A8W4) {
        using SharedA8W4Config = typename GmmBlockContextSelector<SharedWeightType, SharedQuantMode>::Config;
        if (g_coreType == AscendC::AIC || MegaMoeHardwarePolicy::GetSubBlockIdx() == 0U) {
            typename SharedA8W4Config::BlockContext::Block block(params_.tilingData->a8w4L1Layout);
            sharedBlockContext_ = {&block};
            ProcessSharedExpertGmm1Loop(derived, gmmAddrInfo, problemShape, sharedGmmConfig, runtimeState);
            sharedBlockContext_ = {};
        } else {
            ProcessSharedExpertGmm1Loop(derived, gmmAddrInfo, problemShape, sharedGmmConfig, runtimeState);
        }
    } else {
        ProcessSharedExpertGmm1Loop(derived, gmmAddrInfo, problemShape, sharedGmmConfig, runtimeState);
    }
    Gmm1UbActivationSync::EndSync(runtimeState.vecSetSyncCom, runtimeState.pingpongIdx);
    gmm1PingPongIdx_ = 0U;
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::RunSharedExpertGmm2(GMMAddrInfo& gmmAddrInfo,
                                                                             const ProblemShape& problemShape,
                                                                             uint32_t sharedExpertIdx)
{
    using SharedQuantScaleType = typename SharedQuantConfig::QuantScaleType;

    constexpr bool sharedTopkWeightsPrefetch = false;
    constexpr bool notifyCombineTileReady = false;
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    UpdateSharedExpertGmm2GlobalBuffer<SharedActivationOutType, SharedWeightType, SharedQuantScaleType, GMM1_TILE_M>(
        commonConfig_, gmmExecutionConfig_, workspace, buffer, sharedWeightTensorListAddrs_, gmmAddrInfo,
        sharedExpertIdx);

    // 共享 GMM1 和 GMM2 的所有量化模式都按 256-token group 交接 activation；
    // topk 权重在激活量化阶段同步计算仍关闭，权重 L2 bypass 仍仅用于 A8W8。
    if constexpr (SharedQuantConfig::AXW_MODE == AxWMode::A8W4 || SharedQuantConfig::AXW_MODE == AxWMode::A4W4) {
        RunGmm2A8W4<SharedActivationOutType, SharedWeightType, bfloat16_t, SharedQuantScaleType, SharedQuantScaleType,
                    GMM1_TILE_M, true, false, true, notifyCombineTileReady>(
            sharedTopkWeightsPrefetch, sharedBlockContext_, problemShape, gmmAddrInfo, startBlockIdx_,
            gmmExecutionConfig_.blockJob, static_cast<uint32_t>(Get<M_VALUE>(problemShape)), 0U, &params_,
            commonConfig_.activationOutputDivisor);
    } else {
        RunGmm2Generic<SharedActivationOutType, SharedWeightType, bfloat16_t, SharedQuantScaleType,
                       SharedQuantScaleType, SharedWeight2Format != FORMAT_ND, false, GMM1_TILE_M, true, true,
                       notifyCombineTileReady>(COMBINE_NO_QUANT, sharedTopkWeightsPrefetch, problemShape, gmmAddrInfo,
                                               startBlockIdx_, gmmExecutionConfig_.blockJob, true, 0U, &params_,
                                               commonConfig_.activationOutputDivisor, 0U);
    }
}

template <TemplateMegaMoeTypeClass>
template <typename Derived>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessSharedExpertGmm2Loop(Derived& derived,
                                                                                     GMMAddrInfo& gmmAddrInfo,
                                                                                     const ProblemShape& problemShape)
{
    for (uint32_t sharedExpertIdx = 0U; sharedExpertIdx < sharedExpertNum_; ++sharedExpertIdx) {
        derived.RunSharedExpertGmm2(gmmAddrInfo, problemShape, sharedExpertIdx);
    }
}

template <TemplateMegaMoeTypeClass>
template <typename Derived>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessSharedExpertGmm2(Derived& derived)
{
    ProblemShape problemShape;
    Get<M_VALUE>(problemShape) = commonConfig_.tokenNum;
    Get<N_VALUE>(problemShape) = commonConfig_.gmm1OutputDim;
    Get<K_VALUE>(problemShape) = commonConfig_.tokenHiddenDim;
    GMMAddrInfo gmmAddrInfo{};
    if constexpr (SharedQuantConfig::AXW_MODE == AxWMode::A8W4 || SharedQuantConfig::AXW_MODE == AxWMode::A4W4) {
        using SharedA8W4Config = typename GmmBlockContextSelector<SharedWeightType, SharedQuantMode>::Config;
        if (g_coreType == AscendC::AIC || MegaMoeHardwarePolicy::GetSubBlockIdx() == 0U) {
            typename SharedA8W4Config::BlockContext::Block block(params_.tilingData->a8w4L1Layout);
            sharedBlockContext_ = {&block};
            ProcessSharedExpertGmm2Loop(derived, gmmAddrInfo, problemShape);
            sharedBlockContext_ = {};
        } else {
            ProcessSharedExpertGmm2Loop(derived, gmmAddrInfo, problemShape);
        }
    } else {
        ProcessSharedExpertGmm2Loop(derived, gmmAddrInfo, problemShape);
    }
}

// W4 基类统一执行原 A8W4/A4W4 的专家 GMM2/Combine；派生模板只提供当前专家 slice。
// 非量化路径由 AIV1 在 GMM2 scheduler 内逐 tile 调用统一的 CombineTokenRange。
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::RunGmm2CombineForExpert(
    ExpertLoopState& state, GMMAddrInfo& gmmAddrInfo, uint32_t& startBlockIdx, uint32_t tokenStartIndexInExpert,
    uint32_t sliceTokenCount, WaveCombineBufferConfig& combineBufferConfig, uint32_t& combineRowSequence,
    bool isFinalCombine, const A8W4BlockContext& pipeline)
{
    using QuantScaleOutType = typename MoeQuantConfig::QuantScaleType;

    const uint8_t combineQuantMode = params_.tilingData->combineQuantMode;
    const bool topkWeightsPrefetch = params_.tilingData->isTopkWeightsPrefetch;
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    uint32_t expertTokenCount = static_cast<uint32_t>(Get<M_VALUE>(state.problemShape));
    uint32_t gmm2NTileCount = Ops::Base::CeilDiv(commonConfig_.tokenHiddenDim, static_cast<uint32_t>(L1_TILE_N));
    uint32_t problemTileCount = GetMGroupCountForRows(sliceTokenCount, GMM1_TILE_M) * gmm2NTileCount;
    if (!HandleWaveProblemWithoutWork(problemTileCount, gmmExecutionConfig_.blockJob, startBlockIdx)) {
        UpdateMoeExpertGmm2GlobalBuffer<MoeWeightType, ActivationQuantOutType, QuantScaleOutType>(
            gmmExecutionConfig_, syncWorkspaceLayout_, workspace, buffer, moeWeightTensorListAddrs_, gmmAddrInfo, state,
            commonConfig_.gmm1OutputDim / commonConfig_.activationOutputDivisor, tokenStartIndexInExpert);
        ProblemShape sliceProblemShape = state.problemShape;
        Get<M_VALUE>(sliceProblemShape) = sliceTokenCount;
        SelectRuntimeBool(
            combineQuantMode == COMBINE_NO_QUANT, [&](auto notifyTag) __attribute__((cce_aicore)) {
                RunGmm2A8W4<ActivationQuantOutType, MoeWeightType, bfloat16_t, QuantScaleOutType, QuantScaleOutType,
                            GMM1_TILE_M, false, false, true, decltype(notifyTag)::value>(
                    topkWeightsPrefetch, pipeline, sliceProblemShape, gmmAddrInfo, startBlockIdx,
                    gmmExecutionConfig_.blockJob, expertTokenCount, tokenStartIndexInExpert, &params_,
                    commonConfig_.activationOutputDivisor, MoeQuantConfig::AXW_MODE == AxWMode::A4W4);
            });
    }

    if (combineQuantMode == COMBINE_NO_QUANT) {
        if (IsCombineDedupOn(params_.tilingData->compute.dedupMode)) {
            // 跨 Wave 的专家等最后一个 slice 再消费，即使本核没有 GMM2 tile 也必须发布 ready。
            if (tokenStartIndexInExpert + sliceTokenCount >= expertTokenCount) {
                CombineCompletedW4ExpertDedup(state, combineBufferConfig, combineRowSequence, isFinalCombine);
            }
        }
        // 非去重路径已在 GMM2 中逐 tile 消费当前 slice。
        return;
    }

    // 量化 Combine 同样按完整专家消费。
    if (tokenStartIndexInExpert + sliceTokenCount < expertTokenCount) {
        return;
    }

    NotifyWaveGmm2Ready(waveCombineJob_, params_, state.expertIdx);
    UpdateMoeExpertCombineGlobalBuffer(workspace, buffer, gmmAddrInfo, state);
    if (isFinalCombine) {
        WaitBeforeFinalW4Combine();
        combineBufferConfig =
            PrepareFinalWaveCombineBuffers(combineQuantMode, commonConfig_, combineBufferConfig, waveCombineScratch_);
        RunWaveCombineStage<true>(combineQuantMode, commonConfig_, waveCombineJob_, combineBufferConfig,
                                  waveCombineScratch_, params_, gmmAddrInfo, state, state.expertIdx,
                                  combineRowSequence);
        return;
    }
    RunWaveCombineStage(combineQuantMode, commonConfig_, waveCombineJob_, combineBufferConfig, waveCombineScratch_,
                        params_, gmmAddrInfo, state, state.expertIdx, combineRowSequence);
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::CombineCompletedW4ExpertDedup(
    ExpertLoopState& state, WaveCombineBufferConfig& combineBufferConfig, uint32_t& combineRowSequence,
    bool isFinalCombine)
{
    NotifyWaveGmm2Ready(waveCombineJob_, params_, state.expertIdx);
    if (isFinalCombine) {
        WaitBeforeFinalW4Combine();
        combineBufferConfig = InitWaveCombineBuffersDedup(commonConfig_, waveCombineScratch_, waveCombineDedupScratch_);
        RunWaveCombineStageDedup<true>(commonConfig_, waveCombineJob_, combineBufferConfig, waveCombineScratch_,
                                       waveCombineDedupScratch_, params_, state, state.expertIdx, combineRowSequence);
    } else {
        RunWaveCombineStageDedup<false>(commonConfig_, waveCombineJob_, combineBufferConfig, waveCombineScratch_,
                                        waveCombineDedupScratch_, params_, state, state.expertIdx, combineRowSequence);
    }
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::WaitBeforeFinalW4Combine()
{
    if constexpr (g_coreType == AIV) {
        if (MegaMoeHardwarePolicy::GetSubBlockIdx() == 0U) {
            // W4 prologue 完成后，末轮 AIV0 才能通过 MTE2 复用同一 UB 区域。
            PipeFence<PIPE_MTE3, PIPE_MTE2, SYNC_EVENT_ID0>();
        }
    }
}

// 从 workspace 读取 token 数并准备 GMM 专家状态；GMM1 可按需先等待 token count ready。
template <TemplateMegaMoeTypeClass>
template <bool WaitForTokenCountReady>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::PrepareGmmExpertState(ExpertLoopState& state,
                                                                               uint32_t expertIdx)
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    if constexpr (WaitForTokenCountReady) {
        if (MegaMoeHardwarePolicy::GetSubBlockIdx() == 0U && !state.expertCountTableReady) {
            WaitForMoeExpertTokenCountReady(workspace.sync.countsReady.get_ptr(buffer), countWorkspace_, 0U);
            state.expertCountTableReady = true;
        }
    }
    uint32_t expertTokenCount = GetExpertTokenCountFromWorkspace(
        workspace.routing.recvCounts.get_ptr(buffer), countWorkspace_, commonConfig_.moeExpertPerRank, expertIdx);
    UpdateExpertLoopState(state, expertIdx, expertTokenCount);
}

// 只有量化类型不同且启用了共享专家，才传入独立共享量化参数。
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::QuantizeInputTokens(const WorkRange& tokenRange)
{
    const TokenQuantParams<MoeQuantMode, QuantOutType, ActivationType> moeQuant{quantProcessConfig_, quantScratch_};
    auto quantize = [&](const auto& moeQuant, const auto&... sharedQuant) __attribute__((cce_aicore))
    {
        QuantizeLocalTokens<TopkWeightsType>(params_.tilingData->isTopkWeightsPrefetch, tokenRange, commonConfig_,
                                             params_.probsGmAddr, moeQuant, sharedQuant...);
    };

    if (sharedExpertNum_ > 0U && !SHARED_INPUT_REUSES_MOE_QUANT) {
        const TokenQuantParams<SharedQuantMode, typename SharedQuantConfig::QuantOutType, SharedActivationType>
            sharedQuant{sharedQuantProcessConfig_, sharedQuantScratch_};
        quantize(moeQuant, sharedQuant);
    } else {
        quantize(moeQuant);
    }
}

// 仅由全部 AIV 调用：block 0 的 AIV1 输出数量，全部 AIV0 清零原始 count 表。
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ExportAndResetExpertCounts()
{
    const auto& peermem = params_.communication.layout;
    const auto& commBuffer = params_.communication.base;
    WorkRange resetRange{};
    if (MegaMoeHardwarePolicy::GetSubBlockIdx() == 0U) {
        resetRange = GetBalancedWorkRange(commonConfig_.worldSize * commonConfig_.moeExpertPerRank,
                                          {.jobIndex = blockIdx_, .totalJobs = blockNum_});
    } else if (blockIdx_ == 0U) {
        ExportExpertTokenCounts();
    }
    // 输出核先搬出再消费事件；清零核在写 GM 前等待全部读取完成，每个 AIV 每轮 wait 一次。
    SyncInterWait<PIPE_MTE3>(COUNT_TABLE_READ_DONE_FLAG);
    if (resetRange.count > 0U) {
        // AIV0 可能参与末尾的量化 Combine，填零前等待旧 MTE3 读完复用的 UB。
        PipeFence<PIPE_MTE3, PIPE_V, SYNC_EVENT_ID2>();
        const uint32_t resetElements = Ops::Base::CeilAlign(resetBatchElementCount_, int32_t{INT32_PER_256B});
        FillUbVF<int32_t>(resetTensor_, 0, resetElements);
        PipeFence<PIPE_V, PIPE_MTE3, SYNC_EVENT_ID2>();
        ResetWorkspaceRegionWithStride(resetRange, peermem.expertCountRecv.get_ptr(commBuffer), MTE_COUNT_SLOT_BYTES,
                                       resetTensor_, resetElements);
    }
    // 输出和本轮有效 count 槽清零均完成后，才进入共享 GMM2 及出口跨卡握手。
    PipeBarrier<PIPE_ALL>();
    AllVectorBarrier();
}

// 仅由 AIV 调用：准备本核输入，分别发布 reset 完成和 token 数据就绪通知。
template <TemplateMegaMoeTypeClass>
template <typename Derived>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::PrepareLocalInput(Derived& derived)
{
    const auto& peermem = params_.communication.layout;
    const auto& commBuffer = params_.communication.base;
    // 全部 AIV 均分 reset 和 quant/pack。
    const WorkRange tokenRange = GetBalancedWorkRange(commonConfig_.tokenNum, aivJob_);
    SendAndQuantBuffInit(derived);
    ResetSyncStatus(aivJob_, params_, resetBatchElementCount_, resetTensor_);
    // 本核 reset 任务完成后发布通知；空任务核同样参与全 AIV 事件。
    SyncInterArrive<PIPE_MTE3>(INPUT_RESET_DONE_FLAG);
    if (tokenRange.count > 0U) {
        if constexpr (MoeQuantConfig::AXW_MODE == AxWMode::A16W16) {
            PackBf16LocalTokens<TopkWeightsType>(tokenRange, commonConfig_, params_, quantProcessConfig_,
                                                 quantScratch_);
        } else if constexpr (Std::IsSame<XType, bfloat16_t>::value) {
            QuantizeInputTokens(tokenRange);
        } else {
            PackPreQuantizedLocalTokens<XType, TopkWeightsType>(
                params_.tilingData->isTopkWeightsPrefetch, tokenRange, commonConfig_, params_, quantProcessConfig_,
                peermem.quantTokenScale.get_ptr(commBuffer), preQuantScratch_);
            // 预量化共享专家与 MoE 类型一致；64 对齐时直接读取原始输入，
            // 否则复用这里的 MoE 拼接结果，无需独立打包共享输入。
        }
    }
    // 每个物理 AIV 推进入口轮次一次，空 token 核也参与。
    IncrementSyncCount(peermem.rankSync.get_ptr(commBuffer), aivCoreIdx_);
    // MoE 及可选共享 token 数据和 scale 写回后，发布 token 数据就绪通知。
    // 空 token 核也必须报告，保证全 AIV 事件配对。
    SyncInterArrive<PIPE_MTE3>(TOKEN_DATA_READY_FLAG);
}

// 仅由 AIV 调用：准备输入、发送下标，等待 token 数据就绪后发送 count。
template <TemplateMegaMoeTypeClass>
template <typename Derived>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessInputPreparationStage(
    Derived& derived, SharedGmmStartCondition sharedGmmStartCondition)
{
    const auto& peermem = params_.communication.layout;
    const auto& commBuffer = params_.communication.base;
    PrepareLocalInput(derived);
    auto sendIndexAndCount = [&](const WorkRange& ownedExpertRange, bool notifyAicAfterQuantOrPack)
        __attribute__((cce_aicore))
    {
        if (ownedExpertRange.count > 0U) {
            SendTopkIdsIndexForExperts(params_.tilingData->topkIndexTypeBytes, ownedExpertRange, commonConfig_,
                                       g_winRankAddr_, sendMaskConfig_, sendMaskScratch_);
        }
        SyncInterWait<PIPE_MTE3>(INPUT_RESET_DONE_FLAG);
        PipeNotify<PIPE_MTE3, PIPE_S>(SYNC_EVENT_ID3);
        SyncInterWait<PIPE_MTE3>(TOKEN_DATA_READY_FLAG);
        if (notifyAicAfterQuantOrPack) {
            SyncIntraArrive<PIPE_MTE3>(INPUT_PREPARE_DONE_FLAG);
        }
        if (ownedExpertRange.count > 0U) {
            PipeBarrier<PIPE_MTE3>();
            auto* syncCountAddr = GetSyncCountAddress(peermem.rankSync.get_ptr(commBuffer), aivCoreIdx_);
            const int32_t syncCount = GmRead(syncCountAddr);
            SendTopkIdsCountForExperts(ownedExpertRange, commonConfig_, syncCount, g_winRankAddr_, sendMaskConfig_,
                                       sendMaskScratch_);
        }
    };

    const uint32_t totalExperts = commonConfig_.worldSize * commonConfig_.moeExpertPerRank;
    if (sharedGmmStartCondition == SharedGmmStartCondition::NoSharedExpert) {
        // 全部 AIV 分担发送；AIV0 在 count 发送前通知 AIC，reset 和 quant/pack 已完成。
        const WorkRange ownedExpertRange = GetBalancedWorkRange(totalExperts, aivJob_);
        sendIndexAndCount(ownedExpertRange, MegaMoeHardwarePolicy::GetSubBlockIdx() == 0U);
    } else {
        if (MegaMoeHardwarePolicy::GetSubBlockIdx() == 1U) {
            // AIV1 分担全部发送任务，等待 reset 和 quant/pack 完成后发布 count。
            const WorkRange ownedExpertRange =
                GetBalancedWorkRange(totalExperts, {.jobIndex = blockIdx_, .totalJobs = blockNum_});
            sendIndexAndCount(ownedExpertRange, false);
        } else {
            // AIV0 等待 reset 及所需的 token 数据完成，再向 AIC 发布输入准备完成通知。
            SyncInterWait<PIPE_MTE3>(INPUT_RESET_DONE_FLAG);
            PipeNotify<PIPE_MTE3, PIPE_S>(SYNC_EVENT_ID3);
            if (sharedGmmStartCondition == SharedGmmStartCondition::QuantOrPackDone) {
                SyncInterWait<PIPE_MTE3>(TOKEN_DATA_READY_FLAG);
            }
            SyncIntraArrive<PIPE_MTE3>(INPUT_PREPARE_DONE_FLAG);
        }
    }

    if (MegaMoeHardwarePolicy::GetSubBlockIdx() == 0U) {
        // AIC 的 FIX 输出写入配对 AIV0 的 UB。
        SyncIntraArrive<PIPE_MTE3>(INPUT_UB_FREE_FLAG);
    }
    // 后继 Scalar 状态读取承接已记录的 reset 完成条件。
    PipeWait<PIPE_MTE3, PIPE_S>(SYNC_EVENT_ID3);
}

// 仅由 AIC 调用，分别承接输入搬运、Scalar 状态读取和 FIX 输出的依赖。
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::WaitForInputPreparation(
    SharedGmmStartCondition sharedGmmStartCondition)
{
    // 共享直接读取原始输入时，MTE2 可提前搬入；输入准备完成通知留到 MoE 前消费。
    if (sharedGmmStartCondition != SharedGmmStartCondition::InputDirectly) {
        SyncIntraWait<PIPE_MTE2>(INPUT_PREPARE_DONE_FLAG);
    }
    if (sharedGmmStartCondition == SharedGmmStartCondition::NoSharedExpert) {
        // 直接进入 MoE，Scalar 状态轮询需要等待全部 reset 完成。
        PipeFence<PIPE_MTE2, PIPE_S, SYNC_EVENT_ID3>();
    }
    // FIX 等待配对 AIV0 释放输入准备使用的 UB，再写入计算结果。
    SyncIntraWait<PIPE_FIX>(INPUT_UB_FREE_FLAG);
}

// 根据共享专家及其输入来源，确定共享 GMM 的启动条件。
template <TemplateMegaMoeTypeClass>
__aicore__ inline SharedGmmStartCondition MegaMoe<TemplateMegaMoeTypeFunc>::GetSharedGmmStartCondition() const
{
    if (sharedExpertNum_ == 0U) {
        return SharedGmmStartCondition::NoSharedExpert;
    }
    const bool sharedInputDirectly =
        !Std::IsSame<XType, bfloat16_t>::value && commonConfig_.tokenHiddenDim % MXFP_DIVISOR_SIZE == 0U;
    if (sharedInputDirectly) {
        return SharedGmmStartCondition::InputDirectly;
    }
    return SharedGmmStartCondition::QuantOrPackDone;
}

// 仅由 AIV 调用：等待全部 rank 完成输出发送，再将专家结果聚合到 token 输出。
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessTokenUnpermuteStage()
{
    const auto& peermem = params_.communication.layout;
    const auto& commBuffer = params_.communication.base;
    exceptionDump_.UpdateStage(MegaMoeImpl::Stage::CROSS_RANK_SYNC_OUTPUT);
    CrossRankSyncInWorldSize(peermem.rankSync.get_ptr(commBuffer), rankId_, worldSize_, aivJob_);
    exceptionDump_.UpdateStage(MegaMoeImpl::Stage::UNPERMUTE);
    MegaMoeUnpermuteBufferConfig unpermuteBufferConfig =
        CreateTokenUnpermuteBuffers<TopkWeightsType>(params_.tilingData->combineQuantMode, tokenUnpermuteConfig_,
                                                     commonConfig_.tokenHiddenDim, tokenUnpermuteScratch_);
    UnpermuteTokens<TopkWeightsType, GMM1_TILE_M>(params_.tilingData->combineQuantMode,
                                                  params_.tilingData->isTopkWeightsPrefetch, tokenUnpermuteConfig_,
                                                  commonConfig_, params_, tokenUnpermuteScratch_, unpermuteBufferConfig,
                                                  rowGroupFirstActive_, unpermuteCoresPerGroup_);
}

/*
 * 所有 MTE Wave 路径共用相同的阶段边界，派生类只负责 MoE 专家 Wave 的具体编排。
 */
template <TemplateMegaMoeTypeClass>
template <typename Derived>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessWave(Derived& derived)
{
    // 保存入口饱和策略，计算期间使用各 API 指定的饱和配置。
    const auto originalSaturationStrategy = MegaMoeImpl::GetSaturationStrategy();
    MegaMoeImpl::SetSaturationStrategy(SaturationStrategy::USE_API);

    // 阶段 1：AIV 准备输入，AIC 等待输入可读及 UB 释放。
    exceptionDump_.UpdateStage(MegaMoeImpl::Stage::INPUT_PREPARE);
    const SharedGmmStartCondition sharedGmmStartCondition = derived.GetSharedGmmStartCondition();
    if constexpr (g_coreType == AIV) {
        ProcessInputPreparationStage(derived, sharedGmmStartCondition);
    } else {
        derived.WaitForInputPreparation(sharedGmmStartCondition);
    }

    // 共享 A8W4 写 GM，由 AIV1 消费；独立事件使剩余 ACK 不阻塞 MoE GMM 启动。
    Gmm1ActivationSync sharedGmm1ActivationSync(1U, GmmEventPair::SHARED_GMM1);
    if (sharedExpertNum_ > 0U) {
        // 阶段 2：可选的共享专家 GMM1 及 Activation。
        exceptionDump_.UpdateStage(MegaMoeImpl::Stage::SHARED_EXPERT_GMM1);
        derived.SyncBeforeSharedExpertGmm1();
        ProcessSharedExpertGmm1(derived, sharedGmm1ActivationSync);
    }

    // 阶段 3：由派生类编排 MoE 专家的 Dispatch、GMM1/Activation 和 GMM2/Combine。
    Gmm1ActivationSync gmm1ActivationSync(MoeQuantConfig::AXW_MODE == AxWMode::A8W4 ? 1U : 0U);
    Gmm2CombineSync gmm2CombineSync;
    SyncBeforeMoeExpertStages(derived, sharedGmmStartCondition);
    derived.ProcessMoeExpertStages(gmm1ActivationSync, gmm2CombineSync);
    if constexpr (g_coreType == AIV) {
        ExportAndResetExpertCounts();
    }
    if (sharedExpertNum_ > 0U) {
        // 阶段 4：可选的共享专家 GMM2，其结果由输出聚合阶段合并。
        exceptionDump_.UpdateStage(MegaMoeImpl::Stage::SHARED_EXPERT_GMM2);
        ProcessSharedExpertGmm2(derived);
    }

    // 阶段 5：所有 rank 完成 Combine 结果发送后，AIV 执行输出聚合。
    if constexpr (g_coreType == AIV) {
        ProcessTokenUnpermuteStage();
    }

    // 三组 GM 硬同步事件独立，末尾统一回收 ACK，避免阻塞后续共享计算。
    // 各阶段的 UB 复用等待和逐 tile 额度限制仍在原位。
    sharedGmm1ActivationSync.EndSync();
    gmm1ActivationSync.EndSync();
    gmm2CombineSync.EndSync();

    // 恢复入口饱和策略，保留其他 CTRL 位的当前值。
    MegaMoeImpl::SetSaturationStrategy(originalSaturationStrategy);
    exceptionDump_.UpdateStage(MegaMoeImpl::Stage::COMPLETE);
}

} // namespace MegaMoeImpl
#undef TemplateMegaMoeTypeClass
#undef TemplateMegaMoeTypeFunc
#endif
