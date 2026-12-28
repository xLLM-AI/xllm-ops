/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_TYPES_H
#define MEGA_MOE_TYPES_H

#include <type_traits>

#include "lib/std/tuple.h"
#include "tensor_api/tensor.h"
#include "../mega_moe_tiling.h"
#include "mega_moe_arch_policy.h"
#include "mega_moe_constants.h"
#include "mega_moe_gmm_epilogue_sync.h"
#include "mega_moe_gm_layout.h"
#include "mc2_moe_context.h"

namespace MegaMoeImpl {

using namespace AscendC;

// 共享 GMM 的输入来源决定 AIC 搬入前是否需要等待 quant/pack。
enum class SharedGmmStartCondition {
    NoSharedExpert,
    InputDirectly,
    QuantOrPackDone,
};

enum DispatchQuantOutDtype : int64_t {
    E5M2_QUANT = 3U,
    E4M3_QUANT = 4U,
    E2M1_QUANT = 5U,
#ifdef MEGA_MOE_ARCH35_DEVICE
    // 与接口的 BF16 输出类型标识对齐；直通模式仍由 dispatch_quant_mode=0 表达。
    BF16_PASSTHROUGH = 15U,
#endif
};

using ProblemShape = Shape<int64_t, int64_t, int64_t, int64_t>;

// GMM1/GMM2 逐专家遍历的公共状态。expertIdx 标识当前专家，globalTokenStartIndex 表示该专家
// 在本卡 MoE 专家紧凑 token 序列中的起始索引。
struct ExpertLoopState {
    ProblemShape problemShape;
    int64_t globalTokenStartIndex = 0;
    // 物理行序列将每个专家的尾部补齐到完整的 256 行组。
    uint64_t paddedTokenStartIndex = 0U;
    uint32_t expertIdx = 0U;
    bool expertCountTableReady = false;
};

// GMM1 执行期间共同维护的流水状态；引用成员将更新直接回写到调用方持有的状态。
struct GmmRuntimeState {
    uint32_t& startBlockIdx;
    int32_t& vecSetSyncCom;
    uint16_t& pingpongIdx;
};

// 标识 MoE 专家序列中的二维 token 位置。
struct ExpertTokenPosition {
    uint32_t expertIdx = 0U;
    uint32_t tokenIndexInExpert = 0U;
    // 从全部本卡 MoE 专家起点累计的全局连续 row，避免末波 Combine 重新标量扫描 count 表。
    uint64_t globalTokenIndex = 0U;
    // 独立于紧凑的元数据行，按完整 Mgroup 推进。
    uint64_t paddedTokenIndex = 0U;
};

// 标识 MoE 专家紧凑 token 序列中的左闭右开区间 [begin, end)。
struct ExpertTokenRange {
    ExpertTokenPosition begin{};
    ExpertTokenPosition end{};
};

using Mc2MoeContext = Mc2Aclnn::Mc2MoeContext;

#ifndef MEGA_MOE_ARCH92_DEVICE
// 同次 MoE 调用共用的回收区地址，在进入专家流水前绑定一次。
struct MteRingReuseBuffers {
    __gm__ int32_t* gmm1ConsumedEpoch = nullptr;
    __gm__ int32_t* gmm1ConsumedRowTiles = nullptr;
    __gm__ int32_t* gmm2ConsumedRowTiles = nullptr;
    uint64_t rows = 0U;
};
#endif

struct GMMAddrInfo {
    GM_ADDR aGlobal;
    GM_ADDR bGlobal;
    GM_ADDR aScaleGlobal;
    GM_ADDR bScaleGlobal;
    GM_ADDR gmm1OutGlobal;
    GM_ADDR gmm2OutGlobal;
    GM_ADDR metaInfoGlobal;
    __gm__ int32_t* activationToGmm2Flag = nullptr;
    __gm__ int32_t* dispatchToGmm1Flag = nullptr;
    __gm__ int32_t* gmm2CombineSyncCounter = nullptr;
    __gm__ int32_t* sharedExpertGmm2TileCounter = nullptr;
    uint32_t gmm2CombineLogicalCoreCount = 0U;
#ifndef MEGA_MOE_ARCH92_DEVICE
    MteRingReuseBuffers ringReuse{};
    uint64_t gmm1LogicalPaddedRow = 0U;
    uint64_t gmm2LogicalPaddedRow = 0U;
#endif
    Gmm1ActivationSync* gmm1ActivationSync = nullptr;
    Gmm2CombineSync* gmm2CombineSync =
        nullptr; // per-tile credit 握手对象；入口分发后由 NotifyCombineTileReady 模板参数决定是否参与握手
};

// A/ScaleA 以逻辑元素为单位记录相邻行起始地址的跨度。
struct StridedAConfig {
    uint32_t rowStrideElements;
    uint32_t scaleRowStrideElements;
};

// 保存 TensorList 入口地址，供按 expert 布局解析当前专家权重。
struct ExpertWeightTensorListAddrs {
    GM_ADDR weight1 = nullptr;
    GM_ADDR weightScales1 = nullptr;
    GM_ADDR weight2 = nullptr;
    GM_ADDR weightScales2 = nullptr;
};

// Runtime addresses are paired with the relative layout they belong to.
struct Workspace {
    GM_ADDR base;
    WorkspaceLayout layout;
};

struct CommBuffer {
    GM_ADDR base;
    PeermemInfo layout;
};

struct Params {
    GM_ADDR aGmAddr;
    GM_ADDR xScaleGmAddr;
    GM_ADDR expertIdxGmAddr;
    GM_ADDR bGmAddr;
    GM_ADDR bScaleGmAddr;
    GM_ADDR b2GmAddr;
    GM_ADDR b2ScaleGmAddr;
    GM_ADDR sharedBGmAddr;
    GM_ADDR sharedBScaleGmAddr;
    GM_ADDR sharedB2GmAddr;
    GM_ADDR sharedB2ScaleGmAddr;
    GM_ADDR probsGmAddr;
    GM_ADDR y2GmAddr;
    GM_ADDR expertTokenNumsOutGmAddr;
    Workspace workspace;
    CommBuffer communication;
    const MegaMoeTilingData* tilingData;
};

enum class AddrUpdateMode : int32_t {
    GMM1,
    GMM2
};

struct BlockJobContext {
    uint32_t jobIndex;
    uint32_t totalJobs;
};

// Count/flag workspace 的物理分区；当前与 BlockJobContext 同值，但其编号由 workspace 生产者和消费者共同约定。
struct BlockWorkspaceContext {
    uint32_t blockIdx;
    uint32_t blockNum;
};

template <typename T>
struct PackedElementTraits {
    static constexpr uint32_t ELEMENTS_PER_BYTE = Std::IsSame<T, fp4x2_e2m1_t>::value ? 2U : 1U;
};

template <int32_t QuantMode>
struct QuantTypeTraits {
    using Type = fp8_e4m3fn_t;
};

template <>
struct QuantTypeTraits<E5M2_QUANT> {
    using Type = fp8_e5m2_t;
};

template <>
struct QuantTypeTraits<E2M1_QUANT> {
    using Type = fp4x2_e2m1_t;
};

#ifdef MEGA_MOE_ARCH35_DEVICE
template <>
struct QuantTypeTraits<BF16_PASSTHROUGH> {
    using Type = bfloat16_t;
};
#endif

enum class AxWMode : uint8_t {
    A8W8,
    A8W4,
    A4W4,
#ifdef MEGA_MOE_ARCH35_DEVICE
    A16W16,
#endif
};

template <typename WeightType, typename QuantOutType>
constexpr AxWMode ResolveAxWMode()
{
    constexpr bool isA8W8 =
        (Std::IsSame<WeightType, fp8_e5m2_t>::value && Std::IsSame<QuantOutType, fp8_e5m2_t>::value) ||
        (Std::IsSame<WeightType, fp8_e4m3fn_t>::value && Std::IsSame<QuantOutType, fp8_e4m3fn_t>::value);
    constexpr bool isA8W4 =
        Std::IsSame<WeightType, fp4x2_e2m1_t>::value && Std::IsSame<QuantOutType, fp8_e4m3fn_t>::value;
    constexpr bool isA4W4 =
        Std::IsSame<WeightType, fp4x2_e2m1_t>::value && Std::IsSame<QuantOutType, fp4x2_e2m1_t>::value;
    static_assert(isA8W8 || isA8W4 || isA4W4, "unsupported activation and weight dtype combination");

    if constexpr (isA8W8) {
        return AxWMode::A8W8;
    }
    if constexpr (isA8W4) {
        return AxWMode::A8W4;
    }
    return AxWMode::A4W4;
}

#ifndef MEGA_MOE_ARCH92_DEVICE
template <typename WeightType, int32_t QuantMode>
struct QuantConfig {
    using QuantOutType = typename QuantTypeTraits<QuantMode>::Type;
    // QuantOutType 表达量化算法和 GMM 的逻辑 dtype；QuantStorageType 用于 UB/GM 量化结果的物理承载。
    // FP4 每字节打包两个元素，基础搬运链路按原始字节处理，因此使用 uint8_t 作为存储类型。
    using QuantStorageType =
        typename std::conditional<Std::IsSame<QuantOutType, fp4x2_e2m1_t>::value, uint8_t, QuantOutType>::type;
    using QuantScaleType = typename std::conditional<(QuantMode >= E5M2_QUANT), fp8_e8m0_t, float>::type;

    static constexpr AxWMode AXW_MODE = ResolveAxWMode<WeightType, QuantOutType>();
    using ActivationQuantOutType =
        typename std::conditional<AXW_MODE == AxWMode::A4W4, fp8_e4m3fn_t, QuantOutType>::type;

    static constexpr uint32_t A_ELEMS_PER_BYTE = PackedElementTraits<QuantOutType>::ELEMENTS_PER_BYTE;
    static constexpr uint32_t B_ELEMS_PER_BYTE = PackedElementTraits<WeightType>::ELEMENTS_PER_BYTE;
    static constexpr uint32_t C_ELEMS_PER_BYTE = PackedElementTraits<ActivationQuantOutType>::ELEMENTS_PER_BYTE;
};
#endif

#ifdef MEGA_MOE_ARCH35_DEVICE
// BF16 路径直接给出数据类型，不依赖 MX scale 或每字节元素数配置。
template <>
struct QuantConfig<bfloat16_t, BF16_PASSTHROUGH> {
    using QuantOutType = bfloat16_t;
    using QuantStorageType = bfloat16_t;
    using ActivationQuantOutType = bfloat16_t;
    static constexpr AxWMode AXW_MODE = AxWMode::A16W16;
};
#endif

#ifdef MEGA_MOE_ARCH92_DEVICE
template <typename WeightType, int32_t QuantMode>
struct QuantConfig {
    using QuantOutType = typename QuantTypeTraits<QuantMode>::Type;
    // QuantOutType 表达量化算法和 GMM 的逻辑 dtype；QuantStorageType 用于 UB/GM 量化结果的物理承载。
    // FP4 每字节打包两个元素，基础搬运链路按原始字节处理，因此使用 uint8_t 作为存储类型。
    using QuantStorageType =
        typename std::conditional<Std::IsSame<QuantOutType, fp4x2_e2m1_t>::value, uint8_t, QuantOutType>::type;
    using QuantScaleType = typename std::conditional<(QuantMode >= E5M2_QUANT), fp8_e8m0_t, float>::type;

    static constexpr AxWMode AXW_MODE = ResolveAxWMode<WeightType, QuantOutType>();
    using ActivationQuantOutType =
        typename std::conditional<AXW_MODE == AxWMode::A4W4, fp8_e4m3fn_t, QuantOutType>::type;

    static constexpr uint32_t A_ELEMS_PER_BYTE = PackedElementTraits<QuantOutType>::ELEMENTS_PER_BYTE;
    static constexpr uint32_t B_ELEMS_PER_BYTE = PackedElementTraits<WeightType>::ELEMENTS_PER_BYTE;
    static constexpr uint32_t C_ELEMS_PER_BYTE = PackedElementTraits<ActivationQuantOutType>::ELEMENTS_PER_BYTE;
};
#endif

struct WorkRange {
    uint32_t start = 0;
    uint32_t count = 0;
};

struct AivJobContext {
    uint32_t jobIndex;
    uint32_t totalJobs;
};

struct MoeStageCommonConfig {
    uint32_t rankId;
    uint32_t worldSize;
    uint32_t moeExpertPerRank;
    uint32_t sharedExpertNum;
    uint32_t tokenNum;
    uint32_t topK;
    uint32_t tokenHiddenDim;
    // GMM1 MMAD 的完整输出列数，也是 W1 的逻辑列数。
    uint32_t gmm1OutputDim;
    // 本次 kernel 按 actMode 确定一次，激活输出宽度由 gmm1OutputDim / activationOutputDivisor 推导。
    uint32_t activationOutputDivisor;
};

// GMM1/GMM2 共用的执行方式：当前 block 的任务分工、专家权重布局与输入步长。
struct GmmExecutionConfig {
    CclStageRingConfig ring{};
    BlockJobContext blockJob;
    bool isPerExpertWeightTensor;
    StridedAConfig inputLayout{};
    bool useStridedInput = false;
};

// 各流水阶段在同步 workspace 中为每个专家预留的 slot 数量。
struct MoeSyncWorkspaceLayout {
    int32_t dispatchFlagSlotCountPerExpert;
    int32_t activationFlagSlotCountPerExpert;
};

struct GroupSyncSlotLayout {
    uint32_t baseSlotCountPerGroup;
    uint32_t extraSlotGroupCount;
};

} // namespace MegaMoeImpl

#endif // MEGA_MOE_TYPES_H
