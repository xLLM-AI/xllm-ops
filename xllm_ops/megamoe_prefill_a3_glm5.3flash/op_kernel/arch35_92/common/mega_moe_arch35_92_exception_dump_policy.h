/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_ARCH35_EXCEPTION_DUMP_POLICY_H
#define MEGA_MOE_ARCH35_EXCEPTION_DUMP_POLICY_H

#include "mc2_exception_dump.h"
#include "mega_moe_arch_policy.h"
#include "mega_moe_gm_layout.h"
#include "../mega_moe_tiling.h"

namespace MegaMoeImpl {

enum class Stage : uint32_t {
    INIT = 0,
    INPUT_PREPARE = 1,
    SHARED_EXPERT_GMM1 = 2,
    CROSS_RANK_SYNC_INPUT = 3,
    MOE_GMM1_ACTIVATION = 4,
    MOE_GMM2_COMBINE = 5,
    SHARED_EXPERT_GMM2 = 6,
    CROSS_RANK_SYNC_OUTPUT = 7,
    UNPERMUTE = 8,
    COMPLETE = 9,
    END = 10 // 公共文件会用END判断，小于END的stage才会dump
};

enum class LoopCountIndex : uint32_t {
    GMM1 = 0,
    GMM2 = 1
};

constexpr size_t GMM_LOOP_COUNT_ALIGNMENT = 64U;

struct alignas(GMM_LOOP_COUNT_ALIGNMENT) GmmLoopCount {
    uint64_t gmm1Count;
    uint64_t gmm2Count;
};

constexpr size_t GMM_LOOP_COUNT_DATA_SIZE = 2U * sizeof(uint64_t);
constexpr size_t GMM_LOOP_COUNT_REGION_OFFSET =
    MC2ExceptionDump::DUMP_HEADER_REGION_SIZE + MC2ExceptionDump::DUMP_TILING_REGION_SIZE +
    MC2ExceptionDump::DUMP_BLOCK_STAGE_REGION_SIZE +
    MC2ExceptionDump::MAX_DUMP_ENTRIES * sizeof(MC2ExceptionDump::DumpParams);
constexpr size_t MAX_AIV_CORE_NUM = 72U;

struct MegaMoeExceptionDumpPolicy {
    using TilingDataT = MegaMoeTilingData;
    using StageEnumT = Stage;
    static constexpr MC2ExceptionDump::OpType OP_TYPE = MC2ExceptionDump::OpType::OP_TYPE_MEGA_MOE;
};

using ExceptionDumpEngine = MC2ExceptionDump::ExceptionDump<MegaMoeExceptionDumpPolicy>;

__aicore__ inline __gm__ GmmLoopCount* RegisterMegaMoeExceptionDump(ExceptionDumpEngine& engine, GM_ADDR dumpBase,
                                                                    GM_ADDR tilingGM,
                                                                    const MegaMoeTilingData* tilingData,
                                                                    const MegaMoeImpl::PeermemInfo& peermemInfo,
                                                                    GM_ADDR peermemBase, GM_ADDR epRankIdAddr)
{
#if MC2_ENABLE_EXCEPTION_DUMP
    engine.Init(dumpBase, tilingGM);
    engine.UpdateStage(Stage::INIT);
    engine.Dump(epRankIdAddr, sizeof(uint32_t));
    engine.Dump(peermemInfo.rankSync.get_ptr(peermemBase), static_cast<size_t>(MegaMoeImpl::PEERMEM_DATA_OFFSET));
    engine.Dump(peermemInfo.maskRecv.get_ptr(peermemBase), static_cast<size_t>(peermemInfo.maskRecv.sizeBytes));
    GM_ADDR loopCountBase = dumpBase + GMM_LOOP_COUNT_REGION_OFFSET;
    engine.Dump(loopCountBase, tilingData->blockAivNum, GMM_LOOP_COUNT_DATA_SIZE, sizeof(GmmLoopCount));

    if ASCEND_IS_NOT_AIV {
        return nullptr;
    }
    __gm__ GmmLoopCount* loopCount =
        reinterpret_cast<__gm__ GmmLoopCount*>(loopCountBase) + MegaMoeHardwarePolicy::GetAivBlockIdx();
    loopCount->gmm1Count = 0U;
    loopCount->gmm2Count = 0U;
    __gm__ uint8_t* loopCountGlobal = reinterpret_cast<GM_ADDR>(loopCount);
    CleanInvalidateGmCacheLine(loopCountGlobal);
    return loopCount;
#else
    (void)engine;
    (void)dumpBase;
    (void)tilingGM;
    (void)tilingData;
    (void)peermemInfo;
    (void)peermemBase;
    (void)epRankIdAddr;
    return nullptr;
#endif
}

__aicore__ inline void UpdateGmmLoopCount(__gm__ GmmLoopCount* loopCount, LoopCountIndex index, uint64_t count)
{
#if MC2_ENABLE_EXCEPTION_DUMP
    if ASCEND_IS_NOT_AIV {
        return;
    }
    if (unlikely(loopCount == nullptr)) {
        return;
    }
    __gm__ uint64_t* countAddr = &loopCount->gmm2Count;
    if (index == LoopCountIndex::GMM1) {
        countAddr = &loopCount->gmm1Count;
    }
    *countAddr = count;
    __gm__ uint8_t* countGlobal = reinterpret_cast<GM_ADDR>(countAddr);
    CleanInvalidateGmCacheLine(countGlobal);
#else
    (void)loopCount;
    (void)index;
    (void)count;
#endif
}

} // namespace MegaMoeImpl

#endif // MEGA_MOE_ARCH35_EXCEPTION_DUMP_POLICY_H
