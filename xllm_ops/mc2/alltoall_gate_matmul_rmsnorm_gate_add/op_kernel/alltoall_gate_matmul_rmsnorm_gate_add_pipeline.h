/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can use, redistribute, and/or modify it under the terms of the
 * CANN Open Software License Agreement Version 2.0 ("License"). You should have received a copy of the
 * License with this software. If not, see the LICENSE file in the root of this software repository.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR
 * PURPOSE. See the License for the specific language governing permissions and limitations under the
 * License.
 */

/*!
 * \file alltoall_gate_matmul_rmsnorm_gate_add_pipeline.h
 * \brief xllm-ops 扩展：AlltoallGateMatmulRmsnormGateAdd 的流水线。
 *
 * 与 AlltoallGateMatmul 的流水（alltoall_gate_matmul_pipeline.h）相比多一个归一化收尾阶段，只在向量核上运行：
 *   向量核：通信(i) → 全向量核同步 → 转置(i) → 置标志 9（本任务的 A 块就绪）
 *           → 等标志 10（本组 Cube 核已写完上一个任务的矩阵乘输出）→ 全向量核同步 → 收尾(i-1)
 *   Cube 核：等标志 9 → 矩阵乘(i) → 置标志 10（PIPE_FIX：Fixpipe 把本任务的全部分片写完后才生效）
 * 收尾(i-1) 与矩阵乘(i) 同时进行；每个任务的收尾由全部向量核分摊（输出块的行按向量核数连续分段）。
 * 标志 10 每个任务由本组的 Cube 核置位一次、被本组的两个向量核各等待一次，主块阶段与尾块阶段各自配平。
 * 一个任务的输出块由全部 Cube 核分摊写出，所以标志 10 之后还要做一次全向量核同步，才能保证所有 Cube 核都已写完
 * （只等本组的标志时，第一次调用里收尾阶段会读到尚未写完的 y，2026-12-17 用"调用前把输出填成 NaN"的办法确认过）。
 */

#ifndef ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_PIPELINE_H
#define ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_PIPELINE_H

#include "common/op_kernel/mc2_templates/communication/comm_stage.h"
#include "window_communicator.h"
#include "common/op_kernel/mc2_templates/computation/math/mc2_vec_transpose.h"
#include "common/op_kernel/mc2_templates/computation/matmul/mc2_fp_matmul.h"
#include "./mc2_rmsnorm_gate_add_epilogue.h"

namespace Mc2Kernel {
constexpr uint16_t kNormEpilogueReadyFlag = 10; // Cube 核 -> 向量核：本任务的矩阵乘输出已写回 GM

// xllm-ops 扩展：只有窗口直写通信器支持"转置阶段直接读窗口槽位"。流水的 Process 按调试位（stageDbgFlags_ 的
// bit3 为 1 时关闭）每个阶段开始前设置一次开关；其它通信器类型走空实现，流水行为不变。
template <typename ContextType, typename TilingDataType>
__aicore__ inline void SetFusedTranspose(MC2KernelTemplate::WindowCommunicator<ContextType, TilingDataType>& comm,
                                         bool on)
{
    comm.fusedTranspose_ = on;
}

template <typename CommunicationType>
__aicore__ inline void SetFusedTranspose(CommunicationType&, bool)
{
}

// 调试：转置直读窗口时仍做一遍暂存拷贝（纯搬运）；其它通信器类型为空实现
template <typename ContextType, typename TilingDataType>
__aicore__ inline void SetForceStaging(MC2KernelTemplate::WindowCommunicator<ContextType, TilingDataType>& comm,
                                       bool on)
{
    comm.forceStaging_ = on;
}

template <typename CommunicationType>
__aicore__ inline void SetForceStaging(CommunicationType&, bool)
{
}

// 调试：向量核做小占用面积的搬运（每个任务每个块把一个 chunk 拷 count 次）；其它通信器类型为空实现
template <typename ContextType, typename TilingDataType>
__aicore__ inline void SetSmallTraffic(MC2KernelTemplate::WindowCommunicator<ContextType, TilingDataType>& comm,
                                       uint32_t count)
{
    comm.smallTraffic_ = count;
}

template <typename CommunicationType>
__aicore__ inline void SetSmallTraffic(CommunicationType&, uint32_t)
{
}

// 调试：暂存拷贝加"不进 L2 缓存"提示；其它通信器类型为空实现
template <typename ContextType, typename TilingDataType>
__aicore__ inline void SetNoCacheStaging(MC2KernelTemplate::WindowCommunicator<ContextType, TilingDataType>& comm,
                                         bool on)
{
    comm.noCacheStaging_ = on;
}

template <typename CommunicationType>
__aicore__ inline void SetNoCacheStaging(CommunicationType&, bool)
{
}

// 调试：发送时读 x1 的一侧加"不进 L2 缓存"提示；其它通信器类型为空实现
template <typename ContextType, typename TilingDataType>
__aicore__ inline void SetNoCacheSend(MC2KernelTemplate::WindowCommunicator<ContextType, TilingDataType>& comm,
                                     bool on)
{
    comm.noCacheSend_ = on;
}

template <typename CommunicationType>
__aicore__ inline void SetNoCacheSend(CommunicationType&, bool)
{
}

// 调试：小占用搬运改为每次迭代拷不同的 chunk；其它通信器类型为空实现
template <typename ContextType, typename TilingDataType>
__aicore__ inline void SetSpreadTraffic(MC2KernelTemplate::WindowCommunicator<ContextType, TilingDataType>& comm,
                                       bool on)
{
    comm.spreadTraffic_ = on;
}

template <typename CommunicationType>
__aicore__ inline void SetSpreadTraffic(CommunicationType&, bool)
{
}

// 每个任务转置前调用：把转置阶段的源地址改成本 rank 的窗口（[srcRank][rows][K]，分片间距 SliceBytes()），
// 本 rank 发给自己的分片改从 x1 读；commAddr 取一个使转置阶段反推出的 tile 首行全局行号正确的假地址。
template <typename ContextType, typename TilingDataType, typename TransposeType>
__aicore__ inline void SetupFusedTranspose(MC2KernelTemplate::WindowCommunicator<ContextType, TilingDataType>& comm,
                                           TransposeType& trans, uint32_t taskFirstRow, bool enable)
{
    if (!comm.fusedTranspose_ || !enable) {
        return;
    }
    auto* tc = trans.GetContextPtr();
    tc->transposeSrcAddr = reinterpret_cast<GM_ADDR>(comm.WindowBase());
    tc->nextSrcBlockOffset = comm.SliceElems();
    tc->transposeSrcOffset = 0;
    tc->commAddr = reinterpret_cast<GM_ADDR>(reinterpret_cast<uintptr_t>(tc->transposeSrcAddr) -
                                             static_cast<uint64_t>(taskFirstRow) * tc->innerOffsetIn * comm.ElemSize());
    tc->selfSrcAddr = comm.SelfSliceAddr();
    tc->selfRank = comm.Rank();
}

template <typename CommunicationType, typename TransposeType>
__aicore__ inline void SetupFusedTranspose(CommunicationType&, TransposeType&, uint32_t, bool)
{
}

// 分级任务（每个任务的行数不同）：每个任务的通信开始之前调用，给出本任务首行的全局行号（× rankK，即按 K 计的
// 元素数）和整次调用全部任务的窗口槽位总字节数；调用方已经把通信 context 的 sendBuffer / sendCount /
// sendOffset / recvBuffer 改成本任务的值。只有窗口直写通信器支持，其它通信器类型为空实现。
template <typename ContextType, typename TilingDataType>
__aicore__ inline void SetGradedTask(MC2KernelTemplate::WindowCommunicator<ContextType, TilingDataType>& comm,
                                     uint64_t taskFirstRowElems, uint64_t totalSlotBytes)
{
    comm.SetGradedTask(taskFirstRowElems, totalSlotBytes);
}

template <typename CommunicationType>
__aicore__ inline void SetGradedTask(CommunicationType&, uint64_t, uint64_t)
{
}

template <typename ComputationContextType, typename EpilogueContextType>
struct AlltoallGateMatmulRmsnormGateAddPipelineContext {
    // computation
    ComputationContextType* computationContext;
    // transpose
    MC2KernelTemplate::MC2TransposeContext* transposeContext;
    // communication
    MC2KernelTemplate::MC2AlltoAllContext* communicationContext;
    // normalization epilogue
    EpilogueContextType* epilogueContext;
};

// 通信、转置、矩阵乘、归一化收尾模板
template <typename CommunicationType, typename TransposeType, typename ComputationType, typename EpilogueType,
          typename ContextType>
class AlltoallGateMatmulRmsnormGateAddPipeLine {
public:
    __aicore__ inline AlltoallGateMatmulRmsnormGateAddPipeLine(CommunicationType* commStage, TransposeType* transStage,
                                                               ComputationType* computeStage,
                                                               EpilogueType* epilogueStage)
        : commStage_(commStage),
          transStage_(transStage),
          computeStage_(computeStage),
          epilogueStage_(epilogueStage){};

    __aicore__ inline void Init();

    __aicore__ inline void GetContext(ContextType* context);

    // 一次流水运行（一组行数相同的任务，或分级任务的全部任务）：
    //   Begin(taskCnt) → 对每个任务 Step(index, rows, firstRow) → Finish()。
    // 第 index 个任务处理全局行 [firstRow, firstRow + rows)：通信、转置、矩阵乘的地址和大小由 KernelBase 在 Step
    // 之前填进各阶段的 context；上一个任务的收尾与本任务的矩阵乘重叠，最后一个任务的收尾在 Finish() 里做。
    __aicore__ inline void Begin(uint32_t taskCnt);

    __aicore__ inline void Step(uint32_t index, uint32_t rows, uint32_t firstRow);

    __aicore__ inline void Finish();

    __aicore__ inline void End();

    // 分级任务：KernelBase 在每次 Step 之前调用（说明见文件头的 SetGradedTask）；其它通信器类型不做任何事
    __aicore__ inline void SetGradedTask(uint64_t taskFirstRowElems, uint64_t totalSlotBytes)
    {
        Mc2Kernel::SetGradedTask(*commStage_, taskFirstRowElems, totalSlotBytes);
    }

    // 分阶段计时用的跳过位（XLLM_A2AMM_STAGEDBG，仅调试，输出无效）：
    // bit0 跳过转置，bit1 跳过矩阵乘，bit2 跳过归一化收尾；同步标志照常收发
    uint32_t stageDbgFlags_ = 0;
    // 调试位的附加参数：bit5（向量核纯标量空转）时每个任务的乘加次数 = stageDbgAux_ × 1000
    uint32_t stageDbgAux_ = 0;

private:
    CommunicationType* commStage_;  // 通信节点
    TransposeType* transStage_;     // 转置计算的计算节点
    ComputationType* computeStage_; // 矩阵乘的计算节点
    EpilogueType* epilogueStage_;   // 归一化收尾节点（仅向量核）
    uint32_t runTaskCnt_ = 0;       // 本次流水运行的任务数
    uint32_t prevRows_ = 0;         // 上一个任务的行数（它的收尾在当前任务的矩阵乘下面做）
    uint32_t prevFirstRow_ = 0;     // 上一个任务首行的全局行号
    // 时间线标记（bit4，仅调试）：块 0 在 x1 头部的调试区（通信器转储区之后）记录各阶段的周期计数低 32 位。
    // 向量核块 0：每个任务 6 个字 [52 + 6t]：循环开始 / 通信+同步后 / 转置+标志 9 后 / 等到标志 10 后 /
    // 收尾后（第 5、6 个字备用）；最后一次收尾记在 [76]（等到标志 10）和 [77]（收尾结束）。
    // Cube 核块 0：每个任务 4 个字 [80 + 4t]：等到标志 9 后 / 矩阵乘返回后 / 置标志 10 后 / 备用。
    __gm__ int32_t* dbg_ = nullptr;
};

template <typename CommunicationType, typename TransposeType, typename ComputationType, typename EpilogueType,
          typename ContextType>
__aicore__ inline void
AlltoallGateMatmulRmsnormGateAddPipeLine<CommunicationType, TransposeType, ComputationType, EpilogueType,
                                         ContextType>::Init()
{
    commStage_->Init();
    computeStage_->Init();
}

template <typename CommunicationType, typename TransposeType, typename ComputationType, typename EpilogueType,
          typename ContextType>
__aicore__ inline void
AlltoallGateMatmulRmsnormGateAddPipeLine<CommunicationType, TransposeType, ComputationType, EpilogueType,
                                         ContextType>::GetContext(ContextType* context)
{
    context->communicationContext = commStage_->GetContextPtr();
    context->transposeContext = transStage_->GetContextPtr();
    context->computationContext = computeStage_->GetContextPtr();
    context->epilogueContext = epilogueStage_->GetContextPtr();
}

template <typename CommunicationType, typename TransposeType, typename ComputationType, typename EpilogueType,
          typename ContextType>
__aicore__ inline void
AlltoallGateMatmulRmsnormGateAddPipeLine<CommunicationType, TransposeType, ComputationType, EpilogueType,
                                         ContextType>::Begin(uint32_t taskCnt)
{
    commStage_->PrepareAll(taskCnt);
    runTaskCnt_ = taskCnt;
    prevRows_ = 0;
    prevFirstRow_ = 0;
    dbg_ = nullptr;
}

template <typename CommunicationType, typename TransposeType, typename ComputationType, typename EpilogueType,
          typename ContextType>
__aicore__ inline void
AlltoallGateMatmulRmsnormGateAddPipeLine<CommunicationType, TransposeType, ComputationType, EpilogueType,
                                         ContextType>::Step(uint32_t index, uint32_t rows, uint32_t firstRow)
{
    const bool skipTranspose = (stageDbgFlags_ & 0x1U) != 0;
    const bool skipMatmul = (stageDbgFlags_ & 0x2U) != 0;
    const bool skipEpilogue = (stageDbgFlags_ & 0x4U) != 0;
    const bool fusedTranspose = (stageDbgFlags_ & 0x8U) == 0; // bit3：关闭"转置直读窗口"，回到暂存拷贝
    SetFusedTranspose(*commStage_, fusedTranspose);
    SetForceStaging(*commStage_, (stageDbgFlags_ & 0x40U) != 0);
    SetSmallTraffic(*commStage_, (stageDbgFlags_ & 0x80U) != 0 ? stageDbgAux_ : 0U);
    SetNoCacheStaging(*commStage_, (stageDbgFlags_ & 0x100U) != 0);
    SetNoCacheSend(*commStage_, (stageDbgFlags_ & 0x400U) != 0);
    SetSpreadTraffic(*commStage_, (stageDbgFlags_ & 0x800U) != 0);
    __gm__ int32_t* dbg = dbg_;
    if (index == 0) {
        // 第一个任务：通信 context 的 sendBuffer 已经是本次运行第一个任务在 x1 里的首地址
        dbg = nullptr;
        if ((stageDbgFlags_ & 0x10U) != 0 && GetBlockIdx() == 0) {
            dbg = reinterpret_cast<__gm__ int32_t*>(commStage_->GetContextPtr()->sendBuffer);
        }
        dbg_ = dbg;
    }
    if ASCEND_IS_AIV {
        if (dbg != nullptr && index < 4) {
            dbg[52 + 6 * index] = static_cast<int32_t>(AscendC::GetSystemCycle());
        }
        commStage_->Process(index);
        AscendC::SyncAll<true>();
        if (dbg != nullptr && index < 4) {
            dbg[53 + 6 * index] = static_cast<int32_t>(AscendC::GetSystemCycle());
        }
        if (!skipTranspose) {
            SetupFusedTranspose(*commStage_, *transStage_, firstRow, fusedTranspose);
            transStage_->Process(index);
        }
        // 核间使用软同步，当前搭配的matmul没有使用软同步标识索引8和9，后续如果matmul有变化需要同步调整
        AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(8);
        AscendC::CrossCoreWaitFlag(8);
        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(9);
        if ((stageDbgFlags_ & 0x20U) != 0) {
            // 调试：纯标量空转（不访存），与 Cube 核本任务的矩阵乘同时进行
            uint32_t acc = static_cast<uint32_t>(index) + 1u;
            for (uint32_t k = 0; k < stageDbgAux_ * 1000u; ++k) {
                acc = acc * 1664525u + 1013904223u;
            }
            if (acc == 0x9E3779B9u && dbg != nullptr) {
                dbg[98] = 1; // 几乎不会发生；只为防止循环被优化掉
            }
        }
        if (dbg != nullptr && index < 4) {
            dbg[54 + 6 * index] = static_cast<int32_t>(AscendC::GetSystemCycle());
        }
        if (index > 0) {
            // 本组的 Cube 核已经写完上一个任务的矩阵乘输出；一个任务的输出由全部 Cube 核分摊写出，
            // 所以还要等全部向量核都走到这里（即所有 Cube 核都已写完）才能读它。
            // 上一个任务的收尾与本任务的矩阵乘重叠
            AscendC::CrossCoreWaitFlag<0x2>(kNormEpilogueReadyFlag);
            AscendC::SyncAll<true>();
            if (dbg != nullptr && index < 4) {
                dbg[55 + 6 * index] = static_cast<int32_t>(AscendC::GetSystemCycle());
            }
            if (!skipEpilogue) {
                epilogueStage_->Process(prevFirstRow_, prevRows_);
            }
            if (dbg != nullptr && index < 4) {
                dbg[56 + 6 * index] = static_cast<int32_t>(AscendC::GetSystemCycle());
            }
        }
    }
    if ASCEND_IS_AIC {
        AscendC::CrossCoreWaitFlag(9);
        if (dbg != nullptr && index < 4) {
            dbg[80 + 4 * index] = static_cast<int32_t>(AscendC::GetSystemCycle());
        }
        if (!skipMatmul) {
            computeStage_->Process(index);
        }
        if (dbg != nullptr && index < 4) {
            dbg[81 + 4 * index] = static_cast<int32_t>(AscendC::GetSystemCycle());
        }
        // PIPE_FIX：标志在 Fixpipe 把本任务的全部分片写回 GM 之后才对向量核可见。
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(kNormEpilogueReadyFlag);
        if (dbg != nullptr && index < 4) {
            dbg[82 + 4 * index] = static_cast<int32_t>(AscendC::GetSystemCycle());
        }
    }
    prevRows_ = rows;
    prevFirstRow_ = firstRow;
}

template <typename CommunicationType, typename TransposeType, typename ComputationType, typename EpilogueType,
          typename ContextType>
__aicore__ inline void
AlltoallGateMatmulRmsnormGateAddPipeLine<CommunicationType, TransposeType, ComputationType, EpilogueType,
                                         ContextType>::Finish()
{
    if ASCEND_IS_AIV {
        if (runTaskCnt_ > 0) {
            AscendC::CrossCoreWaitFlag<0x2>(kNormEpilogueReadyFlag);
            AscendC::SyncAll<true>();
            if (dbg_ != nullptr) {
                dbg_[76] = static_cast<int32_t>(AscendC::GetSystemCycle());
            }
            if ((stageDbgFlags_ & 0x4U) == 0) {
                epilogueStage_->Process(prevFirstRow_, prevRows_);
            }
            if (dbg_ != nullptr) {
                dbg_[77] = static_cast<int32_t>(AscendC::GetSystemCycle());
            }
        }
    }
}

template <typename CommunicationType, typename TransposeType, typename ComputationType, typename EpilogueType,
          typename ContextType>
__aicore__ inline void
AlltoallGateMatmulRmsnormGateAddPipeLine<CommunicationType, TransposeType, ComputationType, EpilogueType,
                                         ContextType>::End()
{
    commStage_->End();
    computeStage_->End();
}
}; // namespace Mc2Kernel

#endif
