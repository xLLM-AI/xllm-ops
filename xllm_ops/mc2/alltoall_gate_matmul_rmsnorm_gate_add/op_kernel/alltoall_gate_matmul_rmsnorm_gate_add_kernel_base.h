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
 * \file alltoall_gate_matmul_rmsnorm_gate_add_kernel_base.h
 * \brief xllm-ops 扩展：AlltoallGateMatmulRmsnormGateAdd 的内核主体。
 *
 * 由 AlltoallGateMatmulKernelBase 派生：去掉 bias 与可选输出 all2all_out，转置结果固定放在 workspace 的
 * commLen 之后；归一化收尾需要的地址填进流水线的收尾上下文。主块、尾块两个阶段共用同一个函数，
 * 只是任务的行数和起始行不同。
 */

#ifndef ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_KERNEL_BASE_H
#define ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_KERNEL_BASE_H

namespace Mc2Kernel {
template <typename SchedulerType, typename SchedulerContextType, typename TilingDataType>
class AlltoallGateMatmulRmsnormGateAddKernelBase {
public:
    __aicore__ inline AlltoallGateMatmulRmsnormGateAddKernelBase(SchedulerType* pipeLine)
        : pipeLine_(pipeLine){};
    // 参数顺序与算子定义里输入、输出的顺序一致（不含不支持的可选输入）
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR gate, GM_ADDR residual, GM_ADDR normWeight,
                                GM_ADDR gateTable, GM_ADDR nextWeight, GM_ADDR scale, GM_ADDR shift, GM_ADDR ids,
                                GM_ADDR y, GM_ADDR h, GM_ADDR ffnIn, GM_ADDR workspaceGM,
                                TilingDataType* tilingData, AscendC::TPipe* tPipe);
    __aicore__ inline void Process();

private:
    SchedulerType* pipeLine_;
    SchedulerContextType pipeLineContext_;
    TilingDataType* tilingData_;
    AscendC::TPipe* tPipe_;
    GM_ADDR x1_;
    GM_ADDR x2_;
    GM_ADDR y_;
    GM_ADDR workspaceGM_;
    GM_ADDR commOutGM_;
    GM_ADDR transOutGM_;

private:
    // 一组行数相同的任务：taskCnt 个任务，每个任务 rows 行，第一个任务从全局行 firstRow 开始；
    // isTile 为真用头块的 matmul tiling，否则用尾块的
    __aicore__ inline void ProcessTiles(uint32_t taskCnt, uint32_t rows, uint32_t firstRow, bool isTile);
    // 分级任务（tiling 的 taskLayout != 0）：整次调用一条流水，各任务的行数按 tiling 里的任务表，可以不同
    __aicore__ inline void ProcessGraded();
    // 填一个任务（或一组等分任务）的通信、转置、矩阵乘上下文：rows 行，首行为全局行 firstRow，矩阵乘用 mmTiling。
    // graded = false 时各阶段按"首地址 + 任务序号 × 步长"自己推算地址；true 时地址就是本任务的，步长为 0
    __aicore__ inline void SetupTask(uint32_t rows, uint32_t firstRow, bool graded, Mc2MatmulV3TilingData* mmTiling);
};

template <typename SchedulerType, typename SchedulerContextType, typename TilingDataType>
__aicore__ inline void AlltoallGateMatmulRmsnormGateAddKernelBase<SchedulerType, SchedulerContextType, TilingDataType>::
    Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR gate, GM_ADDR residual, GM_ADDR normWeight, GM_ADDR gateTable,
         GM_ADDR nextWeight, GM_ADDR scale, GM_ADDR shift, GM_ADDR ids, GM_ADDR y, GM_ADDR h, GM_ADDR ffnIn,
         GM_ADDR workspaceGM, TilingDataType* tilingData, AscendC::TPipe* tPipe)
{
    // 获取tilingdata数据
    tilingData_ = tilingData;
    auto&& mc2Tiling_ = tilingData_->alltoallGateMatmulTilingInfo;
    // 管道初始化
    tPipe_ = tPipe;
    x1_ = x1;
    x2_ = x2;
    y_ = y;
    workspaceGM_ = workspaceGM;
    commOutGM_ = workspaceGM;
    transOutGM_ = (GM_ADDR)((uint64_t)commOutGM_ + mc2Tiling_.commLen);
    // 初始化流水线
    pipeLine_->Init();
    pipeLine_->GetContext(&pipeLineContext_);

    // 归一化收尾的上下文（各核都要填：转置阶段在向量核上读取自己那一份）
    auto* epilogue = pipeLineContext_.epilogueContext;
    epilogue->yAddr = y;
    epilogue->residualAddr = residual;
    epilogue->normWeightAddr = normWeight;
    epilogue->gateTableAddr = gateTable;
    epilogue->nextWeightAddr = nextWeight;
    epilogue->scaleAddr = scale;
    epilogue->shiftAddr = shift;
    epilogue->idsAddr = ids;
    epilogue->hAddr = h;
    epilogue->ffnInAddr = ffnIn;
    epilogue->rows = mc2Tiling_.normRows;
    epilogue->n = mc2Tiling_.rankN;
    epilogue->tableRows = mc2Tiling_.tableRows;
    epilogue->epsilon = mc2Tiling_.epsilon;
    epilogue->noCacheStreams = (mc2Tiling_.stageDbgFlags & 0x200U) != 0;
    (void)gate; // 通信 gate 的地址在 alltoall_gate_matmul_rmsnorm_gate_add.cpp 里填进转置上下文
}

template <typename SchedulerType, typename SchedulerContextType, typename TilingDataType>
__aicore__ inline void AlltoallGateMatmulRmsnormGateAddKernelBase<SchedulerType, SchedulerContextType, TilingDataType>::Process()
{
    auto&& mc2Tiling_ = tilingData_->alltoallGateMatmulTilingInfo;
    pipeLine_->stageDbgFlags_ = mc2Tiling_.stageDbgFlags;
    pipeLine_->stageDbgAux_ = mc2Tiling_.stageDbgAux;
    if (mc2Tiling_.taskLayout != 0) {
        // 分级任务：整次调用一条流水，各任务的行数按 tiling 里的任务表
        ProcessGraded();
    } else {
        // 主块流水
        if (mc2Tiling_.tileCnt > 0) {
            ProcessTiles(mc2Tiling_.tileCnt, mc2Tiling_.tileM, 0, true);
        }

        // 尾块流水
        if (mc2Tiling_.tailCnt > 0) {
            ProcessTiles(mc2Tiling_.tailCnt, mc2Tiling_.tailM, mc2Tiling_.tileCnt * mc2Tiling_.tileM, false);
        }
    }

    // 结束流水线
    pipeLine_->End();
}

template <typename SchedulerType, typename SchedulerContextType, typename TilingDataType>
__aicore__ inline void AlltoallGateMatmulRmsnormGateAddKernelBase<SchedulerType, SchedulerContextType, TilingDataType>::
    ProcessTiles(uint32_t taskCnt, uint32_t rows, uint32_t firstRow, bool isTile)
{
    SetupTask(rows, firstRow, false,
              isTile ? &(tilingData_->mc2MmV3TileTilingData) : &(tilingData_->mc2MmV3TailTilingData));
    pipeLineContext_.communicationContext->taskCnt = taskCnt;
    pipeLine_->Begin(taskCnt);
    for (uint32_t index = 0; index < taskCnt; index++) {
        pipeLine_->Step(index, rows, firstRow + index * rows);
    }
    pipeLine_->Finish();
}

template <typename SchedulerType, typename SchedulerContextType, typename TilingDataType>
__aicore__ inline void AlltoallGateMatmulRmsnormGateAddKernelBase<SchedulerType, SchedulerContextType, TilingDataType>::
    ProcessGraded()
{
    auto&& mc2Tiling_ = tilingData_->alltoallGateMatmulTilingInfo;
    Mc2MatmulV3TilingData* mmTiling[A2AMM_GRADED_MAX_CLASSES] = {
        &(tilingData_->mc2MmV3TileTilingData), &(tilingData_->mc2MmV3TailTilingData),
        &(tilingData_->mc2MmV3GradedTilingData[0]), &(tilingData_->mc2MmV3GradedTilingData[1]),
        &(tilingData_->mc2MmV3GradedTilingData[2])};
    // 整次调用全部任务的窗口槽位总字节数：rankDim × 总行数 × rankK × 元素大小
    const uint64_t totalSlotBytes =
        static_cast<uint64_t>(mc2Tiling_.rankDim) * static_cast<uint64_t>(mc2Tiling_.normRows) *
        static_cast<uint64_t>(mc2Tiling_.rankK) * sizeof(DTYPE_X1);
    const uint32_t taskNum = mc2Tiling_.taskNum < A2AMM_GRADED_MAX_TASKS ? mc2Tiling_.taskNum : A2AMM_GRADED_MAX_TASKS;
    pipeLineContext_.communicationContext->taskCnt = taskNum;
    pipeLine_->Begin(taskNum);
    for (uint32_t index = 0; index < taskNum; index++) {
        const uint32_t cls = mc2Tiling_.taskClass[index] < A2AMM_GRADED_MAX_CLASSES ? mc2Tiling_.taskClass[index] : 0;
        const uint32_t rows = mc2Tiling_.taskRows[index];
        const uint32_t firstRow = mc2Tiling_.taskFirstRow[index];
        SetupTask(rows, firstRow, true, mmTiling[cls]);
        pipeLine_->SetGradedTask(static_cast<uint64_t>(firstRow) * mc2Tiling_.rankK, totalSlotBytes);
        pipeLine_->Step(index, rows, firstRow);
    }
    pipeLine_->Finish();
}

template <typename SchedulerType, typename SchedulerContextType, typename TilingDataType>
__aicore__ inline void AlltoallGateMatmulRmsnormGateAddKernelBase<SchedulerType, SchedulerContextType, TilingDataType>::
    SetupTask(uint32_t rows, uint32_t firstRow, bool graded, Mc2MatmulV3TilingData* mmTiling)
{
    auto&& mc2Tiling_ = tilingData_->alltoallGateMatmulTilingInfo;
    // 复用的变量
    const uint64_t rowsMultiRankK = (uint64_t)rows * mc2Tiling_.rankK;
    const uint64_t baseMultiRankK = (uint64_t)firstRow * mc2Tiling_.rankK;

    // matmul计算相关地址和偏移
    pipeLineContext_.computationContext->baseData.aGM = transOutGM_ + baseMultiRankK * (uint64_t)mc2Tiling_.rankDim * sizeof(DTYPE_X1);
    pipeLineContext_.computationContext->baseData.bGM = x2_;
    pipeLineContext_.computationContext->baseData.cGM = y_ + (uint64_t)firstRow * mc2Tiling_.rankN * sizeof(DTYPE_Y);
    pipeLineContext_.computationContext->baseData.biasGM = nullptr;
    pipeLineContext_.computationContext->baseData.aOffset = graded ? 0 : rowsMultiRankK * (uint64_t)mc2Tiling_.rankDim * sizeof(DTYPE_X1);
    pipeLineContext_.computationContext->baseData.bOffset = (uint64_t)0UL;
    pipeLineContext_.computationContext->baseData.cOffset = graded ? 0 : (uint64_t)rows * mc2Tiling_.rankN * sizeof(DTYPE_Y);
    pipeLineContext_.computationContext->tilingDataPtr = mmTiling;

    // 转置相关地址和偏移
    pipeLineContext_.transposeContext->transposeSrcAddr = commOutGM_ + baseMultiRankK * sizeof(DTYPE_X1);
    pipeLineContext_.transposeContext->transposeDstAddr =
        transOutGM_ + baseMultiRankK * (uint64_t)mc2Tiling_.rankDim * sizeof(DTYPE_X1);
    pipeLineContext_.transposeContext->transposeSrcOffset = graded ? 0 : rowsMultiRankK * sizeof(DTYPE_X1);
    pipeLineContext_.transposeContext->transposeDstOffset = graded ? 0 : rowsMultiRankK * (uint64_t)mc2Tiling_.rankDim * sizeof(DTYPE_X1);
    pipeLineContext_.transposeContext->nextSrcBlockOffset =
        (uint64_t)mc2Tiling_.rankM * mc2Tiling_.rankK / mc2Tiling_.rankDim;
    pipeLineContext_.transposeContext->nextDstBlockOffset = (uint64_t)mc2Tiling_.rankK;
    pipeLineContext_.transposeContext->rankCnt = (uint64_t)mc2Tiling_.rankDim;
    pipeLineContext_.transposeContext->innerAxis = (uint64_t)mc2Tiling_.rankK;
    pipeLineContext_.transposeContext->transM = (uint64_t)rows;
    pipeLineContext_.transposeContext->innerOffsetIn = (uint64_t)mc2Tiling_.rankK;
    pipeLineContext_.transposeContext->innerOffsetOut = (uint64_t)mc2Tiling_.rankK * mc2Tiling_.rankDim;

    // 通信相关地址和偏移
    pipeLineContext_.communicationContext->sendBuffer = x1_ + baseMultiRankK * (uint64_t)sizeof(DTYPE_X1);
    pipeLineContext_.communicationContext->recvBuffer = commOutGM_ + baseMultiRankK * sizeof(DTYPE_X1);
    pipeLineContext_.communicationContext->sendOffset = rowsMultiRankK * (uint64_t)sizeof(DTYPE_X1);
    pipeLineContext_.communicationContext->recvOffset = pipeLineContext_.communicationContext->sendOffset;
    pipeLineContext_.communicationContext->sendCount = rowsMultiRankK;
    pipeLineContext_.communicationContext->strideCount = pipeLineContext_.transposeContext->nextSrcBlockOffset;
    pipeLineContext_.communicationContext->hcclDataType = mc2Tiling_.hcclDataType;
}
}; // namespace Mc2Kernel
#endif
