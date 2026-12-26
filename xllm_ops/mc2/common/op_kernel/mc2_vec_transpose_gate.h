/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 *
 * This program is free software: you can use, redistribute it, and/or modify it under the terms of the
 * CANN Open Software License Agreement Version 2.0 ("License"). You should have received a copy of the
 * License with this software. If not, see the LICENSE file in the root directory of this software repository.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file mc2_vec_transpose_gate.h
 * \brief AlltoallGateMatmul 的带 gate 的转置阶段（xllm-ops 扩展，基于 arch22 的 MC2VecTranspose）。
 *
 * 与上游 mc2_vec_transpose.h 中的 MC2VecTranspose 相比，只在 CopyIn 与 CopyOut 之间插入一次
 * “按行乘 gate”的向量计算；切分方式、搬运参数、核间分工与原实现完全一致。通信阶段
 * （comm_stage.h / hccl_primitives.h）与流水（alltoall_gate_matmul_pipeline.h）均未改动：
 * 流水只通过 TransposeType 这一模板参数使用本类，接口与 MC2VecTranspose 相同；
 * 上下文结构体继承自 MC2TransposeContext，流水通过基类指针无感地使用它。
 *
 * 数据流（接收端视角，R = rankDim，H_local = headsPerRank，D = headDim，M_local = ceil(x1 的 M / R)）：
 *   alltoall 接收缓冲 recv[s][t][c]           形状 [R][M_local][H_local*D]，s = 源 rank，t = 本 rank 的 token，
 *                                             c = h_local*D + d
 *   转置输出       A[t][s*H_local*D + c]      形状 [M_local][R*H_local*D]，行主序，直接作为 matmul 的 A 矩阵
 *   gate           gateGM[t][s*H_local + c/D] 形状 [M_local][R*H_local]，与转置输出逐元素对应
 *
 * gate 的展开语义是 repeat_interleave（每个系数沿 headDim 连续重复 D 次），不是逐列 broadcast。
 * A3（dav_c220）的向量 Mul 不支持 bf16，所以乘法在 fp32 域按 ROWS_PER_MUL 行分批完成：
 *   1) gate 系数搬入 UB，Cast 成 fp32，每行 headsInBlock 个系数占 1 个 32B block（其余补 0）；
 *   2) 一条 Brcb 把每行 8 个系数各自扩成 1 个 block；
 *   3) 展开方式分两条路径：
 *      - 快速路径（headDim == 128，即 joyo v2 的配置）：不展开 gate。数据 Cast 成 fp32 后，对每个 (行, head)
 *        的两个 64 元素段各用一条单 repeat 的 Mul（mask = 64、repeat = 1、src1 块步长 0），让同一个 repeat 内的
 *        两个源 block 读同一个系数 block，省掉 v1 中 128 条 Copy 小指令和一块 [16, 256] 的 fp32 展开缓冲。
 *        注意不能用“repeat = 2 + 重复步长 0”把整个 head 合成一条指令：设备实测（A3）表明块步长 0 与重复
 *        步长 0 叠加时，只有第一个 repeat 读到的系数是对的，第二个 repeat 读到的是不可预测的内容；
 *      - 通用路径（其它 headDim）：对每个 (行, head)，用 Copy(mask=8, rep=D/8, srcBlkStride=0,
 *        srcRepStride=0) 把该 block 连续复制 D/8 次，得到与数据逐元素对齐的展开 gate；
 *   4) Cast(data) -> Mul -> Cast 回原类型，原位写回。
 *
 * 搬运与计算重叠（v3，本轮在 v2 双缓冲预取之上继续压三类额外开销）：
 *   a. gate 系数搬运（64 行 × ≤8B 的 stride 小搬运）从“计算到点再搬 + 立即等待”改为随数据预取
 *      （IssueGateLoad，gateUb 双缓冲按 seq 奇偶交替），使用点的 MTE2_V 等待必然早已完成，
 *      向量流水不再每块硬停一次；
 *   b. gate 预备（v2：每批 Duplicate + rows 条 mask≤8 的小 Cast + Brcb）压缩到每批三条指令
 *      （PrepareGateBlk）：一条覆盖 [rows,16] 的 Cast + 一条块压缩 Copy（fp32 第 2r 块 -> 第 r 块，
 *      步长均非零）+ 一条 Brcb，每批省 ~70 条小指令与多次 PIPE_V 屏障；
 *   c. CopyOut 之后的 MTE3 排空从“本块内同步等待”改为“延迟一个块再等”：数据队列加深到 3，
 *      搬入发射挪到迭代末尾，MTE3(seq-1) 的排空被 iter(seq) 的整块向量计算盖住；缓冲在途占用
 *      恰好 3 块（搬入中 seq+1 / seq+2 + 计算中 seq），MTE2 预取距离与 v2 相同。
 *
 * 整行模式（v4）：rankK 是 headDim 的整数倍、一个块（64 行 × rankK 的 bf16）不超过 ROW_NATURAL_MAX_BYTES、
 * 且快速路径的条件成立时，列方向不再按 256 个元素切开，一个块就是完整的 64 行 × rankK：
 *   - 窗口分片（或 x1 里发给自己的那一片）的一行是连续的 rankK 个元素。按 256 列切块时，joyo v2 的
 *     rankK = 384 被切成 256 + 128 两块，每次搬入是 64 个 512 B（或 256 B）的小块、行间距 768 B；
 *     整行模式下搬入是 64 行 × 768 B 的一段连续数据，一条搬运指令完成；
 *   - 搬出按 768 B 的块写进 A 的各行，搬运块数是原来的一半。
 *   其它 rankK（不是 headDim 的整数倍、块过大、或 headDim 不是 128）仍按 256 列切分。
 *
 * 事件号分配（硬同步标记是“置位 - 等待即消费”的二值事件；不同 HardEvent 类型各自独立编号，
 * 上游 v2 实现里 EVENT_ID6 就同时用于 V_MTE3 与 MTE3_V）：
 *   - TQue（深度 3）占用 MTE2_V / V_MTE2 的 0..2；
 *   - MTE2_V 的 3/4：gate 预取槽标记，按 seq 奇偶交替；
 *   - MTE3_V 的 5/7：MTE3 排空标记，按 seq 奇偶交替；
 *   - V_MTE3 的 6/7：CopyOut 前的 V -> MTE3 同步，按 seq 奇偶交替；
 *   - V_MTE2 的 5：gate 槽被下一个使用者的搬入覆盖前的“V 已读完”保护（见 IssueCopyIn）。
 *   同一 (类型, ID) 上按奇偶或单调语义保证任意时刻至多一个未决的 Set-Wait 对；若共用一个 ID
 *   出现 Set-Set-Wait 交错，等待消费的是“某一次”置位而非特定那次，轻则引入假依赖、重则漏事件。
 */

#ifndef MC2_VEC_TRANSPOSE_GATE_H
#define MC2_VEC_TRANSPOSE_GATE_H

#include "common/op_kernel/mc2_templates/computation/math/mc2_vec_transpose.h"

namespace MC2KernelTemplate{
using namespace AscendC;

// ---- 调试开关（编译期，默认都为 1 = v3 的完整行为）----
// 置 0 可单独关闭一项改动，用于在设备上分离各项优化的影响。
//   GATE_OPT_FAST_MUL        = 0：headDim == 128 也走 v1 的 Copy 展开路径（保留按批预备与排空延迟）。
//   GATE_OPT_DBUFFER         = 0：不预取，每块“搬入 -> 等待 -> 计算 -> 搬出”。
//   GATE_OPT_DEFER_DRAIN     = 0：不延迟 MTE3 排空，退回 v2 的深度 2 + 本块内排空 + gate 到点再搬。
//                               （DEFER_DRAIN 依赖 DBUFFER 的预取结构，两者同时为 1 才生效。）
#ifndef GATE_OPT_FAST_MUL
#define GATE_OPT_FAST_MUL 1
#endif
#ifndef GATE_OPT_DBUFFER
#define GATE_OPT_DBUFFER 1
#endif
#ifndef GATE_OPT_DEFER_DRAIN
#define GATE_OPT_DEFER_DRAIN 1
#endif

// 排空延迟（深度 3 + 迭代末尾发射 + gate 预取）实际生效条件
#if GATE_OPT_DBUFFER && GATE_OPT_DEFER_DRAIN
#define GATE_DEFER_ACTIVE 1
#else
#define GATE_DEFER_ACTIVE 0
#endif

// 继承 MC2TransposeContext：流水通过基类指针（MC2TransposeContext*）使用转置上下文，
// 派生类指针到基类指针的隐式转换是标准行为（设备编译器不允许“首成员地址”式的结构体指针转换）。
struct MC2TransposeGateContext : public MC2TransposeContext {
    GM_ADDR gateAddr;          // gate 首地址，形状 [ceil(rankM / rankDim)][rankDim * headsPerRank]
    uint32_t headsPerRank;     // 每个 rank 负责的 head 数 H_local
    uint32_t headDim;          // 每个 head 的维度 D
    GM_ADDR commAddr;          // alltoall 接收缓冲首地址（= workspace 首地址），用于反推当前 tile 的全局行号
    // xllm-ops 扩展（尾部融合算子的窗口直读路径，默认不用）：非空时，源 rank 为 selfRank 的块改从 selfSrcAddr 读
    // （x1 里本 rank 发给自己的分片，[transM][innerAxis] 连续），其余块仍按 transposeSrcAddr + rankIdx *
    // nextSrcBlockOffset 读取；此时 transposeSrcAddr 指向本 rank 的窗口而不是 commOut。
    GM_ADDR selfSrcAddr = nullptr;
    int32_t selfRank = -1;
};

template <typename transposeDataType>
class MC2VecTransposeGate {
public:
    __aicore__ inline MC2VecTransposeGate(TPipe *tPipe) : tPipe_(tPipe){};
    __aicore__ inline MC2TransposeGateContext* GetContextPtr();
    __aicore__ inline void Process(uint32_t taskIndex);

protected:
    __aicore__ inline void Init(GM_ADDR transposeSrcAddr, GM_ADDR transposeDstAddr);
    __aicore__ inline void Process();
    __aicore__ inline void Destroy();
    static constexpr uint32_t MAIN_TILEM_SPLIT_SIZE = 64;
    static constexpr uint32_t MAIN_INNER_AXIS_SPLIT_SIZE = 256;
    static constexpr uint32_t MULTIPLE_AIV_TO_AIC = 2;
    static constexpr uint32_t TWO_FACTOR = 2;
    static constexpr uint32_t AIV_TO_AIC_RATIO = 2;
    // 一批处理的行数；fp32 数据缓冲 ROWS_PER_MUL * 256 * 4B = 16KB
    static constexpr uint32_t ROWS_PER_MUL = 16;
    // 一个 32B block 内的 fp32 元素数，也是 Brcb 的单 repeat 输出 block 数
    static constexpr uint32_t FP32_PER_BLOCK = 8;
    // v2 快速路径针对的 headDim（joyo v2：head_dim = 128）。其它 headDim 仍走 v1 的通用展开路径。
    static constexpr uint32_t FAST_HEAD_DIM = 128;
    // 快速路径每条 Mul 的 repeat 数：一个 head 的 headDim 个 fp32 元素 = headDim / 64 个 repeat（每个 repeat 处理 64 个 fp32 = 2 个 block）
    static constexpr uint32_t FAST_MUL_REPEATS = FAST_HEAD_DIM / (FP32_PER_BLOCK * FP32_PER_BLOCK);
    // 整行模式下一个块（64 行 × rankK，bf16）的上限：再大时 3 块在途的数据缓冲连同 fp32 工作缓冲放不进 UB
    static constexpr uint32_t ROW_NATURAL_MAX_BYTES = 48 * 1024;
    // 数据队列深度：延迟排空时 3（计算 1 块 + 搬入在途 2 块），否则 2（v2 双缓冲）
    static constexpr uint32_t IN_QUEUE_DEPTH = GATE_DEFER_ACTIVE ? 3 : 2;
    static __aicore__ inline uint32_t Align32(uint32_t x) { return (x + 31) / 32 * 32; }
    // gateUb 一个槽的元素数（64 行 × 32B）
    static __aicore__ inline uint32_t GateUbSlotEls() {
        return Align32(MAIN_TILEM_SPLIT_SIZE * 32) / sizeof(transposeDataType);
    }
    // 事件号按 seq 奇偶交替（理由见文件头）；auto 由 EVENT_IDn 的实际类型决定
    static __aicore__ inline auto GateEvtId(const uint64_t seq) { return (seq & 1UL) ? EVENT_ID4 : EVENT_ID3; }
    static __aicore__ inline auto DrainEvtId(const uint64_t seq) { return (seq & 1UL) ? EVENT_ID7 : EVENT_ID5; }
    static __aicore__ inline auto CopyOutEvtId(const uint64_t seq) { return (seq & 1UL) ? EVENT_ID7 : EVENT_ID6; }

//成员变量定义
    MC2TransposeGateContext context_;
    GlobalTensor<transposeDataType> tranposeGm_;
    GlobalTensor<transposeDataType> selfGm_;   // 窗口直读路径下 x1 里本 rank 发给自己的分片
    GlobalTensor<transposeDataType> ubOutGm_;
    GlobalTensor<transposeDataType> gateGm_;
    // 数据队列：深度见 IN_QUEUE_DEPTH。每块 [64, colSplit_] bf16（256 列时 32KB，整行模式 rankK = 384 时 48KB）。
    TQue<QuePosition::VECIN, IN_QUEUE_DEPTH> vecInQueue_;
    TBuf<QuePosition::VECCALC> gateUbBuf_;      // bf16 系数双缓冲：2 × [64 行, 32B 对齐]（每行 headsInBlock 个有效）
    TBuf<QuePosition::VECCALC> gateF32Buf_;     // fp32 [16][16]（每批的 Cast 输出，每行恰好 2 个 32B 块）
    TBuf<QuePosition::VECCALC> gateF32cBuf_;    // fp32 [16][8]（块压缩 Copy 输出，每行 1 个块）
    TBuf<QuePosition::VECCALC> gateBlkBuf_;     // Brcb 输出 [16, 64] fp32
    TBuf<QuePosition::VECCALC> gateExpBuf_;     // 展开后的 fp32 gate [16, colSplit_]（仅通用路径分配和使用）
    TBuf<QuePosition::VECCALC> fp32Buf_;        // fp32 数据 [16, colSplit_]
    TPipe *tPipe_;

    //定义切块变量
    uint32_t tileMSplitCnt_ = 0;
    uint32_t innerAxisSplitCnt_ = 0;
    uint32_t unitsPerRank_ = 0;   // 每个源 rank 的块数 = tileMSplitCnt_ * innerAxisSplitCnt_
    uint32_t totalUnits_ = 0;     // 整个任务的块数 = rankCnt * unitsPerRank_
    uint32_t tailSplitTileM_ = 0;
    uint32_t tailSplitInnerAxis_ = 0;
    uint32_t coreNum_ = 0;        // 参与的向量核数（全部）

    // 列方向的切分长度（元素数）：整行模式下是 rankK（一个块 = 完整的 64 行），否则是 MAIN_INNER_AXIS_SPLIT_SIZE
    uint32_t colSplit_ = MAIN_INNER_AXIS_SPLIT_SIZE;

    // 本次 Process 处理的 tile 在全局 token 维上的起始行号（gate 的行下标）
    uint64_t tileRowBase_ = 0;
    // headDim == 128 时走快速路径：不展开 gate，用带块步长的 Mul 让指令自己重复读取同一个系数块
    bool fastPath_ = false;

//内部函数定义
    __aicore__ inline void getSplitCnt() {
        tileMSplitCnt_ = Ceil(context_.transM, MAIN_TILEM_SPLIT_SIZE);   //可优化为移位操作
        innerAxisSplitCnt_ = Ceil(context_.innerAxis, colSplit_);
        unitsPerRank_ = tileMSplitCnt_ * innerAxisSplitCnt_;
        totalUnits_ = static_cast<uint32_t>(context_.rankCnt) * unitsPerRank_;

        tailSplitTileM_ = context_.transM - (tileMSplitCnt_ - 1) * MAIN_TILEM_SPLIT_SIZE;
        tailSplitInnerAxis_ = context_.innerAxis - (innerAxisSplitCnt_ - 1) * colSplit_;
    }

    // 本核第 seq 个块对应的全局块号：各核按核号交错领取（核 c 依次处理第 c、c + coreNum_、c + 2 * coreNum_ … 个块），
    // 所以块数不是核数的整数倍时各核最多相差一块；块数少于核数时，后面的核没有活干。
    // 块的编号顺序是 [源 rank][行块][列块]，一个核相邻两个块在同一个源 rank 的分片里隔着 coreNum_ 个行块。
    __aicore__ inline uint64_t UnitIndexOf(uint64_t seq) const {
        return GetBlockIdx() + seq * static_cast<uint64_t>(coreNum_);
    }

    __aicore__ inline uint64_t MyBlockCount() const {
        const uint64_t rest = static_cast<uint64_t>(totalUnits_) > GetBlockIdx()
                                  ? static_cast<uint64_t>(totalUnits_) - GetBlockIdx()
                                  : 0ULL;
        return (rest + coreNum_ - 1) / (coreNum_ > 0 ? coreNum_ : 1);
    }

    __aicore__ inline void UnitOf(uint64_t unit, uint64_t& rankIdx, uint64_t& curTileMCntIdx,
                                  uint64_t& curInnerAxisCntIdx) const {
        rankIdx = unit / unitsPerRank_;
        const uint64_t rest = unit % unitsPerRank_;
        curInnerAxisCntIdx = rest / tileMSplitCnt_;
        curTileMCntIdx = rest % tileMSplitCnt_;
    }

    // 全局块号为 unit 的块在转置输出 A 里的首元素偏移：[源 rank][行块][列块] -> A[行][rankIdx * rankK + 列]
    __aicore__ inline uint64_t DstOffsetOf(uint64_t unit) const {
        uint64_t rankIdx, tileM, col;
        UnitOf(unit, rankIdx, tileM, col);
        return rankIdx * context_.nextDstBlockOffset + tileM * MAIN_TILEM_SPLIT_SIZE * context_.innerOffsetOut +
               col * colSplit_;
    }

    __aicore__ inline void CopyInToUB(const uint64_t & srcGmOffset, const uint64_t & curTileMCntIdx,
                            const uint64_t & curInnerAxisCntIdx, const uint64_t & rankIdx) {
        LocalTensor<transposeDataType> vecInBuf = vecInQueue_.template AllocTensor<transposeDataType>();

        DataCopyExtParams loadGm2UbParams;
        uint32_t blockCount = (curTileMCntIdx == (tileMSplitCnt_ - 1)) ? (tailSplitTileM_) :
                                            (MAIN_TILEM_SPLIT_SIZE);  //根据tileM方向是否是尾块确定blockCount的大小
        loadGm2UbParams.blockCount = static_cast<uint16_t>(blockCount);
        uint64_t blockLen = (curInnerAxisCntIdx == (innerAxisSplitCnt_ - 1)) ? (tailSplitInnerAxis_) :
                                        (colSplit_);  //根据innerAxis方向是否是尾块确定blockLen的大小
        loadGm2UbParams.blockLen = static_cast<uint32_t>(blockLen * sizeof(transposeDataType));
        loadGm2UbParams.srcStride = static_cast<int64_t>(context_.innerOffsetIn * sizeof(transposeDataType) -
                                                    loadGm2UbParams.blockLen);
        loadGm2UbParams.dstStride = static_cast<int64_t>(0);

        // pad 值必须是可寻址的左值：-Werror=-Wnull-dereference 不允许 *reinterpret_cast<T*>(0) 这种写法
        transposeDataType padValue = static_cast<transposeDataType>(0);
        DataCopyPadExtParams<transposeDataType> padExtParams{true, 0, 0, padValue};

        // 窗口直读路径：本 rank 发给自己的分片不在窗口里，直接从 x1 读（分片内的布局与窗口分片相同）
        if (context_.selfSrcAddr != nullptr && static_cast<int64_t>(rankIdx) == static_cast<int64_t>(context_.selfRank)) {
            DataCopyPad<transposeDataType>(vecInBuf, selfGm_[srcGmOffset - rankIdx * context_.nextSrcBlockOffset],
                                           loadGm2UbParams, padExtParams);
        } else {
            DataCopyPad<transposeDataType>(vecInBuf, tranposeGm_[srcGmOffset], loadGm2UbParams,
                                                            padExtParams);
        }
        vecInQueue_.EnQue(vecInBuf);
    }

    __aicore__ inline void CopyOutToGm(const LocalTensor<transposeDataType> & vecOutBuf, const uint64_t & dstGmOffset, const uint64_t & curTileMCntIdx,
                            const uint64_t & curInnerAxisCntIdx) {
        DataCopyExtParams loadUb2GmParams;
        uint32_t blockCount = (curTileMCntIdx == (tileMSplitCnt_ - 1)) ? (tailSplitTileM_) :
                                            (MAIN_TILEM_SPLIT_SIZE);  //根据tileM方向是否是尾块确定blockCount的大小
        loadUb2GmParams.blockCount = static_cast<uint16_t>(blockCount);
        uint64_t blockLen = (curInnerAxisCntIdx == (innerAxisSplitCnt_ - 1)) ? (tailSplitInnerAxis_) :
                                        (colSplit_);  //根据innerAxis方向是否是尾块确定blockLen的大小
        loadUb2GmParams.blockLen = static_cast<uint32_t>(blockLen * sizeof(transposeDataType));
        loadUb2GmParams.srcStride = 0;
        loadUb2GmParams.dstStride = static_cast<int64_t>(context_.innerOffsetOut * sizeof(transposeDataType) - loadUb2GmParams.blockLen);

        DataCopyPad<transposeDataType>(ubOutGm_[dstGmOffset], vecOutBuf, loadUb2GmParams);
        // vecOutBuf 由调用方（VecTransposeProcess）DeQue，这里不释放，由调用方在 CopyOut 后 FreeTensor
    }

    // 快速路径（headDim == 128）：gate 不做 Copy 展开，对每个 (行, head, 64 元素段) 用一条单 repeat 的 Mul。
    // gateBlk 中第 r 行第 h 个 head 的系数已经被 Brcb 铺满 1 个 32B block（8 个相同的 fp32）。
    // 一条 Mul：mask = 64（2 个数据 block = 64 个 fp32），repeat = 1。
    //   dst / src0（数据）：块步长 1；
    //   src1（gate）：块步长 0 —— 同一个 repeat 内的 2 个源 block 读同一个系数 block。
    //
    // 为什么不用 repeat = 2 + src1RepStride = 0（一条指令处理整个 head）：设备实测（A3，2 rank）表明，
    // 块步长为 0 时只有第 1 个 repeat 的结果是正确的；第 2 个 repeat 读到的 src1 既不是该系数块、也不是
    // Brcb 的补零块，而是不可预测的内容（每个 head 的前 64 列正确、后 64 列全错，且没有任何元素乘到 0）。
    // 即“块步长 0”与“重复步长 0”不能叠加使用。v1 的通用路径之所以可靠，是因为它每个 repeat 只读 1 个
    // 源 block（mask = 8），块步长不参与地址计算。这里同样让每条指令只做 1 个 repeat，不依赖重复步长 0。
    __aicore__ inline void ApplyGateFast(LocalTensor<float> & dataF32, const LocalTensor<float> & gateBlk,
                            const uint32_t & rows, const uint32_t & blockLen) {
        const uint32_t headsInBlock = blockLen / FAST_HEAD_DIM;
        const uint64_t mask = FP32_PER_BLOCK * FP32_PER_BLOCK;   // 64 个 fp32 = 2 个 block
        // BinaryRepeatParams{dstBlkStride, src0BlkStride, src1BlkStride, dstRepStride, src0RepStride, src1RepStride}
        const BinaryRepeatParams params{1, 1, 0, 2, 2, 0};
        for (uint32_t r = 0; r < rows; r++) {
            for (uint32_t h = 0; h < headsInBlock; h++) {
                for (uint32_t seg = 0; seg < FAST_MUL_REPEATS; seg++) {
                    const uint32_t off = r * blockLen + h * FAST_HEAD_DIM + seg * mask;
                    Mul(dataF32[off], dataF32[off],
                        gateBlk[r * FP32_PER_BLOCK * FP32_PER_BLOCK + h * FP32_PER_BLOCK],
                        mask, static_cast<uint8_t>(1), params);
                }
            }
        }
    }

    // 本块的 gate 系数在 GM 上的起点：行 = 本 tile 全局起始行 + 块内行偏移，列 = rankIdx*headsPerRank + 列块内 head 偏移
    __aicore__ inline uint64_t GateGmBaseOf(const uint64_t & curTileMCntIdx, const uint64_t & curInnerAxisCntIdx,
                            const uint64_t & rankIdx) const {
        const uint32_t headStart = static_cast<uint32_t>(curInnerAxisCntIdx * colSplit_ / context_.headDim);
        const uint64_t gateRowStride = static_cast<uint64_t>(context_.rankCnt) * context_.headsPerRank;
        return (tileRowBase_ + curTileMCntIdx * MAIN_TILEM_SPLIT_SIZE) * gateRowStride +
               rankIdx * context_.headsPerRank + headStart;
    }

    // 发射一个块的 gate 系数搬运（只发 MTE2、不等待），写入 gateUb 双缓冲的 (seq & 1) 槽，
    // 并在 MTE2 管线内紧跟搬运置一个 MTE2_V 标记（两个 ID 按 seq 奇偶交替，见文件头）。
    // 使用点（ApplyGateInUb）在两个迭代之后，等待时搬运必然早已完成。
    __aicore__ inline void IssueGateLoad(const uint64_t & seq, const uint64_t & curTileMCntIdx,
                            const uint64_t & curInnerAxisCntIdx, const uint64_t & rankIdx) {
        const uint32_t blockCount = (curTileMCntIdx == (tileMSplitCnt_ - 1)) ? (tailSplitTileM_) :
                                    (MAIN_TILEM_SPLIT_SIZE);
        const uint32_t blockLen = (curInnerAxisCntIdx == (innerAxisSplitCnt_ - 1)) ? (tailSplitInnerAxis_) :
                                  (colSplit_);
        const uint32_t headsInBlock = blockLen / context_.headDim;
        const uint64_t gateRowStride = static_cast<uint64_t>(context_.rankCnt) * context_.headsPerRank;

        LocalTensor<transposeDataType> gateUb = gateUbBuf_.Get<transposeDataType>();
        DataCopyExtParams gateLoadParams;
        gateLoadParams.blockCount = static_cast<uint16_t>(blockCount);
        gateLoadParams.blockLen = static_cast<uint32_t>(headsInBlock * sizeof(transposeDataType));
        gateLoadParams.srcStride = static_cast<int64_t>((gateRowStride - headsInBlock) * sizeof(transposeDataType));
        gateLoadParams.dstStride = static_cast<int64_t>(0);
        transposeDataType gatePadValue = static_cast<transposeDataType>(0);
        DataCopyPadExtParams<transposeDataType> gatePadParams{true, 0, 0, gatePadValue};
        DataCopyPad<transposeDataType>(gateUb[(seq & 1UL) * GateUbSlotEls()],
                                       gateGm_[GateGmBaseOf(curTileMCntIdx, curInnerAxisCntIdx, rankIdx)],
                                       gateLoadParams, gatePadParams);
        SetFlag<HardEvent::MTE2_V>(GateEvtId(seq));
    }

    // 按批的 gate 预备（每批不超过 ROWS_PER_MUL 行，三条指令；替代 v2 每批的 Duplicate + rows 条小 Cast + Brcb）：
    //   1) 一条 Cast 把本批 [rows, 16] 的 bf16 系数（gateUb 槽里从第 row0 行起，每行 32B 对齐、无效槽位为 0）
    //      转成 fp32，每行 16 个 fp32 恰好 2 个 32B 块，第 r 行的 ≤8 个有效系数落在第 2r 块（其余为 0）；
    //   2) 一条 Copy（mask = 8，rep = rows）把第 2r 块压缩到第 r 块：srcRepStride = 2、dstRepStride = 1
    //      均非零，不涉及设备上实测有问题的零步长；
    //   3) 一条 Brcb（reps = rows）把每行 ≤8 个系数各自广播成 1 个块，得到 gateBlk 布局
    //      （[批内行号][8 blocks]，第 h 块是该行第 h 个系数重复 8 次）。
    // 三个缓冲只按一批（16 行）分配，整行模式下数据块更大时 UB 也放得下。
    __aicore__ inline void PrepareGateBlk(const LocalTensor<transposeDataType> & gateUbSlot, const uint32_t & row0,
                                          const uint32_t & rows) {
        LocalTensor<float> gateF32 = gateF32Buf_.Get<float>();
        LocalTensor<float> gateF32c = gateF32cBuf_.Get<float>();
        LocalTensor<float> gateBlk = gateBlkBuf_.Get<float>();
        const uint32_t gateUbRowEl = 32 / sizeof(transposeDataType);   // gateUb 每行的元素数（32B 对齐）
        Cast(gateF32, gateUbSlot[row0 * gateUbRowEl], RoundMode::CAST_NONE, rows * gateUbRowEl);
        PipeBarrier<PIPE_V>();
        // 第 r 行的系数在 gateF32 的第 2r 块（另一半是该行的补零），压缩到 gateF32c 的第 r 块
        Copy<float, true>(gateF32c[0], gateF32[0], FP32_PER_BLOCK, static_cast<uint8_t>(rows), {1, 1, 1, 2});
        PipeBarrier<PIPE_V>();
        Brcb(gateBlk[0], gateF32c[0], static_cast<uint8_t>(rows), {1, FP32_PER_BLOCK});
        PipeBarrier<PIPE_V>();
    }

    // 对 UB 内 bf16 数据块 [blockCount, blockLen] 逐行乘 gate，结果原位写回。
    // gate 行 = token 下标，列 = rankIdx*headsPerRank + (列块内列号 / headDim)。
    // 要求 blockLen 是 headDim 的整数倍，headDim 是 32B（8 个 fp32）的整数倍，headsInBlock <= 8。
    // seq 仅用于延迟排空路径下的 gate 槽位 / 事件号奇偶；gateGmBase 由调用方按本块行列索引算好传入，
    // 供非预取路径（v2 回退）就地搬运 gate 使用，地址计算与延迟排空路径的 IssueGateLoad 完全一致。
    __aicore__ inline void ApplyGateInUb(LocalTensor<transposeDataType> & vecInBuf, const uint32_t & blockCount,
                            const uint32_t & blockLen, const uint64_t & seq, const uint64_t & gateGmBase) {
        const uint32_t headDim = context_.headDim;
        const uint32_t headsInBlock = blockLen / headDim;

        LocalTensor<transposeDataType> gateUb = gateUbBuf_.Get<transposeDataType>();
#if GATE_DEFER_ACTIVE
        // 预取的 gate 搬运在两个迭代之前已发射（IssueCopyIn 内先数据后 gate），这里只等对应槽的标记。
        // 搬运在 MTE2 队列里位于数据搬运之后、且早于两个迭代的计算，等待几乎必然零成本。
        LocalTensor<transposeDataType> gateUbSlot = gateUb[(seq & 1UL) * GateUbSlotEls()];
        WaitFlag<HardEvent::MTE2_V>(GateEvtId(seq));
        (void)gateGmBase;   // 预取路径的 gate 地址在 IssueGateLoad 内按同一公式计算，此处不再使用
#else
        // v2 行为：计算到点才搬 gate 并立即等待（手工同步用 EVENT_ID7，避开 TQue 的事件号）
        LocalTensor<transposeDataType> gateUbSlot = gateUb[0];
        (void)seq;   // 槽位固定 0、事件号固定，seq 仅在延迟排空路径使用
        const uint64_t gateRowStride = static_cast<uint64_t>(context_.rankCnt) * context_.headsPerRank;
        DataCopyExtParams gateLoadParams;
        gateLoadParams.blockCount = static_cast<uint16_t>(blockCount);
        gateLoadParams.blockLen = static_cast<uint32_t>(headsInBlock * sizeof(transposeDataType));
        gateLoadParams.srcStride = static_cast<int64_t>((gateRowStride - headsInBlock) * sizeof(transposeDataType));
        gateLoadParams.dstStride = static_cast<int64_t>(0);
        transposeDataType gatePadValue = static_cast<transposeDataType>(0);
        DataCopyPadExtParams<transposeDataType> gatePadParams{true, 0, 0, gatePadValue};
        DataCopyPad<transposeDataType>(gateUbSlot, gateGm_[gateGmBase], gateLoadParams, gatePadParams);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
#endif

        LocalTensor<float> gateBlk = gateBlkBuf_.Get<float>();
        LocalTensor<float> dataF32 = fp32Buf_.Get<float>();

        // 快速路径（headDim == 128）不展开 gate：每批 gate 预备 -> Cast(data) -> 逐 head Mul -> Cast 回。
        // gateBlk 中每个 head 的系数已铺满 1 个 block，Mul 用 src1BlkStride = 0 / src1RepStride = 0 重复读它。
        if (fastPath_) {
            for (uint32_t row0 = 0; row0 < blockCount; row0 += ROWS_PER_MUL) {
                const uint32_t rows = (row0 + ROWS_PER_MUL <= blockCount) ? ROWS_PER_MUL : (blockCount - row0);
                // gateBlk 的第 r 行（8 个块）是本批第 r 行各 head 的系数
                PrepareGateBlk(gateUbSlot, row0, rows);
                const uint32_t n = rows * blockLen;
                Cast(dataF32, vecInBuf[row0 * blockLen], RoundMode::CAST_NONE, n);
                PipeBarrier<PIPE_V>();
                ApplyGateFast(dataF32, gateBlk, rows, blockLen);
                PipeBarrier<PIPE_V>();
                Cast(vecInBuf[row0 * blockLen], dataF32, RoundMode::CAST_RINT, n);
                PipeBarrier<PIPE_V>();
            }
            return;
        }

        // 通用路径的展开缓冲：只有这里使用，Init 也只在快速路径未启用时分配它
        //（对未 InitBuffer 的 TBuf 调 Get 是按未注册的 bufferId 查表，设备上是野地址读取）
        LocalTensor<float> gateExp = gateExpBuf_.Get<float>();
        for (uint32_t row0 = 0; row0 < blockCount; row0 += ROWS_PER_MUL) {
            const uint32_t rows = (row0 + ROWS_PER_MUL <= blockCount) ? ROWS_PER_MUL : (blockCount - row0);
            // 本批的 gate 系数预备：gateBlk 的第 r 行（8 个块）是本批第 r 行各 head 的系数
            PrepareGateBlk(gateUbSlot, row0, rows);
            // 每个 (行, head)：把 1 个 block（8 个 fp32，全是该 head 的系数）连续复制 headDim/8 次，
            // 得到 headDim 个连续的相同系数，即 repeat_interleave 展开。
            // mask=8：每个 repeat 只写 1 个 block；srcBlkStride=0 且 srcRepStride=0 使每个 repeat 都读同一个源 block；
            // dstBlkStride=1、dstRepStride=1 使写出的 block 紧密排列。总写入量 = headDim 个 fp32。
            // gateExp 的行距必须是 blockLen（与 dataF32 / vecInBuf 一致），这样 Mul 时才能逐元素对齐；
            // 尾块的 blockLen 小于 colSplit_，缓冲按 colSplit_ 分配，按较小的行距使用是安全的。
            const uint8_t rep = static_cast<uint8_t>(headDim / FP32_PER_BLOCK);
            const uint64_t mask = FP32_PER_BLOCK;
            const uint16_t srcRepStride = 0;
            const uint16_t srcBlkStride = 0;
            const uint16_t dstBlkStride = 1;
            const uint16_t dstRepStride = 1;
            for (uint32_t r = 0; r < rows; r++) {
                for (uint32_t h = 0; h < headsInBlock; h++) {
                    Copy<float, true>(gateExp[r * blockLen + h * headDim],
                        gateBlk[r * FP32_PER_BLOCK * FP32_PER_BLOCK + h * FP32_PER_BLOCK],
                        mask, rep, {dstBlkStride, srcBlkStride, dstRepStride, srcRepStride});
                }
            }
            PipeBarrier<PIPE_V>();
            // 数据 -> fp32，乘 gate，再写回 bf16
            const uint32_t n = rows * blockLen;
            Cast(dataF32, vecInBuf[row0 * blockLen], RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Mul(dataF32, dataF32, gateExp, n);
            PipeBarrier<PIPE_V>();
            Cast(vecInBuf[row0 * blockLen], dataF32, RoundMode::CAST_RINT, n);
            PipeBarrier<PIPE_V>();
        }
    }

    // 计算并发射一个已 DeQue 数据块的搬出：乘 gate -> （V -> MTE3 同步）-> 发射搬出。
    // 数据块被向量指令修改过，搬出（MTE3）必须等向量计算（V）完成；VECIN 队列只提供 MTE2->V（DeQue）
    // 和 V->MTE2（FreeTensor）两种同步，V->MTE3 需要手工设置。
    // 延迟排空（v3）：搬出发射后只在 MTE3 管线内紧跟 CopyOut 留一个排空标记（MTE3_V 置位），
    // 等待与缓冲释放由主循环在下一个块之后完成，MTE3 排空不再出现在关键路径上；
    // v2（非延迟）：本函数内等待排空并立即释放（排空时间暴露在关键路径上）。
    __aicore__ inline void ComputeAndCopyOut(LocalTensor<transposeDataType> & vecInBuf, const uint64_t & dstGmOffset,
                            const uint64_t & curTileMCntIdx, const uint64_t & curInnerAxisCntIdx, const uint64_t & rankIdx,
                            const uint64_t & seq) {
        uint32_t blockCount = (curTileMCntIdx == (tileMSplitCnt_ - 1)) ? (tailSplitTileM_) : (MAIN_TILEM_SPLIT_SIZE);
        uint32_t blockLen = (curInnerAxisCntIdx == (innerAxisSplitCnt_ - 1)) ? (tailSplitInnerAxis_) : (colSplit_);
        const uint64_t gateGmBase = GateGmBaseOf(curTileMCntIdx, curInnerAxisCntIdx, rankIdx);
        ApplyGateInUb(vecInBuf, blockCount, blockLen, seq, gateGmBase);

        // 搬出（MTE3）读的是被向量指令改写过的数据，必须等向量计算（V）完成。VECIN 队列只提供
        // MTE2->V（DeQue）和 V->MTE2（FreeTensor）两种同步，V->MTE3 需要手工设置。
#if GATE_DEFER_ACTIVE
        SetFlag<HardEvent::V_MTE3>(CopyOutEvtId(seq));
        WaitFlag<HardEvent::V_MTE3>(CopyOutEvtId(seq));
#else
        SetFlag<HardEvent::V_MTE3>(EVENT_ID6);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
        (void)seq;   // 事件号固定 6，seq 仅在延迟排空路径使用
#endif
        CopyOutToGm(vecInBuf, dstGmOffset, curTileMCntIdx, curInnerAxisCntIdx);
#if GATE_DEFER_ACTIVE
        // 排空标记进入 MTE3 管线，紧跟本块 CopyOut；主循环在下一个块之后等待它（见 Process）
        SetFlag<HardEvent::MTE3_V>(DrainEvtId(seq));
#else
        // 缓冲要等搬出（MTE3）读完才能被下一次搬入（MTE2）复用。FreeTensor 释放缓冲时打的是 V->MTE2 标记，
        // 该标记在向量流水里按序执行，所以这里先让向量流水等 MTE3 读完：之后 FreeTensor 打的 V->MTE2 标记
        // 一定晚于 MTE3 搬出完成，下一次搬入（MTE2）等这个标记时搬出必然已经结束。
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
        vecInQueue_.FreeTensor(vecInBuf);
#endif
    }

    // 按序列号搬入一个块（只发 MTE2 搬运，不等待），供预取流水使用
    __aicore__ inline void IssueCopyIn(const uint64_t & seq);
};

template <typename transposeDataType>
__aicore__ inline MC2TransposeGateContext* MC2VecTransposeGate<transposeDataType>::GetContextPtr()
{
    return &context_;
}

template <typename transposeDataType>
__aicore__ inline void MC2VecTransposeGate<transposeDataType>::Process(uint32_t taskIndex)
{
    Init(context_.transposeSrcAddr + taskIndex * context_.transposeSrcOffset,
        context_.transposeDstAddr + taskIndex * context_.transposeDstOffset);
    Process();
    Destroy();
}

template <typename transposeDataType>
__aicore__ inline void MC2VecTransposeGate<transposeDataType>::Init(GM_ADDR transposeSrcAddr, GM_ADDR transposeDstAddr)
{
    tPipe_->Reset();
    coreNum_ = GetBlockNum() * AIV_TO_AIC_RATIO;   //CV(1:2) 向量核数

    tranposeGm_.SetGlobalBuffer((__gm__ transposeDataType *)transposeSrcAddr);
    if (context_.selfSrcAddr != nullptr) {
        selfGm_.SetGlobalBuffer((__gm__ transposeDataType *)context_.selfSrcAddr);
    }
    ubOutGm_.SetGlobalBuffer((__gm__ transposeDataType *)transposeDstAddr);
    gateGm_.SetGlobalBuffer((__gm__ transposeDataType *)context_.gateAddr);
    // 接收缓冲按 [源 rank][全局行][rankK] 排列；本 tile 起点相对接收缓冲首地址的偏移除以每行字节数，
    // 即为本 tile 的全局起始行号（主块阶段为 taskIndex*tileM，尾块阶段为 tileCnt*tileM + taskIndex*tailM）。
    // AlltoallGateMatmulKernelBase 在进入尾块前会把 transposeSrcAddr 平移到尾块起点，因此这里无需区分主块/尾块。
    tileRowBase_ = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(transposeSrcAddr) -
        reinterpret_cast<uintptr_t>(context_.commAddr)) / (context_.innerOffsetIn * sizeof(transposeDataType));

    // headDim == 128（joyo v2）时启用快速路径。要求：256 能被 headDim 整除（列块与 head 对齐）、
    // 一个列块内的 head 数不超过 Brcb 的 8 个 block、headDim 是 64 的整数倍（一条 Mul 的 repeat 边界）。
    fastPath_ = (GATE_OPT_FAST_MUL != 0) && (context_.headDim == FAST_HEAD_DIM) &&
                (MAIN_INNER_AXIS_SPLIT_SIZE % context_.headDim == 0) &&
                (MAIN_INNER_AXIS_SPLIT_SIZE / context_.headDim <= FP32_PER_BLOCK) && (context_.headDim % 64 == 0);

    // 整行模式（见文件头）：rankK 是 headDim 的整数倍、块内的 head 数不超过 Brcb 的 8 个 block、
    // 一个块（64 行 × rankK）不超过 ROW_NATURAL_MAX_BYTES 时，列方向不再切开。
    const uint64_t rowBlockBytes =
        static_cast<uint64_t>(MAIN_TILEM_SPLIT_SIZE) * context_.innerAxis * sizeof(transposeDataType);
    const bool rowNatural = fastPath_ && (context_.innerAxis % context_.headDim == 0) &&
                            (context_.innerAxis / context_.headDim <= FP32_PER_BLOCK) &&
                            (rowBlockBytes <= ROW_NATURAL_MAX_BYTES);
    colSplit_ = rowNatural ? static_cast<uint32_t>(context_.innerAxis) : MAIN_INNER_AXIS_SPLIT_SIZE;
    getSplitCnt();

    // 数据块 [64, colSplit_] bf16（256 列时 32KB，整行模式 rankK = 384 时 48KB）。队列深度见 IN_QUEUE_DEPTH：
    // 延迟排空为 3（计算 1 块 + 搬入在途 2 块，缓冲在途占用恰好 3 块），否则为 v2 的 2（双缓冲）。
    tPipe_->InitBuffer(vecInQueue_, IN_QUEUE_DEPTH, Align32(MAIN_TILEM_SPLIT_SIZE * colSplit_ * sizeof(transposeDataType)));
    {
        // gate 系数双缓冲（预取路径按 seq 奇偶交替使用；每槽 64 行 × 32B）
        tPipe_->InitBuffer(gateUbBuf_, Align32(MAIN_TILEM_SPLIT_SIZE * 32) * 2);
        // 每批 gate 预备的三个缓冲（一批不超过 ROWS_PER_MUL 行）：Cast 输出 [16][16] fp32、块压缩 Copy 输出 [16][8]、
        // Brcb 输出 [16][64]
        tPipe_->InitBuffer(gateF32Buf_, Align32(ROWS_PER_MUL * (32 / sizeof(transposeDataType)) * sizeof(float)));
        tPipe_->InitBuffer(gateF32cBuf_, Align32(ROWS_PER_MUL * FP32_PER_BLOCK * sizeof(float)));
        tPipe_->InitBuffer(gateBlkBuf_, Align32(ROWS_PER_MUL * FP32_PER_BLOCK * FP32_PER_BLOCK * sizeof(float)));
        // 展开缓冲只有通用路径使用，快速路径不分配；ApplyGateInUb 里的 Get 走同一个条件（对未 InitBuffer 的
        // TBuf 调 Get 会按未注册的 bufferId 查表，设备上是野地址读取，实测 aicore 异常）
        if (!fastPath_) {
            tPipe_->InitBuffer(gateExpBuf_, Align32(ROWS_PER_MUL * colSplit_ * sizeof(float)));
        }
        tPipe_->InitBuffer(fp32Buf_, Align32(ROWS_PER_MUL * colSplit_ * sizeof(float)));
    }
}

template <typename transposeDataType>
__aicore__ inline void MC2VecTransposeGate<transposeDataType>::Process()
{
    // 本核的块按核号交错领取（见 UnitIndexOf），共 myBlocks 个：块在全部向量核之间均匀分配，各核最多相差一块。
    // 预取流水：循环开始前搬入第 0、1 块；每次迭代先发出第 i+1 块的数据搬入（MTE2），再计算并搬出
    // 第 i 块。这样第 i 块的向量计算与第 i+1 块的搬入在时间上重叠，而不是“搬入 -> 等待 -> 计算 -> 等待”。
    // gate 系数缓冲（gateUb / gateF32 / gateBlk / gateExp）是单份的，所以 gate 只在轮到某个块计算时才搬入
    // （ApplyGateInUb 开头），此时上一个块的向量计算已经全部完成；预取只搬“数据”，不会碰 gate 缓冲。
    const uint64_t totalBlocks = MyBlockCount();
#if GATE_DEFER_ACTIVE
    // v3 流水（深度 3 + 迭代末尾发射 + 延迟一块排空）：
    //   iter(seq): DeQue(seq)（等 MTE2(seq)，两个迭代前发射）-> 向量计算 + 发射 CopyOut(seq) 与排空标记(seq)
    //              -> 等排空标记(seq-1)（MTE3(seq-1) 在 iter(seq) 的计算期间排空，此等待近乎零成本）
    //              -> FreeTensor(seq-1) -> 发射 CopyIn(seq+2)（Alloc 恰好复用刚释放的缓冲）。
    //   缓冲在途占用：搬入中 seq+1 / seq+2 + 计算中 seq，恰好 3 块；MTE2 预取距离与 v2 相同
    //   （MTE2(seq+2) 与 iter(seq+1) 的计算重叠），MTE3 排空不再出现在关键路径上。
    if (totalBlocks > 0) {
        IssueCopyIn(0);
    }
    if (totalBlocks > 1) {
        IssueCopyIn(1);
    }
    // 持有“已发射搬出、尚未排空释放”的块（延迟排空路径下 FreeTensor 由主循环在下一迭代完成）
    LocalTensor<transposeDataType> holdBuf[IN_QUEUE_DEPTH];
    for (uint64_t seq = 0; seq < totalBlocks; seq++) {
        const uint64_t unit = UnitIndexOf(seq);
        uint64_t rankIdx, curTileMCntIdx, curInnerAxisCntIdx;
        UnitOf(unit, rankIdx, curTileMCntIdx, curInnerAxisCntIdx);
        uint64_t dstGmOffsetFinal = DstOffsetOf(unit);
        LocalTensor<transposeDataType> vecInBuf = vecInQueue_.template DeQue<transposeDataType>();
        ComputeAndCopyOut(vecInBuf, dstGmOffsetFinal, curTileMCntIdx, curInnerAxisCntIdx, rankIdx, seq);
        if (seq > 0) {
            // 等 seq-1 的排空标记并释放其缓冲：MTE3(seq-1) 在 iter(seq) 开始于其上一次发射，
            // 已有整整一个迭代的向量计算时间完成，此等待近乎零成本
            WaitFlag<HardEvent::MTE3_V>(DrainEvtId(seq - 1));
            vecInQueue_.FreeTensor(holdBuf[(seq - 1) % IN_QUEUE_DEPTH]);
        }
        holdBuf[seq % IN_QUEUE_DEPTH] = vecInBuf;
        if (seq + 2 < totalBlocks) {
            IssueCopyIn(seq + 2);
        }
    }
    // 收尾：最后一块也要等排空并释放，Destroy 的 FreeAllEvent 才能干净退出
    if (totalBlocks > 0) {
        WaitFlag<HardEvent::MTE3_V>(DrainEvtId(totalBlocks - 1));
        vecInQueue_.FreeTensor(holdBuf[(totalBlocks - 1) % IN_QUEUE_DEPTH]);
    }
#elif GATE_OPT_DBUFFER
    // v2 预取流水（方向 2）：循环开始前搬入第 0 块；每次迭代先发出第 i+1 块的搬入（MTE2），再计算并搬出第 i 块
    if (totalBlocks > 0) {
        IssueCopyIn(0);
    }
    for (uint64_t seq = 0; seq < totalBlocks; seq++) {
        const uint64_t next = seq + 1;
        if (next < totalBlocks) {
            IssueCopyIn(next);
        }
        const uint64_t unit = UnitIndexOf(seq);
        uint64_t rankIdx, curTileMCntIdx, curInnerAxisCntIdx;
        UnitOf(unit, rankIdx, curTileMCntIdx, curInnerAxisCntIdx);
        uint64_t dstGmOffsetFinal = DstOffsetOf(unit);
        LocalTensor<transposeDataType> vecInBuf = vecInQueue_.template DeQue<transposeDataType>();
        ComputeAndCopyOut(vecInBuf, dstGmOffsetFinal, curTileMCntIdx, curInnerAxisCntIdx, rankIdx, seq);
    }
#else
    // 不预取：本块搬入后才计算（搬入与计算串行，用于分离实验）
    for (uint64_t seq = 0; seq < totalBlocks; seq++) {
        IssueCopyIn(seq);
        const uint64_t unit = UnitIndexOf(seq);
        uint64_t rankIdx, curTileMCntIdx, curInnerAxisCntIdx;
        UnitOf(unit, rankIdx, curTileMCntIdx, curInnerAxisCntIdx);
        uint64_t dstGmOffsetFinal = DstOffsetOf(unit);
        LocalTensor<transposeDataType> vecInBuf = vecInQueue_.template DeQue<transposeDataType>();
        ComputeAndCopyOut(vecInBuf, dstGmOffsetFinal, curTileMCntIdx, curInnerAxisCntIdx, rankIdx, seq);
    }
#endif
}

// 按序列号搬入一个块（只发 MTE2，不等待）
template <typename transposeDataType>
__aicore__ inline void MC2VecTransposeGate<transposeDataType>::IssueCopyIn(const uint64_t & seq)
{
    const uint64_t unit = UnitIndexOf(seq);
    uint64_t rankIdx, curTileMCntIdx, curInnerAxisCntIdx;
    UnitOf(unit, rankIdx, curTileMCntIdx, curInnerAxisCntIdx);
    uint64_t srcGmOffsetFinal = rankIdx * context_.nextSrcBlockOffset +
        (curTileMCntIdx * MAIN_TILEM_SPLIT_SIZE * context_.innerOffsetIn +
         curInnerAxisCntIdx * colSplit_);
    CopyInToUB(srcGmOffsetFinal, curTileMCntIdx, curInnerAxisCntIdx, rankIdx);
#if GATE_DEFER_ACTIVE
    // gate 系数预取在数据搬运之后发射。写入的槽 (seq & 1) 正被本块的向量计算读取（同奇偶），
    // 必须等 V 管线排空到此处（即本块 gate 读完毕）才能覆盖：SetFlag/WaitFlag<V_MTE2> 构成
    // “V 已读完 -> MTE2 才能写”的保护（Wait 挂在 MTE2 管线上，数据搬运已在它之前入队，不受影响）。
    // 该保护的置位语义单调（任何晚于本次 Set 的置位都意味着本块已读完），单个 ID 即可。
    SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
    IssueGateLoad(seq, curTileMCntIdx, curInnerAxisCntIdx, rankIdx);
#endif
}

template <typename transposeDataType>
__aicore__ inline void MC2VecTransposeGate<transposeDataType>::Destroy()
{
    vecInQueue_.FreeAllEvent();
}
} // namespace MC2KernelTemplate

#endif
