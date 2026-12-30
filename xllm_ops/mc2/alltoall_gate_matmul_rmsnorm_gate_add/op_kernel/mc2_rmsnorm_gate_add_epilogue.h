/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 *
 * This program is free software, you can use, redistribute, and/or modify it under the terms of the
 * CANN Open Software License Agreement Version 2.0 ("License"). You should have received a copy of the
 * License with this software repository. If not, see the LICENSE file in the root of this software repository.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR
 * PURPOSE. See the License for the specific language governing permissions and limitations under the
 * License.
 */

/*!
 * \file mc2_rmsnorm_gate_add_epilogue.h
 * \brief xllm-ops 扩展：AlltoallGateMatmulRmsnormGateAdd 的归一化收尾阶段（全部向量核执行）。
 *
 * 语义与模型里紧跟在注意力输出投影之后的 Triton 内核相同（torch_npu_ops/triton_src/fused_rmsnorm.py：
 * _indexed_rmsnorm_gate_add_d6144 的 gate + add 部分，以及 _indexed_rmsnorm_gate_add_rmsnorm_modulate_d6144
 * 的第二个 RMSNorm 与调制）。y 是本算子矩阵乘的输出，中间量按原实现的顺序逐项舍入，T 为 x1 的数据类型：
 *
 *   inv      = rsqrt(sum(y * y) / N + eps)                          （fp32 求和）
 *   norm     = (y * inv * norm_weight).to(T).to(fp32)
 *   h        = (residual + (norm * gate_table[ids]).to(T).to(fp32)).to(T).to(fp32)
 *   inv2     = rsqrt(sum(h * h) / N + eps)
 *   ffn_in   = ((h * inv2 * next_weight).to(T).to(fp32) * (1 + scale[ids]).to(T).to(fp32)).to(T).to(fp32)
 *              + shift[ids]，再 .to(T)
 *
 * .to(T) 是就近舍入（CAST_RINT）。与原实现的差别只在 fp32 求和的结合顺序（这里每个 64 元素块由
 * WholeReduceSum 求出部分和，块之间、列块之间再两两相加）和 inv 的算法（1 / sqrt），只影响 inv 的最后几位。
 * N 必须是 64 的倍数（算术指令一律用 mask + repeat 形式）。
 *
 * 切分：一个任务的输出块是 [tileM, N]，按向量核数（cube 核数 × 2）把行连续分段，每个核处理自己的一段；
 * 每次取 ROWS 行，整行留在 UB 里，按 COLS 列分三遍（先求 inv，再算 h，最后算 ffn_in）。
 *
 * 搬入与计算重叠：每个列块要读的全局数据（y、residual、gate / scale / shift 表行）一次全部发出，不等上一次
 * 搬入回来；处理第 c 块时就把第 c+1 块的搬入发到另一套缓冲里。两套缓冲按列块奇偶交替，各自用一对
 * MTE2→V、V→MTE2 事件标志。整批的 h（舍入后）留在 UB 里，第三遍不再读全局内存。Cast 沿用转置阶段里
 * 已验证的按个数形式。
 *
 * 缓冲区：通信、转置与本阶段共用一个 TPipe，前两个阶段每处理一个任务都会 Reset 它并重新申请，所以本阶段
 * 也在每次 Process 时重新申请、重新搬入两份权重，结束时再 Reset 一次，把 UB 归还给下一个任务的通信阶段。
 */

#ifndef MC2_RMSNORM_GATE_ADD_EPILOGUE_H
#define MC2_RMSNORM_GATE_ADD_EPILOGUE_H

#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

namespace MC2KernelTemplate {
using namespace AscendC;

struct Mc2NormEpilogueContext {
    GM_ADDR yAddr;           // matmul 输出 [rows, N]，本阶段的输入
    GM_ADDR residualAddr;    // [rows, N]
    GM_ADDR normWeightAddr;  // [N]
    GM_ADDR gateTableAddr;   // [tableRows, N]，行下标来自 ids
    GM_ADDR nextWeightAddr;  // [N]
    GM_ADDR scaleAddr;       // [tableRows, N]
    GM_ADDR shiftAddr;       // [tableRows, N]
    GM_ADDR idsAddr;         // [rows] int64
    GM_ADDR hAddr;           // 输出 [rows, N]
    GM_ADDR ffnInAddr;       // 输出 [rows, N]
    uint32_t rows;           // rows = ceil(x1 的 M / rankDim)
    uint32_t n;              // N = x2 的 N
    uint32_t tableRows;      // gate_table / scale / shift 的行数
    float epsilon;
    bool noCacheStreams = false; // 调试：残差、三张表和 h / ffn_in 的访问加"不进 L2 缓存"提示（只读或只写一次的数据）
};

template <typename T>
class Mc2RmsnormGateAddEpilogue {
public:
    static constexpr uint32_t ROWS = 4;        // 一批的行数；整批的 h（舍入后）留在 UB 里，供第三遍使用
    static constexpr uint32_t COLS = 1024;     // 一个列块的列数
    static constexpr uint32_t MAX_N = 8192;    // N 的上限
    static constexpr uint32_t FP32_PER_BLOCK = 8;     // 32B / sizeof(float)
    static constexpr uint32_t ELEMS_PER_REPEAT = 64;  // fp32 一个 repeat 的元素数
    static constexpr uint32_t H_ALL_BYTES = 48 * 1024; // 留在 UB 里的整批 h 的上限
    static constexpr uint32_t NBUF = 6;        // 搬入缓冲的块数：第一遍用 2 块交替，第二遍用 [3s, 3s+2]，第三遍用 [2s, 2s+1]

    __aicore__ inline explicit Mc2RmsnormGateAddEpilogue(TPipe* tPipe) : tPipe_(tPipe) {}

    __aicore__ inline Mc2NormEpilogueContext* GetContextPtr()
    {
        return &context_;
    }

    // 处理全局行区间 [rowBase, rowBase + rowCount) 中属于本核的那一段连续行。
    __aicore__ inline void Process(uint32_t rowBase, uint32_t rowCount)
    {
        Init();
        const uint32_t blocks = GetBlockNum() * 2; // MIX_AIC_1_2：向量核数是 cube 核数的两倍
        const uint32_t per = (rowCount + blocks - 1) / blocks;
        uint64_t begin = static_cast<uint64_t>(rowBase) + static_cast<uint64_t>(per) * GetBlockIdx();
        uint64_t end = begin + per;
        const uint64_t limit = static_cast<uint64_t>(rowBase) + rowCount;
        if (end > limit) {
            end = limit;
        }
        for (uint64_t r = begin; r < end; r += rowsPerBatch_) {
            const uint32_t cnt = (end - r < rowsPerBatch_) ? static_cast<uint32_t>(end - r) : rowsPerBatch_;
            ProcessBatch(static_cast<uint32_t>(r), cnt);
        }
        // 返回前等所有搬出完成：下一个任务的转置阶段会 Reset 掉这里的 UB
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        // 把 UB 归还给通信阶段（它在下一个任务开始时重新申请搬运缓冲）
        tPipe_->Reset();
    }

protected:
    // 申请 UB 并搬入对所有行相同的两份权重（保持 T 类型，每个列块用到时再转成 fp32）
    __aicore__ inline void Init()
    {
        // 转置阶段在本核上发出的指令全部结束之后再复用它的 UB
        PipeBarrier<PIPE_ALL>();
        tPipe_->Reset();
        const uint32_t n = context_.n;
        // 整批的 h 留在 UB 里，占用 rows * N * 2B；N 较大时减少一批的行数，总占用不超过约 180 KB
        rowsPerBatch_ = ROWS;
        while (rowsPerBatch_ > 1 && rowsPerBatch_ * n * sizeof(T) > H_ALL_BYTES) {
            rowsPerBatch_ /= 2;
        }
        for (uint32_t k = 0; k < NBUF; ++k) {
            tPipe_->InitBuffer(b_[k], ROWS * COLS * sizeof(T));
        }
        tPipe_->InitBuffer(wT_, n * sizeof(T));
        tPipe_->InitBuffer(nextT_, n * sizeof(T));
        tPipe_->InitBuffer(wC_, COLS * sizeof(float));
        tPipe_->InitBuffer(nextWC_, COLS * sizeof(float));
        tPipe_->InitBuffer(hAll_, rowsPerBatch_ * n * sizeof(T));
        tPipe_->InitBuffer(yF_, ROWS * COLS * sizeof(float));
        tPipe_->InitBuffer(tF_, ROWS * COLS * sizeof(float));
        tPipe_->InitBuffer(uF_, ROWS * COLS * sizeof(float));
        tPipe_->InitBuffer(outB_, ROWS * COLS * sizeof(T));
        // 每行一个 32B 槽：各列块的部分和、整行的和与 inv 都放在槽的第 0 个元素里
        tPipe_->InitBuffer(accB_, ROWS * FP32_PER_BLOCK * sizeof(float));
        tPipe_->InitBuffer(sumB_, ROWS * FP32_PER_BLOCK * sizeof(float));
        tPipe_->InitBuffer(onesBuf_, FP32_PER_BLOCK * sizeof(float));

        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(context_.yAddr));
        resGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(context_.residualAddr));
        wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(context_.normWeightAddr));
        gtGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(context_.gateTableAddr));
        nwGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(context_.nextWeightAddr));
        scGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(context_.scaleAddr));
        shGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(context_.shiftAddr));
        hGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(context_.hAddr));
        fGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(context_.ffnInAddr));
        if (context_.noCacheStreams) {
            // 这些数据在本算子里只读或只写一次，不让它们占用 L2（与 GlobalTensor::SetL2CacheHint 相同）
            resGm_.template SetL2CacheHint<CacheRwMode::RW>(CacheMode::CACHE_MODE_DISABLE);
            gtGm_.template SetL2CacheHint<CacheRwMode::RW>(CacheMode::CACHE_MODE_DISABLE);
            scGm_.template SetL2CacheHint<CacheRwMode::RW>(CacheMode::CACHE_MODE_DISABLE);
            shGm_.template SetL2CacheHint<CacheRwMode::RW>(CacheMode::CACHE_MODE_DISABLE);
            hGm_.template SetL2CacheHint<CacheRwMode::RW>(CacheMode::CACHE_MODE_DISABLE);
            fGm_.template SetL2CacheHint<CacheRwMode::RW>(CacheMode::CACHE_MODE_DISABLE);
        }

        // 两份权重一次发出，一次等待
        CopyIn(wT_.template Get<T>()[0], wGm_, 0, n);
        CopyIn(nextT_.template Get<T>()[0], nwGm_, 0, n);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Duplicate(onesBuf_.template Get<float>(), 1.0f, FP32_PER_BLOCK);
        PipeBarrier<PIPE_V>();
    }

    // ---- 搬运 ----
    // 搬入从同一列窗口起、在 GM 里逐行连续的 cnt 行（多块拷贝，一行一块）
    __aicore__ inline void CopyRows(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint64_t srcOffset,
                                    uint32_t cnt, uint32_t n, uint32_t cols)
    {
        DataCopyParams params;
        params.blockCount = static_cast<uint16_t>(cnt);
        params.blockLen = static_cast<uint16_t>(cols * sizeof(T) / 32); // 32B 为单位
        params.srcStride = static_cast<uint16_t>((n - cols) * sizeof(T) / 32);
        params.dstStride = 0;
        DataCopy(dst, src[srcOffset], params);
    }

    __aicore__ inline void CopyIn(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint64_t srcOffset,
                                  uint32_t cols)
    {
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = cols * sizeof(T);
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopyPadExtParams<T> ext{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(dst, src[srcOffset], params, ext);
    }

    // 向量结果写完后搬出到逐行连续的 cnt 行（多块拷贝，一行一块），并等搬出读完源缓冲。
    // 源块之间相隔 srcStrideCols 列（UB 里整行存放时为 n - cols，按列块连续存放时为 0）
    __aicore__ inline void StoreRows(GlobalTensor<T>& dst, uint64_t dstOffset, const LocalTensor<T>& src,
                                     uint32_t cnt, uint32_t n, uint32_t cols, uint32_t srcStrideCols)
    {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyParams params;
        params.blockCount = static_cast<uint16_t>(cnt);
        params.blockLen = static_cast<uint16_t>(cols * sizeof(T) / 32);
        params.srcStride = static_cast<uint16_t>(srcStrideCols * sizeof(T) / 32);
        params.dstStride = static_cast<uint16_t>((n - cols) * sizeof(T) / 32);
        DataCopy(dst[dstOffset], src, params);
    }

    // 第 set 套缓冲：搬入完成 / 向量流水读完
    __aicore__ inline void SetCopyInDone(uint32_t set)
    {
        if (set == 0) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
    }

    __aicore__ inline void WaitCopyIn(uint32_t set)
    {
        if (set == 0) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
    }

    // 向量流水读完第 set 套缓冲之后，才允许 MTE2 覆盖它们
    __aicore__ inline void WaitVectorDoneReading(uint32_t set)
    {
        if (set == 0) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        } else {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        }
    }

    // ---- 算术（mask + repeat 形式；count 是 64 的倍数）----
    static __aicore__ inline void MulCount(const LocalTensor<float>& dst, const LocalTensor<float>& s0,
                                           const LocalTensor<float>& s1, uint32_t count)
    {
        Mul(dst, s0, s1, static_cast<uint64_t>(ELEMS_PER_REPEAT), static_cast<uint8_t>(count / ELEMS_PER_REPEAT),
            BinaryRepeatParams{1, 1, 1, FP32_PER_BLOCK, FP32_PER_BLOCK, FP32_PER_BLOCK});
    }

    static __aicore__ inline void AddCount(const LocalTensor<float>& dst, const LocalTensor<float>& s0,
                                           const LocalTensor<float>& s1, uint32_t count)
    {
        Add(dst, s0, s1, static_cast<uint64_t>(ELEMS_PER_REPEAT), static_cast<uint8_t>(count / ELEMS_PER_REPEAT),
            BinaryRepeatParams{1, 1, 1, FP32_PER_BLOCK, FP32_PER_BLOCK, FP32_PER_BLOCK});
    }

    static __aicore__ inline void MulsCount(const LocalTensor<float>& dst, const LocalTensor<float>& src, float v,
                                            uint32_t count)
    {
        Muls(dst, src, v, static_cast<uint64_t>(ELEMS_PER_REPEAT), static_cast<uint8_t>(count / ELEMS_PER_REPEAT),
             UnaryRepeatParams{1, 1, FP32_PER_BLOCK, FP32_PER_BLOCK});
    }

    static __aicore__ inline void AddsCount(const LocalTensor<float>& dst, const LocalTensor<float>& src, float v,
                                            uint32_t count)
    {
        Adds(dst, src, v, static_cast<uint64_t>(ELEMS_PER_REPEAT), static_cast<uint8_t>(count / ELEMS_PER_REPEAT),
             UnaryRepeatParams{1, 1, FP32_PER_BLOCK, FP32_PER_BLOCK});
    }

    // src 处一行连续的 blocks 个 64 元素块：两两相加，最后第一个块里是整行的和
    static __aicore__ inline void FoldRow(const LocalTensor<float>& src, uint32_t blocks)
    {
        while (blocks > 1) {
            const uint32_t half = (blocks + 1) / 2;
            Add(src, src, src[half * ELEMS_PER_REPEAT], static_cast<uint64_t>(ELEMS_PER_REPEAT),
                static_cast<uint8_t>(blocks - half),
                BinaryRepeatParams{1, 1, 1, FP32_PER_BLOCK, FP32_PER_BLOCK, FP32_PER_BLOCK});
            PipeBarrier<PIPE_V>();
            blocks = half;
        }
    }

    // uF 里 cnt 行的平方（每行 cols 列）各自求和，累加到 acc 对应行的槽里
    __aicore__ inline void AccumulateSquares(uint32_t cnt, uint32_t cols)
    {
        const LocalTensor<float> uF = uF_.template Get<float>();
        const LocalTensor<float> sum = sumB_.template Get<float>();
        const LocalTensor<float> acc = accB_.template Get<float>();
        for (uint32_t i = 0; i < cnt; ++i) {
            FoldRow(uF[i * cols], cols / ELEMS_PER_REPEAT);
            WholeReduceSum<float, true>(sum[i * FP32_PER_BLOCK], uF[i * cols], static_cast<uint64_t>(ELEMS_PER_REPEAT),
                                        static_cast<uint8_t>(1), 1, 1, FP32_PER_BLOCK);
        }
        PipeBarrier<PIPE_V>();
        // 每个 repeat 只处理各个槽的第 0 个元素（槽里其余元素没有初始化）
        Add(acc, acc, sum, static_cast<uint64_t>(1), static_cast<uint8_t>(cnt), BinaryRepeatParams{1, 1, 1, 1, 1, 1});
        PipeBarrier<PIPE_V>();
    }

    // 第 i 行各列块的部分和相加，再算 inv = 1 / sqrt(sum * scale + eps)，结果留在该行的槽里
    // （第 0 个元素），随后由调用方一次取回本批各行的值。
    __aicore__ inline void FinishInverse(uint32_t cnt, float scale)
    {
        const LocalTensor<float> acc = accB_.template Get<float>();
        const LocalTensor<float> ones = onesBuf_.template Get<float>();
        const uint64_t mask = 1;
        const UnaryRepeatParams one{1, 1, 1, 1};
        Muls(acc, acc, scale, mask, static_cast<uint8_t>(cnt), one);
        PipeBarrier<PIPE_V>();
        Adds(acc, acc, context_.epsilon, mask, static_cast<uint8_t>(cnt), one);
        PipeBarrier<PIPE_V>();
        Sqrt(acc, acc, mask, static_cast<uint8_t>(cnt), one);
        PipeBarrier<PIPE_V>();
        // dst 与 src1 每个 repeat 前进一个槽，src0（ones）每个 repeat 读同一个槽（重复步长 0）
        Div(acc, ones, acc, mask, static_cast<uint8_t>(cnt), BinaryRepeatParams{1, 1, 1, 1, 0, 1});
        PipeBarrier<PIPE_ALL>();
    }

    // ---- 每个列块的搬入：只发 MTE2，由 SetCopyInDone 记完成，调用方在计算前 WaitCopyIn ----
    __aicore__ inline void IssuePass1(uint32_t set, uint32_t c)
    {
        const uint32_t col = c * COLS;
        CopyRows(b_[set].template Get<T>(), yGm_, rowOff_ + col, cnt_, context_.n, ChunkCols(c));
    }

    __aicore__ inline void IssuePass2(uint32_t set, uint32_t c)
    {
        const uint32_t n = context_.n;
        const uint32_t col = c * COLS;
        const uint32_t cols = ChunkCols(c);
        CopyRows(b_[3 * set].template Get<T>(), yGm_, rowOff_ + col, cnt_, n, cols);
        // 各行在 gate_table 里的行不同，逐行搬入
        for (uint32_t i = 0; i < cnt_; ++i) {
            CopyIn(b_[3 * set + 1].template Get<T>()[i * cols], gtGm_, tableOff_[i] + col, cols);
        }
        CopyRows(b_[3 * set + 2].template Get<T>(), resGm_, rowOff_ + col, cnt_, n, cols);
    }

    __aicore__ inline void IssuePass3(uint32_t set, uint32_t c)
    {
        const uint32_t col = c * COLS;
        const uint32_t cols = ChunkCols(c);
        for (uint32_t i = 0; i < cnt_; ++i) {
            CopyIn(b_[2 * set].template Get<T>()[i * cols], scGm_, tableOff_[i] + col, cols);
            CopyIn(b_[2 * set + 1].template Get<T>()[i * cols], shGm_, tableOff_[i] + col, cols);
        }
    }

    __aicore__ inline uint32_t ChunkCols(uint32_t c)
    {
        const uint32_t col = c * COLS;
        return (context_.n - col < COLS) ? (context_.n - col) : COLS;
    }

    // 处理从全局行 r0 开始的 cnt 行
    __aicore__ inline void ProcessBatch(uint32_t r0, uint32_t cnt)
    {
        const uint32_t n = context_.n;
        const uint32_t chunks = (n + COLS - 1) / COLS;
        // aicore 函数里不允许无符号整数直接转浮点，先转成有符号整数
        const float scale = 1.0f / static_cast<float>(static_cast<int32_t>(n));
        cnt_ = cnt;
        LocalTensor<T> outB = outB_.template Get<T>();
        LocalTensor<T> hAll = hAll_.template Get<T>();
        LocalTensor<T> wT = wT_.template Get<T>();
        LocalTensor<T> nextT = nextT_.template Get<T>();
        LocalTensor<float> wC = wC_.template Get<float>();
        LocalTensor<float> nextWC = nextWC_.template Get<float>();
        LocalTensor<float> yF = yF_.template Get<float>();
        LocalTensor<float> tF = tF_.template Get<float>();
        LocalTensor<float> uF = uF_.template Get<float>();
        LocalTensor<float> acc = accB_.template Get<float>();

        // 各行在 gate_table / scale / shift 里取的行
        __gm__ int64_t* ids = reinterpret_cast<__gm__ int64_t*>(context_.idsAddr);
        for (uint32_t i = 0; i < cnt; ++i) {
            int64_t id = ids[r0 + i];
            if (id < 0 || static_cast<uint64_t>(id) >= context_.tableRows) {
                id = 0; // 越界下标按第 0 行处理
            }
            tableOff_[i] = static_cast<uint64_t>(id) * n;
        }
        rowOff_ = static_cast<uint64_t>(r0) * n; // 本批各行在 y / residual / h / ffn_in 里连续

        // ---- 第一遍：inv[r] = rsqrt(sum(y * y) / n + eps) ----
        Duplicate(acc, 0.0f, ROWS * FP32_PER_BLOCK);
        PipeBarrier<PIPE_V>();
        WaitVectorDoneReading(0);
        WaitVectorDoneReading(1);
        IssuePass1(0, 0);
        SetCopyInDone(0);
        for (uint32_t c = 0; c < chunks; ++c) {
            const uint32_t set = c & 1U;
            const uint32_t cols = ChunkCols(c);
            // 第 c-1 块的数据已经读完，可以把它那套缓冲给第 c+1 块
            if (c + 1 < chunks) {
                WaitVectorDoneReading(set ^ 1U);
                IssuePass1(set ^ 1U, c + 1);
                SetCopyInDone(set ^ 1U);
            }
            WaitCopyIn(set);
            Cast(yF, b_[set].template Get<T>(), RoundMode::CAST_NONE, cnt * cols);
            PipeBarrier<PIPE_V>();
            MulCount(uF, yF, yF, cnt * cols);
            PipeBarrier<PIPE_V>();
            AccumulateSquares(cnt, cols);
        }
        FinishInverse(cnt, scale);
        float inv[ROWS];
        for (uint32_t i = 0; i < cnt; ++i) {
            inv[i] = acc.GetValue(i * FP32_PER_BLOCK);
        }

        // ---- 第二遍：h = residual + (y * inv * w).T * gate，同时累计 sum(h * h) ----
        Duplicate(acc, 0.0f, ROWS * FP32_PER_BLOCK);
        PipeBarrier<PIPE_V>();
        WaitVectorDoneReading(0);
        WaitVectorDoneReading(1);
        IssuePass2(0, 0);
        SetCopyInDone(0);
        for (uint32_t c = 0; c < chunks; ++c) {
            const uint32_t set = c & 1U;
            const uint32_t col = c * COLS;
            const uint32_t cols = ChunkCols(c);
            if (c + 1 < chunks) {
                WaitVectorDoneReading(set ^ 1U);
                IssuePass2(set ^ 1U, c + 1);
                SetCopyInDone(set ^ 1U);
            }
            WaitCopyIn(set);
            Cast(yF, b_[3 * set].template Get<T>(), RoundMode::CAST_NONE, cnt * cols);
            PipeBarrier<PIPE_V>();
            Cast(wC, wT[col], RoundMode::CAST_NONE, cols);
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < cnt; ++i) {
                MulsCount(tF[i * cols], yF[i * cols], inv[i], cols);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < cnt; ++i) {
                MulCount(tF[i * cols], tF[i * cols], wC, cols);
            }
            PipeBarrier<PIPE_V>();
            Cast(outB, tF, RoundMode::CAST_RINT, cnt * cols);    // norm，舍入到 T
            PipeBarrier<PIPE_V>();
            Cast(tF, outB, RoundMode::CAST_NONE, cnt * cols);
            PipeBarrier<PIPE_V>();
            Cast(uF, b_[3 * set + 1].template Get<T>(), RoundMode::CAST_NONE, cnt * cols);
            PipeBarrier<PIPE_V>();
            MulCount(tF, tF, uF, cnt * cols);
            PipeBarrier<PIPE_V>();
            Cast(outB, tF, RoundMode::CAST_RINT, cnt * cols);    // norm * gate，舍入到 T
            PipeBarrier<PIPE_V>();
            Cast(tF, outB, RoundMode::CAST_NONE, cnt * cols);
            PipeBarrier<PIPE_V>();
            Cast(uF, b_[3 * set + 2].template Get<T>(), RoundMode::CAST_NONE, cnt * cols);
            PipeBarrier<PIPE_V>();
            AddCount(tF, tF, uF, cnt * cols);                    // h（fp32）
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < cnt; ++i) {
                Cast(hAll[i * n + col], tF[i * cols], RoundMode::CAST_RINT, cols);   // h 舍入到 T，整行留在 UB
            }
            PipeBarrier<PIPE_V>();
            // 第二个 RMSNorm 用的是舍入后的 h（与 Triton 实现的 .to(T).to(fp32) 相同）
            for (uint32_t i = 0; i < cnt; ++i) {
                Cast(uF[i * cols], hAll[i * n + col], RoundMode::CAST_NONE, cols);
            }
            PipeBarrier<PIPE_V>();
            MulCount(uF, uF, uF, cnt * cols);                    // h * h
            PipeBarrier<PIPE_V>();
            AccumulateSquares(cnt, cols);
            // h 在 UB 里整行存放，块之间隔着本行其余的列；各列块的 h 写出后不再修改
            StoreRows(hGm_, rowOff_ + col, hAll[col], cnt, n, cols, n - cols);
        }
        // 等本批 h 的全部搬出读完 UB，再进入下一批（下一批会重写 hAll）
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        FinishInverse(cnt, scale);
        float inv2[ROWS];
        for (uint32_t i = 0; i < cnt; ++i) {
            inv2[i] = acc.GetValue(i * FP32_PER_BLOCK);
        }

        // ---- 第三遍：ffn_in = (h * inv2 * next_w).T * (1 + scale).T + shift ----
        WaitVectorDoneReading(0);
        WaitVectorDoneReading(1);
        IssuePass3(0, 0);
        SetCopyInDone(0);
        for (uint32_t c = 0; c < chunks; ++c) {
            const uint32_t set = c & 1U;
            const uint32_t col = c * COLS;
            const uint32_t cols = ChunkCols(c);
            if (c + 1 < chunks) {
                WaitVectorDoneReading(set ^ 1U);
                IssuePass3(set ^ 1U, c + 1);
                SetCopyInDone(set ^ 1U);
            }
            WaitCopyIn(set);
            for (uint32_t i = 0; i < cnt; ++i) {
                Cast(tF[i * cols], hAll[i * n + col], RoundMode::CAST_NONE, cols);   // 舍入后的 h
            }
            PipeBarrier<PIPE_V>();
            Cast(nextWC, nextT[col], RoundMode::CAST_NONE, cols);
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < cnt; ++i) {
                MulsCount(tF[i * cols], tF[i * cols], inv2[i], cols);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < cnt; ++i) {
                MulCount(tF[i * cols], tF[i * cols], nextWC, cols);
            }
            PipeBarrier<PIPE_V>();
            Cast(outB, tF, RoundMode::CAST_RINT, cnt * cols);
            PipeBarrier<PIPE_V>();
            Cast(tF, outB, RoundMode::CAST_NONE, cnt * cols);
            PipeBarrier<PIPE_V>();
            Cast(uF, b_[2 * set].template Get<T>(), RoundMode::CAST_NONE, cnt * cols);
            PipeBarrier<PIPE_V>();
            AddsCount(uF, uF, 1.0f, cnt * cols);                 // 1 + scale
            PipeBarrier<PIPE_V>();
            Cast(outB, uF, RoundMode::CAST_RINT, cnt * cols);    // factor，舍入到 T
            PipeBarrier<PIPE_V>();
            Cast(uF, outB, RoundMode::CAST_NONE, cnt * cols);
            PipeBarrier<PIPE_V>();
            MulCount(tF, tF, uF, cnt * cols);
            PipeBarrier<PIPE_V>();
            Cast(outB, tF, RoundMode::CAST_RINT, cnt * cols);    // product，舍入到 T
            PipeBarrier<PIPE_V>();
            Cast(tF, outB, RoundMode::CAST_NONE, cnt * cols);
            PipeBarrier<PIPE_V>();
            Cast(uF, b_[2 * set + 1].template Get<T>(), RoundMode::CAST_NONE, cnt * cols);
            PipeBarrier<PIPE_V>();
            AddCount(tF, tF, uF, cnt * cols);
            PipeBarrier<PIPE_V>();
            Cast(outB, tF, RoundMode::CAST_RINT, cnt * cols);    // ffn_in
            PipeBarrier<PIPE_V>();
            // 下一列块要复用 outB，等这次搬出读完它
            StoreRows(fGm_, rowOff_ + col, outB, cnt, n, cols, 0);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
    }

    TPipe* tPipe_;
    Mc2NormEpilogueContext context_;
    uint32_t rowsPerBatch_ = ROWS;
    uint32_t cnt_ = 0;                 // 当前批的行数
    uint64_t rowOff_ = 0;              // 当前批第一行在 y / residual / h / ffn_in 里的元素偏移
    uint64_t tableOff_[ROWS];          // 当前批各行在 gate_table / scale / shift 里的元素偏移
    GlobalTensor<T> yGm_;
    GlobalTensor<T> resGm_;
    GlobalTensor<T> wGm_;
    GlobalTensor<T> gtGm_;
    GlobalTensor<T> nwGm_;
    GlobalTensor<T> scGm_;
    GlobalTensor<T> shGm_;
    GlobalTensor<T> hGm_;
    GlobalTensor<T> fGm_;
    TBuf<TPosition::VECCALC> b_[NBUF];
    TBuf<TPosition::VECCALC> wT_;
    TBuf<TPosition::VECCALC> nextT_;
    TBuf<TPosition::VECCALC> wC_;
    TBuf<TPosition::VECCALC> nextWC_;
    TBuf<TPosition::VECCALC> hAll_;
    TBuf<TPosition::VECCALC> yF_;
    TBuf<TPosition::VECCALC> tF_;
    TBuf<TPosition::VECCALC> uF_;
    TBuf<TPosition::VECCALC> outB_;
    TBuf<TPosition::VECCALC> accB_;
    TBuf<TPosition::VECCALC> sumB_;
    TBuf<TPosition::VECCALC> onesBuf_;
};

} // namespace MC2KernelTemplate

#endif // MC2_RMSNORM_GATE_ADD_EPILOGUE_H
