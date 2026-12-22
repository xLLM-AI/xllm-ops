/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms
 * of the CANN Open Software License Version 2.0 (the "License").
 * You may refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under
 * the License.
 */

/*!
 * \file window_communicator.h
 * \brief xllm-ops route B: replace the MC2/AICPU AlltoAll protocol with direct
 *        HcclShmem window writes (same interface as HcclCommunicator).
 *
 * Data path: every AIV block copies interleaved stripes of every peer's slice straight into
 * the remote rank's windowsIn, GM->UB->GM in large DataCopyPad bursts. The window holds ONE
 * task from every peer ([peer][tileM][K], packed) and is reused by each task; after a
 * cross-rank barrier the data is staged window->commOut with the commOut layout
 * (taskIdx*recvOffset + srcRank*strideCount), so the downstream transpose stage is untouched.
 * The self slice is never sent: the staging copy reads it straight from x1.
 *
 * Sync: window-flag barriers with monotone progress values. Each call starts with block 0
 * zeroing MY progress words and publishing epoch+1 in MY window (epoch = the call sequence
 * number kept across calls); the ENTRY gate waits until every remote's epoch word has left
 * the previous call's value, so it is independent of launch skew and immune to stale
 * progress values. Task barriers carry monotone counters (task n = n+2 via a running task
 * counter) and are checked with >=, so any inter-rank skew is tolerated — an equality check
 * would miss values whenever a rank runs one task ahead, deadlocking the rest of the call
 * into spin-cap grinds. Because the window slot is reused, a second word per rank says "my
 * previous task's slot is consumed" and must be seen from every peer before the next send.
 * Flags live at winSize-4096 (the reserved window tail).
 */

#ifndef MC2_WINDOW_COMMUNICATOR_H
#define MC2_WINDOW_COMMUNICATOR_H

#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "adv_api/hccl/hccl.h"
#include "common/op_kernel/mc2_aiv_data_copy_common.h"

namespace MC2KernelTemplate {

using namespace AscendC;

// CANN 9.0 non-910B HCCL context = V2 layout (verified on 98/910_93 by raw context dump:
// hcomId ASCII "group_name_0" @48, rWinStart@192=0xba8). The flat windowsIn[] array is the
// 910B-only layout — on 910_93 it must NOT be used. Mirrors HcclContextDef from CANN's
// hccl_inner_def.h + HcclImpl<HCCL_SERVER_TYPE_AICPU>::GetWindowsInAddr/GetRemoteRankAddrs:
// own window = localWindowsIn; remote = remoteRes[rWinStart + r*16].nextDevicePtr->windowsIn.
struct WinCommRankRelation {
    uint32_t remoteUsrRankId;
    uint32_t remoteWorldRank;
    uint64_t windowsIn;
    uint64_t windowsOut;
    uint64_t windowsExp;
};
struct WinCommRemoteResPtr {
    WinCommRankRelation* nextHostPtr;
    WinCommRankRelation* nextDevicePtr;
};
struct WinCommHcclOpResParam {
    uint64_t workSpace;
    uint64_t workSpaceSize;
    uint32_t rankId;
    uint32_t rankNum;
    uint64_t winSize;
    uint64_t localWindowsIn;
    uint64_t localWindowsOut;
    char hcomId[128];
    uint64_t winExpSize;
    uint64_t localWindowsExp;
    uint32_t rWinStart;
};

constexpr int32_t WIN_COMM_MAX_RANK = 32;      // HcclCombineOpParam::windowsIn capacity
constexpr uint32_t WIN_COPY_UB_BYTES = 2 * 1024;   // fallback total staging UB when nothing larger fits
constexpr uint64_t WIN_FLAG_AREA_BYTES = 4096;     // flag area at the top of each window
constexpr uint32_t WIN_FLAG_PROGRESS_OFF = 16;     // int32: entry / task progress word
constexpr uint32_t WIN_FLAG_CONSUMED_OFF = 32;     // int32: "previous task's slot is consumed"
constexpr uint32_t WIN_FLAG_EPOCH_OFF = 48;        // int32: call sequence number of the rank owning the window
// total staging UB for the copy pipeline (WIN_COPY_SLOTS slots of 1/8 each), selected by
// winDbgFlags bits 4-5 (tunable without a rebuild)
constexpr uint32_t WIN_COPY_SLOTS = 8; // one event id (0..7) per slot
constexpr uint32_t WIN_CHUNK_TABLE[4] = {128 * 1024, 32 * 1024, 8 * 1024, 160 * 1024};
// spin cap per flag check. Production value: 20M full-rate spins take ~15-30s (dcci + remote
// flag load ~0.2-0.7us each), long enough that a real protocol hang surfaces as a kernel /
// stream timeout instead of silently proceeding with garbage; a lower cap is handy for
// debugging corrupted-flag configs (fail fast, complete with wrong numerics).
constexpr uint32_t WIN_SPIN_CAP = 20000000;

template <typename ContextType, typename TilingDataType>
class WindowCommunicator {
public:
    __aicore__ inline explicit WindowCommunicator(TilingDataType* tiling) : tiling_(tiling) {}

    // xllm-ops 扩展（AlltoallGateMatmulRmsnormGateAdd）：转置阶段直接读窗口槽位，通信阶段不再做
    // "窗口 -> commOut" 的暂存拷贝（commOut 工作区不再写入）。窗口放得下全部任务的槽位时，每个任务用各自的
    // 槽位区（按任务不复用），"上一任务的槽位已被读完"的 consumed 屏障随之省去；放不下时退回按任务复用。
    bool fusedTranspose_ = false;
    bool forceStaging_ = false; // 调试：转置直读窗口时仍做一遍暂存拷贝（纯搬运）
    uint32_t smallTraffic_ = 0; // 调试：每个任务每个向量核块把一个 chunk 从窗口拷到 commOut 的次数（小占用面积的搬运）
    bool noCacheStaging_ = false; // 调试：暂存拷贝的两端都加"不进 L2 缓存"的提示位
    bool noCacheSend_ = false; // 调试：发送时读 x1 的一侧加"不进 L2 缓存"的提示位
    bool spreadTraffic_ = false; // 调试：小占用搬运改为每次迭代拷不同的 chunk（占用面积随次数线性增长）
    // 分级任务（AlltoallGateMatmulRmsnormGateAdd，每个任务的行数不同）：graded_ 为真时，每次 Process 之前调用方已经
    // 把 context 的 sendBuffer / sendCount / sendOffset / recvBuffer 改成本任务的值，窗口槽位不再按
    // "任务序号 × 槽位大小"排列，而是按本任务首行的前缀偏移（SetGradedTask 计算）。
    bool graded_ = false;

    // 分级任务：本任务首行的全局行号 × rankK（元素数），以及整次调用全部任务的槽位总字节数
    //（rankDim × 总行数 × rankK × 元素字节数；用来判断窗口能否给每个任务各留一块槽位）
    __aicore__ inline void SetGradedTask(uint64_t taskFirstRowElems, uint64_t totalSlotBytes)
    {
        graded_ = true;
        const uint64_t es = context_.sendCount > 0 ? context_.sendOffset / context_.sendCount : 0;
        slotOff_ = taskFirstRowElems * static_cast<uint64_t>(rankNum_) * es;
        slotTotal_ = totalSlotBytes;
    }

    // 调试：给全局地址加上"不进 L2 缓存"的提示（与 GlobalTensor::SetL2CacheHint 相同的地址编码）
    static __aicore__ inline __gm__ uint8_t* NoCacheAddr(__gm__ uint8_t* p, uint64_t bytes)
    {
        GlobalTensor<uint8_t> g;
        g.SetGlobalBuffer(p, static_cast<uint64_t>(bytes));
        g.template SetL2CacheHint<CacheRwMode::RW>(CacheMode::CACHE_MODE_DISABLE);
        return const_cast<__gm__ uint8_t*>(g.GetPhyAddr());
    }

    // ---- 以下四个访问器只在 fusedTranspose_ 路径上、本 rank 的 Process(taskIndex) 之后调用 ----
    // 本 rank 的窗口里当前任务的槽位区首地址（各源 rank 分片：[srcRank][rows][K]，按 SliceBytes() 排列）
    __aicore__ inline __gm__ uint8_t* WindowBase() const
    {
        return taskBase_;
    }
    // 窗口里一个分片（一个源 rank 的一个任务）的字节数
    __aicore__ inline uint64_t SliceBytes() const
    {
        return sliceBytes_;
    }
    // 一个分片的行数 × 每行元素数（= 元素个数）与单个元素的字节数
    __aicore__ inline uint64_t SliceElems() const
    {
        return context_.sendCount;
    }
    __aicore__ inline uint64_t ElemSize() const
    {
        return context_.sendCount > 0 ? context_.sendOffset / context_.sendCount : 0;
    }
    // x1 里本 rank 发给自己的分片（当前任务）的首地址；分片内的布局与窗口分片相同
    __aicore__ inline GM_ADDR SelfSliceAddr() const
    {
        return selfSlice_;
    }
    __aicore__ inline int32_t Rank() const
    {
        return rank_;
    }

    __aicore__ inline void Init()
    {
        // 标准 MC2 生命周期注册(镜像 HcclCommunicator::Init, 全核执行, 零句柄集):
        // 1) 让 AICPU MC2 server 干净起停(aicpu 计划下框架仍会拉起 server 任务);
        // 2) 绑定 HCCL context(aicpu 布局, HcclCombineOpParam — 与 a3 原版/MC2 协议同款)。
        // winAivPlan (L0 aiv 计划, 无 AICPU server 任务): 跳过全部 MC2 生命周期 — 无 server
        // 可注册/收尾。
        marksOn_ = (tiling_->alltoallGateMatmulTilingInfo.winDbgFlags & 0x8U) != 0; // trace only with bit3
        if (tiling_->alltoallGateMatmulTilingInfo.winAivPlan != 0) {
            // bit7 bypass still skips everything below the lifecycle.
            if ((tiling_->alltoallGateMatmulTilingInfo.winDbgFlags & 0x80U) != 0) {
                blockIdx_ = AscendC::GetBlockIdx(); // bypass trace marks need the real block id
                return;
            }
            // bits 4-5 are the copy-chunk selector (WIN_CHUNK_TABLE); no lifecycle under the
            // MTE plan (re-adding InitV2/SetCcTilingV2 there faults: the context carries no
            // server-side state).
        } else {
        hccl_.InitV2(AscendC::GetHcclContext<0>(), &(tiling_->mc2InitTiling));
        initLifeDone_ = true; // trace: lifecycle registration returned
        hccl_.SetCcTilingV2(offsetof(TilingDataType, mc2CcTiling));
        } // end !winAivPlan lifecycle
        // NOTE: lifecycle is finalized in End() (empty-handle hccl_.Finalize, mirroring
        // HcclCommunicator::End minus the handle waits). Without that handshake the aicpu
        // server kernel never exits and holds the stream — host synchronize hangs on EVERY
        // shape (dbg16/17 measured: no-Finalize build hung even small SANITY).
        // bit7 (XLLM_WINCOMM_DBG=0x80) = TOTAL BYPASS: no V2 parse, no flag reset, no
        // Process body — only the lifecycle registration above plus the End() finalize.
        if ((tiling_->alltoallGateMatmulTilingInfo.winDbgFlags & 0x80U) != 0) {
            blockIdx_ = AscendC::GetBlockIdx(); // bypass trace marks need the real block id
            return;
        }
        if ASCEND_IS_AIC {
            return; // communication runs on AIV blocks only
        }
        auto ctxGM = AscendC::GetHcclContext<HCCL_GROUP_ID_0>();
        winCtx_ = reinterpret_cast<__gm__ WinCommHcclOpResParam*>(ctxGM);
        rank_ = static_cast<int32_t>(winCtx_->rankId);
        rankNum_ = static_cast<int32_t>(winCtx_->rankNum);
        const uint64_t winSize = winCtx_->winSize;
        flagBase_ = winSize - WIN_FLAG_AREA_BYTES;
        capacity_ = flagBase_; // bytes a window slot may use (the flag area sits above it)
        // V2 remoteRes navigation (mirrors CANN's GetRemoteRankAddrs): entries of 16B
        // {nextHostPtr, nextDevicePtr} at ctx + rWinStart, indexed by remote rank id.
        __gm__ WinCommRemoteResPtr* remoteRes = reinterpret_cast<__gm__ WinCommRemoteResPtr*>(
            reinterpret_cast<uintptr_t>(winCtx_) + winCtx_->rWinStart);
        for (int32_t r = 0; r < rankNum_ && r < WIN_COMM_MAX_RANK; ++r) {
            if (r == rank_) {
                winIn_[r] = reinterpret_cast<__gm__ uint8_t*>(winCtx_->localWindowsIn);
            } else {
                // plain pointer navigation (mirrors CANN GetRemoteRankAddrs: the field is a
                // plain struct pointer, deref of GM data through it is legal in ccec).
                // Guard: entries beyond the valid range hold garbage — a wild deref faults
                // the core. The 0x12 prefix check keeps plausible device addresses only.
                WinCommRankRelation* rel = remoteRes[r].nextDevicePtr;
                const bool plausible = rel != nullptr && ((reinterpret_cast<uintptr_t>(rel) >> 40) == 0x12ULL);
                    winIn_[r] = plausible ? reinterpret_cast<__gm__ uint8_t*>(rel->windowsIn) : nullptr;
            }
        }
        initParsed_ = true; // trace: V2 context navigation done
        blockIdx_ = AscendC::GetBlockIdx();
        // KERNEL_TYPE_MIX_AIC_1_2: on a vector core GetBlockIdx() runs over BOTH sub-blocks of
        // every cube core (0 .. 2n-1) while GetBlockNum() returns n (the cube count) — the
        // transpose stage sizes itself the same way (GetBlockNum() * AIV_TO_AIC_RATIO). Stripe
        // math must use the vector count: with n, sub-blocks n..2n-1 repeat the stripes of
        // 0..n-1 and every byte is written to the peer window twice.
        blockNum_ = AscendC::GetBlockNum() * 2; // AIV blocks (this code runs on AIV only)
        firstTask_ = true;

        // NOTE: the copy-staging UB is registered on the kernel TPipe at the start of every
        // Process (see RegisterUb), NOT here and never on a TPipe owned by this class. The
        // per-core pool is shared by every stage's InitBuffer, and the transpose stage resets
        // it per task; a communicator-owned TPipe additionally breaks the cube-side matmul
        // handshake (double M_MTE1 pre-arm), which is how the big shapes used to fail.

        // per-call reset with a call epoch. Every block first reads MY epoch word (the value
        // the previous call left), then block 0 zeroes MY progress words and publishes
        // epoch+1. The entry gate waits for each peer's epoch word to differ from the old
        // value, which is independent of launch skew: a peer that started early already shows
        // the new epoch, a late one shows it when it starts. (The earlier design sampled the
        // peer's progress word and waited for ANY change: a peer that had already advanced
        // past the sampled value only changed it again after a later barrier, which itself
        // waited on the late rank — a deadlock until the spin cap, 150ms per occurrence.)
        __gm__ int32_t* myEpoch = WordAddr(rank_, WIN_FLAG_EPOCH_OFF);
        DcciLine(myEpoch);
        const int32_t oldEpoch = *myEpoch;
        AscendC::SyncAll<true>();
        if (blockIdx_ == 0) {
            GmStoreInt32(WordAddr(rank_, WIN_FLAG_PROGRESS_OFF), 0);
            GmStoreInt32(WordAddr(rank_, WIN_FLAG_CONSUMED_OFF), 0);
            GmStoreInt32(myEpoch, oldEpoch + 1); // published last: peers pass their gate only after the reset
        }
        AscendC::SyncAll<true>();
        initSynced_ = true; // trace: post-reset hard sync done
        for (int32_t r = 0; r < rankNum_ && r < WIN_COMM_MAX_RANK; ++r) {
            stale_[r] = oldEpoch; // entry gate reference for every peer
        }
    }

    __aicore__ inline ContextType* GetContextPtr()
    {
        return &context_;
    }

    __aicore__ inline void PrepareAll(uint32_t taskCnt)
    {
        (void)taskCnt; // tasks are executed synchronously inside Process; nothing to enqueue
    }

    __aicore__ inline void AddIndex(uint32_t taskCnt)
    {
        (void)taskCnt;
    }

    __aicore__ inline void Process(uint32_t taskIndex)
    {
        // bit7 = total bypass (see Init): no communicator work at all. The AIV still
        // reports progress ([30] = last task whose comm stage it passed) so the early-read
        // trace can tell "AIVs done, AIC stuck" from "AIVs stuck" in bypass runs.
        if ((tiling_->alltoallGateMatmulTilingInfo.winDbgFlags & 0x80U) != 0) {
            if (dbgAddr_ == nullptr) {
                dbgAddr_ = reinterpret_cast<__gm__ int32_t*>(context_.sendBuffer);
            }
            if (marksOn_ && blockIdx_ == 0 && dbgAddr_ != nullptr) {
                GmStoreInt32(dbgAddr_ + 30, static_cast<int32_t>(taskIndex) + 1); // trace: comm stage passed
            }
            return;
        }
        if ASCEND_IS_AIC {
            return;
        }
        RegisterUb(); // per task: the transpose stage's TPipe::Reset() drops earlier registrations
        if (firstTask_) {
            // staging UB is (re)registered per task BEFORE this point (see RegisterUb); the dump
            // below reports what fit as ubBytes_ (0 = nothing fit, copies are skipped).
            // DEBUG v6: v5 (rel pointers + resolved winIn_[r], no unsafe derefs) + tiling/context
            // values, so the host can verify every address computation offline. Runs that use the
            // winDbgFlags skip-bits complete, keeping the dump readable for crashed configurations.
            // Gated by winDbgFlags bit3 (XLLM_WINCOMM_DBG=8|<bits>): the dump overwrites x1's head
            // (~100B = row 0), which breaks bit-exact numerics checks, so production runs keep it off.
            if (blockIdx_ == 0 && taskIndex == 0 &&
                (tiling_->alltoallGateMatmulTilingInfo.winDbgFlags & 0x8U) != 0) {
                auto&& info = tiling_->alltoallGateMatmulTilingInfo;
                __gm__ int32_t* dbg = reinterpret_cast<__gm__ int32_t*>(context_.sendBuffer);
                __gm__ WinCommRemoteResPtr* remoteRes = reinterpret_cast<__gm__ WinCommRemoteResPtr*>(
                    reinterpret_cast<uintptr_t>(winCtx_) + winCtx_->rWinStart);
                GmStoreInt32(dbg + 0, static_cast<int32_t>(0xC0DE0006));
                GmStoreInt32(dbg + 1, rank_);
                GmStoreInt32(dbg + 2, rankNum_);
                GmStoreInt32(dbg + 3, static_cast<int32_t>(info.tileM));
                GmStoreInt32(dbg + 4, static_cast<int32_t>(info.tileCnt));
                GmStoreInt32(dbg + 5, static_cast<int32_t>(info.tailM));
                GmStoreInt32(dbg + 6, static_cast<int32_t>(info.tailCnt));
                GmStoreInt32(dbg + 7, static_cast<int32_t>(info.rankM));
                GmStoreInt32(dbg + 8, static_cast<int32_t>(info.rankK));
                GmStoreInt32(dbg + 9, static_cast<int32_t>(info.rankDim));
                GmStoreInt32(dbg + 10, static_cast<int32_t>(context_.taskCnt));
                GmStoreInt32(dbg + 11, static_cast<int32_t>(context_.sendCount));
                GmStoreInt32(dbg + 12, static_cast<int32_t>(context_.sendOffset));
                GmStoreInt32(dbg + 13, static_cast<int32_t>(context_.recvOffset));
                GmStoreInt32(dbg + 14, static_cast<int32_t>(context_.strideCount));
                GmStoreInt32(dbg + 15, static_cast<int32_t>(winCtx_->winSize));
                GmStoreInt32(dbg + 16, static_cast<int32_t>(info.winDbgFlags));
                GmStoreInt32(dbg + 17, static_cast<int32_t>(ubBytes_)); // v6c: staging bytes that fit
                // window-content probe (bit3): head words of MY OWN window, BEFORE any send
                // ([33]/[34] = peer0/peer1 slot heads) — compared with the post-barrier
                // re-read ([35]/[36], after task0's sends+barrier) this triangulates whether
                // remote writes land in my window at the expected offsets.
                {
                    __gm__ uint8_t* ownWin = winIn_[rank_];
                    const uint64_t slice = context_.sendCount * (context_.sendCount > 0 ? context_.sendOffset / context_.sendCount : 2);
                    GmStoreInt32(dbg + 33, *reinterpret_cast<__gm__ int32_t*>(ownWin));
                    GmStoreInt32(dbg + 34, *reinterpret_cast<__gm__ int32_t*>(ownWin + slice));
                    GmStoreInt32(dbg + 37, static_cast<int32_t>(capacity_));      // bytes a slot may use
                    GmStoreInt32(dbg + 38, static_cast<int32_t>(slice * static_cast<uint64_t>(rankNum_ - 1))); // slot need
                }
                // NOTE: [17+4R] aliases the LAST rank's win-hi (v6 layout flaw) — writes the
                // bool here for the old decoder; rank R-1's win-hi reads from it instead.
                GmStoreInt32(dbg + 17 + 4 * rankNum_, ubInitOk_ ? 1 : 0);
                for (int32_t d = 0; d < rankNum_ && d < WIN_COMM_MAX_RANK; ++d) {
                    uintptr_t relp = reinterpret_cast<uintptr_t>(remoteRes[d].nextDevicePtr);
                    uintptr_t w = reinterpret_cast<uintptr_t>(winIn_[d]);
                    GmStoreInt32(dbg + 18 + 4 * d, static_cast<int32_t>(relp & 0xFFFFFFFFU));
                    GmStoreInt32(dbg + 19 + 4 * d, static_cast<int32_t>((relp >> 32) & 0xFFFFFFFFU));
                    GmStoreInt32(dbg + 20 + 4 * d, static_cast<int32_t>(w & 0xFFFFFFFFU));
                    GmStoreInt32(dbg + 21 + 4 * d, static_cast<int32_t>((w >> 32) & 0xFFFFFFFFU));
                }
            }
            // trace marks (v6c): milestones in x1's head, read by the host via a side
            // stream while the op is still in flight — pinpoints where a wedged kernel
            // stopped. [26]/[27]/[28] are retro-written here (context becomes valid only
            // at first Process); [29] entry barrier, [30] task-barrier count, [31] End.
            // GATED by bit3 (marksOn_): the marks overwrite x1's head rows, which the
            // self-send then propagates into the a2a — production runs (flags=0) must
            // not write ANYTHING into the input (the 0.52 "numerics bug" was exactly this).
            dbgAddr_ = reinterpret_cast<__gm__ int32_t*>(context_.sendBuffer);
            if (marksOn_ && blockIdx_ == 0 && dbgAddr_ != nullptr) {
                GmStoreInt32(dbgAddr_ + 26, initLifeDone_ ? 1 : 0);
                GmStoreInt32(dbgAddr_ + 27, initParsed_ ? 1 : 0);
                GmStoreInt32(dbgAddr_ + 28, initSynced_ ? 1 : 0);
            }
            // entry gate: wait until every remote's kernel has started THIS call (its epoch
            // word moved off the previous call's value). bit6 skips all barrier machinery
            // (dump-only diagnostics).
            if ((tiling_->alltoallGateMatmulTilingInfo.winDbgFlags & 0x40U) == 0) {
                EntryGate();
                if (marksOn_ && blockIdx_ == 0 && dbgAddr_ != nullptr) {
                    GmStoreInt32(dbgAddr_ + 29, 1); // trace: entry barrier passed
                }
            }
            firstTask_ = false;
        }
        // routeB bisection (XLLM_WINCOMM_DBG, host->tiling): bit0 skip send loop,
        // bit1 skip staging loop.
        const uint8_t dbgF = tiling_->alltoallGateMatmulTilingInfo.winDbgFlags;
        const bool noBar = (dbgF & 0x40U) != 0;
        // live offsets/counts: KernelBase fills the context per wave before the pipeline runs
        const uint64_t es = context_.sendCount > 0 ? context_.sendOffset / context_.sendCount : 0;
        const uint64_t sliceBytes = context_.sendCount * es;      // one task's rows for one peer
        const uint64_t sliceStride = context_.strideCount * es;   // row pitch between peers (x1 / commOut)
        const uint64_t chunk = ubBytes_;
        const uint64_t step = chunk * static_cast<uint64_t>(blockNum_);
        // 分级任务的 context 地址已经是本任务的，不再乘任务序号
        GM_ADDR sendBase = graded_ ? context_.sendBuffer : context_.sendBuffer + taskIndex * context_.sendOffset;
        __gm__ uint8_t* ownWin = winIn_[rank_];
        sliceBytes_ = sliceBytes;
        selfSlice_ = reinterpret_cast<GM_ADDR>(reinterpret_cast<__gm__ uint8_t*>(sendBase) +
                                               static_cast<uint64_t>(rank_) * sliceStride);
        // 每个任务一组自己的槽位区（[task][srcRank][rows][K]）：窗口放得下整次调用的全部任务时启用，槽位不再按任务复用，
        // consumed 屏障随之省去（跨调用的复用由入口的 epoch 门保证：对端本次内核已开始，说明它上次的内核已结束）。
        // 这个策略属于整次调用：只在第一个任务（taskSeq_ == 0）时判定，之后的任务沿用，
        // 一次调用里不会出现"前面的任务复用槽位、后面的任务各用自己的槽位"的混合情况。
        const uint64_t slotBytes = sliceBytes * static_cast<uint64_t>(rankNum_);
        // 本任务槽位区在窗口里的偏移：等分任务是"任务序号 × 槽位大小"，分级任务是首行的前缀偏移
        const uint64_t slotOff = graded_ ? slotOff_ : static_cast<uint64_t>(taskIndex) * slotBytes;
        const uint64_t slotNeed = graded_ ? slotTotal_ : static_cast<uint64_t>(context_.taskCnt) * slotBytes;
        if (taskSeq_ == 0) {
            perTaskSlotsCall_ = fusedTranspose_ && slotNeed <= capacity_;
        }
        perTaskSlots_ = perTaskSlotsCall_;
        taskBase_ = ownWin + (perTaskSlots_ ? slotOff : 0ULL);

        // The window slot is REUSED by every task, so a rank may only overwrite a peer's slot
        // once that peer has copied the previous task out of it: a second cross-rank barrier
        // per task ("consumed"). The SyncAll first proves every local block is past its own
        // staging copy of the previous task.
        // The barrier is indexed by the call-wide task counter taskSeq_, not by the wave-local
        // taskIndex: AlltoallGateMatmul runs its main and its tail tasks as two pipeline loops
        // and the tail loop starts at taskIndex 0, so a taskIndex condition would let the first
        // tail task overwrite the slots before the peers have consumed the last main task.
        // taskSeq_ counts the tasks finished before this one (it is stepped by the data barrier
        // below), so the peer check is "consumed at least taskSeq_ tasks of this call".
        // per-stage cycle counts on AIV block 0 (bit3): x1 head [40+4t..43+4t] (t = task 0/1) =
        // consumed gate / send / data barrier / staging; the host converts with the core clock.
        uint64_t cyc[5] = {0, 0, 0, 0, 0};
        if (marksOn_) {
            cyc[0] = AscendC::GetSystemCycle();
        }
        if (taskSeq_ > 0 && !noBar && !perTaskSlots_) {
            AscendC::SyncAll<true>();
            BarrierConsumed(static_cast<int32_t>(taskSeq_));
        }
        if (marksOn_) {
            cyc[1] = AscendC::GetSystemCycle();
        }

        // send: all AIV blocks take interleaved stripes of every peer's slice, straight into
        // the peer's window slot at [srcRank][sliceBytes]. The self slice is not sent (the
        // staging copy below reads it straight from x1). Destinations are visited in a
        // rank-rotated order (rank r writes r+1, r+2, ...), so at any moment the peers spread
        // their traffic over all die-to-die links. In rank order every rank hammered the same
        // destination window first: a hotspot that made the data barrier wait ~60x longer
        // than any single block's own copy work (16 ranks: ~140k cycles of copies, 8-11M
        // cycles of barrier).
        if ((dbgF & 0x1U) == 0 && chunk > 0) {
            const uint64_t dstOff = static_cast<uint64_t>(rank_) * sliceBytes +
                                    (perTaskSlots_ ? slotOff : 0ULL);
            if (dstOff + sliceBytes <= capacity_) { // never write past the window (host tiling caps tileM)
                // Destination scheduling: the AIV blocks are dealt round-robin over the
                // destinations, so every rank writes to all of its peers at once with
                // ~blockNum/peers blocks each (measured faster than all blocks walking a
                // rank-rotated destination order together: 6.38 vs 6.78ms at 8 ranks,
                // 13.4 vs 13.6ms at 16). Too few blocks for every peer: fall back to the
                // rotated order with all blocks.
                const int32_t peers = rankNum_ - 1;
                const bool spread = peers > 1 && blockNum_ >= static_cast<uint32_t>(peers);
                const int32_t first = spread ? static_cast<int32_t>(blockIdx_ % static_cast<uint32_t>(peers)) : 0;
                const int32_t last = spread ? first + 1 : peers;
                const uint64_t members = spread
                    ? static_cast<uint64_t>(blockNum_) / static_cast<uint64_t>(peers) +
                          ((blockIdx_ % static_cast<uint32_t>(peers) < blockNum_ % static_cast<uint32_t>(peers)) ? 1U : 0U)
                    : blockNum_;
                const uint64_t from = spread ? static_cast<uint64_t>(blockIdx_ / static_cast<uint32_t>(peers)) * chunk
                                             : static_cast<uint64_t>(blockIdx_) * chunk;
                const uint64_t stride = chunk * (members > 0 ? members : 1);
                for (int32_t i = first; i < last && i < WIN_COMM_MAX_RANK; ++i) {
                    const int32_t d = (rank_ + 1 + i) % rankNum_;
                    if (winIn_[d] == nullptr) {
                        continue;
                    }
                    __gm__ uint8_t* src = reinterpret_cast<__gm__ uint8_t*>(sendBase) + d * sliceStride;
                    for (uint64_t within = from; within < sliceBytes; within += stride) {
                        const uint64_t len = (sliceBytes - within < chunk) ? sliceBytes - within : chunk;
                        CopyGmToGm(winIn_[d] + dstOff + within, noCacheSend_ ? NoCacheAddr(src + within, len) : (src + within), len);
                    }
                }
            }
        }
        if (marksOn_) {
            cyc[2] = AscendC::GetSystemCycle();
        }

        // task barrier: everyone's task data is now in my window.
        // value = running task counter (+1 for the entry barrier): monotonic across the tile
        // AND tail waves; checked with >= so any inter-rank skew is tolerated.
        if (!noBar) {
            Barrier(static_cast<int32_t>(++taskSeq_) + 1);
            if (marksOn_ && blockIdx_ == 0 && dbgAddr_ != nullptr) {
                GmStoreInt32(dbgAddr_ + 30, static_cast<int32_t>(taskSeq_)); // trace
                // post-send re-read of the same slot heads (task0 done, barrier passed)
                if (taskIndex == 0 && (dbgF & 0x8U) != 0) {
                    GmStoreInt32(dbgAddr_ + 35, *reinterpret_cast<__gm__ int32_t*>(ownWin));
                    GmStoreInt32(dbgAddr_ + 36, *reinterpret_cast<__gm__ int32_t*>(ownWin + sliceBytes));
                }
            }
        }
        if (marksOn_) {
            cyc[3] = AscendC::GetSystemCycle();
        }

        // debug: small-footprint streaming traffic. Every AIV block copies its own chunk (window -> commOut)
        // smallTraffic_ times, so the volume matches a real stage while the footprint stays a few MB (L2-resident).
        if (smallTraffic_ > 0 && chunk > 0) {
            __gm__ uint8_t* commBase = reinterpret_cast<__gm__ uint8_t*>(context_.recvBuffer);
            __gm__ uint8_t* src = ownWin + static_cast<uint64_t>(blockIdx_) * chunk;
            __gm__ uint8_t* dst = commBase + static_cast<uint64_t>(blockIdx_) * chunk;
            for (uint32_t t = 0; t < smallTraffic_; ++t) {
                if (spreadTraffic_) {
                    CopyGmToGm(dst + static_cast<uint64_t>(t) * blockNum_ * chunk,
                               src + static_cast<uint64_t>(t) * blockNum_ * chunk, chunk);
                } else {
                    CopyGmToGm(dst, src, chunk);
                }
            }
        }

        // local staging: window slot (and the self slice in x1) -> commOut for this task,
        // with commOut's [srcRank] pitch; every AIV block takes interleaved stripes.
        // Skipped on the fused-transpose path (the transpose stage reads the window slots directly);
        // forceStaging_ (debug only) does the copy anyway as pure extra memory traffic.
        if ((dbgF & 0x2U) == 0 && chunk > 0 && (!fusedTranspose_ || forceStaging_)) {
            __gm__ uint8_t* commBase = reinterpret_cast<__gm__ uint8_t*>(
                graded_ ? context_.recvBuffer : context_.recvBuffer + taskIndex * context_.recvOffset);
            for (int32_t s = 0; s < rankNum_ && s < WIN_COMM_MAX_RANK; ++s) {
                __gm__ uint8_t* src = (s == rank_)
                    ? reinterpret_cast<__gm__ uint8_t*>(sendBase) + s * sliceStride
                    : ownWin + static_cast<uint64_t>(s) * sliceBytes;
                for (uint64_t within = static_cast<uint64_t>(blockIdx_) * chunk; within < sliceBytes;
                     within += step) {
                    const uint64_t len = (sliceBytes - within < chunk) ? sliceBytes - within : chunk;
                    // debug: the same copy with the "do not cache in L2" hint on both sides
                    if (noCacheStaging_) {
                        CopyGmToGm(NoCacheAddr(commBase + s * sliceStride + within, len),
                                   NoCacheAddr(src + within, len), len);
                    } else {
                        CopyGmToGm(commBase + s * sliceStride + within, src + within, len);
                    }
                }
            }
        }
        if (marksOn_) {
            cyc[4] = AscendC::GetSystemCycle();
            if (blockIdx_ == 0 && dbgAddr_ != nullptr && taskIndex < 2) {
                for (uint32_t k = 0; k < 4; ++k) {
                    GmStoreInt32(dbgAddr_ + 40 + 4 * taskIndex + k, static_cast<int32_t>(cyc[k + 1] - cyc[k]));
                }
            }
        }
    }

    __aicore__ inline void ProcessWithPrepare(uint32_t taskIndex)
    {
        Process(taskIndex);
    }

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < context_.taskCnt; ++i) {
            Process(i);
        }
    }

    __aicore__ inline void End()
    {
        // Release handshake before a rank leaves the call: every peer must have read this rank's
        // last task out of its window slot. The per-task consumed barrier only protects the reuse
        // of the slots inside the call (and is skipped when every task has its own slots), so
        // without this handshake a rank that runs ahead could start the next operator sharing the
        // window and overwrite data that a slower peer is still reading for this operator. All
        // peers' consumed words are checked with the call-wide task count, which is the same on
        // every rank once the last data barrier has been passed. Skipped together with the other
        // barriers by debug bit 6 (XLLM_WINCOMM_DBG).
        const uint8_t dbgF = tiling_->alltoallGateMatmulTilingInfo.winDbgFlags;
        if ((dbgF & 0x40U) == 0 && taskSeq_ > 0) {
            BarrierConsumed(static_cast<int32_t>(taskSeq_));
        }
        // close the aicpu server lifecycle: without the finalize handshake the server kernel
        // never exits and holds the stream (dbg16/17: no-Finalize build hung even small SANITY).
        if (marksOn_ && blockIdx_ == 0 && dbgAddr_ != nullptr) {
            GmStoreInt32(dbgAddr_ + 31, 1); // trace: End reached, pre-Finalize
        }
        if (tiling_->alltoallGateMatmulTilingInfo.winAivPlan == 0) {
            hccl_.Finalize();
            if (marksOn_ && blockIdx_ == 0 && dbgAddr_ != nullptr) {
                GmStoreInt32(dbgAddr_ + 32, 1); // trace: Finalize RETURNED (post-Finalize)
            }
        }
    }

private:
    // int32 flag word of `rank`'s window, at byteOff inside the reserved flag area
    __aicore__ inline __gm__ int32_t* WordAddr(int32_t rank, uint32_t byteOff)
    {
        return reinterpret_cast<__gm__ int32_t*>(winIn_[rank] + flagBase_ + byteOff);
    }

    // The staging buffer lives on the KERNEL TPipe (GetTPipePtr()); this class must NOT own a
    // TPipe object. Every TPipe constructor re-runs TPipe::Init on the shared per-core pool
    // (g_tpipeImpl), and on a cube core that pre-arms the matmul's M_MTE1 events (ids 0..2) a
    // SECOND time (TPipe::Init sets them for the matmul macro and ~TPipe waits them back). The
    // surplus token lets the next MTE1 load into an L0A buffer run before the MMAD still reading
    // it has finished: "L0A read/write conflict" on the cube, or a cube hang, on every shape
    // that reuses L0A (many M tiles per core); a single-M-tile shape (small) cannot see it.
    // Re-registered at the start of every task: the transpose stage calls TPipe::Reset() in
    // each of its Init calls (dropping every earlier registration) and re-carves its own
    // ~154KB only when it runs, so the whole UB is free while the communication stage runs —
    // reset the pool here to get room for large copy bursts.
    __aicore__ inline void RegisterUb()
    {
        ubBytes_ = 0;
        AscendC::TPipe* pipe = GetTPipePtr(); // global (kernel_common.h), not in namespace AscendC
        if (pipe == nullptr) {
            return;
        }
        pipe->Reset();
        const uint32_t want = WIN_CHUNK_TABLE[(tiling_->alltoallGateMatmulTilingInfo.winDbgFlags >> 4) & 0x3U];
        if (pipe->InitBuffer(ubCopy_, want)) {
            ubBytes_ = want / WIN_COPY_SLOTS; // per-slot burst size
        } else if (pipe->InitBuffer(ubCopy_, WIN_COPY_UB_BYTES)) {
            ubBytes_ = WIN_COPY_UB_BYTES / WIN_COPY_SLOTS;
        }
        ubInitOk_ = ubBytes_ > 0;
    }

    // cross-die cache-line maintenance (dispatch_ffn hccl_shmem gm_dcci pattern):
    // invalidate the cached copy so the next scalar load re-fetches from memory.
    __aicore__ inline void DcciLine(__gm__ int32_t* addr)
    {
        GlobalTensor<uint8_t> global;
        global.SetGlobalBuffer(reinterpret_cast<GM_ADDR>(addr));
        __asm__ __volatile__("");
        DataCacheCleanAndInvalid<uint8_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(global);
        __asm__ __volatile__("");
    }

    // cross-die flag write: scalar store + cache flush (the flag must reach remote-visible memory)
    __aicore__ inline void SetBuffFlag(__gm__ int32_t* buff, int32_t flag)
    {
        *buff = flag;
        DcciLine(buff);
    }

    // monotone progress check: pass once the remote has published at least `flag`. An equality
    // check misses values — a rank that runs one task ahead overwrites the exact value the
    // lagging rank is still waiting for, and the lagging rank then spins to its cap on every
    // remaining barrier (observed as a multi-minute kernel "hang"). >= tolerates any skew.
    __aicore__ inline void CheckBuffFlagGe(__gm__ int32_t* buff, int32_t flag)
    {
        uint32_t spins = 0;
        while (true) {
            DcciLine(buff);
            if (*buff >= flag) {
                break;
            }
            ++spins;
            if (spins > WIN_SPIN_CAP) {
                break;
            }
        }
    }

    // entry gate: pass once the remote's flag differs from the stale sample taken at Init.
    // A crashed call can park the remote flag at exactly the entry value a naive check
    // expects, falsely synchronizing against a kernel that never started this call.
    __aicore__ inline void CheckBuffFlagChanged(__gm__ int32_t* buff, int32_t stale)
    {
        uint32_t spins = 0;
        while (true) {
            DcciLine(buff);
            if (*buff != stale) {
                break;
            }
            ++spins;
            if (spins > WIN_SPIN_CAP) {
                break;
            }
        }
    }

    // 4B plain GM store through MTE (sub-32B writes must be staged via DataCopyPad helpers)
    __aicore__ inline void GmStoreInt32(__gm__ int32_t* addr, int32_t val)
    {
        SetBuffFlag(addr, val);
    }

    // full-block barrier over one progress word: block 0 publishes my word; blocks split the
    // remote checks; the trailing SyncAll shares the outcome across my blocks. Task barriers
    // use monotone per-call counters and >= checks (any skew tolerated — an equality check
    // misses values when a rank runs one task ahead and overwrites the exact value the
    // lagging rank still waits for).
    __aicore__ inline void BarrierWord(uint32_t byteOff, int32_t val)
    {
        AscendC::SyncAll<true>();
        if (blockIdx_ == 0) {
            SetBuffFlag(WordAddr(rank_, byteOff), val);
        }
        for (int32_t r = blockIdx_; r < rankNum_ && r < WIN_COMM_MAX_RANK; r += blockNum_) {
            CheckBuffFlagGe(WordAddr(r, byteOff), val);
        }
        AscendC::SyncAll<true>();
    }

    __aicore__ inline void Barrier(int32_t val)
    {
        BarrierWord(WIN_FLAG_PROGRESS_OFF, val);
    }

    // "my previous task's window slot is consumed": published once per task, waited from
    // every peer before the next task overwrites the slot.
    __aicore__ inline void BarrierConsumed(int32_t val)
    {
        BarrierWord(WIN_FLAG_CONSUMED_OFF, val);
    }

    // entry gate (no publish — the epoch was published at Init): every remote's epoch word
    // must differ from the previous call's value. Blocks split the remotes; the trailing
    // SyncAll shares the outcome.
    __aicore__ inline void EntryGate()
    {
        for (int32_t r = blockIdx_; r < rankNum_ && r < WIN_COMM_MAX_RANK; r += blockNum_) {
            CheckBuffFlagChanged(WordAddr(r, WIN_FLAG_EPOCH_OFF), stale_[r]);
        }
        AscendC::SyncAll<true>();
    }

    // flat GM->GM copy through a ring of WIN_COPY_SLOTS UB slots (DataCopyPad handles any
    // length), the pattern of dispatch_ffn_combine's CopyGMToGMPerToken taken deeper: up to
    // WIN_COPY_SLOTS loads/stores are in flight and the scalar pipe never stalls inside the
    // loop — each slot owns one event id used as two pipe-to-pipe pairs (MTE2 sets / MTE3
    // waits before the store, MTE3 sets / MTE2 waits before the slot is reloaded). A remote
    // store's completion latency is therefore overlapped instead of being paid per burst
    // (the scalar-fenced version spent ~0.3ms per 64KB burst at 16 ranks). One scalar drain
    // (MTE3_S) closes the copy: the cross-rank barrier that follows must not run ahead of
    // the stores, and MTE2 then takes back the slot-free tokens so every call starts and
    // ends with the same event counts.
    __aicore__ inline void CopyGmToGm(__gm__ uint8_t* dst, __gm__ uint8_t* src, uint64_t bytes)
    {
        if (ubBytes_ == 0) {
            return; // no staging UB — the dump surfaces this; copies are skipped
        }
        AscendC::LocalTensor<uint8_t> ub = ubCopy_.template AllocTensor<uint8_t>();
        __gm__ uint8_t* s = src;
        __gm__ uint8_t* d = dst;
        uint64_t left = bytes;
        uint32_t slot = 0;
        for (uint32_t i = 0; i < WIN_COPY_SLOTS; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(static_cast<event_t>(i)); // all slots free for MTE2
        }
        while (left > 0) {
            const uint32_t chunk = left > ubBytes_ ? ubBytes_ : static_cast<uint32_t>(left);
            const event_t ev = static_cast<event_t>(slot);
            AscendC::LocalTensor<uint8_t> buf = ub[slot * ubBytes_];
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev); // MTE2 waits: this slot's previous store landed
            Mc2AivDataCopy::CopyGmToUbufAlignB16<uint8_t>(buf, s, 1, chunk, 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
            Mc2AivDataCopy::CopyUbufToGmAlignB16<uint8_t>(d, buf, 1, chunk, 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
            s += chunk;
            d += chunk;
            left -= chunk;
            slot = (slot + 1 == WIN_COPY_SLOTS) ? 0 : slot + 1;
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0); // scalar: all stores landed
        for (uint32_t i = 0; i < WIN_COPY_SLOTS; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(static_cast<event_t>(i)); // MTE2 takes the tokens back
        }
        ubCopy_.template FreeTensor<uint8_t>(ub);
    }

    TilingDataType* tiling_;
    ContextType context_;
    __gm__ WinCommHcclOpResParam* winCtx_{nullptr};
    __gm__ uint8_t* winIn_[WIN_COMM_MAX_RANK] = {nullptr};
    int32_t rank_ = 0;
    int32_t rankNum_ = 0;
    uint64_t flagBase_ = 0;
    uint64_t capacity_ = 0; // bytes of the window below the flag area
    uint32_t blockIdx_ = 0;
    uint32_t blockNum_ = 1;
    bool firstTask_ = true;
    uint32_t ubBytes_ = 0;
    bool ubInitOk_ = false;
    uint32_t taskSeq_ = 0;
    bool initLifeDone_ = false;
    bool initParsed_ = false;
    bool initSynced_ = false;
    bool marksOn_ = false;
    // fusedTranspose_ 路径上每个任务的量（Process 里更新，供转置阶段读取）
    uint64_t sliceBytes_ = 0;   // 窗口里一个分片（一个源 rank 的一个任务）的字节数
    GM_ADDR selfSlice_ = nullptr; // x1 里本 rank 发给自己的分片（当前任务）
    __gm__ uint8_t* taskBase_ = nullptr; // 本 rank 窗口里当前任务的槽位区首地址
    bool perTaskSlots_ = false; // 每个任务一组自己的槽位区（窗口放得下全部任务时）
    bool perTaskSlotsCall_ = false; // 整次调用的槽位策略（第一个任务时判定，之后沿用）
    uint64_t slotOff_ = 0;      // 分级任务：本任务槽位区在窗口里的偏移（SetGradedTask 计算）
    uint64_t slotTotal_ = 0;    // 分级任务：整次调用全部任务的槽位总字节数
    __gm__ int32_t* dbgAddr_ = nullptr;
    int32_t stale_[WIN_COMM_MAX_RANK] = {0};
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubCopy_; // registered on the kernel TPipe (RegisterUb)
    // aicpu 计划下的 MC2 生命周期句柄(InitV2/SetCcTilingV2/Finalize, 零通信句柄)
    AscendC::Hccl<AscendC::HcclServerType::HCCL_SERVER_TYPE_AICPU> hccl_;
};

} // namespace MC2KernelTemplate

#endif // MC2_WINDOW_COMMUNICATOR_H
