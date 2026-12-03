/**
 * CrossAttention kernel body: AIC (QK / PV) and AIV (softmax / normalization).
 *
 * M2 shape: CV direct path -- S / P / PV never go through GM staging.
 *   QK: the cube result stays in L0C and is Fixpiped straight into each of the two
 *       AIV sub UBs (S ring).
 *   softmax: AIV uses RegBase (__VEC_SCOPE__ + RegTensor) to fold the online
 *            scheme inside UB (gm = max(gm, block max), dm = exp(gm_old - gm_new),
 *            P = exp(s * scale - gm)); P goes UB -> L1 A1 ring slot directly
 *            (CopyUbufToCbuf, row-major to NZ fractal).
 *   PV: the cube LoadDatas P from the L1 A1 ring slot into L0A directly; each
 *       beat's PV leaves L0C on its own, Fixpiped per beat into both subs' UB
 *       (PV ring), and AIV merges one beat behind: O_run = O_run * dm + PV; at
 *       task end out = O_run / lsum is written back to GM.
 * Beat pipeline (one beat per KV tile):
 *   AIC issue-aheads QK by CA_S_RING blocks, then runs PV per beat (P_READY
 *   driven) plus the PV Fixpipe (PV_READY driven).
 *   AIV softmaxes per beat; the P ring is CA_P_RING deep with L1 slots recycled
 *   by P_FREE; the PV ring is CA_PV_RING deep with UB slots recycled by PV_FREE.
 * Numerics: online softmax (aligned with A3 / FlashAttention running-max
 *   merging) -- each row keeps a running max gm and a row sum lsum, folded per
 *   beat as lsum = lsum * dm + this-beat row sum, and O_run = O_run * dm + PV.
 *   The exp argument is always <= 0, so there is no upper-clamp truncation error.
 */
#ifndef CROSS_ATTN_ARCH35_FUSION_KERNEL_H
#define CROSS_ATTN_ARCH35_FUSION_KERNEL_H

#include "kernel_operator.h"
#include "cross_attention_common.h"

namespace Xllm {

// Host serialization and kernel reads share the same 128B POD layout (op_kernel/arch35/cross_attention_tiling.h)

using AscendC::Add;
using AscendC::Cast;
using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;
using AscendC::DataCopy;
using AscendC::DataCopyParams;
using AscendC::Duplicate;
using AscendC::Fixpipe;
using AscendC::FixpipeParamsArch3510;
using AscendC::GetBlockIdx;
using AscendC::GetSubBlockIdx;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::LocalTensor;
using AscendC::LoadData;
using AscendC::LoadData2DParams;
using AscendC::LoadData2DParamsV2;
using AscendC::LoadData2dTransposeParams;
using AscendC::LoadDataWithTranspose;
using AscendC::Mmad;
using AscendC::MmadParams;
using AscendC::Muls;
using AscendC::Nd2NzParams;
using AscendC::PipeBarrier;
using AscendC::RoundMode;
using AscendC::SetFlag;
using AscendC::TPosition;
using AscendC::WaitFlag;

// RegBase namespace: AscendC::MicroAPI is only an alias of AscendC::Reg and the alias is
// active solely in the __NPU_ARCH__==3510 pass; use Reg directly so the host pass can
// parse the types too.
namespace Mapi = AscendC::Reg;

// L0C -> UB Fixpipe config: isFixPixelMerge (second parameter) = true uses the UB
// destination-address form
constexpr AscendC::FixpipeConfig CA_CFG_ROW_MAJOR_UB = {AscendC::CO2Layout::ROW_MAJOR, true};

// RegBase Cast traits: fp32 -> 16bit. fp16 uses NO_SAT (softmax output is always in
// [0,1]); bf16 uses SAT (the official arch35 operator convention).
constexpr Mapi::CastTrait CA_CAST_F32_TO_FP16 = {Mapi::RegLayout::ZERO, Mapi::SatMode::NO_SAT,
                                                 Mapi::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr Mapi::CastTrait CA_CAST_F32_TO_BF16 = {Mapi::RegLayout::ZERO, Mapi::SatMode::SAT,
                                                 Mapi::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

// ---- scalar-area sub offsets (relative to CA_UB_SCAL) ----
constexpr uint32_t CA_SCAL_RED = 0;   // 64 floats: landing buffer for ReduceMax/Exp
constexpr uint32_t CA_SCAL_TMP = 384; // 32 floats: merge denominators
constexpr uint32_t CA_SCAL_MRG = 512; // 64 floats: per-group maxima m* for merge

// Task descriptor (AIC / AIV each parse it independently from tiling)
struct CaTaskDesc {
    uint32_t batchIdx;
    uint32_t kvHeadIdx;
    uint32_t qRowTileIdx;
    uint32_t gTileIdx;  // head-tier index inside the group (always 0 when groupSize <= 16)
    uint32_t kvSegIdx;
    uint32_t nQ;      // actual q rows in this tile
    uint32_t g;       // heads covered by this tile = min(gPerTile, groupSize - gBase)
    uint32_t rows;    // R = nQ * g
    uint32_t kvLoops; // beat count
    uint32_t segStartBlock;
    uint32_t segValid;
    uint32_t winGen;    // F1: task identity stamping the AIC block-table window cache
    uint64_t qHeadBase; // element offset of q row 0, first head of this tier
};

#include "cross_attention_tailfill.h"

__aicore__ inline void ParseTask(const __gm__ CrossAttentionTilingData* t, uint32_t taskIdx,
                                 const GlobalTensor<int64_t>& lensGm, CaTaskDesc& d)
{
    const uint32_t kSeg = t->kSeg;
    d.kvSegIdx = taskIdx % kSeg;
    const uint32_t base = taskIdx / kSeg;
    d.gTileIdx = base % t->gTileNum;
    const uint32_t rowBase = base / t->gTileNum;
    d.qRowTileIdx = rowBase % t->qRowTileNum;
    d.kvHeadIdx = (rowBase / t->qRowTileNum) % t->kvHeads;
    d.batchIdx = rowBase / (t->qRowTileNum * t->kvHeads);

    // This task covers only g heads of the group starting at gBase
    // (gBase = 0 and g = groupSize when groupSize <= 16)
    const uint32_t gBase = d.gTileIdx * t->gPerTile;
    d.g = t->groupSize - gBase;
    if (d.g > t->gPerTile) {
        d.g = t->gPerTile;
    }

    const uint32_t qRowStart = d.qRowTileIdx * t->qRowsPerTile;
    d.nQ = t->qSeqlen - qRowStart;
    if (d.nQ > t->qRowsPerTile) {
        d.nQ = t->qRowsPerTile;
    }
    d.rows = d.nQ * d.g;

    d.segStartBlock = d.kvSegIdx * t->mergeSegBlocks;
    uint32_t segBlocksThis = 0;
    if (d.segStartBlock < t->maxNumBlocksPerBatch) {
        segBlocksThis = t->maxNumBlocksPerBatch - d.segStartBlock;
        if (segBlocksThis > t->mergeSegBlocks) {
            segBlocksThis = t->mergeSegBlocks;
        }
    }
    const int64_t kvLen = lensGm.GetValue(static_cast<int64_t>(d.batchIdx));
    int64_t valid = kvLen - static_cast<int64_t>(d.segStartBlock) * static_cast<int64_t>(t->blockSize);
    if (valid < 0) {
        valid = 0;
    }
    const int64_t cap = static_cast<int64_t>(segBlocksThis) * static_cast<int64_t>(t->blockSize);
    if (valid > cap) {
        valid = cap;
    }
    d.segValid = static_cast<uint32_t>(valid);
    d.kvLoops = CaCeilDiv(d.segValid, t->kvTile);
    d.winGen = taskIdx;

    d.qHeadBase = ((static_cast<uint64_t>(d.batchIdx) * t->qSeqlen + qRowStart) * t->qHeads +
                   static_cast<uint64_t>(d.kvHeadIdx) * t->groupSize + gBase) *
                  t->headDim;
}

// The host picks kSeg only from maxNumBlocksPerBatch (capacity), so a small actual kvLen
// leaves extra empty segments, and kSeg > 1 costs two global barriers plus one merge
// round-trip (measured ~6-8 us for b=1 small kv). Each core derives the "effective
// segment count" from the same lens: when the real block count fits in one segment, fall
// back to the kSeg==1 epilogue path.
__aicore__ inline uint32_t CaEffSeg(const __gm__ CrossAttentionTilingData* t,
                                    const GlobalTensor<int64_t>& lensGm)
{
    const uint32_t kSeg = t->kSeg;
    if (kSeg <= 1u) {
        return 1u;
    }
    uint32_t maxBlocks = 0u;
    for (uint32_t b = 0; b < t->batch; ++b) {
        int64_t len = lensGm.GetValue(static_cast<int64_t>(b));
        if (len < 0) {
            len = 0;
        }
        const uint32_t blocks = CaCeilDiv(static_cast<uint32_t>(len), t->blockSize);
        if (blocks > maxBlocks) {
            maxBlocks = blocks;
        }
    }
    const uint32_t need = CaCeilDiv(maxBlocks, t->mergeSegBlocks);
    if (need <= 1u) {
        return 1u;
    }
    return need < kSeg ? need : kSeg;
}

// ---------------------------------------------------------------------------
// AIC: QK / PV
// ---------------------------------------------------------------------------
template <typename T>
class CrossAttentionAic {
public:
    __aicore__ inline void Init(const __gm__ CrossAttentionTilingData* t, __gm__ uint8_t* query, __gm__ uint8_t* key,
                                __gm__ uint8_t* value, __gm__ uint8_t* blockTable, __gm__ uint8_t* actualKvLens,
                                __gm__ uint8_t* workspace)
    {
        // M2 no longer needs the S / O staging workspace; P also travels the CV channel
        // into L1, so the workspace holds only the merge slots
        tiling_ = t;
        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(query));
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(key));
        vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(value));
        btGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(blockTable));
        lensGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(actualKvLens));
        coreIdx_ = GetBlockIdx();
        l0Slot_ = 0u;
        pvASlot_ = 0u;
        vHead_ = false;
        effSeg_ = CaEffSeg(t, lensGm_);
        // F1: hoist the tiling constants the hot path used to re-read from GM on every
        // access into one load per launch.
        tc_.Load(t);
        winGen_ = 0xFFFFFFFFu;
        winN_ = 0u;
    }

    // F1: register-resident tiling constants (loaded in Init; AIC hot path never
    // touches tiling_ GM again inside the beat loops below)
    CaTilingConst tc_;
    int32_t physWin_[CA_BT_WIN]; // F1: block-table rows of the current task
    uint32_t winGen_;            // task stamp owning physWin_
    uint32_t winN_;              // valid rows in physWin_

    __aicore__ inline void Process()
    {
        PrimeBeatFlags();

        // Task chain organized so that as soon as the previous task's tail QK is issued,
        // the next task's front loads are booked: task j's Q panel and first K window are
        // already running on MTE2 during task (j-1)'s PV, so the GM latency at task
        // boundaries no longer serializes in front of the QK chain (previously every task
        // switch waited for Q + 4 K panels to land). The first task takes the same path:
        // Q / K / V are issued together instead of K waiting for Q to land.
        CaTaskDesc cur;
        uint32_t taskIdx = coreIdx_;
        bool haveCur = false;
        while (taskIdx < tc_.totalTaskNum) {
            ParseTask(tiling_, taskIdx, lensGm_, cur);
            if (cur.kvLoops != 0u) {
                haveCur = true;
                break;
            }
            taskIdx += tc_.usedCoreNum;
        }
        if (haveCur) {
            // Cold start has nothing in flight, so the V first window joins the front
            // prefetch; across tasks that is impossible (slots still held by this task)
            PrefetchFront(cur, true);
        }
        while (haveCur) {
            uint32_t nextIdx = taskIdx + tiling_->usedCoreNum;
            CaTaskDesc next;
            bool haveNext = false;
            while (nextIdx < tiling_->totalTaskNum) {
                ParseTask(tiling_, nextIdx, lensGm_, next);
                if (next.kvLoops != 0u) {
                    haveNext = true;
                    break;
                }
                nextIdx += tiling_->usedCoreNum;
            }
            RunTask(cur, haveNext ? &next : nullptr);
            cur = next;
            taskIdx = nextIdx;
            haveCur = haveNext;
        }

        // kSeg > 1: the AIV merge requires every core's merge slot to be written.
        // SyncAll<true> (AIV-only) does not guarantee cross-core visibility here, so use
        // the AIC+AIV global barrier: AIV relays through its own AIC, and the AICs sync
        // globally. When the real block count fits in one segment, effSeg_ has already
        // dropped to 1 and neither side enters this path.
        if (effSeg_ > 1u) {
            AscendC::SyncAll<false>();
        }
    }

private:
    __aicore__ inline void RunTask(const CaTaskDesc& d, const CaTaskDesc* next)
    {
        const uint32_t loops = d.kvLoops;
        loops_ = loops;
        // The Q panel was already moved into L1 by the previous task's tail block (or the
        // cold start); here only wait for the landing, then switch into L0A.
        PrepQ(d);
        // The V first window is primed only at the task head; afterwards PvBeat rolls the
        // prefetch CA_V_L1_SLOTS-1 beats ahead.
        if (!vHead_) {
            PrefetchVHead(d);
        }
        vHead_ = false;
        // Rolling schedule (single-beat granularity, no longer the two-phase S-ring-block
        // scheme):
        //   Prologue: issue-ahead all QK of one S-ring depth (AIV softmaxes in parallel),
        //         and after each QK prefetch the K of beat +CA_S_RING into the L1 slot
        //         just freed by SplitB. CA_QK_LEAD (prologue depth) was tried at 8: QK
        //         steals the CUBE issue window from PV, kv=700 degraded 29.5 -> 32.3 us,
        //         so it stays equal to the S-ring depth (see design doc 15.11).
        //   Body: per beat run PV(i) first, then issue QK(i+CA_QK_LEAD). QK stays one
        //         S-ring depth ahead of PV, so P(i+1) is produced by AIV well before
        //         PV(i) and the within-beat P prefetch keeps working across beats -- no
        //         more P_READY exposure at each block head as in the block-wise schedule.
        //         PV still advances continuously (QK queues at the same beat's tail) and
        //         does not interrupt the CUBE PV chain.
        // L0B K/V panels share one slot pair; the slot alternates globally across QK/PV
        // via l0Slot_.
        const uint32_t pro = (loops < CA_QK_LEAD) ? loops : CA_QK_LEAD;
        for (uint32_t j = 0; j < pro; ++j) {
            if (j >= CA_S_RING) {
                // The previous occupant of S slot j%CA_S_RING (beat j-CA_S_RING) has been
                // read by AIV
                WaitSFree();
            }
            QkBeat(d, j);
            NotifySReady();
            // The K L1 slot is returned after QkBeat's SplitB; refill it with beat
            // +CA_S_RING immediately
            if (j + CA_S_RING < loops) {
                PrefetchK(d, j + CA_S_RING);
            }
        }
        for (uint32_t i = 0; i < loops; ++i) {
            // In the tail stretch, push the next task's Q and first K window into MTE2:
            // all K slots of this task are returned by now and the remaining PV beats
            // cover this 144 KB of GM time. V is not included (its slots are still held
            // by this task's tail PV beats).
            if (next != nullptr && i == ((loops >= 2u) ? (loops - 2u) : 0u)) {
                PrefetchFront(*next, false);
            }
            PvBeat(d, i);
            if (i + pro < loops) {
                // The previous occupant of ring slot (i+pro)%CA_S_RING (beat
                // i+pro-CA_S_RING) has been read by AIV
                WaitSFree();
                QkBeat(d, i + pro);
                NotifySReady();
                if (i + pro + CA_S_RING < loops) {
                    PrefetchK(d, i + pro + CA_S_RING);
                }
            }
        }

        // Credit drain: S_FREE produces one per beat and AIC consumes only beyond ring
        // depth, so at task end make up the shortfall of less than one ring depth to keep
        // the count conserved across tasks. (P_FREE is opposite: AIC is the producer and
        // never consumes.)
        const uint32_t drainS = loops < CA_S_RING ? loops : CA_S_RING;
        for (uint32_t k = 0; k < drainS; ++k) {
            WaitSFree();
        }

        // PV_FREE mirrors S_FREE: AIV produces one per beat, AIC consumes only beyond the
        // PV ring depth, and the tail makes up the shortfall to keep the count conserved
        // across tasks (online: PV enters UB per beat and O_run lives on the AIV side, so
        // there is no O delivery / O_READY / O_FREE at task end anymore).
        const uint32_t drainPV = loops < CA_PV_RING ? loops : CA_PV_RING;
        for (uint32_t k = 0; k < drainPV; ++k) {
            WaitPvFree();
        }
    }

    // ---- AIC cross-core handshake (mode 4 intra block, ids split per sub; see
    // cross_attention_common.h) ----
    __aicore__ inline void NotifySReady()
    {
        CrossCoreSetFlag<4, PIPE_FIX>(CA_FLAG_S_READY);
        CrossCoreSetFlag<4, PIPE_FIX>(CA_FLAG_S_READY + CA_FLAG_SUB_STRIDE);
    }

    __aicore__ inline void NotifyPvReady()
    {
        CrossCoreSetFlag<4, PIPE_FIX>(CA_FLAG_PV_READY);
        CrossCoreSetFlag<4, PIPE_FIX>(CA_FLAG_PV_READY + CA_FLAG_SUB_STRIDE);
    }

    __aicore__ inline void NotifyPFree()
    {
        CrossCoreSetFlag<4, PIPE_MTE1>(CA_FLAG_P_FREE);
        CrossCoreSetFlag<4, PIPE_MTE1>(CA_FLAG_P_FREE + CA_FLAG_SUB_STRIDE);
    }

    __aicore__ inline void WaitPReady()
    {
        // Kept on the default PIPE_S (scalar): under the CV-direct path these waits only
        // order "P written / read", and moving them to PIPE_MTE1 measured deadlocks on
        // multi-beat shapes, so stay on the default.
        CrossCoreWaitFlag<4>(CA_FLAG_P_READY);
        CrossCoreWaitFlag<4>(CA_FLAG_P_READY + CA_FLAG_SUB_STRIDE);
    }

    __aicore__ inline void WaitPFree()
    {
        CrossCoreWaitFlag<4>(CA_FLAG_P_FREE);
        CrossCoreWaitFlag<4>(CA_FLAG_P_FREE + CA_FLAG_SUB_STRIDE);
    }

    __aicore__ inline void WaitPvFree()
    {
        CrossCoreWaitFlag<4>(CA_FLAG_PV_FREE);
        CrossCoreWaitFlag<4>(CA_FLAG_PV_FREE + CA_FLAG_SUB_STRIDE);
    }

    // AIV finished reading the S ring slot (one credit per sub)
    __aicore__ inline void WaitSFree()
    {
        CrossCoreWaitFlag<4>(CA_FLAG_S_FREE);
        CrossCoreWaitFlag<4>(CA_FLAG_S_FREE + CA_FLAG_SUB_STRIDE);
    }

    __aicore__ inline uint64_t KVElemBase(const CaTaskDesc& d, uint32_t beat)
    {
        // F1: one block-table window load per task instead of a __gm__ scalar GetValue
        // per beat (the old path re-read maxNumBlocksPerBatch/blockSize/kvHeads/headDim
        // plus the row every call). kSeg==1 shapes (the tuning set after F2) fill an
        // 8-row window on first use of each task; window overflow falls back to the
        // direct read. kSeg>1 keeps the original per-call read exactly.
        int32_t physBlock;
        if (tc_.kSeg == 1u) {
            if (d.winGen != winGen_) {
                winGen_ = d.winGen;
                winN_ = (d.kvLoops < CA_BT_WIN) ? d.kvLoops : CA_BT_WIN;
                const int64_t rowBase = static_cast<int64_t>(d.batchIdx) * tc_.maxBlocks + d.segStartBlock;
                for (uint32_t i = 0; i < winN_; ++i) {
                    physWin_[i] = btGm_.GetValue(rowBase + static_cast<int64_t>(i));
                }
            }
            const uint32_t logicalBlock = d.segStartBlock + beat;
            physBlock = (beat < winN_)
                            ? physWin_[beat]
                            : btGm_.GetValue(static_cast<int64_t>(d.batchIdx) * tc_.maxBlocks + logicalBlock);
        } else {
            const uint32_t logicalBlock = d.segStartBlock + beat;
            physBlock =
                btGm_.GetValue(static_cast<int64_t>(d.batchIdx) * tc_.maxBlocks + logicalBlock);
        }
        uint64_t off = static_cast<uint64_t>(physBlock) * tc_.blockSize * tc_.kvHeads * tc_.headDim;
        off += static_cast<uint64_t>(d.kvHeadIdx) * tc_.headDim;
        return off;
    }

    __aicore__ inline void BuildKV(const CaTaskDesc& d, uint32_t beat, LocalTensor<T>& b1, GlobalTensor<T>& src,
                                   bool vPanel = false)
    {
        const uint64_t off = KVElemBase(d, beat);
        // F3/F4: the tail beat never leaves uninitialized bytes in the panels.
        // K trims to the exact valid rows (kSeg==1 only, as before): its straddling
        // S columns are masked to CA_MINV before softmax, so the pad and stale-row
        // content cannot reach P. V cannot just trim: PV sums all CA_KV_TILE lanes
        // and an exact-zero P column only kills a lane when the V row is finite
        // (0 * NaN = NaN), and L1 is uninitialized SRAM with no zeroing pass in
        // this kernel -- a first-touch slot can hold any bit pattern. So the V tail
        // copies the exact valid rows and then duplicates the beat's own leading
        // rows across every remaining row up to CA_KV_TILE (all finite KV data).
        uint32_t nValue = CA_KV_TILE;
        const bool tail = (beat + 1u) * tc_.kvTile > d.segValid;
        if (tail && (vPanel || tc_.kSeg == 1u)) {
            nValue = d.segValid - beat * tc_.kvTile;
        }
        Nd2NzParams nd;
        nd.ndNum = 1;
        nd.nValue = static_cast<uint16_t>(nValue);
        nd.dValue = CA_HEAD_DIM;
        nd.srcNdMatrixStride = 0;
        nd.srcDValue = tc_.kvHeads * tc_.headDim;
        nd.dstNzC0Stride = CA_KV_TILE;
        nd.dstNzNStride = 1;
        nd.dstNzMatrixStride = 0;
        DataCopy(b1, src[off], nd);
        if (tail && vPanel) {
            // One descriptor fills rows [nValue, 128): q = min(nValue, 16) rows are
            // re-read per matrix (srcNdMatrixStride = 0) and laid down contiguously; a
            // second descriptor covers the < q remainder. dstNzMatrixStride is counted
            // in elements (the hardware does matrixStride * sizeof(T) / 32, unlike the
            // C0/N strides which are passed through as C0 blocks -- same split BuildQ
            // uses with dstNzMatrixStride = g * CA_C0), so advancing a matrix by q rows
            // needs q * CA_C0 here. The duplicates all come from valid rows, so no GM
            // read crosses segValid and no PV lane can ever see a stale L1 row.
            const uint32_t fill = CA_KV_TILE - nValue;
            const uint32_t q = (nValue < CA_BLOCK_CUBE) ? nValue : CA_BLOCK_CUBE;
            Nd2NzParams nf = nd;
            nf.dstNzMatrixStride = static_cast<uint32_t>(q) * CA_C0;
            nf.nValue = static_cast<uint16_t>(q);
            uint32_t dst = nValue * CA_C0;
            if (fill >= q) {
                nf.ndNum = static_cast<uint16_t>(fill / q);
                DataCopy(b1[dst], src[off], nf);
                dst += (fill / q) * q * CA_C0;
            }
            if ((fill % q) != 0u) {
                nf.ndNum = 1;
                nf.nValue = static_cast<uint16_t>(fill % q);
                DataCopy(b1[dst], src[off], nf);
            }
        }
    }

    // The A panel has two L1 layouts, decided by whether rows is divisible by
    // CA_BLOCK_CUBE:
    //   interleaved (rows%16==0): treat the whole panel as one big NZ matrix, fractal
    //     order k_block*nbCount+m_block. Nd2Nz dstNzC0Stride = rows (d-direction block
    //     stride = rows x 32B), one descriptor moves the entire panel -- MTE2's bottleneck
    //     is the descriptor count (measured ~0.131 us each, independent of bytes), so this
    //     is the cheapest.
    //   blocked (tail, rows%16!=0): move per 16-row block contiguously, dstNzC0Stride=16
    //     inside each block. When rows is not a multiple of 16 the d-direction stride
    //     would land mid-fractal, so only this layout works.
    static constexpr bool CaInterleaved(uint32_t rows)
    {
        return (rows % CA_BLOCK_CUBE) == 0u;
    }

    __aicore__ inline void BuildQ(const CaTaskDesc& d, LocalTensor<T>& a1)
    {
        const uint32_t g = d.g;
        if (CaInterleaved(d.rows)) {
            // One q row's g heads are contiguous in GM (intra-row stride headDim) and q
            // rows are spaced by qHeads*headDim; in the whole-panel NZ layout on L1 each
            // matrix p starts at row p*g with a uniform inter-matrix stride g*C0.
            Nd2NzParams nd;
            nd.ndNum = static_cast<uint16_t>(d.nQ);
            nd.nValue = static_cast<uint16_t>(g);
            nd.dValue = CA_HEAD_DIM;
            nd.srcNdMatrixStride = static_cast<uint64_t>(tiling_->qHeads) * tiling_->headDim;
            nd.srcDValue = CA_HEAD_DIM;
            nd.dstNzC0Stride = static_cast<uint16_t>(d.rows);
            nd.dstNzNStride = 1;
            nd.dstNzMatrixStride = g * CA_C0;
            DataCopy(a1, qGm_[d.qHeadBase], nd);
            return;
        }
        // Rows must be packed contiguously (row = p * g + h) to match OutputElem; a group may
        // straddle a 16-row block, hence the split copies below.
        for (uint32_t p = 0; p < d.nQ; ++p) {
            uint32_t row = p * g;
            uint32_t hDone = 0u;
            while (hDone < g) {
                const uint32_t blk = row / CA_BLOCK_CUBE;
                const uint32_t pos = row % CA_BLOCK_CUBE;
                const uint32_t left = g - hDone;
                const uint32_t fit = CA_BLOCK_CUBE - pos;
                const uint32_t cnt = (left < fit) ? left : fit;
                Nd2NzParams nd;
                nd.ndNum = 1;
                nd.nValue = static_cast<uint16_t>(cnt);
                nd.dValue = CA_HEAD_DIM;
                nd.srcNdMatrixStride = 0;
                nd.srcDValue = CA_HEAD_DIM;
                nd.dstNzC0Stride = CA_BLOCK_CUBE;
                nd.dstNzNStride = 1;
                nd.dstNzMatrixStride = 0;
                const uint32_t dst = blk * CA_BLOCK_CUBE * CA_HEAD_DIM + pos * CA_C0;
                const uint64_t off = d.qHeadBase +
                    (static_cast<uint64_t>(p) * tiling_->qHeads + hDone) * tiling_->headDim;
                DataCopy(a1[dst], qGm_[off], nd);
                row += cnt;
                hDone += cnt;
            }
        }
    }

    // Whole-panel identity move: the interleaved L1 panel (Nd2Nz dstNzC0Stride = rows) is
    // byte-identical to the L0A Zn layout, so one Mmad with M = rows needs a single
    // descriptor: mStep = all m blocks, kStep = 8 k fractals, src/dst stride across k
    // fractals both nbCount. Differs from SplitA(interleaved=true) only at the
    // destination, which flattens each 16-row block for per-block Mmad.
    __aicore__ inline void SplitAWhole(LocalTensor<T>& a2, LocalTensor<T>& a1, uint32_t nbCount)
    {
        LoadData2DParamsV2 ld;
        ld.mStartPosition = 0;
        ld.kStartPosition = 0;
        ld.mStep = static_cast<uint16_t>(nbCount);
        ld.kStep = CA_HEAD_DIM / CA_C0;
        ld.srcStride = static_cast<int32_t>(nbCount);
        ld.dstStride = static_cast<uint16_t>(nbCount);
        ld.ifTranspose = false;
        LoadData(a2, a1, ld);
    }

    __aicore__ inline void SplitA(LocalTensor<T>& a2, LocalTensor<T>& a1, uint32_t nbCount, bool interleaved)
    {
        // One L1->L0A move per 16-row block: the destination is contiguous under both
        // layouts (dstStride=1); the source, when interleaved, has the 8 k fractals of the
        // same m block spaced nbCount fractals apart.
        LoadData2DParamsV2 ld;
        ld.mStartPosition = 0;
        ld.kStartPosition = 0;
        ld.mStep = 1;
        ld.kStep = CA_HEAD_DIM / CA_C0;
        ld.srcStride = static_cast<int32_t>(interleaved ? nbCount : 1u);
        ld.dstStride = 1;
        ld.ifTranspose = false;
        for (uint32_t nb = 0; nb < nbCount; ++nb) {
            const uint32_t src = interleaved ? (nb * CA_BLOCK_CUBE * CA_C0) : (nb * CA_BLOCK_CUBE * CA_HEAD_DIM);
            const uint32_t dst = nb * CA_BLOCK_CUBE * CA_HEAD_DIM;
            LoadData(a2[dst], a1[src], ld);
        }
    }

    // K stored into L1 in (kv, hd) row-major already equals the (K=hd, N=kv) Zn layout, so
    // move it directly
    __aicore__ inline void SplitBForQk(LocalTensor<T>& b2, LocalTensor<T>& b1)
    {
        LoadData2DParams ld;
        ld.repeatTimes = (CA_KV_TILE / CA_BLOCK_CUBE) * (CA_HEAD_DIM / CA_C0);
        ld.srcStride = 1;
        ld.dstGap = 0;
        ld.ifTranspose = false;
        LoadData(b2, b1, ld);
    }

    // V is (K=kv, N=hd) row-major and needs an in-flight Nz -> Zn transpose
    __aicore__ inline void SplitBForPv(LocalTensor<T>& b2, LocalTensor<T>& b1)
    {
        constexpr uint32_t dstOffset = (CA_HEAD_DIM / CA_BLOCK_CUBE) * CA_BLOCK_CUBE * CA_C0;
        constexpr uint32_t srcOffset = CA_BLOCK_CUBE * CA_C0;
        LoadData2dTransposeParams ld;
        ld.startIndex = 0;
        ld.repeatTimes = CA_HEAD_DIM / CA_C0;
        ld.srcStride = CA_HEAD_DIM / CA_BLOCK_CUBE;
        ld.dstGap = 0;
        ld.dstFracGap = 0;
        for (uint32_t i = 0; i < CA_KV_TILE / CA_BLOCK_CUBE; ++i) {
            LoadDataWithTranspose(b2[i * dstOffset], b1[i * srcOffset], ld);
        }
    }

    // ---- cross-beat reverse dependencies (AIC-internal L1 / L0 reuse) ----
    // The L0B slot pair is shared by the QK K panel and the PV V panel, alternating by
    // global beat parity (l0Slot_): the next beat can do its L1->L0 move into the other
    // slot without waiting for this beat's Mmad, hiding MTE1 inside Mmad. L0A's P panel is
    // double-slotted the same way; the Q panel is loaded once per task and produces no
    // intra-beat A dependency. Only EVENT_ID0..3 are exported as symbols; 4..7 use integer
    // literals (8 hardware event ids per type)
    static constexpr int32_t CA_L0B_S0 = EVENT_ID2;
    static constexpr int32_t CA_L0B_S1 = EVENT_ID3;
    static constexpr int32_t CA_PV_A_S0 = EVENT_ID0;
    static constexpr int32_t CA_PV_A_S1 = EVENT_ID1;
    static constexpr int32_t CA_L1_Q = 4;      // Q's L1 panel (once per task)

    // Two dependency families for the L1 ring slots, 8 ids each. MTE2_MTE1: Q 0 /
    // V 1~2 / K 4~7; MTE1_MTE2: KFree 0,5,6,7 / VFree 1,2 / Q 4.
    // P travels the A5 CV channel (AIV's MTE3 writes L1 directly) instead of an AIC MTE2
    // copy, freeing id 3.
    //   MTE1_MTE2 (slot-overwritable credit; producer sets it when MTE1 finishes reading,
    //   consumer sets it before the MTE2 move-in)
    static constexpr int32_t KFreeId(uint32_t slot)
    {
        return (slot == 0u) ? 5 : ((slot == 1u) ? 6 : ((slot == 2u) ? 7 : 0));
    }
    static constexpr int32_t VFreeId(uint32_t slot) { return 1 + static_cast<int32_t>(slot); }
    //   MTE2_MTE1 (this beat's copy landed in L1; ED0 is reserved for the Q immediate
    //   barrier)
    static constexpr int32_t KCopyId(uint32_t slot) { return 4 + static_cast<int32_t>(slot); }
    static constexpr int32_t VCopyId(uint32_t slot) { return 1 + static_cast<int32_t>(slot); }

    static constexpr uint32_t KL1Off(uint32_t beat)
    {
        return CA_B1_ADDR_Q + (beat % CA_K_L1_SLOTS) * CA_K_SLOT_BYTES;
    }
    static constexpr uint32_t VL1Off(uint32_t beat)
    {
        return CA_B1_ADDR_P + (beat % CA_V_L1_SLOTS) * CA_V_SLOT_BYTES;
    }

    __aicore__ inline void PrimeBeatFlags()
    {
        SetFlag<HardEvent::MTE1_MTE2>(CA_L1_Q);
        // S L0C dual-slot credit: QkBeat waits each beat for "the previous fixpipe read
        // the same slot"; the first credit is primed here
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        // PV L0C dual-slot credit: PvBeat waits each beat for "the previous PV fixpipe
        // read the same slot"; primed here for the first beat
        SetFlag<HardEvent::FIX_M>(EVENT_ID1);
        // One "overwritable" credit per K / V L1 slot, consumed by each task's first
        // prefetch window; K/V set+consume exactly once per beat, so credits stay
        // conserved across tasks (see RunTask / PvBeat).
        for (uint32_t s = 0; s < CA_K_L1_SLOTS; ++s) {
            SetFlag<HardEvent::MTE1_MTE2>(KFreeId(s));
        }
        for (uint32_t s = 0; s < CA_V_L1_SLOTS; ++s) {
            SetFlag<HardEvent::MTE1_MTE2>(VFreeId(s));
        }
        SetFlag<HardEvent::M_MTE1>(CA_L0B_S0);
        SetFlag<HardEvent::M_MTE1>(CA_L0B_S1);
        SetFlag<HardEvent::M_MTE1>(CA_PV_A_S0);
        SetFlag<HardEvent::M_MTE1>(CA_PV_A_S1);
    }

    static constexpr int32_t L0BSlotId(uint32_t slot) { return (slot == 0u) ? CA_L0B_S0 : CA_L0B_S1; }
    static constexpr int32_t PvASlotId(uint32_t slot) { return (slot == 0u) ? CA_PV_A_S0 : CA_PV_A_S1; }

    // S ring slot (the two AIV subs use identical byte offsets; their physical UB regions
    // are independent)
    __aicore__ inline uint32_t UbSlot(uint32_t ring, uint32_t slotBytes) const
    {
        return CA_UB_S + (ring % CA_S_RING) * slotBytes;
    }

    // ---- front prefetch (issue only, never wait) ----
    // Shared by cold start and cross-task prefetch: issue Q into L1 and the first K
    // window into the L1 ring slots with no compute-waiting barriers inserted. The former
    // overlaps Q's GM latency with K's; the latter moves the whole GM latency under the
    // previous task's PV. withV is true only at cold start: across tasks all
    // CA_V_L1_SLOTS V slots are still held by this task's tail PV beats.
    __aicore__ inline void PrefetchFront(const CaTaskDesc& d, bool withV)
    {
        LocalTensor<T> a1(TPosition::A1, CA_A1_ADDR_Q, CA_A_ELEMS);
        WaitFlag<HardEvent::MTE1_MTE2>(CA_L1_Q);
        BuildQ(d, a1);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        const uint32_t hi = (d.kvLoops < CA_S_RING) ? d.kvLoops : CA_S_RING;
        for (uint32_t i = 0; i < hi; ++i) {
            const uint32_t ks = i % CA_K_L1_SLOTS;
            WaitFlag<HardEvent::MTE1_MTE2>(KFreeId(ks));
            LocalTensor<T> b1(TPosition::B1, KL1Off(i), CA_B_ELEMS);
            BuildKV(d, i, b1, kGm_);
            SetFlag<HardEvent::MTE2_MTE1>(KCopyId(ks));
        }
        if (withV) {
            PrefetchVHead(d);
        }
    }

    // Single-beat K prefetch: right after each issued QK in the rolling schedule, refill
    // beat +CA_S_RING. Call sites must immediately follow QkBeat -- the slot's
    // MTE1_MTE2 credit was just returned by that SplitB.
    __aicore__ inline void PrefetchK(const CaTaskDesc& d, uint32_t beat)
    {
        const uint32_t ks = beat % CA_K_L1_SLOTS;
        WaitFlag<HardEvent::MTE1_MTE2>(KFreeId(ks));
        LocalTensor<T> b1(TPosition::B1, KL1Off(beat), CA_B_ELEMS);
        BuildKV(d, beat, b1, kGm_);
        SetFlag<HardEvent::MTE2_MTE1>(KCopyId(ks));
    }

    // V first window: fill all CA_V_L1_SLOTS beats at once at the task head; afterwards
    // PvBeat rolls the prefetch one beat at a time
    __aicore__ inline void PrefetchVHead(const CaTaskDesc& d)
    {
        const uint32_t vn = (d.kvLoops < CA_V_L1_SLOTS) ? d.kvLoops : CA_V_L1_SLOTS;
        for (uint32_t i = 0; i < vn; ++i) {
            const uint32_t vs = i % CA_V_L1_SLOTS;
            WaitFlag<HardEvent::MTE1_MTE2>(VFreeId(vs));
            LocalTensor<T> b1(TPosition::B1, VL1Off(i), CA_B_ELEMS);
            BuildKV(d, i, b1, vGm_, true);
            SetFlag<HardEvent::MTE2_MTE1>(VCopyId(vs));
        }
        vHead_ = true;
    }

    // Task head: wait for Q to land in L1 (front prefetch already issued it), then switch
    // into L0A; every later beat reuses the Q panel.
    __aicore__ inline void PrepQ(const CaTaskDesc& d)
    {
        LocalTensor<T> a1(TPosition::A1, CA_A1_ADDR_Q, CA_A_ELEMS);
        LocalTensor<T> a2(TPosition::A2, CA_A2_ADDR_Q, CA_A_ELEMS);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        const uint32_t nbCount = CaCeilDiv(d.rows, CA_BLOCK_CUBE);
        if ((d.rows % CA_BLOCK_CUBE == 0u) && (nbCount > 1u)) {
            // Paired with QkBeat's big-M form: move the interleaved L1 panel into L0A as-is
            SplitAWhole(a2, a1, nbCount);
        } else {
            SplitA(a2, a1, nbCount, CaInterleaved(d.rows));
        }
        SetFlag<HardEvent::MTE1_MTE2>(CA_L1_Q);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
    }

    __aicore__ inline void QkBeat(const CaTaskDesc& d, uint32_t beat)
    {
        const uint32_t slot = l0Slot_;
        const uint32_t ks = beat % CA_K_L1_SLOTS;
        LocalTensor<T> b1(TPosition::B1, KL1Off(beat), CA_B_ELEMS);
        LocalTensor<T> a2(TPosition::A2, CA_A2_ADDR_Q, CA_A_ELEMS);
        LocalTensor<T> b2(TPosition::B2, slot * CA_B2_SLOT_BYTES, CA_B_ELEMS);
        LocalTensor<float> co1(TPosition::CO1, CA_CO1_ADDR_Q + (beat & 1u) * CA_CO1_S_SLOT_BYTES,
                               CA_MAX_R * CA_HEAD_DIM);

        // This beat's K was already issued in RunTask's prefetch window; only wait for the
        // L1 landing here -- MTE2 has long run ahead of the current beat.
        WaitFlag<HardEvent::MTE2_MTE1>(KCopyId(ks));

        // The L0B slot can be overwritten only after its previous Mmad finished reading
        WaitFlag<HardEvent::M_MTE1>(L0BSlotId(slot));
        SplitBForQk(b2, b1);
        SetFlag<HardEvent::MTE1_MTE2>(KFreeId(ks));
        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);

        // S uses two L0C slots by beat parity: this beat's Mmad only waits for beat-2's
        // fixpipe readout of the same slot. With one slot, every beat had to wait for its
        // own fixpipe to drain S into UB before the next Mmad (a fixed 0.29 us bubble per
        // beat measured); the dual slot pushes the wait two beats back and the bubble
        // disappeared in measurement.
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        const uint32_t nbCount = CaCeilDiv(d.rows, CA_BLOCK_CUBE);
        // When rows is a multiple of 16 with more than one block, treat the whole A panel
        // as one big NZ matrix and compute it with a single Mmad: each beat's 8 m=16 Mmad
        // issues carry only 32 cycles of math but measure 49 cycles per issue (profile:
        // aic_mac_time 11.86 us / 438 issues), so the fragmented issue overhead eats ~1/3.
        // The tail block (rows not a multiple of 16) still falls back to per-block Mmad,
        // where L0C holds parallel 16-row tiles.
        const bool bigM = (d.rows % CA_BLOCK_CUBE == 0u) && (nbCount > 1u);
        MmadParams mp;
        mp.m = static_cast<uint16_t>(bigM ? d.rows : CA_BLOCK_CUBE);
        mp.n = static_cast<uint16_t>(CA_KV_TILE);
        mp.k = static_cast<uint16_t>(CA_HEAD_DIM);
        if (bigM) {
            mp.cmatrixInitVal = true;
            Mmad(co1, a2, b2, mp);
        } else {
            for (uint32_t nb = 0; nb < nbCount; ++nb) {
                mp.cmatrixInitVal = true;
                Mmad(co1[nb * CA_BLOCK_CUBE * CA_HEAD_DIM], a2[nb * CA_BLOCK_CUBE * CA_HEAD_DIM], b2, mp);
            }
        }
        SetFlag<HardEvent::M_MTE1>(L0BSlotId(slot));
        l0Slot_ ^= 1u;
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

        // S goes from L0C straight into the two AIV subs' UB: deliver by sub row range;
        // subBlockId picks the target UB. The ranges match AIV-side CaSubBegin/CaSubRows
        // exactly and are 16-row aligned.
        const uint32_t ubOff = UbSlot(beat, CA_S_SLOT_BYTES);
        for (uint32_t sub = 0; sub < 2u; ++sub) {
            const uint32_t nRows = CaSubRows(d.rows, sub);
            if (nRows == 0u) {
                continue;
            }
            const uint32_t begin = CaSubBegin(d.rows, sub);
            LocalTensor<float> dst(TPosition::VECCALC, ubOff, CA_UB_ROWS * CA_HEAD_DIM);
            if (bigM) {
                // Big M: L0C holds one rows x 128 NZ matrix with C0 stride = rows, so a
                // single Fixpipe per sub suffices
                FixpipeWide(dst, co1, begin, nRows, sub, CA_KV_TILE, d.rows);
            } else {
                FixpipeRows(dst, co1, begin, nRows, sub, CA_KV_TILE);
            }
        }
        // Return the credit without waiting: the slot's next user is beat+2's Mmad, which
        // will wait there.
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
    }

    __aicore__ inline void PvBeat(const CaTaskDesc& d, uint32_t beat)
    {
        const uint32_t a1Off = CA_A1_ADDR_P + (pSeq_ % CA_P_RING) * CA_P_SLOT_BYTES;
        const uint32_t slot = l0Slot_;
        const uint32_t aslot = pvASlot_;
        const uint32_t vs = beat % CA_V_L1_SLOTS;
        LocalTensor<T> a1(TPosition::A1, a1Off, CA_A_ELEMS);
        LocalTensor<T> b1(TPosition::B1, VL1Off(beat), CA_B_ELEMS);
        LocalTensor<T> a2(TPosition::A2, CA_A2_ADDR_P + aslot * CA_A2_P_SLOT_BYTES, CA_A_ELEMS);
        LocalTensor<T> b2(TPosition::B2, slot * CA_B2_SLOT_BYTES, CA_B_ELEMS);
        LocalTensor<float> co1(TPosition::CO1, CA_CO1_ADDR_P + (pSeq_ & 1u) * CA_CO1_P_SLOT_BYTES,
                               CA_MAX_R * CA_HEAD_DIM);
        // P was written by AIV through the A5 CV channel directly into the L1 A1 ring
        // slot, each sub writing its own rows. There is no GM read-back or Nd2Nz on the
        // AIC side: once P_READY arrives, L1 already holds the fractal order L0A needs.
        // The free L0A P slot guarantees Mmad(beat-2) finished, and SplitA is ordered on
        // MTE1, so SplitA(beat-4) must have completed -- the L1 P slot
        // (beat%CA_P_RING) can be safely overwritten.
        WaitFlag<HardEvent::M_MTE1>(PvASlotId(aslot));

        // This beat's V was placed into L1 by the prefetch CA_V_L1_SLOTS beats back (or
        // the task-head window)
        WaitFlag<HardEvent::MTE2_MTE1>(VCopyId(vs));

        WaitFlag<HardEvent::M_MTE1>(L0BSlotId(slot));
        SplitBForPv(b2, b1);
        // Return this slot's credit and immediately spend it on the beat+CA_V_L1_SLOTS
        // prefetch: that beat uses exactly this slot, MTE1 has finished reading it, so
        // overwriting is safe.
        SetFlag<HardEvent::MTE1_MTE2>(VFreeId(vs));
        const uint32_t pf = beat + CA_V_L1_SLOTS;
        if (pf < loops_) {
            WaitFlag<HardEvent::MTE1_MTE2>(VFreeId(vs));
            BuildKV(d, pf, b1, vGm_, true);
            SetFlag<HardEvent::MTE2_MTE1>(VCopyId(vs));
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);

        // This beat's P was written by AIV into the L1 ring slot via CV; both subs must
        // finish before reading. Deferring the wait until just before SplitA hides AIV's
        // latency under this beat's V move / SplitB.
        WaitPReady();
        const uint32_t nbCount = CaCeilDiv(d.rows, CA_BLOCK_CUBE);
        // P's L1 layout follows QK's Q with two variants:
        //   when rows is a multiple of 16 with several blocks, use the whole-panel
        //   interleaved layout (C0 stride = rows) with SplitAWhole's identity move and a
        //   single Mmad(m=rows), matching QK's big-M form;
        //   the tail block (rows%16 != 0) or a single block keeps the 16-row blocked
        //   layout (block base nb*16*128, intra-block C0 stride 16), byte-identical to
        //   CopyPToL1's write form and to the old GM round-trip Nd2Nz output.
        const bool wideP = (d.rows % CA_BLOCK_CUBE == 0u) && (nbCount > 1u);
        if (wideP) {
            SplitAWhole(a2, a1, nbCount);
        } else {
            SplitA(a2, a1, nbCount, false);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        // The P L1 slot has been copied into L0A; return the credit so AIV can overwrite
        // it (CA_P_RING deep)
        NotifyPFree();

        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);

        // Online: this beat's PV occupies its own L0C slot (parity double buffer by
        // pSeq_, same shape as QK's S) with no cross-beat accumulation. The slot can be
        // overwritten only after the previous occupant's Mmad fixpipe has read it
        // (FIX_M credit).
        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        // One shared V panel serves all 16-row blocks; cmatrixInitVal=true every beat, so
        // the output is exactly this beat's PV
        MmadParams mp;
        mp.m = static_cast<uint16_t>(wideP ? d.rows : CA_BLOCK_CUBE);
        mp.n = static_cast<uint16_t>(CA_KV_TILE);
        mp.k = static_cast<uint16_t>(CA_HEAD_DIM);
        if (wideP) {
            // Big M: a single Mmad emits the whole rows x 128; PV is a complete NZ matrix
            // in L0C (C0 stride = rows)
            mp.cmatrixInitVal = true;
            Mmad(co1, a2, b2, mp);
        } else {
            for (uint32_t nb = 0; nb < nbCount; ++nb) {
                mp.cmatrixInitVal = true;
                Mmad(co1[nb * CA_BLOCK_CUBE * CA_HEAD_DIM], a2[nb * CA_BLOCK_CUBE * CA_HEAD_DIM], b2, mp);
            }
        }
        SetFlag<HardEvent::M_MTE1>(L0BSlotId(slot));
        SetFlag<HardEvent::M_MTE1>(PvASlotId(aslot));
        // Self-paired M_FIX barrier: this beat's Mmad must land before fixpipe reads it
        // (same trick as QkBeat's EVENT_ID0)
        SetFlag<HardEvent::M_FIX>(EVENT_ID1);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID1);

        // This beat's PV goes from L0C straight into each AIV sub's UB ring slot (PV_READY
        // drives, PV_FREE returns credits per sub; the AIV of an empty row range still
        // consumes/returns normally, so the pairing never skews)
        if (beat >= CA_PV_RING) {
            WaitPvFree();
        }
        const uint32_t pvUbOff = CA_UB_PV + (pSeq_ % CA_PV_RING) * CA_PV_SLOT_BYTES;
        for (uint32_t sub = 0; sub < 2u; ++sub) {
            const uint32_t nRows = CaSubRows(d.rows, sub);
            if (nRows == 0u) {
                continue;
            }
            const uint32_t begin = CaSubBegin(d.rows, sub);
            LocalTensor<float> dst(TPosition::VECCALC, pvUbOff, CA_UB_ROWS * CA_HEAD_DIM);
            // Same condition as wideP: the big-M single-Mmad PV is a full NZ matrix in L0C
            if (wideP) {
                FixpipeWide(dst, co1, begin, nRows, sub, CA_HEAD_DIM, d.rows);
            } else {
                FixpipeRows(dst, co1, begin, nRows, sub, CA_HEAD_DIM);
            }
        }
        NotifyPvReady();
        // Return the credit without waiting: the slot's next user is the Mmad at
        // pSeq_+2, which waits there
        SetFlag<HardEvent::FIX_M>(EVENT_ID1);
        l0Slot_ ^= 1u;
        pvASlot_ ^= 1u;
        ++pSeq_;
    }

    // In the per-block path each 16-row block in L0C is the result of an independent Mmad,
    // sitting as parallel 16x128 tiles rather than one 32x128 NZ matrix. A Fixpipe reading
    // mSize rows strides by m1 within a matrix, so mSize>16 would read across tiles
    // (symptom: the second 16-row chunk of every 32 rows is wrong). Hence deliver per
    // 16-row block. The big-M single-Mmad path uses FixpipeWide below (L0C is a complete
    // NZ matrix, C0 stride = M).
    __aicore__ inline void FixpipeRows(LocalTensor<float> dst, LocalTensor<float> co1, uint32_t begin,
                                       uint32_t nRows, uint32_t sub, uint32_t nSize)
    {
        for (uint32_t off = 0; off < nRows; off += CA_BLOCK_CUBE) {
            const uint32_t rowsThis = (nRows - off < CA_BLOCK_CUBE) ? (nRows - off) : CA_BLOCK_CUBE;
            FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> fp;
            fp.mSize = static_cast<uint16_t>(rowsThis);
            fp.nSize = static_cast<uint16_t>(nSize);
            fp.srcStride = static_cast<uint16_t>(CA_BLOCK_CUBE);
            fp.dstStride = nSize;
            fp.subBlockId = (sub != 0u);
            Fixpipe<float, float, CA_CFG_ROW_MAJOR_UB>(dst[off * nSize], co1[(begin + off) * nSize], fp);
        }
    }

    // Big-M path: one Mmad computes the full rows x nSize NZ matrix, so L0C's C0 stride is
    // mStride(=M). Each sub issues a single Fixpipe whose start address is "row begin in
    // the first n fractal" = begin*C0.
    __aicore__ inline void FixpipeWide(LocalTensor<float> dst, LocalTensor<float> co1, uint32_t begin,
                                       uint32_t nRows, uint32_t sub, uint32_t nSize, uint32_t mStride)
    {
        FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> fp;
        fp.mSize = static_cast<uint16_t>(nRows);
        fp.nSize = static_cast<uint16_t>(nSize);
        fp.srcStride = static_cast<uint16_t>(mStride);
        fp.dstStride = nSize;
        fp.subBlockId = (sub != 0u);
        Fixpipe<float, float, CA_CFG_ROW_MAJOR_UB>(dst, co1[begin * CA_C0], fp);
    }

    // No O delivery at task end: under the online scheme O_run is merged per beat in the
    // AIV's UB (see OUpdateBeat), the L0C PV slots are drained by fixpipe per beat, and
    // only the PV_FREE credit top-up remains at the task boundary (see RunTask).

    const __gm__ CrossAttentionTilingData* tiling_;
    GlobalTensor<T> qGm_;
    GlobalTensor<T> kGm_;
    GlobalTensor<T> vGm_;
    GlobalTensor<int32_t> btGm_;
    GlobalTensor<int64_t> lensGm_;
    uint32_t coreIdx_;
    uint32_t l0Slot_;  // shared L0B slot pointer (alternates across QK/PV)
    uint32_t pvASlot_; // double-slot pointer of the P panel in L0A
    uint32_t loops_;   // KV beat count of the current task (V rolling prefetch bound)
    bool vHead_;       // this task's V head window already issued via PrefetchFront
    uint32_t effSeg_;  // effective segment count derived from actual kvLen (1 = no merge)
    // P's L1 ring slot number must use the global beat counter continuing across tasks,
    // mirroring AIV's pUbSeq_: with a per-task beat index, single-beat tasks would always
    // use slot 0 while the P_FREE wait condition beat >= CA_P_RING never fires across
    // tasks -- AIV would overwrite the previous task's P before AIC reads it (symptom:
    // minimal-kv single-beat shapes were wrong the worst).
    uint32_t pSeq_ = 0u;
};

// ---------------------------------------------------------------------------
// AIV: softmax / normalization / merge
// ---------------------------------------------------------------------------
template <typename T>
class CrossAttentionAiv {
public:
    __aicore__ inline void Init(const __gm__ CrossAttentionTilingData* t, __gm__ uint8_t* attnOut,
                                __gm__ uint8_t* actualKvLens, __gm__ uint8_t* workspace)
    {
        tiling_ = t;
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(attnOut));
        lensGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(actualKvLens));
        mergeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
        coreIdx_ = GetBlockIdx() >> 1;
        subIdx_ = GetSubBlockIdx();
        // Scalar tiling values are read once into scalar registers at Init: taking a GM
        // value directly as a vector instruction's scalar operand is unreliable
        scaleV_ = t->scaleValue;
        begin_ = 0u;
        nRows_ = 0u;
        pUbSeq_ = 0u;
        effSeg_ = CaEffSeg(t, lensGm_);
    }

    __aicore__ inline void Process()
    {
        for (uint32_t taskIdx = coreIdx_; taskIdx < tiling_->totalTaskNum; taskIdx += tiling_->usedCoreNum) {
            CaTaskDesc d;
            ParseTask(tiling_, taskIdx, lensGm_, d);
            if (d.kvLoops == 0) {
                // The m/l area is partitioned per sub; each sub writes its own region, so
                // sub0 alone must not write it
                if (effSeg_ > 1u) {
                    WriteSentinelSlot(taskIdx, d);
                }
                continue;
            }
            RunTask(d);
        }

        if (effSeg_ > 1u) {
            // Paired with the AIC side: the AIC+AIV global barrier guarantees every
            // core's merge slots have landed
            AscendC::SyncAll<false>();
            for (uint32_t taskIdx = coreIdx_; taskIdx < tiling_->totalTaskNum; taskIdx += tiling_->usedCoreNum) {
                CaTaskDesc d;
                ParseTask(tiling_, taskIdx, lensGm_, d);
                if (d.kvSegIdx == 0) {
                    MergeTask(d);
                }
            }
        }
    }

private:
    // ---- UB views (all built by byte offset, no TPipe) ----
    __aicore__ inline __local_mem__ float* UbF32(uint32_t off) const
    {
        LocalTensor<float> t(TPosition::VECCALC, off, 8);
        return (__local_mem__ float*)t.GetPhyAddr();
    }

    __aicore__ inline __local_mem__ T* UbT(uint32_t off) const
    {
        LocalTensor<T> t(TPosition::VECCALC, off, 8);
        return (__local_mem__ T*)t.GetPhyAddr();
    }

    __aicore__ inline LocalTensor<float> UbF32Tensor(uint32_t off, uint32_t elems) const
    {
        return LocalTensor<float>(TPosition::VECCALC, off, elems);
    }

    __aicore__ inline LocalTensor<T> UbTTensor(uint32_t off, uint32_t elems) const
    {
        return LocalTensor<T>(TPosition::VECCALC, off, elems);
    }

    // ---- AIV cross-core handshake (mode 4 intra block, only this sub's ids) ----
    __aicore__ inline void WaitSReady()
    {
        CrossCoreWaitFlag<4>(CA_FLAG_S_READY + static_cast<uint16_t>(subIdx_) * CA_FLAG_SUB_STRIDE);
    }

    __aicore__ inline void NotifyPReady()
    {
        CrossCoreSetFlag<4, PIPE_MTE3>(CA_FLAG_P_READY + static_cast<uint16_t>(subIdx_) * CA_FLAG_SUB_STRIDE);
    }

    // The S slot has been read into UB and can be returned for AIC overwrite. Call sites
    // must come after all vector reads of S have landed.
    __aicore__ inline void NotifySFree()
    {
        CrossCoreSetFlag<4, PIPE_V>(CA_FLAG_S_FREE + static_cast<uint16_t>(subIdx_) * CA_FLAG_SUB_STRIDE);
    }

    __aicore__ inline void WaitPFree()
    {
        // Kept on the default PIPE_S (same reason as above: on MTE3 it deadlocks).
        CrossCoreWaitFlag<4>(CA_FLAG_P_FREE + static_cast<uint16_t>(subIdx_) * CA_FLAG_SUB_STRIDE);
    }

    __aicore__ inline void WaitPvReady()
    {
        CrossCoreWaitFlag<4>(CA_FLAG_PV_READY + static_cast<uint16_t>(subIdx_) * CA_FLAG_SUB_STRIDE);
    }
    // This beat's PV has been merged into O_run and AIC may overwrite this sub's PV ring
    // slot
    __aicore__ inline void NotifyPvFree()
    {
        CrossCoreSetFlag<4, PIPE_V>(CA_FLAG_PV_FREE + static_cast<uint16_t>(subIdx_) * CA_FLAG_SUB_STRIDE);
    }

    // ---- scalar + vector mixed helpers ----
    __aicore__ inline float ExpScalar(float x)
    {
        LocalTensor<float> red = UbF32Tensor(CA_UB_SCAL + CA_SCAL_RED, 64);
        Duplicate(red, x, 64);
        PipeBarrier<PIPE_V>();
        AscendC::Exp(red, red, 64);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        return red.GetValue(0);
    }

    __aicore__ inline void ZeroOAcc()
    {
        LocalTensor<float> oAcc = UbF32Tensor(CA_UB_O, CA_UB_ROWS * CA_HEAD_DIM);
        Duplicate(oAcc, 0.0f, CA_UB_ROWS * CA_HEAD_DIM);
        PipeBarrier<PIPE_V>();
    }

    // Reset the per-task online row state: gm starts folded from CA_MINV, lsum starts at
    // 0. Both written by the vector pipe (matching the V_S barrier discipline of
    // SoftmaxRows / StoreML, avoiding scalar-vector cross-pipe races).
    __aicore__ inline void InitRowState()
    {
        LocalTensor<float> rowm = UbF32Tensor(CA_UB_ROWM, CA_UB_ROWM_ELEMS);
        LocalTensor<float> lsum = UbF32Tensor(CA_UB_LSUM, CA_UB_ROWS * 64);
        Duplicate(rowm, CA_MINV, CA_UB_ROWM_ELEMS);
        Duplicate(lsum, 0.0f, CA_UB_ROWS * 64);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void RunTask(const CaTaskDesc& d)
    {
        begin_ = CaSubBegin(d.rows, subIdx_);
        nRows_ = CaSubRows(d.rows, subIdx_);
        ZeroOAcc();
        InitRowState();
        const uint32_t loops = d.kvLoops;
        // This task's first-beat global sequence number (same origin as AIC's pSeq_, pairs
        // the PV / dm ring slots)
        const uint32_t pvBase = pUbSeq_;
        for (uint32_t i = 0; i < loops; ++i) {
            SoftmaxBeat(d, i);
        }
        // Epilogue: the last beat's PV must still be merged into O_run -- it completes the
        // O_run / PV_READY / PV_FREE pairing and is the precondition for AIC's task-end
        // PV_FREE credit top-up to collect all credits.
        OUpdateBeat(pvBase + loops - 1u);
        // P_FREE is produced per beat by AIC and consumed here only beyond ring depth;
        // make up the shortfall at task end
        const uint32_t drainP = loops < CA_P_RING ? loops : CA_P_RING;
        for (uint32_t k = 0; k < drainP; ++k) {
            WaitPFree();
        }

        if (effSeg_ == 1u) {
            WriteOutput(d);
        } else {
            WriteMergeSlot(d);
        }
    }

    // Mask row: columns [0, nReal) take clampVal, the rest CA_MINV. Built twice per beat:
    //   CA_UB_MASKB (clampVal=CA_BIGV): for the max pass -- invalid columns pushed to
    //     CA_MINV so they never win the max
    //   CA_UB_MASK (clampVal=SoftClampV): for the P pass -- upper clamp after subtracting
    //     gm (never effective under online, pure insurance)
    __aicore__ inline void BuildMaskRow(uint32_t ubOff, uint32_t nReal, float clampVal)
    {
        __local_mem__ float* maskPtr = UbF32(ubOff);
        __VEC_SCOPE__
        {
            Mapi::RegTensor<float> vA, vB;
            uint32_t cFull = 64u;
            // UpdateMask "takes the remaining count and post-decrements"; behavior past
            // one vector width is undefined, so clamp explicitly to <= 64.
            uint32_t c0 = (nReal < 64u) ? nReal : 64u;
            uint32_t c1 = (nReal > 64u) ? (nReal - 64u) : 0u;
            Mapi::MaskReg mFull = Mapi::UpdateMask<float>(cFull);
            Mapi::MaskReg m0 = Mapi::UpdateMask<float>(c0);
            Mapi::MaskReg m1 = Mapi::UpdateMask<float>(c1);
            // Note: Duplicate with a mask defaults to ZEROING (unselected lanes cleared),
            // which would wipe the previously laid CA_MINV to 0; MERGING is required to
            // keep the destination's old values.
            Mapi::Duplicate(vA, CA_MINV, mFull);
            Mapi::Duplicate<float, Mapi::MaskMergeMode::MERGING>(vA, clampVal, m0);
            Mapi::DataCopy<float, Mapi::StoreDist::DIST_NORM>(maskPtr, vA, mFull);
            Mapi::Duplicate(vB, CA_MINV, mFull);
            Mapi::Duplicate<float, Mapi::MaskMergeMode::MERGING>(vB, clampVal, m1);
            Mapi::DataCopy<float, Mapi::StoreDist::DIST_NORM>(maskPtr + 64, vB, mFull);
        }
    }

    // The P safety clamp for this dtype: under online, after subtracting the running gm the
    // argument of valid columns is always <= 0, so this upper clamp only backstops
    // abnormal paths (see the common header) and is no longer a truncator.
    __aicore__ inline float SoftClampV() const
    {
        return AscendC::IsSameType<T, half>::value ? CA_SOFT_CLAMP_FP16 : CA_SOFT_CLAMP_BF16;
    }

    // One online-softmax beat (FA2 form, per-row folding, incl. 1/scale and both masks;
    // see SoftmaxBeat):
    //   1) this beat's row max lm (BIGV mask pushes invalid columns away),
    //      gm = max(gm, lm) written back to CA_UB_ROWM; the raw difference
    //      (gm_old - gm_new) parks at lane 0 of the CA_UB_DM ring slot;
    //   2) scope 2 BRC reads the difference back (visible across scopes with the V_S
    //      barrier, same discipline as the old ComputeRowMax -> SoftmaxRows ROWM read),
    //      exp yields dm, overwritten into the same slot for OUpdateBeat's broadcast read
    //      one beat later;
    //   3) P = exp(scale*S - gm) (Min mask applied after subtraction: invalid columns
    //      forced to CA_MINV so exp zeroes them), cast to T into P's UB ring slot (same
    //      form as before this change);
    //   4) lsum = lsum * dm + rowsum(P), landed directly in CA_UB_LSUM (column 0, same
    //      broadcast read/write discipline as gm); no element-wise lacc / ReduceRows at
    //      task end anymore.
    // Per-row instead of block max is mandatory: P is 16-bit, and with the block max as a
    // single offset, a cross-row logit span beyond ~16.6 underflows every exp of some row
    // to 0 in fp16.
    __aicore__ inline void SoftmaxRows(__local_mem__ float* sPtr, uint32_t pseq)
    {
        __local_mem__ float* lsumPtr = UbF32(CA_UB_LSUM);
        __local_mem__ float* maskPtr = UbF32(CA_UB_MASK);
        __local_mem__ float* maskBPtr = UbF32(CA_UB_MASKB);
        __local_mem__ float* rowmPtr = UbF32(CA_UB_ROWM);
        __local_mem__ float* dmPtr = UbF32(CA_UB_DM + (pseq % CA_DM_SLOTS) * CA_DM_SLOT_BYTES);
        __local_mem__ T* pPtr = UbT(CA_UB_P + (pseq % CA_P_UB_SLOTS) * CA_UB_P_SLOT_BYTES);
        const uint16_t nRows = static_cast<uint16_t>(nRows_);
        const float scale = scaleV_;
        // scope 1: fold gm per row into ROWM; park (gm_old - gm_new) at lane 0 of the dm slot
        __VEC_SCOPE__
        {
            Mapi::RegTensor<float> vS0, vS1, vA0, vA1, vNB0, vNB1;
            Mapi::RegTensor<float> vOld, vHm, vDraw, vR;
            uint32_t cFull = 64u;
            Mapi::MaskReg mFull = Mapi::UpdateMask<float>(cFull);
            Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vNB0, maskBPtr);
            Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vNB1, maskBPtr + 64);
            for (uint16_t r = 0; r < nRows; ++r) {
                const uint32_t ro = static_cast<uint32_t>(r) * CA_HEAD_DIM;
                const uint32_t rm = static_cast<uint32_t>(r) * 64;
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vS0, sPtr + ro);
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vS1, sPtr + ro + 64);
                Mapi::Muls(vS0, vS0, scale, mFull);
                Mapi::Muls(vS1, vS1, scale, mFull);
                // This beat's row max: invalid columns pushed to CA_MINV, never contenders
                Mapi::Min(vA0, vS0, vNB0, mFull);
                Mapi::Min(vA1, vS1, vNB1, mFull);
                Mapi::Max(vA0, vA0, vA1, mFull);
                Mapi::ReduceMax(vR, vA0, mFull);
                // Fold the running max: only vR's lane 0 is valid and vHm's other lanes
                // still hold the broadcast gm_old; the lane 0 landed in ROWM is the new
                // gm, and since BRC reads take only lane 0, scope 2 receives a clean
                // scalar gm broadcast to all lanes. The difference likewise keeps
                // lane 0 only.
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_BRC_B32>(vOld, rowmPtr + rm);
                Mapi::Max(vHm, vOld, vR, mFull);
                Mapi::DataCopy<float, Mapi::StoreDist::DIST_NORM>(rowmPtr + rm, vHm, mFull);
                Mapi::Sub(vDraw, vOld, vHm, mFull);
                Mapi::DataCopy<float, Mapi::StoreDist::DIST_NORM>(dmPtr + rm, vDraw, mFull);
            }
        }
        // Scope 1's writes must cross the scope boundary to be visible to scope 2's BRC
        // reads: SetFlag/WaitFlag V_S makes the scalar pipe wait for the vector pipe to
        // drain, so the data has landed when the later vcopy issues (same as the old
        // ComputeRowMax).
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // scope 2: BRC-read the gm/dm scalar broadcasts; compute P, overwrite dm into its
        // slot, fold lsum, and land P as 16bit into the ring slot
        __VEC_SCOPE__
        {
            Mapi::RegTensor<float> vS0, vS1, vA0, vN0, vN1;
            Mapi::RegTensor<float> vHm, vDm, vLs, vLo;
            Mapi::RegTensor<T> vT0, vT1;
            uint32_t cFull = 64u;
            Mapi::MaskReg mFull = Mapi::UpdateMask<float>(cFull);
            Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vN0, maskPtr);
            Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vN1, maskPtr + 64);
            for (uint16_t r = 0; r < nRows; ++r) {
                const uint32_t ro = static_cast<uint32_t>(r) * CA_HEAD_DIM;
                const uint32_t rm = static_cast<uint32_t>(r) * 64;
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_BRC_B32>(vHm, rowmPtr + rm);
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_BRC_B32>(vDm, dmPtr + rm);
                Mapi::Exp(vDm, vDm, mFull);
                // Overwrite dm back into the same slot: all lanes equal, so OUpdateBeat's
                // BRC read is immune to dirty lanes
                Mapi::DataCopy<float, Mapi::StoreDist::DIST_NORM>(dmPtr + rm, vDm, mFull);
                // P = exp(scale*S - gm): valid columns' argument is always <= 0
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vS0, sPtr + ro);
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vS1, sPtr + ro + 64);
                Mapi::Muls(vS0, vS0, scale, mFull);
                Mapi::Muls(vS1, vS1, scale, mFull);
                Mapi::Sub(vS0, vS0, vHm, mFull);
                Mapi::Sub(vS1, vS1, vHm, mFull);
                Mapi::Min(vS0, vS0, vN0, mFull);
                Mapi::Min(vS1, vS1, vN1, mFull);
                Mapi::Exp(vS0, vS0, mFull);
                Mapi::Exp(vS1, vS1, mFull);
                // lsum = lsum * dm + rowsum (ReduceSum's lane 0 only; land it, then read
                // back broadcast via column 0)
                Mapi::Add(vA0, vS0, vS1, mFull);
                Mapi::ReduceSum(vLs, vA0, mFull);
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_BRC_B32>(vLo, lsumPtr + rm);
                Mapi::Mul(vLo, vLo, vDm, mFull);
                Mapi::Add(vLo, vLo, vLs, mFull);
                Mapi::DataCopy<float, Mapi::StoreDist::DIST_NORM>(lsumPtr + rm, vLo, mFull);
                // Cast P to 16bit into the UB ring slot
                CaCastF32To(vT0, vS0, mFull);
                CaCastF32To(vT1, vS1, mFull);
                Mapi::DataCopy<T, Mapi::StoreDist::DIST_PACK_B32>(pPtr + ro, vT0, mFull);
                Mapi::DataCopy<T, Mapi::StoreDist::DIST_PACK_B32>(pPtr + ro + 64, vT1, mFull);
            }
        }
        // gm / lsum / dm are all written on the vector pipe: StoreML and OUpdateBeat's
        // later reads (scalar GetValue / vector broadcast) depend on this sync, same
        // discipline as the pre-change ComputeRowMax.
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }

    // One-beat-delayed merge: fold beat pvseq's PV (Fixpiped by AIC into the CA_UB_PV ring
    // slot) into O_run: O_run = O_run * dm + PV, with dm read row-broadcast from the
    // CA_UB_DM ring slot written by SoftmaxRows under the same sequence number.
    // The sub with no rows (sub1 when rows <= 16) has no vector work but must still
    // consume / return PV_READY / PV_FREE: AIC's NotifyPvReady / WaitPvFree are issued per
    // sub in pairs, and a missing half deadlocks.
    __aicore__ inline void OUpdateBeat(uint32_t pvseq)
    {
        WaitPvReady();
        if (nRows_ != 0u) {
            __local_mem__ float* oPtr = UbF32(CA_UB_O);
            __local_mem__ float* pvPtr = UbF32(CA_UB_PV + (pvseq % CA_PV_RING) * CA_PV_SLOT_BYTES);
            __local_mem__ float* dmPtr = UbF32(CA_UB_DM + (pvseq % CA_DM_SLOTS) * CA_DM_SLOT_BYTES);
            const uint16_t nRows = static_cast<uint16_t>(nRows_);
            __VEC_SCOPE__
            {
                Mapi::RegTensor<float> vO0, vO1, vP0, vP1, vDm;
                uint32_t cFull = 64u;
                Mapi::MaskReg mFull = Mapi::UpdateMask<float>(cFull);
                for (uint16_t r = 0; r < nRows; ++r) {
                    const uint32_t ro = static_cast<uint32_t>(r) * CA_HEAD_DIM;
                    Mapi::DataCopy<float, Mapi::LoadDist::DIST_BRC_B32>(vDm, dmPtr + static_cast<uint32_t>(r) * 64);
                    Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vO0, oPtr + ro);
                    Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vO1, oPtr + ro + 64);
                    Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vP0, pvPtr + ro);
                    Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vP1, pvPtr + ro + 64);
                    Mapi::Mul(vO0, vO0, vDm, mFull);
                    Mapi::Mul(vO1, vO1, vDm, mFull);
                    Mapi::Add(vO0, vO0, vP0, mFull);
                    Mapi::Add(vO1, vO1, vP1, mFull);
                    Mapi::DataCopy<float, Mapi::StoreDist::DIST_NORM>(oPtr + ro, vO0, mFull);
                    Mapi::DataCopy<float, Mapi::StoreDist::DIST_NORM>(oPtr + ro + 64, vO1, mFull);
                }
            }
        }
        // Both the PV slot and the dm slot have been read (set on PIPE_V guarantees the
        // vector reads finished); AIC may overwrite
        NotifyPvFree();
    }

    __aicore__ inline void CaCastF32To(Mapi::RegTensor<T>& dst, Mapi::RegTensor<float>& src, Mapi::MaskReg& mask)
    {
        if constexpr (AscendC::IsSameType<T, half>::value) {
            Mapi::Cast<half, float, CA_CAST_F32_TO_FP16>(dst, src, mask);
        } else {
            Mapi::Cast<bfloat16_t, float, CA_CAST_F32_TO_BF16>(dst, src, mask);
        }
    }

    // P: UB row-major -> L1 A1 ring slot via the A5 CV channel (UB -> L1, hardware
    // copy_ubuf_to_cbuf). No GM and no TPipe needed: AIV's MTE3 writes 32B chunks straight
    // into L1's NZ fractals. In UB each 16-column group is one contiguous 32B and
    // adjacent rows are CA_HEAD_DIM*2 = 256B apart; see the per-column descriptors below.
    // The landing layout is byte-identical to the old AIC-side Nd2Nz output, so the AIC
    // side dropped the GM read-back and Nd2Nz and does SplitA directly.
    __aicore__ inline void CopyPToL1(const CaTaskDesc& d, uint32_t beat, uint32_t pseq)
    {
        // Slot number shares its origin with AIC's pSeq_: continuing across tasks,
        // otherwise single-beat tasks would keep pounding slot 0.
        const uint32_t slot = pseq % CA_P_RING;
        LocalTensor<T> pU(TPosition::VECCALC, CA_UB_P + (pseq % CA_P_UB_SLOTS) * CA_UB_P_SLOT_BYTES,
                          CA_UB_ROWS * CA_HEAD_DIM);
        LocalTensor<T> pL1(TPosition::A1, CA_A1_ADDR_P + slot * CA_P_SLOT_BYTES, CA_A_ELEMS);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        // Issue per 16-column group: one descriptor = one 16-column group within one
        // 16-row block. Source: adjacent rows are 8 32B chunks apart
        // (CA_HEAD_DIM*2 = 256B). Destination: 16 32B chunks are contiguous inside the
        // same fractal (dstStride = 0), and the next column group moves to the next
        // fractal (+512B = 32 chunks). Descriptor count = blocks x 8, half of the
        // per-row form (rows x 1) with the same MTE3 burst count; the landing is
        // byte-identical so AIC still does SplitA directly.
        // Big-M form (same condition as PvBeat's wideP): P's L1 layout switches to
        // whole-panel interleaved, the fractal base of column group g = g*rows*16, and
        // this sub's row range is contiguous inside the fractal. Descriptors still never
        // cross 16 rows (hardware dst is contiguous inside one fractal; crossing blocks
        // means switching bases) -- only the bases are laid out per column group.
        const uint32_t nbCount = CaCeilDiv(d.rows, CA_BLOCK_CUBE);
        const bool wideP = (d.rows % CA_BLOCK_CUBE == 0u) && (nbCount > 1u);
        for (uint32_t c = 0; c < CaCeilDiv(nRows_, CA_BLOCK_CUBE); ++c) {
            const uint32_t left = nRows_ - c * CA_BLOCK_CUBE;
            const uint32_t cnt = left < CA_BLOCK_CUBE ? left : CA_BLOCK_CUBE;
            const uint32_t ubBase = c * CA_BLOCK_CUBE * CA_HEAD_DIM;
            const uint32_t rowBase = begin_ + c * CA_BLOCK_CUBE;
            const uint32_t blkBase = wideP ? 0u : (rowBase / CA_BLOCK_CUBE) * CA_BLOCK_CUBE * CA_HEAD_DIM;
            DataCopyParams cp;
            cp.blockCount = static_cast<uint16_t>(cnt);                              // rows in this block
            cp.blockLen = 1u;                                                        // 32B = 16 T
            cp.srcStride = static_cast<uint16_t>(CA_HEAD_DIM / CA_C0 - 1u);           // 7 chunks between rows
            cp.dstStride = 0u;                                                       // contiguous in fractal
            for (uint32_t g = 0; g < CA_HEAD_DIM / CA_C0; ++g) {
                const uint32_t dstOff = wideP ? (g * d.rows * CA_C0 + rowBase * CA_C0)
                                              : (blkBase + g * CA_BLOCK_CUBE * CA_C0);
                DataCopy(pL1[dstOff], pU[ubBase + g * CA_C0], cp);
            }
        }
        // P_READY set only after all descriptors issued (the flag rides MTE3, naturally
        // queued behind them)
        PipeBarrier<PIPE_MTE3>();
        NotifyPReady();
        // This UB slot is not overwritten by the vector pipe until CA_P_UB_SLOTS beats
        // later: only set the credit here, no wait in this beat, letting the MTE3 overlap
        // the next beat's vector work. Wait site: see SoftmaxBeat. Uses ids 2/3 to stay
        // apart from the OUTPUT buffer's MTE3_V(EVENT_ID0), otherwise two Sets against
        // one Wait would merge.
        SetFlag<HardEvent::MTE3_V>((pseq % CA_P_UB_SLOTS) == 0u ? CA_PUB_S0 : CA_PUB_S1);
        pSlotSet_[pseq % CA_P_UB_SLOTS] = pseq;
    }

    __aicore__ inline void SoftmaxBeat(const CaTaskDesc& d, uint32_t beat)
    {
        // P's UB slot number increases continuously across tasks: with a single-beat
        // task, beat restarts at 0 every task, and slotting by beat would misalign the
        // credits (SetFlag/WaitFlag) at task boundaries.
        const uint32_t pseq = pUbSeq_;
        ++pUbSeq_;
        WaitSReady();
        __local_mem__ float* sPtr = UbF32(CA_UB_S + (beat % CA_S_RING) * CA_S_SLOT_BYTES);

        // Valid columns this beat (tail block needs the mask)
        const uint32_t nRealBase = beat * CA_KV_TILE;
        uint32_t nReal = (d.segValid > nRealBase) ? (d.segValid - nRealBase) : 0u;
        if (nReal > CA_KV_TILE) {
            nReal = CA_KV_TILE;
        }
        if (nReal == 0u) {
            nReal = 1u; // ParseTask keeps kvLoops and segValid consistent; this is only a floor guard
        }

        if (nRows_ != 0u) {
            // Online: fold the row max every beat. Build both mask rows: the BIGV one for
            // the max pass (invalid columns never win), the SoftClamp one for the P pass
            // (invalid columns exp to zero)
            BuildMaskRow(CA_UB_MASKB, nReal, CA_BIGV);
            BuildMaskRow(CA_UB_MASK, nReal, SoftClampV());
            // The previous round's MTE3 of the P slot being written this beat must have
            // finished reading (credit set CA_P_UB_SLOTS beats earlier). One Set and one
            // Wait per id must strictly alternate, so the wait fires only while a credit
            // is actually pending: a run of empty subs leaves no credit and must not wait
            // on a never-set flag (that was the original deadlock).
            const uint32_t slot = pseq % CA_P_UB_SLOTS;
            if (pSlotSet_[slot] != CA_PUB_NEVER) {
                pSlotSet_[slot] = CA_PUB_NEVER;
                WaitFlag<HardEvent::MTE3_V>(slot == 0u ? CA_PUB_S0 : CA_PUB_S1);
            }
            SoftmaxRows(sPtr, pseq);
        }
        // S slot fully read (set on PIPE_V guarantees the vector reads); AIC may overwrite
        NotifySFree();

        // Task boundaries are already covered by RunTask's tail S_FREE / PV_FREE credit
        // top-ups (the AIV consumes this task's last S and PV beats fully before
        // returning the final credits, and AIC waits for them before the next task), so no
        // extra P_FREE guard is needed across tasks; gating on pseq would trigger
        // cross-task waits after several tasks, and mode-4 flags are event registers only
        // -- bits AIC set early do not accumulate; measured b=8 kv=300 deadlocked outright.
        if (beat >= CA_P_RING) {
            WaitPFree();
        }
        if (nRows_ != 0u) {
            CopyPToL1(d, beat, pseq);
        } else {
            NotifyPReady();
        }

        // One-beat-delayed merge: this beat's P is out, so fold the previous beat's PV
        // into O_run -- the PV(beat-1) Mmad + fixpipe chain overlaps this beat's softmax
        // and normally landed already; the last beat is topped up in RunTask's epilogue.
        if (beat > 0u) {
            OUpdateBeat(pseq - 1u);
        }
    }

    // out = O / l, cast to T into CA_UB_OUT
    // No scalar per-row reciprocal anymore: broadcast l per row and use a vector Div,
    // saving StoreInverseL's 32 GetValue/SetValue pairs and two V_S / S_V syncs.
    __aicore__ inline void ScaleAndCast()
    {
        __local_mem__ float* oPtr = UbF32(CA_UB_O);
        __local_mem__ float* lsumPtr = UbF32(CA_UB_LSUM);
        __local_mem__ T* outPtr = UbT(CA_UB_OUT);
        const uint16_t nRows = static_cast<uint16_t>(nRows_);
        __VEC_SCOPE__
        {
            Mapi::RegTensor<float> vO0, vO1, vI;
            Mapi::RegTensor<T> vT0, vT1;
            uint32_t cFull = 64u;
            Mapi::MaskReg mFull = Mapi::UpdateMask<float>(cFull);
            for (uint16_t r = 0; r < nRows; ++r) {
                const uint32_t ro = static_cast<uint32_t>(r) * CA_HEAD_DIM;
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_BRC_B32>(vI, lsumPtr + static_cast<uint32_t>(r) * 64);
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vO0, oPtr + ro);
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vO1, oPtr + ro + 64);
                Mapi::Div(vO0, vO0, vI, mFull);
                Mapi::Div(vO1, vO1, vI, mFull);
                CaCastF32To(vT0, vO0, mFull);
                CaCastF32To(vT1, vO1, mFull);
                Mapi::DataCopy<T, Mapi::StoreDist::DIST_PACK_B32>(outPtr + ro, vT0, mFull);
                Mapi::DataCopy<T, Mapi::StoreDist::DIST_PACK_B32>(outPtr + ro + 64, vT1, mFull);
            }
        }
    }

    __aicore__ inline uint64_t OutputElem(const CaTaskDesc& d, uint32_t r) const
    {
        const uint32_t gBase = d.gTileIdx * tiling_->gPerTile;
        const uint32_t qHeadIdx = d.kvHeadIdx * tiling_->groupSize + gBase + (r % d.g);
        const uint32_t qRowIdx = d.qRowTileIdx * tiling_->qRowsPerTile + (r / d.g);
        return ((static_cast<uint64_t>(d.batchIdx) * tiling_->qSeqlen + qRowIdx) * tiling_->qHeads + qHeadIdx) *
               tiling_->headDim;
    }

    // Output row write-back to GM: the groupSize heads of one q row are adjacent in GM and
    // adjacent q rows jump by a fixed qHeads heads, so one multi-block descriptor covers
    // the whole range. The old per-q-row DataCopy meant 8-16 tiny 1 KB moves per task on
    // q=64 shapes, each paying the fixed copy-startup overhead (measured 0.07-0.2 us
    // each) -- a direct cause of AIV's elevated MTE3 share.
    __aicore__ inline void CopyRowsToGm(const CaTaskDesc& d, const LocalTensor<T>& src, uint32_t begin,
                                        uint32_t rows)
    {
        const uint32_t g = d.g;
        const uint32_t headBytes = tiling_->headDim * sizeof(T);
        const uint32_t blkBytes = g * headBytes;
        const uint32_t gapBytes = (tiling_->qHeads - g) * headBytes;
        if (g != 0u && rows % g == 0u && begin % g == 0u && blkBytes % 32u == 0u && gapBytes % 32u == 0u) {
            DataCopyParams cp;
            cp.blockCount = static_cast<uint16_t>(rows / g);
            cp.blockLen = static_cast<uint16_t>(blkBytes / 32u);
            cp.srcStride = 0; // UB-side chunks contiguous
            cp.dstStride = static_cast<uint16_t>(gapBytes / 32u);
            DataCopy(outGm_[OutputElem(d, begin)], src, cp);
            return;
        }
        uint32_t i = 0;
        while (i < rows) {
            const uint64_t base = OutputElem(d, begin + i);
            uint32_t n = 1;
            while (i + n < rows &&
                   OutputElem(d, begin + i + n) == base + static_cast<uint64_t>(n) * CA_HEAD_DIM) {
                ++n;
            }
            DataCopy(outGm_[base], src[i * CA_HEAD_DIM], n * CA_HEAD_DIM);
            i += n;
        }
    }

    __aicore__ inline void WriteOutput(const CaTaskDesc& d)
    {
        // Online: O_run / lsum are already prepared by the per-beat SoftmaxRows +
        // OUpdateBeat (incl. RunTask's final top-up beat); no ReduceRows and no O-buffer
        // credits remain. Return directly when this sub gets no rows (the PV pairing was
        // fully handled per beat in SoftmaxBeat / OUpdateBeat).
        if (nRows_ == 0u) {
            return;
        }
        ScaleAndCast();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        LocalTensor<T> outL = UbTTensor(CA_UB_OUT, CA_UB_ROWS * CA_HEAD_DIM);
        // The groupSize heads of one q row are adjacent in GM and adjacent q rows jump by
        // a fixed qHeads heads; one multi-block descriptor for the whole range (see
        // CopyRowsToGm).
        CopyRowsToGm(d, outL, begin_, nRows_);
        // The OUT buffer is overwritten by the vector pipe in the next task: wait for this
        // round's MTE3 reads
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    __aicore__ inline uint32_t TaskIdxOfSeg(const CaTaskDesc& d, uint32_t s) const
    {
        const uint32_t base = ((d.batchIdx * tiling_->kvHeads + d.kvHeadIdx) * tiling_->qRowTileNum +
                               d.qRowTileIdx) *
                              tiling_->gTileNum +
                              d.gTileIdx;
        return base * tiling_->kSeg + s;
    }

    __aicore__ inline uint64_t MergeSlotElem(uint32_t taskIdx) const
    {
        return (static_cast<uint64_t>(taskIdx) * tiling_->mergeSlotBytes) / sizeof(float);
    }

    // m/l area: each of the two AIV subs has its own 2*CA_MAX_R floats, so same-core
    // sub0/sub1 cannot clobber each other
    __aicore__ inline uint64_t MLSlotElem(uint32_t taskIdx) const
    {
        const uint32_t rows = tiling_->rowsPerTask;
        return MergeSlotElem(taskIdx) + static_cast<uint64_t>(rows) * CA_HEAD_DIM +
               static_cast<uint64_t>(subIdx_) * 2ull * CA_MAX_R;
    }

    __aicore__ inline void StoreML(uint32_t taskIdx, const CaTaskDesc& d)
    {
        (void)d;
        LocalTensor<float> mL = UbF32Tensor(CA_UB_ML, 2 * CA_MAX_R);
        LocalTensor<float> lsum = UbF32Tensor(CA_UB_LSUM, CA_UB_ROWS * 64);
        // Per-row m comes from this sub's CA_UB_ROWM (the final running max after per-beat
        // online folding)
        LocalTensor<float> rowm = UbF32Tensor(CA_UB_ROWM, CA_UB_ROWS * 64);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t r = 0; r < CA_MAX_R; ++r) {
            float mv = CA_MINV;
            if (r >= begin_ && (r - begin_) < nRows_) {
                mv = rowm.GetValue((r - begin_) * 64);
            }
            mL.SetValue(r, mv); // m: per-row independent; merge across kSeg takes the group max
            float lv = 0.0f;
            if (r >= begin_ && (r - begin_) < nRows_) {
                lv = lsum.GetValue((r - begin_) * 64);
            }
            mL.SetValue(CA_MAX_R + r, lv);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopy(mergeGm_[MLSlotElem(taskIdx)], mL, 2 * CA_MAX_R);
        // mL must land before the cross-core SyncAll, otherwise the merging side reads
        // l=0 and zeroes the whole row
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    __aicore__ inline void WriteSentinelSlot(uint32_t taskIdx, const CaTaskDesc& d)
    {
        (void)d;
        LocalTensor<float> mL = UbF32Tensor(CA_UB_ML, 2 * CA_MAX_R);
        for (uint32_t r = 0; r < CA_MAX_R; ++r) {
            mL.SetValue(r, CA_MINV);
            mL.SetValue(CA_MAX_R + r, 0.0f);
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopy(mergeGm_[MLSlotElem(taskIdx)], mL, 2 * CA_MAX_R);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    __aicore__ inline void WriteMergeSlot(const CaTaskDesc& d)
    {
        const uint64_t base = MergeSlotElem(TaskIdxOfSeg(d, d.kvSegIdx));
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        LocalTensor<float> oL = UbF32Tensor(CA_UB_O, CA_UB_ROWS * CA_HEAD_DIM);
        // This sub's rows in the merge slot are contiguous; one DataCopy covers them
        DataCopy(mergeGm_[base + static_cast<uint64_t>(begin_) * CA_HEAD_DIM], oL, nRows_ * CA_HEAD_DIM);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        StoreML(TaskIdxOfSeg(d, d.kvSegIdx), d);
    }

    // kSeg > 1: merge the O / l of every segment under one (batch, kvHead, qRowTile),
    // renormalized by the group maximum m*
    __aicore__ inline void MergeTask(const CaTaskDesc& d)
    {
        const uint32_t begin = CaSubBegin(d.rows, subIdx_);
        const uint32_t nRows = CaSubRows(d.rows, subIdx_);
        // No rows in this sub: every copy below would issue a zero-length DMA descriptor
        // (blockCount 0 is invalid) and the merged output would write nothing anyway.
        if (nRows == 0u) {
            return;
        }
        LocalTensor<float> mL = UbF32Tensor(CA_UB_ML, 2 * CA_MAX_R);
        // The merge accumulator is sized to this sub's nRows; row indices are sub-local
        LocalTensor<float> totO = UbF32Tensor(CA_UB_MRG, CA_UB_ROWS * CA_HEAD_DIM);
        LocalTensor<float> oL = UbF32Tensor(CA_UB_O, CA_UB_ROWS * CA_HEAD_DIM);
        LocalTensor<float> mStar = UbF32Tensor(CA_UB_SCAL + CA_SCAL_MRG, CA_MAX_R);
        LocalTensor<float> denL = UbF32Tensor(CA_UB_SCAL + CA_SCAL_TMP, 32);

        // 1) group maximum m*
        for (uint32_t i = 0; i < nRows; ++i) {
            mStar.SetValue(i, CA_MINV);
        }
        for (uint32_t s = 0; s < effSeg_; ++s) {
            const uint64_t mBase = MLSlotElem(TaskIdxOfSeg(d, s));
            DataCopy(mL, mergeGm_[mBase], CA_MAX_R);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            for (uint32_t i = 0; i < nRows; ++i) {
                const float mv = mL.GetValue(begin + i);
                if (mv > mStar.GetValue(i)) {
                    mStar.SetValue(i, mv);
                }
            }
        }

        // 2) accumulate O and the denominators
        Duplicate(totO, 0.0f, CA_UB_ROWS * CA_HEAD_DIM);
        for (uint32_t i = 0; i < nRows; ++i) {
            denL.SetValue(i, 0.0f);
        }
        PipeBarrier<PIPE_V>();

        for (uint32_t s = 0; s < effSeg_; ++s) {
            const uint64_t sBase = MergeSlotElem(TaskIdxOfSeg(d, s));
            const uint64_t mBase = MLSlotElem(TaskIdxOfSeg(d, s));
            DataCopy(oL, mergeGm_[sBase + static_cast<uint64_t>(begin) * CA_HEAD_DIM], nRows * CA_HEAD_DIM);
            DataCopy(mL, mergeGm_[mBase], 2 * CA_MAX_R);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            for (uint32_t i = 0; i < nRows; ++i) {
                const float lv = mL.GetValue(CA_MAX_R + begin + i);
                float w = 0.0f;
                if (lv > 0.0f) {
                    w = ExpScalar(mL.GetValue(begin + i) - mStar.GetValue(i));
                }
                denL.SetValue(i, denL.GetValue(i) + w * lv);
                if (w == 0.0f) {
                    Duplicate(oL[i * CA_HEAD_DIM], 0.0f, CA_HEAD_DIM);
                } else {
                    Muls(oL[i * CA_HEAD_DIM], oL[i * CA_HEAD_DIM], w, CA_HEAD_DIM);
                }
            }
            PipeBarrier<PIPE_V>();
            Add(totO, totO, oL, nRows * CA_HEAD_DIM);
            PipeBarrier<PIPE_V>();
            // oL gets re-DataCopied next round: must wait for this round's V reads or data
            // is lost
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }

        // 3) normalize and write back
        LocalTensor<T> outL = UbTTensor(CA_UB_OUT, CA_UB_ROWS * CA_HEAD_DIM);
        // Normalize/cast all of this sub's rows in UB first, then sync to MTE3 once: the
        // old per-row V_MTE3 / MTE3_V pairs meant 64 round-trips for 32 rows.
        for (uint32_t i = 0; i < nRows; ++i) {
            const float den = denL.GetValue(i);
            const float inv = den > 0.0f ? (1.0f / den) : 0.0f;
            Muls(totO[i * CA_HEAD_DIM], totO[i * CA_HEAD_DIM], inv, CA_HEAD_DIM);
            Cast(outL[i * CA_HEAD_DIM], totO[i * CA_HEAD_DIM], RoundMode::CAST_RINT, CA_HEAD_DIM);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        // Adjacent q rows sit at a fixed GM spacing; one multi-block descriptor for the
        // whole range (see CopyRowsToGm)
        CopyRowsToGm(d, outL, begin, nRows);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    const __gm__ CrossAttentionTilingData* tiling_;
    GlobalTensor<T> outGm_;
    GlobalTensor<int64_t> lensGm_;
    GlobalTensor<float> mergeGm_;
    uint32_t coreIdx_;
    uint32_t subIdx_;
    uint32_t begin_;
    uint32_t nRows_;
    float scaleV_;
    uint32_t effSeg_;  // effective segment count derived from actual kvLen (1 = no merge)
    // P's UB dual-slot credits: event ids 2/3, isolated from the OUTPUT buffer's
    // MTE3_V(EVENT_ID0). Set/Wait on one id must strictly alternate, hence the slot number
    // uses the cross-task-continuous pUbSeq_ instead of beat.
    static constexpr int32_t CA_PUB_S0 = 2;
    static constexpr int32_t CA_PUB_S1 = 3;
    static constexpr uint32_t CA_PUB_NEVER = 0xFFFFFFFFu;
    uint32_t pUbSeq_ = 0u;  // cross-task-continuous P beat counter
    // Per-slot pending-credit marker: pseq of the last CopyPToL1 SetFlag on that slot,
    // CA_PUB_NEVER once consumed by the matching WaitFlag (or never set).
    uint32_t pSlotSet_[CA_P_UB_SLOTS] = {CA_PUB_NEVER, CA_PUB_NEVER};
};

} // namespace Xllm

#endif // CROSS_ATTN_ARCH35_FUSION_KERNEL_H
