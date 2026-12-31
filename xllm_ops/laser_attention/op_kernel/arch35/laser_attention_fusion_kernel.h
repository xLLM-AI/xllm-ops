/**
 * LaserAttention Ascend950 (arch35) native CV kernel.
 *
 * Structure follows cross_attention's arch35 fusion kernel with the
 * laser-specific simplifications: fixed 128-row q tiles, dense attention,
 * FP32 or BF16 attention_out and FP32 softmax_log_max_sum written back by the
 * AIV (row_max + ln(row_sum), matching A3).
 *
 * Capability set mirrors the three A3 host-reachable layout implementations:
 *   - BNSD: uniform fp16 / bf16 QKV (Tout = float), or bf16 Q/K x fp16 V ->
 *     bf16 out (mixed; S is always FP32 on A5 and P uses the V dtype);
 *   - raw BSND: [B,S,N,128] bf16 Q/K/V -> [B,S,N,128] bf16 out, handled with
 *     stride-aware ND2NZ / MTE3 descriptors and valid-row clamping;
 *   - BNSD_V16: BNSD Q/K + V prepacked as 128x128 NZ tiles
 *     ([S/16,D/16,16,16]), loaded linearly into L1;
 *   - GQA via headGroupSize (q head n -> kv head n / g, A3 addressing);
 *   - pre_tokens tail masking: the host precomputes visibleCols with the
 *     A3 formulas and the AIV clamps each beat's softmax to it.
 *
 * Pipeline per task (one AIC + two AIV subs, 64 rows per sub),
 * beat-synchronous form (QK lead = 0):
 *   steady i:  QK(i)  [SplitB/Mmad/Fixpipe -> S_READY]
 *              PV(i)  [WaitPReady -> SplitA/SplitB -> Mmad -> Fixpipe]
 *   drain:     S_FREE x min(loops, S_RING), PV_FREE x min(loops, PV_RING)
 * Mode-4 cross-core flags are event registers rather than counting
 * semaphores: any QK issue-ahead makes the AIC set S_READY / PV_READY for a
 * later beat before the AIV consumed the current beat's event, collapsing
 * repeated sets into one and letting the AIV read an unready S/PV UB slot.
 * Keeping the AIC and AIV on the same beat preserves one-to-one flag alternation
 * (WriteLse's extra epilogue work otherwise exposes the race frequently). Slots:
 *   - L0B: one shared parity pair (2 x 32 KB); the slot of beat b is b & 1,
 *     so a SplitB only waits the M_MTE1 credit from the same-parity Mmad
 *     two beats back (QK and PV alternate taking the pair).
 *   - L0C: 256 KB fully used, S at 0/64 KB and PV at 128/192 KB parity
 *     slots; FIX_M credits have depth 1 (set after Fixpipe, waited by the
 *     next Mmad into the same slot).
 *   - K/V L1: 3/2 slots, prefetched immediately after the slot is drained
 *     by SplitB (LoadK(beat+3) / LoadV(beat+2), task-bounded).
 * Every hard event and cross-core flag is issued through helpers whose Set
 * and Wait sites are textually paired (per-slot ids, both subs referenced
 * by the same literal expressions); first-touch credits use sentinel
 * skips, so no unpaired prime flags remain. Ring depths S=1, P(L1)=4,
 * P UB=2, PV=2; credit counts stay conserved across tasks via per-task
 * drain.
 */
#ifndef LASER_ATTENTION_ARCH35_FUSION_KERNEL_H
#define LASER_ATTENTION_ARCH35_FUSION_KERNEL_H

#include "kernel_operator.h"
#include "laser_attention_common.h"

namespace ops {
namespace laser_attention {
namespace arch35 {

using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;
using AscendC::DataCopy;
using AscendC::DataCopyParams;
using AscendC::Fixpipe;
using AscendC::FixpipeParamsArch3510;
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
using AscendC::Nd2NzParams;
using AscendC::PipeBarrier;
using AscendC::SetFlag;
using AscendC::WaitFlag;
using AscendC::TPosition;
using AscendC::GetBlockIdx;
using AscendC::GetSubBlockIdx;
using AscendC::Duplicate;
namespace Mapi = AscendC::Reg;

// L0C -> UB Fixpipe config (ROW_MAJOR, isFixPixelMerge = true)
constexpr AscendC::FixpipeConfig LA_CFG_ROW_MAJOR_UB = {AscendC::CO2Layout::ROW_MAJOR, true};

// Cast traits mirror cross_attention: fp16 NO_SAT, bf16 SAT (official A5 habit).
constexpr Mapi::CastTrait LA_CAST_F32_TO_FP16 = {Mapi::RegLayout::ZERO, Mapi::SatMode::NO_SAT,
                                                 Mapi::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr Mapi::CastTrait LA_CAST_F32_TO_BF16 = {Mapi::RegLayout::ZERO, Mapi::SatMode::SAT,
                                                 Mapi::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

struct LaTaskDesc {
    uint64_t qBase;      // element offset of the 128 x 128 Q panel in GM
    uint64_t kvBase;     // element offset of the mapped K/V [kSeqlen x 128] panels
    uint64_t vPackedBase; // BNSD_V16: packed NZ V base for this (b, kvh)
    uint64_t lseRowBase; // [B,N,qSeqlen] logical LSE row base
    uint32_t qRowBase;   // first Q row of this task (in padded qSeqlen)
    uint32_t qRows;      // valid Q rows in this 128-row tile (GM clamp)
    uint32_t kvLoops;    // beats = ceil(visibleCols / 128)
    uint32_t visibleCols; // softmax-visible columns (pre_tokens tail mask folded in)
};

__aicore__ inline void LaParseTask(const __gm__ LaserAttentionArch35TilingData* t, uint32_t idx, LaTaskDesc& d)
{
    const uint32_t qTile = idx % t->qTileNum;
    const uint32_t hn = idx / t->qTileNum;
    const uint32_t n = hn % t->headNum;
    const uint32_t b = hn / t->headNum;
    // A3 GQA mapping: q head n uses kv head n / headGroupSize
    // (AddressMappingForwardOnline.h:217-219).
    const uint32_t kvh = n / t->headGroupSize;
    if (t->layoutMode == LA_LAYOUT_BSND) {
        // Raw BSND: Q/out [B,qValidRows,N,128], K/V [B,kValidRows,Nkv,128].
        d.qBase = ((static_cast<uint64_t>(b) * t->qValidRows + qTile * LA_R) * t->headNum + n) *
                  LA_HEAD_DIM;
        d.kvBase = (static_cast<uint64_t>(b) * t->kValidRows * t->kvHeads + kvh) * LA_HEAD_DIM;
    } else {
        // BNSD / BNSD_V16: [B,N,S,128] Q/K, fp32 LSE [B,N,qSeqlen].
        d.qBase = (static_cast<uint64_t>(b * t->headNum + n) * t->qSeqlen +
                   static_cast<uint64_t>(qTile) * LA_R) * LA_HEAD_DIM;
        d.kvBase = (static_cast<uint64_t>(b * t->kvHeads + kvh) * t->kSeqlen) * LA_HEAD_DIM;
    }
    d.vPackedBase = t->layoutMode == LA_LAYOUT_BNSD_V16
                        ? static_cast<uint64_t>(b * t->kvHeads + kvh) * t->vTileNum * LA_A_ELEMS
                        : d.kvBase;
    d.lseRowBase = static_cast<uint64_t>(b * t->headNum + n) * t->qSeqlen +
                   static_cast<uint64_t>(qTile) * LA_R;
    d.qRowBase = qTile * LA_R;
    const uint32_t qRemain = t->qValidRows > d.qRowBase ? t->qValidRows - d.qRowBase : 0u;
    d.qRows = qRemain < LA_R ? qRemain : LA_R;
    d.kvLoops = t->kvLoops;
    d.visibleCols = t->visibleCols;
}

// Number of valid GM output/LSE rows in [rowBase, rowBase + count).
__aicore__ inline uint32_t LaValidOutRows(const __gm__ LaserAttentionArch35TilingData* t,
                                           uint32_t rowBase, uint32_t count)
{
    const uint32_t remain = t->qValidRows > rowBase ? t->qValidRows - rowBase : 0u;
    return remain < count ? remain : count;
}

// Visible K columns for a beat (A3 tail-mask semantics).
__aicore__ inline uint32_t LaBeatVisible(const LaTaskDesc& d, uint32_t beat)
{
    const uint32_t base = beat * LA_KV_TILE;
    if (base >= d.visibleCols) {
        return 0u;
    }
    const uint32_t remain = d.visibleCols - base;
    return remain < LA_KV_TILE ? remain : LA_KV_TILE;
}

// GM rows a beat may read for K/V (A3 truncates to whole blocks; the beat is
// still inside floor128(kSeqlen) so this clamps the last full block only when
// kvLoops was derived from a smaller visibleCols).
__aicore__ inline uint32_t LaBeatGmRows(const __gm__ LaserAttentionArch35TilingData* t, uint32_t beat)
{
    const uint32_t base = beat * LA_KV_TILE;
    const uint32_t remain = t->kValidRows > base ? t->kValidRows - base : 0u;
    return remain < LA_KV_TILE ? remain : LA_KV_TILE;
}

__aicore__ inline uint32_t LaMinU32(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}

// ============================ AIC (cube) ============================
// Tqk: query/key dtype; Tv: V (and P) dtype. Mixed form: bf16 QK, fp16 V/P.
template <typename Tqk, typename Tv>
class LaAic {
public:
    __aicore__ inline void Init(const __gm__ LaserAttentionArch35TilingData* t, GM_ADDR query, GM_ADDR key,
                                GM_ADDR value)
    {
        tiling_ = t;
        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ Tqk*>(query));
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ Tqk*>(key));
        vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ Tv*>(value));
        coreIdx_ = GetBlockIdx();
        pSeq_ = 0u;
        for (uint32_t i = 0; i < LA_K_L1_SLOTS; ++i) { kSeen_[i] = 0u; }
        for (uint32_t i = 0; i < LA_V_L1_SLOTS; ++i) { vSeen_[i] = 0u; }
        for (uint32_t i = 0; i < LA_B2_PARITY; ++i) { l0bSeen_[i] = 0u; }
        for (uint32_t i = 0; i < LA_S_PARITY; ++i) { fixSSeen_[i] = 0u; }
        for (uint32_t i = 0; i < LA_PV_PARITY; ++i) { fixPVSeen_[i] = 0u; }
        qSeen_ = 0u;
        l0aSeen_ = 0u;
    }

    __aicore__ inline void Process()
    {
        for (uint32_t taskIdx = coreIdx_; taskIdx < tiling_->taskNum; taskIdx += tiling_->usedCoreNum) {
            LaTaskDesc d;
            LaParseTask(tiling_, taskIdx, d);
            PrefetchFront(d);
            RunTask(d);
        }
    }

private:
    // ---- event id tables (per-type ids; every name has one Set + one Wait site) ----
    // MTE2_MTE1 (GM -> L1 copy landed, MTE1 may split)
    static constexpr int32_t EV_Q = EVENT_ID0;
    static constexpr int32_t EV_K0 = EVENT_ID1;
    static constexpr int32_t EV_K1 = EVENT_ID2;
    static constexpr int32_t EV_K2 = EVENT_ID3;
    static constexpr int32_t EV_V0 = EVENT_ID4;
    static constexpr int32_t EV_V1 = EVENT_ID5;
    // MTE1_MTE2 (L1 panel drained by SplitB, load slot free again)
    static constexpr int32_t EV_QF = EVENT_ID0;
    static constexpr int32_t EV_KF0 = EVENT_ID1;
    static constexpr int32_t EV_KF1 = EVENT_ID2;
    static constexpr int32_t EV_KF2 = EVENT_ID3;
    static constexpr int32_t EV_VF0 = EVENT_ID4;
    static constexpr int32_t EV_VF1 = EVENT_ID5;
    // M_MTE1 (Mmad drained the L0 slot) credits
    static constexpr int32_t EV_L0B0 = EVENT_ID0;
    static constexpr int32_t EV_L0B1 = EVENT_ID1;
    static constexpr int32_t EV_L0A_P = EVENT_ID2;
    // MTE1_M (L0 loaded, Mmad may read) self-paired barriers
    static constexpr int32_t EV_M_QK = EVENT_ID0;
    static constexpr int32_t EV_M_PV = EVENT_ID1;
    // M_FIX self-pairs (Mmad landed before Fixpipe reads L0C)
    static constexpr int32_t EV_MFIX_S = EVENT_ID0;
    static constexpr int32_t EV_MFIX_PV = EVENT_ID1;
    // FIX_M (Fixpipe drained the L0C slot) credits, depth 1 per parity slot
    static constexpr int32_t EV_FIXM_S0 = EVENT_ID0;
    static constexpr int32_t EV_FIXM_S1 = EVENT_ID1;
    static constexpr int32_t EV_FIXM_PV0 = EVENT_ID2;
    static constexpr int32_t EV_FIXM_PV1 = EVENT_ID3;

    static constexpr uint32_t KL1Off(uint32_t beat)
    {
        return LA_L1_ADDR_K + (beat % LA_K_L1_SLOTS) * LA_PANEL_BYTES;
    }
    static constexpr uint32_t VL1Off(uint32_t beat)
    {
        return LA_L1_ADDR_V + (beat % LA_V_L1_SLOTS) * LA_PANEL_BYTES;
    }
    static constexpr uint32_t PL1Off(uint32_t seq)
    {
        return LA_L1_ADDR_P + (seq % LA_P_RING) * LA_P_SLOT_BYTES;
    }

    // ---- per-slot paired event helpers (single Set site + single Wait site) ----
    __aicore__ inline void SetKLoaded(uint32_t slot)
    {
        if (slot == 0u) { SetFlag<HardEvent::MTE2_MTE1>(EV_K0); }
        else if (slot == 1u) { SetFlag<HardEvent::MTE2_MTE1>(EV_K1); }
        else { SetFlag<HardEvent::MTE2_MTE1>(EV_K2); }
    }
    __aicore__ inline void WaitKLoaded(uint32_t slot)
    {
        if (slot == 0u) { WaitFlag<HardEvent::MTE2_MTE1>(EV_K0); }
        else if (slot == 1u) { WaitFlag<HardEvent::MTE2_MTE1>(EV_K1); }
        else { WaitFlag<HardEvent::MTE2_MTE1>(EV_K2); }
    }
    __aicore__ inline void SetKFree(uint32_t slot)
    {
        if (slot == 0u) { SetFlag<HardEvent::MTE1_MTE2>(EV_KF0); }
        else if (slot == 1u) { SetFlag<HardEvent::MTE1_MTE2>(EV_KF1); }
        else { SetFlag<HardEvent::MTE1_MTE2>(EV_KF2); }
    }
    __aicore__ inline void WaitKFree(uint32_t slot)
    {
        if (slot == 0u) { WaitFlag<HardEvent::MTE1_MTE2>(EV_KF0); }
        else if (slot == 1u) { WaitFlag<HardEvent::MTE1_MTE2>(EV_KF1); }
        else { WaitFlag<HardEvent::MTE1_MTE2>(EV_KF2); }
    }
    __aicore__ inline void SetVLoaded(uint32_t slot)
    {
        if (slot == 0u) { SetFlag<HardEvent::MTE2_MTE1>(EV_V0); }
        else { SetFlag<HardEvent::MTE2_MTE1>(EV_V1); }
    }
    __aicore__ inline void WaitVLoaded(uint32_t slot)
    {
        if (slot == 0u) { WaitFlag<HardEvent::MTE2_MTE1>(EV_V0); }
        else { WaitFlag<HardEvent::MTE2_MTE1>(EV_V1); }
    }
    __aicore__ inline void SetVFree(uint32_t slot)
    {
        if (slot == 0u) { SetFlag<HardEvent::MTE1_MTE2>(EV_VF0); }
        else { SetFlag<HardEvent::MTE1_MTE2>(EV_VF1); }
    }
    __aicore__ inline void WaitVFree(uint32_t slot)
    {
        if (slot == 0u) { WaitFlag<HardEvent::MTE1_MTE2>(EV_VF0); }
        else { WaitFlag<HardEvent::MTE1_MTE2>(EV_VF1); }
    }
    __aicore__ inline void SetL0BFree(uint32_t slot)
    {
        if (slot == 0u) { SetFlag<HardEvent::M_MTE1>(EV_L0B0); }
        else { SetFlag<HardEvent::M_MTE1>(EV_L0B1); }
    }
    __aicore__ inline void WaitL0BFree(uint32_t slot)
    {
        if (slot == 0u) { WaitFlag<HardEvent::M_MTE1>(EV_L0B0); }
        else { WaitFlag<HardEvent::M_MTE1>(EV_L0B1); }
    }
    __aicore__ inline void SetFixmS(uint32_t slot)
    {
        if (slot == 0u) { SetFlag<HardEvent::FIX_M>(EV_FIXM_S0); }
        else { SetFlag<HardEvent::FIX_M>(EV_FIXM_S1); }
    }
    __aicore__ inline void WaitFixmS(uint32_t slot)
    {
        if (slot == 0u) { WaitFlag<HardEvent::FIX_M>(EV_FIXM_S0); }
        else { WaitFlag<HardEvent::FIX_M>(EV_FIXM_S1); }
    }
    __aicore__ inline void SetFixmPV(uint32_t slot)
    {
        if (slot == 0u) { SetFlag<HardEvent::FIX_M>(EV_FIXM_PV0); }
        else { SetFlag<HardEvent::FIX_M>(EV_FIXM_PV1); }
    }
    __aicore__ inline void WaitFixmPV(uint32_t slot)
    {
        if (slot == 0u) { WaitFlag<HardEvent::FIX_M>(EV_FIXM_PV0); }
        else { WaitFlag<HardEvent::FIX_M>(EV_FIXM_PV1); }
    }

    // ---- GM -> L1 ND2NZ: one whole-panel interleaved NZ descriptor ----
    // rowStride is the GM element offset between adjacent rows (128 for BNSD,
    // headNum*128 / kvHeads*128 for raw BSND).
    __aicore__ inline void LoadPanel(GlobalTensor<Tqk>& src, uint64_t off, LocalTensor<Tqk>& dst,
                                     uint32_t nRows, uint32_t rowStride)
    {
        Nd2NzParams nd;
        nd.ndNum = 1;
        nd.nValue = static_cast<uint16_t>(nRows);
        nd.dValue = LA_HEAD_DIM;
        nd.srcNdMatrixStride = 0;
        nd.srcDValue = rowStride;
        nd.dstNzC0Stride = static_cast<uint16_t>(LA_KV_TILE);   // panel row pitch in NZ
        nd.dstNzNStride = 1;
        nd.dstNzMatrixStride = 0;
        DataCopy(dst, src[off], nd);
    }

    __aicore__ inline void LoadVPanel(GlobalTensor<Tv>& src, uint64_t off, LocalTensor<Tv>& dst,
                                      uint32_t nRows, uint32_t rowStride)
    {
        Nd2NzParams nd;
        nd.ndNum = 1;
        nd.nValue = static_cast<uint16_t>(nRows);
        nd.dValue = LA_HEAD_DIM;
        nd.srcNdMatrixStride = 0;
        nd.srcDValue = rowStride;
        nd.dstNzC0Stride = static_cast<uint16_t>(LA_KV_TILE);
        nd.dstNzNStride = 1;
        nd.dstNzMatrixStride = 0;
        DataCopy(dst, src[off], nd);
    }

    // Tail of a <128-row GM panel duplicates its leading valid rows so every
    // lane multiplies against finite data (0 * stale-NaN would poison O).
    // NZ row r of a panel lives at (d1 * LA_KV_TILE + r) * LA_C0, so a copy
    // whose destination base is r0 * LA_C0 with dstNzC0Stride = LA_KV_TILE
    // lands on row slots [r0, r0 + nValue). The fill repeats the panel's own
    // leading q = min(nValue, 16) rows with ndNum matrices (dstNzMatrixStride
    // advances a matrix by q rows: q * LA_C0, counted in elements), then one
    // last descriptor for the remainder, so at most 3 MTE2 descriptors run
    // per tail panel instead of one per row.
    template <typename T>
    __aicore__ inline void FillPanelTail(GlobalTensor<T>& src, uint64_t off, LocalTensor<T>& dst,
                                         uint32_t nRows, uint32_t rowStride)
    {
        if (nRows >= LA_KV_TILE) {
            return;
        }
        Nd2NzParams fill;
        fill.ndNum = 1;
        fill.nValue = static_cast<uint16_t>(nRows < LA_BLOCK_CUBE ? nRows : LA_BLOCK_CUBE);
        fill.dValue = LA_HEAD_DIM;
        fill.srcNdMatrixStride = 0;
        fill.srcDValue = rowStride;
        fill.dstNzC0Stride = static_cast<uint16_t>(LA_KV_TILE);
        fill.dstNzNStride = 1;
        fill.dstNzMatrixStride = static_cast<uint32_t>(fill.nValue) * LA_C0;
        const uint32_t tail = LA_KV_TILE - nRows;
        const uint32_t q = fill.nValue;
        uint32_t dstRow = nRows;
        if (tail >= q) {
            fill.ndNum = static_cast<uint16_t>(tail / q);
            DataCopy(dst[dstRow * LA_C0], src[off], fill);
            dstRow += (tail / q) * q;
        }
        if ((tail % q) != 0u) {
            fill.ndNum = 1;
            fill.nValue = static_cast<uint16_t>(tail % q);
            fill.dstNzMatrixStride = static_cast<uint32_t>(fill.nValue) * LA_C0;
            DataCopy(dst[dstRow * LA_C0], src[off], fill);
        }
    }

    __aicore__ inline void LoadQ(const LaTaskDesc& d)
    {
        LocalTensor<Tqk> a1(TPosition::A1, LA_L1_ADDR_Q, LA_A_ELEMS);
        if (qSeen_ != 0u) { WaitFlag<HardEvent::MTE1_MTE2>(EV_QF); } else { qSeen_ = 1u; }
        const uint32_t rowStride = tiling_->qRowStride;
        if (d.qRows > 0u) {
            LoadPanel(qGm_, d.qBase, a1, d.qRows, rowStride);
            FillPanelTail(qGm_, d.qBase, a1, d.qRows, rowStride);
        } else {
            // BSND pads qSeqlen to 256: a whole 128-row tile can sit past the
            // valid rows. Its output is never written; load the head's first
            // row instead so no out-of-bounds read or stale L1 panel occurs.
            const uint64_t headBase = d.qBase - static_cast<uint64_t>(d.qRowBase) * rowStride;
            LoadPanel(qGm_, headBase, a1, 1u, rowStride);
            FillPanelTail(qGm_, headBase, a1, 1u, rowStride);
        }
        SetFlag<HardEvent::MTE2_MTE1>(EV_Q);
    }

    __aicore__ inline void LoadK(const LaTaskDesc& d, uint32_t beat)
    {
        const uint32_t slot = beat % LA_K_L1_SLOTS;
        LocalTensor<Tqk> b1(TPosition::B1, KL1Off(beat), LA_B_ELEMS);
        // First touch of a slot is free (nothing split out of it yet); every
        // later reload waits the SplitB credit (one Set + one Wait per id).
        if (kSeen_[slot] != 0u) { WaitKFree(slot); } else { kSeen_[slot] = 1u; }
        // K rows: the visible window is masked in the AIV; the copy covers the
        // whole 128-row block whenever the GM has them (A3 computes whole
        // blocks; columns past visibleCols never win the max / feed exp).
        const uint64_t off = d.kvBase +
                             static_cast<uint64_t>(beat) * LA_KV_TILE * tiling_->kvRowStride;
        const uint32_t nValue = LaBeatGmRows(tiling_, beat);
        const uint32_t rowStride = tiling_->kvRowStride;
        if (nValue > 0u) {
            LoadPanel(kGm_, off, b1, nValue, rowStride);
            FillPanelTail(kGm_, off, b1, nValue, rowStride);
        } else {
            LoadPanel(kGm_, d.kvBase, b1, 1u, rowStride);
            FillPanelTail(kGm_, d.kvBase, b1, 1u, rowStride);
        }
        SetKLoaded(slot);
    }

    // Load one V tile; the tail duplicates leading valid rows so every PV lane
    // multiplies against finite data (0 * stale-NaN would poison O).
    // BNSD_V16 stores V prepacked as 128x128 fractal tiles whose fractal order
    // is (n1=S/16, d1=D/16) while the L1 panel ND2NZ produces (d1, n1); each
    // fractal is 16x16 b16 (512 B, 16 blocks of 32 B). Re-order one fractal
    // (16 blocks) per copy with a one-block source stride.
    __aicore__ inline void LoadV(const LaTaskDesc& d, uint32_t beat)
    {
        const uint32_t slot = beat % LA_V_L1_SLOTS;
        LocalTensor<Tv> b1(TPosition::B1, VL1Off(beat), LA_B_ELEMS);
        if (vSeen_[slot] != 0u) { WaitVFree(slot); } else { vSeen_[slot] = 1u; }
        if (tiling_->layoutMode == LA_LAYOUT_BNSD_V16) {
            constexpr uint32_t nFrac = LA_KV_TILE / LA_BLOCK_CUBE;
            constexpr uint32_t dFrac = LA_HEAD_DIM / LA_BLOCK_CUBE;
            constexpr uint32_t fracElems = LA_BLOCK_CUBE * LA_C0;
            const uint64_t tileOff = d.vPackedBase + static_cast<uint64_t>(beat) * LA_A_ELEMS;
            DataCopyParams cp;
            cp.blockCount = static_cast<uint16_t>(LA_BLOCK_CUBE);
            cp.blockLen = 1u;                                   // 32 B
            cp.srcStride = 0u;
            cp.dstStride = 0u;
            for (uint32_t d1 = 0; d1 < dFrac; ++d1) {
                for (uint32_t n1 = 0; n1 < nFrac; ++n1) {
                    const uint32_t srcOff = (n1 * dFrac + d1) * fracElems;
                    const uint32_t dstOff = (d1 * nFrac + n1) * fracElems;
                    DataCopy(b1[dstOff], vGm_[tileOff + srcOff], cp);
                }
            }
        } else {
            const uint64_t off = d.kvBase +
                                 static_cast<uint64_t>(beat) * LA_KV_TILE * tiling_->kvRowStride;
            const uint32_t nValue = LaBeatGmRows(tiling_, beat);
            const uint32_t rowStride = tiling_->kvRowStride;
            if (nValue > 0u) {
                LoadVPanel(vGm_, off, b1, nValue, rowStride);
                FillPanelTail(vGm_, off, b1, nValue, rowStride);
            } else {
                LoadVPanel(vGm_, d.kvBase, b1, 1u, rowStride);
                FillPanelTail(vGm_, d.kvBase, b1, 1u, rowStride);
            }
        }
        SetVLoaded(slot);
    }

    __aicore__ inline void PrefetchFront(const LaTaskDesc& d)
    {
        LoadQ(d);
        for (uint32_t beat = 0u; beat < LaMinU32(d.kvLoops, LA_K_L1_SLOTS); ++beat) {
            LoadK(d, beat);
        }
        for (uint32_t beat = 0u; beat < LaMinU32(d.kvLoops, LA_V_L1_SLOTS); ++beat) {
            LoadV(d, beat);
        }
    }

    // ---- L1 -> L0 movers (fixed 128-row whole-panel forms) ----
    // Interleaved L1 panel bytes == L0A Zn layout: identity 2D move.
    __aicore__ inline void SplitAWhole(LocalTensor<Tqk>& a2, LocalTensor<Tqk>& a1)
    {
        LoadData2DParamsV2 ld;
        ld.mStartPosition = 0;
        ld.kStartPosition = 0;
        ld.mStep = static_cast<uint16_t>(LA_R_BLOCKS);
        ld.kStep = LA_HEAD_DIM / LA_C0;
        ld.srcStride = static_cast<int32_t>(LA_R_BLOCKS);
        ld.dstStride = static_cast<uint16_t>(LA_R_BLOCKS);
        ld.ifTranspose = false;
        LoadData(a2, a1, ld);
    }

    __aicore__ inline void SplitAWholeP(LocalTensor<Tv>& a2, LocalTensor<Tv>& a1)
    {
        LoadData2DParamsV2 ld;
        ld.mStartPosition = 0;
        ld.kStartPosition = 0;
        ld.mStep = static_cast<uint16_t>(LA_R_BLOCKS);
        ld.kStep = LA_HEAD_DIM / LA_C0;
        ld.srcStride = static_cast<int32_t>(LA_R_BLOCKS);
        ld.dstStride = static_cast<uint16_t>(LA_R_BLOCKS);
        ld.ifTranspose = false;
        LoadData(a2, a1, ld);
    }

    // K stored (kv, hd) row-major equals the (K=hd, N=kv) Zn layout: straight move.
    __aicore__ inline void SplitBForQk(LocalTensor<Tqk>& b2, LocalTensor<Tqk>& b1)
    {
        LoadData2DParams ld;
        ld.repeatTimes = static_cast<uint16_t>(LA_KV_BLOCKS * (LA_HEAD_DIM / LA_C0));
        ld.srcStride = 1;
        ld.dstGap = 0;
        ld.ifTranspose = false;
        LoadData(b2, b1, ld);
    }

    // V is (K=kv, N=hd) row-major and needs an in-flight Nz -> Zn transpose.
    __aicore__ inline void SplitBForPv(LocalTensor<Tv>& b2, LocalTensor<Tv>& b1)
    {
        constexpr uint32_t dstOffset = (LA_HEAD_DIM / LA_BLOCK_CUBE) * LA_BLOCK_CUBE * LA_C0;
        constexpr uint32_t srcOffset = LA_BLOCK_CUBE * LA_C0;
        LoadData2dTransposeParams ld;
        ld.startIndex = 0;
        ld.repeatTimes = LA_HEAD_DIM / LA_C0;
        ld.srcStride = LA_HEAD_DIM / LA_BLOCK_CUBE;
        ld.dstGap = 0;
        ld.dstFracGap = 0;
        for (uint32_t i = 0; i < LA_KV_BLOCKS; ++i) {
            LoadDataWithTranspose(b2[i * dstOffset], b1[i * srcOffset], ld);
        }
    }

    // ---- cross-core handshake (mode 4, explicit per-sub literals both sides) ----
    __aicore__ inline void NotifySReady()
    {
        CrossCoreSetFlag<4, PIPE_FIX>(LA_FLAG_S_READY);
        CrossCoreSetFlag<4, PIPE_FIX>(LA_FLAG_S_READY + LA_FLAG_SUB_STRIDE);
    }
    __aicore__ inline void NotifyPvReady()
    {
        CrossCoreSetFlag<4, PIPE_FIX>(LA_FLAG_PV_READY);
        CrossCoreSetFlag<4, PIPE_FIX>(LA_FLAG_PV_READY + LA_FLAG_SUB_STRIDE);
    }
    __aicore__ inline void NotifyPFree()
    {
        CrossCoreSetFlag<4, PIPE_MTE1>(LA_FLAG_P_FREE);
        CrossCoreSetFlag<4, PIPE_MTE1>(LA_FLAG_P_FREE + LA_FLAG_SUB_STRIDE);
    }
    __aicore__ inline void WaitPReady()
    {
        CrossCoreWaitFlag<4>(LA_FLAG_P_READY);
        CrossCoreWaitFlag<4>(LA_FLAG_P_READY + LA_FLAG_SUB_STRIDE);
    }
    __aicore__ inline void WaitSFree()
    {
        CrossCoreWaitFlag<4>(LA_FLAG_S_FREE);
        CrossCoreWaitFlag<4>(LA_FLAG_S_FREE + LA_FLAG_SUB_STRIDE);
    }
    __aicore__ inline void WaitPvFree()
    {
        CrossCoreWaitFlag<4>(LA_FLAG_PV_FREE);
        CrossCoreWaitFlag<4>(LA_FLAG_PV_FREE + LA_FLAG_SUB_STRIDE);
    }

    __aicore__ inline void FixpipeToSubs(LocalTensor<float>& co1, uint32_t ubOff, uint32_t nSize)
    {
        // L0C holds one 128 x nSize NZ matrix (C0 stride = 128 rows); sub s
        // reads rows [s*64, (s+1)*64) -> fractal offset begin * C0.
        for (uint32_t sub = 0; sub < 2u; ++sub) {
            LocalTensor<float> dst(TPosition::VECCALC, ubOff, LA_SUB_ROWS * nSize);
            FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> fp;
            fp.mSize = static_cast<uint16_t>(LA_SUB_ROWS);
            fp.nSize = static_cast<uint16_t>(nSize);
            fp.srcStride = static_cast<uint16_t>(LA_R);
            fp.dstStride = nSize;
            fp.subBlockId = (sub != 0u);
            Fixpipe<float, float, LA_CFG_ROW_MAJOR_UB>(dst, co1[sub * LA_SUB_ROWS * LA_C0], fp);
        }
    }

    // One QK beat: L0B slot = beat parity (shared with the same-beat PV split),
    // L0C S slot = beat parity. Issued on the same beat as the matching PV beat.
    __aicore__ inline void QkBeat(const LaTaskDesc& d, uint32_t beat)
    {
        const uint32_t kSlot = beat % LA_K_L1_SLOTS;
        const uint32_t bSlot = beat & 1u;
        LocalTensor<Tqk> b1(TPosition::B1, KL1Off(beat), LA_B_ELEMS);
        LocalTensor<Tqk> a2(TPosition::A2, LA_A2_ADDR_Q, LA_A_ELEMS);
        LocalTensor<Tqk> b2(TPosition::B2, LA_B2_QK + bSlot * LA_B2_SLOT_BYTES, LA_B_ELEMS);
        LocalTensor<float> co1(TPosition::CO1, LA_CO1_S + bSlot * LA_CO1_BYTES, LA_R * LA_HEAD_DIM);

        WaitKLoaded(kSlot);
        // SplitB only waits the same-parity Mmad two beats back (or, for the
        // first beat of a slot, skips: the slot was never written yet).
        if (l0bSeen_[bSlot] != 0u) { WaitL0BFree(bSlot); } else { l0bSeen_[bSlot] = 1u; }
        SplitBForQk(b2, b1);
        SetKFree(kSlot);
        if (beat + LA_K_L1_SLOTS < d.kvLoops) {
            LoadK(d, beat + LA_K_L1_SLOTS);      // deep prefetch under the Mmad
        }
        SetFlag<HardEvent::MTE1_M>(EV_M_QK);
        WaitFlag<HardEvent::MTE1_M>(EV_M_QK);

        if (beat >= LA_S_RING) {
            WaitSFree();                        // S UB ring slot drained by both subs
        }
        // L0C parity: the Mmad waits the Fixpipe credit from the same-parity
        // beat two back (depth-1 credits, no in-beat self round-trip).
        if (fixSSeen_[bSlot] != 0u) { WaitFixmS(bSlot); } else { fixSSeen_[bSlot] = 1u; }
        MmadParams mp;
        mp.m = static_cast<uint16_t>(LA_R);
        mp.n = static_cast<uint16_t>(LA_KV_TILE);
        mp.k = static_cast<uint16_t>(LA_HEAD_DIM);
        mp.cmatrixInitVal = true;
        Mmad(co1, a2, b2, mp);
        SetL0BFree(bSlot);
        SetFlag<HardEvent::M_FIX>(EV_MFIX_S);
        WaitFlag<HardEvent::M_FIX>(EV_MFIX_S);

        FixpipeToSubs(co1, LA_UB_S + (beat % LA_S_RING) * LA_S_SLOT_BYTES, LA_KV_TILE);
        SetFixmS(bSlot);
        NotifySReady();
    }

    // One PV beat: L0B slot = beat parity (same pair as QK), L0C PV slot and
    // PV UB ring slot follow the cross-task counter pSeq_.
    __aicore__ inline void PvBeat(const LaTaskDesc& d, uint32_t beat)
    {
        const uint32_t vSlot = beat % LA_V_L1_SLOTS;
        const uint32_t bSlot = beat & 1u;
        const uint32_t cSlot = pSeq_ & 1u;
        LocalTensor<Tv> a1(TPosition::A1, PL1Off(pSeq_), LA_A_ELEMS);
        LocalTensor<Tv> b1(TPosition::B1, VL1Off(beat), LA_B_ELEMS);
        LocalTensor<Tv> a2(TPosition::A2, LA_A2_ADDR_P, LA_A_ELEMS);
        LocalTensor<Tv> b2(TPosition::B2, LA_B2_QK + bSlot * LA_B2_SLOT_BYTES, LA_B_ELEMS);
        LocalTensor<float> co1(TPosition::CO1, LA_CO1_PV + cSlot * LA_CO1_BYTES, LA_R * LA_HEAD_DIM);

        if (l0aSeen_ != 0u) { WaitFlag<HardEvent::M_MTE1>(EV_L0A_P); } else { l0aSeen_ = 1u; }
        WaitPReady();                            // both subs wrote this beat's P
        SplitAWholeP(a2, a1);
        NotifyPFree();                           // L1 P slot read: AIV may overwrite

        WaitVLoaded(vSlot);
        if (l0bSeen_[bSlot] != 0u) { WaitL0BFree(bSlot); } else { l0bSeen_[bSlot] = 1u; }
        SplitBForPv(b2, b1);
        SetVFree(vSlot);
        if (beat + LA_V_L1_SLOTS < d.kvLoops) {
            LoadV(d, beat + LA_V_L1_SLOTS);
        }
        // One MTE1 -> M flag issued after BOTH splits: the M pipe must see P (L0A) and
        // V (L0B) landed before Mmad reads them. Issuing it between the two splits (as
        // this used to) only orders the P move; Mmad could start on a stale L0B.
        SetFlag<HardEvent::MTE1_M>(EV_M_PV);
        WaitFlag<HardEvent::MTE1_M>(EV_M_PV);

        if (fixPVSeen_[cSlot] != 0u) { WaitFixmPV(cSlot); } else { fixPVSeen_[cSlot] = 1u; }
        MmadParams mp;
        mp.m = static_cast<uint16_t>(LA_R);
        mp.n = static_cast<uint16_t>(LA_HEAD_DIM);
        mp.k = static_cast<uint16_t>(LA_KV_TILE);
        mp.cmatrixInitVal = true;
        Mmad(co1, a2, b2, mp);
        SetL0BFree(bSlot);
        SetFlag<HardEvent::M_MTE1>(EV_L0A_P);
        SetFlag<HardEvent::M_FIX>(EV_MFIX_PV);
        WaitFlag<HardEvent::M_FIX>(EV_MFIX_PV);

        if (beat >= LA_PV_RING) {
            WaitPvFree();
        }
        FixpipeToSubs(co1, LA_UB_PV + (pSeq_ % LA_PV_RING) * LA_PV_SLOT_BYTES, LA_HEAD_DIM);
        SetFixmPV(cSlot);
        NotifyPvReady();
        ++pSeq_;
    }

    __aicore__ inline void RunTask(const LaTaskDesc& d)
    {
        const uint32_t loops = d.kvLoops;
        // Q panel: wait the front copy, move it into L0A once for the whole task.
        LocalTensor<Tqk> a1(TPosition::A1, LA_L1_ADDR_Q, LA_A_ELEMS);
        LocalTensor<Tqk> a2(TPosition::A2, LA_A2_ADDR_Q, LA_A_ELEMS);
        WaitFlag<HardEvent::MTE2_MTE1>(EV_Q);
        SplitAWhole(a2, a1);
        SetFlag<HardEvent::MTE1_MTE2>(EV_QF);
        // Q panel must be in L0A before the first Mmad: self-paired MTE1 -> M.
        SetFlag<HardEvent::MTE1_M>(EV_M_QK);
        WaitFlag<HardEvent::MTE1_M>(EV_M_QK);
        // Prologue: lead the softmax by LA_QK_LEAD QK beats (0 on A5, so empty;
        // AIC and AIV advance on the same beat to keep mode-4 flags alternating).
        const uint32_t prologue = LaMinU32(loops, LA_QK_LEAD);
        for (uint32_t j = 0u; j < prologue; ++j) {
            QkBeat(d, j);
        }
        // Steady: QK(i) then PV(i) on the same beat keeps mode-4 flag sets and
        // AIV waits strictly alternating. Prefetch stays inside the task bound.
        for (uint32_t i = 0u; i < loops; ++i) {
            if (i + LA_QK_LEAD < loops) {
                QkBeat(d, i + LA_QK_LEAD);
            }
            PvBeat(d, i);
        }
        // Credit drain so S_FREE / PV_FREE counts stay conserved across tasks.
        const uint32_t drainS = LaMinU32(loops, LA_S_RING);
        for (uint32_t k = 0u; k < drainS; ++k) {
            WaitSFree();
        }
        const uint32_t drainPV = LaMinU32(loops, LA_PV_RING);
        for (uint32_t k = 0u; k < drainPV; ++k) {
            WaitPvFree();
        }
    }

    const __gm__ LaserAttentionArch35TilingData* tiling_{nullptr};
    GlobalTensor<Tqk> qGm_;
    GlobalTensor<Tqk> kGm_;
    GlobalTensor<Tv> vGm_;
    uint32_t coreIdx_{0};
    uint32_t pSeq_{0};
    // first-touch sentinels: every event id has exactly one Set and one Wait
    // site (sync-audit pairing); the first use of a slot skips the wait.
    uint32_t kSeen_[LA_K_L1_SLOTS]{0u, 0u, 0u};
    uint32_t vSeen_[LA_V_L1_SLOTS]{0u, 0u};
    uint32_t l0bSeen_[LA_B2_PARITY]{0u, 0u};
    uint32_t fixSSeen_[LA_S_PARITY]{0u, 0u};
    uint32_t fixPVSeen_[LA_PV_PARITY]{0u, 0u};
    uint32_t qSeen_{0u};
    uint32_t l0aSeen_{0u};
};

// ============================ AIV (vector) ============================
// Tv = P dtype; Tout = attention_out dtype (float, or bfloat16_t for mixed / raw BSND).
template <typename Tv, typename Tout>
class LaAiv {
public:
    __aicore__ inline void Init(const __gm__ LaserAttentionArch35TilingData* t, GM_ADDR attnOut, GM_ADDR lse)
    {
        tiling_ = t;
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ Tout*>(attnOut));
        hasLse_ = (lse != nullptr);
        if (hasLse_) {
            lseGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lse));
        }
        coreIdx_ = GetBlockIdx() >> 1;
        subIdx_ = GetSubBlockIdx();
        // GM scalars are read once into registers: taking a GM value directly as
        // a vector instruction operand is unreliable on arch35.
        scaleV_ = t->scaleValue;
        pUbSeq_ = 0u;
        begin_ = subIdx_ * LA_SUB_ROWS;
        nRows_ = LA_SUB_ROWS;
        pSlotSet_[0] = PUB_NEVER;
        pSlotSet_[1] = PUB_NEVER;
    }

    __aicore__ inline void Process()
    {
        for (uint32_t taskIdx = coreIdx_; taskIdx < tiling_->taskNum; taskIdx += tiling_->usedCoreNum) {
            LaTaskDesc d;
            LaParseTask(tiling_, taskIdx, d);
            RunTask(d);
        }
    }

private:
    static constexpr int32_t EV_VS = EVENT_ID0;       // scope-visible + V->MTE3 pair
    static constexpr int32_t EV_MTE3_OUT = EVENT_ID1; // O buffer MTE3 read pair
    static constexpr int32_t EV_PUB0 = EVENT_ID2;     // P UB slot credits
    static constexpr int32_t EV_PUB1 = EVENT_ID3;
    static constexpr int32_t EV_MTE3_LSE = EVENT_ID4; // scalar -> MTE3 for LSE store
    static constexpr uint32_t PUB_NEVER = 0xFFFFFFFFu;

    __aicore__ inline __local_mem__ float* UbF32(uint32_t off) const
    {
        LocalTensor<float> t(TPosition::VECCALC, off, 8);
        return (__local_mem__ float*)t.GetPhyAddr();
    }
    __aicore__ inline __local_mem__ Tv* UbTv(uint32_t off) const
    {
        LocalTensor<Tv> t(TPosition::VECCALC, off, 8);
        return (__local_mem__ Tv*)t.GetPhyAddr();
    }
    __aicore__ inline LocalTensor<float> UbF32Tensor(uint32_t off, uint32_t elems) const
    {
        return LocalTensor<float>(TPosition::VECCALC, off, elems);
    }
    __aicore__ inline LocalTensor<Tv> UbTvTensor(uint32_t off, uint32_t elems) const
    {
        return LocalTensor<Tv>(TPosition::VECCALC, off, elems);
    }

    // Cross-core waits/sets address each sub through the same literal
    // expressions the peer uses, so every flag name is textually paired.
    __aicore__ inline void WaitSReady()
    {
        if (subIdx_ == 0u) { CrossCoreWaitFlag<4>(LA_FLAG_S_READY); }
        else { CrossCoreWaitFlag<4>(LA_FLAG_S_READY + LA_FLAG_SUB_STRIDE); }
    }
    __aicore__ inline void NotifySFree()
    {
        if (subIdx_ == 0u) { CrossCoreSetFlag<4, PIPE_V>(LA_FLAG_S_FREE); }
        else { CrossCoreSetFlag<4, PIPE_V>(LA_FLAG_S_FREE + LA_FLAG_SUB_STRIDE); }
    }
    __aicore__ inline void NotifyPReady()
    {
        if (subIdx_ == 0u) { CrossCoreSetFlag<4, PIPE_MTE3>(LA_FLAG_P_READY); }
        else { CrossCoreSetFlag<4, PIPE_MTE3>(LA_FLAG_P_READY + LA_FLAG_SUB_STRIDE); }
    }
    __aicore__ inline void WaitPFree()
    {
        if (subIdx_ == 0u) { CrossCoreWaitFlag<4>(LA_FLAG_P_FREE); }
        else { CrossCoreWaitFlag<4>(LA_FLAG_P_FREE + LA_FLAG_SUB_STRIDE); }
    }
    __aicore__ inline void WaitPvReady()
    {
        if (subIdx_ == 0u) { CrossCoreWaitFlag<4>(LA_FLAG_PV_READY); }
        else { CrossCoreWaitFlag<4>(LA_FLAG_PV_READY + LA_FLAG_SUB_STRIDE); }
    }
    __aicore__ inline void NotifyPvFree()
    {
        if (subIdx_ == 0u) { CrossCoreSetFlag<4, PIPE_V>(LA_FLAG_PV_FREE); }
        else { CrossCoreSetFlag<4, PIPE_V>(LA_FLAG_PV_FREE + LA_FLAG_SUB_STRIDE); }
    }

    // Mask row: columns [0, nReal) take clampVal, the rest LA_MINV (2 x 64 floats).
    __aicore__ inline void BuildMaskRow(uint32_t ubOff, uint32_t nReal, float clampVal)
    {
        __local_mem__ float* maskPtr = UbF32(ubOff);
        __VEC_SCOPE__
        {
            Mapi::RegTensor<float> vA, vB;
            uint32_t cFull = 64u;
            uint32_t c0 = (nReal < 64u) ? nReal : 64u;
            uint32_t c1 = (nReal > 64u) ? (nReal - 64u) : 0u;
            Mapi::MaskReg mFull = Mapi::UpdateMask<float>(cFull);
            Mapi::MaskReg m0 = Mapi::UpdateMask<float>(c0);
            Mapi::MaskReg m1 = Mapi::UpdateMask<float>(c1);
            Mapi::Duplicate(vA, LA_MINV, mFull);
            // Duplicate with a mask defaults to ZEROING; MERGING keeps unselected lanes.
            Mapi::Duplicate<float, Mapi::MaskMergeMode::MERGING>(vA, clampVal, m0);
            Mapi::DataCopy<float, Mapi::StoreDist::DIST_NORM>(maskPtr, vA, mFull);
            Mapi::Duplicate(vB, LA_MINV, mFull);
            Mapi::Duplicate<float, Mapi::MaskMergeMode::MERGING>(vB, clampVal, m1);
            Mapi::DataCopy<float, Mapi::StoreDist::DIST_NORM>(maskPtr + 64, vB, mFull);
        }
    }

    __aicore__ inline float SoftClampV() const
    {
        return AscendC::IsSameType<Tv, half>::value ? LA_SOFT_CLAMP_FP16 : LA_SOFT_CLAMP_BF16;
    }

    __aicore__ inline void CaCastF32To(Mapi::RegTensor<Tv>& dst, Mapi::RegTensor<float>& src, Mapi::MaskReg& mask)
    {
        if constexpr (AscendC::IsSameType<Tv, half>::value) {
            Mapi::Cast<half, float, LA_CAST_F32_TO_FP16>(dst, src, mask);
        } else {
            Mapi::Cast<bfloat16_t, float, LA_CAST_F32_TO_BF16>(dst, src, mask);
        }
    }

    // FA2 online softmax for one beat (64 rows x 128 cols), per-row folding:
    //   gm_new = max(gm_old, rowmax(scale*S)); dm = exp(gm_old - gm_new)
    //   P = exp(scale*S - gm_new) (invalid cols clamped -> exp(-large) ~ 0)
    //   l = l * dm + rowsum(P)
    // gm/dm/lsum rows are one 32 B BRC unit (LA_DM_ROW_FLOATS floats, all
    // equal); only the unit's lanes are stored.
    __aicore__ inline void SoftmaxRows(__local_mem__ float* sPtr, uint32_t pseq)
    {
        __local_mem__ float* lsumPtr = UbF32(LA_UB_LSUM);
        __local_mem__ float* maskPtr = UbF32(LA_UB_MASK);
        __local_mem__ float* maskBPtr = UbF32(LA_UB_MASKB);
        __local_mem__ float* rowmPtr = UbF32(LA_UB_ROWM);
        __local_mem__ float* dmPtr = UbF32(LA_UB_DM + (pseq % LA_DM_SLOTS) * LA_DM_BYTES);
        __local_mem__ Tv* pPtr = UbTv(LA_UB_P + (pseq % LA_P_UB_SLOTS) * LA_P_UB_SLOT_BYTES);
        const uint16_t nRows = static_cast<uint16_t>(nRows_);
        const float scale = scaleV_;
        __VEC_SCOPE__
        {
            Mapi::RegTensor<float> vS0, vS1, vA0, vA1, vNB0, vNB1;
            Mapi::RegTensor<float> vOld, vHm, vDraw, vR;
            uint32_t cFull = 64u;
            Mapi::MaskReg mFull = Mapi::UpdateMask<float>(cFull);
            uint32_t cRow = LA_DM_ROW_FLOATS;
            Mapi::MaskReg mRow = Mapi::UpdateMask<float>(cRow);
            Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vNB0, maskBPtr);
            Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vNB1, maskBPtr + 64);
            for (uint16_t r = 0; r < nRows; ++r) {
                const uint32_t ro = static_cast<uint32_t>(r) * LA_HEAD_DIM;
                const uint32_t rm = static_cast<uint32_t>(r) * LA_DM_ROW_FLOATS;
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vS0, sPtr + ro);
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vS1, sPtr + ro + 64);
                Mapi::Muls(vS0, vS0, scale, mFull);
                Mapi::Muls(vS1, vS1, scale, mFull);
                // Invalid columns pushed to MINV: never win the row max.
                Mapi::Min(vA0, vS0, vNB0, mFull);
                Mapi::Min(vA1, vS1, vNB1, mFull);
                Mapi::Max(vA0, vA0, vA1, mFull);
                Mapi::ReduceMax(vR, vA0, mFull);
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_BRC_B32>(vOld, rowmPtr + rm);
                Mapi::Max(vHm, vOld, vR, mFull);
                Mapi::DataCopy<float, Mapi::StoreDist::DIST_NORM>(rowmPtr + rm, vHm, mRow);
                Mapi::Sub(vDraw, vOld, vHm, mFull);
                Mapi::DataCopy<float, Mapi::StoreDist::DIST_NORM>(dmPtr + rm, vDraw, mRow);
            }
        }
        // scope 1's __local_mem__ writes must be visible to scope 2's BRC reads
        SetFlag<HardEvent::V_S>(EV_VS);
        WaitFlag<HardEvent::V_S>(EV_VS);
        __VEC_SCOPE__
        {
            Mapi::RegTensor<float> vS0, vS1, vA0, vN0, vN1;
            Mapi::RegTensor<float> vHm, vDm, vLs, vLo;
            Mapi::RegTensor<Tv> vT0, vT1;
            uint32_t cFull = 64u;
            Mapi::MaskReg mFull = Mapi::UpdateMask<float>(cFull);
            uint32_t cRow = LA_DM_ROW_FLOATS;
            Mapi::MaskReg mRow = Mapi::UpdateMask<float>(cRow);
            Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vN0, maskPtr);
            Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vN1, maskPtr + 64);
            for (uint16_t r = 0; r < nRows; ++r) {
                const uint32_t ro = static_cast<uint32_t>(r) * LA_HEAD_DIM;
                const uint32_t rm = static_cast<uint32_t>(r) * LA_DM_ROW_FLOATS;
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_BRC_B32>(vHm, rowmPtr + rm);
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_BRC_B32>(vDm, dmPtr + rm);
                Mapi::Exp(vDm, vDm, mFull);
                // All lanes equal after Exp: OUpdateBeat's BRC read is clean.
                Mapi::DataCopy<float, Mapi::StoreDist::DIST_NORM>(dmPtr + rm, vDm, mRow);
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
                Mapi::Add(vA0, vS0, vS1, mFull);
                Mapi::ReduceSum(vLs, vA0, mFull);
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_BRC_B32>(vLo, lsumPtr + rm);
                Mapi::Mul(vLo, vLo, vDm, mFull);
                Mapi::Add(vLo, vLo, vLs, mFull);
                Mapi::DataCopy<float, Mapi::StoreDist::DIST_NORM>(lsumPtr + rm, vLo, mRow);
                CaCastF32To(vT0, vS0, mFull);
                CaCastF32To(vT1, vS1, mFull);
                Mapi::DataCopy<Tv, Mapi::StoreDist::DIST_PACK_B32>(pPtr + ro, vT0, mFull);
                Mapi::DataCopy<Tv, Mapi::StoreDist::DIST_PACK_B32>(pPtr + ro + 64, vT1, mFull);
            }
        }
        SetFlag<HardEvent::V_S>(EV_VS);
        WaitFlag<HardEvent::V_S>(EV_VS);
    }

    // P: UB row-major -> L1 A1 ring slot through the A5 CV channel (MTE3).
    // Whole-panel interleaved layout: fractal base of column group g is
    // g * R * C0, this sub's rows contiguous inside each fractal.
    __aicore__ inline void CopyPToL1(uint32_t pseq)
    {
        LocalTensor<Tv> pU(TPosition::VECCALC, LA_UB_P + (pseq % LA_P_UB_SLOTS) * LA_P_UB_SLOT_BYTES,
                           LA_SUB_ROWS * LA_HEAD_DIM);
        LocalTensor<Tv> pL1(TPosition::A1, PL1Off(pseq), LA_A_ELEMS);
        SetFlag<HardEvent::V_MTE3>(EV_VS);
        WaitFlag<HardEvent::V_MTE3>(EV_VS);
        DataCopyParams cp;
        cp.blockCount = static_cast<uint16_t>(LA_BLOCK_CUBE);             // rows per descriptor
        cp.blockLen = 1u;                                                 // 32B = 16 T
        cp.srcStride = static_cast<uint16_t>(LA_HEAD_DIM / LA_C0 - 1u);   // 7 chunks between rows
        cp.dstStride = 0u;                                                // contiguous in fractal
        for (uint32_t c = 0; c < LA_SUB_ROWS / LA_BLOCK_CUBE; ++c) {
            const uint32_t ubBase = c * LA_BLOCK_CUBE * LA_HEAD_DIM;
            const uint32_t rowBase = begin_ + c * LA_BLOCK_CUBE;
            for (uint32_t g = 0; g < LA_HEAD_DIM / LA_C0; ++g) {
                const uint32_t dstOff = g * LA_R * LA_C0 + rowBase * LA_C0;
                DataCopy(pL1[dstOff], pU[ubBase + g * LA_C0], cp);
            }
        }
        PipeBarrier<PIPE_MTE3>();
        NotifyPReady();
    }

    // O_run = O_run * dm + PV, dm from SoftmaxRows under the same pseq.
    __aicore__ inline void OUpdateBeat(uint32_t pvseq)
    {
        WaitPvReady();
        __local_mem__ float* oPtr = UbF32(LA_UB_O);
        __local_mem__ float* pvPtr = UbF32(LA_UB_PV + (pvseq % LA_PV_RING) * LA_PV_SLOT_BYTES);
        __local_mem__ float* dmPtr = UbF32(LA_UB_DM + (pvseq % LA_DM_SLOTS) * LA_DM_BYTES);
        const uint16_t nRows = static_cast<uint16_t>(nRows_);
        __VEC_SCOPE__
        {
            Mapi::RegTensor<float> vO0, vO1, vP0, vP1, vDm;
            uint32_t cFull = 64u;
            Mapi::MaskReg mFull = Mapi::UpdateMask<float>(cFull);
            for (uint16_t r = 0; r < nRows; ++r) {
                const uint32_t ro = static_cast<uint32_t>(r) * LA_HEAD_DIM;
                const uint32_t rm = static_cast<uint32_t>(r) * LA_DM_ROW_FLOATS;
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_BRC_B32>(vDm, dmPtr + rm);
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
        // Vector pipe drained the PV and dm slots.
        NotifyPvFree();
    }

    __aicore__ inline void ZeroBuffers()
    {
        LocalTensor<float> oAcc = UbF32Tensor(LA_UB_O, LA_SUB_ROWS * LA_HEAD_DIM);
        Duplicate(oAcc, 0.0f, LA_SUB_ROWS * LA_HEAD_DIM);
        LocalTensor<float> rowm = UbF32Tensor(LA_UB_ROWM, LA_SUB_ROWS * LA_DM_ROW_FLOATS);
        LocalTensor<float> lsum = UbF32Tensor(LA_UB_LSUM, LA_SUB_ROWS * LA_DM_ROW_FLOATS);
        Duplicate(rowm, LA_MINV, LA_SUB_ROWS * LA_DM_ROW_FLOATS);
        Duplicate(lsum, 0.0f, LA_SUB_ROWS * LA_DM_ROW_FLOATS);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CaCastOut(Mapi::RegTensor<Tout>& dst, Mapi::RegTensor<float>& src, Mapi::MaskReg& mask)
    {
        if constexpr (AscendC::IsSameType<Tout, bfloat16_t>::value) {
            Mapi::Cast<bfloat16_t, float, LA_CAST_F32_TO_BF16>(dst, src, mask);
        }
        // float Tout: no cast needed (caller stores fp32 directly).
    }

    // out = O_run / l, then FP32 store or BF16 cast (mixed / raw BSND) + store.
    // The bf16 staging reuses the head of the O area already consumed by the
    // current 16-row chunk (see the bf16 branch below).
    __aicore__ inline void WriteOutput(const LaTaskDesc& d)
    {
        __local_mem__ float* oPtr = UbF32(LA_UB_O);
        __local_mem__ float* lsumPtr = UbF32(LA_UB_LSUM);
        const uint16_t nRows = static_cast<uint16_t>(nRows_);
        const bool bsndOut = tiling_->layoutMode == LA_LAYOUT_BSND;
        const uint64_t outRowStride = bsndOut
            ? static_cast<uint64_t>(tiling_->headNum) * LA_HEAD_DIM
            : LA_HEAD_DIM;
        const uint16_t outDstStride = bsndOut
            ? static_cast<uint16_t>((tiling_->headNum - 1u) * (LA_HEAD_DIM * sizeof(Tout) / 32u))
            : 0u;
        if constexpr (AscendC::IsSameType<Tout, float>::value) {
            __VEC_SCOPE__
            {
                Mapi::RegTensor<float> vO0, vO1, vI;
                uint32_t cFull = 64u;
                Mapi::MaskReg mFull = Mapi::UpdateMask<float>(cFull);
                for (uint16_t r = 0; r < nRows; ++r) {
                    const uint32_t ro = static_cast<uint32_t>(r) * LA_HEAD_DIM;
                    const uint32_t rm = static_cast<uint32_t>(r) * LA_DM_ROW_FLOATS;
                    Mapi::DataCopy<float, Mapi::LoadDist::DIST_BRC_B32>(vI, lsumPtr + rm);
                    Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vO0, oPtr + ro);
                    Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vO1, oPtr + ro + 64);
                    Mapi::Div(vO0, vO0, vI, mFull);
                    Mapi::Div(vO1, vO1, vI, mFull);
                    Mapi::DataCopy<float, Mapi::StoreDist::DIST_NORM>(oPtr + ro, vO0, mFull);
                    Mapi::DataCopy<float, Mapi::StoreDist::DIST_NORM>(oPtr + ro + 64, vO1, mFull);
                }
            }
            SetFlag<HardEvent::V_MTE3>(EV_MTE3_OUT);
            WaitFlag<HardEvent::V_MTE3>(EV_MTE3_OUT);
            LocalTensor<float> outL = UbF32Tensor(LA_UB_O, LA_SUB_ROWS * LA_HEAD_DIM);
            const uint32_t outRows = LaValidOutRows(tiling_, d.qRowBase + begin_, nRows);
            if (outRows > 0u) {
                DataCopyParams cp;
                cp.blockCount = static_cast<uint16_t>(outRows);
                cp.blockLen = static_cast<uint16_t>(LA_HEAD_DIM * sizeof(float) / 32u);  // 512B
                cp.srcStride = 0;
                cp.dstStride = outDstStride;
                DataCopy(outGm_[d.qBase + static_cast<uint64_t>(begin_) * outRowStride], outL, cp);
            }
            SetFlag<HardEvent::MTE3_V>(EV_MTE3_OUT);
            WaitFlag<HardEvent::MTE3_V>(EV_MTE3_OUT);
        } else {
            // bf16 (mixed / raw BSND): per 16-row chunks, cast into the head of
            // the O area (which the chunk itself has just consumed: 16 bf16 rows
            // = 4 KB = the first 8 fp32 O rows' bytes, below the next chunk's
            // reads) and store with one multi-block descriptor. Avoids staging
            // through the P ring, whose last MTE3 read has no paired credit here.
            LocalTensor<Tout> oView(TPosition::VECCALC, LA_UB_O, 8);
            __local_mem__ Tout* outPtr = (__local_mem__ Tout*)oView.GetPhyAddr();
            for (uint32_t c = 0; c < LA_SUB_ROWS / LA_BLOCK_CUBE; ++c) {
                __VEC_SCOPE__
                {
                    Mapi::RegTensor<float> vO0, vO1, vI;
                    Mapi::RegTensor<Tout> vT0, vT1;
                    uint32_t cFull = 64u;
                    Mapi::MaskReg mFull = Mapi::UpdateMask<float>(cFull);
                    for (uint16_t r = 0; r < static_cast<uint16_t>(LA_BLOCK_CUBE); ++r) {
                        const uint32_t src = (static_cast<uint32_t>(c) * LA_BLOCK_CUBE + r) * LA_HEAD_DIM;
                        const uint32_t rm = (static_cast<uint32_t>(c) * LA_BLOCK_CUBE + r) * LA_DM_ROW_FLOATS;
                        Mapi::DataCopy<float, Mapi::LoadDist::DIST_BRC_B32>(vI, lsumPtr + rm);
                        Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vO0, oPtr + src);
                        Mapi::DataCopy<float, Mapi::LoadDist::DIST_NORM>(vO1, oPtr + src + 64);
                        Mapi::Div(vO0, vO0, vI, mFull);
                        Mapi::Div(vO1, vO1, vI, mFull);
                        CaCastOut(vT0, vO0, mFull);
                        CaCastOut(vT1, vO1, mFull);
                        Mapi::DataCopy<Tout, Mapi::StoreDist::DIST_PACK_B32>(outPtr + r * LA_HEAD_DIM, vT0, mFull);
                        Mapi::DataCopy<Tout, Mapi::StoreDist::DIST_PACK_B32>(outPtr + r * LA_HEAD_DIM + 64, vT1,
                                                                            mFull);
                    }
                }
                SetFlag<HardEvent::V_MTE3>(EV_MTE3_OUT);
                WaitFlag<HardEvent::V_MTE3>(EV_MTE3_OUT);
                const uint32_t firstRow = d.qRowBase + begin_ + c * LA_BLOCK_CUBE;
                const uint32_t outRows = LaValidOutRows(tiling_, firstRow, LA_BLOCK_CUBE);
                if (outRows > 0u) {
                    LocalTensor<Tout> outL(TPosition::VECCALC, LA_UB_O, LA_BLOCK_CUBE * LA_HEAD_DIM);
                    DataCopyParams cp;
                    cp.blockCount = static_cast<uint16_t>(outRows);
                    cp.blockLen = static_cast<uint16_t>(LA_HEAD_DIM * sizeof(Tout) / 32u);  // 256B
                    cp.srcStride = 0;
                    cp.dstStride = outDstStride;
                    DataCopy(outGm_[d.qBase + (static_cast<uint64_t>(begin_) + c * LA_BLOCK_CUBE) * outRowStride],
                             outL, cp);
                }
                // MTE3 has read the staged 4 KB; the next chunk's cast may overwrite it.
                SetFlag<HardEvent::MTE3_V>(EV_MTE3_OUT);
                WaitFlag<HardEvent::MTE3_V>(EV_MTE3_OUT);
            }
        }
    }

    static constexpr uint32_t PL1Off(uint32_t seq)
    {
        return LA_L1_ADDR_P + (seq % LA_P_RING) * LA_P_SLOT_BYTES;
    }

    __aicore__ inline void SoftmaxBeat(const LaTaskDesc& d, uint32_t beat)
    {
        const uint32_t pseq = pUbSeq_;
        ++pUbSeq_;
        WaitSReady();
        __local_mem__ float* sPtr = UbF32(LA_UB_S + (beat % LA_S_RING) * LA_S_SLOT_BYTES);

        uint32_t nReal = LaBeatVisible(d, beat);
        if (nReal == 0u) {
            nReal = 1u;   // floor guard; tiling keeps visibleCols >= 1 and kvLoops covers it
        }
        BuildMaskRow(LA_UB_MASKB, nReal, LA_BIGV);
        BuildMaskRow(LA_UB_MASK, nReal, SoftClampV());
        // P UB slot credit: wait the MTE3 of LA_P_UB_SLOTS beats back; skip when the
        // slot was never written (first touch would deadlock).
        const uint32_t slot = pseq % LA_P_UB_SLOTS;
        if (pSlotSet_[slot] != PUB_NEVER) {
            pSlotSet_[slot] = PUB_NEVER;
            WaitFlag<HardEvent::MTE3_V>(slot == 0u ? EV_PUB0 : EV_PUB1);
        }
        SoftmaxRows(sPtr, pseq);
        NotifySFree();
        if (beat >= LA_P_RING) {
            WaitPFree();      // L1 P ring slot read by the MTE1 of the PV four beats back
        }
        CopyPToL1(pseq);
        SetFlag<HardEvent::MTE3_V>(slot == 0u ? EV_PUB0 : EV_PUB1);
        pSlotSet_[slot] = pseq;
        // One-beat-delayed merge: fold the previous beat's PV while this softmax runs.
        if (beat > 0u) {
            OUpdateBeat(pseq - 1u);
        }
    }

    __aicore__ inline void RunTask(const LaTaskDesc& d)
    {
        const uint32_t loops = d.kvLoops;
        const uint32_t pvBase = pUbSeq_;
        ZeroBuffers();
        for (uint32_t i = 0u; i < loops; ++i) {
            SoftmaxBeat(d, i);
        }
        // Epilogue: merge the last beat's PV, drain P_FREE credits, then write out.
        OUpdateBeat(pvBase + loops - 1u);
        const uint32_t drainP = LaMinU32(loops, LA_P_RING);
        for (uint32_t k = 0u; k < drainP; ++k) {
            WaitPFree();
        }
        WriteOutput(d);
        WriteLse(d);
    }

    // A3 contract: softmax_log_max_sum = row_max + ln(row_sum) in FP32,
    // indexed by [B, N, qSeqlen]. A5's running gm already includes scale,
    // and lsum is the scaled exp sum, so LSE = gm + logf(lsum). Reuse the
    // P-clamp mask area (1 KB, dead after the last softmax beat) as staging.
    __aicore__ inline void WriteLse(const LaTaskDesc& d)
    {
        if (!hasLse_) {
            return;
        }
        LocalTensor<float> rowm = UbF32Tensor(LA_UB_ROWM, LA_SUB_ROWS * LA_DM_ROW_FLOATS);
        LocalTensor<float> lsum = UbF32Tensor(LA_UB_LSUM, LA_SUB_ROWS * LA_DM_ROW_FLOATS);
        LocalTensor<float> lseL(TPosition::VECCALC, LA_UB_MASK, LA_SUB_ROWS);
        const uint16_t nRows =
            static_cast<uint16_t>(LaValidOutRows(tiling_, d.qRowBase + begin_, nRows_));
        if (nRows == 0u) {
            return;
        }
        __local_mem__ float* rowmPtr = UbF32(LA_UB_ROWM);
        __local_mem__ float* lsumPtr = UbF32(LA_UB_LSUM);
        // Device has no scalar logf; compute gm + ln(lsum) with RegBase and
        // park each row's LSE in its 32B-aligned lsum BRC unit for scalar gather.
        __VEC_SCOPE__
        {
            Mapi::RegTensor<float> vM, vL, vLse;
            uint32_t cRow = LA_DM_ROW_FLOATS;
            Mapi::MaskReg mRow = Mapi::UpdateMask<float>(cRow);
            for (uint16_t r = 0; r < nRows; ++r) {
                const uint32_t rm = static_cast<uint32_t>(r) * LA_DM_ROW_FLOATS;
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_BRC_B32>(vM, rowmPtr + rm);
                Mapi::DataCopy<float, Mapi::LoadDist::DIST_BRC_B32>(vL, lsumPtr + rm);
                Mapi::Log<float, Mapi::MaskMergeMode::ZEROING>(vLse, vL, mRow);
                Mapi::Add<float, Mapi::MaskMergeMode::ZEROING>(vLse, vLse, vM, mRow);
                Mapi::DataCopy<float, Mapi::StoreDist::DIST_NORM>(lsumPtr + rm, vLse, mRow);
            }
        }
        SetFlag<HardEvent::V_S>(EV_VS);
        WaitFlag<HardEvent::V_S>(EV_VS);
        for (uint16_t r = 0; r < nRows; ++r) {
            lseL.SetValue(r, lsum.GetValue(static_cast<uint32_t>(r) * LA_DM_ROW_FLOATS));
        }
        // MTE3 blockLen is in 32 B blocks: pad the store to 8 floats. Raw BSND
        // allocates LSE padded to Align256, so the extra lanes stay in bounds
        // and belong to rows outside the valid window.
        const uint16_t nStore = static_cast<uint16_t>((nRows + 7u) / 8u * 8u);
        for (uint16_t r = nRows; r < nStore; ++r) {
            lseL.SetValue(r, 0.0f);
        }
        SetFlag<HardEvent::S_MTE3>(EV_MTE3_LSE);
        WaitFlag<HardEvent::S_MTE3>(EV_MTE3_LSE);
        DataCopyParams cp;
        cp.blockCount = 1;
        cp.blockLen = static_cast<uint16_t>(nStore * sizeof(float) / 32u);
        cp.srcStride = 0;
        cp.dstStride = 0;
        const uint64_t lseRowBase = d.lseRowBase + begin_;
        DataCopy(lseGm_[lseRowBase], lseL, cp);
        SetFlag<HardEvent::MTE3_S>(EV_MTE3_LSE);
        WaitFlag<HardEvent::MTE3_S>(EV_MTE3_LSE);
    }

    const __gm__ LaserAttentionArch35TilingData* tiling_{nullptr};
    GlobalTensor<Tout> outGm_;
    GlobalTensor<float> lseGm_;
    bool hasLse_{false};
    uint32_t coreIdx_{0};
    uint32_t subIdx_{0};
    uint32_t begin_{0};
    uint32_t nRows_{LA_SUB_ROWS};
    uint32_t pUbSeq_{0};
    float scaleV_{0.0f};
    uint32_t pSlotSet_[2]{PUB_NEVER, PUB_NEVER};
};

}  // namespace arch35
}  // namespace laser_attention
}  // namespace ops

#endif  // LASER_ATTENTION_ARCH35_FUSION_KERNEL_H
