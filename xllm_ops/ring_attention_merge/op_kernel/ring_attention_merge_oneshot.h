/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#ifndef RING_ATTENTION_MERGE_ONESHOT_H
#define RING_ATTENTION_MERGE_ONESHOT_H

#include "kernel_operator.h"

// Fused Ring-Attention one-shot softmax merge (single AIV pass, software pipelined).
//
// One call merges all K partial attention outputs of every row:
//
//     m      = max_k pm_k                         (clamped to -3e38)
//     w_k    = ps_k * exp(pm_k - m)
//     out    = sum_k po_k * (w_k / max(sum_k w_k, 1e-30))      (bf16)
//
// Ring attention attends one K/V block per call, so each block leaves a partial output
// normalised by its own exp-sum plus the two softmax statistics. This kernel reads every
// partial exactly once after all blocks have been attended: the traffic is K bf16 partials,
// their statistics and the bf16 output. An empty partial (pm=-inf, ps=0) weighs nothing; rows
// whose partials are all empty come out as zeros, exactly like the eager reference.
//
// Layout: po is [K, rows, cols] bf16 with partial k at po + k * rows * cols, pm and ps are
// [K, rows] fp32, out is [rows, cols] bf16. A ring-attention caller stores the partials of a
// layer as [K, heads, padded_rows, cols]; rows then is heads * padded_rows and the head-major
// output needs no transpose. All inputs stay fp32/bf16; the accumulation is fp32.
//
// Each AIV grid-strides over row groups of one tile. A group's K weight vectors are computed
// once in UB, then the K partial tiles stream through a ring of kPoBufs buffers: MTE2 keeps
// two loads in flight while the vector pipe casts the current tile to fp32 and folds it into
// the fp32 accumulator tile.
//
// The per-row scale needs no per-row scalar loop and no strided access. Every vector op runs
// over contiguous 64-lane repeats, one repeat being 64 consecutive columns of one row, so a
// repeat needs its row's weight on all 64 lanes. One Brcb turns the 64 weights of a partial
// into one 32B block per row (8 copies each); MulAddDst then reads that row's block for all
// 8 blocks of a repeat (block stride 0) while dst and the tile advance contiguously, once per
// 64-column segment of the tile. (A block stride of cols/8 on the tile would gather 8 rows per
// repeat instead, but strided vector accesses run about 65x slower than contiguous ones on
// this arch.)
//
// Event map (types have separate bit spaces):
//   MTE2_V ID0..2 (po buffer loaded)       ID4/5 (group stats loaded)
//   V_MTE2  ID0..2 (po buffer consumed)     ID4/5 (stats buffers consumed)
//   MTE3_V  ID0/1 (output tile store retired)
//   V_MTE3  ID6 (vector results visible to stores; set+wait pairs)

namespace RingAttentionMergeImpl {
using namespace AscendC;

constexpr int32_t kTileElems = 64 * 128;  // rows_per_group * cols of one tile
constexpr int32_t kStatLanes = 64;        // fp32 lanes of one stat / weight vector
constexpr int32_t kRepeatLanes = 64;      // fp32 lanes of one vector repeat
constexpr int32_t kMaxBlocks = 16;
constexpr int32_t kPoBufs = 3;
constexpr int32_t kRowBatch = 8;
constexpr float kMaxFloor = -3.0e38f;
constexpr float kSumFloor = 1.0e-30f;

// One raw UB region sliced by byte offsets; every sub-buffer 256B-aligned.
constexpr uint32_t kPoTileBytes = kTileElems * 2;           // bf16 tile
constexpr uint32_t kF32TileBytes = kTileElems * 4;          // fp32 tile
constexpr uint32_t kStatBytes = kStatLanes * 4;             // one [64] fp32 vector
constexpr uint32_t kWeightBytes = kMaxBlocks * kStatBytes;  // [blocks][64]
constexpr uint32_t kOffPoBuf = 0;                                      // kPoBufs bf16 tiles
constexpr uint32_t kOffPoF = kOffPoBuf + kPoBufs * kPoTileBytes;        // fp32 tile
constexpr uint32_t kOffAcc = kOffPoF + kF32TileBytes;                   // fp32 tile
constexpr uint32_t kOffOut = kOffAcc + kF32TileBytes;                   // 2 bf16 tiles
constexpr uint32_t kOffL1 = kOffOut + 2 * kPoTileBytes;                 // [64] per-row blocks
constexpr uint32_t kOffWeight = kOffL1 + kStatLanes * 32;               // [blocks][64]
constexpr uint32_t kOffPm = kOffWeight + kWeightBytes;                  // 2 x [blocks][64]
constexpr uint32_t kOffPs = kOffPm + 2 * kWeightBytes;                  // 2 x [blocks][64]
constexpr uint32_t kOffSum = kOffPs + 2 * kWeightBytes;                 // 5 x [64]
constexpr uint32_t kUbBytes = kOffSum + 5 * kStatBytes;                 // 171264, see the tiling

class RingMergeOneShot {
public:
    struct Params {
        GM_ADDR po;   // [blocks, rows, cols] bf16
        GM_ADDR pm;   // [blocks, rows] fp32
        GM_ADDR ps;   // [blocks, rows] fp32
        GM_ADDR out;  // [rows, cols] bf16
        int32_t rows;
        int32_t cols;
        int32_t blocks;
    };

    __aicore__ inline RingMergeOneShot(const Params& params, const LocalTensor<uint8_t>& ub) : p_(params), ub_(ub)
    {}

    __aicore__ inline void Run()
    {
        rows_ = p_.rows;
        cols_ = p_.cols;
        blocks_ = p_.blocks;
        // Tile rows: an fp32 tile holds kTileElems elements; a multiple of 8 keeps every row
        // group's stats on a 32B-aligned GM address.
        const int32_t fit = kTileElems / cols_ / kRowBatch * kRowBatch;
        rows_per_group_ = fit < kStatLanes ? fit : kStatLanes;
        // One tile row spans `half_rows` vector repeats (cols is a multiple of 64).
        half_rows_ = cols_ / kRepeatLanes;
        core_ = GetBlockIdx();
        cores_ = GetBlockNum();
        for (int32_t k = 0; k < blocks_; ++k) {
            poL_[k].SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p_.po) +
                static_cast<int64_t>(k) * rows_ * cols_);
            pmL_[k].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p_.pm) + static_cast<int64_t>(k) * rows_);
            psL_[k].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p_.ps) + static_cast<int64_t>(k) * rows_);
        }
        outG_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p_.out));
        poF_ = View(kOffPoF);
        acc_ = View(kOffAcc);
        l1_ = View(kOffL1);
        weight_ = View(kOffWeight);
        one_ = View(kOffSum + 4 * kStatBytes);
        // Brcb: the 64 weights -> one 32B block per row (8 copies each).
        brcb1_.dstBlkStride = 1;
        brcb1_.dstRepStride = 8;
        // One repeat: 64 columns of one row; every block reads that row's weight block, and
        // consecutive repeats step down the rows.
        fma_.dstBlkStride = 1;
        fma_.src0BlkStride = 1;
        fma_.src1BlkStride = 0;
        fma_.dstRepStride = static_cast<uint8_t>(8 * half_rows_);
        fma_.src0RepStride = static_cast<uint8_t>(8 * half_rows_);
        fma_.src1RepStride = 1;

        const int64_t groups = (static_cast<int64_t>(rows_) + rows_per_group_ - 1) / rows_per_group_;
        const int64_t cores = cores_;
        const int64_t myGroups = groups > core_ ? (groups - core_ + cores - 1) / cores : 0;
        if (myGroups <= 0) {
            return;
        }
        const int64_t tiles = myGroups * blocks_;
        const int64_t usedBufs = tiles < kPoBufs ? tiles : kPoBufs;

        Duplicate(one_, 1.0f, kStatLanes);
        PipeBarrier<PIPE_V>();
        // Prime the pipeline: the first group's stats and the first tiles.
        IssueStats(core_, 0, false);
        for (int64_t t = 0; t < usedBufs; ++t) {
            IssuePo(t, static_cast<uint32_t>(t), false);
        }

        for (int64_t t = 0; t < tiles; ++t) {
            const int64_t i = t / blocks_;
            const int32_t k = static_cast<int32_t>(t % blocks_);
            const uint32_t buf = static_cast<uint32_t>(t % kPoBufs);
            const uint32_t par = static_cast<uint32_t>(i & 1);
            const int64_t row0 = (core_ + i * cores) * rows_per_group_;
            const int32_t valid = ValidRows(row0);

            if (k == 0) {
                WaitFlag<HardEvent::MTE2_V>(EventOf(4 + par));
                // The next group's stats run ahead of this group's whole tile stream.
                if (i + 1 < myGroups) {
                    IssueStats(core_ + (i + 1) * cores, par ^ 1, i + 1 >= 2);
                }
                ComputeWeights(par);
                SetFlag<HardEvent::V_MTE2>(EventOf(4 + par));
                Duplicate(acc_, 0.0f, static_cast<uint32_t>(valid) * cols_);
                PipeBarrier<PIPE_V>();
            }

            // ---- fold partial k of this group into the accumulator tile ----------
            WaitFlag<HardEvent::MTE2_V>(EventOf(buf));
            auto po = Bf16View(kOffPoBuf + buf * kPoTileBytes);
            Cast(poF_, po, RoundMode::CAST_NONE, static_cast<uint32_t>(valid) * cols_);
            Brcb(l1_, weight_[k * kStatLanes], kStatLanes / kRowBatch, brcb1_);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EventOf(buf));
            if (t + kPoBufs < tiles) {
                IssuePo(t + kPoBufs, buf, true);
            }
            for (int32_t seg = 0; seg < half_rows_; ++seg) {
                const uint32_t base = static_cast<uint32_t>(seg) * kRepeatLanes;
                MulAddDst(acc_[base], poF_[base], l1_, static_cast<uint64_t>(kRepeatLanes),
                    static_cast<uint8_t>(valid), fma_);
            }
            PipeBarrier<PIPE_V>();

            if (k == blocks_ - 1) {
                auto outU = Bf16View(kOffOut + par * kPoTileBytes);
                // The tile stored two groups ago must have left before its reuse.
                if (i >= 2) {
                    WaitFlag<HardEvent::MTE3_V>(EventOf(par));
                }
                Cast(outU, acc_, RoundMode::CAST_RINT, static_cast<uint32_t>(valid) * cols_);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID6);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
                DataCopyPad(outG_[row0 * cols_], outU,
                    DataCopyExtParams{static_cast<uint16_t>(valid), static_cast<uint32_t>(cols_) * 2, 0, 0, 0});
                SetFlag<HardEvent::MTE3_V>(EventOf(par));
            }
        }

        PipeBarrier<PIPE_ALL>();
        // Every flag armed but never waited on is consumed here, so no event id carries a
        // stale flag into the next launch.
        for (int64_t b = 0; b < usedBufs; ++b) {
            WaitFlag<HardEvent::V_MTE2>(EventOf(static_cast<uint32_t>(b)));
        }
        for (uint32_t par = 0; par < 2 && static_cast<int64_t>(par) < myGroups; ++par) {
            WaitFlag<HardEvent::V_MTE2>(EventOf(4 + par));
            WaitFlag<HardEvent::MTE3_V>(EventOf(par));
        }
    }

private:
    __aicore__ inline static event_t EventOf(uint32_t idx)
    {
        return static_cast<event_t>(static_cast<uint32_t>(EVENT_ID0) + idx);
    }

    __aicore__ inline LocalTensor<float> View(uint32_t off)
    {
        return ub_[off].ReinterpretCast<float>();
    }

    __aicore__ inline LocalTensor<bfloat16_t> Bf16View(uint32_t off)
    {
        return ub_[off].ReinterpretCast<bfloat16_t>();
    }

    __aicore__ inline int32_t ValidRows(int64_t row0) const
    {
        const int64_t left = rows_ - row0;
        return left < rows_per_group_ ? static_cast<int32_t>(left) : rows_per_group_;
    }

    __aicore__ inline LocalTensor<float> StatBuf(uint32_t off, uint32_t par)
    {
        return View(off + par * kWeightBytes);
    }

    // Loads one bf16 partial tile into ring buffer `buf` and arms its MTE2_V event. With
    // `waitFree` the load queue stalls until the vector pipe has cast the buffer's previous
    // content (V_MTE2), so a refill never races it.
    __aicore__ inline void IssuePo(int64_t t, uint32_t buf, bool waitFree)
    {
        const int64_t g = core_ + (t / blocks_) * cores_;
        const int64_t row0 = g * rows_per_group_;
        const int32_t valid = ValidRows(row0);
        const int32_t k = static_cast<int32_t>(t % blocks_);
        auto dst = Bf16View(kOffPoBuf + buf * kPoTileBytes);
        if (waitFree) {
            WaitFlag<HardEvent::V_MTE2>(EventOf(buf));
        }
        DataCopyPad(dst, poL_[k][row0 * cols_],
            DataCopyExtParams{1, static_cast<uint32_t>(valid) * cols_ * 2, 0, 0, 0},
            DataCopyPadExtParams<bfloat16_t>{});
        SetFlag<HardEvent::MTE2_V>(EventOf(buf));
    }

    // Loads pm/ps of the group into parity set `par`, one 256B slot per partial ([blocks][64]),
    // and arms its MTE2_V event: one single-block copy per partial and array. The partials sit
    // rows apart, which overflows the 16-bit block stride of a 2D DataCopy at the production row
    // count, and DataCopyPad ignores the source stride of a multi-block copy on this arch.
    __aicore__ inline void IssueStats(int64_t g, uint32_t par, bool waitFree)
    {
        const int64_t row0 = g * rows_per_group_;
        const int32_t valid = ValidRows(row0);
        auto pmU = StatBuf(kOffPm, par);
        auto psU = StatBuf(kOffPs, par);
        const DataCopyExtParams copy{1, static_cast<uint32_t>(valid) * 4, 0, 0, 0};
        if (waitFree) {
            WaitFlag<HardEvent::V_MTE2>(EventOf(4 + par));
        }
        for (int32_t k = 0; k < blocks_; ++k) {
            DataCopyPad(pmU[k * kStatLanes], pmL_[k][row0], copy, DataCopyPadExtParams<float>{});
            DataCopyPad(psU[k * kStatLanes], psL_[k][row0], copy, DataCopyPadExtParams<float>{});
        }
        SetFlag<HardEvent::MTE2_V>(EventOf(4 + par));
    }

    // Turns the group's stats into the final per-row scale factors:
    //   weight[k] = ps_k * exp(pm_k - max(pm)) / max(sum_k(ps_k * exp(pm_k - max(pm))), floor)
    // Both reductions are pairwise trees (one barrier per level) that reuse the two stat
    // buffers as scratch: the max tree lands in `weight` (pm survives), the sum tree in the pm
    // buffer (pm is dead by then).
    __aicore__ inline void ComputeWeights(uint32_t par)
    {
        auto pmU = StatBuf(kOffPm, par);
        auto psU = StatBuf(kOffPs, par);
        auto maxv = View(kOffSum);
        auto guard = View(kOffSum + kStatBytes);
        auto inv = View(kOffSum + 2 * kStatBytes);
        const int32_t n = blocks_;

        int32_t active = n;
        bool fromPm = true;
        while (active > 1) {
            const int32_t half = active / 2;
            auto src = fromPm ? pmU : weight_;
            for (int32_t i = 0; i < half; ++i) {
                Max(weight_[i * kStatLanes], src[2 * i * kStatLanes], src[(2 * i + 1) * kStatLanes],
                    kStatLanes);
            }
            if (active & 1) {  // odd tail rides along; the floor never wins a real max
                Maxs(weight_[half * kStatLanes], src[(active - 1) * kStatLanes], kMaxFloor, kStatLanes);
            }
            PipeBarrier<PIPE_V>();
            active = half + (active & 1);
            fromPm = false;
        }
        Maxs(maxv, fromPm ? pmU[0] : weight_[0], kMaxFloor, kStatLanes);
        PipeBarrier<PIPE_V>();

        for (int32_t k = 0; k < n; ++k) {
            Sub(weight_[k * kStatLanes], pmU[k * kStatLanes], maxv, kStatLanes);
        }
        PipeBarrier<PIPE_V>();
        for (int32_t k = 0; k < n; ++k) {
            Exp(weight_[k * kStatLanes], weight_[k * kStatLanes], kStatLanes);
        }
        PipeBarrier<PIPE_V>();
        for (int32_t k = 0; k < n; ++k) {
            Mul(weight_[k * kStatLanes], weight_[k * kStatLanes], psU[k * kStatLanes], kStatLanes);
        }
        PipeBarrier<PIPE_V>();

        active = n;
        bool fromWeight = true;
        while (active > 1) {
            const int32_t half = active / 2;
            auto src = fromWeight ? weight_ : pmU;
            for (int32_t i = 0; i < half; ++i) {
                Add(pmU[i * kStatLanes], src[2 * i * kStatLanes], src[(2 * i + 1) * kStatLanes],
                    kStatLanes);
            }
            if (active & 1) {
                Adds(pmU[half * kStatLanes], src[(active - 1) * kStatLanes], 0.0f, kStatLanes);
            }
            PipeBarrier<PIPE_V>();
            active = half + (active & 1);
            fromWeight = false;
        }
        // inv = 1 / max(l, floor): a zero exp-sum keeps the scale factors at zero, so fully
        // masked rows emit zeros. Div (not the vrec approximation) matches the eager reference.
        Maxs(guard, fromWeight ? weight_[0] : pmU[0], kSumFloor, kStatLanes);
        PipeBarrier<PIPE_V>();
        Div(inv, one_, guard, kStatLanes);
        PipeBarrier<PIPE_V>();
        for (int32_t k = 0; k < n; ++k) {
            Mul(weight_[k * kStatLanes], weight_[k * kStatLanes], inv, kStatLanes);
        }
        PipeBarrier<PIPE_V>();
    }

    Params p_;
    LocalTensor<uint8_t> ub_;
    int32_t rows_ = 0;
    int32_t cols_ = 0;
    int32_t blocks_ = 0;
    int32_t rows_per_group_ = 0;
    int32_t half_rows_ = 0;
    int32_t core_ = 0;
    int32_t cores_ = 0;
    GlobalTensor<bfloat16_t> poL_[kMaxBlocks];
    GlobalTensor<float> pmL_[kMaxBlocks];
    GlobalTensor<float> psL_[kMaxBlocks];
    GlobalTensor<bfloat16_t> outG_;
    LocalTensor<float> poF_;
    LocalTensor<float> acc_;
    LocalTensor<float> l1_;
    LocalTensor<float> weight_;
    LocalTensor<float> one_;
    BrcbRepeatParams brcb1_{};
    BinaryRepeatParams fma_{};
};
}  // namespace RingAttentionMergeImpl

#endif  // RING_ATTENTION_MERGE_ONESHOT_H
