#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adv_api/activation/silu.h"
#include "fused_gdn_conv_qkv_gate_tiling_data.h"

using namespace AscendC;

namespace {

constexpr int32_t kStripeW = 64;
constexpr int32_t kMaxStripeCols = 256;

__aicore__ inline int32_t AlignUp32(int32_t v)
{
    return (v + 31) / 32 * 32;
}

__aicore__ inline int32_t MinInt(int32_t a, int32_t b)
{
    return (a < b) ? a : b;
}

__aicore__ inline int32_t MaxInt(int32_t a, int32_t b)
{
    return (a > b) ? a : b;
}

template <typename D>
__aicore__ inline int32_t RowGapBlocks(int32_t rowStrideElems, int32_t cw)
{
    constexpr int32_t elemBytes = sizeof(D);
    const int32_t rowBytes = rowStrideElems * elemBytes;
    return (rowBytes - AlignUp32(cw * elemBytes)) / 32;
}

template <typename T>
class GdnConvQkvGateKernel {
public:
    __aicore__ inline void Init(GM_ADDR qkv, GM_ADDR convWeight, GM_ADDR convCache, GM_ADDR cuSeqlens,
                                GM_ADDR convReadIndices, GM_ADDR convWriteIndices, GM_ADDR initialState,
                                GM_ADDR a, GM_ADDR b, GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR qOut, GM_ADDR kOut,
                                GM_ADDR vOut, GM_ADDR gOut, GM_ADDR betaOut, GM_ADDR convCacheOut,
                                const FusedGdnConvQkvGateTilingData* td)
    {
        gQkv.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qkv));
        gWeight.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(convWeight));
        gCacheIn.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(convCache));
        gCacheOut.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(convCacheOut));
        gCu.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cuSeqlens));
        gRIdx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(convReadIndices));
        gWIdx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(convWriteIndices));
        gInit.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(initialState));
        gA.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(a));
        gB.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(b));
        gALog.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aLog));
        gDtBias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dtBias));
        gQOut.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qOut));
        gKOut.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kOut));
        gVOut.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vOut));
        gGOut.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gOut));
        gBetaOut.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(betaOut));

        t = *td;
        blockIdx = static_cast<int32_t>(GetBlockIdx());
        blockNum = static_cast<int32_t>(GetBlockNum());
        if (blockNum <= 0) {
            blockNum = 1;
        }
    }

    __aicore__ inline void Process()
    {
        if (t.num_tokens <= 0 || t.num_seqs <= 0) {
            return;
        }
        const int64_t hist = t.kernel_size - 1;
        const int64_t rowsMax = t.token_tile + hist;
        const int64_t colAlign = (sizeof(T) == 4) ? 8 : 16;
        const int64_t totalBlocks = (t.conv_dim + colAlign - 1) / colAlign;
        const int64_t bd = (t.block_dim > 0) ? t.block_dim : static_cast<int64_t>(blockNum);
        const int64_t maxBlocksPerCore = (totalBlocks + bd - 1) / bd;
        int64_t maxCoreWidth = maxBlocksPerCore * colAlign;
        if (maxCoreWidth > t.conv_dim) {
            maxCoreWidth = t.conv_dim;
        }
        int64_t pwfMax = (maxCoreWidth + kStripeW - 1) / kStripeW * kStripeW;
        if (pwfMax > kMaxStripeCols) {
            pwfMax = kMaxStripeCols;
        }
        const int64_t gateElems = t.gate_tile_elems;
        const int64_t smallElems = (t.num_v_heads + 15) / 16 * 16;

        // Allocate UB buffers.
        pipe.InitBuffer(bInF32, static_cast<uint32_t>(rowsMax * pwfMax * 4));
        if constexpr (!IsSameType<T, float>::value) {
            pipe.InitBuffer(bInNative, static_cast<uint32_t>(rowsMax * pwfMax * sizeof(T)));
            pipe.InitBuffer(bOutNative, static_cast<uint32_t>(t.token_tile * pwfMax * sizeof(T)));
        }
        pipe.InitBuffer(bAcc, static_cast<uint32_t>(t.token_tile * pwfMax * 4));
        pipe.InitBuffer(bWeight, static_cast<uint32_t>(t.kernel_size * pwfMax * 4));

        pipe.InitBuffer(bGateBias, static_cast<uint32_t>(gateElems * 4));
        pipe.InitBuffer(bGateNegExp, static_cast<uint32_t>(gateElems * 4));
        pipe.InitBuffer(bGateX, static_cast<uint32_t>(gateElems * 4));
        pipe.InitBuffer(bGateT1, static_cast<uint32_t>(gateElems * 4));
        pipe.InitBuffer(bGateT2, static_cast<uint32_t>(gateElems * 4));
        pipe.InitBuffer(bGateT3, static_cast<uint32_t>(gateElems * 4));
        pipe.InitBuffer(bGateInNative, static_cast<uint32_t>(gateElems * sizeof(T)));
        pipe.InitBuffer(bGateOutNative, static_cast<uint32_t>(gateElems * sizeof(T)));
        pipe.InitBuffer(bHead0, static_cast<uint32_t>(smallElems * 4));
        pipe.InitBuffer(bHead1, static_cast<uint32_t>(smallElems * 4));
        pipe.InitBuffer(bHead2, static_cast<uint32_t>(smallElems * 4));
        pipe.InitBuffer(bCacheStg, static_cast<uint32_t>((hist + 1) * pwfMax * sizeof(T)));

        inF32 = bInF32.Get<float>();
        if constexpr (!IsSameType<T, float>::value) {
            inNative = bInNative.Get<T>();
            outNative = bOutNative.Get<T>();
        }
        acc = bAcc.Get<float>();
        wF32 = bWeight.Get<float>();

        gateBias = bGateBias.Get<float>();
        gateNegExp = bGateNegExp.Get<float>();
        gateX = bGateX.Get<float>();
        gateT1 = bGateT1.Get<float>();
        gateT2 = bGateT2.Get<float>();
        gateT3 = bGateT3.Get<float>();
        gateInNative = bGateInNative.Get<T>();
        gateOutNative = bGateOutNative.Get<T>();
        head0 = bHead0.Get<float>();
        head1 = bHead1.Get<float>();
        head2 = bHead2.Get<float>();
        cacheStg = bCacheStg.Get<T>();
        cacheZero = cacheStg[static_cast<int32_t>(hist * pwfMax)];

        ProcessStripes();
        ProcessGate();
    }

private:
    template <typename D>
    __aicore__ inline void LoadRows(const LocalTensor<float>& dstF32, const LocalTensor<D>& native, int64_t dstRowOffset,
                                    const GlobalTensor<D>& gm, int64_t gmOffset, int32_t numRows, int32_t cw,
                                    int64_t gmRowStride, int32_t rowStrideElems)
    {
        const uint32_t blockLen = static_cast<uint32_t>(cw * static_cast<int32_t>(sizeof(D)));
        const uint32_t srcStride = static_cast<uint32_t>((gmRowStride - cw) * static_cast<int64_t>(sizeof(D)));
        const uint32_t dstStride = static_cast<uint32_t>(RowGapBlocks<D>(rowStrideElems, cw));
        if constexpr (IsSameType<D, float>::value) {
            DataCopyExtParams ext{static_cast<uint16_t>(numRows), blockLen, srcStride, dstStride, 0};
            DataCopyPadExtParams<float> pad;
            pad.isPad = false;
            pad.leftPadding = 0;
            pad.rightPadding = 0;
            DataCopyPad(dstF32[dstRowOffset * rowStrideElems], gm[gmOffset], ext, pad);
        } else {
            DataCopyExtParams ext{static_cast<uint16_t>(numRows), blockLen, srcStride, dstStride, 0};
            DataCopyPadExtParams<D> pad;
            pad.isPad = false;
            pad.leftPadding = 0;
            pad.rightPadding = 0;
            DataCopyPad(native[dstRowOffset * rowStrideElems], gm[gmOffset], ext, pad);
        }
    }

    template <typename D>
    __aicore__ inline void StoreRows(const GlobalTensor<D>& gm, int64_t gmOffset, const LocalTensor<D>& native,
                                     int32_t srcRowOffset, int32_t numRows, int32_t cw, int64_t gmRowStride,
                                     int32_t rowStrideElems)
    {
        const uint32_t blockLen = static_cast<uint32_t>(cw * static_cast<int32_t>(sizeof(D)));
        const uint32_t srcStride = static_cast<uint32_t>(RowGapBlocks<D>(rowStrideElems, cw));
        const uint32_t dstStride = static_cast<uint32_t>((gmRowStride - cw) * static_cast<int64_t>(sizeof(D)));
        DataCopyExtParams ext{static_cast<uint16_t>(numRows), blockLen, srcStride, dstStride, 0};
        DataCopyPad(gm[gmOffset], native[srcRowOffset * rowStrideElems], ext);
    }

    __aicore__ inline void ProcessStripes()
    {
        const int64_t hist = t.kernel_size - 1;
        const int32_t align = (sizeof(T) == 4) ? 8 : 16;
        const int64_t totalBlocks = (t.conv_dim + align - 1) / align;
        const int64_t b0 = static_cast<int64_t>(blockIdx) * totalBlocks / blockNum;
        const int64_t b1 = static_cast<int64_t>(blockIdx + 1) * totalBlocks / blockNum;
        int32_t c0 = static_cast<int32_t>(b0 * align);
        int32_t c1 = static_cast<int32_t>(b1 * align);
        if (c1 > static_cast<int32_t>(t.conv_dim)) {
            c1 = static_cast<int32_t>(t.conv_dim);
        }
        if (c0 >= c1) {
            return;
        }
        const int32_t bounds[4] = {0, static_cast<int32_t>(t.key_dim), static_cast<int32_t>(2 * t.key_dim),
                                   static_cast<int32_t>(t.conv_dim)};
        for (int32_t seg = 0; seg < 3; ++seg) {
            const int32_t a = MaxInt(c0, bounds[seg]);
            const int32_t b = MinInt(c1, bounds[seg + 1]);
            if (a >= b) {
                continue;
            }
            const int32_t segStart = bounds[seg];
            const int32_t segLen = bounds[seg + 1] - bounds[seg];
            for (int32_t cs = a; cs < b; cs += kMaxStripeCols) {
                const int32_t ce = MinInt(b, cs + kMaxStripeCols);
                const int32_t cw = ce - cs;
                const int32_t pwf = (cw + kStripeW - 1) / kStripeW * kStripeW;
                ProcessStripe(cs, cw, seg, cs - segStart, segLen, hist, pwf);
            }
        }
    }

    __aicore__ inline void ProcessStripe(int32_t c0, int32_t cw, int32_t outId, int32_t outColStart,
                                         int32_t outRowLen, int64_t hist, int32_t pwf)
    {
        const int64_t C = t.conv_dim;
        const int64_t H = t.cache_hist;
        const int64_t W = t.cache_stride;
        const int64_t off = t.cache_col_offset;
        const int64_t K = t.kernel_size;
        const int64_t TT = t.token_tile;

        // Load conv weights for this stripe into wF32 [K, pwf].
        {
            const uint32_t blockLen = static_cast<uint32_t>(cw * static_cast<int32_t>(sizeof(T)));
            const uint32_t srcStride = static_cast<uint32_t>((C - cw) * static_cast<int64_t>(sizeof(T)));
            const uint32_t dstStride = static_cast<uint32_t>(RowGapBlocks<T>(pwf, cw));
            if constexpr (IsSameType<T, float>::value) {
                DataCopyExtParams ext{static_cast<uint16_t>(K), blockLen, srcStride, dstStride, 0};
                DataCopyPadExtParams<float> pad;
                pad.isPad = false;
                pad.leftPadding = 0;
                pad.rightPadding = 0;
                DataCopyPad(wF32, gWeight[c0], ext, pad);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                DataCopyExtParams ext{static_cast<uint16_t>(K), blockLen, srcStride, dstStride, 0};
                DataCopyPadExtParams<T> pad;
                pad.isPad = false;
                pad.leftPadding = 0;
                pad.rightPadding = 0;
                DataCopyPad(inNative, gWeight[c0], ext, pad);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(wF32, inNative, RoundMode::CAST_NONE, static_cast<uint32_t>(K * pwf));
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
            }
        }

        BinaryRepeatParams rp;
        rp.dstBlkStride = 1;
        rp.src0BlkStride = 1;
        rp.src1BlkStride = 1;
        rp.dstRepStride = static_cast<uint8_t>(pwf / 8);
        rp.src0RepStride = static_cast<uint8_t>(pwf / 8);
        rp.src1RepStride = 0;
        const int32_t numChunks = pwf / kStripeW;

        for (int64_t s = 0; s < t.num_seqs; ++s) {
            const int32_t s0 = gCu.GetValue(static_cast<uint32_t>(s));
            const int32_t s1 = gCu.GetValue(static_cast<uint32_t>(s + 1));
            const int32_t L = s1 - s0;
            if (L <= 0) {
                continue;
            }
            const int32_t ri = gRIdx.GetValue(static_cast<uint32_t>(s));
            const int32_t wi = gWIdx.GetValue(static_cast<uint32_t>(s));
            const bool ini = (gInit.GetValue(static_cast<uint32_t>(s)) != 0);

            bool firstTile = true;
            for (int32_t t0 = 0; t0 < L; t0 += static_cast<int32_t>(TT)) {
                const int32_t tt = MinInt(static_cast<int32_t>(TT), L - t0);
                const int32_t rows = tt + static_cast<int32_t>(hist);
                const int32_t prefixEnd = MinInt(t0 + rows, static_cast<int32_t>(hist));
                const int32_t pCount = MaxInt(0, prefixEnd - t0);
                const int32_t qStartRow = MaxInt(t0, static_cast<int32_t>(hist));
                const int32_t qCount = t0 + rows - qStartRow;
                const int32_t qRowOff = qStartRow - t0;

                if (!firstTile) {
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                    if constexpr (IsSameType<T, float>::value) {
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
                    }
                }
                if (pCount > 0 && ini && ri >= 0) {
                    LoadRows(inF32, inNative, 0, gCacheIn, (static_cast<int64_t>(ri) * H + t0) * W + off + c0,
                             pCount, cw, W, pwf);
                }
                if (qCount > 0) {
                    const int64_t qRowBase = static_cast<int64_t>(s0) + qStartRow - hist;
                    LoadRows(inF32, inNative, qRowOff, gQkv, qRowBase * C + c0, qCount, cw, C, pwf);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                if constexpr (!IsSameType<T, float>::value) {
                    Cast(inF32, inNative, RoundMode::CAST_NONE, static_cast<uint32_t>(rows * pwf));
                    PipeBarrier<PIPE_V>();
                }
                if (pCount > 0 && !(ini && ri >= 0)) {
                    Duplicate(inF32, 0.0f, static_cast<int32_t>(pCount * pwf));
                    PipeBarrier<PIPE_V>();
                    if constexpr (!IsSameType<T, float>::value) {
                        Cast(inNative, inF32, RoundMode::CAST_RINT, static_cast<uint32_t>(pCount * pwf));
                        PipeBarrier<PIPE_V>();
                    }
                }

                // acc[t, :] = sum_k inF32[t+k, :] * wF32[k, :]
                const uint8_t rep = static_cast<uint8_t>(tt);
                for (int32_t ch = 0; ch < numChunks; ++ch) {
                    const int32_t colOff = ch * kStripeW;
                    for (int32_t k = 0; k < static_cast<int32_t>(K); ++k) {
                        if (k == 0) {
                            Mul(acc[colOff], inF32[k * pwf + colOff], wF32[k * pwf + colOff],
                                static_cast<uint64_t>(kStripeW), rep, rp);
                        } else {
                            MulAddDst(acc[colOff], inF32[k * pwf + colOff], wF32[k * pwf + colOff],
                                      static_cast<uint64_t>(kStripeW), rep, rp);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                }
                Silu(inF32, acc, static_cast<uint32_t>(tt * pwf));
                PipeBarrier<PIPE_V>();

                if (!firstTile) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                }
                const int64_t outRowBase = static_cast<int64_t>(s0 + t0);
                if constexpr (IsSameType<T, float>::value) {
                    const uint32_t blockLen = static_cast<uint32_t>(cw * 4);
                    const uint32_t srcStride = static_cast<uint32_t>(RowGapBlocks<float>(pwf, cw));
                    const uint32_t dstStride = static_cast<uint32_t>((outRowLen - cw) * 4);
                    DataCopyExtParams ext{static_cast<uint16_t>(tt), blockLen, srcStride, dstStride, 0};
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    if (outId == 0) {
                        DataCopyPad(gQOut[outRowBase * t.key_dim + outColStart], inF32, ext);
                    } else if (outId == 1) {
                        DataCopyPad(gKOut[outRowBase * t.key_dim + outColStart], inF32, ext);
                    } else {
                        DataCopyPad(gVOut[outRowBase * t.value_dim + outColStart], inF32, ext);
                    }
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
                } else {
                    Cast(outNative, inF32, RoundMode::CAST_RINT, static_cast<uint32_t>(tt * pwf));
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    const uint32_t blockLen = static_cast<uint32_t>(cw * static_cast<int32_t>(sizeof(T)));
                    const uint32_t srcStride = static_cast<uint32_t>(RowGapBlocks<T>(pwf, cw));
                    const uint32_t dstStride = static_cast<uint32_t>((outRowLen - cw) * static_cast<int64_t>(sizeof(T)));
                    DataCopyExtParams ext{static_cast<uint16_t>(tt), blockLen, srcStride, dstStride, 0};
                    if (outId == 0) {
                        DataCopyPad(gQOut[outRowBase * t.key_dim + outColStart], outNative, ext);
                    } else if (outId == 1) {
                        DataCopyPad(gKOut[outRowBase * t.key_dim + outColStart], outNative, ext);
                    } else {
                        DataCopyPad(gVOut[outRowBase * t.value_dim + outColStart], outNative, ext);
                    }
                }
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                firstTile = false;
            }
            if (!firstTile) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                if constexpr (IsSameType<T, float>::value) {
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
                }
            }

            // In-place cache update for this sequence.
            if (wi >= 0) {
                if (L <= static_cast<int32_t>(TT)) {
                    WriteCacheInPlace(L, wi, c0, cw, hist, pwf);
                } else {
                    WriteCache(s1, L, ri, wi, ini, c0, cw, hist, pwf);
                }
            }
        }
    }

    __aicore__ inline void WriteCacheInPlace(int32_t L, int32_t wi, int32_t c0, int32_t cw, int64_t hist,
                                             int32_t pwf)
    {
        const int64_t H = t.cache_hist;
        const int64_t W = t.cache_stride;
        const int64_t off = t.cache_col_offset;
        const int64_t rowBase = static_cast<int64_t>(wi) * H * W + off + c0;
        LocalTensor<T> src;
        if constexpr (IsSameType<T, float>::value) {
            src = inF32;
        } else {
            src = inNative;
        }
        if (hist > 0) {
            StoreRows(gCacheOut, rowBase, src, L, static_cast<int32_t>(hist), cw, W, pwf);
        }
        if (H > hist) {
            if constexpr (IsSameType<T, float>::value) {
                Duplicate(cacheZero, 0.0f, pwf);
            } else {
                Duplicate(acc, 0.0f, pwf);
                PipeBarrier<PIPE_V>();
                Cast(cacheZero, acc, RoundMode::CAST_RINT, static_cast<uint32_t>(pwf));
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            for (int64_t r = hist; r < H; ++r) {
                StoreRows(gCacheOut, rowBase + r * W, cacheZero, 0, 1, cw, W, pwf);
            }
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID7);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID7);
    }

    __aicore__ inline void WriteCache(int32_t s1, int32_t L, int32_t ri, int32_t wi, bool ini, int32_t c0,
                                      int32_t cw, int64_t hist, int32_t pwf)
    {
        const int64_t C = t.conv_dim;
        const int64_t H = t.cache_hist;
        const int64_t W = t.cache_stride;
        const int64_t off = t.cache_col_offset;

        if (H > hist) {
            if constexpr (IsSameType<T, float>::value) {
                Duplicate(cacheZero, 0.0f, pwf);
            } else {
                Duplicate(inF32, 0.0f, pwf);
                PipeBarrier<PIPE_V>();
                Cast(cacheZero, inF32, RoundMode::CAST_RINT, static_cast<uint32_t>(pwf));
            }
            PipeBarrier<PIPE_V>();
        }
        if (hist > 0) {
            const int32_t qRows = MinInt(static_cast<int32_t>(hist), L);
            const int32_t pRows = static_cast<int32_t>(hist) - qRows;
            bool usedVec = false;
            if (pRows > 0) {
                if (ini && ri >= 0) {
                    const int64_t srcOff = (static_cast<int64_t>(ri) * H + L) * W + off + c0;
                    const uint32_t blockLen = static_cast<uint32_t>(cw * static_cast<int32_t>(sizeof(T)));
                    const uint32_t srcStride = static_cast<uint32_t>((W - cw) * static_cast<int64_t>(sizeof(T)));
                    const uint32_t dstStride = static_cast<uint32_t>(RowGapBlocks<T>(pwf, cw));
                    DataCopyExtParams ext{static_cast<uint16_t>(pRows), blockLen, srcStride, dstStride, 0};
                    DataCopyPadExtParams<T> pad;
                    pad.isPad = false;
                    pad.leftPadding = 0;
                    pad.rightPadding = 0;
                    DataCopyPad(cacheStg, gCacheIn[srcOff], ext, pad);
                } else {
                    if constexpr (IsSameType<T, float>::value) {
                        Duplicate(cacheStg, 0.0f, static_cast<int32_t>(pRows * pwf));
                    } else {
                        Duplicate(inF32, 0.0f, static_cast<int32_t>(pRows * pwf));
                        PipeBarrier<PIPE_V>();
                        Cast(cacheStg, inF32, RoundMode::CAST_RINT,
                             static_cast<uint32_t>(pRows * pwf));
                    }
                    usedVec = true;
                }
            }
            if (qRows > 0) {
                const int64_t srcOff = static_cast<int64_t>(s1 - qRows) * C + c0;
                const uint32_t blockLen = static_cast<uint32_t>(cw * static_cast<int32_t>(sizeof(T)));
                const uint32_t srcStride = static_cast<uint32_t>((C - cw) * static_cast<int64_t>(sizeof(T)));
                const uint32_t dstStride = static_cast<uint32_t>(RowGapBlocks<T>(pwf, cw));
                DataCopyExtParams ext{static_cast<uint16_t>(qRows), blockLen, srcStride, dstStride, 0};
                DataCopyPadExtParams<T> pad;
                pad.isPad = false;
                pad.leftPadding = 0;
                pad.rightPadding = 0;
                DataCopyPad(cacheStg[pRows * pwf], gQkv[srcOff], ext, pad);
            }
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID5);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID5);
            if (usedVec) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            }
            const int64_t dstOff = (static_cast<int64_t>(wi) * H) * W + off + c0;
            StoreRows(gCacheOut, dstOff, cacheStg, 0, static_cast<int32_t>(hist), cw, W, pwf);
        }
        if (H > hist) {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            const int64_t rowBase = static_cast<int64_t>(wi) * H * W + off + c0;
            for (int64_t r = hist; r < H; ++r) {
                StoreRows(gCacheOut, rowBase + r * W, cacheZero, 0, 1, cw, W, pwf);
            }
        }
        // Ensure cache staging buffers are free before the next sequence reuses them.
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID7);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID7);
    }

    __aicore__ inline void ProcessGate()
    {
        if (t.compute_gate == 0) {
            return;
        }
        const int64_t numTok = t.num_tokens;
        const int64_t hv = t.num_v_heads;
        const int64_t tStart = static_cast<int64_t>(blockIdx) * numTok / blockNum;
        const int64_t tEnd = static_cast<int64_t>(blockIdx + 1) * numTok / blockNum;
        if (tStart >= tEnd) {
            return;
        }
        const int64_t GT = t.gate_tile_tokens;
        const int32_t hvI = static_cast<int32_t>(hv);
        const int32_t HG = (hvI + 15) / 16 * 16;
        const uint32_t rowBytesNative = static_cast<uint32_t>(HG * static_cast<int32_t>(sizeof(T)));
        const uint32_t rowBytesF32 = static_cast<uint32_t>(HG * 4);
        const uint32_t gapNative = (rowBytesNative - static_cast<uint32_t>(AlignUp32(hvI * static_cast<int32_t>(sizeof(T))))) / 32;
        const uint32_t gapF32 = (rowBytesF32 - static_cast<uint32_t>(AlignUp32(hvI * 4))) / 32;

        // Load dt_bias and a_log, compute -exp(a_log).
        {
            DataCopyExtParams ext{1, static_cast<uint32_t>(hv * 4), 0, 0, 0};
            DataCopyPadExtParams<float> pad;
            pad.isPad = false;
            pad.leftPadding = 0;
            pad.rightPadding = 0;
            DataCopyPad(head0, gDtBias[0], ext, pad);
            DataCopyPad(head1, gALog[0], ext, pad);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Exp(head2, head1, HG);
            PipeBarrier<PIPE_V>();
            Muls(head2, head2, -1.0f, HG);
            PipeBarrier<PIPE_V>();
            int64_t rowsNeeded = (tEnd - tStart < GT) ? (tEnd - tStart) : GT;
            for (int64_t r = 0; r < rowsNeeded; ++r) {
                Adds(gateBias[static_cast<int32_t>(r * HG)], head0, 0.0f, HG);
                Adds(gateNegExp[static_cast<int32_t>(r * HG)], head2, 0.0f, HG);
            }
            PipeBarrier<PIPE_V>();
        }

        bool firstGateTile = true;
        for (int64_t t0 = tStart; t0 < tEnd; t0 += GT) {
            const int32_t gt = static_cast<int32_t>((tEnd - t0 < GT) ? (tEnd - t0) : GT);
            const int32_t n = gt * HG;
            const int64_t elemOff = t0 * hv;

            // ---- g_out = -exp(a_log) * softplus(a + dt_bias) ----
            if (!firstGateTile) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
            }
            {
                const uint32_t blockLen = static_cast<uint32_t>(hvI * static_cast<int32_t>(sizeof(T)));
                if constexpr (IsSameType<T, float>::value) {
                    DataCopyExtParams extIn{static_cast<uint16_t>(gt), blockLen, 0, gapF32, 0};
                    DataCopyPadExtParams<float> pad;
                    pad.isPad = false;
                    pad.leftPadding = 0;
                    pad.rightPadding = 0;
                    DataCopyPad(gateX, gA[elemOff], extIn, pad);
                } else {
                    DataCopyExtParams extIn{static_cast<uint16_t>(gt), blockLen, 0, gapNative, 0};
                    DataCopyPadExtParams<T> pad;
                    pad.isPad = false;
                    pad.leftPadding = 0;
                    pad.rightPadding = 0;
                    DataCopyPad(gateInNative, gA[elemOff], extIn, pad);
                }
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (!firstGateTile) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            }
            if constexpr (!IsSameType<T, float>::value) {
                Cast(gateX, gateInNative, RoundMode::CAST_NONE, static_cast<uint32_t>(n));
                PipeBarrier<PIPE_V>();
            }
            Add(gateX, gateX, gateBias, n);
            PipeBarrier<PIPE_V>();
            Relu(gateT2, gateX, n);
            PipeBarrier<PIPE_V>();
            Abs(gateT1, gateX, n);
            PipeBarrier<PIPE_V>();
            Muls(gateT1, gateT1, -1.0f, n);
            PipeBarrier<PIPE_V>();
            Exp(gateT1, gateT1, n);
            PipeBarrier<PIPE_V>();
            // Compensated log1p(u): log1p(u) = ln(1+u) + r/(1+u), r = u - (fl(1+u)-1),
            // preserving the negative softplus tail when u = exp(-|x|) is tiny.
            Adds(gateT3, gateT1, 1.0f, n);
            PipeBarrier<PIPE_V>();
            Adds(gateX, gateT3, -1.0f, n);
            PipeBarrier<PIPE_V>();
            Sub(gateT1, gateT1, gateX, n);
            PipeBarrier<PIPE_V>();
            Ln(gateX, gateT3, n);
            PipeBarrier<PIPE_V>();
            Div(gateT1, gateT1, gateT3, n);
            PipeBarrier<PIPE_V>();
            Add(gateX, gateX, gateT1, n);
            PipeBarrier<PIPE_V>();
            Add(gateT1, gateX, gateT2, n);
            PipeBarrier<PIPE_V>();
            Mul(gateT1, gateT1, gateNegExp, n);
            PipeBarrier<PIPE_V>();
            if constexpr (IsSameType<T, float>::value) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                const uint32_t blockLen = static_cast<uint32_t>(hvI * 4);
                DataCopyExtParams extOut{static_cast<uint16_t>(gt), blockLen, gapF32, 0, 0};
                DataCopyPad(gGOut[elemOff], gateT1, extOut);
            } else {
                Cast(gateOutNative, gateT1, RoundMode::CAST_RINT, static_cast<uint32_t>(n));
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                const uint32_t blockLen = static_cast<uint32_t>(hvI * static_cast<int32_t>(sizeof(T)));
                DataCopyExtParams extOut{static_cast<uint16_t>(gt), blockLen, gapNative, 0, 0};
                DataCopyPad(gGOut[elemOff], gateOutNative, extOut);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);

            // ---- beta_out = sigmoid(b) ----
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
            {
                const uint32_t blockLen = static_cast<uint32_t>(hvI * static_cast<int32_t>(sizeof(T)));
                if constexpr (IsSameType<T, float>::value) {
                    DataCopyExtParams extIn{static_cast<uint16_t>(gt), blockLen, 0, gapF32, 0};
                    DataCopyPadExtParams<float> pad;
                    pad.isPad = false;
                    pad.leftPadding = 0;
                    pad.rightPadding = 0;
                    DataCopyPad(gateX, gB[elemOff], extIn, pad);
                } else {
                    DataCopyExtParams extIn{static_cast<uint16_t>(gt), blockLen, 0, gapNative, 0};
                    DataCopyPadExtParams<T> pad;
                    pad.isPad = false;
                    pad.leftPadding = 0;
                    pad.rightPadding = 0;
                    DataCopyPad(gateInNative, gB[elemOff], extIn, pad);
                }
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            if constexpr (!IsSameType<T, float>::value) {
                Cast(gateX, gateInNative, RoundMode::CAST_NONE, static_cast<uint32_t>(n));
                PipeBarrier<PIPE_V>();
            }
            Muls(gateT1, gateX, -1.0f, n);
            PipeBarrier<PIPE_V>();
            Exp(gateT1, gateT1, n);
            PipeBarrier<PIPE_V>();
            Adds(gateT1, gateT1, 1.0f, n);
            PipeBarrier<PIPE_V>();
            Duplicate(gateT2, 1.0f, n);
            PipeBarrier<PIPE_V>();
            Div(gateT1, gateT2, gateT1, n);
            PipeBarrier<PIPE_V>();
            if constexpr (IsSameType<T, float>::value) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                const uint32_t blockLen = static_cast<uint32_t>(hvI * 4);
                DataCopyExtParams extOut{static_cast<uint16_t>(gt), blockLen, gapF32, 0, 0};
                DataCopyPad(gBetaOut[elemOff], gateT1, extOut);
            } else {
                Cast(gateOutNative, gateT1, RoundMode::CAST_RINT, static_cast<uint32_t>(n));
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                const uint32_t blockLen = static_cast<uint32_t>(hvI * static_cast<int32_t>(sizeof(T)));
                DataCopyExtParams extOut{static_cast<uint16_t>(gt), blockLen, gapNative, 0, 0};
                DataCopyPad(gBetaOut[elemOff], gateOutNative, extOut);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
            firstGateTile = false;
        }
        if (!firstGateTile) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        }
    }

    FusedGdnConvQkvGateTilingData t;
    int32_t blockIdx = 0;
    int32_t blockNum = 1;
    TPipe pipe;

    TBuf<TPosition::VECCALC> bInF32;
    TBuf<TPosition::VECCALC> bInNative;
    TBuf<TPosition::VECCALC> bOutNative;
    TBuf<TPosition::VECCALC> bAcc;
    TBuf<TPosition::VECCALC> bWeight;
    TBuf<TPosition::VECCALC> bGateBias;
    TBuf<TPosition::VECCALC> bGateNegExp;
    TBuf<TPosition::VECCALC> bGateX;
    TBuf<TPosition::VECCALC> bGateT1;
    TBuf<TPosition::VECCALC> bGateT2;
    TBuf<TPosition::VECCALC> bGateT3;
    TBuf<TPosition::VECCALC> bGateInNative;
    TBuf<TPosition::VECCALC> bGateOutNative;
    TBuf<TPosition::VECCALC> bHead0;
    TBuf<TPosition::VECCALC> bHead1;
    TBuf<TPosition::VECCALC> bHead2;
    TBuf<TPosition::VECCALC> bCacheStg;

    LocalTensor<float> inF32;
    LocalTensor<T> inNative;
    LocalTensor<T> outNative;
    LocalTensor<T> cacheStg;
    LocalTensor<T> cacheZero;
    LocalTensor<float> acc;
    LocalTensor<float> wF32;
    LocalTensor<float> gateBias;
    LocalTensor<float> gateNegExp;
    LocalTensor<float> gateX;
    LocalTensor<float> gateT1;
    LocalTensor<float> gateT2;
    LocalTensor<float> gateT3;
    LocalTensor<T> gateInNative;
    LocalTensor<T> gateOutNative;
    LocalTensor<float> head0;
    LocalTensor<float> head1;
    LocalTensor<float> head2;

    GlobalTensor<T> gQkv;
    GlobalTensor<T> gWeight;
    GlobalTensor<T> gCacheIn;
    GlobalTensor<T> gCacheOut;
    GlobalTensor<int32_t> gCu;
    GlobalTensor<int32_t> gRIdx;
    GlobalTensor<int32_t> gWIdx;
    GlobalTensor<uint8_t> gInit;
    GlobalTensor<T> gA;
    GlobalTensor<T> gB;
    GlobalTensor<float> gALog;
    GlobalTensor<float> gDtBias;
    GlobalTensor<T> gQOut;
    GlobalTensor<T> gKOut;
    GlobalTensor<T> gVOut;
    GlobalTensor<T> gGOut;
    GlobalTensor<T> gBetaOut;
};

template <typename T>
__aicore__ inline void RunKernel(GM_ADDR qkv, GM_ADDR convWeight, GM_ADDR convCache, GM_ADDR cuSeqlens,
                                 GM_ADDR convReadIndices, GM_ADDR convWriteIndices, GM_ADDR initialState,
                                 GM_ADDR a, GM_ADDR b, GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR qOut, GM_ADDR kOut,
                                 GM_ADDR vOut, GM_ADDR gOut, GM_ADDR betaOut, GM_ADDR convCacheOut,
                                 const FusedGdnConvQkvGateTilingData* td)
{
    GdnConvQkvGateKernel<T> kernel;
    kernel.Init(qkv, convWeight, convCache, cuSeqlens, convReadIndices, convWriteIndices, initialState, a, b,
                aLog, dtBias, qOut, kOut, vOut, gOut, betaOut, convCacheOut, td);
    kernel.Process();
}

}  // namespace

extern "C" __global__ __aicore__ void fused_gdn_conv_qkv_gate(
    GM_ADDR qkv, GM_ADDR convWeight, GM_ADDR convCache, GM_ADDR cuSeqlens, GM_ADDR convReadIndices,
    GM_ADDR convWriteIndices, GM_ADDR initialState, GM_ADDR a, GM_ADDR b, GM_ADDR aLog, GM_ADDR dtBias,
    GM_ADDR qOut, GM_ADDR kOut, GM_ADDR vOut, GM_ADDR gOut, GM_ADDR betaOut, GM_ADDR convCacheOut,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(FusedGdnConvQkvGateTilingData);
    GET_TILING_DATA_WITH_STRUCT(FusedGdnConvQkvGateTilingData, td, tiling);
    (void)workspace;
    if (td.num_tokens <= 0 || td.num_seqs <= 0) {
        return;
    }
    if (td.dtype_key == 1) {
        RunKernel<bfloat16_t>(qkv, convWeight, convCache, cuSeqlens, convReadIndices, convWriteIndices,
                              initialState, a, b, aLog, dtBias, qOut, kOut, vOut, gOut, betaOut, convCacheOut,
                              &td);
    } else if (td.dtype_key == 2) {
        RunKernel<half>(qkv, convWeight, convCache, cuSeqlens, convReadIndices, convWriteIndices, initialState,
                        a, b, aLog, dtBias, qOut, kOut, vOut, gOut, betaOut, convCacheOut, &td);
    } else {
        RunKernel<float>(qkv, convWeight, convCache, cuSeqlens, convReadIndices, convWriteIndices, initialState,
                         a, b, aLog, dtBias, qOut, kOut, vOut, gOut, betaOut, convCacheOut, &td);
    }
}
