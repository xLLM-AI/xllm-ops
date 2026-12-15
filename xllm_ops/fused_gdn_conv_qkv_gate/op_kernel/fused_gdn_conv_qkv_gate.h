/* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef FUSED_GDN_CONV_QKV_GATE_H
#define FUSED_GDN_CONV_QKV_GATE_H

#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"

namespace FusedGdnConvQkvGateNs {

struct GdnConvParams {
    uint32_t numTokens;
    uint32_t numSeqs;
    uint32_t convDim;
    uint32_t keyDim;
    uint32_t valueDim;
    uint32_t numValueHeads;
    uint32_t kernelSize;
    uint32_t hist;
    uint32_t cacheHist;
    uint32_t cacheStride;
    uint32_t cacheColOffset;
    uint32_t numCacheSlots;
    uint32_t computeGate;
    uint32_t channelTile;
    uint32_t tokenChunk;
    uint32_t qTiles;
    uint32_t kTiles;
    uint32_t vTiles;
    uint32_t totalChanTiles;
    uint32_t blockDim;
    uint32_t maxTileWidth;
    uint32_t maxTileVec;
    uint32_t rawRowBytes;
    uint32_t floatRowBytes;
    uint32_t gateChunkRows;
    uint32_t poolBytes;
    uint32_t offWRaw;
    uint32_t offWF;
    uint32_t offInRaw;
    uint32_t offInF;
    uint32_t offOutF;
    uint32_t offOutRaw;
    uint32_t offTmp0;
    uint32_t offTmp1;
    uint32_t offTmp2;
    uint32_t offCacheRaw;
    uint32_t offZeroRaw;
    uint32_t offGateARaw;
    uint32_t offGateBRaw;
    uint32_t offGateAF;
    uint32_t offGateBF;
    uint32_t offGateDtPat;
    uint32_t offGateAlogPat;
    uint32_t offGateTmp0;
    uint32_t offGateTmp1;
    uint32_t offGateAlogHead;
    uint32_t offGateDtBiasHead;
    uint32_t offGateExpAlogHead;
};

inline constexpr uint32_t kVecAlign = 64U;

__aicore__ inline uint32_t Align64U(uint32_t v)
{
    return (v + kVecAlign - 1U) / kVecAlign * kVecAlign;
}

__aicore__ inline uint32_t Align32U(uint32_t v)
{
    return (v + 31U) / 32U * 32U;
}

__aicore__ inline int64_t CeilDivI64(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

template <typename T>
class FusedGdnConvQkvGateKernel {
public:
    static constexpr bool IS_FLOAT = std::is_same<T, float>::value;
    static constexpr uint32_t ELEM_BYTES = sizeof(T);
    static constexpr uint32_t FLOAT_BYTES = sizeof(float);

    __aicore__ inline FusedGdnConvQkvGateKernel() = default;

    __aicore__ inline void Init(AscendC::TPipe* pipe, GM_ADDR qkv, GM_ADDR convWeight, GM_ADDR convCache,
                                GM_ADDR cuSeqlens, GM_ADDR convReadIndices, GM_ADDR convWriteIndices,
                                GM_ADDR initialState, GM_ADDR a, GM_ADDR b, GM_ADDR aLog, GM_ADDR dtBias,
                                GM_ADDR qOut, GM_ADDR kOut, GM_ADDR vOut, GM_ADDR gOut, GM_ADDR betaOut,
                                GM_ADDR convCacheOut, const GdnConvParams& params)
    {
        pipe_ = pipe;
        params_ = params;
        qkvAddr_ = qkv;
        weightAddr_ = convWeight;
        cacheAddr_ = convCache;
        cuAddr_ = cuSeqlens;
        readIdxAddr_ = convReadIndices;
        writeIdxAddr_ = convWriteIndices;
        initStateAddr_ = initialState;
        aAddr_ = a;
        bAddr_ = b;
        aLogAddr_ = aLog;
        dtBiasAddr_ = dtBias;
        qOutAddr_ = qOut;
        kOutAddr_ = kOut;
        vOutAddr_ = vOut;
        gOutAddr_ = gOut;
        betaOutAddr_ = betaOut;
        cacheOutAddr_ = convCacheOut;

        qkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qkvAddr_));
        weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weightAddr_));
        cacheGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(cacheAddr_));
        cuGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cuAddr_));
        readIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(readIdxAddr_));
        writeIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(writeIdxAddr_));
        initStateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(initStateAddr_));
        aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(aAddr_));
        bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(bAddr_));
        aLogGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aLogAddr_));
        dtBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dtBiasAddr_));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qOutAddr_));
        gOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gOutAddr_));
        betaOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(betaOutAddr_));
        cacheOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(cacheOutAddr_));

        pipe_->InitBuffer(pool_, params_.poolBytes);
        BindBuffers();
    }

    __aicore__ inline void Process()
    {
        if (params_.numTokens == 0 || params_.numSeqs == 0) {
            return;
        }
        ProcessGate();
        AscendC::PipeBarrier<PIPE_ALL>();
        // Prepare zero row used to clear excess cache history rows.
        AscendC::Duplicate(zeroRawT_, static_cast<T>(0), zeroElems_);
        AscendC::PipeBarrier<PIPE_ALL>();
        ProcessConv();
    }

private:
    __aicore__ inline void BindBuffers()
    {
        wRawT_ = RawAt(params_.offWRaw);
        wF_ = F32At(params_.offWF);
        inRawT_ = RawAt(params_.offInRaw);
        inF_ = F32At(params_.offInF);
        outF_ = F32At(params_.offOutF);
        outRawT_ = RawAt(params_.offOutRaw);
        tmp0_ = F32At(params_.offTmp0);
        tmp1_ = F32At(params_.offTmp1);
        tmp2_ = F32At(params_.offTmp2);
        cacheRawT_ = RawAt(params_.offCacheRaw);
        zeroRawT_ = RawAt(params_.offZeroRaw);
        gateARawT_ = RawAt(params_.offGateARaw);
        gateBRawT_ = RawAt(params_.offGateBRaw);
        gateAF_ = F32At(params_.offGateAF);
        gateBF_ = F32At(params_.offGateBF);
        dtPat_ = F32At(params_.offGateDtPat);
        alogPat_ = F32At(params_.offGateAlogPat);
        gateTmp0_ = F32At(params_.offGateTmp0);
        gateTmp1_ = F32At(params_.offGateTmp1);
        alogHead_ = F32At(params_.offGateAlogHead);
        dtBiasHead_ = F32At(params_.offGateDtBiasHead);
        expAlogHead_ = F32At(params_.offGateExpAlogHead);

        zeroElems_ = params_.rawRowBytes / ELEM_BYTES;
        // Use full allocated row capacity for safety when clearing.
        if (zeroElems_ == 0) {
            zeroElems_ = params_.maxTileWidth;
        }
    }

    __aicore__ inline void PromoteToFloat(const AscendC::LocalTensor<float>& dst,
                                          const AscendC::LocalTensor<T>& src, int32_t count)
    {
        if constexpr (IS_FLOAT) {
            AscendC::Adds(dst, src, 0.0f, count);
        } else {
            AscendC::Cast(dst, src, AscendC::RoundMode::CAST_NONE, count);
        }
    }

    __aicore__ inline void CastToOutput(const AscendC::LocalTensor<T>& dst,
                                        const AscendC::LocalTensor<float>& src, int32_t count)
    {
        if constexpr (IS_FLOAT) {
            AscendC::Muls(dst, src, 1.0f, count);
        } else {
            AscendC::Cast(dst, src, AscendC::RoundMode::CAST_RINT, count);
        }
    }

    __aicore__ inline AscendC::LocalTensor<T> RawAt(uint32_t off)
    {
        const uint32_t remain = params_.poolBytes > off ? (params_.poolBytes - off) : 0U;
        return pool_.GetWithOffset<T>(remain / ELEM_BYTES, off);
    }

    __aicore__ inline AscendC::LocalTensor<float> F32At(uint32_t off)
    {
        const uint32_t remain = params_.poolBytes > off ? (params_.poolBytes - off) : 0U;
        return pool_.GetWithOffset<float>(remain / FLOAT_BYTES, off);
    }

    __aicore__ inline void ProcessGate()
    {
        const int64_t numTok = params_.numTokens;
        const int64_t Hv = params_.numValueHeads;
        const int64_t bid = AscendC::GetBlockIdx();
        const int64_t bd = params_.blockDim;
        if (bd <= 0) {
            return;
        }
        const int64_t gs = (numTok * bid) / bd;
        const int64_t ge = (numTok * (bid + 1)) / bd;
        if (gs >= ge) {
            return;
        }
        const int64_t gateRows = params_.gateChunkRows;
        const int64_t npMax = static_cast<int64_t>(Align64U(static_cast<uint32_t>(gateRows * Hv)));

        AscendC::DataCopyPadExtParams<T> padT{false, 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> padF{false, 0, 0, 0};

        if (params_.computeGate == 0U) {
            // Write deterministic zeros for the assigned token range.
            AscendC::Duplicate(gateARawT_, static_cast<T>(0), static_cast<int32_t>(npMax));
            AscendC::PipeBarrier<PIPE_ALL>();
            for (int64_t row0 = gs; row0 < ge; row0 += gateRows) {
                const int64_t nr = (ge - row0 < gateRows) ? (ge - row0) : gateRows;
                const int64_t n = nr * Hv;
                AscendC::DataCopyExtParams p{
                    1, static_cast<uint32_t>(n * ELEM_BYTES), 0, 0, 0};
                AscendC::DataCopyPad(gOutGm_[static_cast<uint64_t>(row0 * Hv)], gateARawT_, p);
                AscendC::DataCopyPad(betaOutGm_[static_cast<uint64_t>(row0 * Hv)], gateARawT_, p);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }

        // Load per-head parameters.
        const uint32_t hvVec = Align64U(static_cast<uint32_t>(Hv));
        {
            AscendC::DataCopyExtParams p{
                1, static_cast<uint32_t>(Hv * FLOAT_BYTES), 0, 0, 0};
            AscendC::DataCopyPad(alogHead_, aLogGm_[0], p, padF);
            AscendC::DataCopyPad(dtBiasHead_, dtBiasGm_[0], p, padF);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Exp(expAlogHead_, alogHead_, static_cast<int32_t>(hvVec));
        AscendC::Duplicate(dtPat_, 0.0f, static_cast<int32_t>(npMax));
        AscendC::Duplicate(alogPat_, 0.0f, static_cast<int32_t>(npMax));
        AscendC::PipeBarrier<PIPE_ALL>();

        // Build the per-row head parameter pattern once for the whole block.
        for (int64_t h = 0; h < Hv; ++h) {
            const float vDt = dtBiasHead_.GetValue(static_cast<uint32_t>(h));
            const float vAlog = expAlogHead_.GetValue(static_cast<uint32_t>(h));
            for (int64_t r = 0; r < gateRows; ++r) {
                const uint32_t idx = static_cast<uint32_t>(r * Hv + h);
                dtPat_.SetValue(idx, vDt);
                alogPat_.SetValue(idx, vAlog);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int64_t row0 = gs; row0 < ge; row0 += gateRows) {
            const int64_t nr = (ge - row0 < gateRows) ? (ge - row0) : gateRows;
            const int64_t n = nr * Hv;
            const int64_t np = static_cast<int64_t>(Align64U(static_cast<uint32_t>(n)));
            const uint64_t elemOff = static_cast<uint64_t>(row0 * Hv);
            AscendC::DataCopyExtParams pIn{
                1, static_cast<uint32_t>(n * ELEM_BYTES), 0, 0, 0};
            AscendC::DataCopyPad(gateARawT_, aGm_[elemOff], pIn, padT);
            AscendC::DataCopyPad(gateBRawT_, bGm_[elemOff], pIn, padT);
            AscendC::PipeBarrier<PIPE_ALL>();

            PromoteToFloat(gateAF_, gateARawT_, static_cast<int32_t>(n));
            PromoteToFloat(gateBF_, gateBRawT_, static_cast<int32_t>(n));

            const int32_t npI32 = static_cast<int32_t>(np);
            // softplus(x) = max(x, 0) + ln(1 + exp(-|x|))
            AscendC::Add(gateTmp0_, gateAF_, dtPat_, npI32);       // x
            AscendC::Maxs(gateAF_, gateTmp0_, 0.0f, npI32);        // relu(x)
            AscendC::Abs(gateTmp1_, gateTmp0_, npI32);             // |x|
            AscendC::Muls(gateTmp0_, gateTmp1_, -1.0f, npI32);     // -|x|
            AscendC::Exp(gateTmp1_, gateTmp0_, npI32);             // exp(-|x|)
            AscendC::Adds(gateTmp0_, gateTmp1_, 1.0f, npI32);      // 1 + exp(-|x|)
            AscendC::Ln(gateTmp1_, gateTmp0_, npI32);              // ln(1 + exp(-|x|))
            AscendC::Add(gateTmp0_, gateTmp1_, gateAF_, npI32);    // softplus
            AscendC::Mul(gateAF_, gateTmp0_, alogPat_, npI32);     // exp(a_log)*softplus
            AscendC::Muls(gateTmp0_, gateAF_, -1.0f, npI32);       // g_out
            CastToOutput(gateARawT_, gateTmp0_, static_cast<int32_t>(n));

            // beta = sigmoid(b) = 1 / (1 + exp(-b)); clamp and Newton-refine.
            AscendC::Muls(gateAF_, gateBF_, -1.0f, npI32);         // -b
            AscendC::Mins(gateTmp0_, gateAF_, 80.0f, npI32);       // clamp
            AscendC::Exp(gateTmp1_, gateTmp0_, npI32);             // exp(-b)
            AscendC::Adds(gateTmp0_, gateTmp1_, 1.0f, npI32);      // d = 1 + exp(-b)
            AscendC::Reciprocal(gateTmp1_, gateTmp0_, npI32);      // r0
            AscendC::Mul(gateAF_, gateTmp0_, gateTmp1_, npI32);
            AscendC::Muls(gateAF_, gateAF_, -1.0f, npI32);
            AscendC::Adds(gateAF_, gateAF_, 2.0f, npI32);
            AscendC::Mul(gateTmp1_, gateTmp1_, gateAF_, npI32);
            AscendC::Mul(gateAF_, gateTmp0_, gateTmp1_, npI32);
            AscendC::Muls(gateAF_, gateAF_, -1.0f, npI32);
            AscendC::Adds(gateAF_, gateAF_, 2.0f, npI32);
            AscendC::Mul(gateTmp1_, gateTmp1_, gateAF_, npI32);    // beta

            CastToOutput(gateBRawT_, gateTmp1_, static_cast<int32_t>(n));
            AscendC::PipeBarrier<PIPE_ALL>();

            AscendC::DataCopyExtParams pOut{
                1, static_cast<uint32_t>(n * ELEM_BYTES), 0, 0, 0};
            AscendC::DataCopyPad(gOutGm_[elemOff], gateARawT_, pOut);
            AscendC::DataCopyPad(betaOutGm_[elemOff], gateBRawT_, pOut);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void ProcessConv()
    {
        const int64_t B = params_.numSeqs;
        const int64_t Nc = params_.totalChanTiles;
        const int64_t TT = params_.tokenChunk;
        if (Nc <= 0 || TT <= 0) {
            return;
        }
        // Count total token chunks across all sequences.
        int64_t totalChunks = 0;
        int32_t s0v = cuGm_.GetValue(0);
        for (int64_t s = 0; s < B; ++s) {
            const int32_t s1v = cuGm_.GetValue(static_cast<uint64_t>(s + 1));
            const int64_t L = static_cast<int64_t>(s1v) - static_cast<int64_t>(s0v);
            if (L > 0) {
                totalChunks += CeilDivI64(L, TT);
            }
            s0v = s1v;
        }
        if (totalChunks <= 0) {
            return;
        }
        const int64_t totalItems = totalChunks * Nc;
        const int64_t bid = AscendC::GetBlockIdx();
        const int64_t bd = params_.blockDim;
        if (bid >= bd) {
            return;
        }

        // Locate the cursor state for the first chunk assigned to this block.
        const int64_t firstItem = bid;
        const int64_t firstChunk = firstItem / Nc;
        int64_t sIdx = 0;
        int64_t s0 = cuGm_.GetValue(0);
        int64_t s1 = s0;
        int64_t chunksInS = 0;
        int64_t local = 0;
        int64_t accChunks = 0;
        while (sIdx < B) {
            s1 = cuGm_.GetValue(static_cast<uint64_t>(sIdx + 1));
            const int64_t L = s1 - s0;
            chunksInS = (L > 0) ? CeilDivI64(L, TT) : 0;
            if (firstChunk < accChunks + chunksInS) {
                local = firstChunk - accChunks;
                break;
            }
            accChunks += chunksInS;
            s0 = s1;
            ++sIdx;
        }
        if (sIdx >= B) {
            return;
        }
        int64_t curChunk = firstChunk;

        for (int64_t item = firstItem; item < totalItems; item += bd) {
            const int64_t chunkIdx = item / Nc;
            const int64_t cIdx = item % Nc;
            if (chunkIdx != curChunk) {
                int64_t delta = chunkIdx - curChunk;
                while (delta > 0) {
                    const int64_t rem = chunksInS - local;
                    if (delta < rem) {
                        local += delta;
                        delta = 0;
                    } else {
                        delta -= rem;
                        local = 0;
                        chunksInS = 0;
                        while (sIdx + 1 < B) {
                            ++sIdx;
                            s0 = s1;
                            s1 = cuGm_.GetValue(static_cast<uint64_t>(sIdx + 1));
                            const int64_t L = s1 - s0;
                            chunksInS = (L > 0) ? CeilDivI64(L, TT) : 0;
                            if (chunksInS > 0) {
                                break;
                            }
                        }
                        if (chunksInS == 0) {
                            break;
                        }
                    }
                }
                curChunk = chunkIdx;
                if (chunksInS == 0) {
                    break;
                }
            }
            ProcessConvItem(sIdx, s0, s1 - s0, local, cIdx);
        }
    }

    __aicore__ inline void ProcessConvItem(int64_t s, int64_t s0, int64_t L, int64_t localChunk, int64_t cIdx)
    {
        const int64_t kd = params_.keyDim;
        const int64_t vd = params_.valueDim;
        const int64_t D = params_.convDim;
        const int64_t K = params_.kernelSize;
        const int64_t hist = params_.hist;
        const int64_t CH = params_.channelTile;
        const int64_t qT = params_.qTiles;
        const int64_t kT = params_.kTiles;

        int64_t tileIdx = 0;
        int64_t outWidth = 0;
        GM_ADDR outAddr = nullptr;
        if (cIdx < qT) {
            tileIdx = cIdx;
            outWidth = kd;
            outAddr = qOutAddr_;
        } else if (cIdx < qT + kT) {
            tileIdx = cIdx - qT;
            outWidth = kd;
            outAddr = kOutAddr_;
        } else {
            tileIdx = cIdx - qT - kT;
            outWidth = vd;
            outAddr = vOutAddr_;
        }
        const int64_t branchColBase = (cIdx < qT) ? 0 : ((cIdx < qT + kT) ? kd : (2 * kd));
        const int64_t colLocalStart = tileIdx * CH;
        const int64_t branchWidth = (cIdx < qT + kT) ? kd : vd;
        const int64_t C = ((branchWidth - colLocalStart) < CH) ? (branchWidth - colLocalStart) : CH;
        if (C <= 0) {
            return;
        }
        const int64_t convCol = branchColBase + colLocalStart;
        const int64_t Cvec = static_cast<int64_t>(Align64U(static_cast<uint32_t>(C)));
        const bool fast = ((C % 64) == 0);
        const int64_t rawStrideBytes = fast ? (C * ELEM_BYTES)
                                            : static_cast<int64_t>(Align32U(static_cast<uint32_t>(C * ELEM_BYTES)));
        const int64_t rawElems = rawStrideBytes / ELEM_BYTES;

        const int64_t TT = params_.tokenChunk;
        const int64_t t0 = localChunk * TT;
        const int64_t t1 = (t0 + TT < L) ? (t0 + TT) : L;
        const int64_t chunkLen = t1 - t0;
        if (chunkLen <= 0) {
            return;
        }

        const int32_t ri = readIdxGm_.GetValue(static_cast<uint64_t>(s));
        const int32_t wi = writeIdxGm_.GetValue(static_cast<uint64_t>(s));
        const uint8_t ini = initStateGm_.GetValue(static_cast<uint64_t>(s));
        const bool hasRead = (ini != 0U) && (ri >= 0);

        int64_t pCount = 0;
        if (hist > 0) {
            const int64_t upper = (hist < (t1 + hist)) ? hist : (t1 + hist);
            if (upper > t0) {
                pCount = upper - t0;
            }
        }
        const int64_t seqStart = (t0 > hist) ? (t0 - hist) : 0;
        const int64_t sCount = t1 - seqStart;
        const int64_t rowsTotal = pCount + sCount;

        AscendC::DataCopyPadExtParams<T> padT{false, 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> padF{false, 0, 0, 0};

        // ---------------- Stage 1: load weight, input rows, optional cache tail ----------------
        if (fast) {
            AscendC::DataCopyExtParams pw{
                static_cast<uint16_t>(K), static_cast<uint32_t>(C * ELEM_BYTES),
                static_cast<uint32_t>((D - C) * ELEM_BYTES), 0, 0};
            AscendC::DataCopyPad(wRawT_, weightGm_[static_cast<uint64_t>(convCol)], pw, padT);
        } else {
            for (int64_t k = 0; k < K; ++k) {
                AscendC::DataCopyExtParams pw{1, static_cast<uint32_t>(C * ELEM_BYTES), 0, 0, 0};
                AscendC::LocalTensor<T> dst = wRawT_[static_cast<uint32_t>(k * rawElems)];
                AscendC::DataCopyPad(dst, weightGm_[static_cast<uint64_t>(k * D + convCol)], pw, padT);
            }
        }

        if (fast) {
            if (pCount > 0) {
                if (hasRead) {
                    const int64_t off =
                        (static_cast<int64_t>(ri) * params_.cacheHist + t0) * params_.cacheStride +
                        params_.cacheColOffset + convCol;
                    AscendC::DataCopyExtParams pp{
                        static_cast<uint16_t>(pCount), static_cast<uint32_t>(C * ELEM_BYTES),
                        static_cast<uint32_t>((params_.cacheStride - C) * ELEM_BYTES), 0, 0};
                    AscendC::DataCopyPad(inRawT_, cacheGm_[static_cast<uint64_t>(off)], pp, padT);
                } else {
                    AscendC::Duplicate(inRawT_, static_cast<T>(0), static_cast<int32_t>(pCount * C));
                }
            }
            if (sCount > 0) {
                const int64_t off = (s0 + seqStart) * D + convCol;
                AscendC::DataCopyExtParams ps{
                    static_cast<uint16_t>(sCount), static_cast<uint32_t>(C * ELEM_BYTES),
                    static_cast<uint32_t>((D - C) * ELEM_BYTES), 0, 0};
                AscendC::LocalTensor<T> dst = inRawT_[static_cast<uint32_t>(pCount * rawElems)];
                AscendC::DataCopyPad(dst, qkvGm_[static_cast<uint64_t>(off)], ps, padT);
            }
        } else {
            if (pCount > 0) {
                if (hasRead) {
                    for (int64_t r = 0; r < pCount; ++r) {
                        const int64_t off =
                            (static_cast<int64_t>(ri) * params_.cacheHist + t0 + r) * params_.cacheStride +
                            params_.cacheColOffset + convCol;
                        AscendC::DataCopyExtParams pp{1, static_cast<uint32_t>(C * ELEM_BYTES), 0, 0, 0};
                        AscendC::LocalTensor<T> dst = inRawT_[static_cast<uint32_t>(r * rawElems)];
                        AscendC::DataCopyPad(dst, cacheGm_[static_cast<uint64_t>(off)], pp, padT);
                    }
                } else {
                    AscendC::Duplicate(inRawT_, static_cast<T>(0), static_cast<int32_t>(pCount * rawElems));
                }
            }
            if (sCount > 0) {
                for (int64_t r = 0; r < sCount; ++r) {
                    const int64_t off = (s0 + seqStart + r) * D + convCol;
                    AscendC::DataCopyExtParams ps{1, static_cast<uint32_t>(C * ELEM_BYTES), 0, 0, 0};
                    AscendC::LocalTensor<T> dst =
                        inRawT_[static_cast<uint32_t>((pCount + r) * rawElems)];
                    AscendC::DataCopyPad(dst, qkvGm_[static_cast<uint64_t>(off)], ps, padT);
                }
            }
        }

        const bool doWrite = (localChunk == 0) && (wi >= 0);
        const bool cacheTailFromSeq = doWrite && (hist > 0) && (L > TT);
        if (cacheTailFromSeq) {
            // Last hist rows of the full window are the tail rows of the sequence.
            if (fast) {
                const int64_t off = (s0 + L - hist) * D + convCol;
                AscendC::DataCopyExtParams pc{
                    static_cast<uint16_t>(hist), static_cast<uint32_t>(C * ELEM_BYTES),
                    static_cast<uint32_t>((D - C) * ELEM_BYTES), 0, 0};
                AscendC::DataCopyPad(cacheRawT_, qkvGm_[static_cast<uint64_t>(off)], pc, padT);
            } else {
                for (int64_t r = 0; r < hist; ++r) {
                    const int64_t off = (s0 + L - hist + r) * D + convCol;
                    AscendC::DataCopyExtParams pc{1, static_cast<uint32_t>(C * ELEM_BYTES), 0, 0, 0};
                    AscendC::LocalTensor<T> dst = cacheRawT_[static_cast<uint32_t>(r * rawElems)];
                    AscendC::DataCopyPad(dst, qkvGm_[static_cast<uint64_t>(off)], pc, padT);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        // ---------------- Stage 2: promote, conv + silu, output cast, cache tail cast ----------------
        if (fast) {
            PromoteToFloat(inF_, inRawT_, static_cast<int32_t>(rowsTotal * C));
            PromoteToFloat(wF_, wRawT_, static_cast<int32_t>(K * C));
        } else {
            for (int64_t r = 0; r < rowsTotal; ++r) {
                PromoteToFloat(inF_[static_cast<uint32_t>(r * Cvec)],
                               inRawT_[static_cast<uint32_t>(r * rawElems)], static_cast<int32_t>(C));
            }
            for (int64_t k = 0; k < K; ++k) {
                PromoteToFloat(wF_[static_cast<uint32_t>(k * Cvec)],
                               wRawT_[static_cast<uint32_t>(k * rawElems)], static_cast<int32_t>(C));
            }
        }

        const int32_t cvecBlocks = static_cast<int32_t>(Cvec / 64);
        const bool canBatchConv = (Cvec <= 2040) && (chunkLen <= 255);
        if (canBatchConv) {
            const uint8_t repStride = static_cast<uint8_t>(Cvec / 8);
            const AscendC::BinaryRepeatParams rp(1, 1, 1, repStride, repStride, 0);
            const uint8_t repTimes = static_cast<uint8_t>(chunkLen);
            for (int32_t b = 0; b < cvecBlocks; ++b) {
                const uint32_t off = static_cast<uint32_t>(b * 64);
                AscendC::Mul(outF_[off], inF_[off], wF_[off], 64ULL, repTimes, rp);
                for (int64_t k = 1; k < K; ++k) {
                    const uint32_t inOff = static_cast<uint32_t>(k * Cvec) + off;
                    const uint32_t wOff = static_cast<uint32_t>(k * Cvec) + off;
                    AscendC::MulAddDst(outF_[off], inF_[inOff], wF_[wOff], 64ULL, repTimes, rp);
                }
            }
        } else {
            const int32_t vecCount = static_cast<int32_t>(Cvec);
            for (int64_t i = 0; i < chunkLen; ++i) {
                AscendC::LocalTensor<float> outRow = outF_[static_cast<uint32_t>(i * Cvec)];
                AscendC::LocalTensor<float> inRow0 = inF_[static_cast<uint32_t>(i * Cvec)];
                AscendC::Mul(outRow, inRow0, wF_, vecCount);
                for (int64_t k = 1; k < K; ++k) {
                    AscendC::LocalTensor<float> inRowK = inF_[static_cast<uint32_t>((i + k) * Cvec)];
                    AscendC::LocalTensor<float> wRowK = wF_[static_cast<uint32_t>(k * Cvec)];
                    AscendC::MulAddDst(outRow, inRowK, wRowK, vecCount);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_V>();

        // Batched SiLU over the full chunk: outF_ holds acc; inF_ (capacity >=
        // chunkLen * Cvec, tail rows untouched) is reused as the temporary.
        {
            const int32_t nFlat = static_cast<int32_t>(chunkLen * Cvec);
            AscendC::Muls(inF_, outF_, -1.0f, nFlat);
            AscendC::Mins(inF_, inF_, 80.0f, nFlat);
            AscendC::Exp(inF_, inF_, nFlat);
            AscendC::Adds(inF_, inF_, 1.0f, nFlat);
            AscendC::Div(outF_, outF_, inF_, nFlat);
        }
        AscendC::PipeBarrier<PIPE_V>();

        if (fast) {
            CastToOutput(outRawT_, outF_, static_cast<int32_t>(chunkLen * C));
        } else {
            for (int64_t i = 0; i < chunkLen; ++i) {
                CastToOutput(outRawT_[static_cast<uint32_t>(i * rawElems)],
                             outF_[static_cast<uint32_t>(i * Cvec)], static_cast<int32_t>(C));
            }
        }

        if (doWrite && (hist > 0) && !cacheTailFromSeq) {
            // Whole sequence fits in chunk 0: tail rows already live in inF_ at row L.
            if (fast) {
                CastToOutput(cacheRawT_, inF_[static_cast<uint32_t>(L * Cvec)],
                             static_cast<int32_t>(hist * C));
            } else {
                for (int64_t r = 0; r < hist; ++r) {
                    CastToOutput(cacheRawT_[static_cast<uint32_t>(r * rawElems)],
                                 inF_[static_cast<uint32_t>((L + r) * Cvec)],
                                 static_cast<int32_t>(C));
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        // ---------------- Stage 3: store outputs and cache ----------------
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outAddr));
        {
            const int64_t outOff = (s0 + t0) * outWidth + colLocalStart;
            if (fast) {
                AscendC::DataCopyExtParams po{
                    static_cast<uint16_t>(chunkLen), static_cast<uint32_t>(C * ELEM_BYTES), 0,
                    static_cast<uint32_t>((outWidth - C) * ELEM_BYTES), 0};
                AscendC::DataCopyPad(outGm_[static_cast<uint64_t>(outOff)], outRawT_, po);
            } else {
                for (int64_t i = 0; i < chunkLen; ++i) {
                    AscendC::DataCopyExtParams po{1, static_cast<uint32_t>(C * ELEM_BYTES), 0, 0, 0};
                    AscendC::LocalTensor<T> src = outRawT_[static_cast<uint32_t>(i * rawElems)];
                    AscendC::DataCopyPad(
                        outGm_[static_cast<uint64_t>((s0 + t0 + i) * outWidth + colLocalStart)], src, po);
                }
            }
        }

        if (doWrite) {
            const int64_t slotBase = static_cast<int64_t>(wi) * params_.cacheHist;
            if (hist > 0) {
                if (fast) {
                    const int64_t off = slotBase * params_.cacheStride + params_.cacheColOffset + convCol;
                    AscendC::DataCopyExtParams pc{
                        static_cast<uint16_t>(hist), static_cast<uint32_t>(C * ELEM_BYTES), 0,
                        static_cast<uint32_t>((params_.cacheStride - C) * ELEM_BYTES), 0};
                    AscendC::DataCopyPad(cacheOutGm_[static_cast<uint64_t>(off)], cacheRawT_, pc);
                } else {
                    for (int64_t r = 0; r < hist; ++r) {
                        const int64_t off = (slotBase + r) * params_.cacheStride +
                                            params_.cacheColOffset + convCol;
                        AscendC::DataCopyExtParams pc{1, static_cast<uint32_t>(C * ELEM_BYTES), 0, 0, 0};
                        AscendC::LocalTensor<T> src = cacheRawT_[static_cast<uint32_t>(r * rawElems)];
                        AscendC::DataCopyPad(cacheOutGm_[static_cast<uint64_t>(off)], src, pc);
                    }
                }
            }
            if (params_.cacheHist > hist) {
                for (int64_t r = hist; r < static_cast<int64_t>(params_.cacheHist); ++r) {
                    const int64_t off =
                        (slotBase + r) * params_.cacheStride + params_.cacheColOffset + convCol;
                    AscendC::DataCopyExtParams pz{1, static_cast<uint32_t>(C * ELEM_BYTES), 0, 0, 0};
                    AscendC::DataCopyPad(cacheOutGm_[static_cast<uint64_t>(off)], zeroRawT_, pz);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    AscendC::TPipe* pipe_ = nullptr;
    GdnConvParams params_{};

    GM_ADDR qkvAddr_ = nullptr;
    GM_ADDR weightAddr_ = nullptr;
    GM_ADDR cacheAddr_ = nullptr;
    GM_ADDR cuAddr_ = nullptr;
    GM_ADDR readIdxAddr_ = nullptr;
    GM_ADDR writeIdxAddr_ = nullptr;
    GM_ADDR initStateAddr_ = nullptr;
    GM_ADDR aAddr_ = nullptr;
    GM_ADDR bAddr_ = nullptr;
    GM_ADDR aLogAddr_ = nullptr;
    GM_ADDR dtBiasAddr_ = nullptr;
    GM_ADDR qOutAddr_ = nullptr;
    GM_ADDR kOutAddr_ = nullptr;
    GM_ADDR vOutAddr_ = nullptr;
    GM_ADDR gOutAddr_ = nullptr;
    GM_ADDR betaOutAddr_ = nullptr;
    GM_ADDR cacheOutAddr_ = nullptr;

    AscendC::GlobalTensor<T> qkvGm_;
    AscendC::GlobalTensor<T> weightGm_;
    AscendC::GlobalTensor<T> cacheGm_;
    AscendC::GlobalTensor<int32_t> cuGm_;
    AscendC::GlobalTensor<int32_t> readIdxGm_;
    AscendC::GlobalTensor<int32_t> writeIdxGm_;
    AscendC::GlobalTensor<uint8_t> initStateGm_;
    AscendC::GlobalTensor<T> aGm_;
    AscendC::GlobalTensor<T> bGm_;
    AscendC::GlobalTensor<float> aLogGm_;
    AscendC::GlobalTensor<float> dtBiasGm_;
    AscendC::GlobalTensor<T> outGm_;
    AscendC::GlobalTensor<T> gOutGm_;
    AscendC::GlobalTensor<T> betaOutGm_;
    AscendC::GlobalTensor<T> cacheOutGm_;

    AscendC::TBuf<AscendC::QuePosition::VECCALC> pool_;
    AscendC::LocalTensor<T> wRawT_;
    AscendC::LocalTensor<float> wF_;
    AscendC::LocalTensor<T> inRawT_;
    AscendC::LocalTensor<float> inF_;
    AscendC::LocalTensor<float> outF_;
    AscendC::LocalTensor<T> outRawT_;
    AscendC::LocalTensor<float> tmp0_;
    AscendC::LocalTensor<float> tmp1_;
    AscendC::LocalTensor<float> tmp2_;
    AscendC::LocalTensor<T> cacheRawT_;
    AscendC::LocalTensor<T> zeroRawT_;
    AscendC::LocalTensor<T> gateARawT_;
    AscendC::LocalTensor<T> gateBRawT_;
    AscendC::LocalTensor<float> gateAF_;
    AscendC::LocalTensor<float> gateBF_;
    AscendC::LocalTensor<float> dtPat_;
    AscendC::LocalTensor<float> alogPat_;
    AscendC::LocalTensor<float> gateTmp0_;
    AscendC::LocalTensor<float> gateTmp1_;
    AscendC::LocalTensor<float> alogHead_;
    AscendC::LocalTensor<float> dtBiasHead_;
    AscendC::LocalTensor<float> expAlogHead_;
    uint32_t zeroElems_ = 0;
};

} // namespace FusedGdnConvQkvGateNs

#endif // FUSED_GDN_CONV_QKV_GATE_H
