/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_gdn_conv_qkv_gate.h
 * \brief Fused causal conv1d + cache update + Q/K/V split + gate computation kernel.
 */
#ifndef FUSED_GDN_CONV_QKV_GATE_H_
#define FUSED_GDN_CONV_QKV_GATE_H_

#include "fused_gdn_conv_qkv_gate_tiling_data.h"

#ifdef __CCE_AICORE__
#include "kernel_operator.h"

namespace fused_gdn_conv_qkv_gate_ns {
using namespace AscendC;

__aicore__ inline uint32_t AlignUp32(uint32_t bytes)
{
    return (bytes + 31u) & ~31u;
}

template <typename T>
__aicore__ inline void CopyRowsGmToUb(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t rows,
                                      uint32_t rowLenBytes, int64_t srcGapBytes, uint32_t ubGapBlocks,
                                      bool isPad)
{
    DataCopyExtParams params(static_cast<uint16_t>(rows), rowLenBytes,
                             static_cast<uint32_t>(srcGapBytes), ubGapBlocks, 0);
    DataCopyPadExtParams<T> padParams(isPad, 0, 0, static_cast<T>(0.0f));
    DataCopyPad(dst, src, params, padParams);
}

template <typename T>
__aicore__ inline void CopyRowsUbToGm(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t rows,
                                      uint32_t rowLenBytes, uint32_t ubGapBlocks, int64_t dstGapBytes)
{
    DataCopyExtParams params(static_cast<uint16_t>(rows), rowLenBytes, ubGapBlocks,
                             static_cast<uint32_t>(dstGapBytes), 0);
    DataCopyPad(dst, src, params);
}

template <typename T>
class FusedGdnConvQkvGateKernel {
public:
    static constexpr uint32_t kMaxTb = 32;
    static constexpr uint32_t kMaxCw = 128;
    static constexpr uint32_t kMaxK = 8;
    static constexpr uint32_t kInRowsMax = kMaxTb + kMaxK - 1; // 39
    static constexpr uint32_t kInElems = kInRowsMax * kMaxCw;  // 4992
    static constexpr uint32_t kWElems = kMaxK * kMaxCw;        // 1024
    static constexpr uint32_t kAccElems = kMaxTb * kMaxCw;     // 4096
    static constexpr uint32_t kZeroRows = 16;
    static constexpr uint32_t kZeroElems = kZeroRows * kMaxCw; // 2048
    static constexpr uint32_t kGateRows = 64;
    static constexpr uint32_t kGateCols = 64;
    static constexpr uint32_t kGateElems = kGateRows * kGateCols; // 4096

    __aicore__ inline FusedGdnConvQkvGateKernel(TPipe* pipe, const FusedGdnConvQkvGateTilingData* tiling)
        : pipe_(pipe), tiling_(tiling)
    {
    }

    __aicore__ inline void Init(GM_ADDR qkv, GM_ADDR convWeight, GM_ADDR convCache, GM_ADDR cuSeqlens,
                                GM_ADDR convReadIndices, GM_ADDR convWriteIndices, GM_ADDR initialState,
                                GM_ADDR a, GM_ADDR b, GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR qOut,
                                GM_ADDR kOut, GM_ADDR vOut, GM_ADDR gOut, GM_ADDR betaOut,
                                GM_ADDR convCacheOut)
    {
        qkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qkv));
        wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(convWeight));
        cacheGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(convCache));
        cacheOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(convCacheOut));
        cuGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cuSeqlens));
        readIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(convReadIndices));
        writeIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(convWriteIndices));
        initGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(initialState));
        aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(a));
        bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(b));
        aLogGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aLog));
        dtBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dtBias));
        qOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qOut));
        kOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kOut));
        vOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vOut));
        gOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gOut));
        betaOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(betaOut));

        SetupLayout();
        pipe_->InitBuffer(ub_, ubBytes_);
    }

    __aicore__ inline void Process()
    {
        const int32_t pid = static_cast<int32_t>(GetBlockIdx());
        const int32_t blockN = static_cast<int32_t>(GetBlockNum());
        if (blockN <= 0) {
            return;
        }
        RunConvStage(pid, blockN);
        PipeBarrier<PIPE_ALL>();
        RunGateStage(pid, blockN);
        PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline void SetupLayout()
    {
        const uint32_t rawElemBytes = static_cast<uint32_t>(sizeof(T));
        uint32_t cur = 0;
        inRawOff_ = cur;
        cur += AlignUp32(kInElems * rawElemBytes);
        wRawOff_ = cur;
        cur += AlignUp32(kWElems * rawElemBytes);
        accOff_ = cur;
        cur += AlignUp32(kAccElems * 4u);
        tmpOff_ = cur;
        cur += AlignUp32(kAccElems * 4u);
        zeroOff_ = cur;
        cur += AlignUp32(kZeroElems * rawElemBytes);
        inFOff_ = 0;
        wFOff_ = 0;
        outRawOff_ = 0;
        if constexpr (!IsSameType<T, float>::value) {
            inFOff_ = cur;
            cur += AlignUp32(kInElems * 4u);
            wFOff_ = cur;
            cur += AlignUp32(kWElems * 4u);
            outRawOff_ = cur;
            cur += AlignUp32(kAccElems * rawElemBytes);
        }
        convUbBytes_ = cur;

        uint32_t g = 0;
        aRawOff_ = g;
        g += AlignUp32(kGateElems * rawElemBytes);
        bRawOff_ = g;
        g += AlignUp32(kGateElems * rawElemBytes);
        aFOff_ = 0;
        bFOff_ = 0;
        if constexpr (!IsSameType<T, float>::value) {
            aFOff_ = g;
            g += AlignUp32(kGateElems * 4u);
            bFOff_ = g;
            g += AlignUp32(kGateElems * 4u);
        }
        xOff_ = g;
        g += AlignUp32(kGateElems * 4u);
        tmpGateOff_ = g;
        g += AlignUp32(kGateElems * 4u);
        betaOff_ = g;
        g += AlignUp32(kGateElems * 4u);
        aLogOff_ = g;
        g += AlignUp32(kGateCols * 4u);
        dtBiasOff_ = g;
        g += AlignUp32(kGateCols * 4u);
        gateUbBytes_ = g;

        ubBytes_ = (convUbBytes_ > gateUbBytes_) ? convUbBytes_ : gateUbBytes_;
    }

    __aicore__ inline void RunConvStage(int32_t pid, int32_t blockN)
    {
        const int32_t CW = static_cast<int32_t>(tiling_->channelWidth);
        const int32_t TB = static_cast<int32_t>(tiling_->tokenBlock);
        const int32_t KW = static_cast<int32_t>(tiling_->kernelSize);
        const int32_t hist = static_cast<int32_t>(tiling_->hist);
        const int32_t cacheHist = static_cast<int32_t>(tiling_->cacheHist);
        const int64_t cacheStride = tiling_->cacheStride;
        const int64_t cacheColOffset = tiling_->cacheColOffset;
        const int64_t convDim = tiling_->convDim;
        const int64_t keyDim = tiling_->keyDim;
        const int64_t valueDim = tiling_->valueDim;
        const int32_t numChannelTiles = static_cast<int32_t>(tiling_->numChannelTiles);
        const int64_t numTilesQ = tiling_->numTilesQ;
        const int64_t numTilesK = tiling_->numTilesK;
        const int64_t numTasks = tiling_->numSeqs * static_cast<int64_t>(numChannelTiles);
        if (numTasks <= 0 || numChannelTiles <= 0 || CW <= 0 || TB <= 0 || KW <= 0) {
            return;
        }

        const int64_t base = numTasks / blockN;
        const int64_t rem = numTasks % blockN;
        const int64_t taskBegin = static_cast<int64_t>(pid) * base + (pid < rem ? pid : rem);
        const int64_t taskCount = base + (pid < rem ? 1 : 0);

        LocalTensor<T> inRaw = ub_.GetWithOffset<T>(kInElems, inRawOff_);
        LocalTensor<T> wRaw = ub_.GetWithOffset<T>(kWElems, wRawOff_);
        LocalTensor<float> acc = ub_.GetWithOffset<float>(kAccElems, accOff_);
        LocalTensor<float> tmp = ub_.GetWithOffset<float>(kAccElems, tmpOff_);
        LocalTensor<T> zeroRows = ub_.GetWithOffset<T>(kZeroElems, zeroOff_);
        LocalTensor<float> inF;
        LocalTensor<float> wF;
        LocalTensor<T> outRaw;
        if constexpr (IsSameType<T, float>::value) {
            inF = inRaw.template ReinterpretCast<float>();
            wF = wRaw.template ReinterpretCast<float>();
            outRaw = acc.template ReinterpretCast<T>();
        } else {
            inF = ub_.GetWithOffset<float>(kInElems, inFOff_);
            wF = ub_.GetWithOffset<float>(kWElems, wFOff_);
            outRaw = ub_.GetWithOffset<T>(kAccElems, outRawOff_);
        }

        Duplicate(zeroRows, static_cast<T>(0.0f), kZeroElems);
        PipeBarrier<PIPE_V>();

        for (int64_t i = 0; i < taskCount; ++i) {
            const int64_t taskIdx = taskBegin + i;
            const int64_t s = taskIdx / numChannelTiles;
            const int64_t tile = taskIdx % numChannelTiles;
            const uint32_t sIdx = static_cast<uint32_t>(s);

            const int32_t s0 = cuGm_.GetValue(sIdx);
            const int32_t s1 = cuGm_.GetValue(sIdx + 1);
            const int64_t L = static_cast<int64_t>(s1) - static_cast<int64_t>(s0);
            if (L <= 0) {
                continue;
            }
            const int32_t ri = readIdxGm_.GetValue(sIdx);
            const int32_t wi = writeIdxGm_.GetValue(sIdx);
            const bool ini = (initGm_.GetValue(sIdx) != 0);

            int64_t segBase = 0;
            int64_t segLen = 0;
            int64_t segOutDim = 0;
            int64_t colLocal = 0;
            int32_t segSel = 0;
            if (tile < numTilesQ) {
                segSel = 0;
                segBase = 0;
                segLen = keyDim;
                segOutDim = keyDim;
                colLocal = tile * CW;
            } else if (tile < numTilesQ + numTilesK) {
                segSel = 1;
                segBase = keyDim;
                segLen = keyDim;
                segOutDim = keyDim;
                colLocal = (tile - numTilesQ) * CW;
            } else {
                segSel = 2;
                segBase = 2 * keyDim;
                segLen = valueDim;
                segOutDim = valueDim;
                colLocal = (tile - numTilesQ - numTilesK) * CW;
            }
            int64_t w = segLen - colLocal;
            if (w > CW) {
                w = CW;
            }
            if (w <= 0) {
                continue;
            }
            const int64_t cg = segBase + colLocal;

            const uint32_t rowLenBytes = static_cast<uint32_t>(w * static_cast<int64_t>(sizeof(T)));
            const uint32_t rowAlignBytes = AlignUp32(rowLenBytes);
            const uint32_t rawRowBytes = static_cast<uint32_t>(CW * static_cast<int64_t>(sizeof(T)));
            const uint32_t ubGapBlocks = (rawRowBytes - rowAlignBytes) / 32u;
            const bool isPad = (w < CW) || ((rowLenBytes % 32u) != 0u);

            // Weight tile -> wRaw (zero padded tail columns), cast later to fp32.
            Duplicate(wRaw, static_cast<T>(0.0f), static_cast<uint32_t>(KW * CW));
            const int32_t maxNRows = static_cast<int32_t>(L < TB ? L : TB);
            const int32_t clearRows = maxNRows + hist;
            Duplicate(inRaw, static_cast<T>(0.0f), static_cast<uint32_t>(clearRows * CW));
            PipeBarrier<PIPE_V>();
            SetFlag<AscendC::HardEvent::V_MTE2>(0);
            WaitFlag<AscendC::HardEvent::V_MTE2>(0);

            CopyRowsGmToUb<T>(wRaw, wGm_[static_cast<uint64_t>(cg)], static_cast<uint32_t>(KW), rowLenBytes,
                              (convDim - w) * static_cast<int64_t>(sizeof(T)), ubGapBlocks, isPad);

            const int32_t numBlocks = static_cast<int32_t>((L + TB - 1) / TB);
            BinaryRepeatParams mulParams;
            mulParams.dstBlkStride = 1;
            mulParams.src0BlkStride = 1;
            mulParams.src1BlkStride = 1;
            mulParams.dstRepStride = static_cast<uint8_t>((CW * 4) / 32);
            mulParams.src0RepStride = static_cast<uint8_t>((CW * 4) / 32);
            mulParams.src1RepStride = 0;
            BinaryRepeatParams addParams = mulParams;
            addParams.src1RepStride = static_cast<uint8_t>((CW * 4) / 32);
            const uint64_t mask64 = 64;

            for (int32_t b = 0; b < numBlocks; ++b) {
                const int32_t t0 = b * TB;
                const int32_t nRows = static_cast<int32_t>((L - t0) < TB ? (L - t0) : TB);
                const int32_t R = nRows + hist;

                SetFlag<AscendC::HardEvent::V_MTE2>(0);
                WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                if (b == 0) {
                    if (hist > 0) {
                        if (ini && ri >= 0) {
                            const int64_t cacheBase = static_cast<int64_t>(ri) * cacheHist * cacheStride +
                                                      cacheColOffset + cg;
                            CopyRowsGmToUb<T>(inRaw, cacheGm_[static_cast<uint64_t>(cacheBase)],
                                              static_cast<uint32_t>(hist), rowLenBytes,
                                              (cacheStride - w) * static_cast<int64_t>(sizeof(T)),
                                              ubGapBlocks, isPad);
                        }
                    }
                    const int64_t qkvBase = static_cast<int64_t>(s0) * convDim + cg;
                    CopyRowsGmToUb<T>(inRaw[hist * CW], qkvGm_[static_cast<uint64_t>(qkvBase)],
                                      static_cast<uint32_t>(nRows), rowLenBytes,
                                      (convDim - w) * static_cast<int64_t>(sizeof(T)), ubGapBlocks, isPad);
                } else {
                    const int64_t qkvBase = static_cast<int64_t>(s0 + t0 - hist) * convDim + cg;
                    CopyRowsGmToUb<T>(inRaw, qkvGm_[static_cast<uint64_t>(qkvBase)],
                                      static_cast<uint32_t>(R), rowLenBytes,
                                      (convDim - w) * static_cast<int64_t>(sizeof(T)), ubGapBlocks, isPad);
                }
                SetFlag<AscendC::HardEvent::MTE2_V>(0);
                WaitFlag<AscendC::HardEvent::MTE2_V>(0);

                if constexpr (!IsSameType<T, float>::value) {
                    Cast(inF, inRaw, RoundMode::CAST_NONE, static_cast<uint32_t>(R * CW));
                    if (b == 0) {
                        Cast(wF, wRaw, RoundMode::CAST_NONE, static_cast<uint32_t>(KW * CW));
                    }
                    PipeBarrier<PIPE_V>();
                }

                const uint32_t total = static_cast<uint32_t>(nRows * CW);
                const uint8_t rep = static_cast<uint8_t>(nRows);
                for (int32_t k = 0; k < KW; ++k) {
                    for (int32_t ci = 0; ci < CW; ci += 64) {
                        if (k == 0) {
                            Mul(acc[ci], inF[k * CW + ci], wF[k * CW + ci], mask64, rep, mulParams);
                        } else {
                            Mul(tmp[ci], inF[k * CW + ci], wF[k * CW + ci], mask64, rep, mulParams);
                            PipeBarrier<PIPE_V>();
                            Add(acc[ci], acc[ci], tmp[ci], mask64, rep, addParams);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                }

                // SiLU: acc = acc / (1 + exp(-acc))
                Muls(tmp, acc, -1.0f, total);
                PipeBarrier<PIPE_V>();
                Exp(tmp, tmp, total);
                PipeBarrier<PIPE_V>();
                Adds(tmp, tmp, 1.0f, total);
                PipeBarrier<PIPE_V>();
                Div(acc, acc, tmp, total);
                PipeBarrier<PIPE_V>();

                if constexpr (!IsSameType<T, float>::value) {
                    Cast(outRaw, acc, RoundMode::CAST_RINT, total);
                    PipeBarrier<PIPE_V>();
                }

                SetFlag<AscendC::HardEvent::V_MTE3>(0);
                WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                const uint64_t outOff = static_cast<uint64_t>(s0 + t0) * segOutDim + colLocal;
                const int64_t outGapBytes = (segOutDim - w) * static_cast<int64_t>(sizeof(T));
                if (segSel == 0) {
                    CopyRowsUbToGm<T>(qOutGm_[outOff], outRaw, static_cast<uint32_t>(nRows), rowLenBytes,
                                      ubGapBlocks, outGapBytes);
                } else if (segSel == 1) {
                    CopyRowsUbToGm<T>(kOutGm_[outOff], outRaw, static_cast<uint32_t>(nRows), rowLenBytes,
                                      ubGapBlocks, outGapBytes);
                } else {
                    CopyRowsUbToGm<T>(vOutGm_[outOff], outRaw, static_cast<uint32_t>(nRows), rowLenBytes,
                                      ubGapBlocks, outGapBytes);
                }
                SetFlag<AscendC::HardEvent::MTE3_V>(0);
                WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            }

            if (wi >= 0) {
                const int32_t lastT0 = (numBlocks - 1) * TB;
                const int32_t lastNRows = static_cast<int32_t>(L - lastT0);
                const int32_t lastR = lastNRows + hist;
                int64_t cacheSlotBase = static_cast<int64_t>(wi) * cacheHist * cacheStride + cacheColOffset + cg;
                SetFlag<AscendC::HardEvent::V_MTE3>(1);
                WaitFlag<AscendC::HardEvent::V_MTE3>(1);
                if (hist > 0) {
                    CopyRowsUbToGm<T>(cacheOutGm_[static_cast<uint64_t>(cacheSlotBase)], inRaw[(lastR - hist) * CW],
                                      static_cast<uint32_t>(hist), rowLenBytes, ubGapBlocks,
                                      (cacheStride - w) * static_cast<int64_t>(sizeof(T)));
                }
                const int32_t zeroCnt = cacheHist - hist;
                for (int32_t zr = 0; zr < zeroCnt; zr += static_cast<int32_t>(kZeroRows)) {
                    int32_t cnt = zeroCnt - zr;
                    if (cnt > static_cast<int32_t>(kZeroRows)) {
                        cnt = static_cast<int32_t>(kZeroRows);
                    }
                    const int64_t zOff = cacheSlotBase + static_cast<int64_t>(hist + zr) * cacheStride;
                    CopyRowsUbToGm<T>(cacheOutGm_[static_cast<uint64_t>(zOff)], zeroRows,
                                      static_cast<uint32_t>(cnt), rowLenBytes, ubGapBlocks,
                                      (cacheStride - w) * static_cast<int64_t>(sizeof(T)));
                }
                SetFlag<AscendC::HardEvent::MTE3_V>(1);
                WaitFlag<AscendC::HardEvent::MTE3_V>(1);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void RunGateStage(int32_t pid, int32_t blockN)
    {
        const int64_t totalRows = tiling_->numTokens;
        const int64_t H = tiling_->numValueHeads;
        const int32_t computeGate = static_cast<int32_t>(tiling_->computeGate);
        if (H <= 0 || totalRows <= 0) {
            return;
        }
        const int64_t baseRows = totalRows / blockN;
        const int64_t remRows = totalRows % blockN;
        const int64_t rowBegin = static_cast<int64_t>(pid) * baseRows + (pid < remRows ? pid : remRows);
        const int64_t rowCount = baseRows + (pid < remRows ? 1 : 0);
        if (rowCount <= 0) {
            return;
        }
        const int64_t rowEnd = rowBegin + rowCount;

        LocalTensor<T> aRaw = ub_.GetWithOffset<T>(kGateElems, aRawOff_);
        LocalTensor<T> bRaw = ub_.GetWithOffset<T>(kGateElems, bRawOff_);
        LocalTensor<float> aLog = ub_.GetWithOffset<float>(kGateCols, aLogOff_);
        LocalTensor<float> dtBias = ub_.GetWithOffset<float>(kGateCols, dtBiasOff_);
        LocalTensor<float> x = ub_.GetWithOffset<float>(kGateElems, xOff_);
        LocalTensor<float> tmp = ub_.GetWithOffset<float>(kGateElems, tmpGateOff_);
        LocalTensor<float> beta = ub_.GetWithOffset<float>(kGateElems, betaOff_);
        LocalTensor<float> aF;
        LocalTensor<float> bF;
        LocalTensor<T> gRaw;
        LocalTensor<T> betaRaw;
        if constexpr (IsSameType<T, float>::value) {
            aF = aRaw.template ReinterpretCast<float>();
            bF = bRaw.template ReinterpretCast<float>();
            // g ends up in the beta fp32 buffer, beta ends up in the x fp32 buffer.
            gRaw = beta.template ReinterpretCast<T>();
            betaRaw = x.template ReinterpretCast<T>();
        } else {
            aF = ub_.GetWithOffset<float>(kGateElems, aFOff_);
            bF = ub_.GetWithOffset<float>(kGateElems, bFOff_);
            // Raw output buffers reuse aRaw/bRaw, which are dead after the fp32 cast.
            gRaw = ub_.GetWithOffset<T>(kGateElems, aRawOff_);
            betaRaw = ub_.GetWithOffset<T>(kGateElems, bRawOff_);
        }

        if (computeGate == 0) {
            Duplicate(aRaw, static_cast<T>(0.0f), kGateElems);
            PipeBarrier<PIPE_V>();
            SetFlag<AscendC::HardEvent::V_MTE3>(0);
            WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            for (int64_t r0 = rowBegin; r0 < rowEnd; r0 += static_cast<int64_t>(kGateRows)) {
                const int32_t nRows = static_cast<int32_t>(
                    (rowEnd - r0) < static_cast<int64_t>(kGateRows) ? (rowEnd - r0) : kGateRows);
                for (int64_t h0 = 0; h0 < H; h0 += static_cast<int64_t>(kGateCols)) {
                    int64_t hw = H - h0;
                    if (hw > static_cast<int64_t>(kGateCols)) {
                        hw = static_cast<int64_t>(kGateCols);
                    }
                    const uint32_t blkBytes = static_cast<uint32_t>(hw * static_cast<int64_t>(sizeof(T)));
                    const uint32_t gapBlocks =
                        (kGateCols * static_cast<uint32_t>(sizeof(T)) - AlignUp32(blkBytes)) / 32u;
                    const int64_t dstGapBytes = (H - hw) * static_cast<int64_t>(sizeof(T));
                    const uint64_t off = static_cast<uint64_t>(r0 * H + h0);
                    CopyRowsUbToGm<T>(gOutGm_[off], aRaw, static_cast<uint32_t>(nRows), blkBytes, gapBlocks,
                                      dstGapBytes);
                    CopyRowsUbToGm<T>(betaOutGm_[off], aRaw, static_cast<uint32_t>(nRows), blkBytes, gapBlocks,
                                      dstGapBytes);
                }
            }
            PipeBarrier<PIPE_ALL>();
            return;
        }

        const int64_t headChunks = (H + static_cast<int64_t>(kGateCols) - 1) / static_cast<int64_t>(kGateCols);
        for (int64_t hc = 0; hc < headChunks; ++hc) {
            const int64_t h0 = hc * static_cast<int64_t>(kGateCols);
            int64_t hw = H - h0;
            if (hw > static_cast<int64_t>(kGateCols)) {
                hw = static_cast<int64_t>(kGateCols);
            }
            const uint32_t hwBytesF32 = static_cast<uint32_t>(hw * static_cast<int64_t>(sizeof(float)));
            const uint32_t hwBytesRaw = static_cast<uint32_t>(hw * static_cast<int64_t>(sizeof(T)));
            const bool padLog = (hw < static_cast<int64_t>(kGateCols)) || ((hwBytesF32 % 32u) != 0u);

            Duplicate(aLog, 0.0f, kGateCols);
            Duplicate(dtBias, 0.0f, kGateCols);
            PipeBarrier<PIPE_V>();
            SetFlag<AscendC::HardEvent::V_MTE2>(0);
            WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            {
                DataCopyExtParams pLog(1, hwBytesF32, 0, 0, 0);
                DataCopyPadExtParams<float> padF32(padLog, 0, 0, 0.0f);
                DataCopyPad(aLog, aLogGm_[static_cast<uint64_t>(h0)], pLog, padF32);
                DataCopyPad(dtBias, dtBiasGm_[static_cast<uint64_t>(h0)], pLog, padF32);
            }
            SetFlag<AscendC::HardEvent::MTE2_V>(0);
            WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            Exp(aLog, aLog, kGateCols);
            PipeBarrier<PIPE_V>();
            Muls(aLog, aLog, -1.0f, kGateCols);
            PipeBarrier<PIPE_V>();

            const bool padRaw = (hw < static_cast<int64_t>(kGateCols)) || ((hwBytesRaw % 32u) != 0u);
            const uint32_t gapBlocksRaw =
                (kGateCols * static_cast<uint32_t>(sizeof(T)) - AlignUp32(hwBytesRaw)) / 32u;
            BinaryRepeatParams rowParams;
            rowParams.dstBlkStride = 1;
            rowParams.src0BlkStride = 1;
            rowParams.src1BlkStride = 1;
            rowParams.dstRepStride = static_cast<uint8_t>((kGateCols * 4u) / 32u);
            rowParams.src0RepStride = static_cast<uint8_t>((kGateCols * 4u) / 32u);
            rowParams.src1RepStride = 0;
            const uint64_t mask64 = 64;

            for (int64_t r0 = rowBegin; r0 < rowEnd; r0 += static_cast<int64_t>(kGateRows)) {
                const int32_t nRows = static_cast<int32_t>(
                    (rowEnd - r0) < static_cast<int64_t>(kGateRows) ? (rowEnd - r0) : kGateRows);
                const uint32_t total = static_cast<uint32_t>(nRows) * kGateCols;
                const uint8_t rep = static_cast<uint8_t>(nRows);
                const uint64_t rowOff = static_cast<uint64_t>(r0 * H + h0);
                const int64_t dstGapBytes = (H - hw) * static_cast<int64_t>(sizeof(T));

                SetFlag<AscendC::HardEvent::V_MTE2>(0);
                WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                CopyRowsGmToUb<T>(aRaw, aGm_[rowOff], static_cast<uint32_t>(nRows), hwBytesRaw,
                                  dstGapBytes, gapBlocksRaw, padRaw);
                CopyRowsGmToUb<T>(bRaw, bGm_[rowOff], static_cast<uint32_t>(nRows), hwBytesRaw,
                                  dstGapBytes, gapBlocksRaw, padRaw);
                SetFlag<AscendC::HardEvent::MTE2_V>(0);
                WaitFlag<AscendC::HardEvent::MTE2_V>(0);

                if constexpr (!IsSameType<T, float>::value) {
                    Cast(aF, aRaw, RoundMode::CAST_NONE, total);
                    PipeBarrier<PIPE_V>();
                    Cast(bF, bRaw, RoundMode::CAST_NONE, total);
                    PipeBarrier<PIPE_V>();
                }

                // x = a + dt_bias (dt_bias broadcast per row)
                Add(x, aF, dtBias, mask64, rep, rowParams);
                PipeBarrier<PIPE_V>();
                // softplus(x) = max(x, 0) + ln(1 + exp(-|x|))
                Abs(tmp, x, total);
                PipeBarrier<PIPE_V>();
                Add(beta, x, tmp, total);
                PipeBarrier<PIPE_V>();
                Muls(beta, beta, 0.5f, total);
                PipeBarrier<PIPE_V>();
                Muls(tmp, tmp, -1.0f, total);
                PipeBarrier<PIPE_V>();
                Exp(tmp, tmp, total);
                PipeBarrier<PIPE_V>();
                Adds(tmp, tmp, 1.0f, total);
                PipeBarrier<PIPE_V>();
                Ln(tmp, tmp, total);
                PipeBarrier<PIPE_V>();
                Add(x, beta, tmp, total);
                PipeBarrier<PIPE_V>();
                // g = -exp(a_log) * softplus(x) -> stored in beta buffer
                Mul(beta, x, aLog, mask64, rep, rowParams);
                PipeBarrier<PIPE_V>();
                // beta = 1 / (1 + exp(-b)) -> stored in x buffer
                Muls(tmp, bF, -1.0f, total);
                PipeBarrier<PIPE_V>();
                Exp(tmp, tmp, total);
                PipeBarrier<PIPE_V>();
                Adds(tmp, tmp, 1.0f, total);
                PipeBarrier<PIPE_V>();
                Duplicate(x, 1.0f, total);
                PipeBarrier<PIPE_V>();
                Div(x, x, tmp, total);
                PipeBarrier<PIPE_V>();

                if constexpr (!IsSameType<T, float>::value) {
                    Cast(gRaw, beta, RoundMode::CAST_RINT, total);
                    PipeBarrier<PIPE_V>();
                    Cast(betaRaw, x, RoundMode::CAST_RINT, total);
                    PipeBarrier<PIPE_V>();
                }

                SetFlag<AscendC::HardEvent::V_MTE3>(0);
                WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                CopyRowsUbToGm<T>(gOutGm_[rowOff], gRaw, static_cast<uint32_t>(nRows), hwBytesRaw,
                                  gapBlocksRaw, dstGapBytes);
                CopyRowsUbToGm<T>(betaOutGm_[rowOff], betaRaw, static_cast<uint32_t>(nRows), hwBytesRaw,
                                  gapBlocksRaw, dstGapBytes);
                SetFlag<AscendC::HardEvent::MTE3_V>(0);
                WaitFlag<AscendC::HardEvent::MTE3_V>(0);
                PipeBarrier<PIPE_ALL>();
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

    TPipe* pipe_{nullptr};
    const FusedGdnConvQkvGateTilingData* tiling_{nullptr};
    TBuf<TPosition::VECCALC> ub_;

    GlobalTensor<T> qkvGm_;
    GlobalTensor<T> wGm_;
    GlobalTensor<T> cacheGm_;
    GlobalTensor<T> cacheOutGm_;
    GlobalTensor<int32_t> cuGm_;
    GlobalTensor<int32_t> readIdxGm_;
    GlobalTensor<int32_t> writeIdxGm_;
    GlobalTensor<uint8_t> initGm_;
    GlobalTensor<T> aGm_;
    GlobalTensor<T> bGm_;
    GlobalTensor<float> aLogGm_;
    GlobalTensor<float> dtBiasGm_;
    GlobalTensor<T> qOutGm_;
    GlobalTensor<T> kOutGm_;
    GlobalTensor<T> vOutGm_;
    GlobalTensor<T> gOutGm_;
    GlobalTensor<T> betaOutGm_;

    uint32_t inRawOff_;
    uint32_t wRawOff_;
    uint32_t accOff_;
    uint32_t tmpOff_;
    uint32_t zeroOff_;
    uint32_t inFOff_;
    uint32_t wFOff_;
    uint32_t outRawOff_;
    uint32_t convUbBytes_;

    uint32_t aRawOff_;
    uint32_t bRawOff_;
    uint32_t aFOff_;
    uint32_t bFOff_;
    uint32_t xOff_;
    uint32_t tmpGateOff_;
    uint32_t betaOff_;
    uint32_t aLogOff_;
    uint32_t dtBiasOff_;
    uint32_t gateUbBytes_;
    uint32_t ubBytes_;
};

} // namespace fused_gdn_conv_qkv_gate_ns
#endif // __CCE_AICORE__

#endif // FUSED_GDN_CONV_QKV_GATE_H_
