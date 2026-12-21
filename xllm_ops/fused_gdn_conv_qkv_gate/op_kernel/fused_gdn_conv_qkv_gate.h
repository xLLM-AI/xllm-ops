/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

/*!
 * \file fused_gdn_conv_qkv_gate.h
 * \brief Ascend C kernel implementation for FusedGdnConvQkvGate (A3 / arch32).
 */
#ifndef FUSED_GDN_CONV_QKV_GATE_KERNEL_H_
#define FUSED_GDN_CONV_QKV_GATE_KERNEL_H_

#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

#include "fused_gdn_conv_qkv_gate_tiling_data.h"

namespace fused_gdn_conv_qkv_gate_ns {

using namespace AscendC;

template <typename T>
class FusedGdnConvQkvGateKernel {
public:
    __aicore__ inline FusedGdnConvQkvGateKernel() = default;

    __aicore__ inline void Init(
        GM_ADDR qkv,
        GM_ADDR convWeight,
        GM_ADDR convCache,
        GM_ADDR cuSeqlens,
        GM_ADDR convReadIndices,
        GM_ADDR convWriteIndices,
        GM_ADDR initialState,
        GM_ADDR a,
        GM_ADDR b,
        GM_ADDR aLog,
        GM_ADDR dtBias,
        GM_ADDR qOut,
        GM_ADDR kOut,
        GM_ADDR vOut,
        GM_ADDR gOut,
        GM_ADDR betaOut,
        GM_ADDR convCacheOut,
        const FusedGdnConvQkvGateTilingData &tiling)
    {
        tiling_ = tiling;
        qkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(qkv));
        weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(convWeight));
        cacheInGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(convCache));
        cacheOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(convCacheOut));
        aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(a));
        bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(b));
        qOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(qOut));
        kOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(kOut));
        vOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(vOut));
        gOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(gOut));
        betaOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(betaOut));
        aLogGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(aLog));
        dtBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dtBias));

        cuPtr_ = reinterpret_cast<__gm__ int32_t *>(cuSeqlens);
        readIdxPtr_ = reinterpret_cast<__gm__ int32_t *>(convReadIndices);
        writeIdxPtr_ = reinterpret_cast<__gm__ int32_t *>(convWriteIndices);
        initPtr_ = reinterpret_cast<__gm__ uint8_t *>(initialState);

        pipe_.InitBuffer(arenaBuf_, ARENA_BYTES);
        allF32_ = arenaBuf_.Get<float>();
        allT_ = arenaBuf_.Get<T>();
        allU8_ = arenaBuf_.Get<uint8_t>();
        // Initialize the full arena once so no padding lane is ever read uninitialized.
        Duplicate(allF32_, 0.0f, static_cast<int32_t>(ARENA_BYTES / sizeof(float)));
    }

    __aicore__ inline void Process();

private:
    // Fixed tiling constants (must match op_host tiling constants).
    static constexpr int32_t KERNEL_MAX = 8;
    static constexpr int32_t ROWS_BLOCK = 32;
    static constexpr int32_t TILE_COLS = 256;
    static constexpr int32_t GATE_ROWS = 64;
    static constexpr int32_t GATE_TILE_COLS = 32;
    static constexpr int32_t ZERO_ROWS = 8;
    static constexpr int32_t SILU_ROWS = 8;
    static constexpr int32_t STREAM_ROWS = ROWS_BLOCK + KERNEL_MAX - 1; // 39
    static constexpr int32_t GATE_VEC_SLOTS = 8;
    static constexpr bool kIsFloat = (sizeof(T) == sizeof(float));

    static constexpr size_t Align256(size_t value)
    {
        return (value + 255u) & ~static_cast<size_t>(255u);
    }

    // ---- UB arena layout (conv region first, gate region overlays it) ----
    static constexpr size_t OFF_STREAM_F32 = 0;
    static constexpr size_t SZ_STREAM_F32 = static_cast<size_t>(STREAM_ROWS) * TILE_COLS * sizeof(float);
    static constexpr size_t OFF_STREAM_RAW = Align256(OFF_STREAM_F32 + SZ_STREAM_F32);
    static constexpr size_t SZ_STREAM_RAW = kIsFloat ? 0 : static_cast<size_t>(STREAM_ROWS) * TILE_COLS * sizeof(T);
    static constexpr size_t OFF_WEIGHT_F32 = Align256(OFF_STREAM_RAW + SZ_STREAM_RAW);
    static constexpr size_t SZ_WEIGHT_F32 = static_cast<size_t>(KERNEL_MAX) * TILE_COLS * sizeof(float);
    static constexpr size_t OFF_WEIGHT_RAW = Align256(OFF_WEIGHT_F32 + SZ_WEIGHT_F32);
    static constexpr size_t SZ_WEIGHT_RAW = kIsFloat ? 0 : static_cast<size_t>(KERNEL_MAX) * TILE_COLS * sizeof(T);
    static constexpr size_t OFF_OUT_F32 = Align256(OFF_WEIGHT_RAW + SZ_WEIGHT_RAW);
    static constexpr size_t SZ_OUT_F32 = static_cast<size_t>(ROWS_BLOCK) * TILE_COLS * sizeof(float);
    static constexpr size_t OFF_OUT_RAW = Align256(OFF_OUT_F32 + SZ_OUT_F32);
    static constexpr size_t SZ_OUT_RAW = kIsFloat ? 0 : static_cast<size_t>(ROWS_BLOCK) * TILE_COLS * sizeof(T);
    static constexpr size_t OFF_ZERO_F32 = Align256(OFF_OUT_RAW + SZ_OUT_RAW);
    static constexpr size_t SZ_ZERO_F32 = static_cast<size_t>(ZERO_ROWS) * TILE_COLS * sizeof(float);
    static constexpr size_t OFF_ZERO_RAW = Align256(OFF_ZERO_F32 + SZ_ZERO_F32);
    static constexpr size_t SZ_ZERO_RAW = kIsFloat ? 0 : static_cast<size_t>(ZERO_ROWS) * TILE_COLS * sizeof(T);
    static constexpr size_t OFF_SCRATCH = Align256(OFF_ZERO_RAW + SZ_ZERO_RAW);
    static constexpr size_t SZ_SCRATCH = static_cast<size_t>(2) * TILE_COLS * sizeof(float);
    static constexpr size_t OFF_SCRATCH1 = OFF_SCRATCH + static_cast<size_t>(TILE_COLS) * sizeof(float);
    static constexpr size_t OFF_SILU_TMP = Align256(OFF_SCRATCH + SZ_SCRATCH);
    static constexpr size_t SZ_SILU_TMP = static_cast<size_t>(SILU_ROWS) * TILE_COLS * sizeof(float);
    static constexpr size_t CONV_BYTES = Align256(OFF_SILU_TMP + SZ_SILU_TMP);

    // Gate region (overlay at byte offset 0; conv and gate tasks never interleave on a core).
    static constexpr size_t GSZ_MAT_F32 = static_cast<size_t>(GATE_ROWS) * GATE_TILE_COLS * sizeof(float);
    static constexpr size_t GSZ_MAT_RAW = kIsFloat ? 0 : static_cast<size_t>(GATE_ROWS) * GATE_TILE_COLS * sizeof(T);
    static constexpr size_t GOFF_A_F32 = 0;
    static constexpr size_t GOFF_B_F32 = GSZ_MAT_F32;
    static constexpr size_t GOFF_G_F32 = 2 * GSZ_MAT_F32;
    static constexpr size_t GOFF_BETA_F32 = 3 * GSZ_MAT_F32;
    static constexpr size_t GOFF_A_RAW = 4 * GSZ_MAT_F32;
    static constexpr size_t GOFF_B_RAW = GOFF_A_RAW + GSZ_MAT_RAW;
    static constexpr size_t GOFF_G_RAW = GOFF_A_RAW + 2 * GSZ_MAT_RAW;
    static constexpr size_t GOFF_BETA_RAW = GOFF_A_RAW + 3 * GSZ_MAT_RAW;
    static constexpr size_t GSZ_VEC_ROW = GATE_TILE_COLS * sizeof(float);
    static constexpr size_t GOFF_VEC = Align256(GOFF_A_RAW + 4 * GSZ_MAT_RAW);
    static constexpr size_t GOFF_MASK = GOFF_VEC + GATE_VEC_SLOTS * GSZ_VEC_ROW;
    static constexpr size_t GATE_BYTES = Align256(GOFF_MASK + 256);

    static constexpr size_t ARENA_BYTES = (CONV_BYTES > GATE_BYTES) ? CONV_BYTES : GATE_BYTES;

    __aicore__ inline LocalTensor<float> F32(size_t byteOffset)
    {
        return allF32_[static_cast<uint32_t>(byteOffset / sizeof(float))];
    }

    __aicore__ inline LocalTensor<T> Raw(size_t byteOffset)
    {
        return allT_[static_cast<uint32_t>(byteOffset / sizeof(T))];
    }

    __aicore__ inline LocalTensor<uint8_t> U8(size_t byteOffset)
    {
        return allU8_[static_cast<uint32_t>(byteOffset)];
    }

    template <typename U>
    __aicore__ inline void CopyGm2Ub2D(
        const LocalTensor<U> &dst,
        const GlobalTensor<U> &src,
        int64_t srcElemOffset,
        int64_t rows,
        int64_t width,
        int64_t srcRowStride,
        int64_t dstPitchElems)
    {
        if (rows <= 0 || width <= 0) {
            return;
        }
        const uint32_t elemSize = static_cast<uint32_t>(sizeof(U));
        const uint32_t rowBytes = static_cast<uint32_t>(width * elemSize);
        const uint32_t alignedBytes = (rowBytes + 31u) / 32u * 32u;
        const uint32_t pitchBytes = static_cast<uint32_t>(dstPitchElems * elemSize);
        const uint32_t dstGapBlocks = (pitchBytes - alignedBytes) / 32u;
        const uint32_t srcGapBytes = static_cast<uint32_t>((srcRowStride - width) * elemSize);
        DataCopyExtParams ext{static_cast<uint16_t>(rows), rowBytes, srcGapBytes, dstGapBlocks, 0};
        DataCopyPadExtParams<U> pad{false, 0, 0, 0};
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(dst, src[srcElemOffset], ext, pad);
        PipeBarrier<PIPE_ALL>();
    }

    template <typename U>
    __aicore__ inline void CopyUb2Gm2D(
        const GlobalTensor<U> &dst,
        int64_t dstElemOffset,
        const LocalTensor<U> &src,
        int64_t rows,
        int64_t width,
        int64_t dstRowStride,
        int64_t srcPitchElems)
    {
        if (rows <= 0 || width <= 0) {
            return;
        }
        const uint32_t elemSize = static_cast<uint32_t>(sizeof(U));
        const uint32_t rowBytes = static_cast<uint32_t>(width * elemSize);
        const uint32_t alignedBytes = (rowBytes + 31u) / 32u * 32u;
        const uint32_t pitchBytes = static_cast<uint32_t>(srcPitchElems * elemSize);
        const uint32_t srcGapBlocks = (pitchBytes - alignedBytes) / 32u;
        const uint32_t dstGapBytes = static_cast<uint32_t>((dstRowStride - width) * elemSize);
        DataCopyExtParams ext{static_cast<uint16_t>(rows), rowBytes, srcGapBlocks, dstGapBytes, 0};
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(dst[dstElemOffset], src, ext);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CopyGm2Ub1D(
        const LocalTensor<float> &dst,
        const GlobalTensor<float> &src,
        int64_t srcElemOffset,
        int64_t width)
    {
        if (width <= 0) {
            return;
        }
        DataCopyExtParams ext{1, static_cast<uint32_t>(width * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(dst, src[srcElemOffset], ext, pad);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void MapColTile(int64_t colTile, int64_t &c0, int64_t &width, int32_t &region)
    {
        const int64_t keyDim = tiling_.keyDim;
        const int64_t valueDim = tiling_.valueDim;
        const int64_t tileCols = TILE_COLS;
        if (colTile < tiling_.numColTilesQ) {
            region = 0;
            c0 = colTile * tileCols;
            width = keyDim - c0;
            if (width > tileCols) {
                width = tileCols;
            }
        } else if (colTile < tiling_.numColTilesQ + tiling_.numColTilesK) {
            region = 1;
            const int64_t local = colTile - tiling_.numColTilesQ;
            const int64_t localC0 = local * tileCols;
            c0 = keyDim + localC0;
            width = keyDim - localC0;
            if (width > tileCols) {
                width = tileCols;
            }
        } else {
            region = 2;
            const int64_t local = colTile - tiling_.numColTilesQ - tiling_.numColTilesK;
            const int64_t localC0 = local * tileCols;
            c0 = 2 * keyDim + localC0;
            width = valueDim - localC0;
            if (width > tileCols) {
                width = tileCols;
            }
        }
    }

    __aicore__ inline void LoadWeights(int64_t c0, int64_t width, int64_t pitch)
    {
        const int64_t K = tiling_.kernelSize;
        if constexpr (kIsFloat) {
            LocalTensor<float> wF32 = F32(OFF_WEIGHT_F32);
            CopyGm2Ub2D(wF32, weightGm_, c0, K, width, tiling_.convDim, pitch);
        } else {
            LocalTensor<T> wRaw = Raw(OFF_WEIGHT_RAW);
            LocalTensor<float> wF32 = F32(OFF_WEIGHT_F32);
            CopyGm2Ub2D(wRaw, weightGm_, c0, K, width, tiling_.convDim, pitch);
            Cast(wF32, wRaw, RoundMode::CAST_NONE, static_cast<int32_t>(K * pitch));
        }
    }

    __aicore__ inline void ProcessConvTask(int64_t task, int64_t totalNB)
    {
        const int64_t colTile = task / totalNB;
        int64_t rem = task % totalNB;
        int64_t c0 = 0;
        int64_t width = 0;
        int32_t region = 0;
        MapColTile(colTile, c0, width, region);

        int64_t seq = 0;
        int64_t seqStart = 0;
        int64_t seqLen = 0;
        int64_t rowOffset = 0;
        int64_t rowsAct = 0;
        bool found = false;
        for (int64_t s = 0; s < tiling_.numSeqs; ++s) {
            const int64_t start = static_cast<int64_t>(cuPtr_[s]);
            const int64_t end = static_cast<int64_t>(cuPtr_[s + 1]);
            const int64_t len = end - start;
            if (len <= 0) {
                continue;
            }
            const int64_t nb = (len + ROWS_BLOCK - 1) / ROWS_BLOCK;
            if (rem < nb) {
                seq = s;
                seqStart = start;
                seqLen = len;
                rowOffset = rem * ROWS_BLOCK;
                rowsAct = len - rowOffset;
                if (rowsAct > ROWS_BLOCK) {
                    rowsAct = ROWS_BLOCK;
                }
                found = true;
                break;
            }
            rem -= nb;
        }
        if (!found) {
            return;
        }

        if (colTile != lastColTile_) {
            LoadWeights(c0, width, AlignUpWidth(width));
            lastColTile_ = colTile;
        }

        const int64_t elemSize = static_cast<int64_t>(sizeof(T));
        const int64_t pitch = AlignUpWidth(width);
        const int64_t histRows = tiling_.kernelSize - 1;
        const int64_t histNeeded = (histRows > rowOffset) ? (histRows - rowOffset) : 0;
        const int64_t rowsTotal = rowsAct + histRows;
        const int64_t qkvRowStart = seqStart + rowOffset - histRows + histNeeded;
        const int64_t qkvRowsCount = rowsTotal - histNeeded;

        const int32_t readIdx = static_cast<int32_t>(readIdxPtr_[seq]);
        const int32_t writeIdx = static_cast<int32_t>(writeIdxPtr_[seq]);
        const bool initial = (initPtr_[seq] != 0);
        const bool loadHist = initial && (readIdx >= 0) && (histNeeded > 0);

        LocalTensor<float> streamF32 = F32(OFF_STREAM_F32);
        if constexpr (kIsFloat) {
            if (histNeeded > 0) {
                if (loadHist) {
                    const int64_t cacheOffset =
                        (static_cast<int64_t>(readIdx) * tiling_.cacheHist + rowOffset) * tiling_.cacheStride +
                        tiling_.cacheColOffset + c0;
                    CopyGm2Ub2D(streamF32, cacheInGm_, cacheOffset, histNeeded, width, tiling_.cacheStride, pitch);
                } else {
                    Duplicate(streamF32, 0.0f, static_cast<int32_t>(histNeeded * pitch));
                }
            }
            const int64_t qkvOffset = qkvRowStart * tiling_.convDim + c0;
            CopyGm2Ub2D(streamF32[static_cast<uint32_t>(histNeeded * pitch)], qkvGm_, qkvOffset, qkvRowsCount, width,
                        tiling_.convDim, pitch);
        } else {
            LocalTensor<T> streamRaw = Raw(OFF_STREAM_RAW);
            if (histNeeded > 0 && loadHist) {
                const int64_t cacheOffset =
                    (static_cast<int64_t>(readIdx) * tiling_.cacheHist + rowOffset) * tiling_.cacheStride +
                    tiling_.cacheColOffset + c0;
                CopyGm2Ub2D(streamRaw, cacheInGm_, cacheOffset, histNeeded, width, tiling_.cacheStride, pitch);
            }
            const int64_t qkvOffset = qkvRowStart * tiling_.convDim + c0;
            CopyGm2Ub2D(streamRaw[static_cast<uint32_t>(histNeeded * pitch)], qkvGm_, qkvOffset, qkvRowsCount, width,
                        tiling_.convDim, pitch);
            if (loadHist) {
                Cast(streamF32, streamRaw, RoundMode::CAST_NONE, static_cast<int32_t>(rowsTotal * pitch));
            } else {
                if (histNeeded > 0) {
                    Duplicate(streamF32, 0.0f, static_cast<int32_t>(histNeeded * pitch));
                }
                Cast(streamF32[static_cast<uint32_t>(histNeeded * pitch)],
                     streamRaw[static_cast<uint32_t>(histNeeded * pitch)], RoundMode::CAST_NONE,
                     static_cast<int32_t>(qkvRowsCount * pitch));
            }
        }

        LocalTensor<float> outF32 = F32(OFF_OUT_F32);
        LocalTensor<float> wF32 = F32(OFF_WEIGHT_F32);
        LocalTensor<float> scratch0 = F32(OFF_SCRATCH);
        LocalTensor<float> scratch1 = F32(OFF_SCRATCH1);
        LocalTensor<float> siluTmp = F32(OFF_SILU_TMP);
        const int32_t K = static_cast<int32_t>(tiling_.kernelSize);
        const int32_t wCount = static_cast<int32_t>(width);
        if (rowsAct == 1) {
            LocalTensor<float> outRow = outF32;
            Mul(outRow, streamF32, wF32, wCount);
            for (int32_t k = 1; k < K; ++k) {
                MulAddDst(outRow, streamF32[static_cast<uint32_t>(k * pitch)],
                          wF32[static_cast<uint32_t>(k * pitch)], wCount);
            }
            Muls(scratch0, outRow, -1.0f, wCount);
            Exp(scratch1, scratch0, wCount);
            Adds(scratch1, scratch1, 1.0f, wCount);
            Div(outRow, outRow, scratch1, wCount);
        } else {
            // Vectorize over all active rows: repeat API broadcasts one 64-lane
            // weight chunk across rows (src1 repeat stride = 0).
            Duplicate(outF32, 0.0f, static_cast<int32_t>(rowsAct * pitch));
            const uint8_t repTime = static_cast<uint8_t>(rowsAct);
            const uint8_t repStride = static_cast<uint8_t>(pitch / 8); // 32B blocks per row
            const int32_t chunks = static_cast<int32_t>((width + 63) / 64);
            for (int32_t ci = 0; ci < chunks; ++ci) {
                const int64_t cg = static_cast<int64_t>(ci) * 64;
                const int32_t wc = (width - cg > 64) ? 64 : static_cast<int32_t>(width - cg);
                const uint64_t mask = static_cast<uint64_t>(wc);
                BinaryRepeatParams bp(1, 1, 1, repStride, repStride, 0);
                Mul(outF32[static_cast<uint32_t>(cg)], streamF32[static_cast<uint32_t>(cg)],
                    wF32[static_cast<uint32_t>(cg)], mask, repTime, bp);
                for (int32_t k = 1; k < K; ++k) {
                    const int64_t off = static_cast<int64_t>(k) * pitch + cg;
                    MulAddDst(outF32[static_cast<uint32_t>(cg)],
                              streamF32[static_cast<uint32_t>(off)],
                              wF32[static_cast<uint32_t>(off)], mask, repTime, bp);
                }
            }
            // SiLU over contiguous row chunks (large vector counts).
            for (int64_t r0 = 0; r0 < rowsAct; r0 += SILU_ROWS) {
                const int64_t rc = (rowsAct - r0 > SILU_ROWS) ? SILU_ROWS : (rowsAct - r0);
                const int32_t cnt = static_cast<int32_t>(rc * pitch);
                LocalTensor<float> o = outF32[static_cast<uint32_t>(r0 * pitch)];
                Muls(siluTmp, o, -1.0f, cnt);
                Exp(siluTmp, siluTmp, cnt);
                Adds(siluTmp, siluTmp, 1.0f, cnt);
                Div(o, o, siluTmp, cnt);
            }
        }

        // Store q/k/v outputs.
        const int64_t outRowStart = seqStart + rowOffset;
        if (region == 0) {
            const int64_t outElemOffset = outRowStart * tiling_.keyDim + c0;
            if constexpr (kIsFloat) {
                CopyUb2Gm2D(qOutGm_, outElemOffset, outF32, rowsAct, width, tiling_.keyDim, pitch);
            } else {
                LocalTensor<T> outRaw = Raw(OFF_OUT_RAW);
                Cast(outRaw, outF32, RoundMode::CAST_RINT, static_cast<int32_t>(rowsAct * pitch));
                CopyUb2Gm2D(qOutGm_, outElemOffset, outRaw, rowsAct, width, tiling_.keyDim, pitch);
            }
        } else if (region == 1) {
            const int64_t outElemOffset = outRowStart * tiling_.keyDim + (c0 - tiling_.keyDim);
            if constexpr (kIsFloat) {
                CopyUb2Gm2D(kOutGm_, outElemOffset, outF32, rowsAct, width, tiling_.keyDim, pitch);
            } else {
                LocalTensor<T> outRaw = Raw(OFF_OUT_RAW);
                Cast(outRaw, outF32, RoundMode::CAST_RINT, static_cast<int32_t>(rowsAct * pitch));
                CopyUb2Gm2D(kOutGm_, outElemOffset, outRaw, rowsAct, width, tiling_.keyDim, pitch);
            }
        } else {
            const int64_t outElemOffset = outRowStart * tiling_.valueDim + (c0 - 2 * tiling_.keyDim);
            if constexpr (kIsFloat) {
                CopyUb2Gm2D(vOutGm_, outElemOffset, outF32, rowsAct, width, tiling_.valueDim, pitch);
            } else {
                LocalTensor<T> outRaw = Raw(OFF_OUT_RAW);
                Cast(outRaw, outF32, RoundMode::CAST_RINT, static_cast<int32_t>(rowsAct * pitch));
                CopyUb2Gm2D(vOutGm_, outElemOffset, outRaw, rowsAct, width, tiling_.valueDim, pitch);
            }
        }

        // Cache write-back happens in the first row block of each (seq, colTile).
        // That task also owns the history read, so read==write in-place updates
        // are serialized inside one core and never race with other row blocks.
        if (rowOffset == 0 && writeIdx >= 0 && tiling_.cacheHist > 0) {
            if (histRows > 0) {
                const int64_t cacheDstOffset =
                    static_cast<int64_t>(writeIdx) * tiling_.cacheHist * tiling_.cacheStride +
                    tiling_.cacheColOffset + c0;
                LocalTensor<float> histSrc;
                if (seqLen <= ROWS_BLOCK) {
                    // Single-block sequence: stream[seqLen : seqLen + histRows]
                    // is already staged in UB (covers L < K - 1 as well).
                    histSrc = streamF32[static_cast<uint32_t>(rowsAct * pitch)];
                } else {
                    // Multi-block sequence (L >= 32 > histRows): new history rows
                    // are the last histRows rows of qkv, loaded directly from the
                    // read-only qkv input into the now-free out region.
                    LocalTensor<float> tailF32 = outF32;
                    LocalTensor<T> tailRaw = Raw(OFF_OUT_RAW);
                    const int64_t tailRowStart = seqStart + seqLen - histRows;
                    if constexpr (kIsFloat) {
                        CopyGm2Ub2D(tailF32, qkvGm_, tailRowStart * tiling_.convDim + c0, histRows, width,
                                    tiling_.convDim, pitch);
                    } else {
                        CopyGm2Ub2D(tailRaw, qkvGm_, tailRowStart * tiling_.convDim + c0, histRows, width,
                                    tiling_.convDim, pitch);
                        Cast(tailF32, tailRaw, RoundMode::CAST_NONE, static_cast<int32_t>(histRows * pitch));
                    }
                    histSrc = tailF32;
                }
                if constexpr (kIsFloat) {
                    CopyUb2Gm2D(cacheOutGm_, cacheDstOffset, histSrc, histRows, width, tiling_.cacheStride, pitch);
                } else {
                    LocalTensor<T> histRaw = Raw(OFF_WEIGHT_RAW);
                    Cast(histRaw, histSrc, RoundMode::CAST_RINT, static_cast<int32_t>(histRows * pitch));
                    CopyUb2Gm2D(cacheOutGm_, cacheDstOffset, histRaw, histRows, width, tiling_.cacheStride, pitch);
                }
            }
            if (tiling_.cacheHist > histRows) {
                const int64_t totalTail = tiling_.cacheHist - histRows;
                LocalTensor<float> zeroF = F32(OFF_ZERO_F32);
                Duplicate(zeroF, 0.0f, static_cast<int32_t>(ZERO_ROWS * pitch));
                if constexpr (kIsFloat) {
                    for (int64_t r = 0; r < totalTail; r += ZERO_ROWS) {
                        const int64_t cnt = (totalTail - r > ZERO_ROWS) ? ZERO_ROWS : (totalTail - r);
                        const int64_t dstOffset =
                            candidate_cache_offset(writeIdx, tiling_.cacheHist, tiling_.cacheStride,
                                                   tiling_.cacheColOffset, c0, histRows + r);
                        CopyUb2Gm2D(cacheOutGm_, dstOffset, zeroF, cnt, width, tiling_.cacheStride, pitch);
                    }
                } else {
                    LocalTensor<T> zeroRaw = Raw(OFF_ZERO_RAW);
                    Cast(zeroRaw, zeroF, RoundMode::CAST_RINT, static_cast<int32_t>(ZERO_ROWS * pitch));
                    for (int64_t r = 0; r < totalTail; r += ZERO_ROWS) {
                        const int64_t cnt = (totalTail - r > ZERO_ROWS) ? ZERO_ROWS : (totalTail - r);
                        const int64_t dstOffset =
                            candidate_cache_offset(writeIdx, tiling_.cacheHist, tiling_.cacheStride,
                                                   tiling_.cacheColOffset, c0, histRows + r);
                        CopyUb2Gm2D(cacheOutGm_, dstOffset, zeroRaw, cnt, width, tiling_.cacheStride, pitch);
                    }
                }
            }
        }
        (void)elemSize;
    }

    __aicore__ inline int64_t candidate_cache_offset(
        int32_t writeIdx, int64_t cacheHist, int64_t cacheStride, int64_t cacheColOffset, int64_t c0, int64_t row)
    {
        return (static_cast<int64_t>(writeIdx) * cacheHist + row) * cacheStride + cacheColOffset + c0;
    }

    __aicore__ inline int64_t AlignUpWidth(int64_t width)
    {
        // Align row pitch to one 64-lane FP32 vector repeat (256B) so both the
        // FP32 compute buffer and the raw T buffer keep every row aligned.
        constexpr int64_t align = 64;
        return ((width + align - 1) / align) * align;
    }

    __aicore__ inline void ProcessGateTask(int64_t gateTaskIdx);

    TPipe pipe_;
    TBuf<TPosition::VECCALC> arenaBuf_;
    LocalTensor<float> allF32_;
    LocalTensor<T> allT_;
    LocalTensor<uint8_t> allU8_;

    FusedGdnConvQkvGateTilingData tiling_{};
    int64_t lastColTile_ = -1;

    GlobalTensor<T> qkvGm_;
    GlobalTensor<T> weightGm_;
    GlobalTensor<T> cacheInGm_;
    GlobalTensor<T> cacheOutGm_;
    GlobalTensor<T> aGm_;
    GlobalTensor<T> bGm_;
    GlobalTensor<T> qOutGm_;
    GlobalTensor<T> kOutGm_;
    GlobalTensor<T> vOutGm_;
    GlobalTensor<T> gOutGm_;
    GlobalTensor<T> betaOutGm_;
    GlobalTensor<float> aLogGm_;
    GlobalTensor<float> dtBiasGm_;

    __gm__ int32_t *cuPtr_ = nullptr;
    __gm__ int32_t *readIdxPtr_ = nullptr;
    __gm__ int32_t *writeIdxPtr_ = nullptr;
    __gm__ uint8_t *initPtr_ = nullptr;
};

template <typename T>
__aicore__ inline void FusedGdnConvQkvGateKernel<T>::ProcessGateTask(int64_t gateTaskIdx)
{
    const int64_t Tn = tiling_.numTokens;
    const int64_t rowStart = gateTaskIdx * GATE_ROWS;
    int64_t rows = Tn - rowStart;
    if (rows > GATE_ROWS) {
        rows = GATE_ROWS;
    }
    if (rows <= 0) {
        return;
    }
    const int64_t Hv = tiling_.numValueHeads;
    if (Hv <= 0) {
        return;
    }

    const int64_t Pg = GATE_TILE_COLS;
    LocalTensor<float> aF32 = F32(GOFF_A_F32);
    LocalTensor<float> bF32 = F32(GOFF_B_F32);
    LocalTensor<float> gF32 = F32(GOFF_G_F32);
    LocalTensor<float> betaF32 = F32(GOFF_BETA_F32);
    LocalTensor<float> dtBuf = F32(GOFF_VEC + 0 * GSZ_VEC_ROW);
    LocalTensor<float> alogBuf = F32(GOFF_VEC + 1 * GSZ_VEC_ROW);
    LocalTensor<float> negExpBuf = F32(GOFF_VEC + 2 * GSZ_VEC_ROW);

    for (int64_t h0 = 0; h0 < Hv; h0 += GATE_TILE_COLS) {
        int64_t width = Hv - h0;
        if (width > GATE_TILE_COLS) {
            width = GATE_TILE_COLS;
        }
        const int32_t cnt = static_cast<int32_t>(width);

        if constexpr (kIsFloat) {
            CopyGm2Ub2D(aF32, aGm_, rowStart * Hv + h0, rows, width, Hv, Pg);
            CopyGm2Ub2D(bF32, bGm_, rowStart * Hv + h0, rows, width, Hv, Pg);
        } else {
            LocalTensor<T> aRaw = Raw(GOFF_A_RAW);
            LocalTensor<T> bRaw = Raw(GOFF_B_RAW);
            CopyGm2Ub2D(aRaw, aGm_, rowStart * Hv + h0, rows, width, Hv, Pg);
            CopyGm2Ub2D(bRaw, bGm_, rowStart * Hv + h0, rows, width, Hv, Pg);
            Cast(aF32, aRaw, RoundMode::CAST_NONE, static_cast<int32_t>(rows * Pg));
            Cast(bF32, bRaw, RoundMode::CAST_NONE, static_cast<int32_t>(rows * Pg));
        }

        CopyGm2Ub1D(alogBuf, aLogGm_, h0, width);
        CopyGm2Ub1D(dtBuf, dtBiasGm_, h0, width);
        Exp(negExpBuf, alogBuf, cnt);
        Muls(negExpBuf, negExpBuf, -1.0f, cnt);

        // Vectorized over the whole [rows, Pg] matrix (large vector counts);
        // per-head vectors broadcast across rows via repeat stride 0.
        const int32_t total = static_cast<int32_t>(rows * Pg);
        const uint8_t repRows = static_cast<uint8_t>(rows);
        const uint64_t maskW = static_cast<uint64_t>(width);
        const uint8_t repBlocks = static_cast<uint8_t>(Pg / 8); // 32B blocks per row
        BinaryRepeatParams bcast(1, 1, 1, repBlocks, repBlocks, 0);

        // x = a + dt_bias  -> stored in gF32 temporarily
        Add(gF32, aF32, dtBuf, maskW, repRows, bcast);
        // softplus(x, threshold=20) = log(1 + exp(min(x, 20))) + relu(x - 20)
        Mins(betaF32, gF32, 20.0f, total);
        Exp(betaF32, betaF32, total);
        Adds(betaF32, betaF32, 1.0f, total);
        Ln(betaF32, betaF32, total);
        Adds(aF32, gF32, -20.0f, total);
        Relu(aF32, aF32, total);
        Add(betaF32, betaF32, aF32, total);
        // g = -exp(a_log) * softplus
        Mul(gF32, betaF32, negExpBuf, maskW, repRows, bcast);

        // beta = 1 / (1 + exp(-b))  -> overwrite bF32 with beta
        Muls(aF32, bF32, -1.0f, total);
        Exp(aF32, aF32, total);
        Adds(aF32, aF32, 1.0f, total);
        Duplicate(bF32, 1.0f, total);
        Div(bF32, bF32, aF32, total);

        if constexpr (kIsFloat) {
            CopyUb2Gm2D(gOutGm_, rowStart * Hv + h0, gF32, rows, width, Hv, Pg);
            CopyUb2Gm2D(betaOutGm_, rowStart * Hv + h0, bF32, rows, width, Hv, Pg);
        } else {
            LocalTensor<T> gRaw = Raw(GOFF_G_RAW);
            LocalTensor<T> betaRaw = Raw(GOFF_BETA_RAW);
            Cast(gRaw, gF32, RoundMode::CAST_RINT, static_cast<int32_t>(rows * Pg));
            Cast(betaRaw, bF32, RoundMode::CAST_RINT, static_cast<int32_t>(rows * Pg));
            CopyUb2Gm2D(gOutGm_, rowStart * Hv + h0, gRaw, rows, width, Hv, Pg);
            CopyUb2Gm2D(betaOutGm_, rowStart * Hv + h0, betaRaw, rows, width, Hv, Pg);
        }
    }
}

template <typename T>
__aicore__ inline void FusedGdnConvQkvGateKernel<T>::Process()
{
    if (tiling_.numTokens <= 0 || tiling_.numSeqs <= 0) {
        return;
    }
    const int64_t coreIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t coreNum = static_cast<int64_t>(GetBlockNum());
    if (coreIdx < 0 || coreIdx >= coreNum) {
        return;
    }

    int64_t totalNB = 0;
    for (int64_t s = 0; s < tiling_.numSeqs; ++s) {
        const int64_t start = static_cast<int64_t>(cuPtr_[s]);
        const int64_t end = static_cast<int64_t>(cuPtr_[s + 1]);
        const int64_t len = end - start;
        if (len > 0) {
            totalNB += (len + ROWS_BLOCK - 1) / ROWS_BLOCK;
        }
    }
    if (totalNB <= 0) {
        return;
    }
    const int64_t convTasks = totalNB * tiling_.numColTiles;
    const int64_t gateTasks =
        (tiling_.computeGate != 0 && tiling_.numValueHeads > 0)
            ? (tiling_.numTokens + GATE_ROWS - 1) / GATE_ROWS
            : 0;
    const int64_t totalTasks = convTasks + gateTasks;
    if (totalTasks <= 0) {
        return;
    }
    const int64_t perCore = (totalTasks + coreNum - 1) / coreNum;
    int64_t taskBegin = coreIdx * perCore;
    int64_t taskEnd = taskBegin + perCore;
    if (taskEnd > totalTasks) {
        taskEnd = totalTasks;
    }
    if (taskBegin >= totalTasks) {
        return;
    }
    for (int64_t task = taskBegin; task < taskEnd; ++task) {
        if (task < convTasks) {
            ProcessConvTask(task, totalNB);
        } else {
            ProcessGateTask(task - convTasks);
        }
    }
}

} // namespace fused_gdn_conv_qkv_gate_ns

#endif // FUSED_GDN_CONV_QKV_GATE_KERNEL_H_
