/*!
 * \file sigmoid_mul_vf.h
 * \brief SigmoidMul operator kernel for Ascend 950 (arch35 / DAV_3510).
 *
 * out = x * sigmoid(gate); gate is [M, N] (element-wise) or [M, 1] (row-broadcast).
 * Vector math runs in VF (__simd_vf__ / MicroAPI): b16 inputs are unpacked straight
 * into fp32 vector registers, sigmoid + mul stay in registers, and the result is
 * packed back, so no fp32 scratch ever touches UB.
 */
#ifndef SIGMOID_MUL_VF_H
#define SIGMOID_MUL_VF_H

#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../sigmoid_mul_tiling_data.h"
#include "../sigmoid_mul_tiling_key.h"

namespace NsSigmoidMul {

using namespace AscendC;

constexpr uint32_t VF_F32_LANES = 256 / sizeof(float);
constexpr int64_t VF_ELEM_ALIGN = 64;

constexpr AscendC::MicroAPI::CastTrait CAST_B16_TO_F32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr AscendC::MicroAPI::CastTrait CAST_F32_TO_B16 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

template <typename T>
__simd_vf__ inline void SigmoidMulFlatVf(
    __ubuf__ T* outAddr, __ubuf__ T* xAddr, __ubuf__ T* gateAddr, uint32_t count)
{
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> xReg;
        AscendC::MicroAPI::RegTensor<float> gReg;
        AscendC::MicroAPI::RegTensor<float> oneReg;
        AscendC::MicroAPI::MaskReg allMask =
            AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::Duplicate(oneReg, static_cast<float>(1), allMask);

        uint32_t remaining = count;
        const uint16_t loops = static_cast<uint16_t>((count + VF_F32_LANES - 1) / VF_F32_LANES);
        for (uint16_t i = 0; i < loops; ++i) {
            AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::UpdateMask<float>(remaining);
            const uint32_t offset = static_cast<uint32_t>(i) * VF_F32_LANES;
            if constexpr (std::is_same_v<T, float>) {
                AscendC::MicroAPI::LoadAlign(xReg, xAddr + offset);
                AscendC::MicroAPI::LoadAlign(gReg, gateAddr + offset);
            } else {
                AscendC::MicroAPI::RegTensor<T> xRaw;
                AscendC::MicroAPI::RegTensor<T> gRaw;
                AscendC::MicroAPI::LoadAlign<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
                    xRaw, xAddr + offset);
                AscendC::MicroAPI::LoadAlign<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
                    gRaw, gateAddr + offset);
                AscendC::MicroAPI::Cast<float, T, CAST_B16_TO_F32>(xReg, xRaw, mask);
                AscendC::MicroAPI::Cast<float, T, CAST_B16_TO_F32>(gReg, gRaw, mask);
            }
            // sigmoid(g) = 1 / (1 + exp(-g)), then out = x * sigmoid(g)
            AscendC::MicroAPI::Muls(gReg, gReg, static_cast<float>(-1), mask);
            AscendC::MicroAPI::Exp(gReg, gReg, mask);
            AscendC::MicroAPI::Adds(gReg, gReg, static_cast<float>(1), mask);
            AscendC::MicroAPI::Div(gReg, oneReg, gReg, mask);
            AscendC::MicroAPI::Mul(xReg, xReg, gReg, mask);
            if constexpr (std::is_same_v<T, float>) {
                AscendC::MicroAPI::StoreAlign(outAddr + offset, xReg, mask);
            } else {
                AscendC::MicroAPI::RegTensor<T> yRaw;
                AscendC::MicroAPI::Cast<T, float, CAST_F32_TO_B16>(yRaw, xReg, mask);
                AscendC::MicroAPI::StoreAlign<T, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
                    outAddr + offset, yRaw, mask);
            }
        }
    }
}

template <typename T>
__simd_vf__ inline void SigmoidGateVf(
    __ubuf__ float* sigAddr, __ubuf__ T* gateAddr, uint32_t count)
{
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> gReg;
        AscendC::MicroAPI::RegTensor<float> oneReg;
        AscendC::MicroAPI::MaskReg allMask =
            AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::Duplicate(oneReg, static_cast<float>(1), allMask);

        uint32_t remaining = count;
        const uint16_t loops = static_cast<uint16_t>((count + VF_F32_LANES - 1) / VF_F32_LANES);
        for (uint16_t i = 0; i < loops; ++i) {
            AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::UpdateMask<float>(remaining);
            const uint32_t offset = static_cast<uint32_t>(i) * VF_F32_LANES;
            if constexpr (std::is_same_v<T, float>) {
                AscendC::MicroAPI::LoadAlign(gReg, gateAddr + offset);
            } else {
                AscendC::MicroAPI::RegTensor<T> gRaw;
                AscendC::MicroAPI::LoadAlign<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
                    gRaw, gateAddr + offset);
                AscendC::MicroAPI::Cast<float, T, CAST_B16_TO_F32>(gReg, gRaw, mask);
            }
            AscendC::MicroAPI::Muls(gReg, gReg, static_cast<float>(-1), mask);
            AscendC::MicroAPI::Exp(gReg, gReg, mask);
            AscendC::MicroAPI::Adds(gReg, gReg, static_cast<float>(1), mask);
            AscendC::MicroAPI::Div(gReg, oneReg, gReg, mask);
            AscendC::MicroAPI::StoreAlign(sigAddr + offset, gReg, mask);
        }
    }
}

template <typename T>
__simd_vf__ inline void SigmoidMulBrcVf(
    __ubuf__ T* outAddr, __ubuf__ T* xAddr, __ubuf__ float* sigRowAddr, uint32_t count)
{
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> sigReg;
        AscendC::MicroAPI::RegTensor<float> xReg;
        AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(
            sigReg, sigRowAddr);

        uint32_t remaining = count;
        const uint16_t loops = static_cast<uint16_t>((count + VF_F32_LANES - 1) / VF_F32_LANES);
        for (uint16_t i = 0; i < loops; ++i) {
            AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::UpdateMask<float>(remaining);
            const uint32_t offset = static_cast<uint32_t>(i) * VF_F32_LANES;
            if constexpr (std::is_same_v<T, float>) {
                AscendC::MicroAPI::LoadAlign(xReg, xAddr + offset);
            } else {
                AscendC::MicroAPI::RegTensor<T> xRaw;
                AscendC::MicroAPI::LoadAlign<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
                    xRaw, xAddr + offset);
                AscendC::MicroAPI::Cast<float, T, CAST_B16_TO_F32>(xReg, xRaw, mask);
            }
            AscendC::MicroAPI::Mul(xReg, xReg, sigReg, mask);
            if constexpr (std::is_same_v<T, float>) {
                AscendC::MicroAPI::StoreAlign(outAddr + offset, xReg, mask);
            } else {
                AscendC::MicroAPI::RegTensor<T> yRaw;
                AscendC::MicroAPI::Cast<T, float, CAST_F32_TO_B16>(yRaw, xReg, mask);
                AscendC::MicroAPI::StoreAlign<T, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
                    outAddr + offset, yRaw, mask);
            }
        }
    }
}

template <typename T>
__simd_vf__ inline void SigmoidMulBrcRowsVf(
    __ubuf__ T* outAddr, __ubuf__ T* xAddr, __ubuf__ float* sigRowAddr,
    uint32_t rowWidth, uint32_t numRows)
{
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> sigReg;
        AscendC::MicroAPI::RegTensor<float> xReg;
        const uint16_t loops = static_cast<uint16_t>((rowWidth + VF_F32_LANES - 1) / VF_F32_LANES);
        const uint16_t rows = static_cast<uint16_t>(numRows);
        for (uint16_t r = 0; r < rows; ++r) {
            AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(
                sigReg, sigRowAddr + r);
            uint32_t remaining = rowWidth;
            const uint32_t rowOffset = static_cast<uint32_t>(r) * rowWidth;
            for (uint16_t i = 0; i < loops; ++i) {
                AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::UpdateMask<float>(remaining);
                const uint32_t offset = rowOffset + static_cast<uint32_t>(i) * VF_F32_LANES;
                if constexpr (std::is_same_v<T, float>) {
                    AscendC::MicroAPI::LoadAlign(xReg, xAddr + offset);
                } else {
                    AscendC::MicroAPI::RegTensor<T> xRaw;
                    AscendC::MicroAPI::LoadAlign<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
                        xRaw, xAddr + offset);
                    AscendC::MicroAPI::Cast<float, T, CAST_B16_TO_F32>(xReg, xRaw, mask);
                }
                AscendC::MicroAPI::Mul(xReg, xReg, sigReg, mask);
                if constexpr (std::is_same_v<T, float>) {
                    AscendC::MicroAPI::StoreAlign(outAddr + offset, xReg, mask);
                } else {
                    AscendC::MicroAPI::RegTensor<T> yRaw;
                    AscendC::MicroAPI::Cast<T, float, CAST_F32_TO_B16>(yRaw, xReg, mask);
                    AscendC::MicroAPI::StoreAlign<T, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
                        outAddr + offset, yRaw, mask);
                }
            }
        }
    }
}

template <typename T, int MODE>
class SigmoidMul {
    static constexpr int32_t BUFFER_NUM = 2;

public:
    __aicore__ inline SigmoidMul() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gate, GM_ADDR y,
        const SigmoidMulTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessFlat();
    __aicore__ inline void ProcessBroadcast();
    __aicore__ inline void CopyInFlat(int64_t progress, int64_t currentNum);
    __aicore__ inline void ComputeFlat(int64_t currentNum);
    __aicore__ inline void CopyOutFlat(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyInChunk(int64_t chunkIdx, int64_t currentNum);
    __aicore__ inline void ComputeChunk(int64_t row, int64_t currentNum);
    __aicore__ inline void CopyOutChunk(int64_t chunkIdx, int64_t currentNum);
    __aicore__ inline void ProcessBroadcastBatched();
    __aicore__ inline void CopyInTile(int64_t tileIdx);
    __aicore__ inline void ComputeTile(int64_t tileIdx);
    __aicore__ inline void CopyOutTile(int64_t tileIdx);
    __aicore__ inline int64_t TileRows(int64_t tileIdx) const;
    __aicore__ inline int64_t TileElemOffset(int64_t tileIdx) const;
    __aicore__ inline int64_t TileElemNum(int64_t tileIdx) const;
    __aicore__ inline int64_t ChunkNum(int64_t chunkIdx) const;
    __aicore__ inline int64_t ChunkOffset(int64_t chunkIdx) const;
    __aicore__ inline int64_t FlatTileNum(int64_t idx, int64_t loopCount) const;

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueG;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;
    TBuf<QuePosition::VECCALC> sigGateBuf_;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMG;
    GlobalTensor<T> outputGMZ;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t bufElems_ = 0;
    int64_t rowWidth_ = 0;
    int64_t rows_ = 0;
    int64_t gateVecLen_ = 0;
    int64_t rowsPerCore_ = 0;
    int64_t rowStart_ = 0;
    int64_t coreRows_ = 0;
    int64_t chunksPerRow_ = 0;
    int64_t totalChunks_ = 0;
    int64_t rowsPerTile_ = 1;
    int64_t totalTiles_ = 0;
    bool isBroadcast_ = false;
};

template <typename T, int MODE>
__aicore__ inline void SigmoidMul<T, MODE>::Init(GM_ADDR x, GM_ADDR gate, GM_ADDR y,
    const SigmoidMulTilingData* tilingData)
{
    isBroadcast_ = (tilingData->isBroadcast != 0);
    rowWidth_ = tilingData->rowWidth;
    ubLength_ = tilingData->ubFactor;
    bufElems_ = ((ubLength_ + VF_ELEM_ALIGN - 1) / VF_ELEM_ALIGN) * VF_ELEM_ALIGN;
    const int64_t coreIdx = AscendC::GetBlockIdx();
    const int64_t coreNum = AscendC::GetBlockNum();

    if constexpr (MODE == 1) {
        rows_ = tilingData->totalNum / tilingData->rowWidth;
        rowsPerCore_ = (rows_ + coreNum - 1) / coreNum;
        rowStart_ = coreIdx * rowsPerCore_;
        const int64_t rowEnd = (rowStart_ + rowsPerCore_ > rows_) ? rows_ : (rowStart_ + rowsPerCore_);
        coreRows_ = (rowEnd > rowStart_) ? (rowEnd - rowStart_) : 0;
        blockLength_ = coreRows_ * rowWidth_;
        inputGMX.SetGlobalBuffer((__gm__ T*)x + rowStart_ * rowWidth_, blockLength_);
        inputGMG.SetGlobalBuffer((__gm__ T*)gate, rows_);
        outputGMZ.SetGlobalBuffer((__gm__ T*)y + rowStart_ * rowWidth_, blockLength_);
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufElems_ * sizeof(T));
        pipe.InitBuffer(outputQueueZ, BUFFER_NUM, bufElems_ * sizeof(T));
        gateVecLen_ = ((coreRows_ + 127) / 128) * 128;
        if (gateVecLen_ < 128) {
            gateVecLen_ = 128;
        }
        pipe.InitBuffer(inputQueueG, 1, gateVecLen_ * sizeof(T));
        pipe.InitBuffer(sigGateBuf_, gateVecLen_ * sizeof(float));
        chunksPerRow_ = (rowWidth_ + ubLength_ - 1) / ubLength_;
        totalChunks_ = coreRows_ * chunksPerRow_;
        if (ubLength_ >= rowWidth_) {
            rowsPerTile_ = ubLength_ / rowWidth_;
            if (rowsPerTile_ < 1) {
                rowsPerTile_ = 1;
            }
            if (coreRows_ > 0 && rowsPerTile_ > coreRows_) {
                rowsPerTile_ = coreRows_;
            }
            totalTiles_ = (coreRows_ + rowsPerTile_ - 1) / rowsPerTile_;
        }
    } else {
        const int64_t total = tilingData->totalNum;
        const int64_t offset = coreIdx * tilingData->blockFactor;
        const int64_t remainder = total - offset;
        blockLength_ = (remainder > tilingData->blockFactor) ? tilingData->blockFactor : remainder;
        if (blockLength_ < 0) {
            blockLength_ = 0;
        }
        inputGMX.SetGlobalBuffer((__gm__ T*)x + offset, blockLength_);
        inputGMG.SetGlobalBuffer((__gm__ T*)gate + offset, blockLength_);
        outputGMZ.SetGlobalBuffer((__gm__ T*)y + offset, blockLength_);
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufElems_ * sizeof(T));
        pipe.InitBuffer(inputQueueG, BUFFER_NUM, bufElems_ * sizeof(T));
        pipe.InitBuffer(outputQueueZ, BUFFER_NUM, bufElems_ * sizeof(T));
    }
}

template <typename T, int MODE>
__aicore__ inline void SigmoidMul<T, MODE>::Process()
{
    if constexpr (MODE == 1) {
        ProcessBroadcast();
    } else {
        ProcessFlat();
    }
}

// ---------------------------------------------------------------------------
// Flat mode: gate has the same element count as x; 3-stage prefetch pipeline.
// ---------------------------------------------------------------------------
template <typename T, int MODE>
__aicore__ inline void SigmoidMul<T, MODE>::ProcessFlat()
{
    if (blockLength_ <= 0) {
        return;
    }
    const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;

    CopyInFlat(0, FlatTileNum(0, loopCount));
    for (int64_t i = 0; i < loopCount; ++i) {
        if (i + 1 < loopCount) {
            CopyInFlat(i + 1, FlatTileNum(i + 1, loopCount));
        }
        ComputeFlat(FlatTileNum(i, loopCount));
        if (i > 0) {
            CopyOutFlat(i - 1, FlatTileNum(i - 1, loopCount));
        }
    }
    CopyOutFlat(loopCount - 1, FlatTileNum(loopCount - 1, loopCount));
}

template <typename T, int MODE>
__aicore__ inline int64_t SigmoidMul<T, MODE>::FlatTileNum(int64_t idx, int64_t loopCount) const
{
    return (idx == loopCount - 1) ? (blockLength_ - ubLength_ * idx) : ubLength_;
}

template <typename T, int MODE>
__aicore__ inline void SigmoidMul<T, MODE>::CopyInFlat(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    AscendC::LocalTensor<T> gLocal = inputQueueG.template AllocTensor<T>();
    AscendC::DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    copyParams.rsv = 0;
    AscendC::DataCopyPad(xLocal, inputGMX[progress * ubLength_], copyParams,
                         {false, 0, 0, static_cast<T>(0)});
    AscendC::DataCopyPad(gLocal, inputGMG[progress * ubLength_], copyParams,
                         {false, 0, 0, static_cast<T>(0)});
    inputQueueX.EnQue(xLocal);
    inputQueueG.EnQue(gLocal);
}

template <typename T, int MODE>
__aicore__ inline void SigmoidMul<T, MODE>::ComputeFlat(int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    AscendC::LocalTensor<T> gLocal = inputQueueG.template DeQue<T>();
    AscendC::LocalTensor<T> zLocal = outputQueueZ.template AllocTensor<T>();

    SigmoidMulFlatVf<T>((__ubuf__ T*)zLocal.GetPhyAddr(),
                        (__ubuf__ T*)xLocal.GetPhyAddr(),
                        (__ubuf__ T*)gLocal.GetPhyAddr(),
                        static_cast<uint32_t>(currentNum));
    AscendC::PipeBarrier<PIPE_V>();
    inputQueueX.FreeTensor(xLocal);
    inputQueueG.FreeTensor(gLocal);
    AscendC::PipeBarrier<PIPE_V>();
    outputQueueZ.template EnQue<T>(zLocal);
}

template <typename T, int MODE>
__aicore__ inline void SigmoidMul<T, MODE>::CopyOutFlat(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> zLocal = outputQueueZ.template DeQue<T>();
    AscendC::DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    copyParams.rsv = 0;
    AscendC::DataCopyPad(outputGMZ[progress * ubLength_], zLocal, copyParams);
    outputQueueZ.FreeTensor(zLocal);
}

// ---------------------------------------------------------------------------
// Broadcast mode: gate is [M, 1]; each core owns a contiguous set of rows and
// prefetches chunks across row boundaries with the same depth-2 pipeline.
// ---------------------------------------------------------------------------
template <typename T, int MODE>
__aicore__ inline void SigmoidMul<T, MODE>::ProcessBroadcast()
{
    if (coreRows_ <= 0) {
        return;
    }

    AscendC::LocalTensor<T> gateIn = inputQueueG.template AllocTensor<T>();
    AscendC::DataCopyExtParams gp;
    gp.blockCount = 1;
    gp.blockLen = static_cast<uint32_t>(coreRows_ * sizeof(T));
    gp.srcStride = 0;
    gp.dstStride = 0;
    gp.rsv = 0;
    AscendC::DataCopyPad(gateIn, inputGMG[rowStart_], gp, {false, 0, 0, static_cast<T>(0)});
    inputQueueG.EnQue(gateIn);

    gateIn = inputQueueG.template DeQue<T>();
    AscendC::LocalTensor<float> sigGate = sigGateBuf_.template Get<float>();
    SigmoidGateVf<T>((__ubuf__ float*)sigGate.GetPhyAddr(),
                     (__ubuf__ T*)gateIn.GetPhyAddr(),
                     static_cast<uint32_t>(coreRows_));
    AscendC::PipeBarrier<PIPE_V>();
    inputQueueG.FreeTensor(gateIn);
    AscendC::PipeBarrier<PIPE_V>();

    if (ubLength_ >= rowWidth_) {
        ProcessBroadcastBatched();
        return;
    }

    CopyInChunk(0, ChunkNum(0));
    for (int64_t i = 0; i < totalChunks_; ++i) {
        if (i + 1 < totalChunks_) {
            CopyInChunk(i + 1, ChunkNum(i + 1));
        }
        ComputeChunk(i / chunksPerRow_, ChunkNum(i));
        if (i > 0) {
            CopyOutChunk(i - 1, ChunkNum(i - 1));
        }
    }
    CopyOutChunk(totalChunks_ - 1, ChunkNum(totalChunks_ - 1));
}

template <typename T, int MODE>
__aicore__ inline void SigmoidMul<T, MODE>::ProcessBroadcastBatched()
{
    if (totalTiles_ <= 0) {
        return;
    }
    CopyInTile(0);
    for (int64_t i = 0; i < totalTiles_; ++i) {
        if (i + 1 < totalTiles_) {
            CopyInTile(i + 1);
        }
        ComputeTile(i);
        if (i > 0) {
            CopyOutTile(i - 1);
        }
    }
    CopyOutTile(totalTiles_ - 1);
}

template <typename T, int MODE>
__aicore__ inline int64_t SigmoidMul<T, MODE>::TileRows(int64_t tileIdx) const
{
    const int64_t start = tileIdx * rowsPerTile_;
    const int64_t left = coreRows_ - start;
    return (left > rowsPerTile_) ? rowsPerTile_ : left;
}

template <typename T, int MODE>
__aicore__ inline int64_t SigmoidMul<T, MODE>::TileElemOffset(int64_t tileIdx) const
{
    return tileIdx * rowsPerTile_ * rowWidth_;
}

template <typename T, int MODE>
__aicore__ inline int64_t SigmoidMul<T, MODE>::TileElemNum(int64_t tileIdx) const
{
    return TileRows(tileIdx) * rowWidth_;
}

template <typename T, int MODE>
__aicore__ inline void SigmoidMul<T, MODE>::CopyInTile(int64_t tileIdx)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    AscendC::DataCopyExtParams p;
    p.blockCount = 1;
    p.blockLen = static_cast<uint32_t>(TileElemNum(tileIdx) * sizeof(T));
    p.srcStride = 0;
    p.dstStride = 0;
    p.rsv = 0;
    AscendC::DataCopyPad(xLocal, inputGMX[TileElemOffset(tileIdx)], p,
                         {false, 0, 0, static_cast<T>(0)});
    inputQueueX.EnQue(xLocal);
}

template <typename T, int MODE>
__aicore__ inline void SigmoidMul<T, MODE>::ComputeTile(int64_t tileIdx)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    AscendC::LocalTensor<T> zLocal = outputQueueZ.template AllocTensor<T>();
    AscendC::LocalTensor<float> sigGate = sigGateBuf_.template Get<float>();
    SigmoidMulBrcRowsVf<T>((__ubuf__ T*)zLocal.GetPhyAddr(),
                           (__ubuf__ T*)xLocal.GetPhyAddr(),
                           (__ubuf__ float*)sigGate.GetPhyAddr() + tileIdx * rowsPerTile_,
                           static_cast<uint32_t>(rowWidth_),
                           static_cast<uint32_t>(TileRows(tileIdx)));
    AscendC::PipeBarrier<PIPE_V>();
    inputQueueX.FreeTensor(xLocal);
    AscendC::PipeBarrier<PIPE_V>();
    outputQueueZ.template EnQue<T>(zLocal);
}

template <typename T, int MODE>
__aicore__ inline void SigmoidMul<T, MODE>::CopyOutTile(int64_t tileIdx)
{
    AscendC::LocalTensor<T> zLocal = outputQueueZ.template DeQue<T>();
    AscendC::DataCopyExtParams p;
    p.blockCount = 1;
    p.blockLen = static_cast<uint32_t>(TileElemNum(tileIdx) * sizeof(T));
    p.srcStride = 0;
    p.dstStride = 0;
    p.rsv = 0;
    AscendC::DataCopyPad(outputGMZ[TileElemOffset(tileIdx)], zLocal, p);
    outputQueueZ.FreeTensor(zLocal);
}

template <typename T, int MODE>
__aicore__ inline int64_t SigmoidMul<T, MODE>::ChunkNum(int64_t chunkIdx) const
{
    const int64_t c = chunkIdx % chunksPerRow_;
    return (c == chunksPerRow_ - 1) ? (rowWidth_ - ubLength_ * c) : ubLength_;
}

template <typename T, int MODE>
__aicore__ inline int64_t SigmoidMul<T, MODE>::ChunkOffset(int64_t chunkIdx) const
{
    const int64_t r = chunkIdx / chunksPerRow_;
    const int64_t c = chunkIdx - r * chunksPerRow_;
    return r * rowWidth_ + c * ubLength_;
}

template <typename T, int MODE>
__aicore__ inline void SigmoidMul<T, MODE>::CopyInChunk(int64_t chunkIdx, int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    AscendC::DataCopyExtParams p;
    p.blockCount = 1;
    p.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
    p.srcStride = 0;
    p.dstStride = 0;
    p.rsv = 0;
    AscendC::DataCopyPad(xLocal, inputGMX[ChunkOffset(chunkIdx)], p,
                         {false, 0, 0, static_cast<T>(0)});
    inputQueueX.EnQue(xLocal);
}

template <typename T, int MODE>
__aicore__ inline void SigmoidMul<T, MODE>::ComputeChunk(int64_t row, int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    AscendC::LocalTensor<T> zLocal = outputQueueZ.template AllocTensor<T>();
    AscendC::LocalTensor<float> sigGate = sigGateBuf_.template Get<float>();
    SigmoidMulBrcVf<T>((__ubuf__ T*)zLocal.GetPhyAddr(),
                       (__ubuf__ T*)xLocal.GetPhyAddr(),
                       (__ubuf__ float*)sigGate.GetPhyAddr() + row,
                       static_cast<uint32_t>(currentNum));
    AscendC::PipeBarrier<PIPE_V>();
    inputQueueX.FreeTensor(xLocal);
    AscendC::PipeBarrier<PIPE_V>();
    outputQueueZ.template EnQue<T>(zLocal);
}

template <typename T, int MODE>
__aicore__ inline void SigmoidMul<T, MODE>::CopyOutChunk(int64_t chunkIdx, int64_t currentNum)
{
    AscendC::LocalTensor<T> zLocal = outputQueueZ.template DeQue<T>();
    AscendC::DataCopyExtParams p;
    p.blockCount = 1;
    p.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
    p.srcStride = 0;
    p.dstStride = 0;
    p.rsv = 0;
    AscendC::DataCopyPad(outputGMZ[ChunkOffset(chunkIdx)], zLocal, p);
    outputQueueZ.FreeTensor(zLocal);
}

} // namespace NsSigmoidMul
#endif // SIGMOID_MUL_VF_H
