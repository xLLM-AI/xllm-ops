/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_GATED_INJECT_GROUP_RMS_NORM_COMMON_H
#define FUSED_GATED_INJECT_GROUP_RMS_NORM_COMMON_H

#include <type_traits>
#include "kernel_operator.h"

namespace FusedGatedInjectGroupRmsNormKernel {

constexpr uint32_t BLK_BYTES = 32;
constexpr uint32_t FP32_REP_ELEMS = 64;
constexpr uint32_t FP32_BLK_ELEMS = 8;
constexpr uint32_t REDUCE_WORK_BYTES = 1024;
constexpr uint32_t REDUCE_AUX_BYTES = 256;

template <typename T>
__aicore__ inline void CopyGmToUb(const AscendC::LocalTensor<T>& dst,
    const AscendC::GlobalTensor<T>& srcGm, uint32_t elemCount, uint32_t alignedElems, uint32_t isAligned)
{
    if (isAligned != 0U) {
        AscendC::DataCopy(dst, srcGm, alignedElems);
    } else {
        AscendC::DataCopyExtParams copyParams{
            1, static_cast<uint32_t>(elemCount * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(dst, srcGm, copyParams, padParams);
    }
}

template <typename T>
__aicore__ inline void CopyUbToGm(const AscendC::GlobalTensor<T>& dstGm,
    const AscendC::LocalTensor<T>& src, uint32_t elemCount, uint32_t alignedElems, uint32_t isAligned)
{
    if (isAligned != 0U) {
        AscendC::DataCopy(dstGm, src, alignedElems);
    } else {
        AscendC::DataCopyExtParams copyParams{
            1, static_cast<uint32_t>(elemCount * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPad(dstGm, src, copyParams);
    }
}

template <typename T>
__aicore__ inline void CastToFp32(const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<T>& src, uint32_t count)
{
    if constexpr (std::is_same_v<T, float>) {
        AscendC::Adds(dst, src, 0.0f, static_cast<int32_t>(count));
    } else {
        AscendC::Cast(dst, src, AscendC::RoundMode::CAST_NONE, count);
    }
}

template <typename T>
__aicore__ inline void CastFromFp32(const AscendC::LocalTensor<T>& dst,
    const AscendC::LocalTensor<float>& src, uint32_t count)
{
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        AscendC::Cast(dst, src, AscendC::RoundMode::CAST_RINT, count);
    } else if constexpr (std::is_same_v<T, half>) {
        AscendC::Cast(dst, src, AscendC::RoundMode::CAST_NONE, count);
    } else {
        AscendC::Adds(dst, src, 0.0f, static_cast<int32_t>(count));
    }
}

__aicore__ inline uint32_t PrevPowerOfTwo(uint32_t n)
{
    n |= (n >> 1U);
    n |= (n >> 2U);
    n |= (n >> 4U);
    n |= (n >> 8U);
    n |= (n >> 16U);
    return (n + 1U) >> 1U;
}

__aicore__ inline void ReduceSumFp32(const AscendC::LocalTensor<float>& scalarOut,
    const AscendC::LocalTensor<float>& workBuf, const AscendC::LocalTensor<float>& src, uint32_t elemCount)
{
    if (elemCount <= FP32_REP_ELEMS) {
        AscendC::WholeReduceSum<float>(
            scalarOut, src, static_cast<int32_t>(elemCount), 1, 1, 1, FP32_BLK_ELEMS);
        return;
    }
    uint32_t body = PrevPowerOfTwo(elemCount);
    const uint32_t tail = elemCount - body;
    if (tail > 0U) {
        AscendC::Add(src, src, src[body], static_cast<int32_t>(tail));
        AscendC::PipeBarrier<PIPE_V>();
    }
    while (body > 256U) {
        body >>= 1U;
        AscendC::Add(src, src, src[body], static_cast<int32_t>(body));
        AscendC::PipeBarrier<PIPE_V>();
    }
    if (body == 256U) {
        AscendC::BlockReduceSum<float>(workBuf, src, 4, FP32_REP_ELEMS, 1, 1, FP32_BLK_ELEMS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum<float>(scalarOut, workBuf, 32, 1, 1, 1, FP32_BLK_ELEMS);
        return;
    }
    if (body > FP32_REP_ELEMS) {
        body >>= 1U;
        AscendC::Add(src, src, src[body], static_cast<int32_t>(body));
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::WholeReduceSum<float>(scalarOut, src, static_cast<int32_t>(body), 1, 1, 1, FP32_BLK_ELEMS);
}

template <bool HIGH_PRECISION>
__aicore__ inline void ComputeInvRmsBroadcast(const AscendC::LocalTensor<float>& brcbBuf,
    const AscendC::LocalTensor<float>& scalarOut, const AscendC::LocalTensor<float>& oneBuf,
    float invGroupSize, float epsilon)
{
    AscendC::Muls(scalarOut, scalarOut, invGroupSize, 1);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(scalarOut, scalarOut, epsilon, 1);
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (HIGH_PRECISION) {
        AscendC::Sqrt(scalarOut, scalarOut, 1);
        AscendC::Duplicate(oneBuf, 1.0f, 1);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(scalarOut, oneBuf, scalarOut, 1);
    } else {
        AscendC::Rsqrt(scalarOut, scalarOut, 1);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Brcb(brcbBuf, scalarOut, 1, {1, FP32_BLK_ELEMS});
}

__aicore__ inline void MulBroadcastBlock(const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src, const AscendC::LocalTensor<float>& brcbBuf, uint32_t count)
{
    const uint32_t fullReps = count / FP32_REP_ELEMS;
    const uint32_t rem = count % FP32_REP_ELEMS;
    const AscendC::BinaryRepeatParams params{1, 1, 0, FP32_BLK_ELEMS, FP32_BLK_ELEMS, 0};
    if (fullReps > 0U) {
        AscendC::Mul(dst, src, brcbBuf, FP32_REP_ELEMS, static_cast<uint8_t>(fullReps), params);
    }
    if (rem > 0U) {
        const uint32_t off = fullReps * FP32_REP_ELEMS;
        AscendC::Mul(dst[off], src[off], brcbBuf, static_cast<uint64_t>(rem), 1, params);
    }
}

__aicore__ inline void ComputeCoreRange(uint32_t blockIdx, uint32_t usedCoreNum,
    uint32_t baseTasks, uint32_t bigCoreNum, uint32_t& taskStart, uint32_t& taskCount)
{
    if (blockIdx >= usedCoreNum) {
        taskStart = 0;
        taskCount = 0;
        return;
    }
    if (blockIdx < bigCoreNum) {
        taskCount = baseTasks + 1U;
        taskStart = blockIdx * taskCount;
    } else {
        taskCount = baseTasks;
        taskStart = bigCoreNum * (baseTasks + 1U) + (blockIdx - bigCoreNum) * baseTasks;
    }
}

template <typename T>
__aicore__ inline void LoadGateSlice(const AscendC::LocalTensor<float>& gateFp32,
    const AscendC::LocalTensor<T>& gateRaw, const AscendC::GlobalTensor<T>& gateGm,
    uint64_t elemOffset, uint32_t elemCount)
{
    AscendC::DataCopyExtParams copyParams{
        1, static_cast<uint32_t>(elemCount * sizeof(T)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    if constexpr (std::is_same_v<T, float>) {
        AscendC::DataCopyPad(gateFp32, gateGm[elemOffset], copyParams, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
    } else {
        AscendC::DataCopyPad(gateRaw, gateGm[elemOffset], copyParams, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        AscendC::Cast(gateFp32, gateRaw, AscendC::RoundMode::CAST_NONE, elemCount);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
    }
}

template <typename T>
class KernelBase {
public:
    static constexpr bool IS_FLOAT = std::is_same_v<T, float>;

protected:
    __aicore__ inline void InitCommon(GM_ADDR residual, GM_ADDR output, GM_ADDR gate, GM_ADDR weight,
        GM_ADDR normed, GM_ADDR residualOut, const FusedGatedInjectGroupRmsNormTilingData& tiling,
        AscendC::TPipe* pipe)
    {
        tiling_ = tiling;
        pipe_ = pipe;
        resGm_.SetGlobalBuffer((__gm__ T*)residual);
        outGm_.SetGlobalBuffer((__gm__ T*)output);
        gateGm_.SetGlobalBuffer((__gm__ T*)gate);
        weightGm_.SetGlobalBuffer((__gm__ T*)weight);
        normedGm_.SetGlobalBuffer((__gm__ T*)normed);
        resOutGm_.SetGlobalBuffer((__gm__ T*)residualOut);
        ComputeCoreRange(AscendC::GetBlockIdx(), tiling_.usedCoreNum,
            tiling_.baseTasksPerCore, tiling_.bigCoreNum, taskStart_, taskCount_);
    }

    __aicore__ inline void InitCommonSmallBufs(uint32_t fp32Bytes)
    {
        pipe_->InitBuffer(reduceWorkBuf_, REDUCE_WORK_BYTES);
        pipe_->InitBuffer(reduceAuxBuf_, REDUCE_AUX_BYTES);
        pipe_->InitBuffer(gateFp32Buf_, tiling_.gateFp32Bytes);
        if constexpr (!IS_FLOAT) {
            pipe_->InitBuffer(gateRawBuf_, tiling_.gateRawBytes);
        }
        pipe_->InitBuffer(combFp32Buf_, fp32Bytes);
        pipe_->InitBuffer(tmpFp32Buf_, fp32Bytes);
    }

    AscendC::TPipe* pipe_ = nullptr;
    FusedGatedInjectGroupRmsNormTilingData tiling_{};
    uint32_t taskStart_ = 0;
    uint32_t taskCount_ = 0;

    AscendC::GlobalTensor<T> resGm_;
    AscendC::GlobalTensor<T> outGm_;
    AscendC::GlobalTensor<T> gateGm_;
    AscendC::GlobalTensor<T> weightGm_;
    AscendC::GlobalTensor<T> normedGm_;
    AscendC::GlobalTensor<T> resOutGm_;

    AscendC::TBuf<AscendC::TPosition::VECCALC> reduceWorkBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> reduceAuxBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gateFp32Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gateRawBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> combFp32Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpFp32Buf_;
};

} // namespace FusedGatedInjectGroupRmsNormKernel

#endif // FUSED_GATED_INJECT_GROUP_RMS_NORM_COMMON_H
