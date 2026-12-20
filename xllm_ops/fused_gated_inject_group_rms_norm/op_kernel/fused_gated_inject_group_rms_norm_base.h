/**
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_gated_inject_group_rms_norm_base.h
 * \brief 公共常量、单行 CopyIn/CopyOut（DataCopyPad 封装）、Cast、行归约、inv_rms 标量计算
 *
 * 数值契约（三种 dtype 统一）：输入 Cast 到 fp32 -> 全程 fp32 -> 输出 Cast 回目标 dtype（1 次舍入）。
 * 行内按 64 个 fp32 lane（256 B = 1 repeat）对齐；[group_size, group_size_align) 为填充通道，
 * 填充通道在 UB 中恒为 0（初始化清零 + DataCopyPad 零填充），不参与写出。
 */
#ifndef FUSED_GATED_INJECT_GROUP_RMS_NORM_BASE_H_
#define FUSED_GATED_INJECT_GROUP_RMS_NORM_BASE_H_

#include "kernel_operator.h"

namespace FusedGatedInjectGroupRmsNormKernel {
using namespace AscendC;

constexpr uint32_t FP32_LANES_PER_REPEAT = 64;    // 256 B / sizeof(float)
constexpr uint32_t FP32_PER_BLOCK = 8;            // 32 B / sizeof(float)
constexpr uint32_t BLOCK_BYTES = 32;
constexpr uint32_t UB_RESERVED_BYTES = 2048;      // workBuf / gate 标量 / 对齐余量
constexpr uint32_t GATE_SCALAR_BYTES = 32;        // H <= 8 -> 32 B
constexpr uint32_t REDUCE_WORK_FLOATS = 256;      // WholeReduceSum 输出槽 + 1-lane 计算用

__aicore__ inline uint32_t CeilDivU32(uint32_t x, uint32_t y)
{
    return y == 0 ? x : (x + y - 1) / y;
}

__aicore__ inline uint32_t AlignUpU32(uint32_t x, uint32_t align)
{
    return CeilDivU32(x, align) * align;
}

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}

// ---------------------------------------------------------------------------
// GM <-> UB 单行搬运：DataCopyPad 只搬 count 个元素，UB 侧按 32 B 对齐；
// [count, group_size_align) 的填充通道由 UB 初始清零保证为 0（不写脏字节）。
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void CopyInRow(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t count,
                                 uint32_t alignCount)
{
    DataCopyExtParams extParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    uint32_t padElems = alignCount - count;
    // DataCopyPad 右侧填充最大 31 B（16-bit: 15 元素 / fp32: 7 元素）；更大的对齐尾由 UB 初始化清零覆盖
    uint32_t maxPad = BLOCK_BYTES / sizeof(T) - 1;
    uint32_t rightPad = padElems > maxPad ? maxPad : padElems;
    DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(rightPad), static_cast<T>(0)};
    DataCopyPad(dst, src, extParams, padParams);
}

template <typename T>
__aicore__ inline void CopyOutRow(const GlobalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count)
{
    DataCopyExtParams extParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPad(dst, src, extParams);
}

// ---------------------------------------------------------------------------
// Cast：dtype -> fp32（无损）与 fp32 -> dtype（RINT，最近偶数舍入，一次舍入）
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void CastRowToFp32(const LocalTensor<float>& dst, const LocalTensor<T>& src, uint32_t count)
{
    if constexpr (std::is_same<T, float>::value) {
        // fp32：无需 cast，调用方直接使用 src（本函数不应对 float 调用；保留编译期分支）
        return;
    } else {
        Cast(dst, src, RoundMode::CAST_NONE, count);
    }
}

template <typename T>
__aicore__ inline void CastRowFromFp32(const LocalTensor<T>& dst, const LocalTensor<float>& src, uint32_t count)
{
    if constexpr (std::is_same<T, float>::value) {
        return;
    } else {
        Cast(dst, src, RoundMode::CAST_RINT, count);
    }
}

// 把 [from, to) 的填充通道清零（仅 group_size % 64 != 0 时调用；对 fp32 行）
__aicore__ inline void ZeroTail(const LocalTensor<float>& row, uint32_t from, uint32_t to)
{
    if (to > from) {
        // 案 A3: scalar wait vector first (V_S)
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
        // 案 A：逐标量清零，目的地址不受 Duplicate 32B 对齐约束
        for (uint32_t i = from; i < to; ++i) {
            row.SetValue(i, 0.0f);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        PipeBarrier<PIPE_ALL>();
        PipeBarrier<PIPE_V>();
    }
}

// ---------------------------------------------------------------------------
// 行归约：sumSq = Σ_{j < count} src[j]，src 为 fp32、长度 count 为 64 的倍数。
// 步骤：WholeReduceSum 每 64 lane 折成 1 个数（repeatTimes = count/64 个），
//       再对 <= 128 个部分和做标量累加（V_S 同步后读 UB）。
// work 至少 REDUCE_WORK_FLOATS 个 float。
// ---------------------------------------------------------------------------
__aicore__ inline void ReduceSumRow(const LocalTensor<float>& src, const LocalTensor<float>& work,
                                    uint32_t count, float& sumOut)
{
    uint32_t repeatTimes = count / FP32_LANES_PER_REPEAT;
    if (repeatTimes == 0) {
        repeatTimes = 1;
    }
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
    uint32_t P = 8;
    while (P < repeatTimes) {
        P <<= 1;
    }
    Duplicate(work, 0.0f, P);
    PipeBarrier<PIPE_V>();
    WholeReduceSum<float, false>(work, src, FP32_LANES_PER_REPEAT, static_cast<int32_t>(repeatTimes), 1, 1,
                                 FP32_PER_BLOCK);
    for (uint32_t step = 8; step < P; step <<= 1) {
        PipeBarrier<PIPE_V>();
        Add(work, work, work[step], P - step);
    }
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    float acc = 0.0f;
    const uint32_t lanes = 8 < repeatTimes ? 8 : repeatTimes;
    for (uint32_t i = 0; i < lanes; ++i) {
        acc += work.GetValue(i);
    }
    sumOut = acc;
#else
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    float acc = 0.0f;
    for (uint32_t i = 0; i < repeatTimes; ++i) {
        acc += work.GetValue(i);
    }
    sumOut = acc;
#endif
}

// ---------------------------------------------------------------------------
// inv_rms = 1 / sqrt(sumSq * invGroupSize + epsilon)，全部 fp32 向量指令（1 个 block = 8 lane）：
//   work[0] = sumSq -> Muls(1/G) -> Adds(eps) -> Sqrt -> Div(1.0, ·) -> V_S -> 标量读回
// work 复用 REDUCE_WORK_FLOATS 区（前 8 个 float 作为计算槽，后 8 个 float 作为 1.0 常量槽）。
// ---------------------------------------------------------------------------
__aicore__ inline float ComputeInvRms(const LocalTensor<float>& work, float sumSq, float invGroupSize,
                                      float epsilon)
{
    work.SetValue(0, sumSq);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Muls(work, work, invGroupSize, FP32_PER_BLOCK);
    PipeBarrier<PIPE_V>();
    Adds(work, work, epsilon, FP32_PER_BLOCK);
    PipeBarrier<PIPE_V>();
    Sqrt(work, work, FP32_PER_BLOCK);
    PipeBarrier<PIPE_V>();
    Duplicate(work[FP32_PER_BLOCK], 1.0f, FP32_PER_BLOCK);
    PipeBarrier<PIPE_V>();
    Div(work, work[FP32_PER_BLOCK], work, FP32_PER_BLOCK);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    return work.GetValue(0);
}

// ---------------------------------------------------------------------------
// 单行核心：combined = residual + gate * output （fp32）
//   resFp32 已在调用前 Cast 进 combRow；outRow 为 fp32 output 行（已含填充零）。
//   gateValue 为 fp32 标量。
// 用两步 Muls + Add 实现（不依赖 Axpy 的 fp32 形态）：
//   tmp = outRow * gateValue;  combRow += tmp      (tmp 复用 wRow 临时区)
// ---------------------------------------------------------------------------
__aicore__ inline void GatedInject(const LocalTensor<float>& combRow, const LocalTensor<float>& outRow,
                                   const LocalTensor<float>& tmpRow, float gateValue, uint32_t count)
{
    // R10: 单 pass 门控注入 dst = dst + gate * out（Axpy level-2 count 形态）
    (void)tmpRow;
    Axpy(combRow, outRow, gateValue, count);
    PipeBarrier<PIPE_V>();
}

// gamma 仿射：wRow = fp32(weight) (+ 1.0 if addGammaOffset)
__aicore__ inline void BuildGamma(const LocalTensor<float>& wRow, bool addGammaOffset, uint32_t count)
{
    if (addGammaOffset) {
        Adds(wRow, wRow, 1.0f, count);
        PipeBarrier<PIPE_V>();
    }
}

} // namespace FusedGatedInjectGroupRmsNormKernel
#endif // FUSED_GATED_INJECT_GROUP_RMS_NORM_BASE_H_