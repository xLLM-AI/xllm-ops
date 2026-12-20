/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY
 * KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
 * NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the
 * License.
 */

/*!
 * \file fused_gated_inject_group_rms_norm.h
 * \brief Shared tiling view, copy helpers and FP32 row-reduction helpers for
 *        FusedGatedInjectGroupRmsNorm (Ascend Atlas A3, arch 220).
 *
 * The operator is a pure vector (AIV) kernel:
 *   combined[r, s, j]     = residual[r, s, j] + gate[r, s] * output[r, j]
 *   inv[r, s]             = 1 / sqrt(mean_j(combined^2) + epsilon)
 *   residual_out[r, s, j] = combined[r, s, j]
 *   normed[r, s, j]       = combined[r, s, j] * (weight[s, j] + offset)
 *                           * inv[r, s]
 * All intermediate math is FP32, both outputs are rounded back to the input
 * dtype. No HBM workspace and no cross-core communication is used.
 */
#ifndef FUSED_GATED_INJECT_GROUP_RMS_NORM_H_
#define FUSED_GATED_INJECT_GROUP_RMS_NORM_H_

#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace Fgigr {
using namespace AscendC;

constexpr uint32_t UB_ALIGN_BYTES = 32U;
// One FP32 vector repeat covers 64 lanes (256 B).
constexpr uint32_t FP32_PER_REPEAT = 64U;
// One FP32 data block covers 8 lanes (32 B).
constexpr uint32_t FP32_PER_BLOCK = 8U;
constexpr uint32_t MAX_REPEAT_TIMES = 255U;
// Lanes used by the two-stage (per-64-lane then cross-lane) reduction.
constexpr uint32_t REDUCE_ACC_FLOATS = 64U;
constexpr uint32_t SCALAR_BUF_BYTES = 32U;

// Kernel-side view of FusedGatedInjectGroupRmsNormTilingData. Field names of
// the registered tiling struct are frozen by the host contract.
struct TilingView {
  uint64_t numTokens;
  uint64_t numStreams;
  uint64_t groupSize;
  uint64_t width;
  uint64_t tokensPerCore;
  uint64_t unitsPerCore;
  uint32_t mode;
  uint32_t weightResident;
  uint32_t coreNum;
  uint32_t chunkSize;
  float epsilon;
  uint32_t addGammaOffset;
  uint32_t streamChunk;
  uint32_t doubleBuffer;
  uint32_t rowPrefetch;
};

__aicore__ inline uint32_t AlignUp32(uint64_t bytes) {
  if (bytes == 0) {
    return UB_ALIGN_BYTES;
  }
  return static_cast<uint32_t>((bytes + UB_ALIGN_BYTES - 1ULL) /
                               UB_ALIGN_BYTES * UB_ALIGN_BYTES);
}

__aicore__ inline uint64_t MinU64(uint64_t left, uint64_t right) {
  return left < right ? left : right;
}

__aicore__ inline uint32_t MinU32(uint32_t left, uint32_t right) {
  return left < right ? left : right;
}

// GM -> UB with an arbitrary element count. The destination must be a VECIN
// queue buffer: A3 does not support GM -> VECCALC copies. Tail bytes inside
// the last 32 B block are not written, callers must mask them out.
template <typename T>
__aicore__ inline void CopyInPad(const LocalTensor<T>& dst,
                                 const GlobalTensor<T>& src,
                                 uint64_t offset,
                                 uint32_t count) {
  const uint32_t bytes = static_cast<uint32_t>(count * sizeof(T));
  if ((bytes % UB_ALIGN_BYTES) == 0U &&
      ((offset * sizeof(T)) % UB_ALIGN_BYTES) == 0U) {
    // Whole 32 B blocks: the plain DMA path is cheaper than the padding path
    // (no per-lane tail handling) and hits the same alignment guarantees.
    DataCopyParams params{1, static_cast<uint16_t>(bytes / UB_ALIGN_BYTES), 0, 0};
    DataCopy(dst, src[offset], params);
    return;
  }
  DataCopyExtParams copyParams{
      1, bytes, 0, 0, 0};
  DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
  DataCopyPad(dst, src[offset], copyParams, padParams);
}

// UB -> GM with an arbitrary element count.
template <typename T>
__aicore__ inline void CopyOutPad(const GlobalTensor<T>& dst,
                                  uint64_t offset,
                                  const LocalTensor<T>& src,
                                  uint32_t count) {
  const uint32_t bytes = static_cast<uint32_t>(count * sizeof(T));
  if ((bytes % UB_ALIGN_BYTES) == 0U &&
      ((offset * sizeof(T)) % UB_ALIGN_BYTES) == 0U) {
    DataCopyParams params{1, static_cast<uint16_t>(bytes / UB_ALIGN_BYTES), 0, 0};
    DataCopy(dst[offset], src, params);
    return;
  }
  DataCopyExtParams copyParams{
      1, bytes, 0, 0, 0};
  DataCopyPad(dst[offset], src, copyParams);
}

// T -> FP32 in place of a vector pass (FP32 inputs are copied verbatim, the
// cast count is always the exact logical count so padded lanes stay untouched).
template <typename T>
__aicore__ inline void ToFp32(const LocalTensor<float>& dst,
                              const LocalTensor<T>& src,
                              uint32_t count) {
  if constexpr (std::is_same_v<T, float>) {
    Muls(dst, src, 1.0f, static_cast<int32_t>(count));
  } else {
    Cast(dst, src, RoundMode::CAST_NONE, count);
  }
  PipeBarrier<PIPE_V>();
}

// FP32 -> T with round-to-nearest as required by the output contract.
template <typename T>
__aicore__ inline void FromFp32(const LocalTensor<T>& dst,
                                const LocalTensor<float>& src,
                                uint32_t count) {
  if constexpr (std::is_same_v<T, float>) {
    Muls(dst, src, 1.0f, static_cast<int32_t>(count));
  } else {
    Cast(dst, src, RoundMode::CAST_ROUND, count);
  }
  // The source FP32 buffer may be rewritten by the next stream/chunk; make the
  // read visible before the caller issues further vector work.
  PipeBarrier<PIPE_V>();
}

// combined = residual + gate * output, both inputs still in T (split-d).
template <typename T>
__aicore__ inline void CombineFromRaw(const LocalTensor<float>& combined,
                                      const LocalTensor<float>& scratch,
                                      const LocalTensor<T>& residual,
                                      const LocalTensor<T>& output,
                                      float gate,
                                      uint32_t count) {
  if constexpr (std::is_same_v<T, float>) {
    Muls(combined, output, gate, static_cast<int32_t>(count));
    PipeBarrier<PIPE_V>();
    Add(combined, combined, residual, static_cast<int32_t>(count));
  } else {
    Cast(combined, residual, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    Cast(scratch, output, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    Muls(scratch, scratch, gate, static_cast<int32_t>(count));
    PipeBarrier<PIPE_V>();
    Add(combined, combined, scratch, static_cast<int32_t>(count));
  }
  PipeBarrier<PIPE_V>();
}

// gamma = weight (+1 in FP32) -> FP32 scratch.
template <typename T>
__aicore__ inline void LoadGammaFp32(const LocalTensor<float>& gamma,
                                     const LocalTensor<T>& weight,
                                     uint32_t count,
                                     uint32_t addOffset) {
  if constexpr (std::is_same_v<T, float>) {
    const float offset = addOffset != 0U ? 1.0f : 0.0f;
    Adds(gamma, weight, offset, static_cast<int32_t>(count));
  } else {
    Cast(gamma, weight, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    if (addOffset != 0U) {
      Adds(gamma, gamma, 1.0f, static_cast<int32_t>(count));
    }
  }
  PipeBarrier<PIPE_V>();
}

__aicore__ inline void ZeroReduceAcc(const LocalTensor<float>& acc) {
  Duplicate(acc, 0.0f, static_cast<int32_t>(REDUCE_ACC_FLOATS));
  PipeBarrier<PIPE_V>();
}

// acc[j] += src[j + k * 64] for every full 64-lane repeat, then the tail with
// an exact mask so padded/undefined lanes are never read. acc must be zeroed
// once before the first call of a reduction.
__aicore__ inline void AccumulateToReduceAcc(const LocalTensor<float>& acc,
                                             const LocalTensor<float>& src,
                                             uint32_t count) {
  BinaryRepeatParams repeatParams;
  repeatParams.dstBlkStride = 1;
  repeatParams.src0BlkStride = 1;
  repeatParams.src1BlkStride = 1;
  repeatParams.dstRepStride = 0;
  repeatParams.src0RepStride = static_cast<uint8_t>(FP32_PER_BLOCK);
  repeatParams.src1RepStride = 0;

  uint32_t fullRepeats = count / FP32_PER_REPEAT;
  const uint32_t tail = count % FP32_PER_REPEAT;
  uint32_t done = 0;
  while (fullRepeats > 0U) {
    const uint32_t repeats =
        fullRepeats > MAX_REPEAT_TIMES ? MAX_REPEAT_TIMES : fullRepeats;
    Add(acc,
        src[static_cast<int32_t>(done * FP32_PER_REPEAT)],
        acc,
        static_cast<uint64_t>(FP32_PER_REPEAT),
        static_cast<int32_t>(repeats),
        repeatParams);
    done += repeats;
    fullRepeats -= repeats;
  }
  if (tail > 0U) {
    Add(acc,
        src[static_cast<int32_t>(done * FP32_PER_REPEAT)],
        acc,
        static_cast<uint64_t>(tail),
        1,
        repeatParams);
  }
  PipeBarrier<PIPE_V>();
}

// Second reduction stage: sum the 64 partial lanes into acc[0] (scalar view).
__aicore__ inline void ReduceAccToScalar(const LocalTensor<float>& dst,
                                         const LocalTensor<float>& acc) {
  AscendCUtils::SetMask<float>(static_cast<int32_t>(FP32_PER_REPEAT));
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
  WholeReduceSum<float, false>(dst, acc, MASK_PLACEHOLDER, 1, 0, 1, 0);
#elif !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
  WholeReduceSum<float, false>(
      dst, acc, MASK_PLACEHOLDER, 1, 1, 1, DEFAULT_REPEAT_STRIDE);
#endif
  PipeBarrier<PIPE_V>();
}

// Vector -> scalar drain. Batch all GetValue() reads that follow one drain to
// avoid a V->S sync per scalar.
__aicore__ inline void SyncVectorToScalar() {
  event_t eventVS =
      static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
  SetFlag<HardEvent::V_S>(eventVS);
  WaitFlag<HardEvent::V_S>(eventVS);
}

// Single vector -> scalar read (used by the split-d path).
__aicore__ inline float ReadScalar(LocalTensor<float> src, int32_t index) {
  SyncVectorToScalar();
  return src.GetValue(index);
}

__aicore__ inline void SyncScalarToVector() {
  event_t eventSV =
      static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
  SetFlag<HardEvent::S_V>(eventSV);
  WaitFlag<HardEvent::S_V>(eventSV);
}

}  // namespace Fgigr

#endif  // FUSED_GATED_INJECT_GROUP_RMS_NORM_H_
