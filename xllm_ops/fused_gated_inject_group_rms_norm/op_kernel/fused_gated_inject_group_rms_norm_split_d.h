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
 * \file fused_gated_inject_group_rms_norm_split_d.h
 * \brief SPLIT_D mode: one core owns a range of (token, stream) units and
 *        streams the group axis in chunk_size segments twice. Pass 1 rebuilds
 *        combined, emits residual_out and accumulates the FP32 sum of squares;
 *        pass 2 rebuilds combined again (never reads the rounded output) and
 *        emits normed. Correctness oriented fallback when the resident output
 *        row of ROW_FULL does not fit in UB.
 *
 * UB layout (C = chunk_size, S = num_streams):
 *   inResQueue_      TQue<VECIN, 1>  C * sizeof(T)
 *   inOutQueue_      TQue<VECIN, 1>  C * sizeof(T)
 *   inWeightQueue_   TQue<VECIN, 1>  C * sizeof(T)
 *   outQueue_        TQue<VECOUT, 2> 2 * C * sizeof(T)
 *   combinedBuf_     VECCALC          C * 4
 *   scratchBuf_      VECCALC          C * 4
 *   gateQueue_       TQue<VECIN, 1>   32
 *   gateFp32Buf_     VECCALC          32
 *   reduceAccBuf_    VECCALC          64 * 4
 *   reduceScalarBuf_ VECCALC          32
 */
#ifndef FUSED_GATED_INJECT_GROUP_RMS_NORM_SPLIT_D_H_
#define FUSED_GATED_INJECT_GROUP_RMS_NORM_SPLIT_D_H_

#include "fused_gated_inject_group_rms_norm.h"

namespace Fgigr {

template <typename T>
class KernelFusedGatedInjectGroupRmsNormSplitD {
 public:
  __aicore__ inline explicit KernelFusedGatedInjectGroupRmsNormSplitD(
      TPipe* pipe)
      : pipe_(pipe) {}

  __aicore__ inline void Init(GM_ADDR residual,
                              GM_ADDR output,
                              GM_ADDR gate,
                              GM_ADDR weight,
                              GM_ADDR normed,
                              GM_ADDR residualOut,
                              const TilingView& tiling) {
    numTokens_ = tiling.numTokens;
    numStreams_ = static_cast<uint32_t>(tiling.numStreams);
    groupSize_ = static_cast<uint32_t>(tiling.groupSize);
    unitsPerCore_ = tiling.unitsPerCore;
    addGammaOffset_ = tiling.addGammaOffset;
    epsilon_ = tiling.epsilon;
    invGroupSize_ = 1.0f / static_cast<float>(static_cast<int32_t>(groupSize_));

    chunk_ = tiling.chunkSize == 0U ? groupSize_ : tiling.chunkSize;
    chunk_ = static_cast<uint32_t>(MinU64(chunk_, groupSize_));

    residualGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(residual));
    outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
    gateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gate));
    weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weight));
    normedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(normed));
    residualOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(residualOut));

    const uint32_t chunkBytes =
        AlignUp32(static_cast<uint64_t>(chunk_) * sizeof(T));
    const uint32_t chunkFp32Bytes =
        AlignUp32(static_cast<uint64_t>(chunk_) * sizeof(float));
    pipe_->InitBuffer(inResQueue_, 1, chunkBytes);
    pipe_->InitBuffer(inOutQueue_, 1, chunkBytes);
    pipe_->InitBuffer(inWeightQueue_, 1, chunkBytes);
    pipe_->InitBuffer(outQueue_, 2, chunkBytes);
    pipe_->InitBuffer(combinedBuf_, chunkFp32Bytes);
    pipe_->InitBuffer(scratchBuf_, chunkFp32Bytes);
    pipe_->InitBuffer(gateQueue_, 1, SCALAR_BUF_BYTES);
    pipe_->InitBuffer(gateFp32Buf_, SCALAR_BUF_BYTES);
    pipe_->InitBuffer(reduceAccBuf_, REDUCE_ACC_FLOATS * sizeof(float));
    pipe_->InitBuffer(reduceScalarBuf_, SCALAR_BUF_BYTES);

    const uint64_t totalUnits = numTokens_ * static_cast<uint64_t>(numStreams_);
    firstUnit_ = static_cast<uint64_t>(GetBlockIdx()) * unitsPerCore_;
    unitCount_ = 0;
    if (firstUnit_ < totalUnits) {
      unitCount_ = MinU64(unitsPerCore_, totalUnits - firstUnit_);
    }
  }

  __aicore__ inline void Process() {
    if (unitCount_ == 0U || numStreams_ == 0U || groupSize_ == 0U) {
      return;
    }
    for (uint64_t i = 0; i < unitCount_; ++i) {
      ProcessUnit(firstUnit_ + i);
    }
  }

 private:
  __aicore__ inline void ProcessUnit(uint64_t unit) {
    const uint64_t token = unit / static_cast<uint64_t>(numStreams_);
    const uint64_t stream = unit - token * static_cast<uint64_t>(numStreams_);
    const uint64_t resBase = unit * static_cast<uint64_t>(groupSize_);
    const uint64_t outBase = token * static_cast<uint64_t>(groupSize_);
    const uint64_t weightBase = stream * static_cast<uint64_t>(groupSize_);

    // Gate scalar is per (token, stream), i.e. one element per unit.
    LocalTensor<T> gateT = gateQueue_.AllocTensor<T>();
    CopyInPad(gateT, gateGm_, unit, 1);
    gateQueue_.EnQue(gateT);
    LocalTensor<T> gateIn = gateQueue_.DeQue<T>();
    LocalTensor<float> gateFp32 = gateFp32Buf_.Get<float>();
    ToFp32(gateFp32, gateIn, 1);
    gateQueue_.FreeTensor(gateIn);
    const float gateValue = ReadScalar(gateFp32, 0);
    SyncScalarToVector();

    LocalTensor<float> combined = combinedBuf_.Get<float>();
    LocalTensor<float> scratch = scratchBuf_.Get<float>();
    LocalTensor<float> acc = reduceAccBuf_.Get<float>();
    LocalTensor<float> scalar = reduceScalarBuf_.Get<float>();

    // ---- Pass 1: combined -> residual_out + sum(combined^2) ----
    ZeroReduceAcc(acc);
    for (uint64_t off = 0; off < groupSize_; off += chunk_) {
      const uint32_t cur = static_cast<uint32_t>(
          MinU64(static_cast<uint64_t>(chunk_), groupSize_ - off));
      LocalTensor<T> resT = inResQueue_.AllocTensor<T>();
      CopyInPad(resT, residualGm_, resBase + off, cur);
      inResQueue_.EnQue(resT);
      LocalTensor<T> outT = inOutQueue_.AllocTensor<T>();
      CopyInPad(outT, outputGm_, outBase + off, cur);
      inOutQueue_.EnQue(outT);

      LocalTensor<T> res = inResQueue_.DeQue<T>();
      LocalTensor<T> out = inOutQueue_.DeQue<T>();
      CombineFromRaw(combined, scratch, res, out, gateValue, cur);
      inResQueue_.FreeTensor(res);
      inOutQueue_.FreeTensor(out);

      LocalTensor<T> resOut = outQueue_.AllocTensor<T>();
      FromFp32(resOut, combined, cur);
      outQueue_.EnQue(resOut);
      LocalTensor<T> resOutReady = outQueue_.DeQue<T>();
      CopyOutPad(residualOutGm_, resBase + off, resOutReady, cur);
      outQueue_.FreeTensor(resOutReady);

      if constexpr (std::is_same_v<T, float>) {
        // Scale before squaring: the unscaled square can overflow FP32 even
        // though the mean square is representable. mean = sum * G.
        Muls(scratch, combined, invGroupSize_, static_cast<int32_t>(cur));
        PipeBarrier<PIPE_V>();
        Mul(scratch, scratch, scratch, static_cast<int32_t>(cur));
        PipeBarrier<PIPE_V>();
      } else {
        Mul(scratch, combined, combined, static_cast<int32_t>(cur));
        PipeBarrier<PIPE_V>();
      }
      AccumulateToReduceAcc(acc, scratch, cur);
    }
    ReduceAccToScalar(scalar, acc);
    const float sum = ReadScalar(scalar, 0);
    const float mean = std::is_same_v<T, float>
        ? sum * static_cast<float>(static_cast<int32_t>(groupSize_))
        : sum * invGroupSize_;
    const float inv = 1.0f / sqrt(mean + epsilon_);
    SyncScalarToVector();

    // ---- Pass 2: rebuild combined from the raw inputs, then normalize ----
    for (uint64_t off = 0; off < groupSize_; off += chunk_) {
      const uint32_t cur = static_cast<uint32_t>(
          MinU64(static_cast<uint64_t>(chunk_), groupSize_ - off));
      LocalTensor<T> resT = inResQueue_.AllocTensor<T>();
      CopyInPad(resT, residualGm_, resBase + off, cur);
      inResQueue_.EnQue(resT);
      LocalTensor<T> outT = inOutQueue_.AllocTensor<T>();
      CopyInPad(outT, outputGm_, outBase + off, cur);
      inOutQueue_.EnQue(outT);
      LocalTensor<T> weightT = inWeightQueue_.AllocTensor<T>();
      CopyInPad(weightT, weightGm_, weightBase + off, cur);
      inWeightQueue_.EnQue(weightT);

      LocalTensor<T> res = inResQueue_.DeQue<T>();
      LocalTensor<T> out = inOutQueue_.DeQue<T>();
      LocalTensor<T> weightIn = inWeightQueue_.DeQue<T>();
      CombineFromRaw(combined, scratch, res, out, gateValue, cur);
      inResQueue_.FreeTensor(res);
      inOutQueue_.FreeTensor(out);

      // scratch held gate * output for the non-FP32 path and is dead now.
      LocalTensor<float> gamma = scratch;
      LoadGammaFp32(gamma, weightIn, cur, addGammaOffset_);
      inWeightQueue_.FreeTensor(weightIn);

      Muls(combined, combined, inv, static_cast<int32_t>(cur));
      PipeBarrier<PIPE_V>();
      Mul(combined, combined, gamma, static_cast<int32_t>(cur));
      PipeBarrier<PIPE_V>();

      LocalTensor<T> normOut = outQueue_.AllocTensor<T>();
      FromFp32(normOut, combined, cur);
      outQueue_.EnQue(normOut);
      LocalTensor<T> normReady = outQueue_.DeQue<T>();
      CopyOutPad(normedGm_, resBase + off, normReady, cur);
      outQueue_.FreeTensor(normReady);
    }
  }

  TPipe* pipe_ = nullptr;
  TQue<TPosition::VECIN, 1> inResQueue_;
  TQue<TPosition::VECIN, 1> inOutQueue_;
  TQue<TPosition::VECIN, 1> inWeightQueue_;
  TQue<TPosition::VECIN, 1> gateQueue_;
  TQue<TPosition::VECOUT, 2> outQueue_;
  TBuf<TPosition::VECCALC> combinedBuf_;
  TBuf<TPosition::VECCALC> scratchBuf_;
  TBuf<TPosition::VECCALC> gateFp32Buf_;
  TBuf<TPosition::VECCALC> reduceAccBuf_;
  TBuf<TPosition::VECCALC> reduceScalarBuf_;

  GlobalTensor<T> residualGm_;
  GlobalTensor<T> outputGm_;
  GlobalTensor<T> gateGm_;
  GlobalTensor<T> weightGm_;
  GlobalTensor<T> normedGm_;
  GlobalTensor<T> residualOutGm_;

  uint64_t numTokens_ = 0;
  uint32_t numStreams_ = 0;
  uint32_t groupSize_ = 0;
  uint64_t unitsPerCore_ = 0;
  uint32_t chunk_ = 0;
  uint32_t addGammaOffset_ = 0;
  float epsilon_ = 0.0f;
  float invGroupSize_ = 0.0f;
  uint64_t firstUnit_ = 0;
  uint64_t unitCount_ = 0;
};

}  // namespace Fgigr

#endif  // FUSED_GATED_INJECT_GROUP_RMS_NORM_SPLIT_D_H_
