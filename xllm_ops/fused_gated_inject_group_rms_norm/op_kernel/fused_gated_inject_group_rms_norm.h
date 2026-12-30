/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#ifndef XLLM_OPS_FUSED_GATED_INJECT_GROUP_RMS_NORM_H_
#define XLLM_OPS_FUSED_GATED_INJECT_GROUP_RMS_NORM_H_

#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"

namespace xllm_ops {

using namespace AscendC;

constexpr uint32_t kWeightModeStream = 0;
constexpr uint32_t kWeightModePinnedRaw = 1;
constexpr uint32_t kWeightModePinnedFp32 = 2;
constexpr int64_t kGateChunkSize = 512;
constexpr int32_t kFp32PerRepeat = 64;

__aicore__ inline int32_t FindPowerTwo(int32_t n) {
  n |= n >> 1;
  n |= n >> 2;
  n |= n >> 4;
  n |= n >> 8;
  n |= n >> 16;
  return (n + 1) >> 1;
}

template <typename T>
__aicore__ inline void CopyInVec(const LocalTensor<T>& dst,
                                 const GlobalTensor<T>& src,
                                 int64_t count,
                                 bool aligned32B) {
  if (likely(aligned32B)) {
    DataCopy(dst, src, static_cast<uint32_t>(count));
  } else {
    DataCopyExtParams copyParams{
        1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0, 0,
        0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
    DataCopyPad(dst, src, copyParams, padParams);
  }
}

template <typename T>
__aicore__ inline void CopyOutVec(const GlobalTensor<T>& dst,
                                  const LocalTensor<T>& src,
                                  int64_t count,
                                  bool aligned32B) {
  if (likely(aligned32B)) {
    DataCopy(dst, src, static_cast<uint32_t>(count));
  } else {
    DataCopyExtParams copyParams{
        1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0, 0,
        0};
    DataCopyPad(dst, src, copyParams);
  }
}

template <typename T>
__aicore__ inline void CastToFp32(const LocalTensor<float>& dst,
                                  const LocalTensor<T>& src,
                                  int32_t count) {
  if constexpr (std::is_same<T, float>::value) {
    DataCopy(dst, src, static_cast<uint32_t>((count + 7) & ~7));
  } else {
    Cast(dst, src, RoundMode::CAST_NONE, count);
  }
}

template <typename T>
__aicore__ inline void CastFromFp32(const LocalTensor<T>& dst,
                                    const LocalTensor<float>& src,
                                    int32_t count) {
  if constexpr (std::is_same<T, float>::value) {
    DataCopy(dst, src, static_cast<uint32_t>((count + 7) & ~7));
  } else if constexpr (std::is_same<T, bfloat16_t>::value) {
    Cast(dst, src, RoundMode::CAST_RINT, count);
  } else {
    Cast(dst, src, RoundMode::CAST_NONE, count);
  }
}

// Exact tree reduction of src[0..count-1] into dst[0] (FP32).
// Never reads past index count - 1, so unaligned tail padding never leaks in.
__aicore__ inline void ReduceSumTree(const LocalTensor<float>& dst,
                                     const LocalTensor<float>& src,
                                     int32_t count) {
  if (unlikely(count == 1)) {
    // Copy 1 float via 1-element WholeReduceSum to stay purely on PIPE_V.
    WholeReduceSum<float>(dst, src, 1, 1, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    return;
  }
  if (likely(count > kFp32PerRepeat)) {
    int32_t body = FindPowerTwo(count);
    int32_t tail = count - body;
    if (tail > 0) {
      Add(src, src, src[body], tail);
      PipeBarrier<PIPE_V>();
    }
    while (body > kFp32PerRepeat) {
      body >>= 1;
      Add(src, src, src[body], body);
      PipeBarrier<PIPE_V>();
    }
    WholeReduceSum<float>(dst, src, kFp32PerRepeat, 1, 1, 1, 8);
  } else {
    WholeReduceSum<float>(dst, src, count, 1, 1, 1, 8);
  }
  PipeBarrier<PIPE_V>();
}

// Fast hardware BlockReduceSum -> WholeReduceSum reduction of src[0..count-1]
// into work[576] (FP32). work must have >= 640 floats (2560 B).
// Uses disjoint dst/src buffers at every stage and never reads past count - 1.
__aicore__ inline void ReduceSumFast(const LocalTensor<float>& work,
                                     const LocalTensor<float>& src,
                                     int32_t count) {
  int32_t n = count;
  while (unlikely(n > 4096)) {
    int32_t tail = n - 4096;
    if (tail > 4096) {
      tail = 4096;
    }
    Add(src, src, src[n - tail], tail);
    PipeBarrier<PIPE_V>();
    n -= tail;
  }
  if (likely(n >= 128)) {
    const int32_t fullRep = n / kFp32PerRepeat;  // in [2, 64]
    const int32_t body = fullRep * kFp32PerRepeat;
    const int32_t rem = n - body;
    if (unlikely(rem > 0)) {
      Add(src, src, src[body], rem);
      PipeBarrier<PIPE_V>();
    }
    // Stage 1: reduce 64*fullRep -> 8*fullRep (in [16, 512]) into work[0..511].
    BlockReduceSum<float>(work, src, fullRep, kFp32PerRepeat, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    const int32_t m = fullRep * 8;
    if (likely(m > kFp32PerRepeat)) {
      const int32_t rep2 = m / kFp32PerRepeat;  // in [1, 8]
      const int32_t body2 = rep2 * kFp32PerRepeat;
      const int32_t rem2 = m - body2;
      if (unlikely(rem2 > 0)) {
        Add(work, work, work[body2], rem2);
        PipeBarrier<PIPE_V>();
      }
      if (rep2 == 1) {
        WholeReduceSum<float>(work[576], work, kFp32PerRepeat, 1, 1, 1, 8);
      } else {
        // Stage 2: reduce 64*rep2 -> 8*rep2 (in [16, 64]) into work[512..575].
        BlockReduceSum<float>(work[512], work, rep2, kFp32PerRepeat, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(work[576], work[512], rep2 * 8, 1, 1, 1, 8);
      }
    } else {
      WholeReduceSum<float>(work[576], work, m, 1, 1, 1, 8);
    }
  } else if (n > kFp32PerRepeat) {
    Add(src, src, src[kFp32PerRepeat], n - kFp32PerRepeat);
    PipeBarrier<PIPE_V>();
    WholeReduceSum<float>(work[576], src, kFp32PerRepeat, 1, 1, 1, 8);
  } else {
    WholeReduceSum<float>(work[576], src, n, 1, 1, 1, 8);
  }
  PipeBarrier<PIPE_V>();
}

template <typename T, int32_t BUFFER_NUM>
class KernelFusedGatedInjectGroupRmsNormSinglePass {
 public:
  __aicore__ inline explicit KernelFusedGatedInjectGroupRmsNormSinglePass(
      TPipe* pipe)
      : pipe_(pipe) {}

  __aicore__ inline void Init(GM_ADDR residual,
                              GM_ADDR output,
                              GM_ADDR gate,
                              GM_ADDR weight,
                              GM_ADDR normed,
                              GM_ADDR residualOut,
                              int64_t numTokens,
                              int64_t numStreams,
                              int64_t groupSize,
                              int64_t alignedGroupSize,
                              int64_t totalGroups,
                              int64_t baseGroupsPerCore,
                              int64_t extraGroups,
                              uint32_t usedCores,
                              uint32_t weightMode,
                              uint32_t addGammaOffset,
                              uint32_t alignedRow,
                              float epsilon,
                              float invGroupSize) {
    numStreams_ = numStreams;
    groupSize_ = groupSize;
    alignedGroupSize_ = alignedGroupSize;
    weightMode_ = weightMode;
    addGammaOffset_ = addGammaOffset;
    epsilon_ = epsilon;
    invGroupSize_ = invGroupSize;

    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= static_cast<int64_t>(usedCores)) {
      gStart_ = 0;
      gEnd_ = 0;
      return;
    }

    if (blockIdx < extraGroups) {
      gStart_ = blockIdx * (baseGroupsPerCore + 1);
      gEnd_ = gStart_ + baseGroupsPerCore + 1;
    } else {
      gStart_ = extraGroups * (baseGroupsPerCore + 1) +
                (blockIdx - extraGroups) * baseGroupsPerCore;
      gEnd_ = gStart_ + baseGroupsPerCore;
    }

    const int64_t width = numStreams * groupSize;
    residualGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(residual),
                                static_cast<uint64_t>(numTokens * width));
    outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output),
                              static_cast<uint64_t>(numTokens * groupSize));
    gateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gate),
                            static_cast<uint64_t>(totalGroups));
    weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weight),
                              static_cast<uint64_t>(width));
    normedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(normed),
                              static_cast<uint64_t>(numTokens * width));
    residualOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(residualOut),
                                   static_cast<uint64_t>(numTokens * width));

    const bool rowAligned = (alignedRow != 0U);
    resAligned_ =
        rowAligned && ((reinterpret_cast<uintptr_t>(residual) & 31ULL) == 0ULL);
    outAligned_ =
        rowAligned && ((reinterpret_cast<uintptr_t>(output) & 31ULL) == 0ULL);
    weightAligned_ =
        rowAligned && ((reinterpret_cast<uintptr_t>(weight) & 31ULL) == 0ULL);
    normedAligned_ =
        rowAligned && ((reinterpret_cast<uintptr_t>(normed) & 31ULL) == 0ULL);
    resOutAligned_ =
        rowAligned &&
        ((reinterpret_cast<uintptr_t>(residualOut) & 31ULL) == 0ULL);

    const uint32_t tRowBytes =
        static_cast<uint32_t>(alignedGroupSize * static_cast<int64_t>(sizeof(T)));
    const uint32_t fp32RowBytes =
        static_cast<uint32_t>(alignedGroupSize * static_cast<int64_t>(sizeof(float)));

    pipe_->InitBuffer(resInQue_, BUFFER_NUM, tRowBytes);
    pipe_->InitBuffer(outInQue_, 1, tRowBytes);
    pipe_->InitBuffer(resOutQue_, BUFFER_NUM, tRowBytes);
    pipe_->InitBuffer(normOutQue_, BUFFER_NUM, tRowBytes);

    pipe_->InitBuffer(outFp32Buf_, fp32RowBytes);
    pipe_->InitBuffer(rFp32Buf_, fp32RowBytes);
    pipe_->InitBuffer(sqFp32Buf_, fp32RowBytes);

    pipe_->InitBuffer(gateRawBuf_,
                      static_cast<uint32_t>(kGateChunkSize * sizeof(T)));
    pipe_->InitBuffer(gateFp32Buf_,
                      static_cast<uint32_t>(kGateChunkSize * sizeof(float)));
    pipe_->InitBuffer(reduceWorkBuf_, 2560U);  // [0..511]=s1, [512..575]=s2, [576]=scalar

    if (weightMode_ == kWeightModePinnedFp32) {
      pipe_->InitBuffer(weightPinnedBuf_,
                        static_cast<uint32_t>(numStreams * fp32RowBytes));
    } else if (weightMode_ == kWeightModePinnedRaw) {
      pipe_->InitBuffer(weightPinnedBuf_,
                        static_cast<uint32_t>(numStreams * tRowBytes));
    } else {
      pipe_->InitBuffer(weightInQue_, 1, tRowBytes);
    }

    evVMte2_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE2>());
    evMte2V_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());
    evVS_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_S>());
  }

  __aicore__ inline void Process() {
    if (gStart_ >= gEnd_) {
      return;
    }

    LocalTensor<float> outFp32 = outFp32Buf_.Get<float>();
    LocalTensor<float> rFp32 = rFp32Buf_.Get<float>();
    LocalTensor<float> sqFp32 = sqFp32Buf_.Get<float>();
    LocalTensor<T> gateRaw = gateRawBuf_.Get<T>();
    LocalTensor<float> gateFp32 = gateFp32Buf_.Get<float>();
    LocalTensor<float> reduceWork = reduceWorkBuf_.Get<float>();
    LocalTensor<float> scalarTmp = reduceWork[576];

    // Fast single-group path (T*S <= 48, e.g. all Decode T=1..12):
    // Issue ALL 4 MTE2 loads (residual, output, weight, gate) in ONE burst!
    if (gStart_ + 1 == gEnd_ && weightMode_ == kWeightModeStream) {
      const int64_t g = gStart_;
      const int64_t t = g / numStreams_;
      const int64_t s = g - t * numStreams_;
      const int32_t count = static_cast<int32_t>(groupSize_);

      LocalTensor<T> resRaw = resInQue_.template AllocTensor<T>();
      LocalTensor<T> wRaw = weightInQue_.template AllocTensor<T>();
      LocalTensor<T> outRaw = sqFp32.template ReinterpretCast<T>();

      CopyInVec(resRaw, residualGm_[g * groupSize_], groupSize_, resAligned_);
      CopyInVec(wRaw, weightGm_[s * groupSize_], groupSize_, weightAligned_);
      if constexpr (std::is_same<T, float>::value) {
        CopyInVec(outFp32, outputGm_[t * groupSize_], groupSize_, outAligned_);
      } else {
        CopyInVec(outRaw, outputGm_[t * groupSize_], groupSize_, outAligned_);
      }
      CopyInVec(gateRaw, gateGm_[g], 1, false);
      resInQue_.EnQue(resRaw);
      weightInQue_.EnQue(wRaw);
      SetFlag<HardEvent::MTE2_V>(evMte2V_);
      WaitFlag<HardEvent::MTE2_V>(evMte2V_);
      resRaw = resInQue_.template DeQue<T>();
      wRaw = weightInQue_.template DeQue<T>();

      CastToFp32(gateFp32, gateRaw, 1);
      if constexpr (!std::is_same<T, float>::value) {
        Cast(outFp32, outRaw, RoundMode::CAST_NONE, count);
      }
      CastToFp32(rFp32, resRaw, count);
      SetFlag<HardEvent::V_S>(evVS_);
      WaitFlag<HardEvent::V_S>(evVS_);
      const float gateVal = gateFp32.GetValue(0);
      PipeBarrier<PIPE_V>();

      Axpy(rFp32, outFp32, gateVal, count);
      PipeBarrier<PIPE_V>();

      LocalTensor<T> resOutLocal = resOutQue_.template AllocTensor<T>();
      CastFromFp32(resOutLocal, rFp32, count);
      resOutQue_.EnQue(resOutLocal);
      resOutLocal = resOutQue_.template DeQue<T>();
      CopyOutVec(residualOutGm_[g * groupSize_], resOutLocal, groupSize_, resOutAligned_);

      Mul(sqFp32, rFp32, rFp32, count);
      PipeBarrier<PIPE_V>();
      ReduceSumFast(reduceWork, sqFp32, count);

      Muls(scalarTmp, scalarTmp, invGroupSize_, 1);
      PipeBarrier<PIPE_V>();
      Adds(scalarTmp, scalarTmp, epsilon_, 1);
      PipeBarrier<PIPE_V>();
      Sqrt(scalarTmp, scalarTmp, 1);
      SetFlag<HardEvent::V_S>(evVS_);
      WaitFlag<HardEvent::V_S>(evVS_);
      const float invRms = 1.0f / scalarTmp.GetValue(0);

      CastToFp32(sqFp32, wRaw, count);
      Muls(rFp32, rFp32, invRms, count);
      PipeBarrier<PIPE_V>();
      if (addGammaOffset_ != 0U) {
        Adds(sqFp32, sqFp32, 1.0f, count);
        PipeBarrier<PIPE_V>();
      }
      Mul(rFp32, rFp32, sqFp32, count);
      PipeBarrier<PIPE_V>();

      LocalTensor<T> normOutLocal = normOutQue_.template AllocTensor<T>();
      CastFromFp32(normOutLocal, rFp32, count);
      normOutQue_.EnQue(normOutLocal);
      normOutLocal = normOutQue_.template DeQue<T>();
      CopyOutVec(normedGm_[g * groupSize_], normOutLocal, groupSize_, normedAligned_);

      resInQue_.FreeTensor(resRaw);
      weightInQue_.FreeTensor(wRaw);
      resOutQue_.FreeTensor(resOutLocal);
      normOutQue_.FreeTensor(normOutLocal);
      pipe_->ReleaseEventID<HardEvent::V_MTE2>(evVMte2_);
      pipe_->ReleaseEventID<HardEvent::MTE2_V>(evMte2V_);
      pipe_->ReleaseEventID<HardEvent::V_S>(evVS_);
      return;
    }

    // 1-burst weight prologue: issue all S weight loads back-to-back with a single MTE2_V sync.
    if (weightMode_ == kWeightModePinnedFp32) {
      LocalTensor<float> weightFp32All = weightPinnedBuf_.Get<float>();
      if constexpr (std::is_same<T, float>::value) {
        if (weightAligned_ && alignedGroupSize_ == groupSize_) {
          CopyInVec(weightFp32All, weightGm_[0], numStreams_ * groupSize_, true);
        } else {
          for (int64_t s = 0; s < numStreams_; ++s) {
            CopyInVec(weightFp32All[s * alignedGroupSize_],
                      weightGm_[s * groupSize_], groupSize_, weightAligned_);
          }
        }
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
      } else {
        LocalTensor<T> weightRawAll = weightPinnedBuf_.Get<T>();
        if (weightAligned_ && alignedGroupSize_ == groupSize_) {
          CopyInVec(weightRawAll, weightGm_[0], numStreams_ * groupSize_, true);
        } else {
          for (int64_t s = 0; s < numStreams_; ++s) {
            CopyInVec(weightRawAll[s * alignedGroupSize_],
                      weightGm_[s * groupSize_], groupSize_, weightAligned_);
          }
        }
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
        // Cast s = numStreams-1 down to 1 in-place (dst [2*s, 2*s+2) is strictly disjoint from src [s, s+1)).
        for (int64_t s = numStreams_ - 1; s >= 1; --s) {
          Cast(weightFp32All[s * alignedGroupSize_],
               weightRawAll[s * alignedGroupSize_], RoundMode::CAST_NONE,
               static_cast<int32_t>(groupSize_));
          PipeBarrier<PIPE_V>();
        }
        // Cast s = 0 through sqFp32 (disjoint from weightPinnedBuf_) then move into slot 0.
        Cast(sqFp32, weightRawAll[0], RoundMode::CAST_NONE,
             static_cast<int32_t>(groupSize_));
        PipeBarrier<PIPE_V>();
        DataCopy(weightFp32All[0], sqFp32,
                 static_cast<uint32_t>(alignedGroupSize_));
        PipeBarrier<PIPE_V>();
      }
      if (addGammaOffset_ != 0U) {
        Adds(weightFp32All, weightFp32All, 1.0f,
             static_cast<int32_t>(numStreams_ * alignedGroupSize_));
        PipeBarrier<PIPE_V>();
      }
    } else if (weightMode_ == kWeightModePinnedRaw) {
      LocalTensor<T> weightRawAll = weightPinnedBuf_.Get<T>();
      if (weightAligned_ && alignedGroupSize_ == groupSize_) {
        CopyInVec(weightRawAll, weightGm_[0], numStreams_ * groupSize_, true);
      } else {
        for (int64_t s = 0; s < numStreams_; ++s) {
          CopyInVec(weightRawAll[s * alignedGroupSize_],
                    weightGm_[s * groupSize_], groupSize_, weightAligned_);
        }
      }
      SetFlag<HardEvent::MTE2_V>(evMte2V_);
      WaitFlag<HardEvent::MTE2_V>(evMte2V_);
    }

    int64_t cachedT = -1;
    int64_t gateChunkStart = -1;
    int64_t gateChunkEnd = -1;
    const int64_t firstT = gStart_ / numStreams_;
    const int64_t lastT = (gEnd_ - 1) / numStreams_;

    // Prefetch first output row and first residual row concurrently before loop!
    {
      LocalTensor<T> firstOut = outInQue_.template AllocTensor<T>();
      CopyInVec(firstOut, outputGm_[firstT * groupSize_], groupSize_,
                outAligned_);
      outInQue_.EnQue(firstOut);

      LocalTensor<T> firstRes = resInQue_.template AllocTensor<T>();
      CopyInVec(firstRes, residualGm_[gStart_ * groupSize_], groupSize_,
                resAligned_);
      resInQue_.EnQue(firstRes);
    }

    const int32_t count = static_cast<int32_t>(groupSize_);

    for (int64_t g = gStart_; g < gEnd_; ++g) {
      // Refill gate chunk once every 512 groups (typically once per core total).
      if (unlikely(g >= gateChunkEnd)) {
        gateChunkStart = g;
        gateChunkEnd = g + kGateChunkSize;
        if (gateChunkEnd > gEnd_) {
          gateChunkEnd = gEnd_;
        }
        const int64_t chunkLen = gateChunkEnd - gateChunkStart;
        SetFlag<HardEvent::V_MTE2>(evVMte2_);
        WaitFlag<HardEvent::V_MTE2>(evVMte2_);
        CopyInVec(gateRaw, gateGm_[gateChunkStart], chunkLen, false);
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
        CastToFp32(gateFp32, gateRaw, static_cast<int32_t>(chunkLen));
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
      }

      const int64_t t = g / numStreams_;
      const int64_t s = g - t * numStreams_;
      const float gateVal = gateFp32.GetValue(g - gateChunkStart);

      // Consume prefetched output[t, :] with ZERO V_MTE2/MTE2_V stall and immediately prefetch output[t+1, :]!
      if (t != cachedT) {
        LocalTensor<T> outLocal = outInQue_.template DeQue<T>();
        CastToFp32(outFp32, outLocal, count);
        outInQue_.FreeTensor(outLocal);
        if (likely(t + 1 <= lastT)) {
          LocalTensor<T> nextOut = outInQue_.template AllocTensor<T>();
          CopyInVec(nextOut, outputGm_[(t + 1) * groupSize_], groupSize_,
                    outAligned_);
          outInQue_.EnQue(nextOut);
        }
        cachedT = t;
      }

      // If streaming weights, enqueue weight[s, :] now so MTE2 overlaps with Vector.
      if (weightMode_ == kWeightModeStream) {
        LocalTensor<T> wIn = weightInQue_.template AllocTensor<T>();
        CopyInVec(wIn, weightGm_[s * groupSize_], groupSize_, weightAligned_);
        weightInQue_.EnQue(wIn);
      }

      // Consume prefetched residual[t, s, :] and immediately prefetch g + 1.
      LocalTensor<T> resLocal = resInQue_.template DeQue<T>();
      CastToFp32(rFp32, resLocal, count);
      resInQue_.FreeTensor(resLocal);

      if (likely(g + 1 < gEnd_)) {
        LocalTensor<T> nextRes = resInQue_.template AllocTensor<T>();
        CopyInVec(nextRes, residualGm_[(g + 1) * groupSize_], groupSize_,
                  resAligned_);
        resInQue_.EnQue(nextRes);
      }

      PipeBarrier<PIPE_V>();

      // Fused gated residual injection in FP32: r = residual + gate * output.
      Axpy(rFp32, outFp32, gateVal, count);
      PipeBarrier<PIPE_V>();

      // Emit residual_out asynchronously via MTE3 while Vector runs RMSNorm.
      LocalTensor<T> resOutLocal = resOutQue_.template AllocTensor<T>();
      CastFromFp32(resOutLocal, rFp32, count);
      resOutQue_.EnQue(resOutLocal);
      resOutLocal = resOutQue_.template DeQue<T>();
      CopyOutVec(residualOutGm_[g * groupSize_], resOutLocal, groupSize_,
                 resOutAligned_);
      resOutQue_.FreeTensor(resOutLocal);

      // Compute RMS statistics in FP32 via fast 2-stage BlockReduceSum + WholeReduceSum.
      Mul(sqFp32, rFp32, rFp32, count);
      PipeBarrier<PIPE_V>();
      ReduceSumFast(reduceWork, sqFp32, count);

      Muls(scalarTmp, scalarTmp, invGroupSize_, 1);
      PipeBarrier<PIPE_V>();
      Adds(scalarTmp, scalarTmp, epsilon_, 1);
      PipeBarrier<PIPE_V>();
      Sqrt(scalarTmp, scalarTmp, 1);

      SetFlag<HardEvent::V_S>(evVS_);
      WaitFlag<HardEvent::V_S>(evVS_);
      const float invRms = 1.0f / scalarTmp.GetValue(0);

      Muls(rFp32, rFp32, invRms, count);
      PipeBarrier<PIPE_V>();

      // Apply per-stream weight (additive gamma offset if enabled).
      if (weightMode_ == kWeightModePinnedFp32) {
        LocalTensor<float> weightFp32All = weightPinnedBuf_.Get<float>();
        Mul(rFp32, rFp32, weightFp32All[s * alignedGroupSize_], count);
      } else if (weightMode_ == kWeightModePinnedRaw) {
        LocalTensor<T> weightRawAll = weightPinnedBuf_.Get<T>();
        CastToFp32(sqFp32, weightRawAll[s * alignedGroupSize_], count);
        PipeBarrier<PIPE_V>();
        if (addGammaOffset_ != 0U) {
          Adds(sqFp32, sqFp32, 1.0f, count);
          PipeBarrier<PIPE_V>();
        }
        Mul(rFp32, rFp32, sqFp32, count);
      } else {
        LocalTensor<T> wLocal = weightInQue_.template DeQue<T>();
        CastToFp32(sqFp32, wLocal, count);
        weightInQue_.FreeTensor(wLocal);
        PipeBarrier<PIPE_V>();
        if (addGammaOffset_ != 0U) {
          Adds(sqFp32, sqFp32, 1.0f, count);
          PipeBarrier<PIPE_V>();
        }
        Mul(rFp32, rFp32, sqFp32, count);
      }
      PipeBarrier<PIPE_V>();

      // Emit normed output via MTE3.
      LocalTensor<T> normOutLocal = normOutQue_.template AllocTensor<T>();
      CastFromFp32(normOutLocal, rFp32, count);
      normOutQue_.EnQue(normOutLocal);
      normOutLocal = normOutQue_.template DeQue<T>();
      CopyOutVec(normedGm_[g * groupSize_], normOutLocal, groupSize_,
                 normedAligned_);
      normOutQue_.FreeTensor(normOutLocal);
    }

    pipe_->ReleaseEventID<HardEvent::V_MTE2>(evVMte2_);
    pipe_->ReleaseEventID<HardEvent::MTE2_V>(evMte2V_);
    pipe_->ReleaseEventID<HardEvent::V_S>(evVS_);
  }

 private:
  TPipe* pipe_;
  GlobalTensor<T> residualGm_;
  GlobalTensor<T> outputGm_;
  GlobalTensor<T> gateGm_;
  GlobalTensor<T> weightGm_;
  GlobalTensor<T> normedGm_;
  GlobalTensor<T> residualOutGm_;

  TQue<QuePosition::VECIN, BUFFER_NUM> resInQue_;
  TQue<QuePosition::VECIN, 1> outInQue_;
  TQue<QuePosition::VECIN, 1> weightInQue_;
  TQue<QuePosition::VECOUT, BUFFER_NUM> resOutQue_;
  TQue<QuePosition::VECOUT, BUFFER_NUM> normOutQue_;

  TBuf<TPosition::VECCALC> outFp32Buf_;
  TBuf<TPosition::VECCALC> rFp32Buf_;
  TBuf<TPosition::VECCALC> sqFp32Buf_;
  TBuf<TPosition::VECCALC> weightPinnedBuf_;
  TBuf<TPosition::VECCALC> gateRawBuf_;
  TBuf<TPosition::VECCALC> gateFp32Buf_;
  TBuf<TPosition::VECCALC> reduceWorkBuf_;

  int64_t numStreams_{0};
  int64_t groupSize_{0};
  int64_t alignedGroupSize_{0};
  int64_t gStart_{0};
  int64_t gEnd_{0};
  uint32_t weightMode_{0};
  uint32_t addGammaOffset_{1};
  float epsilon_{1e-6f};
  float invGroupSize_{0.0f};
  bool resAligned_{false};
  bool outAligned_{false};
  bool weightAligned_{false};
  bool normedAligned_{false};
  bool resOutAligned_{false};

  event_t evVMte2_{EVENT_ID0};
  event_t evMte2V_{EVENT_ID0};
  event_t evVS_{EVENT_ID0};
};

// Two-pass Split-D kernel for arbitrarily large groupSize (> single-pass UB).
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
                              int64_t numTokens,
                              int64_t numStreams,
                              int64_t groupSize,
                              int64_t totalGroups,
                              int64_t baseGroupsPerCore,
                              int64_t extraGroups,
                              int64_t ubCols,
                              uint32_t usedCores,
                              uint32_t addGammaOffset,
                              float epsilon,
                              float invGroupSize) {
    numStreams_ = numStreams;
    groupSize_ = groupSize;
    ubCols_ = ubCols;
    addGammaOffset_ = addGammaOffset;
    epsilon_ = epsilon;
    invGroupSize_ = invGroupSize;

    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= static_cast<int64_t>(usedCores)) {
      gStart_ = 0;
      gEnd_ = 0;
      return;
    }
    if (blockIdx < extraGroups) {
      gStart_ = blockIdx * (baseGroupsPerCore + 1);
      gEnd_ = gStart_ + baseGroupsPerCore + 1;
    } else {
      gStart_ = extraGroups * (baseGroupsPerCore + 1) +
                (blockIdx - extraGroups) * baseGroupsPerCore;
      gEnd_ = gStart_ + baseGroupsPerCore;
    }

    const int64_t width = numStreams * groupSize;
    residualGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(residual),
                                static_cast<uint64_t>(numTokens * width));
    outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output),
                              static_cast<uint64_t>(numTokens * groupSize));
    gateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gate),
                            static_cast<uint64_t>(totalGroups));
    weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weight),
                              static_cast<uint64_t>(width));
    normedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(normed),
                              static_cast<uint64_t>(numTokens * width));
    residualOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(residualOut),
                                   static_cast<uint64_t>(numTokens * width));

    const uint32_t tTileBytes =
        static_cast<uint32_t>(ubCols_ * static_cast<int64_t>(sizeof(T)));
    const uint32_t fp32TileBytes =
        static_cast<uint32_t>(ubCols_ * static_cast<int64_t>(sizeof(float)));

    pipe_->InitBuffer(inAQue_, 1, tTileBytes);
    pipe_->InitBuffer(inBQue_, 1, tTileBytes);
    pipe_->InitBuffer(outQue_, 1, tTileBytes);
    pipe_->InitBuffer(outFp32Buf_, fp32TileBytes);
    pipe_->InitBuffer(rFp32Buf_, fp32TileBytes);
    pipe_->InitBuffer(sqFp32Buf_, fp32TileBytes);
    pipe_->InitBuffer(gateRawBuf_,
                      static_cast<uint32_t>(kGateChunkSize * sizeof(T)));
    pipe_->InitBuffer(gateFp32Buf_,
                      static_cast<uint32_t>(kGateChunkSize * sizeof(float)));
    pipe_->InitBuffer(scalarBuf_, 64U);
    pipe_->InitBuffer(oneBuf_, 32U);

    evVMte2_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE2>());
    evMte2V_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());
    evVS_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_S>());
  }

  __aicore__ inline void Process() {
    if (gStart_ >= gEnd_) {
      return;
    }

    LocalTensor<float> outFp32 = outFp32Buf_.Get<float>();
    LocalTensor<float> rFp32 = rFp32Buf_.Get<float>();
    LocalTensor<float> sqFp32 = sqFp32Buf_.Get<float>();
    LocalTensor<T> gateRaw = gateRawBuf_.Get<T>();
    LocalTensor<float> gateFp32 = gateFp32Buf_.Get<float>();
    LocalTensor<float> scalarTmp = scalarBuf_.Get<float>();
    LocalTensor<float> oneVec = oneBuf_.Get<float>();

    Duplicate(oneVec, 1.0f, 8);
    PipeBarrier<PIPE_V>();

    int64_t gateChunkStart = -1;
    int64_t gateChunkEnd = -1;

    for (int64_t g = gStart_; g < gEnd_; ++g) {
      if (unlikely(g >= gateChunkEnd)) {
        gateChunkStart = g;
        gateChunkEnd = g + kGateChunkSize;
        if (gateChunkEnd > gEnd_) {
          gateChunkEnd = gEnd_;
        }
        const int64_t chunkLen = gateChunkEnd - gateChunkStart;
        SetFlag<HardEvent::V_MTE2>(evVMte2_);
        WaitFlag<HardEvent::V_MTE2>(evVMte2_);
        CopyInVec(gateRaw, gateGm_[gateChunkStart], chunkLen, false);
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
        CastToFp32(gateFp32, gateRaw, static_cast<int32_t>(chunkLen));
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
      }

      const int64_t t = g / numStreams_;
      const int64_t s = g - t * numStreams_;
      const float gateVal = gateFp32.GetValue(g - gateChunkStart);

      // Pass 1: emit residual_out and accumulate sum(r^2) in FP32.
      float totalSqSum = 0.0f;
      for (int64_t col = 0; col < groupSize_; col += ubCols_) {
        const int64_t cur =
            (col + ubCols_ <= groupSize_) ? ubCols_ : (groupSize_ - col);
        const int32_t curI32 = static_cast<int32_t>(cur);

        LocalTensor<T> resIn = inAQue_.template AllocTensor<T>();
        CopyInVec(resIn, residualGm_[g * groupSize_ + col], cur, false);
        inAQue_.EnQue(resIn);

        LocalTensor<T> outIn = inBQue_.template AllocTensor<T>();
        CopyInVec(outIn, outputGm_[t * groupSize_ + col], cur, false);
        inBQue_.EnQue(outIn);

        resIn = inAQue_.template DeQue<T>();
        CastToFp32(rFp32, resIn, curI32);
        inAQue_.FreeTensor(resIn);

        outIn = inBQue_.template DeQue<T>();
        CastToFp32(outFp32, outIn, curI32);
        inBQue_.FreeTensor(outIn);

        PipeBarrier<PIPE_V>();
        Axpy(rFp32, outFp32, gateVal, curI32);
        PipeBarrier<PIPE_V>();

        LocalTensor<T> resOut = outQue_.template AllocTensor<T>();
        CastFromFp32(resOut, rFp32, curI32);
        outQue_.EnQue(resOut);
        resOut = outQue_.template DeQue<T>();
        CopyOutVec(residualOutGm_[g * groupSize_ + col], resOut, cur, false);
        outQue_.FreeTensor(resOut);

        Mul(sqFp32, rFp32, rFp32, curI32);
        PipeBarrier<PIPE_V>();
        ReduceSumTree(scalarTmp, sqFp32, curI32);
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
        totalSqSum += scalarTmp.GetValue(0);
        SetFlag<HardEvent::S_V>(evSV_);
        WaitFlag<HardEvent::S_V>(evSV_);
      }

      Duplicate(scalarTmp, totalSqSum * invGroupSize_ + epsilon_, 1);
      PipeBarrier<PIPE_V>();
      Sqrt(scalarTmp, scalarTmp, 1);
      PipeBarrier<PIPE_V>();
      Div(scalarTmp[8], oneVec, scalarTmp, 1);
      SetFlag<HardEvent::V_S>(evVS_);
      WaitFlag<HardEvent::V_S>(evVS_);
      const float invRms = scalarTmp.GetValue(8);

      // Pass 2: recompute FP32 r and emit normed (exact match to SinglePass).
      for (int64_t col = 0; col < groupSize_; col += ubCols_) {
        const int64_t cur =
            (col + ubCols_ <= groupSize_) ? ubCols_ : (groupSize_ - col);
        const int32_t curI32 = static_cast<int32_t>(cur);

        LocalTensor<T> resIn = inAQue_.template AllocTensor<T>();
        CopyInVec(resIn, residualGm_[g * groupSize_ + col], cur, false);
        inAQue_.EnQue(resIn);

        LocalTensor<T> outIn = inBQue_.template AllocTensor<T>();
        CopyInVec(outIn, outputGm_[t * groupSize_ + col], cur, false);
        inBQue_.EnQue(outIn);

        resIn = inAQue_.template DeQue<T>();
        CastToFp32(rFp32, resIn, curI32);
        inAQue_.FreeTensor(resIn);

        outIn = inBQue_.template DeQue<T>();
        CastToFp32(outFp32, outIn, curI32);
        inBQue_.FreeTensor(outIn);

        LocalTensor<T> wIn = inAQue_.template AllocTensor<T>();
        CopyInVec(wIn, weightGm_[s * groupSize_ + col], cur, false);
        inAQue_.EnQue(wIn);

        PipeBarrier<PIPE_V>();
        Axpy(rFp32, outFp32, gateVal, curI32);
        PipeBarrier<PIPE_V>();
        Muls(rFp32, rFp32, invRms, curI32);
        PipeBarrier<PIPE_V>();

        wIn = inAQue_.template DeQue<T>();
        CastToFp32(sqFp32, wIn, curI32);
        inAQue_.FreeTensor(wIn);
        PipeBarrier<PIPE_V>();
        if (addGammaOffset_ != 0U) {
          Adds(sqFp32, sqFp32, 1.0f, curI32);
          PipeBarrier<PIPE_V>();
        }
        Mul(rFp32, rFp32, sqFp32, curI32);
        PipeBarrier<PIPE_V>();

        LocalTensor<T> normOut = outQue_.template AllocTensor<T>();
        CastFromFp32(normOut, rFp32, curI32);
        outQue_.EnQue(normOut);
        normOut = outQue_.template DeQue<T>();
        CopyOutVec(normedGm_[g * groupSize_ + col], normOut, cur, false);
        outQue_.FreeTensor(normOut);
      }
    }

    pipe_->ReleaseEventID<HardEvent::V_MTE2>(evVMte2_);
    pipe_->ReleaseEventID<HardEvent::MTE2_V>(evMte2V_);
    pipe_->ReleaseEventID<HardEvent::V_S>(evVS_);
    pipe_->ReleaseEventID<HardEvent::S_V>(evSV_);
  }

 private:
  TPipe* pipe_;
  GlobalTensor<T> residualGm_;
  GlobalTensor<T> outputGm_;
  GlobalTensor<T> gateGm_;
  GlobalTensor<T> weightGm_;
  GlobalTensor<T> normedGm_;
  GlobalTensor<T> residualOutGm_;

  TQue<QuePosition::VECIN, 1> inAQue_;
  TQue<QuePosition::VECIN, 1> inBQue_;
  TQue<QuePosition::VECOUT, 1> outQue_;

  TBuf<TPosition::VECCALC> outFp32Buf_;
  TBuf<TPosition::VECCALC> rFp32Buf_;
  TBuf<TPosition::VECCALC> sqFp32Buf_;
  TBuf<TPosition::VECCALC> gateRawBuf_;
  TBuf<TPosition::VECCALC> gateFp32Buf_;
  TBuf<TPosition::VECCALC> scalarBuf_;
  TBuf<TPosition::VECCALC> oneBuf_;

  int64_t numStreams_{0};
  int64_t groupSize_{0};
  int64_t ubCols_{0};
  int64_t gStart_{0};
  int64_t gEnd_{0};
  uint32_t addGammaOffset_{1};
  float epsilon_{1e-6f};
  float invGroupSize_{0.0f};

  event_t evVMte2_{EVENT_ID0};
  event_t evMte2V_{EVENT_ID0};
  event_t evVS_{EVENT_ID0};
  event_t evSV_{EVENT_ID0};
};

}  // namespace xllm_ops

#endif  // XLLM_OPS_FUSED_GATED_INJECT_GROUP_RMS_NORM_H_
