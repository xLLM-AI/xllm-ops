/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#ifndef XLLM_OPS_FUSED_GDN_CONV_QKV_GATE_H_
#define XLLM_OPS_FUSED_GDN_CONV_QKV_GATE_H_

#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"

namespace xllm_ops {

using namespace AscendC;

constexpr int64_t kGdnMaxGateChunkElems = 1024;

template <typename T>
__aicore__ inline void GdnCopyInPad(const LocalTensor<T>& dst,
                                    const GlobalTensor<T>& src,
                                    int64_t count) {
  DataCopyExtParams copyParams{
      1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0, 0,
      0};
  DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
  DataCopyPad(dst, src, copyParams, padParams);
}

template <typename T>
__aicore__ inline void GdnCopyOutPad(const GlobalTensor<T>& dst,
                                     const LocalTensor<T>& src,
                                     int64_t count) {
  DataCopyExtParams copyParams{
      1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0, 0,
      0};
  DataCopyPad(dst, src, copyParams);
}

template <typename T>
__aicore__ inline void GdnCastIn(const LocalTensor<float>& dst,
                                 const LocalTensor<T>& src,
                                 int32_t count) {
  if constexpr (std::is_same<T, float>::value) {
    DataCopy(dst, src, static_cast<uint32_t>((count + 7) & ~7));
  } else {
    Cast(dst, src, RoundMode::CAST_NONE, count);
  }
}

template <typename T>
__aicore__ inline void GdnCastOut(const LocalTensor<T>& dst,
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

template <typename T>
class KernelFusedGdnConvQkvGate {
 public:
  __aicore__ inline explicit KernelFusedGdnConvQkvGate(TPipe* pipe)
      : pipe_(pipe) {}

  __aicore__ inline void Init(GM_ADDR qkv,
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
                              int64_t numTokens,
                              int64_t convDim,
                              int64_t keyDim,
                              int64_t valueDim,
                              int64_t kernelSize,
                              int64_t numCacheSlots,
                              int64_t cacheHist,
                              int64_t cacheStride,
                              int64_t cacheColOffset,
                              int64_t numSeqs,
                              int64_t numValueHeads,
                              int64_t colTile,
                              int64_t qColTiles,
                              int64_t kColTiles,
                              int64_t vColTiles,
                              int64_t totalColTiles,
                              int64_t rowSplits,
                              int64_t baseTasksPerCore,
                              int64_t extraTasks,
                              int64_t ringCap,
                              uint32_t usedCores,
                              uint32_t computeGate) {
    numTokens_ = numTokens;
    convDim_ = convDim;
    keyDim_ = keyDim;
    valueDim_ = valueDim;
    kernelSize_ = kernelSize;
    cacheHist_ = cacheHist;
    cacheStride_ = cacheStride;
    cacheColOffset_ = cacheColOffset;
    numSeqs_ = numSeqs;
    numValueHeads_ = numValueHeads;
    colTile_ = colTile;
    alignedColTile_ = ((colTile + 15) / 16) * 16;
    qColTiles_ = qColTiles;
    kColTiles_ = kColTiles;
    vColTiles_ = vColTiles;
    totalColTiles_ = totalColTiles;
    rowSplits_ = rowSplits;
    ringCap_ = ringCap;
    ringMask_ = ringCap - 1;
    usedCores_ = usedCores;
    computeGate_ = computeGate;

    blockIdx_ = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx_ >= static_cast<int64_t>(usedCores)) {
      taskStart_ = 0;
      taskEnd_ = 0;
    } else if (blockIdx_ < extraTasks) {
      taskStart_ = blockIdx_ * (baseTasksPerCore + 1);
      taskEnd_ = taskStart_ + baseTasksPerCore + 1;
    } else {
      taskStart_ = extraTasks * (baseTasksPerCore + 1) +
                   (blockIdx_ - extraTasks) * baseTasksPerCore;
      taskEnd_ = taskStart_ + baseTasksPerCore;
    }

    qkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qkv),
                           static_cast<uint64_t>(numTokens * convDim));
    wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(convWeight),
                         static_cast<uint64_t>(kernelSize * convDim));
    cacheInGm_.SetGlobalBuffer(
        reinterpret_cast<__gm__ T*>(convCache),
        static_cast<uint64_t>(numCacheSlots * cacheHist * cacheStride));
    cacheOutGm_.SetGlobalBuffer(
        reinterpret_cast<__gm__ T*>(convCacheOut),
        static_cast<uint64_t>(numCacheSlots * cacheHist * cacheStride));
    cuSeqGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cuSeqlens),
                             static_cast<uint64_t>(numSeqs + 1));
    readIdxGm_.SetGlobalBuffer(
        reinterpret_cast<__gm__ int32_t*>(convReadIndices),
        static_cast<uint64_t>(numSeqs));
    writeIdxGm_.SetGlobalBuffer(
        reinterpret_cast<__gm__ int32_t*>(convWriteIndices),
        static_cast<uint64_t>(numSeqs));
    initStateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(initialState),
                                 static_cast<uint64_t>(numSeqs));
    aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(a),
                         static_cast<uint64_t>(numTokens * numValueHeads));
    bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(b),
                         static_cast<uint64_t>(numTokens * numValueHeads));
    aLogGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aLog),
                            static_cast<uint64_t>(numValueHeads));
    dtBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dtBias),
                              static_cast<uint64_t>(numValueHeads));

    qOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qOut),
                            static_cast<uint64_t>(numTokens * keyDim));
    kOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kOut),
                            static_cast<uint64_t>(numTokens * keyDim));
    vOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vOut),
                            static_cast<uint64_t>(numTokens * valueDim));
    gOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gOut),
                            static_cast<uint64_t>(numTokens * numValueHeads));
    betaOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(betaOut),
                               static_cast<uint64_t>(numTokens * numValueHeads));

    const uint32_t colTBytes =
        static_cast<uint32_t>(alignedColTile_ * static_cast<int64_t>(sizeof(T)));
    const uint32_t colFp32Bytes =
        static_cast<uint32_t>(alignedColTile_ * static_cast<int64_t>(sizeof(float)));

    pipe_->InitBuffer(inQue_, 2, colTBytes);
    pipe_->InitBuffer(outQue_, 2, colTBytes);
    pipe_->InitBuffer(accBuf_, colFp32Bytes);
    pipe_->InitBuffer(tapBuf_, colFp32Bytes);
    pipe_->InitBuffer(tmpBuf_, colFp32Bytes);
    pipe_->InitBuffer(wTapBuf_, static_cast<uint32_t>(kernelSize_ * colFp32Bytes));
    pipe_->InitBuffer(ringBuf_, static_cast<uint32_t>(ringCap_ * colTBytes));
    pipe_->InitBuffer(zeroRowBuf_, colTBytes);

    // Small metadata buffers
    pipe_->InitBuffer(cuScalarBuf_, 32U);
    pipe_->InitBuffer(idxScalarBuf_, 64U);
    pipe_->InitBuffer(initScalarBuf_, 32U);

    // Gate & beta buffers
    alignedHv_ = ((numValueHeads_ > 0 ? numValueHeads_ : 1) + 15) / 16 * 16;
    const uint32_t hvFp32Bytes = static_cast<uint32_t>(alignedHv_ * 4);
    pipe_->InitBuffer(negExpALogBuf_, hvFp32Bytes);
    pipe_->InitBuffer(dtBiasBuf_, hvFp32Bytes);
    pipe_->InitBuffer(gateABuf_, static_cast<uint32_t>(kGdnMaxGateChunkElems * 4));
    pipe_->InitBuffer(gateBBuf_, static_cast<uint32_t>(kGdnMaxGateChunkElems * 4));
    pipe_->InitBuffer(gateTmpBuf_, static_cast<uint32_t>(kGdnMaxGateChunkElems * 4));
    pipe_->InitBuffer(gateInTBuf_, static_cast<uint32_t>(kGdnMaxGateChunkElems * sizeof(T)));
    pipe_->InitBuffer(gateOutTBuf_, static_cast<uint32_t>(kGdnMaxGateChunkElems * sizeof(T)));

    evMte2S_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_S>());
    evSMte2_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::S_MTE2>());
    evMte2V_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());
    evVMte2_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE2>());
    evVMte3_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE3>());
    evMte3V_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_V>());
    evMte2Mte3_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_MTE3>());
    evMte3Mte2_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_MTE2>());
  }

  __aicore__ inline void Process() {
    LocalTensor<float> acc = accBuf_.Get<float>();
    LocalTensor<float> tap = tapBuf_.Get<float>();
    LocalTensor<float> tmp = tmpBuf_.Get<float>();
    LocalTensor<float> wTaps = wTapBuf_.Get<float>();
    LocalTensor<T> ring = ringBuf_.Get<T>();
    LocalTensor<T> zeroRow = zeroRowBuf_.Get<T>();
    LocalTensor<int32_t> cuScalar = cuScalarBuf_.Get<int32_t>();
    LocalTensor<int32_t> idxScalar = idxScalarBuf_.Get<int32_t>();
    LocalTensor<uint8_t> initScalar = initScalarBuf_.Get<uint8_t>();

    // Prepare zero row in T once for padding / !initial_state / cacheHist tail
    Duplicate(tmp, 0.0f, static_cast<int32_t>(alignedColTile_));
    PipeBarrier<PIPE_V>();
    GdnCastOut(zeroRow, tmp, static_cast<int32_t>(alignedColTile_));
    PipeBarrier<PIPE_V>();

    int64_t cachedColTileIdx = -1;
    const int64_t histLen = kernelSize_ - 1;
    const int64_t minChunk = (histLen > 0) ? histLen : 1;
    const uint32_t copyAligned = static_cast<uint32_t>(alignedColTile_);

    // =========================================================================
    // PHASE 1: Causal Conv1d + SiLU + Split(Q, K, V) + Zero-Workspace Cache Update
    // Task order: colTile major so consecutive sequences reuse wTaps in UB.
    // Split 0 owns ALL conv_cache[readSlot] reads (since safeChunk >= histLen
    // guarantees every splitIdx >= 1 has localT0 >= histLen) AND owns the
    // conv_cache_out[writeSlot] writeback after consuming readSlot, making
    // in-place read==write 100% race-free with ZERO SyncAll and ZERO workspace!
    // =========================================================================
    const int64_t seqTimesSplit = numSeqs_ * rowSplits_;
    for (int64_t task = taskStart_; task < taskEnd_; ++task) {
      const int64_t colTileIdx = task / seqTimesSplit;
      const int64_t rem = task % seqTimesSplit;
      const int64_t seqIdx = rem / rowSplits_;
      const int64_t splitIdx = rem % rowSplits_;

      int64_t region = 0;
      int64_t colStart = 0;
      int64_t colLen = 0;
      int64_t dstColOff = 0;
      int64_t dstWidth = 0;
      ResolveColTile(colTileIdx, region, colStart, colLen, dstColOff, dstWidth);
      const int32_t colLenI32 = static_cast<int32_t>(colLen);

      // Load conv_weight[0..K-1, colStart..colStart+colLen-1] once per colTile
      if (colTileIdx != cachedColTileIdx) {
        for (int64_t k = 0; k < kernelSize_; ++k) {
          LocalTensor<T> wIn = inQue_.template AllocTensor<T>();
          GdnCopyInPad(wIn, wGm_[k * convDim_ + colStart], colLen);
          inQue_.EnQue(wIn);
          wIn = inQue_.template DeQue<T>();
          GdnCastIn(wTaps[k * alignedColTile_], wIn, colLenI32);
          inQue_.FreeTensor(wIn);
        }
        PipeBarrier<PIPE_V>();
        cachedColTileIdx = colTileIdx;
      }

      // Read seq metadata: cu_seqlens[seqIdx..seqIdx+1], readIdx, writeIdx, initState
      GdnCopyInPad(cuScalar, cuSeqGm_[seqIdx], 2);
      GdnCopyInPad(idxScalar[0], readIdxGm_[seqIdx], 1);
      GdnCopyInPad(idxScalar[8], writeIdxGm_[seqIdx], 1);
      GdnCopyInPad(initScalar, initStateGm_[seqIdx], 1);
      SetFlag<HardEvent::MTE2_S>(evMte2S_);
      WaitFlag<HardEvent::MTE2_S>(evMte2S_);
      const int64_t seqStart = static_cast<int64_t>(cuScalar.GetValue(0));
      const int64_t seqEnd = static_cast<int64_t>(cuScalar.GetValue(1));
      const int64_t readSlot = static_cast<int64_t>(idxScalar.GetValue(0));
      const int64_t writeSlot = static_cast<int64_t>(idxScalar.GetValue(8));
      const uint8_t hasInit = initScalar.GetValue(0);
      SetFlag<HardEvent::S_MTE2>(evSMte2_);
      WaitFlag<HardEvent::S_MTE2>(evSMte2_);

      const int64_t seqLen = seqEnd - seqStart;
      if (seqLen <= 0) {
        continue;
      }

      // Partition [0, seqLen) with chunk >= max(1, histLen) so splitIdx >= 1
      // ALWAYS has localT0 >= histLen and NEVER accesses conv_cache[readSlot]!
      const int64_t rawChunk = (seqLen + rowSplits_ - 1) / rowSplits_;
      const int64_t chunk = (rawChunk >= minChunk) ? rawChunk : minChunk;
      const int64_t localT0 = splitIdx * chunk;
      int64_t localT1 = localT0 + chunk;
      if (localT1 > seqLen) {
        localT1 = seqLen;
      }
      if (localT0 >= localT1) {
        continue;
      }

      // Prefill initial `histLen = K - 1` rows of ring buffer for localT0:
      //   if l < histLen (only possible when splitIdx == 0) -> read conv_cache[readSlot]
      //   else -> read qkv[seqStart + (l - histLen)]
      for (int64_t h = 0; h < histLen; ++h) {
        const int64_t l = localT0 + h;
        const int64_t rSlot = l & ringMask_;
        LocalTensor<T> dstRing = ring[rSlot * alignedColTile_];
        if (l < histLen) {
          if (hasInit != 0U && readSlot >= 0) {
            GdnCopyInPad(
                dstRing,
                cacheInGm_[(readSlot * cacheHist_ + l) * cacheStride_ + cacheColOffset_ + colStart],
                colLen);
          } else {
            DataCopy(dstRing, zeroRow, copyAligned);
          }
        } else {
          GdnCopyInPad(
              dstRing,
              qkvGm_[(seqStart + l - histLen) * convDim_ + colStart], colLen);
        }
      }
      SetFlag<HardEvent::MTE2_V>(evMte2V_);
      WaitFlag<HardEvent::MTE2_V>(evMte2V_);
      PipeBarrier<PIPE_V>();

      // Prime first new row (localT0) into inQue_
      {
        LocalTensor<T> inLocal = inQue_.template AllocTensor<T>();
        GdnCopyInPad(inLocal, qkvGm_[(seqStart + localT0) * convDim_ + colStart],
                     colLen);
        inQue_.EnQue(inLocal);
      }

      for (int64_t lt = localT0; lt < localT1; ++lt) {
        if (lt + 1 < localT1) {
          LocalTensor<T> nxt = inQue_.template AllocTensor<T>();
          GdnCopyInPad(nxt, qkvGm_[(seqStart + lt + 1) * convDim_ + colStart],
                       colLen);
          inQue_.EnQue(nxt);
        }

        const int64_t newLogical = lt + histLen;
        const int64_t newSlot = newLogical & ringMask_;
        LocalTensor<T> inLocal = inQue_.template DeQue<T>();
        DataCopy(ring[newSlot * alignedColTile_], inLocal, copyAligned);
        inQue_.FreeTensor(inLocal);
        PipeBarrier<PIPE_V>();

        // K-tap FP32 FMA from UB ring buffer
        for (int64_t k = 0; k < kernelSize_; ++k) {
          const int64_t slot = (lt + k) & ringMask_;
          GdnCastIn(tap, ring[slot * alignedColTile_], colLenI32);
          PipeBarrier<PIPE_V>();
          LocalTensor<float> wk = wTaps[k * alignedColTile_];
          if (k == 0) {
            Mul(acc, tap, wk, colLenI32);
          } else {
            Mul(tmp, tap, wk, colLenI32);
            PipeBarrier<PIPE_V>();
            Add(acc, acc, tmp, colLenI32);
          }
          PipeBarrier<PIPE_V>();
        }

        // Exact FP32 SiLU: acc / (1 + exp(-clamp(acc, -88, 88)))
        Muls(tmp, acc, -1.0f, colLenI32);
        PipeBarrier<PIPE_V>();
        Mins(tmp, tmp, 88.0f, colLenI32);
        PipeBarrier<PIPE_V>();
        Maxs(tmp, tmp, -88.0f, colLenI32);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, colLenI32);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, colLenI32);
        PipeBarrier<PIPE_V>();
        Div(acc, acc, tmp, colLenI32);
        PipeBarrier<PIPE_V>();

        // Cast and write directly to split Q / K / V output
        const int64_t globalT = seqStart + lt;
        LocalTensor<T> outLocal = outQue_.template AllocTensor<T>();
        GdnCastOut(outLocal, acc, colLenI32);
        outQue_.EnQue(outLocal);
        outLocal = outQue_.template DeQue<T>();
        if (region == 0) {
          GdnCopyOutPad(qOutGm_[globalT * dstWidth + dstColOff], outLocal,
                        colLen);
        } else if (region == 1) {
          GdnCopyOutPad(kOutGm_[globalT * dstWidth + dstColOff], outLocal,
                        colLen);
        } else {
          GdnCopyOutPad(vOutGm_[globalT * dstWidth + dstColOff], outLocal,
                        colLen);
        }
        outQue_.FreeTensor(outLocal);
      }

      // Update conv_cache_out[writeSlot] on splitIdx == 0 ONLY.
      // Because split 0 has already read conv_cache[readSlot] into UB and no
      // splitIdx >= 1 ever touches conv_cache[readSlot], this is 100% in-place
      // safe with zero cross-core barrier and zero workspace!
      if (splitIdx == 0 && writeSlot >= 0) {
        if (localT1 == seqLen) {
          // Entire sequence processed by split 0: ring already holds the final histLen rows!
          SetFlag<HardEvent::V_MTE3>(evVMte3_);
          WaitFlag<HardEvent::V_MTE3>(evVMte3_);
          for (int64_t h = 0; h < histLen; ++h) {
            const int64_t logicalIdx = seqLen + h;
            const int64_t rSlot = logicalIdx & ringMask_;
            GdnCopyOutPad(
                cacheOutGm_[(writeSlot * cacheHist_ + h) * cacheStride_ + cacheColOffset_ + colStart],
                ring[rSlot * alignedColTile_], colLen);
          }
          for (int64_t h = histLen; h < cacheHist_; ++h) {
            GdnCopyOutPad(
                cacheOutGm_[(writeSlot * cacheHist_ + h) * cacheStride_ + cacheColOffset_ + colStart],
                zeroRow, colLen);
          }
          SetFlag<HardEvent::MTE3_V>(evMte3V_);
          WaitFlag<HardEvent::MTE3_V>(evMte3V_);
          if (task + 1 < taskEnd_) {
            SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
            WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
          }
        } else {
          // Split sequence (localT1 == chunk >= histLen < seqLen):
          // Final histLen history rows come purely from read-only qkv[seqEnd - histLen : seqEnd].
          SetFlag<HardEvent::V_MTE2>(evVMte2_);
          WaitFlag<HardEvent::V_MTE2>(evVMte2_);
          WriteCacheFromQkv(writeSlot, seqStart, seqLen, colStart, colLen,
                            zeroRow, ring);
        }
      }

      // Ensure all PIPE_V reads of ring[] complete before next task's PIPE_MTE2 overwrites ring[].
      if (task + 1 < taskEnd_) {
        SetFlag<HardEvent::V_MTE2>(evVMte2_);
        WaitFlag<HardEvent::V_MTE2>(evVMte2_);
      }
    }

    // =========================================================================
    // PHASE 2: Fused Gate & Beta across all usedCores (zero extra kernel launch)
    //   g    = -exp(a_log) * softplus(a + dt_bias)   (cast to T)
    //   beta = sigmoid(b)                             (cast to T)
    // =========================================================================
    if (numTokens_ > 0 && numValueHeads_ > 0) {
      if (computeGate_ != 0U) {
        ComputeGateAndBeta();
      } else {
        ZeroGateAndBeta();
      }
    }

    ReleaseEvents();
  }

 private:
  __aicore__ inline void ResolveColTile(int64_t colTileIdx,
                                        int64_t& region,
                                        int64_t& colStart,
                                        int64_t& colLen,
                                        int64_t& dstColOff,
                                        int64_t& dstWidth) {
    if (colTileIdx < qColTiles_) {
      region = 0;
      const int64_t sub = colTileIdx;
      dstColOff = sub * colTile_;
      colLen = (dstColOff + colTile_ <= keyDim_) ? colTile_
                                                 : (keyDim_ - dstColOff);
      colStart = dstColOff;
      dstWidth = keyDim_;
    } else if (colTileIdx < qColTiles_ + kColTiles_) {
      region = 1;
      const int64_t sub = colTileIdx - qColTiles_;
      dstColOff = sub * colTile_;
      colLen = (dstColOff + colTile_ <= keyDim_) ? colTile_
                                                 : (keyDim_ - dstColOff);
      colStart = keyDim_ + dstColOff;
      dstWidth = keyDim_;
    } else {
      region = 2;
      const int64_t sub = colTileIdx - qColTiles_ - kColTiles_;
      dstColOff = sub * colTile_;
      colLen = (dstColOff + colTile_ <= valueDim_) ? colTile_
                                                   : (valueDim_ - dstColOff);
      colStart = 2 * keyDim_ + dstColOff;
      dstWidth = valueDim_;
    }
  }

  __aicore__ inline void WriteCacheFromQkv(int64_t writeSlot,
                                           int64_t seqStart,
                                           int64_t seqLen,
                                           int64_t colStart,
                                           int64_t colLen,
                                           const LocalTensor<T>& zeroRow,
                                           const LocalTensor<T>& ring) {
    const int64_t histLen = kernelSize_ - 1;
    for (int64_t h = 0; h < histLen; ++h) {
      GdnCopyInPad(
          ring[h * alignedColTile_],
          qkvGm_[(seqStart + seqLen - histLen + h) * convDim_ + colStart],
          colLen);
    }
    SetFlag<HardEvent::MTE2_MTE3>(evMte2Mte3_);
    WaitFlag<HardEvent::MTE2_MTE3>(evMte2Mte3_);
    SetFlag<HardEvent::V_MTE3>(evVMte3_);
    WaitFlag<HardEvent::V_MTE3>(evVMte3_);
    for (int64_t h = 0; h < histLen; ++h) {
      GdnCopyOutPad(
          cacheOutGm_[(writeSlot * cacheHist_ + h) * cacheStride_ + cacheColOffset_ + colStart],
          ring[h * alignedColTile_], colLen);
    }
    for (int64_t h = histLen; h < cacheHist_; ++h) {
      GdnCopyOutPad(
          cacheOutGm_[(writeSlot * cacheHist_ + h) * cacheStride_ + cacheColOffset_ + colStart],
          zeroRow, colLen);
    }
    SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
    WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
    SetFlag<HardEvent::MTE3_V>(evMte3V_);
    WaitFlag<HardEvent::MTE3_V>(evMte3V_);
  }

  __aicore__ inline void ZeroGateAndBeta() {
    const int64_t cores = static_cast<int64_t>(usedCores_);
    if (blockIdx_ >= cores) {
      return;
    }
    const int64_t baseT = numTokens_ / cores;
    const int64_t extraT = numTokens_ % cores;
    const int64_t gStart = (blockIdx_ < extraT)
                               ? (blockIdx_ * (baseT + 1))
                               : (extraT * (baseT + 1) +
                                  (blockIdx_ - extraT) * baseT);
    const int64_t gEnd = gStart + baseT + ((blockIdx_ < extraT) ? 1 : 0);
    if (gStart >= gEnd) {
      return;
    }
    LocalTensor<float> zFp32 = gateABuf_.Get<float>();
    LocalTensor<T> zOutT = gateOutTBuf_.Get<T>();
    const int64_t rowBatch =
        ((numValueHeads_ & 7) == 0 && numValueHeads_ <= kGdnMaxGateChunkElems)
            ? (kGdnMaxGateChunkElems / numValueHeads_)
            : 1;
    const int64_t maxElems = rowBatch * numValueHeads_;
    const int32_t maxElemsI32 = static_cast<int32_t>(maxElems);
    Duplicate(zFp32, 0.0f, maxElemsI32);
    PipeBarrier<PIPE_V>();
    GdnCastOut(zOutT, zFp32, maxElemsI32);
    SetFlag<HardEvent::V_MTE3>(evVMte3_);
    WaitFlag<HardEvent::V_MTE3>(evVMte3_);
    for (int64_t t0 = gStart; t0 < gEnd; t0 += rowBatch) {
      const int64_t curRows =
          (t0 + rowBatch <= gEnd) ? rowBatch : (gEnd - t0);
      const int64_t elems = curRows * numValueHeads_;
      GdnCopyOutPad(gOutGm_[t0 * numValueHeads_], zOutT, elems);
      GdnCopyOutPad(betaOutGm_[t0 * numValueHeads_], zOutT, elems);
    }
    SetFlag<HardEvent::MTE3_V>(evMte3V_);
    WaitFlag<HardEvent::MTE3_V>(evMte3V_);
  }

  __aicore__ inline void ComputeGateAndBeta() {
    const int64_t cores = static_cast<int64_t>(usedCores_);
    if (blockIdx_ >= cores) {
      return;
    }
    const int64_t baseT = numTokens_ / cores;
    const int64_t extraT = numTokens_ % cores;
    const int64_t gStart = (blockIdx_ < extraT)
                               ? (blockIdx_ * (baseT + 1))
                               : (extraT * (baseT + 1) +
                                  (blockIdx_ - extraT) * baseT);
    const int64_t gEnd = gStart + baseT + ((blockIdx_ < extraT) ? 1 : 0);
    if (gStart >= gEnd) {
      return;
    }

    LocalTensor<float> negExpALog = negExpALogBuf_.Get<float>();
    LocalTensor<float> dtBias = dtBiasBuf_.Get<float>();
    LocalTensor<float> aFp32 = gateABuf_.Get<float>();
    LocalTensor<float> bFp32 = gateBBuf_.Get<float>();
    LocalTensor<float> gTmp = gateTmpBuf_.Get<float>();
    LocalTensor<T> gInT = gateInTBuf_.Get<T>();
    LocalTensor<T> gOutT = gateOutTBuf_.Get<T>();
    const int32_t hvI32 = static_cast<int32_t>(numValueHeads_);

    GdnCopyInPad(negExpALog, aLogGm_, numValueHeads_);
    GdnCopyInPad(dtBias, dtBiasGm_, numValueHeads_);
    SetFlag<HardEvent::MTE2_V>(evMte2V_);
    WaitFlag<HardEvent::MTE2_V>(evMte2V_);
    Exp(negExpALog, negExpALog, hvI32);
    PipeBarrier<PIPE_V>();
    Muls(negExpALog, negExpALog, -1.0f, hvI32);
    PipeBarrier<PIPE_V>();

    const int64_t rowBatch =
        ((numValueHeads_ & 7) == 0 && numValueHeads_ <= kGdnMaxGateChunkElems)
            ? (kGdnMaxGateChunkElems / numValueHeads_)
            : 1;

    for (int64_t t0 = gStart; t0 < gEnd; t0 += rowBatch) {
      const int64_t curRows =
          (t0 + rowBatch <= gEnd) ? rowBatch : (gEnd - t0);
      const int64_t elems = curRows * numValueHeads_;
      const int32_t elemsI32 = static_cast<int32_t>(elems);

      GdnCopyInPad(gInT, aGm_[t0 * numValueHeads_], elems);
      SetFlag<HardEvent::MTE2_V>(evMte2V_);
      WaitFlag<HardEvent::MTE2_V>(evMte2V_);
      GdnCastIn(aFp32, gInT, elemsI32);
      PipeBarrier<PIPE_V>();
      SetFlag<HardEvent::V_MTE2>(evVMte2_);
      WaitFlag<HardEvent::V_MTE2>(evVMte2_);

      GdnCopyInPad(gInT, bGm_[t0 * numValueHeads_], elems);
      SetFlag<HardEvent::MTE2_V>(evMte2V_);
      WaitFlag<HardEvent::MTE2_V>(evMte2V_);
      GdnCastIn(bFp32, gInT, elemsI32);
      PipeBarrier<PIPE_V>();
      SetFlag<HardEvent::V_MTE2>(evVMte2_);
      WaitFlag<HardEvent::V_MTE2>(evVMte2_);

      for (int64_t r = 0; r < curRows; ++r) {
        Add(aFp32[r * numValueHeads_], aFp32[r * numValueHeads_], dtBias, hvI32);
      }
      PipeBarrier<PIPE_V>();
      Abs(gTmp, aFp32, elemsI32);
      PipeBarrier<PIPE_V>();
      Muls(gTmp, gTmp, -1.0f, elemsI32);
      PipeBarrier<PIPE_V>();
      Maxs(gTmp, gTmp, -88.0f, elemsI32);
      PipeBarrier<PIPE_V>();
      Exp(gTmp, gTmp, elemsI32);
      PipeBarrier<PIPE_V>();
      Adds(gTmp, gTmp, 1.0f, elemsI32);
      PipeBarrier<PIPE_V>();
      Ln(gTmp, gTmp, elemsI32);
      PipeBarrier<PIPE_V>();
      Maxs(aFp32, aFp32, 0.0f, elemsI32);
      PipeBarrier<PIPE_V>();
      Add(aFp32, aFp32, gTmp, elemsI32);
      PipeBarrier<PIPE_V>();
      for (int64_t r = 0; r < curRows; ++r) {
        Mul(aFp32[r * numValueHeads_], aFp32[r * numValueHeads_], negExpALog,
            hvI32);
      }
      PipeBarrier<PIPE_V>();

      GdnCastOut(gOutT, aFp32, elemsI32);
      SetFlag<HardEvent::V_MTE3>(evVMte3_);
      WaitFlag<HardEvent::V_MTE3>(evVMte3_);
      GdnCopyOutPad(gOutGm_[t0 * numValueHeads_], gOutT, elems);
      SetFlag<HardEvent::MTE3_V>(evMte3V_);
      WaitFlag<HardEvent::MTE3_V>(evMte3V_);

      Muls(gTmp, bFp32, -1.0f, elemsI32);
      PipeBarrier<PIPE_V>();
      Mins(gTmp, gTmp, 88.0f, elemsI32);
      PipeBarrier<PIPE_V>();
      Maxs(gTmp, gTmp, -88.0f, elemsI32);
      PipeBarrier<PIPE_V>();
      Exp(gTmp, gTmp, elemsI32);
      PipeBarrier<PIPE_V>();
      Adds(gTmp, gTmp, 1.0f, elemsI32);
      PipeBarrier<PIPE_V>();
      Duplicate(bFp32, 1.0f, elemsI32);
      PipeBarrier<PIPE_V>();
      Div(bFp32, bFp32, gTmp, elemsI32);
      PipeBarrier<PIPE_V>();

      GdnCastOut(gOutT, bFp32, elemsI32);
      SetFlag<HardEvent::V_MTE3>(evVMte3_);
      WaitFlag<HardEvent::V_MTE3>(evVMte3_);
      GdnCopyOutPad(betaOutGm_[t0 * numValueHeads_], gOutT, elems);
      SetFlag<HardEvent::MTE3_V>(evMte3V_);
      WaitFlag<HardEvent::MTE3_V>(evMte3V_);
    }
  }

  __aicore__ inline void ReleaseEvents() {
    pipe_->ReleaseEventID<HardEvent::MTE2_S>(evMte2S_);
    pipe_->ReleaseEventID<HardEvent::S_MTE2>(evSMte2_);
    pipe_->ReleaseEventID<HardEvent::MTE2_V>(evMte2V_);
    pipe_->ReleaseEventID<HardEvent::V_MTE2>(evVMte2_);
    pipe_->ReleaseEventID<HardEvent::V_MTE3>(evVMte3_);
    pipe_->ReleaseEventID<HardEvent::MTE3_V>(evMte3V_);
    pipe_->ReleaseEventID<HardEvent::MTE2_MTE3>(evMte2Mte3_);
    pipe_->ReleaseEventID<HardEvent::MTE3_MTE2>(evMte3Mte2_);
  }

  TPipe* pipe_;
  GlobalTensor<T> qkvGm_;
  GlobalTensor<T> wGm_;
  GlobalTensor<T> cacheInGm_;
  GlobalTensor<T> cacheOutGm_;
  GlobalTensor<int32_t> cuSeqGm_;
  GlobalTensor<int32_t> readIdxGm_;
  GlobalTensor<int32_t> writeIdxGm_;
  GlobalTensor<uint8_t> initStateGm_;
  GlobalTensor<T> aGm_;
  GlobalTensor<T> bGm_;
  GlobalTensor<float> aLogGm_;
  GlobalTensor<float> dtBiasGm_;
  GlobalTensor<T> qOutGm_;
  GlobalTensor<T> kOutGm_;
  GlobalTensor<T> vOutGm_;
  GlobalTensor<T> gOutGm_;
  GlobalTensor<T> betaOutGm_;

  TQue<QuePosition::VECIN, 2> inQue_;
  TQue<QuePosition::VECOUT, 2> outQue_;
  TBuf<TPosition::VECCALC> accBuf_;
  TBuf<TPosition::VECCALC> tapBuf_;
  TBuf<TPosition::VECCALC> tmpBuf_;
  TBuf<TPosition::VECCALC> wTapBuf_;
  TBuf<TPosition::VECCALC> ringBuf_;
  TBuf<TPosition::VECCALC> zeroRowBuf_;
  TBuf<TPosition::VECCALC> cuScalarBuf_;
  TBuf<TPosition::VECCALC> idxScalarBuf_;
  TBuf<TPosition::VECCALC> initScalarBuf_;
  TBuf<TPosition::VECCALC> negExpALogBuf_;
  TBuf<TPosition::VECCALC> dtBiasBuf_;
  TBuf<TPosition::VECCALC> gateABuf_;
  TBuf<TPosition::VECCALC> gateBBuf_;
  TBuf<TPosition::VECCALC> gateTmpBuf_;
  TBuf<TPosition::VECCALC> gateInTBuf_;
  TBuf<TPosition::VECCALC> gateOutTBuf_;

  int64_t numTokens_{0};
  int64_t convDim_{0};
  int64_t keyDim_{0};
  int64_t valueDim_{0};
  int64_t kernelSize_{0};
  int64_t cacheHist_{0};
  int64_t cacheStride_{0};
  int64_t cacheColOffset_{0};
  int64_t numSeqs_{0};
  int64_t numValueHeads_{0};
  int64_t alignedHv_{0};
  int64_t colTile_{0};
  int64_t alignedColTile_{0};
  int64_t qColTiles_{0};
  int64_t kColTiles_{0};
  int64_t vColTiles_{0};
  int64_t totalColTiles_{0};
  int64_t rowSplits_{1};
  int64_t ringCap_{1};
  int64_t ringMask_{0};
  int64_t blockIdx_{0};
  int64_t taskStart_{0};
  int64_t taskEnd_{0};
  uint32_t usedCores_{1};
  uint32_t computeGate_{1};

  event_t evMte2S_{EVENT_ID0};
  event_t evSMte2_{EVENT_ID0};
  event_t evMte2V_{EVENT_ID0};
  event_t evVMte2_{EVENT_ID0};
  event_t evVMte3_{EVENT_ID0};
  event_t evMte3V_{EVENT_ID0};
  event_t evMte2Mte3_{EVENT_ID0};
  event_t evMte3Mte2_{EVENT_ID0};
};

}  // namespace xllm_ops

#endif  // XLLM_OPS_FUSED_GDN_CONV_QKV_GATE_H_
