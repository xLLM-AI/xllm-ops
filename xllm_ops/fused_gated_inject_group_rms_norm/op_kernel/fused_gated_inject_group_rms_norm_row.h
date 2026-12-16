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
 * \file fused_gated_inject_group_rms_norm_row.h
 * \brief ROW_BATCH mode: one core owns a token range. Each token loads its gate
 *        and output rows once, then processes up to stream_chunk (SC) streams
 *        per chunk so residual/output transfers and the scalar read-backs are
 *        amortized instead of being paid once per (token, stream).
 *
 * UB layout (G = group_size, S = num_streams, SC = stream_chunk, W = S * G):
 *   inResQueue_    TQue<VECIN, 1>    SC * G * sizeof(T)
 *   outQueue_      TQue<VECOUT, 1>   SC * G * sizeof(T)   reused for
 *                                                         residual_out/normed
 *   outRowQueue_   TQue<VECIN, 2>     G * sizeof(T)        output row, later
 *                                                         weight staging
 *   gateQueue_     TQue<VECIN, 2>     S * sizeof(T)
 *   weightQueue_   TQue<VECIN, 1>     W * sizeof(T)        only when resident
 *   combinedBuf_   VECCALC            SC * G * 4
 *   sqBuf_         VECCALC            min(G, 4096) * 4 (square/gate*out/gamma
 *                                     tile scratch)
 *   outRowFp32Buf_ VECCALC            G * 4
 *   gateFp32Buf_   VECCALC            S * 4
 *   sumsBuf_       VECCALC            SC * 8 * 4 (32 B aligned sum slot)
 *   reduceAccBuf_  VECCALC            64 * 4
 *
 * Gate scalars are drained with one V->S sync per token (S <= 16) or per
 * stream chunk (S > 16), never once per stream. The per-stream sums are
 * drained with one V->S sync per chunk.
 */
#ifndef FUSED_GATED_INJECT_GROUP_RMS_NORM_ROW_H_
#define FUSED_GATED_INJECT_GROUP_RMS_NORM_ROW_H_

#include "fused_gated_inject_group_rms_norm.h"

namespace Fgigr {

// Number of gate scalars that can be drained into scalar registers in one
// batch. S is <= 8 in the supported production shapes.
constexpr uint32_t ROW_MAX_GATE_SCALARS = 16U;
// Square/reduce tile for G larger than this many FP32 elements.
constexpr uint32_t ROW_SQ_CHUNK = 4096U;
// A reduced row sum lives in its own 32 B slot so WholeReduceSum always writes
// an aligned block.
constexpr uint32_t ROW_SUM_SLOT_FLOATS = 8U;

template <typename T>
class KernelFusedGatedInjectGroupRmsNormRow {
 public:
  __aicore__ inline explicit KernelFusedGatedInjectGroupRmsNormRow(TPipe* pipe)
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
    width_ = tiling.width;
    tokensPerCore_ = tiling.tokensPerCore;
    weightResident_ = tiling.weightResident;
    doubleBuffer_ = tiling.doubleBuffer != 0U;
    // Resident slices are addressed as weightLocal_[s * G]; keep them on a
    // 32 B boundary. For a group size whose byte size is not 32 B aligned
    // (e.g. 195 fp16) fall back to the per-stream GM (L2) path.
    if ((static_cast<uint64_t>(groupSize_) * sizeof(T)) % UB_ALIGN_BYTES !=
        0U) {
      weightResident_ = 0U;
    }
    addGammaOffset_ = tiling.addGammaOffset;
    epsilon_ = tiling.epsilon;
    invGroupSize_ = 1.0f / static_cast<float>(static_cast<int32_t>(groupSize_));

    // Host-provided stream batch. Defensive clamps: at least one stream, at
    // most S, and at most the gate scalar batch capacity.
    sc_ = tiling.streamChunk;
    if (sc_ == 0U) {
      sc_ = 1U;
    }
    if (sc_ > numStreams_) {
      sc_ = numStreams_;
    }
    if (sc_ > ROW_MAX_GATE_SCALARS) {
      sc_ = ROW_MAX_GATE_SCALARS;
    }
    if (sc_ == 0U) {
      sc_ = 1U;
    }
    allGatesRead_ = (numStreams_ <= ROW_MAX_GATE_SCALARS);
    // Vector operands start at i * G. Keep that address 32 B aligned whenever
    // possible; G = 195 style tails use the per-stream rebuild path instead.
    groupAligned_ =
        ((static_cast<uint64_t>(groupSize_) * sizeof(float)) % UB_ALIGN_BYTES ==
         0U);
    sqChunk_ = MinU32(groupSize_, ROW_SQ_CHUNK);
    if (sqChunk_ == 0U) {
      sqChunk_ = 1U;
    }
    const uint32_t wcMax = sc_ * groupSize_;

    residualGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(residual));
    outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
    gateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gate));
    weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weight));
    normedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(normed));
    residualOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(residualOut));

    rowPrefetch_ = tiling.rowPrefetch != 0U;
    const uint32_t qBuffers = doubleBuffer_ ? 2U : 1U;
    const uint32_t rowBuffers = rowPrefetch_ ? 2U : 1U;
    pipe_->InitBuffer(
        inResQueue_, qBuffers,
        AlignUp32(static_cast<uint64_t>(wcMax) * sizeof(T)));
    pipe_->InitBuffer(
        outQueue_, qBuffers,
        AlignUp32(static_cast<uint64_t>(wcMax) * sizeof(T)));
    // The gate and output rows of the next token are prefetched while the
    // current token is still computing, so both rows need one spare slot.
    pipe_->InitBuffer(outRowQueue_,
                      rowBuffers,
                      AlignUp32(static_cast<uint64_t>(groupSize_) * sizeof(T)));
    pipe_->InitBuffer(
        gateQueue_,
        rowBuffers,
        AlignUp32(static_cast<uint64_t>(numStreams_) * sizeof(T)));
    pipe_->InitBuffer(combinedBuf_,
                      AlignUp32(static_cast<uint64_t>(wcMax) * sizeof(float)));
    // sq is only ever consumed a tile at a time (gate * output, square, gamma),
    // so it must match the host UB estimate of min(G, ROW_SQ_CHUNK) and not
    // reserve a full G-sized row. A full-G sq buffer overflows UB for
    // G = 8192 FP32 (6 x 32 KB rows + extras > 192 KB).
    pipe_->InitBuffer(
        sqBuf_, AlignUp32(static_cast<uint64_t>(sqChunk_) * sizeof(float)));
    pipe_->InitBuffer(
        outRowFp32Buf_,
        AlignUp32(static_cast<uint64_t>(groupSize_) * sizeof(float)));
    pipe_->InitBuffer(
        gateFp32Buf_,
        AlignUp32(static_cast<uint64_t>(numStreams_) * sizeof(float)));
    pipe_->InitBuffer(sumsBuf_,
                      AlignUp32(static_cast<uint64_t>(sc_) *
                                ROW_SUM_SLOT_FLOATS * sizeof(float)));
    pipe_->InitBuffer(reduceAccBuf_, REDUCE_ACC_FLOATS * sizeof(float));
    if (weightResident_ != 0U) {
      pipe_->InitBuffer(weightQueue_, 1, AlignUp32(width_ * sizeof(T)));
    } else if (rowPrefetch_) {
      pipe_->InitBuffer(gammaQueue_, 1,
                        AlignUp32(static_cast<uint64_t>(groupSize_) * sizeof(T)));
    }

    firstToken_ = static_cast<uint64_t>(GetBlockIdx()) * tokensPerCore_;
    tokenCount_ = 0;
    if (firstToken_ < numTokens_) {
      tokenCount_ = MinU64(tokensPerCore_, numTokens_ - firstToken_);
    }
    if (tokenCount_ > 0U && weightResident_ != 0U) {
      weightLocal_ = weightQueue_.AllocTensor<T>();
      CopyInPad(weightLocal_, weightGm_, 0, static_cast<uint32_t>(width_));
      weightQueue_.EnQue(weightLocal_);
      weightLocal_ = weightQueue_.DeQue<T>();
    }
    if (tokenCount_ > 0U && numStreams_ != 0U && groupSize_ != 0U) {
      if (rowPrefetch_) {
        PrefetchGateAndOutRow(firstToken_);
      }
      if (groupAligned_) {
        PrefetchResidual(firstToken_, 0U, MinU32(sc_, numStreams_));
      }
    }
  }

  __aicore__ inline void Process() {
    if (tokenCount_ == 0U || numStreams_ == 0U || groupSize_ == 0U) {
      return;
    }
    for (uint64_t i = 0; i < tokenCount_; ++i) {
      ProcessToken(firstToken_ + i);
    }
    if (tokenCount_ > 0U && weightResident_ != 0U) {
      weightQueue_.FreeTensor(weightLocal_);
    }
  }

 private:
  // combined[base .. base+G) += gate * output row, tiled by sqTile_.
  __aicore__ inline void CombineStream(const LocalTensor<float>& combined,
                                       int32_t base,
                                       const LocalTensor<float>& outRowF,
                                       float gate,
                                       const LocalTensor<float>& sq) {
    for (uint32_t off = 0; off < groupSize_; off += sqChunk_) {
      const uint32_t n = MinU32(sqChunk_, groupSize_ - off);
      Muls(sq, outRowF[static_cast<int32_t>(off)], gate,
           static_cast<int32_t>(n));
      PipeBarrier<PIPE_V>();
      Add(combined[base + static_cast<int32_t>(off)],
          combined[base + static_cast<int32_t>(off)], sq,
          static_cast<int32_t>(n));
      PipeBarrier<PIPE_V>();
    }
  }

  // Copy one weight tile from GM and expand it into the FP32 gamma scratch.
  template <typename Queue>
  __aicore__ inline void StageGammaFromGm(Queue& queue,
                                          const LocalTensor<float>& gamma,
                                          uint32_t stream, uint32_t off,
                                          uint32_t n) {
    LocalTensor<T> weightT = queue.template AllocTensor<T>();
    CopyInPad(weightT, weightGm_,
              static_cast<uint64_t>(stream) * groupSize_ + off, n);
    queue.EnQue(weightT);
    LocalTensor<T> weightIn = queue.template DeQue<T>();
    LoadGammaFp32(gamma, weightIn, n, addGammaOffset_);
    queue.FreeTensor(weightIn);
  }

  // combined[base .. base+G) *= inv then gamma(stream). The golden order is
  // combined * inv * weight; normalizing first keeps large finite weights from
  // overflowing before the inverse RMS is applied.
  __aicore__ inline void ScaleStream(const LocalTensor<float>& combined,
                                     int32_t base, uint32_t stream,
                                     float inv,
                                     const LocalTensor<float>& sq) {
    Muls(combined[base], combined[base], inv,
         static_cast<int32_t>(groupSize_));
    PipeBarrier<PIPE_V>();
    for (uint32_t off = 0; off < groupSize_; off += sqChunk_) {
      const uint32_t n = MinU32(sqChunk_, groupSize_ - off);
      if (weightResident_ != 0U) {
        LoadGammaFp32(sq,
                      weightLocal_[static_cast<int32_t>(
                          static_cast<uint64_t>(stream) * groupSize_ + off)],
                      n, addGammaOffset_);
      } else if (rowPrefetch_) {
        // outRowQueue_ already holds the next token's output row; staging the
        // weight there would make DeQue hand back the wrong tensor.
        StageGammaFromGm(gammaQueue_, sq, stream, off, n);
      } else {
        StageGammaFromGm(outRowQueue_, sq, stream, off, n);
      }
      Mul(combined[base + static_cast<int32_t>(off)],
          combined[base + static_cast<int32_t>(off)], sq,
          static_cast<int32_t>(n));
      PipeBarrier<PIPE_V>();
    }
  }

  // Stage one token's gate row and output row in the FIFO so their MTE2 copies
  // overlap the previous token's vector work.
  __aicore__ inline void PrefetchGateAndOutRow(uint64_t token) {
    LocalTensor<T> gateT = gateQueue_.AllocTensor<T>();
    CopyInPad(gateT, gateGm_,
              token * static_cast<uint64_t>(numStreams_), numStreams_);
    gateQueue_.EnQue(gateT);
    LocalTensor<T> outT = outRowQueue_.AllocTensor<T>();
    CopyInPad(outT, outputGm_,
              token * static_cast<uint64_t>(groupSize_), groupSize_);
    outRowQueue_.EnQue(outT);
  }

  __aicore__ inline void PrefetchResidual(uint64_t token, uint32_t chunkStart,
                                          uint32_t count) {
    LocalTensor<T> res = inResQueue_.AllocTensor<T>();
    CopyInPad(res, residualGm_,
              (token * static_cast<uint64_t>(numStreams_) + chunkStart) *
                  static_cast<uint64_t>(groupSize_),
              count * groupSize_);
    inResQueue_.EnQue(res);
  }

  __aicore__ inline void ProcessToken(uint64_t token) {
    const uint32_t numStreams = numStreams_;
    const uint32_t groupSize = groupSize_;
    const uint64_t resTokenBase =
        token * static_cast<uint64_t>(numStreams) * groupSize;
    const uint64_t lastToken = firstToken_ + tokenCount_ - 1U;
    const bool hasNextToken = token < lastToken;

    // With double buffering the gate/output rows of this token were staged by
    // the previous iteration (or by Init); issue the next token's copies
    // before draining the current slot so the MTE2 transfers run under this
    // token's compute. Single buffering still pays the copy latency inline.
    if (!rowPrefetch_) {
      LocalTensor<T> gateT = gateQueue_.AllocTensor<T>();
      CopyInPad(gateT, gateGm_, token * static_cast<uint64_t>(numStreams),
                numStreams);
      gateQueue_.EnQue(gateT);
      LocalTensor<T> outT = outRowQueue_.AllocTensor<T>();
      CopyInPad(outT, outputGm_, token * static_cast<uint64_t>(groupSize),
                groupSize);
      outRowQueue_.EnQue(outT);
    }
    LocalTensor<T> gateIn = gateQueue_.DeQue<T>();
    LocalTensor<T> outIn = outRowQueue_.DeQue<T>();
    if (rowPrefetch_ && hasNextToken) {
      PrefetchGateAndOutRow(token + 1U);
    }
    LocalTensor<float> gateFp32 = gateFp32Buf_.Get<float>();
    LocalTensor<float> outRowF = outRowFp32Buf_.Get<float>();
    ToFp32(gateFp32, gateIn, numStreams);
    ToFp32(outRowF, outIn, groupSize);
    gateQueue_.FreeTensor(gateIn);
    outRowQueue_.FreeTensor(outIn);

    LocalTensor<float> combined = combinedBuf_.Get<float>();
    LocalTensor<float> sq = sqBuf_.Get<float>();
    LocalTensor<float> sums = sumsBuf_.Get<float>();
    LocalTensor<float> acc = reduceAccBuf_.Get<float>();

    float gateVals[ROW_MAX_GATE_SCALARS];
    float invVals[ROW_MAX_GATE_SCALARS];

    if (allGatesRead_) {
      // One V->S drain for every gate scalar of this token.
      SyncVectorToScalar();
      for (uint32_t s = 0; s < numStreams; ++s) {
        gateVals[s] = gateFp32.GetValue(static_cast<int32_t>(s));
      }
      SyncScalarToVector();
    }

    for (uint32_t chunkStart = 0; chunkStart < numStreams; chunkStart += sc_) {
      const uint32_t curSC = MinU32(sc_, numStreams - chunkStart);
      const uint32_t wc = curSC * groupSize;
      const uint64_t unitBase =
          resTokenBase + static_cast<uint64_t>(chunkStart) * groupSize;

      if (!allGatesRead_) {
        // S above the scalar batch capacity: one drain per chunk batch.
        SyncVectorToScalar();
        for (uint32_t i = 0; i < curSC; ++i) {
          gateVals[i] = gateFp32.GetValue(static_cast<int32_t>(chunkStart + i));
        }
        SyncScalarToVector();
      }

      if (groupAligned_) {
        // ---- one residual transfer for the whole stream batch ----
        LocalTensor<T> res = inResQueue_.DeQue<T>();
        // The next batch is the next stream chunk of this token, or the first
        // chunk of the next token: keeping the queue fed across the token
        // boundary removes the bubble at the end of every token.
        const uint32_t nextStart = chunkStart + sc_;
        bool hasNextRes = nextStart < numStreams;
        uint64_t nextResBase =
            resTokenBase + static_cast<uint64_t>(nextStart) * groupSize;
        uint32_t nextResCount =
            hasNextRes ? MinU32(sc_, numStreams - nextStart) : 0U;
        if (!hasNextRes && hasNextToken) {
          hasNextRes = true;
          nextResBase = (token + 1U) * static_cast<uint64_t>(numStreams) *
                        groupSize;
          nextResCount = MinU32(sc_, numStreams);
        }
        if (doubleBuffer_ && hasNextRes) {
          LocalTensor<T> nextRes = inResQueue_.AllocTensor<T>();
          CopyInPad(nextRes, residualGm_, nextResBase,
                    nextResCount * groupSize);
          inResQueue_.EnQue(nextRes);
        }
        ToFp32(combined, res, wc);
        inResQueue_.FreeTensor(res);
        if (!doubleBuffer_ && hasNextRes) {
          LocalTensor<T> nextRes = inResQueue_.AllocTensor<T>();
          CopyInPad(nextRes, residualGm_, nextResBase,
                    nextResCount * groupSize);
          inResQueue_.EnQue(nextRes);
        }

        // ---- combined[i * G] = residual + gate_i * output ----
        for (uint32_t i = 0; i < curSC; ++i) {
          const uint32_t gi = allGatesRead_ ? (chunkStart + i) : i;
          CombineStream(combined, static_cast<int32_t>(i * groupSize), outRowF,
                        gateVals[gi], sq);
        }

        // ---- per-stream sum of squares, one accumulator reused ----
        for (uint32_t i = 0; i < curSC; ++i) {
          ZeroReduceAcc(acc);
          for (uint32_t off = 0; off < groupSize; off += sqChunk_) {
            const uint32_t n = MinU32(sqChunk_, groupSize - off);
            const int32_t src = static_cast<int32_t>(i * groupSize + off);
            if constexpr (std::is_same_v<T, float>) {
              // FP32 inputs are unbounded: scale before squaring so the
              // unscaled square itself cannot overflow (x=2e19 squares past
              // FLT_MAX). sum = Σ(x/G)^2, so mean = sum * G.
              Muls(sq, combined[src], invGroupSize_,
                   static_cast<int32_t>(n));
              PipeBarrier<PIPE_V>();
              Mul(sq, sq, sq, static_cast<int32_t>(n));
              PipeBarrier<PIPE_V>();
            } else {
              Mul(sq, combined[src], combined[src],
                  static_cast<int32_t>(n));
              PipeBarrier<PIPE_V>();
            }
            AccumulateToReduceAcc(acc, sq, n);
          }
          ReduceAccToScalar(sums[static_cast<int32_t>(i * ROW_SUM_SLOT_FLOATS)],
                            acc);
        }
      } else {
        // ---- unaligned G: pass 1 keeps every vector base aligned ----
        for (uint32_t i = 0; i < curSC; ++i) {
          const uint32_t gi = allGatesRead_ ? (chunkStart + i) : i;
          const uint64_t streamBase =
              unitBase + static_cast<uint64_t>(i) * groupSize;
          LocalTensor<T> resT = inResQueue_.AllocTensor<T>();
          CopyInPad(resT, residualGm_, streamBase, groupSize);
          inResQueue_.EnQue(resT);
          LocalTensor<T> res = inResQueue_.DeQue<T>();
          ToFp32(combined, res, groupSize);
          inResQueue_.FreeTensor(res);

          CombineStream(combined, 0, outRowF, gateVals[gi], sq);

          ZeroReduceAcc(acc);
          for (uint32_t off = 0; off < groupSize; off += sqChunk_) {
            const uint32_t n = MinU32(sqChunk_, groupSize - off);
            const int32_t src = static_cast<int32_t>(off);
            if constexpr (std::is_same_v<T, float>) {
              // FP32 inputs are unbounded: scale before squaring so the
              // unscaled square itself cannot overflow (x=2e19 squares past
              // FLT_MAX). sum = Σ(x/G)^2, so mean = sum * G.
              Muls(sq, combined[src], invGroupSize_,
                   static_cast<int32_t>(n));
              PipeBarrier<PIPE_V>();
              Mul(sq, sq, sq, static_cast<int32_t>(n));
              PipeBarrier<PIPE_V>();
            } else {
              Mul(sq, combined[src], combined[src],
                  static_cast<int32_t>(n));
              PipeBarrier<PIPE_V>();
            }
            AccumulateToReduceAcc(acc, sq, n);
          }
          ReduceAccToScalar(sums[static_cast<int32_t>(i * ROW_SUM_SLOT_FLOATS)],
                            acc);

          LocalTensor<T> resOut = outQueue_.AllocTensor<T>();
          FromFp32(resOut, combined, groupSize);
          outQueue_.EnQue(resOut);
          LocalTensor<T> ready = outQueue_.DeQue<T>();
          CopyOutPad(residualOutGm_, streamBase, ready, groupSize);
          outQueue_.FreeTensor(ready);
        }
      }

      // ---- one V->S drain for all sums of this chunk ----
      SyncVectorToScalar();
      for (uint32_t i = 0; i < curSC; ++i) {
        const float sum =
            sums.GetValue(static_cast<int32_t>(i * ROW_SUM_SLOT_FLOATS));
        const float mean = std::is_same_v<T, float>
            ? sum * static_cast<float>(static_cast<int32_t>(groupSize_))
            : sum * invGroupSize_;
        invVals[i] = 1.0f / sqrt(mean + epsilon_);
      }
      SyncScalarToVector();

      if (groupAligned_) {
        // ---- residual_out: one transfer for the whole stream batch ----
        LocalTensor<T> resOut = outQueue_.AllocTensor<T>();
        FromFp32(resOut, combined, wc);
        outQueue_.EnQue(resOut);
        LocalTensor<T> ready = outQueue_.DeQue<T>();
        CopyOutPad(residualOutGm_, unitBase, ready, wc);
        outQueue_.FreeTensor(ready);

        // ---- normed: gamma and inv applied in place, then one transfer ----
        for (uint32_t i = 0; i < curSC; ++i) {
          ScaleStream(combined, static_cast<int32_t>(i * groupSize),
                      chunkStart + i, invVals[i], sq);
        }

        LocalTensor<T> normOut = outQueue_.AllocTensor<T>();
        FromFp32(normOut, combined, wc);
        outQueue_.EnQue(normOut);
        LocalTensor<T> normReady = outQueue_.DeQue<T>();
        CopyOutPad(normedGm_, unitBase, normReady, wc);
        outQueue_.FreeTensor(normReady);
      } else {
        // ---- unaligned G: pass 2 rebuilds combined, then writes normed ----
        for (uint32_t i = 0; i < curSC; ++i) {
          const uint32_t gi = allGatesRead_ ? (chunkStart + i) : i;
          const uint64_t streamBase =
              unitBase + static_cast<uint64_t>(i) * groupSize;
          LocalTensor<T> resT = inResQueue_.AllocTensor<T>();
          CopyInPad(resT, residualGm_, streamBase, groupSize);
          inResQueue_.EnQue(resT);
          LocalTensor<T> res = inResQueue_.DeQue<T>();
          ToFp32(combined, res, groupSize);
          inResQueue_.FreeTensor(res);

          CombineStream(combined, 0, outRowF, gateVals[gi], sq);

          ScaleStream(combined, 0, chunkStart + i, invVals[i], sq);

          LocalTensor<T> normOut = outQueue_.AllocTensor<T>();
          FromFp32(normOut, combined, groupSize);
          outQueue_.EnQue(normOut);
          LocalTensor<T> ready = outQueue_.DeQue<T>();
          CopyOutPad(normedGm_, streamBase, ready, groupSize);
          outQueue_.FreeTensor(ready);
        }
      }
    }
  }

  TPipe* pipe_ = nullptr;
  TQue<TPosition::VECIN, 2> inResQueue_;
  TQue<TPosition::VECOUT, 2> outQueue_;
  TQue<TPosition::VECIN, 2> outRowQueue_;
  TQue<TPosition::VECIN, 2> gateQueue_;
  TQue<TPosition::VECIN, 1> weightQueue_;
  TQue<TPosition::VECIN, 1> gammaQueue_;
  TBuf<TPosition::VECCALC> combinedBuf_;
  TBuf<TPosition::VECCALC> sqBuf_;
  TBuf<TPosition::VECCALC> outRowFp32Buf_;
  TBuf<TPosition::VECCALC> gateFp32Buf_;
  TBuf<TPosition::VECCALC> sumsBuf_;
  TBuf<TPosition::VECCALC> reduceAccBuf_;

  GlobalTensor<T> residualGm_;
  GlobalTensor<T> outputGm_;
  GlobalTensor<T> gateGm_;
  GlobalTensor<T> weightGm_;
  GlobalTensor<T> normedGm_;
  GlobalTensor<T> residualOutGm_;

  LocalTensor<T> weightLocal_;
  uint64_t numTokens_ = 0;
  uint64_t width_ = 0;
  uint64_t tokensPerCore_ = 0;
  uint64_t firstToken_ = 0;
  uint64_t tokenCount_ = 0;
  uint32_t numStreams_ = 0;
  uint32_t groupSize_ = 0;
  uint32_t weightResident_ = 0;
  bool doubleBuffer_ = false;
  uint32_t addGammaOffset_ = 0;
  uint32_t sc_ = 1;
  uint32_t sqChunk_ = 1;
  float epsilon_ = 0.0f;
  float invGroupSize_ = 0.0f;
  bool allGatesRead_ = true;
  bool groupAligned_ = false;
  bool rowPrefetch_ = false;
};

}  // namespace Fgigr

#endif  // FUSED_GATED_INJECT_GROUP_RMS_NORM_ROW_H_
