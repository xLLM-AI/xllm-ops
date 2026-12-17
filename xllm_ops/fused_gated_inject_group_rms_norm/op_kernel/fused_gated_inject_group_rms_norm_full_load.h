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

#ifndef FUSED_GATED_INJECT_GROUP_RMS_NORM_FULL_LOAD_H
#define FUSED_GATED_INJECT_GROUP_RMS_NORM_FULL_LOAD_H

#include <type_traits>
#include "fused_gated_inject_group_rms_norm_common.h"

namespace FusedGatedInjectGroupRmsNormKernel {

template <typename T, uint32_t WEIGHT_MODE>
class KernelFullLoad : public KernelBase<T> {
public:
    using Base = KernelBase<T>;
    using Base::IS_FLOAT;
    static constexpr bool HIGH_PREC_RMS = !std::is_same_v<T, bfloat16_t>;
    static constexpr bool W_FP32_RES = (WEIGHT_MODE == 0U);
    static constexpr bool W_RAW_RES = (WEIGHT_MODE == 1U);
    static constexpr bool W_STREAM = (WEIGHT_MODE == 2U);

    __aicore__ inline KernelFullLoad() = default;

    __aicore__ inline void Init(GM_ADDR residual, GM_ADDR output, GM_ADDR gate, GM_ADDR weight,
        GM_ADDR normed, GM_ADDR residualOut, const FusedGatedInjectGroupRmsNormTilingData& tiling,
        AscendC::TPipe* pipe)
    {
        this->InitCommon(residual, output, gate, weight, normed, residualOut, tiling, pipe);
        InitBuffers();
    }

    __aicore__ inline void Process()
    {
        if (this->taskCount_ == 0U || this->tiling_.numTokens == 0U || this->tiling_.numStreams == 0U) {
            return;
        }
        if constexpr (W_FP32_RES) {
            PreloadGammaFp32();
        } else if constexpr (W_RAW_RES) {
            PreloadWeightRaw();
        }
        if constexpr (W_STREAM) {
            ProcessStreaming();
        } else {
            ProcessResident();
        }
    }

private:
    struct HotCtx {
        uint32_t g;
        uint32_t ag;
        uint32_t isAligned;
        uint32_t addGammaOffset;
        float invGroupSize;
        float epsilon;
        AscendC::LocalTensor<float> combFp32;
        AscendC::LocalTensor<float> tmpFp32;
        AscendC::LocalTensor<float> reduceWork;
        AscendC::LocalTensor<float> brcbBuf;
        AscendC::LocalTensor<float> scalarOut;
        AscendC::LocalTensor<float> oneBuf;
    };

    __aicore__ inline void InitBuffers()
    {
        const uint32_t rawBytes = this->tiling_.alignedGroupSize * static_cast<uint32_t>(sizeof(T));
        const uint32_t fp32Bytes = this->tiling_.alignedGroupSize * static_cast<uint32_t>(sizeof(float));
        const uint32_t db = (this->tiling_.dbFactor >= 2U) ? 2U : 1U;
        this->InitCommonSmallBufs(fp32Bytes);
        this->pipe_->InitBuffer(inResQue_, db, rawBytes);
        this->pipe_->InitBuffer(outResQue_, db, rawBytes);
        this->pipe_->InitBuffer(outNormQue_, db, rawBytes);
        if constexpr (!IS_FLOAT || W_STREAM) {
            this->pipe_->InitBuffer(outFp32Buf_, fp32Bytes);
        }
        if constexpr (W_FP32_RES || W_RAW_RES) {
            this->pipe_->InitBuffer(inOutQue_, db, rawBytes);
        }
        if constexpr (W_FP32_RES) {
            this->pipe_->InitBuffer(gammaFp32Buf_, this->tiling_.numStreams * fp32Bytes);
        }
        if constexpr (W_RAW_RES) {
            this->pipe_->InitBuffer(weightRawBuf_, this->tiling_.numStreams * rawBytes);
        }
        if constexpr (W_STREAM) {
            this->pipe_->InitBuffer(inWeightQue_, 1, rawBytes);
        }
    }

    __aicore__ inline void PreloadGammaFp32()
    {
        if constexpr (W_FP32_RES) {
            auto gammaAll = gammaFp32Buf_.Get<float>();
            const uint32_t g = this->tiling_.groupSize;
            const uint32_t ag = this->tiling_.alignedGroupSize;
            const uint32_t nStreams = this->tiling_.numStreams;
            if constexpr (IS_FLOAT) {
                for (uint32_t h = 0U; h < nStreams; ++h) {
                    CopyGmToUb(gammaAll[h * ag], this->weightGm_[static_cast<uint64_t>(h) * g],
                        g, ag, this->tiling_.isAligned);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
            } else {
                for (uint32_t h = 0U; h < nStreams; ++h) {
                    auto wIn = inResQue_.template AllocTensor<T>();
                    CopyGmToUb(wIn, this->weightGm_[static_cast<uint64_t>(h) * g], g, ag, this->tiling_.isAligned);
                    inResQue_.EnQue(wIn);
                    auto wReady = inResQue_.template DeQue<T>();
                    AscendC::Cast(gammaAll[h * ag], wReady, AscendC::RoundMode::CAST_NONE, ag);
                    inResQue_.FreeTensor(wReady);
                }
            }
            if (this->tiling_.addGammaOffset != 0U) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(gammaAll, gammaAll, 1.0f, static_cast<int32_t>(nStreams * ag));
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void PreloadWeightRaw()
    {
        if constexpr (W_RAW_RES) {
            auto wAll = weightRawBuf_.Get<T>();
            const uint32_t g = this->tiling_.groupSize;
            const uint32_t ag = this->tiling_.alignedGroupSize;
            for (uint32_t h = 0U; h < this->tiling_.numStreams; ++h) {
                CopyGmToUb(wAll[h * ag], this->weightGm_[static_cast<uint64_t>(h) * g],
                    g, ag, this->tiling_.isAligned);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
        }
    }

    __aicore__ inline void LoadGateBatchIfNeeded(uint32_t localT, uint32_t& batchStart)
    {
        const uint32_t batchLimit = (this->tiling_.gateBatchTokens > 0U) ? this->tiling_.gateBatchTokens : 1U;
        const bool needLoad = (localT == 0U || localT >= batchStart + batchLimit);
        if (needLoad) {
            if (localT != 0U) {
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID4);
                if constexpr (!IS_FLOAT) {
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
                }
            }
            batchStart = localT;
            const uint32_t remain = this->taskCount_ - localT;
            const uint32_t curBatch = (remain < batchLimit) ? remain : batchLimit;
            auto gateFp32 = this->gateFp32Buf_.template Get<float>();
            const uint64_t offset = static_cast<uint64_t>(this->taskStart_ + localT) * this->tiling_.numStreams;
            const uint32_t count = curBatch * this->tiling_.numStreams;
            if constexpr (IS_FLOAT) {
                LoadGateSlice<T>(gateFp32, gateFp32, this->gateGm_, offset, count);
            } else {
                auto gateRaw = this->gateRawBuf_.template Get<T>();
                LoadGateSlice<T>(gateFp32, gateRaw, this->gateGm_, offset, count);
            }
        }
    }

    __aicore__ inline HotCtx BuildHotCtx()
    {
        auto reduceAux = this->reduceAuxBuf_.template Get<float>();
        HotCtx ctx{};
        ctx.g = this->tiling_.groupSize;
        ctx.ag = this->tiling_.alignedGroupSize;
        ctx.isAligned = this->tiling_.isAligned;
        ctx.addGammaOffset = this->tiling_.addGammaOffset;
        ctx.invGroupSize = this->tiling_.invGroupSize;
        ctx.epsilon = this->tiling_.epsilon;
        ctx.combFp32 = this->combFp32Buf_.template Get<float>();
        ctx.tmpFp32 = this->tmpFp32Buf_.template Get<float>();
        ctx.reduceWork = this->reduceWorkBuf_.template Get<float>();
        ctx.brcbBuf = ctx.reduceWork;
        ctx.scalarOut = reduceAux[2U * FP32_BLK_ELEMS];
        ctx.oneBuf = reduceAux[3U * FP32_BLK_ELEMS];
        return ctx;
    }

    __aicore__ inline void ApplyGammaAndEmitNorm(
        const HotCtx& ctx, uint32_t h, uint64_t globalRowIdx)
    {
        if constexpr (W_FP32_RES) {
            auto gammaH = gammaFp32Buf_.Get<float>()[h * ctx.ag];
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(ctx.combFp32, ctx.combFp32, gammaH, ctx.ag);
        } else if constexpr (W_RAW_RES) {
            auto wRawH = weightRawBuf_.Get<T>()[h * ctx.ag];
            AscendC::Cast(ctx.tmpFp32, wRawH, AscendC::RoundMode::CAST_NONE, ctx.ag);
            if (ctx.addGammaOffset != 0U) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(ctx.tmpFp32, ctx.tmpFp32, 1.0f, static_cast<int32_t>(ctx.ag));
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(ctx.combFp32, ctx.combFp32, ctx.tmpFp32, ctx.ag);
        } else if constexpr (W_STREAM) {
            auto inW = inWeightQue_.template DeQue<T>();
            CastToFp32<T>(ctx.tmpFp32, inW, ctx.ag);
            inWeightQue_.FreeTensor(inW);
            if (ctx.addGammaOffset != 0U) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(ctx.tmpFp32, ctx.tmpFp32, 1.0f, static_cast<int32_t>(ctx.ag));
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(ctx.combFp32, ctx.combFp32, ctx.tmpFp32, ctx.ag);
        }
        AscendC::PipeBarrier<PIPE_V>();
        auto outNorm = outNormQue_.template AllocTensor<T>();
        CastFromFp32<T>(outNorm, ctx.combFp32, ctx.ag);
        outNormQue_.EnQue(outNorm);
        auto normReady = outNormQue_.template DeQue<T>();
        CopyUbToGm(this->normedGm_[globalRowIdx * ctx.g], normReady, ctx.g, ctx.ag, ctx.isAligned);
        outNormQue_.FreeTensor(normReady);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeAndEmitRow(const HotCtx& ctx, uint32_t h,
        uint64_t globalRowIdx, float alpha, const AscendC::LocalTensor<float>& outFp32)
    {
        auto inRes = inResQue_.template DeQue<T>();
        CastToFp32<T>(ctx.combFp32, inRes, ctx.ag);
        inResQue_.FreeTensor(inRes);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Axpy(ctx.combFp32, outFp32, alpha, ctx.ag);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(ctx.tmpFp32, ctx.combFp32, ctx.combFp32, ctx.g);
        auto outRes = outResQue_.template AllocTensor<T>();
        CastFromFp32<T>(outRes, ctx.combFp32, ctx.ag);
        outResQue_.EnQue(outRes);
        auto resReady = outResQue_.template DeQue<T>();
        CopyUbToGm(this->resOutGm_[globalRowIdx * ctx.g], resReady, ctx.g, ctx.ag, ctx.isAligned);
        outResQue_.FreeTensor(resReady);

        AscendC::PipeBarrier<PIPE_V>();
        ReduceSumFp32(ctx.scalarOut, ctx.reduceWork, ctx.tmpFp32, ctx.g);
        AscendC::PipeBarrier<PIPE_V>();
        ComputeInvRmsBroadcast<HIGH_PREC_RMS>(
            ctx.brcbBuf, ctx.scalarOut, ctx.oneBuf, ctx.invGroupSize, ctx.epsilon);
        AscendC::PipeBarrier<PIPE_V>();
        MulBroadcastBlock(ctx.combFp32, ctx.combFp32, ctx.brcbBuf, ctx.ag);
        ApplyGammaAndEmitNorm(ctx, h, globalRowIdx);
    }

    __aicore__ inline void PrefetchResidual(const HotCtx& ctx, uint64_t globalRowIdx)
    {
        auto nextRes = inResQue_.template AllocTensor<T>();
        CopyGmToUb(nextRes, this->resGm_[globalRowIdx * ctx.g], ctx.g, ctx.ag, ctx.isAligned);
        inResQue_.EnQue(nextRes);
    }

    __aicore__ inline void PrefetchOutput(const HotCtx& ctx, uint64_t globalTokenIdx)
    {
        if constexpr (W_FP32_RES || W_RAW_RES) {
            auto nextOut = inOutQue_.template AllocTensor<T>();
            CopyGmToUb(nextOut, this->outGm_[globalTokenIdx * ctx.g], ctx.g, ctx.ag, ctx.isAligned);
            inOutQue_.EnQue(nextOut);
        }
    }

    __aicore__ inline void ProcessResidentTokenStreams(const HotCtx& ctx, uint32_t t,
        uint32_t batchStart, uint64_t baseRow, uint64_t totalSteps,
        const AscendC::LocalTensor<float>& outFp32, const AscendC::LocalTensor<float>& gateFp32)
    {
        const uint32_t nStreams = this->tiling_.numStreams;
        for (uint32_t h = 0U; h < nStreams; ++h) {
            const uint64_t step = static_cast<uint64_t>(t) * nStreams + h;
            if (step + 1ULL < totalSteps) {
                PrefetchResidual(ctx, baseRow + step + 1ULL);
            }
            const float alpha = gateFp32.GetValue((t - batchStart) * nStreams + h);
            ComputeAndEmitRow(ctx, h, baseRow + step, alpha, outFp32);
        }
    }

    __aicore__ inline void ProcessResident()
    {
        if constexpr (W_FP32_RES || W_RAW_RES) {
            const HotCtx ctx = BuildHotCtx();
            const uint64_t totalSteps = static_cast<uint64_t>(this->taskCount_) * this->tiling_.numStreams;
            const uint64_t baseRow = static_cast<uint64_t>(this->taskStart_) * this->tiling_.numStreams;
            auto gateFp32 = this->gateFp32Buf_.template Get<float>();

            PrefetchOutput(ctx, this->taskStart_);
            PrefetchResidual(ctx, baseRow);
            uint32_t batchStart = 0U;
            for (uint32_t t = 0U; t < this->taskCount_; ++t) {
                LoadGateBatchIfNeeded(t, batchStart);
                auto inOut = inOutQue_.template DeQue<T>();
                if constexpr (!IS_FLOAT) {
                    auto outFp32 = outFp32Buf_.Get<float>();
                    AscendC::Cast(outFp32, inOut, AscendC::RoundMode::CAST_NONE, ctx.ag);
                    inOutQue_.FreeTensor(inOut);
                    AscendC::PipeBarrier<PIPE_V>();
                    if (t + 1U < this->taskCount_) {
                        PrefetchOutput(ctx, static_cast<uint64_t>(this->taskStart_ + t + 1U));
                    }
                    ProcessResidentTokenStreams(ctx, t, batchStart, baseRow, totalSteps, outFp32, gateFp32);
                } else {
                    if (t + 1U < this->taskCount_) {
                        PrefetchOutput(ctx, static_cast<uint64_t>(this->taskStart_ + t + 1U));
                    }
                    ProcessResidentTokenStreams(ctx, t, batchStart, baseRow, totalSteps, inOut, gateFp32);
                    inOutQue_.FreeTensor(inOut);
                }
            }
        }
    }

    __aicore__ inline float LoadStreamInputs(const HotCtx& ctx, uint64_t tokenIdx, uint32_t streamIdx,
        uint64_t globalRowIdx, bool loadOutput)
    {
        if constexpr (W_STREAM) {
            auto outFp32 = outFp32Buf_.Get<float>();
            auto gateFp32 = this->gateFp32Buf_.template Get<float>();
            if (loadOutput) {
                auto tmpOut = inWeightQue_.template AllocTensor<T>();
                CopyGmToUb(tmpOut, this->outGm_[tokenIdx * ctx.g], ctx.g, ctx.ag, ctx.isAligned);
                inWeightQue_.EnQue(tmpOut);
                auto readyOut = inWeightQue_.template DeQue<T>();
                CastToFp32<T>(outFp32, readyOut, ctx.ag);
                inWeightQue_.FreeTensor(readyOut);
                AscendC::PipeBarrier<PIPE_V>();
            }
            auto inRes = inResQue_.template AllocTensor<T>();
            CopyGmToUb(inRes, this->resGm_[globalRowIdx * ctx.g], ctx.g, ctx.ag, ctx.isAligned);
            inResQue_.EnQue(inRes);
            auto inW = inWeightQue_.template AllocTensor<T>();
            CopyGmToUb(inW, this->weightGm_[static_cast<uint64_t>(streamIdx) * ctx.g],
                ctx.g, ctx.ag, ctx.isAligned);
            inWeightQue_.EnQue(inW);
            if constexpr (IS_FLOAT) {
                LoadGateSlice<T>(gateFp32, gateFp32, this->gateGm_, globalRowIdx, 1U);
            } else {
                LoadGateSlice<T>(gateFp32, this->gateRawBuf_.template Get<T>(), this->gateGm_, globalRowIdx, 1U);
            }
            const float alpha = gateFp32.GetValue(0);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID4);
            return alpha;
        }
        return 0.0f;
    }

    __aicore__ inline void ProcessStreamRow(
        const HotCtx& ctx, uint64_t tokenIdx, uint32_t streamIdx, bool loadOutput)
    {
        if constexpr (W_STREAM) {
            const uint64_t globalRowIdx = tokenIdx * this->tiling_.numStreams + streamIdx;
            const float alpha = LoadStreamInputs(ctx, tokenIdx, streamIdx, globalRowIdx, loadOutput);
            ComputeAndEmitRow(ctx, streamIdx, globalRowIdx, alpha, outFp32Buf_.Get<float>());
        }
    }

    __aicore__ inline void ProcessStreaming()
    {
        if constexpr (W_STREAM) {
            const HotCtx ctx = BuildHotCtx();
            const uint32_t nStreams = this->tiling_.numStreams;
            if (nStreams == 0U) {
                return;
            }
            if (this->tiling_.splitMode != 0U) {
                uint64_t cachedToken = UINT64_MAX;
                for (uint32_t i = 0U; i < this->taskCount_; ++i) {
                    const uint64_t row = static_cast<uint64_t>(this->taskStart_ + i);
                    const uint64_t tokenIdx = row / nStreams;
                    const uint32_t streamIdx = static_cast<uint32_t>(row % nStreams);
                    ProcessStreamRow(ctx, tokenIdx, streamIdx, tokenIdx != cachedToken);
                    cachedToken = tokenIdx;
                }
            } else {
                for (uint32_t t = 0U; t < this->taskCount_; ++t) {
                    const uint64_t tokenIdx = static_cast<uint64_t>(this->taskStart_ + t);
                    for (uint32_t h = 0U; h < nStreams; ++h) {
                        ProcessStreamRow(ctx, tokenIdx, h, h == 0U);
                    }
                }
            }
        }
    }

    AscendC::TQue<AscendC::TPosition::VECIN, 2> inResQue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> inOutQue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inWeightQue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> outResQue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> outNormQue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outFp32Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gammaFp32Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> weightRawBuf_;
};

} // namespace FusedGatedInjectGroupRmsNormKernel

#endif // FUSED_GATED_INJECT_GROUP_RMS_NORM_FULL_LOAD_H
