#ifndef CAUSAL_CONV1D_FUSED_GDN_H
#define CAUSAL_CONV1D_FUSED_GDN_H

namespace NsCausalConv1d {

namespace FusedGdnDetail {

constexpr int32_t kMaxHv = 64;

template <typename U>
__aicore__ inline void GmToUb(const LocalTensor<U>& dst, const GlobalTensor<U>& src, int64_t offset, int64_t count)
{
    DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(U)), 0, 0, 0};
    DataCopyPadExtParams<U> pad{false, 0, 0, static_cast<U>(0)};
    DataCopyPad(dst, src[offset], params, pad);
}

template <typename U>
__aicore__ inline void UbToGm(const GlobalTensor<U>& dst, const LocalTensor<U>& src, int64_t offset, int64_t count)
{
    DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(U)), 0, 0, 0};
    DataCopyPad(dst[offset], src, params);
}

template <typename U>
__aicore__ inline void ToFloat(const LocalTensor<float>& dst, const LocalTensor<U>& src, int64_t count)
{
    if constexpr (IsSameType<U, float>::value) {
        const int64_t copyCount = (count + 7) & ~static_cast<int64_t>(7);
        if (copyCount > 0) {
            DataCopy(dst, src, copyCount);
        }
    } else {
        Cast(dst, src, RoundMode::CAST_NONE, count);
    }
}

template <typename U>
__aicore__ inline void FromFloat(const LocalTensor<U>& dst, const LocalTensor<float>& src, int64_t count)
{
    if constexpr (IsSameType<U, float>::value) {
        const int64_t copyCount = (count + 7) & ~static_cast<int64_t>(7);
        if (copyCount > 0) {
            DataCopy(dst, src, copyCount);
        }
    } else {
        Cast(dst, src, RoundMode::CAST_RINT, count);
    }
}

} // namespace FusedGdnDetail

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::SetFusedGdn(
    GM_ADDR cuSeqlens, GM_ADDR readIndices, GM_ADDR writeIndices, GM_ADDR initialState,
    GM_ADDR qOut, GM_ADDR kOut, GM_ADDR vOut, GM_ADDR gOut, GM_ADDR betaOut,
    GM_ADDR a, GM_ADDR b, GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR cacheOut,
    int64_t keyDim, int64_t valueDim, int64_t numHeads, int64_t cacheStride,
    int64_t cacheColOffset, bool computeGate, GM_ADDR workspace)
{
    this->fusedGdn_ = true;
    this->fusedComputeGate_ = computeGate;
    this->fusedGateParamsLoaded_ = false;
    this->cacheStride_ = cacheStride;
    this->cacheColOffset_ = cacheColOffset;
    this->fusedKeyDim_ = static_cast<int32_t>(keyDim);
    this->fusedValueDim_ = static_cast<int32_t>(valueDim);
    this->fusedNumHeads_ = static_cast<int32_t>(numHeads);

    this->targetCuSeqlensGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cuSeqlens));
    this->targetReadIndicesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(readIndices));
    this->targetWriteIndicesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(writeIndices));
    this->targetInitialStateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(initialState));
    this->fusedQOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qOut));
    this->fusedKOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kOut));
    this->fusedVOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vOut));
    this->fusedGOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gOut));
    this->fusedBetaOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(betaOut));
    this->fusedAGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(a));
    this->fusedBGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(b));
    this->fusedALogGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aLog));
    this->fusedDtBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dtBias));
    this->convStatesOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(cacheOut));

    // Target cache layout: the shared FN snapshot uses [slots, hist, cacheStride]
    // with cacheColOffset, not the packed [slots, hist, dim] layout.
    if (this->tilingData_->hasInitStateWorkspace != 0 && workspace != nullptr) {
        const uint64_t syncElems =
            static_cast<uint64_t>(GetBlockNum()) * INIT_STATE_SYNCALL_NEED_SIZE;
        const uint64_t syncBytes = syncElems * sizeof(int32_t);
        const uint64_t workspaceElems = static_cast<uint64_t>(this->tilingData_->numCacheLines) *
                                        this->tilingData_->stateLen * cacheStride;
        this->initStateSyncGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace), syncElems);
        auto* workspaceBytes = reinterpret_cast<__gm__ uint8_t*>(workspace);
        this->initStateWorkspaceGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T*>(workspaceBytes + syncBytes), workspaceElems);
    }

    this->pipe.InitBuffer(this->fusedGateInBuf,
                          static_cast<uint32_t>(4 * FusedGdnDetail::kMaxHv * sizeof(T)));
    this->pipe.InitBuffer(this->fusedGateCalcBuf,
                          static_cast<uint32_t>(8 * FusedGdnDetail::kMaxHv * sizeof(float)));
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::WriteFusedGdnOutput(const LocalTensor<T>& outSlot, int32_t tokenIdx,
                                                                int32_t channelStart, int32_t baseDim)
{
    const int32_t keyDim = this->fusedKeyDim_;
    const int32_t valueDim = this->fusedValueDim_;
    const int32_t channelEnd = channelStart + baseDim;
    const int32_t segStart[3] = {0, keyDim, 2 * keyDim};
    const int32_t segDim[3] = {keyDim, keyDim, valueDim};

    for (int32_t s = 0; s < 3; ++s) {
        const int32_t segEnd = segStart[s] + segDim[s];
        const int32_t lo = (segStart[s] > channelStart) ? segStart[s] : channelStart;
        const int32_t hi = (segEnd < channelEnd) ? segEnd : channelEnd;
        if (hi <= lo) {
            continue;
        }
        const int32_t localOff = lo - channelStart;
        const int32_t len = hi - lo;
        const int64_t outOff = static_cast<int64_t>(tokenIdx) * segDim[s] + (lo - segStart[s]);
        if (s == 0) {
            DataCopy(this->fusedQOutGm_[outOff], outSlot[localOff], len);
        } else if (s == 1) {
            DataCopy(this->fusedKOutGm_[outOff], outSlot[localOff], len);
        } else {
            DataCopy(this->fusedVOutGm_[outOff], outSlot[localOff], len);
        }
    }

    if (channelStart != 0 || !this->fusedComputeGate_) {
        return;
    }

    const int32_t numHeads = this->fusedNumHeads_;
    LocalTensor<T> gateIn = this->fusedGateInBuf.template Get<T>();
    LocalTensor<T> aT = gateIn[0];
    LocalTensor<T> bT = gateIn[FusedGdnDetail::kMaxHv];
    LocalTensor<T> gT = gateIn[2 * FusedGdnDetail::kMaxHv];
    LocalTensor<T> betaT = gateIn[3 * FusedGdnDetail::kMaxHv];

    LocalTensor<float> gateCalc = this->fusedGateCalcBuf.template Get<float>();
    LocalTensor<float> aF = gateCalc[0];
    LocalTensor<float> bF = gateCalc[FusedGdnDetail::kMaxHv];
    LocalTensor<float> aLogF = gateCalc[2 * FusedGdnDetail::kMaxHv];
    LocalTensor<float> dtBiasF = gateCalc[3 * FusedGdnDetail::kMaxHv];
    LocalTensor<float> gF = gateCalc[4 * FusedGdnDetail::kMaxHv];
    LocalTensor<float> betaF = gateCalc[5 * FusedGdnDetail::kMaxHv];
    LocalTensor<float> tmp1F = gateCalc[6 * FusedGdnDetail::kMaxHv];
    LocalTensor<float> tmp2F = gateCalc[7 * FusedGdnDetail::kMaxHv];

    if (!this->fusedGateParamsLoaded_) {
        FusedGdnDetail::GmToUb(aLogF, this->fusedALogGm_, 0, numHeads);
        FusedGdnDetail::GmToUb(dtBiasF, this->fusedDtBiasGm_, 0, numHeads);
        this->fusedGateParamsLoaded_ = true;
    }

    FusedGdnDetail::GmToUb(aT, this->fusedAGm_, static_cast<int64_t>(tokenIdx) * numHeads, numHeads);
    FusedGdnDetail::GmToUb(bT, this->fusedBGm_, static_cast<int64_t>(tokenIdx) * numHeads, numHeads);
    PipeBarrier<PIPE_ALL>();

    FusedGdnDetail::ToFloat(aF, aT, numHeads);
    FusedGdnDetail::ToFloat(bF, bT, numHeads);
    PipeBarrier<PIPE_V>();

    // g = -exp(a_log) * (max(x, 0) + log1p(exp(-|x|))), x = a + dt_bias.
    // Native Ln(1 + t) loses every mantissa bit once 1 + t rounds to 1 (t < 1e-7),
    // which zeroes the extreme negative tail (e.g. a=-20, dt_bias=0, a_log=20).
    // Blend to the asymptotic log1p(t) ~= t with weight exp(-1e5*t): the weight is
    // negligible for t >= 1e-4 where Ln(1 + t) is accurate, and keeps log1p below
    // 0.6% relative error down to t -> 0 (bf16/fp16/fp32 tolerances are 10%/5%/1%).
    Sigmoid(betaF, bF, numHeads);
    PipeBarrier<PIPE_V>();
    Add(aF, aF, dtBiasF, numHeads);
    PipeBarrier<PIPE_V>();
    Abs(tmp1F, aF, numHeads);
    PipeBarrier<PIPE_V>();
    Muls(tmp1F, tmp1F, -1.0f, numHeads);
    PipeBarrier<PIPE_V>();
    Exp(tmp1F, tmp1F, numHeads);
    PipeBarrier<PIPE_V>();
    Adds(tmp2F, tmp1F, 1.0f, numHeads);
    PipeBarrier<PIPE_V>();
    Ln(tmp2F, tmp2F, numHeads);
    PipeBarrier<PIPE_V>();
    Maxs(gF, aF, 0.0f, numHeads);
    PipeBarrier<PIPE_V>();
    Exp(bF, aLogF, numHeads);
    PipeBarrier<PIPE_V>();
    Sub(aF, tmp1F, tmp2F, numHeads);
    PipeBarrier<PIPE_V>();
    Muls(tmp1F, tmp1F, -1.0e5f, numHeads);
    PipeBarrier<PIPE_V>();
    Exp(tmp1F, tmp1F, numHeads);
    PipeBarrier<PIPE_V>();
    Mul(aF, aF, tmp1F, numHeads);
    PipeBarrier<PIPE_V>();
    Add(aF, aF, tmp2F, numHeads);
    PipeBarrier<PIPE_V>();
    Add(aF, aF, gF, numHeads);
    PipeBarrier<PIPE_V>();
    Muls(bF, bF, -1.0f, numHeads);
    PipeBarrier<PIPE_V>();
    Mul(gF, bF, aF, numHeads);
    PipeBarrier<PIPE_V>();

    FusedGdnDetail::FromFloat(gT, gF, numHeads);
    FusedGdnDetail::FromFloat(betaT, betaF, numHeads);
    PipeBarrier<PIPE_ALL>();

    FusedGdnDetail::UbToGm(this->fusedGOutGm_, gT, static_cast<int64_t>(tokenIdx) * numHeads, numHeads);
    FusedGdnDetail::UbToGm(this->fusedBetaOutGm_, betaT, static_cast<int64_t>(tokenIdx) * numHeads, numHeads);
    PipeBarrier<PIPE_ALL>();
}

} // namespace NsCausalConv1d

#endif // CAUSAL_CONV1D_FUSED_GDN_H
