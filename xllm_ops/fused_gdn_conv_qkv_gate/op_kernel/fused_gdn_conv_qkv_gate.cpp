#include "kernel_operator.h"
#include "fused_gdn_conv_qkv_gate_tiling_data.h"

#ifdef DTYPE_Y
#undef DTYPE_Y
#endif
#define DTYPE_Y bfloat16_t
#define CAUSAL_CONV1D_SKIP_TPL_REGISTRATION
#include "../../causal_conv1d/op_kernel/causal_conv1d_fn.h"
#include "../../causal_conv1d/op_kernel/causal_conv1d_update.h"

using namespace AscendC;

namespace {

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
        // Plain UB DataCopy rounds down to 32B blocks. Round up to 8 floats so tails
        // such as Hv=12 (48B) are copied completely; the padded UB segments are sized
        // for MAX_HV and the extra elements are ignored by the caller's count.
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
        // See ToFloat: round up to 32B so FP32 gate tails are fully copied.
        const int64_t copyCount = (count + 7) & ~static_cast<int64_t>(7);
        if (copyCount > 0) {
            DataCopy(dst, src, copyCount);
        }
    } else {
        Cast(dst, src, RoundMode::CAST_RINT, count);
    }
}

template <typename T>
__aicore__ inline void RunGeneric(
    GM_ADDR qkv, GM_ADDR conv_weight, GM_ADDR conv_cache, GM_ADDR cu_seqlens,
    GM_ADDR conv_read_indices, GM_ADDR conv_write_indices, GM_ADDR initial_state,
    GM_ADDR a, GM_ADDR b, GM_ADDR a_log, GM_ADDR dt_bias,
    GM_ADDR q_out, GM_ADDR k_out, GM_ADDR v_out, GM_ADDR g_out, GM_ADDR beta_out,
    GM_ADDR conv_cache_out, const FusedGdnConvQkvGateTilingData* tilingData)
{
    const int64_t dim = tilingData->dim;
    const int64_t kernelSize = tilingData->kernelSize;
    const int64_t hist = tilingData->hist;
    const int64_t cacheHist = tilingData->cacheHist;
    const int64_t cacheStride = tilingData->cacheStride;
    const int64_t cacheColOffset = tilingData->cacheColOffset;
    const int64_t batch = tilingData->batch;
    const int64_t baseDim = tilingData->baseDim;
    const int64_t baseDimCnt = tilingData->baseDimCnt;
    const int64_t keyDim = tilingData->keyDim;
    const int64_t valueDim = tilingData->valueDim;
    const int64_t numValueHeads = tilingData->numValueHeads;
    const int64_t computeGate = tilingData->computeGate;
    constexpr int64_t MAX_HV = 64;

    GlobalTensor<T> qkvGm;
    GlobalTensor<T> weightGm;
    GlobalTensor<T> cacheGm;
    GlobalTensor<T> cacheOutGm;
    GlobalTensor<T> qOutGm, kOutGm, vOutGm, gOutGm, betaOutGm;
    GlobalTensor<T> aGm, bGm;
    GlobalTensor<float> aLogGm, dtBiasGm;
    GlobalTensor<int32_t> cuGm, readGm, writeGm;
    GlobalTensor<uint8_t> initGm;
    qkvGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qkv));
    weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(conv_weight));
    cacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(conv_cache));
    cacheOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(conv_cache_out));
    qOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(q_out));
    kOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(k_out));
    vOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(v_out));
    gOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(g_out));
    betaOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(beta_out));
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(a));
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(b));
    aLogGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a_log));
    dtBiasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt_bias));
    cuGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cu_seqlens));
    readGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(conv_read_indices));
    writeGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(conv_write_indices));
    initGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(initial_state));

    TPipe pipe;
    TBuf<QuePosition::VECCALC> inBuf;
    TBuf<QuePosition::VECCALC> stageBuf;
    TBuf<QuePosition::VECCALC> calcBuf;
    const int64_t inSize = (3 * baseDim + 4 * MAX_HV) * sizeof(T);
    const int64_t stageSize = baseDim * sizeof(T);
    const int64_t calcSize = (2 * kernelSize * baseDim + 3 * baseDim + 12 * MAX_HV) * sizeof(float);
    pipe.InitBuffer(inBuf, inSize);
    pipe.InitBuffer(stageBuf, stageSize);
    pipe.InitBuffer(calcBuf, calcSize);

    LocalTensor<T> inT = inBuf.Get<T>();
    LocalTensor<T> qkvT = inT[0];
    LocalTensor<T> cacheT = inT[baseDim];
    LocalTensor<T> weightT = inT[2 * baseDim];
    LocalTensor<T> aT = inT[3 * baseDim];
    LocalTensor<T> bT = inT[3 * baseDim + MAX_HV];
    LocalTensor<T> gT = inT[3 * baseDim + 2 * MAX_HV];
    LocalTensor<T> betaT = inT[3 * baseDim + 3 * MAX_HV];
    LocalTensor<T> stageT = stageBuf.Get<T>();

    LocalTensor<float> calcF = calcBuf.Get<float>();
    LocalTensor<float> weightF = calcF[0];
    LocalTensor<float> ringF = calcF[kernelSize * baseDim];
    LocalTensor<float> accF = calcF[2 * kernelSize * baseDim];
    LocalTensor<float> outF = calcF[2 * kernelSize * baseDim + baseDim];
    LocalTensor<float> aF = calcF[2 * kernelSize * baseDim + 2 * baseDim];
    LocalTensor<float> bF = aF[MAX_HV];
    LocalTensor<float> aLogF = aF[2 * MAX_HV];
    LocalTensor<float> dtBiasF = aF[3 * MAX_HV];
    LocalTensor<float> gF = aF[4 * MAX_HV];
    LocalTensor<float> betaF = aF[5 * MAX_HV];
    LocalTensor<float> tmp1F = aF[6 * MAX_HV];
    LocalTensor<float> tmp2F = aF[7 * MAX_HV];

    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t blockNum = static_cast<int64_t>(GetBlockNum());
    const int64_t grid = batch * baseDimCnt;
    for (int64_t task = blockIdx; task < grid; task += blockNum) {
        const int64_t seq = task / baseDimCnt;
        const int64_t baseIdx = task % baseDimCnt;
        const int64_t seqStart = static_cast<int64_t>(cuGm.GetValue(seq));
        const int64_t seqEnd = static_cast<int64_t>(cuGm.GetValue(seq + 1));
        const int64_t seqLen = seqEnd - seqStart;
        if (seqLen <= 0) {
            continue;
        }
        const int64_t channelStart = baseIdx * baseDim;
        if (channelStart >= dim) {
            continue;
        }
        const int64_t curBaseDim = (channelStart + baseDim <= dim) ? baseDim : (dim - channelStart);
        const int64_t readIdx = static_cast<int64_t>(readGm.GetValue(seq));
        const int64_t writeIdx = static_cast<int64_t>(writeGm.GetValue(seq));
        const bool hasInit = initGm.GetValue(seq) != 0;

        const int64_t segStart[3] = {0, keyDim, 2 * keyDim};
        const int64_t segEnd[3] = {keyDim, 2 * keyDim, 2 * keyDim + valueDim};
        const int64_t segDim[3] = {keyDim, keyDim, valueDim};

        // Process Q/K/V channel segments independently. This keeps every UB source/dest
        // 32B aligned even when key_dim/value_dim are not 8/16-element aligned, and the
        // per-segment ring advance copies the rounded tail instead of dropping channels.
        for (int64_t s = 0; s < 3; ++s) {
            const int64_t lo = (segStart[s] > channelStart) ? segStart[s] : channelStart;
            const int64_t hi = (segEnd[s] < channelStart + curBaseDim) ? segEnd[s] :
                                                                        (channelStart + curBaseDim);
            if (hi <= lo) {
                continue;
            }
            const int64_t len = hi - lo;

            // weights: [K, dim], segment-local aligned rows
            for (int64_t k = 0; k < kernelSize; ++k) {
                GmToUb(weightT, weightGm, k * dim + lo, len);
                PipeBarrier<PIPE_ALL>();
                ToFloat(weightF[k * baseDim], weightT, len);
                PipeBarrier<PIPE_ALL>();
            }

            // prefix into ring rows [0, hist)
            for (int64_t row = 0; row < hist; ++row) {
                if (hasInit && readIdx >= 0) {
                    const int64_t cacheOffset = readIdx * cacheHist * cacheStride + row * cacheStride +
                                                cacheColOffset + lo;
                    GmToUb(cacheT, cacheGm, cacheOffset, len);
                    PipeBarrier<PIPE_ALL>();
                    ToFloat(ringF[row * baseDim], cacheT, len);
                    PipeBarrier<PIPE_ALL>();
                } else {
                    Duplicate(ringF[row * baseDim], 0.0f, len);
                    PipeBarrier<PIPE_ALL>();
                }
            }

            for (int64_t t = 0; t < seqLen; ++t) {
                const int64_t token = seqStart + t;
                GmToUb(qkvT, qkvGm, token * dim + lo, len);
                PipeBarrier<PIPE_ALL>();
                ToFloat(ringF[(kernelSize - 1) * baseDim], qkvT, len);
                PipeBarrier<PIPE_ALL>();

                Duplicate(accF, 0.0f, len);
                PipeBarrier<PIPE_ALL>();
                for (int64_t k = 0; k < kernelSize; ++k) {
                    MulAddDst(accF, ringF[k * baseDim], weightF[k * baseDim], len);
                }
                PipeBarrier<PIPE_ALL>();
                Silu(outF, accF, len);
                PipeBarrier<PIPE_ALL>();
                FromFloat(stageT, outF, len);
                PipeBarrier<PIPE_ALL>();

                const int64_t outOffset = token * segDim[s] + (lo - segStart[s]);
                if (s == 0) {
                    UbToGm(qOutGm, stageT, outOffset, len);
                } else if (s == 1) {
                    UbToGm(kOutGm, stageT, outOffset, len);
                } else {
                    UbToGm(vOutGm, stageT, outOffset, len);
                }
                PipeBarrier<PIPE_ALL>();

                const int64_t ringCopyDim = (len + 7) & ~static_cast<int64_t>(7);
                for (int64_t i = 0; i + 1 < kernelSize; ++i) {
                    DataCopy(ringF[i * baseDim], ringF[(i + 1) * baseDim], ringCopyDim);
                    PipeBarrier<PIPE_ALL>();
                }
            }

            // cache write: last hist tokens are ring rows [0, hist), tail rows zeroed
            if (writeIdx >= 0) {
                for (int64_t row = 0; row < hist; ++row) {
                    FromFloat(stageT, ringF[row * baseDim], len);
                    PipeBarrier<PIPE_ALL>();
                    const int64_t cacheOffset = writeIdx * cacheHist * cacheStride + row * cacheStride +
                                                cacheColOffset + lo;
                    UbToGm(cacheOutGm, stageT, cacheOffset, len);
                    PipeBarrier<PIPE_ALL>();
                }
                for (int64_t row = hist; row < cacheHist; ++row) {
                    Duplicate(stageT, static_cast<T>(0), len);
                    PipeBarrier<PIPE_ALL>();
                    const int64_t cacheOffset = writeIdx * cacheHist * cacheStride + row * cacheStride +
                                                cacheColOffset + lo;
                    UbToGm(cacheOutGm, stageT, cacheOffset, len);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }

        // gate: chunk by MAX_HV so num_value_heads is not limited to 64 in the generic path.
        if (channelStart == 0) {
            for (int64_t h0 = 0; h0 < numValueHeads; h0 += MAX_HV) {
                const int64_t chunk = (numValueHeads - h0 < MAX_HV) ? (numValueHeads - h0) : MAX_HV;
                GmToUb(aLogF, aLogGm, h0, chunk);
                GmToUb(dtBiasF, dtBiasGm, h0, chunk);
                PipeBarrier<PIPE_ALL>();
                for (int64_t t = 0; t < seqLen; ++t) {
                    const int64_t token = seqStart + t;
                    if (computeGate != 0) {
                        GmToUb(aT, aGm, token * numValueHeads + h0, chunk);
                        GmToUb(bT, bGm, token * numValueHeads + h0, chunk);
                        PipeBarrier<PIPE_ALL>();
                        ToFloat(aF, aT, chunk);
                        ToFloat(bF, bT, chunk);
                        PipeBarrier<PIPE_ALL>();
                        // g = -exp(a_log) * (max(x, 0) + log1p(exp(-|x|))), x = a + dt_bias.
                        // Native Ln(1 + t) loses every mantissa bit once 1 + t rounds to 1
                        // (t < 1e-7), which zeroes the extreme negative tail. Blend to the
                        // asymptotic log1p(t) ~= t with weight exp(-1e5*t): the weight is
                        // negligible for t >= 1e-4 where Ln(1 + t) is accurate, and keeps
                        // log1p below 0.6% relative error down to t -> 0.
                        Sigmoid(betaF, bF, chunk);
                        PipeBarrier<PIPE_ALL>();
                        Add(aF, aF, dtBiasF, chunk);
                        PipeBarrier<PIPE_ALL>();
                        Abs(tmp1F, aF, chunk);
                        PipeBarrier<PIPE_ALL>();
                        Muls(tmp1F, tmp1F, -1.0f, chunk);
                        PipeBarrier<PIPE_ALL>();
                        Exp(tmp1F, tmp1F, chunk);
                        PipeBarrier<PIPE_ALL>();
                        Adds(tmp2F, tmp1F, 1.0f, chunk);
                        PipeBarrier<PIPE_ALL>();
                        Ln(tmp2F, tmp2F, chunk);
                        PipeBarrier<PIPE_ALL>();
                        Maxs(gF, aF, 0.0f, chunk);
                        PipeBarrier<PIPE_ALL>();
                        Exp(bF, aLogF, chunk);
                        PipeBarrier<PIPE_ALL>();
                        Sub(aF, tmp1F, tmp2F, chunk);
                        PipeBarrier<PIPE_ALL>();
                        Muls(tmp1F, tmp1F, -1.0e5f, chunk);
                        PipeBarrier<PIPE_ALL>();
                        Exp(tmp1F, tmp1F, chunk);
                        PipeBarrier<PIPE_ALL>();
                        Mul(aF, aF, tmp1F, chunk);
                        PipeBarrier<PIPE_ALL>();
                        Add(aF, aF, tmp2F, chunk);
                        PipeBarrier<PIPE_ALL>();
                        Add(aF, aF, gF, chunk);
                        PipeBarrier<PIPE_ALL>();
                        Muls(bF, bF, -1.0f, chunk);
                        PipeBarrier<PIPE_ALL>();
                        Mul(gF, bF, aF, chunk);
                        PipeBarrier<PIPE_ALL>();
                    } else {
                        Duplicate(gF, 0.0f, chunk);
                        Duplicate(betaF, 0.0f, chunk);
                        PipeBarrier<PIPE_ALL>();
                    }
                    FromFloat(gT, gF, chunk);
                    FromFloat(betaT, betaF, chunk);
                    PipeBarrier<PIPE_ALL>();
                    UbToGm(gOutGm, gT, token * numValueHeads + h0, chunk);
                    UbToGm(betaOutGm, betaT, token * numValueHeads + h0, chunk);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }
}

#define FUSED_GDN_SET_OP(op, workspace)                                                                \
    (op).SetFusedGdn(cu_seqlens, conv_read_indices, conv_write_indices, initial_state, q_out, k_out,   \
                     v_out, g_out, beta_out, a, b, a_log, dt_bias, conv_cache_out, td->keyDim,          \
                     td->valueDim, td->numValueHeads, td->cacheStride, td->cacheColOffset,              \
                     td->computeGate != 0, workspace)

template <typename T>
__aicore__ inline void RunOptimized(
    GM_ADDR qkv, GM_ADDR conv_weight, GM_ADDR conv_cache, GM_ADDR cu_seqlens,
    GM_ADDR conv_read_indices, GM_ADDR conv_write_indices, GM_ADDR initial_state,
    GM_ADDR a, GM_ADDR b, GM_ADDR a_log, GM_ADDR dt_bias,
    GM_ADDR q_out, GM_ADDR k_out, GM_ADDR v_out, GM_ADDR g_out, GM_ADDR beta_out,
    GM_ADDR conv_cache_out, GM_ADDR workspace, const FusedGdnConvQkvGateTilingData* td)
{
    const CausalConv1dTilingData* causal = &td->causal;
    GM_ADDR userWorkspace = workspace;
    if (workspace != nullptr) {
        userWorkspace = AscendC::GetUserWorkspace(workspace);
    }
    if (td->optRunMode == CAUSAL_CONV1D_TPL_RUN_MODE_UPDATE) {
        NsCausalConv1d::CausalConv1dUpdate<T> op;
        op.Init(qkv, conv_weight, conv_weight, conv_cache, cu_seqlens, conv_read_indices, initial_state,
                conv_read_indices, q_out, userWorkspace, causal);
        FUSED_GDN_SET_OP(op, userWorkspace);
        op.Process();
    } else if (td->optFnPlan == CAUSAL_CONV1D_TPL_FN_PLAN_CUTBSD) {
        NsCausalConv1d::CausalConv1dFn<T, CAUSAL_CONV1D_TPL_WIDTH_4,
                                      CAUSAL_CONV1D_TPL_FN_PLAN_CUTBSD> op;
        op.Init(qkv, conv_weight, conv_weight, conv_cache, cu_seqlens, conv_read_indices, initial_state,
                conv_read_indices, q_out, userWorkspace, causal);
        FUSED_GDN_SET_OP(op, userWorkspace);
        op.Process();
    } else {
        NsCausalConv1d::CausalConv1dFn<T, CAUSAL_CONV1D_TPL_WIDTH_4,
                                      CAUSAL_CONV1D_TPL_FN_PLAN_CUTBS> op;
        op.Init(qkv, conv_weight, conv_weight, conv_cache, cu_seqlens, conv_read_indices, initial_state,
                conv_read_indices, q_out, userWorkspace, causal);
        FUSED_GDN_SET_OP(op, userWorkspace);
        op.Process();
    }
}

#undef FUSED_GDN_SET_OP

} // namespace

__global__ __aicore__ void fused_gdn_conv_qkv_gate(
    GM_ADDR qkv, GM_ADDR conv_weight, GM_ADDR conv_cache, GM_ADDR cu_seqlens,
    GM_ADDR conv_read_indices, GM_ADDR conv_write_indices, GM_ADDR initial_state,
    GM_ADDR a, GM_ADDR b, GM_ADDR a_log, GM_ADDR dt_bias,
    GM_ADDR q_out, GM_ADDR k_out, GM_ADDR v_out, GM_ADDR g_out, GM_ADDR beta_out,
    GM_ADDR conv_cache_out, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(FusedGdnConvQkvGateTilingData);
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    if (tilingData.mode == 1) {
        if constexpr (!IsSameType<DTYPE_QKV, float>::value) {
            RunOptimized<DTYPE_QKV>(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                                    initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                                    conv_cache_out, workspace, &tilingData);
            return;
        }
    }
    RunGeneric<DTYPE_QKV>(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                        initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                        conv_cache_out, &tilingData);
}
