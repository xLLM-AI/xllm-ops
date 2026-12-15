/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once
#include "kernel_operator.h"
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 310)
// The mixed A5 kernel uses __DAV_C310_VEC__ rather than __DAV_VEC__. Put the
// TCVT implementation before pto-inst: pto-inst declares TCVT_IMPL without
// defaults, while tcvt_common defines the same overloads with defaults.
#include <pto/npu/a5/TCvt.hpp>
#endif
#include <pto/pto-inst.hpp>
#include "mega_kda_prefill_tiling_data.h"
#include "kda_kernel_utils.h"
#include "kda_prefill_silu_a5.h"

namespace kda_prefill {
using namespace pto;
using namespace mega_kda_prefill_utils;
template <typename T, int R, int C, int VR = R, int VC = C>
using ND = Tile<TileType::Vec, T, R, C, BLayout::RowMajor, VR, VC>;
using GS = Shape<1, 1, 1, DYNAMIC, DYNAMIC>;
using ST = pto::Stride<1, 1, 1, DYNAMIC, 1>;
template <typename T> using GM = pto::GlobalTensor<T, GS, ST>;

template <typename T, typename TileT>
AICORE inline void Load(TileT& tile, __gm__ T* ptr, int rows, int cols, int stride)
{
    SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
    GM<T> gm(ptr, GS(1, 1, 1, rows, cols), ST(stride));
    TLOAD(tile, gm);
    SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
}
template <typename T, typename TileT>
AICORE inline void Store(__gm__ T* ptr, TileT& tile, int rows, int cols, int stride)
{
    SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
    GM<T> gm(ptr, GS(1, 1, 1, rows, cols), ST(stride));
    TSTORE(gm, tile);
    SetWaitFlag<PIPE_MTE3, PIPE_V>(0);
}
struct Args {
    __gm__ bfloat16_t *qkv, *gate;
    __gm__ float *beta, *a_log, *gate_bias;
    __gm__ bfloat16_t *weight, *bias, *conv_in;
    __gm__ float* ssm_in;
    __gm__ int32_t *cu, *conv_read, *conv_write, *ssm_read, *ssm_write;
    __gm__ bfloat16_t *output, *conv_out;
    __gm__ float* ssm_out;
};

AICORE inline bool ValidMetadata(const Args& a, const TilingData& t)
{
    if (a.cu[0] != 0 || a.cu[t.batch] != t.tokens) return false;
    for (int64_t b = 0; b < t.batch; ++b) {
        if (a.cu[b] < 0 || a.cu[b] > a.cu[b + 1] || a.cu[b + 1] > t.tokens ||
            a.conv_read[b] < -1 || a.conv_read[b] >= t.conv_input_slots ||
            a.ssm_read[b] < -1 || a.ssm_read[b] >= t.ssm_input_slots ||
            a.conv_write[b] < -1 || a.conv_write[b] >= t.conv_output_slots ||
            a.ssm_write[b] < -1 || a.ssm_write[b] >= t.ssm_output_slots) return false;
        if (a.cu[b] == a.cu[b + 1]) continue;
        for (int64_t j = 0; j < b; ++j) {
            if (a.cu[j] == a.cu[j + 1]) continue;
            if ((a.conv_write[b] >= 0 && a.conv_write[b] == a.conv_write[j]) ||
                (a.ssm_write[b] >= 0 && a.ssm_write[b] == a.ssm_write[j])) return false;
        }
    }
    return true;
}

// A2 uses dedicated flags. A5 uses the PTO MIX protocol after each stage
// has drained its local handshakes.
AICORE KDA_ARCH_INLINE void Rendezvous()
{
#if __CCE_AICORE__ == 310
    pto::SYNCALL<pto::SyncCoreType::Mix>();
#else
    pipe_barrier(PIPE_ALL);
#if defined(__DAV_CUBE__)
    wait_flag_dev(5);
    ffts_cross_core_sync(PIPE_FIX, GetffstMsg(0, 6));
    wait_flag_dev(6);
    ffts_cross_core_sync(PIPE_MTE3, GetffstMsg(2, 7));
#elif defined(__DAV_VEC__)
    ffts_cross_core_sync(PIPE_MTE3, GetffstMsg(2, 5));
    wait_flag_dev(7);
#endif
#endif
}

struct FrontScratch {
    ND<float, 1, 128> acc, x, weight, tmp, norm_broadcast, gate, cumulative;
    ND<bfloat16_t, 1, 128> bf;
    ND<float, 1, 64> reduce;
    ND<float, 1, 8, 1, 1> scalar;
    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1> column;
    AICORE inline void Init()
    {
        TASSIGN(acc, 0); TASSIGN(x, 512); TASSIGN(weight, 1024); TASSIGN(tmp, 1536);
        TASSIGN(norm_broadcast, 2048); TASSIGN(gate, 2560); TASSIGN(cumulative, 3072);
        TASSIGN(bf, 3584); TASSIGN(reduce, 4096);
        TASSIGN(scalar, 4352); TASSIGN(column, 4352);
    }
    AICORE inline void BfLoad(ND<float, 1, 128>& dst, __gm__ bfloat16_t* src)
    {
        Load(bf, src, 1, 128, 128);
        TCVT(dst, bf, RoundMode::CAST_NONE); PipeBarrierVec();
    }
};

#if defined(__DAV_C310_VEC__)
template <typename FlagTile, typename RowTile>
__tf__ PTO_INTERNAL void CheckFiniteRowA5Vf(
    typename FlagTile::TileDType __out__ flag_out,
    typename RowTile::TileDType __in__ a_in,
    typename RowTile::TileDType __in__ l_in)
{
    using namespace pto;
    auto* fp = (__ubuf__ float*)__cce_get_tile_ptr(flag_out);
    auto* ap = (__ubuf__ float*)__cce_get_tile_ptr(a_in);
    auto* lp = (__ubuf__ float*)__cce_get_tile_ptr(l_in);
    __VEC_SCOPE__ {
        RegTensor<float> a0, l0, a1, l1, s0, s1;
        MaskReg mask = PSetWithType<float>(PAT_ALL);
        uint32_t one = 1;
        MaskReg sMask = CreatePredicate<float>(one);
        constexpr auto distOne = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_ONEPT>())>();
        vlds(a0, ap, 0, NORM); vlds(l0, lp, 0, NORM);
        vlds(a1, ap, 64, NORM); vlds(l1, lp, 64, NORM);
        vadd(s0, a0, l0, mask, MODE_ZEROING);
        vadd(s1, a1, l1, mask, MODE_ZEROING);
        vmuls(s0, s0, 0.0f, mask, MODE_ZEROING);
        vmuls(s1, s1, 0.0f, mask, MODE_ZEROING);
        vadd(s0, s0, s1, mask, MODE_ZEROING);
        vcadd(s0, s0, mask, MODE_ZEROING);
        vsts(s0, fp, 0, distOne, sMask);
    }
}

// Exact TwoSum helper (outputs S, E must be distinct from inputs A, B).
#define KDA_A5_TWOSUM(S, E, A, B, V_TMP, T_TMP) \
    do { \
        vadd((S), (A), (B), fp32Mask, MODE_ZEROING); \
        vsub((V_TMP), (S), (A), fp32Mask, MODE_ZEROING); \
        vsub((T_TMP), (S), (V_TMP), fp32Mask, MODE_ZEROING); \
        vsub((E), (A), (T_TMP), fp32Mask, MODE_ZEROING); \
        vsub((T_TMP), (B), (V_TMP), fp32Mask, MODE_ZEROING); \
        vadd((E), (E), (T_TMP), fp32Mask, MODE_ZEROING); \
    } while (0)

// Exact 4-tap huge/normal split + balanced TwoSum distillation for finite BF16 conv fallback.
// Splits taps with |x*w| >= 2^120 into 2^-132 scale (max 2^124, never overflows) and
// remaining taps into unscaled FP32 (< 2^120), distills each group order-independently,
// and recombines with biasReg into (OUT_HI, OUT_LO) (or signed +/-Inf, 0 on genuine overflow).
#define KDA_A5_SPLIT_TAP(X_REG, W_REG, H_DST, N_DST) \
    do { \
        vmuls(vtmp, (X_REG), 0x1p-66f, fp32Mask, MODE_ZEROING); \
        vmuls(ttmp, (W_REG), 0x1p-66f, fp32Mask, MODE_ZEROING); \
        vmul(ps, vtmp, ttmp, fp32Mask, MODE_ZEROING); \
        vabs(vtmp, ps, fp32Mask, MODE_ZEROING); \
        vcmps_lt(not_huge, vtmp, 0x1p-12f, fp32Mask); \
        vsel((H_DST), zero, ps, not_huge); \
        vsel(ttmp, (X_REG), zero, not_huge); \
        vmul((N_DST), ttmp, (W_REG), fp32Mask, MODE_ZEROING); \
    } while (0)

#define KDA_A5_DISTILL4(T0, T1, T2, T3, DST_HI, DST_LO) \
    do { \
        KDA_A5_TWOSUM(s0, e0, (T0), (T1), vtmp, ttmp); \
        KDA_A5_TWOSUM(s1, e1, (T2), (T3), vtmp, ttmp); \
        KDA_A5_TWOSUM(t0, e2, s0, s1, vtmp, ttmp); \
        KDA_A5_TWOSUM(m0, e3, e0, e1, vtmp, ttmp); \
        KDA_A5_TWOSUM(s0, e4, t0, m0, vtmp, ttmp); \
        KDA_A5_TWOSUM(e0, e1, e2, e3, vtmp, ttmp); \
        KDA_A5_TWOSUM(t0, m0, s0, e0, vtmp, ttmp); \
        vadd(m0, m0, e4, fp32Mask, MODE_ZEROING); \
        vadd(m0, m0, e1, fp32Mask, MODE_ZEROING); \
        KDA_A5_TWOSUM((DST_HI), (DST_LO), t0, m0, vtmp, ttmp); \
    } while (0)

#define KDA_A5_RECOMBINE_CONV(BIAS_REG, H_HI, H_LO, N_HI, N_LO, OUT_HI, OUT_LO) \
    do { \
        vabs(vtmp, (H_HI), fp32Mask, MODE_ZEROING); \
        vcmps_lt(h_is_small, vtmp, 0x1p-2f, fp32Mask); \
        vcmps_eq(h_is_zero, (H_HI), 0.0f, fp32Mask); \
        vabs(ttmp, (BIAS_REG), fp32Mask, MODE_ZEROING); \
        vcmps_lt(bias_is_small, ttmp, 0x1p124f, fp32Mask); \
        KDA_A5_TWOSUM(s0, e0, (BIAS_REG), (N_HI), vtmp, ttmp); \
        vadd(m0, e0, (N_LO), fp32Mask, MODE_ZEROING); \
        KDA_A5_TWOSUM(u_hi, u_lo, s0, m0, vtmp, ttmp); \
        vsel(t0, (H_HI), zero, h_is_small); \
        vsel(m0, (H_LO), zero, h_is_small); \
        vmuls(t0, t0, 0x1p64f, fp32Mask, MODE_ZEROING); \
        vmuls(t0, t0, 0x1p64f, fp32Mask, MODE_ZEROING); \
        vmuls(m0, m0, 0x1p64f, fp32Mask, MODE_ZEROING); \
        vmuls(m0, m0, 0x1p64f, fp32Mask, MODE_ZEROING); \
        vmuls(s0, (BIAS_REG), 0.0625f, fp32Mask, MODE_ZEROING); \
        vmuls(s1, (N_HI), 0.0625f, fp32Mask, MODE_ZEROING); \
        vmuls(e2, (N_LO), 0.0625f, fp32Mask, MODE_ZEROING); \
        KDA_A5_TWOSUM(e0, e1, t0, s0, vtmp, ttmp); \
        KDA_A5_TWOSUM(e3, e4, e0, s1, vtmp, ttmp); \
        vadd(s0, e1, e4, fp32Mask, MODE_ZEROING); \
        vadd(s0, s0, m0, fp32Mask, MODE_ZEROING); \
        vadd(s0, s0, e2, fp32Mask, MODE_ZEROING); \
        KDA_A5_TWOSUM(t0, m0, e3, s0, vtmp, ttmp); \
        vmuls(t0, t0, 16.0f, fp32Mask, MODE_ZEROING); \
        vmuls(m0, m0, 16.0f, fp32Mask, MODE_ZEROING); \
        vmuls(vtmp, t0, 0.0f, fp32Mask, MODE_ZEROING); \
        vcmps_eq(res_fin, vtmp, 0.0f, fp32Mask); \
        vsel(m0, m0, zero, res_fin); \
        vsel(s0, u_hi, t0, bias_is_small); \
        vsel(s1, u_lo, m0, bias_is_small); \
        vsel(t0, s0, t0, h_is_zero); \
        vsel(m0, s1, m0, h_is_zero); \
        vmuls(s0, (H_HI), 0x1p127f, fp32Mask, MODE_ZEROING); \
        vmuls(s0, s0, 0x1p127f, fp32Mask, MODE_ZEROING); \
        vsel((OUT_HI), t0, s0, h_is_small); \
        vsel((OUT_LO), m0, zero, h_is_small); \
    } while (0)

template <typename RowTile, typename TapsTile>
__tf__ PTO_INTERNAL void ConvRowExactFallbackA5Vf(
    typename RowTile::TileDType __out__ a_inout,
    typename RowTile::TileDType __out__ l_inout,
    typename TapsTile::TileDType __in__ taps_in,
    typename TapsTile::TileDType __in__ weights_in,
    typename RowTile::TileDType __in__ bias_in)
{
    using namespace pto;
    auto* ap = (__ubuf__ float*)__cce_get_tile_ptr(a_inout);
    auto* lp = (__ubuf__ float*)__cce_get_tile_ptr(l_inout);
    auto* xp = (__ubuf__ float*)__cce_get_tile_ptr(taps_in);
    auto* wp = (__ubuf__ float*)__cce_get_tile_ptr(weights_in);
    auto* bp = (__ubuf__ float*)__cce_get_tile_ptr(bias_in);
    __VEC_SCOPE__ {
        RegTensor<float> orig_a, orig_l, biasReg, xreg, wreg, zero, ps;
        RegTensor<float> h0, h1, h2, h3, n0, n1, n2, n3;
        RegTensor<float> h_hi, h_lo, n_hi, n_lo, u_hi, u_lo, out_hi, out_lo;
        RegTensor<float> s0, s1, e0, e1, e2, e3, e4, t0, m0, vtmp, ttmp;
        MaskReg fp32Mask = PSetWithType<float>(PAT_ALL);
        MaskReg is_fin, not_huge, h_is_small, h_is_zero, bias_is_small, res_fin;
        constexpr auto dist = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();
        vbr(zero, 0.0f);
        for (uint16_t half = 0; half < 2; ++half) {
            const uint32_t off = static_cast<uint32_t>(half) * 64;
            vlds(orig_a, ap, off, NORM);
            vlds(orig_l, lp, off, NORM);
            vadd(vtmp, orig_a, orig_l, fp32Mask, MODE_ZEROING);
            vmuls(vtmp, vtmp, 0.0f, fp32Mask, MODE_ZEROING);
            vcmps_eq(is_fin, vtmp, 0.0f, fp32Mask);

            vlds(biasReg, bp, off, NORM);
            vlds(xreg, xp, 0 * 128 + off, NORM); vlds(wreg, wp, 0 * 128 + off, NORM);
            KDA_A5_SPLIT_TAP(xreg, wreg, h0, n0);
            vlds(xreg, xp, 1 * 128 + off, NORM); vlds(wreg, wp, 1 * 128 + off, NORM);
            KDA_A5_SPLIT_TAP(xreg, wreg, h1, n1);
            vlds(xreg, xp, 2 * 128 + off, NORM); vlds(wreg, wp, 2 * 128 + off, NORM);
            KDA_A5_SPLIT_TAP(xreg, wreg, h2, n2);
            vlds(xreg, xp, 3 * 128 + off, NORM); vlds(wreg, wp, 3 * 128 + off, NORM);
            KDA_A5_SPLIT_TAP(xreg, wreg, h3, n3);

            KDA_A5_DISTILL4(h0, h1, h2, h3, h_hi, h_lo);
            KDA_A5_DISTILL4(n0, n1, n2, n3, n_hi, n_lo);
            KDA_A5_RECOMBINE_CONV(biasReg, h_hi, h_lo, n_hi, n_lo, out_hi, out_lo);

            vsel(out_hi, orig_a, out_hi, is_fin);
            vsel(out_lo, orig_l, out_lo, is_fin);
            vsts(out_hi, ap, off, dist, fp32Mask);
            vsts(out_lo, lp, off, dist, fp32Mask);
        }
    }
}

template <typename ScalarTile, typename BiasTile>
__tf__ PTO_INTERNAL void ExpGateScalesA5Vf(
    typename ScalarTile::TileDType __out__ dst,
    typename BiasTile::TileDType __out__ gate_bias_inout,
    float a_log_val)
{
    using namespace pto;
    auto* dp = (__ubuf__ float*)__cce_get_tile_ptr(dst);
    auto* gbp = (__ubuf__ float*)__cce_get_tile_ptr(gate_bias_inout);
    float s_pre = 1.0f;
    float arg = a_log_val;
    float s2_const = 1.0f;
    float use_exp2 = 0.0f;
    if (a_log_val > 88.0f) {
        arg = (a_log_val < 176.0f ? a_log_val : 176.0f) * 0.5f;
        use_exp2 = 1.0f;
    } else if (a_log_val < -87.0f) {
        s_pre = 0x1p-126f;
        arg = a_log_val + 87.33654475055512f; // 126 * ln(2)
    } else if (a_log_val < 0.0f) {
        s_pre = 0.5f;
        s2_const = 2.0f;
    }
    __VEC_SCOPE__ {
        RegTensor<float> x, sp, s2, sel, b0, b1;
        MaskReg mask = PSetWithType<float>(PAT_ALL);
        MaskReg mDup;
        uint32_t one = 1;
        MaskReg sMask = CreatePredicate<float>(one);
        constexpr auto dist = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();
        constexpr auto distOne = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_ONEPT>())>();
        vbr(sp, s_pre);
        vsts(sp, dp, 0, distOne, sMask);
        vbr(x, arg);
        vexp(x, x, sMask, MODE_ZEROING);
        vsts(x, dp, 1, distOne, sMask);
        vbr(s2, s2_const);
        vbr(sel, use_exp2);
        vcmps_gt(mDup, sel, 0.5f, sMask);
        vsel(s2, x, s2, mDup);
        vsts(s2, dp, 2, distOne, sMask);
        vlds(b0, gbp, 0, NORM);
        vlds(b1, gbp, 64, NORM);
        vmuls(b0, b0, s_pre, mask, MODE_ZEROING);
        vmuls(b1, b1, s_pre, mask, MODE_ZEROING);
        vsts(b0, gbp, 0, dist, mask);
        vsts(b1, gbp, 64, dist, mask);
    }
}
#endif

AICORE inline void Conv(FrontScratch& s, const Args& a, const TilingData& t,
                        int64_t b, int64_t token, int64_t channel)
{
    const int64_t c = t.heads * 384, read = a.conv_read[b], begin = a.cu[b];
#if __CCE_AICORE__ == 310
    const int part = channel / (t.heads * 128);
    ND<float, 1, 128> cached;
    TASSIGN(cached, 14336 + part * 512);
    TMOV(s.acc, cached); PipeBarrierVec();
    TEXPANDS(s.norm_broadcast, 0.0f); PipeBarrierVec();
#else
    if (a.bias) s.BfLoad(s.acc, a.bias + channel);
    else { TEXPANDS(s.acc, 0.0f); PipeBarrierVec(); }
#endif
    for (int tap = 0; tap < 4; ++tap) {
        const int64_t pos = token + tap - 3;
        if (pos < begin && read < 0) { TEXPANDS(s.x, 0.0f); PipeBarrierVec(); }
        else {
            auto* p = pos < begin ? a.conv_in + (read * 3 + pos - begin + 3) * c + channel
                                 : a.qkv + pos * c + channel;
            s.BfLoad(s.x, p);
        }
#if __CCE_AICORE__ == 310
        TASSIGN(cached, 8192 + (part * 4 + tap) * 512);
#if defined(__DAV_C310_VEC__)
        MulAddCompensatedRowsA5<decltype(s.acc), decltype(cached)>(
            s.acc.data(), s.norm_broadcast.data(), s.acc.data(),
            s.norm_broadcast.data(), s.x.data(), cached.data(), 1);
#else
        TMUL(s.tmp, s.x, cached); PipeBarrierVec();
        TADD(s.acc, s.acc, s.tmp); PipeBarrierVec();
#endif
#else
        s.BfLoad(s.weight, a.weight + tap * c + channel);
        TMUL(s.tmp, s.x, s.weight); PipeBarrierVec();
        TADD(s.acc, s.acc, s.tmp); PipeBarrierVec();
#endif
    }
#if defined(__DAV_C310_VEC__)
    // Cold exact 4-tap fallback for non-finite fast TwoSum lanes (huge cancelling products / extreme bias).
    CheckFiniteRowA5Vf<decltype(s.scalar), decltype(s.acc)>(
        s.scalar.data(), s.acc.data(), s.norm_broadcast.data());
    SetWaitFlag<PIPE_V, PIPE_S>(0);
    const bool conv_ovf = !(s.scalar.data()[0] == 0.0f);
    SetWaitFlag<PIPE_S, PIPE_V>(0);
    if (conv_ovf) {
        ND<float, 4, 128> taps_buf, cached_w;
        TASSIGN(taps_buf, 5120);
        TASSIGN(cached_w, 8192 + part * 4 * 512);
        for (int tap = 0; tap < 4; ++tap) {
            ND<float, 1, 128> tap_row;
            TASSIGN(tap_row, 5120 + tap * 512);
            const int64_t pos = token + tap - 3;
            if (pos < begin && read < 0) { TEXPANDS(tap_row, 0.0f); PipeBarrierVec(); }
            else {
                auto* p = pos < begin ? a.conv_in + (read * 3 + pos - begin + 3) * c + channel
                                     : a.qkv + pos * c + channel;
                s.BfLoad(tap_row, p);
            }
        }
        TASSIGN(cached, 14336 + part * 512);
        ConvRowExactFallbackA5Vf<decltype(s.acc), decltype(taps_buf)>(
            s.acc.data(), s.norm_broadcast.data(),
            taps_buf.data(), cached_w.data(), cached.data());
    }
    SiluRowsA5<decltype(s.acc)>(s.acc.data(), s.acc.data(), s.norm_broadcast.data(), 1);
#else
    TMULS(s.tmp, s.acc, -1.0f); PipeBarrierVec();
    TEXP(s.tmp, s.tmp); PipeBarrierVec();
    TADDS(s.tmp, s.tmp, 1.0f); PipeBarrierVec();
    TDIV(s.acc, s.acc, s.tmp); PipeBarrierVec();
#endif
    TCVT(s.bf, s.acc, RoundMode::CAST_RINT); PipeBarrierVec();
    TCVT(s.acc, s.bf, RoundMode::CAST_NONE); PipeBarrierVec();
}

AICORE inline void Normalize(FrontScratch& s)
{
#if defined(__DAV_C310_VEC__)
    decltype(s.column) low, epsilon;
    TASSIGN(low, 4608);
    TASSIGN(epsilon, 4864);
    TABS(s.tmp, s.acc); PipeBarrierVec();
    TROWMAX(s.column, s.tmp, s.reduce); PipeBarrierVec();
    SplitSquaresRangeA5<decltype(s.acc), decltype(s.column)>(
        s.tmp.data(), s.norm_broadcast.data(),
        s.acc.data(), epsilon.data(), s.acc.data(), s.column.data(), 1);
    TROWSUM(s.column, s.tmp, s.reduce); PipeBarrierVec();
    TROWSUM(low, s.norm_broadcast, s.reduce); PipeBarrierVec();
    NormDenominatorWithEpsilonA5<decltype(s.column)>(
        s.column.data(), low.data(), s.column.data(), low.data(), epsilon.data(), 1);
    NormalizeSplitA5<decltype(s.acc), decltype(s.column)>(
        s.acc.data(), s.acc.data(), s.column.data(), low.data(), 1);
    TCVT(s.bf, s.acc, RoundMode::CAST_RINT); PipeBarrierVec();
#else
    TMUL(s.tmp, s.acc, s.acc); PipeBarrierVec();
    TROWSUM(s.column, s.tmp, s.reduce); PipeBarrierVec();
    TADDS(s.scalar, s.scalar, 1.0e-6f); PipeBarrierVec();
    TSQRT(s.scalar, s.scalar); PipeBarrierVec();
    TROWEXPAND(s.norm_broadcast, s.column); PipeBarrierVec();
    TDIV(s.acc, s.acc, s.norm_broadcast); PipeBarrierVec();
    TCVT(s.bf, s.acc, RoundMode::CAST_RINT); PipeBarrierVec();
#endif
}

#if __CCE_AICORE__ == 310
constexpr int kFrontendRowsA5 = 64;

#if defined(__DAV_C310_VEC__)
// Fused 4-tap TwoSum Conv + compensated SiluRowsA5 + BF16 publication round-trip.
// Hoists bias + all 4 tap weights into registers ONCE per 64-lane half.
// Preserves 100% instruction-for-instruction fidelity for normal lanes, overflow-safe
// negative-tail SiLU (x < -80), and zero-overhead overflow detection for extreme TwoSum.
template <typename Matrix, typename BfMatrix, typename Row, typename FlagTile>
__tf__ PTO_INTERNAL void ConvSiluRowsFusedA5(
    typename Matrix::TileDType __out__ acc_out,
    typename FlagTile::TileDType __out__ ovf_flag,
    typename BfMatrix::TileDType __in__ bf_input,
    typename Row::TileDType __in__ weights,
    typename Row::TileDType __in__ bias,
    uint16_t rows)
{
    using namespace pto;
    auto* bp = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(bf_input);
    auto* wp = (__ubuf__ float*)__cce_get_tile_ptr(weights);
    auto* biasp = (__ubuf__ float*)__cce_get_tile_ptr(bias);
    auto* out = (__ubuf__ float*)__cce_get_tile_ptr(acc_out);
    auto* fp = (__ubuf__ float*)__cce_get_tile_ptr(ovf_flag);
    __VEC_SCOPE__ {
        RegTensor<bfloat16_t> bf;
        RegTensor<float> biasReg, w0, w1, w2, w3;
        RegTensor<float> x, product, a, s, v, e, tmp, l;
        RegTensor<float> z, p, c, half_x, approx, regular, absolute;
        RegTensor<float> zerr, z2, y, sum, b, err, derivative;
        RegTensor<float> ovf_acc, tail_u, tail_res;
        MaskReg bfMask = PSetWithType<half>(PAT_ALL);
        MaskReg fp32Mask = PSetWithType<float>(PAT_ALL);
        MaskReg small, neg_tail;
        uint32_t one = 1;
        MaskReg sMask = CreatePredicate<float>(one);
        constexpr auto dist = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();
        constexpr auto distOne = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_ONEPT>())>();

        vbr(ovf_acc, 0.0f);

#define A5_CONV_TAP_TWOSUM(TAP_IDX, W_REG) \
        do { \
            const uint32_t inOff = static_cast<uint32_t>(row + (TAP_IDX)) * 128 + hOff; \
            vlds(bf, bp, inOff, UNPK_B16); \
            vcvt(x, bf, bfMask, PART_EVEN); \
            vmul(product, x, (W_REG), fp32Mask, MODE_ZEROING); \
            vadd(s, a, product, fp32Mask, MODE_ZEROING); \
            vsub(v, s, a, fp32Mask, MODE_ZEROING); \
            vsub(tmp, s, v, fp32Mask, MODE_ZEROING); \
            vsub(e, a, tmp, fp32Mask, MODE_ZEROING); \
            vsub(tmp, product, v, fp32Mask, MODE_ZEROING); \
            vadd(e, e, tmp, fp32Mask, MODE_ZEROING); \
            vadd(l, l, e, fp32Mask, MODE_ZEROING); \
            a = s; \
        } while (0)

        for (uint16_t half = 0; half < 2; ++half) {
            const uint32_t hOff = static_cast<uint32_t>(half) * 64;
            vlds(biasReg, biasp, hOff, NORM);
            vlds(w0, wp, 0 * 128 + hOff, NORM);
            vlds(w1, wp, 1 * 128 + hOff, NORM);
            vlds(w2, wp, 2 * 128 + hOff, NORM);
            vlds(w3, wp, 3 * 128 + hOff, NORM);
            for (uint16_t row = 0; row < rows; ++row) {
                a = biasReg;
                vbr(l, 0.0f);
                A5_CONV_TAP_TWOSUM(0, w0);
                A5_CONV_TAP_TWOSUM(1, w1);
                A5_CONV_TAP_TWOSUM(2, w2);
                A5_CONV_TAP_TWOSUM(3, w3);

                // Exact SiluRowsA5: TwoSum renormalization + compensated small-|x| Taylor + exp/div
                vadd(sum, a, l, fp32Mask, MODE_ZEROING);
                vmuls(tmp, sum, 0.0f, fp32Mask, MODE_ZEROING);
                vadd(ovf_acc, ovf_acc, tmp, fp32Mask, MODE_ZEROING);
                vsub(b, sum, a, fp32Mask, MODE_ZEROING);
                vsub(tmp, sum, b, fp32Mask, MODE_ZEROING);
                vsub(err, a, tmp, fp32Mask, MODE_ZEROING);
                vsub(tmp, l, b, fp32Mask, MODE_ZEROING);
                vadd(l, err, tmp, fp32Mask, MODE_ZEROING);
                vadds(x, sum, 0.0f, fp32Mask, MODE_ZEROING);

                vmul(z, x, x, fp32Mask, MODE_ZEROING);
                vbr(p, -691.0f / 319334400.0f);
                vbr(c, 31.0f / 1451520.0f); vmadd(p, z, c, fp32Mask, MODE_ZEROING);
                vbr(c, -17.0f / 80640.0f);  vmadd(p, z, c, fp32Mask, MODE_ZEROING);
                vbr(c, 1.0f / 480.0f);      vmadd(p, z, c, fp32Mask, MODE_ZEROING);
                vbr(c, -1.0f / 48.0f);      vmadd(p, z, c, fp32Mask, MODE_ZEROING);

                vmuls(half_x, x, 0.5f, fp32Mask, MODE_ZEROING);
                vmuls(zerr, z, -1.0f, fp32Mask, MODE_ZEROING);
                vmula(zerr, x, x, fp32Mask, MODE_ZEROING);
                vmuls(y, z, 0.25f, fp32Mask, MODE_ZEROING);
                vadd(sum, half_x, y, fp32Mask, MODE_ZEROING);
                vsub(b, sum, half_x, fp32Mask, MODE_ZEROING);
                vsub(tmp, sum, b, fp32Mask, MODE_ZEROING);
                vsub(err, half_x, tmp, fp32Mask, MODE_ZEROING);
                vsub(tmp, y, b, fp32Mask, MODE_ZEROING);
                vadd(err, err, tmp, fp32Mask, MODE_ZEROING);
                vmuls(zerr, zerr, 0.25f, fp32Mask, MODE_ZEROING);
                vadd(err, err, zerr, fp32Mask, MODE_ZEROING);
                vmul(z2, z, z, fp32Mask, MODE_ZEROING);
                vmadd(p, z2, err, fp32Mask, MODE_ZEROING);

                vbr(derivative, -691.0f / 26611200.0f);
                vbr(c, 31.0f / 145152.0f); vmadd(derivative, z, c, fp32Mask, MODE_ZEROING);
                vbr(c, -17.0f / 10080.0f); vmadd(derivative, z, c, fp32Mask, MODE_ZEROING);
                vbr(c, 1.0f / 80.0f);      vmadd(derivative, z, c, fp32Mask, MODE_ZEROING);
                vbr(c, -1.0f / 12.0f);     vmadd(derivative, z, c, fp32Mask, MODE_ZEROING);
                vbr(c, 0.5f);              vmadd(derivative, z, c, fp32Mask, MODE_ZEROING);
                vmadd(derivative, x, c, fp32Mask, MODE_ZEROING);
                vmula(p, l, derivative, fp32Mask, MODE_ZEROING);
                vadd(p, sum, p, fp32Mask, MODE_ZEROING);

                vmuls(regular, x, -1.0f, fp32Mask, MODE_ZEROING);
                vexp(regular, regular, fp32Mask, MODE_ZEROING);
                vadds(regular, regular, 1.0f, fp32Mask, MODE_ZEROING);
                vdiv(regular, x, regular, fp32Mask, MODE_ZEROING);
                vabs(absolute, x, fp32Mask, MODE_ZEROING);
                vcmps_lt(small, absolute, 0.5f, fp32Mask);
                vsel(approx, p, regular, small);
                vcmps_lt(neg_tail, x, -80.0f, fp32Mask);
                vmuls(tail_u, x, 0.5f, fp32Mask, MODE_ZEROING);
                vmins(tail_u, tail_u, 0.0f, fp32Mask, MODE_ZEROING);
                vexp(tail_u, tail_u, fp32Mask, MODE_ZEROING);
                vmins(tail_res, x, 0.0f, fp32Mask, MODE_ZEROING);
                vmaxs(tail_res, tail_res, -128.0f, fp32Mask, MODE_ZEROING);
                vmul(tail_res, tail_res, tail_u, fp32Mask, MODE_ZEROING);
                vmul(tail_res, tail_res, tail_u, fp32Mask, MODE_ZEROING);
                vsel(approx, tail_res, approx, neg_tail);

                // Exact BF16 publication point: FP32 -> BF16 (RINT) -> FP32
                vcvt(bf, approx, fp32Mask, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(approx, bf, bfMask, PART_EVEN);
                vsts(approx, out, static_cast<uint32_t>(row) * 128 + hOff, dist, fp32Mask);
            }
        }
        vcadd(ovf_acc, ovf_acc, fp32Mask, MODE_ZEROING);
        vsts(ovf_acc, fp, 0, distOne, sMask);
#undef A5_CONV_TAP_TWOSUM
    }
}

// Cold fallback triggered ONLY when ConvSiluRowsFusedA5 detects a non-finite TwoSum lane:
// recomputes non-finite lanes with exact huge/normal 4-tap distillation, evaluates exact
// compensated SiLU (matching SiluRowsA5 bit-for-bit), and merges only non-finite lanes.
template <typename Matrix, typename BfMatrix, typename Row>
__tf__ PTO_INTERNAL void ConvSiluRowsScaledFallbackA5(
    typename Matrix::TileDType __out__ acc_inout,
    typename BfMatrix::TileDType __in__ bf_input,
    typename Row::TileDType __in__ weights,
    typename Row::TileDType __in__ bias,
    uint16_t rows)
{
    using namespace pto;
    auto* bp = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(bf_input);
    auto* wp = (__ubuf__ float*)__cce_get_tile_ptr(weights);
    auto* biasp = (__ubuf__ float*)__cce_get_tile_ptr(bias);
    auto* out = (__ubuf__ float*)__cce_get_tile_ptr(acc_inout);
    __VEC_SCOPE__ {
        RegTensor<bfloat16_t> bf;
        RegTensor<float> biasReg, w0, w1, w2, w3;
        RegTensor<float> orig, zero, ps, x, a, l;
        RegTensor<float> h0, h1, h2, h3, n0, n1, n2, n3;
        RegTensor<float> h_hi, h_lo, n_hi, n_lo, u_hi, u_lo;
        RegTensor<float> s0, s1, e0, e1, e2, e3, e4, t0, m0, vtmp, ttmp;
        RegTensor<float> sum, b, err, z, z2, zerr, half_x, y, p, c, derivative;
        RegTensor<float> regular, absolute, tail_u, tail_res, approx;
        MaskReg bfMask = PSetWithType<half>(PAT_ALL);
        MaskReg fp32Mask = PSetWithType<float>(PAT_ALL);
        MaskReg is_fin, not_huge, h_is_small, h_is_zero, bias_is_small, res_fin;
        MaskReg small, neg_tail;
        constexpr auto dist = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();

        vbr(zero, 0.0f);
        for (uint16_t half = 0; half < 2; ++half) {
            const uint32_t hOff = static_cast<uint32_t>(half) * 64;
            vlds(biasReg, biasp, hOff, NORM);
            vlds(w0, wp, 0 * 128 + hOff, NORM);
            vlds(w1, wp, 1 * 128 + hOff, NORM);
            vlds(w2, wp, 2 * 128 + hOff, NORM);
            vlds(w3, wp, 3 * 128 + hOff, NORM);
            for (uint16_t row = 0; row < rows; ++row) {
                const uint32_t oOff = static_cast<uint32_t>(row) * 128 + hOff;
                vlds(orig, out, oOff, NORM);
                vmuls(vtmp, orig, 0.0f, fp32Mask, MODE_ZEROING);
                vcmps_eq(is_fin, vtmp, 0.0f, fp32Mask);

                vlds(bf, bp, static_cast<uint32_t>(row + 0) * 128 + hOff, UNPK_B16);
                vcvt(x, bf, bfMask, PART_EVEN);
                KDA_A5_SPLIT_TAP(x, w0, h0, n0);
                vlds(bf, bp, static_cast<uint32_t>(row + 1) * 128 + hOff, UNPK_B16);
                vcvt(x, bf, bfMask, PART_EVEN);
                KDA_A5_SPLIT_TAP(x, w1, h1, n1);
                vlds(bf, bp, static_cast<uint32_t>(row + 2) * 128 + hOff, UNPK_B16);
                vcvt(x, bf, bfMask, PART_EVEN);
                KDA_A5_SPLIT_TAP(x, w2, h2, n2);
                vlds(bf, bp, static_cast<uint32_t>(row + 3) * 128 + hOff, UNPK_B16);
                vcvt(x, bf, bfMask, PART_EVEN);
                KDA_A5_SPLIT_TAP(x, w3, h3, n3);

                KDA_A5_DISTILL4(h0, h1, h2, h3, h_hi, h_lo);
                KDA_A5_DISTILL4(n0, n1, n2, n3, n_hi, n_lo);
                KDA_A5_RECOMBINE_CONV(biasReg, h_hi, h_lo, n_hi, n_lo, a, l);

                // Exact compensated SiluRowsA5 on (a, l)
                vadd(sum, a, l, fp32Mask, MODE_ZEROING);
                vsub(b, sum, a, fp32Mask, MODE_ZEROING);
                vsub(ttmp, sum, b, fp32Mask, MODE_ZEROING);
                vsub(err, a, ttmp, fp32Mask, MODE_ZEROING);
                vsub(ttmp, l, b, fp32Mask, MODE_ZEROING);
                vadd(l, err, ttmp, fp32Mask, MODE_ZEROING);
                vadds(x, sum, 0.0f, fp32Mask, MODE_ZEROING);

                vmul(z, x, x, fp32Mask, MODE_ZEROING);
                vbr(p, -691.0f / 319334400.0f);
                vbr(c, 31.0f / 1451520.0f); vmadd(p, z, c, fp32Mask, MODE_ZEROING);
                vbr(c, -17.0f / 80640.0f);  vmadd(p, z, c, fp32Mask, MODE_ZEROING);
                vbr(c, 1.0f / 480.0f);      vmadd(p, z, c, fp32Mask, MODE_ZEROING);
                vbr(c, -1.0f / 48.0f);      vmadd(p, z, c, fp32Mask, MODE_ZEROING);

                vmuls(half_x, x, 0.5f, fp32Mask, MODE_ZEROING);
                vmuls(zerr, z, -1.0f, fp32Mask, MODE_ZEROING);
                vmula(zerr, x, x, fp32Mask, MODE_ZEROING);
                vmuls(y, z, 0.25f, fp32Mask, MODE_ZEROING);
                vadd(sum, half_x, y, fp32Mask, MODE_ZEROING);
                vsub(b, sum, half_x, fp32Mask, MODE_ZEROING);
                vsub(ttmp, sum, b, fp32Mask, MODE_ZEROING);
                vsub(err, half_x, ttmp, fp32Mask, MODE_ZEROING);
                vsub(ttmp, y, b, fp32Mask, MODE_ZEROING);
                vadd(err, err, ttmp, fp32Mask, MODE_ZEROING);
                vmuls(zerr, zerr, 0.25f, fp32Mask, MODE_ZEROING);
                vadd(err, err, zerr, fp32Mask, MODE_ZEROING);
                vmul(z2, z, z, fp32Mask, MODE_ZEROING);
                vmadd(p, z2, err, fp32Mask, MODE_ZEROING);

                vbr(derivative, -691.0f / 26611200.0f);
                vbr(c, 31.0f / 145152.0f); vmadd(derivative, z, c, fp32Mask, MODE_ZEROING);
                vbr(c, -17.0f / 10080.0f); vmadd(derivative, z, c, fp32Mask, MODE_ZEROING);
                vbr(c, 1.0f / 80.0f);      vmadd(derivative, z, c, fp32Mask, MODE_ZEROING);
                vbr(c, -1.0f / 12.0f);     vmadd(derivative, z, c, fp32Mask, MODE_ZEROING);
                vbr(c, 0.5f);              vmadd(derivative, z, c, fp32Mask, MODE_ZEROING);
                vmadd(derivative, x, c, fp32Mask, MODE_ZEROING);
                vmula(p, l, derivative, fp32Mask, MODE_ZEROING);
                vadd(p, sum, p, fp32Mask, MODE_ZEROING);

                vmuls(regular, x, -1.0f, fp32Mask, MODE_ZEROING);
                vexp(regular, regular, fp32Mask, MODE_ZEROING);
                vadds(regular, regular, 1.0f, fp32Mask, MODE_ZEROING);
                vdiv(regular, x, regular, fp32Mask, MODE_ZEROING);
                vabs(absolute, x, fp32Mask, MODE_ZEROING);
                vcmps_lt(small, absolute, 0.5f, fp32Mask);
                vsel(approx, p, regular, small);
                vcmps_lt(neg_tail, x, -80.0f, fp32Mask);
                vmuls(tail_u, x, 0.5f, fp32Mask, MODE_ZEROING);
                vmins(tail_u, tail_u, 0.0f, fp32Mask, MODE_ZEROING);
                vexp(tail_u, tail_u, fp32Mask, MODE_ZEROING);
                vmins(tail_res, x, 0.0f, fp32Mask, MODE_ZEROING);
                vmaxs(tail_res, tail_res, -128.0f, fp32Mask, MODE_ZEROING);
                vmul(tail_res, tail_res, tail_u, fp32Mask, MODE_ZEROING);
                vmul(tail_res, tail_res, tail_u, fp32Mask, MODE_ZEROING);
                vsel(approx, tail_res, approx, neg_tail);

                vcvt(bf, approx, fp32Mask, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(approx, bf, bfMask, PART_EVEN);
                vsel(approx, orig, approx, is_fin);
                vsts(approx, out, oOff, dist, fp32Mask);
            }
        }
    }
}
#undef KDA_A5_TWOSUM
#undef KDA_A5_SPLIT_TAP
#undef KDA_A5_DISTILL4
#undef KDA_A5_RECOMBINE_CONV

// Fused exact L2Norm + BF16 cast for Q/K (rows <= 64, cols == 128).
// Replaces 7 separate passes (TABS, TROWMAX, SplitSquaresRangeA5, 2x TROWSUM,
// NormDenominatorWithEpsilonA5, NormalizeSplitA5, TCVT) with ONE VF and 2 KiB scratch!
// Preserves 100% double-float precision including absmax > 2^60 rescaling.
template <typename BfOutTile, typename AccTile, typename ScratchTile>
__tf__ PTO_INTERNAL void NormalizeRowsFusedA5(
    typename BfOutTile::TileDType __out__ bf_out,
    typename AccTile::TileDType __out__ acc_inout,
    typename ScratchTile::TileDType __out__ scratch_buf,
    uint16_t rows)
{
    using namespace pto;
    auto* bop = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(bf_out);
    auto* xp = (__ubuf__ float*)__cce_get_tile_ptr(acc_inout);
    auto* sc = (__ubuf__ float*)__cce_get_tile_ptr(scratch_buf);
    // Scratch layout (8 * 64 floats = 2048 B):
    //   0: absmax[64], 64: sbits[64], 128: ibits[64], 192: eps[64],
    //   256: hi_sum[64], 320: lo_sum[64], 384: denom_d[64], 448: denom_de[64]
    __VEC_SCOPE__ {
        RegTensor<float> x0, x1, t0, t1, ms, m, scaled, zero;
        RegTensor<float> p0, p1, hi0, hi1, lo0, lo1, hs, ls;
        RegTensor<float> h, l, s, b, e, tmp, d, de, neg, eps, q0, q1, r0, r1;
        RegTensor<uint32_t> exponent, sbits, ibits, constant;
        RegTensor<bfloat16_t> bf0, bf1;
        MaskReg mask = PSetWithType<float>(PAT_ALL);
        MaskReg large;
        uint32_t one = 1;
        MaskReg sMask = CreatePredicate<float>(one);
        uint32_t row_count = rows;
        MaskReg row_mask = CreatePredicate<float>(row_count);
        constexpr auto dist = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();
        constexpr auto distOne = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_ONEPT>())>();

        mem_bar(VST_VLD);
        // Pass 1: per-row absmax across 128 lanes -> sc[0..rows-1]
        for (uint16_t row = 0; row < rows; ++row) {
            const uint32_t off = static_cast<uint32_t>(row) * 128;
            vlds(x0, xp, off, NORM);
            vlds(x1, xp, off + 64, NORM);
            vabs(t0, x0, mask, MODE_ZEROING);
            vabs(t1, x1, mask, MODE_ZEROING);
            vmax(t0, t0, t1, mask, MODE_ZEROING);
            vcmax(ms, t0, mask, MODE_ZEROING);
            vsts(ms, sc, row, distOne, sMask);
        }
        mem_bar(VST_VLD);

        // Pass 2: vectorized eps, sbits, ibits for all <=64 rows in ONE pass!
        vlds(m, sc, 0, NORM);
        vcmps_gt(large, m, 0x1p60f, row_mask);
        vbr(eps, 1.0e-6f);
        vbr(zero, 0.0f);
        vsel(eps, zero, eps, large);
        vsts(eps, sc, 192, dist, row_mask);
        vmuls(scaled, m, 0x1p-68f, row_mask, MODE_ZEROING);
        vsel(m, scaled, m, large);
        vmul(m, m, m, row_mask, MODE_ZEROING);
        vmaxs(m, m, 0x1p-24f, row_mask, MODE_ZEROING);
        vshrs(exponent, (RegTensor<uint32_t>&)m, 23, row_mask, MODE_ZEROING);
        vbr(constant, uint32_t(269));
        vsub(sbits, constant, exponent, row_mask, MODE_ZEROING);
        vbr(constant, uint32_t(15));
        vsub(ibits, exponent, constant, row_mask, MODE_ZEROING);
        vshls(sbits, sbits, 23, row_mask, MODE_ZEROING);
        vshls(ibits, ibits, 23, row_mask, MODE_ZEROING);
        vsts((RegTensor<float>&)sbits, sc, 64, dist, row_mask);
        vsts((RegTensor<float>&)ibits, sc, 128, dist, row_mask);
        mem_bar(VST_VLD);

        // Pass 3: split squares + exact hi/lo row reduction in registers
        for (uint16_t row = 0; row < rows; ++row) {
            const uint32_t off = static_cast<uint32_t>(row) * 128;
            vlds(m, sc, row, BRC_B32);
            vcmps_gt(large, m, 0x1p60f, mask);
            vlds((RegTensor<float>&)sbits, sc, 64 + row, BRC_B32);
            vlds((RegTensor<float>&)ibits, sc, 128 + row, BRC_B32);
            vlds(x0, xp, off, NORM);
            vlds(x1, xp, off + 64, NORM);
            vmuls(scaled, x0, 0x1p-68f, mask, MODE_ZEROING);
            vsel(x0, scaled, x0, large);
            vsts(x0, xp, off, dist, large);
            vmuls(scaled, x1, 0x1p-68f, mask, MODE_ZEROING);
            vsel(x1, scaled, x1, large);
            vsts(x1, xp, off + 64, dist, large);

            vmul(p0, x0, x0, mask, MODE_ZEROING);
            vmul(p1, x1, x1, mask, MODE_ZEROING);
            vmul(t0, p0, (RegTensor<float>&)sbits, mask, MODE_ZEROING);
            vmul(t1, p1, (RegTensor<float>&)sbits, mask, MODE_ZEROING);
            vadds(hi0, t0, 8388608.0f, mask, MODE_ZEROING);
            vadds(hi1, t1, 8388608.0f, mask, MODE_ZEROING);
            vadds(hi0, hi0, -8388608.0f, mask, MODE_ZEROING);
            vadds(hi1, hi1, -8388608.0f, mask, MODE_ZEROING);
            vsub(lo0, t0, hi0, mask, MODE_ZEROING);
            vsub(lo1, t1, hi1, mask, MODE_ZEROING);
            vmul(hi0, hi0, (RegTensor<float>&)ibits, mask, MODE_ZEROING);
            vmul(hi1, hi1, (RegTensor<float>&)ibits, mask, MODE_ZEROING);
            vmul(lo0, lo0, (RegTensor<float>&)ibits, mask, MODE_ZEROING);
            vmul(lo1, lo1, (RegTensor<float>&)ibits, mask, MODE_ZEROING);
            vadd(hi0, hi0, hi1, mask, MODE_ZEROING);
            vadd(lo0, lo0, lo1, mask, MODE_ZEROING);
            vcadd(hs, hi0, mask, MODE_ZEROING);
            vcadd(ls, lo0, mask, MODE_ZEROING);
            vsts(hs, sc, 256 + row, distOne, sMask);
            vsts(ls, sc, 320 + row, distOne, sMask);
        }
        mem_bar(VST_VLD);

        // Pass 4: vectorized NormDenominatorWithEpsilonA5 for all <=64 rows
        vlds(h, sc, 256, NORM);
        vlds(l, sc, 320, NORM);
        vlds(eps, sc, 192, NORM);
        vadd(s, h, eps, row_mask, MODE_ZEROING);
        vsub(b, s, h, row_mask, MODE_ZEROING);
        vsub(tmp, s, b, row_mask, MODE_ZEROING);
        vsub(e, h, tmp, row_mask, MODE_ZEROING);
        vsub(tmp, eps, b, row_mask, MODE_ZEROING);
        vadd(e, e, tmp, row_mask, MODE_ZEROING);
        vadd(l, l, e, row_mask, MODE_ZEROING);
        vsqrt(d, s, row_mask, MODE_ZEROING);
        vmuls(neg, d, -1.0f, row_mask, MODE_ZEROING);
        vmula(s, neg, d, row_mask, MODE_ZEROING);
        vadd(s, s, l, row_mask, MODE_ZEROING);
        vmuls(tmp, d, 2.0f, row_mask, MODE_ZEROING);
        vdiv(e, s, tmp, row_mask, MODE_ZEROING);
        vsts(d, sc, 384, dist, row_mask);
        vsts(e, sc, 448, dist, row_mask);
        mem_bar(VST_VLD);

        // Pass 5: compensated NormalizeSplitA5 + direct BF16 RINT pack store
        for (uint16_t row = 0; row < rows; ++row) {
            const uint32_t off = static_cast<uint32_t>(row) * 128;
            vlds(d, sc, 384 + row, BRC_B32);
            vlds(de, sc, 448 + row, BRC_B32);
            vlds(x0, xp, off, NORM);
            vlds(x1, xp, off + 64, NORM);

            vdiv(q0, x0, d, mask, MODE_ZEROING);
            vmuls(neg, q0, -1.0f, mask, MODE_ZEROING);
            vadds(r0, x0, 0.0f, mask, MODE_ZEROING);
            vmula(r0, neg, d, mask, MODE_ZEROING);
            vmula(r0, neg, de, mask, MODE_ZEROING);
            vdiv(r0, r0, d, mask, MODE_ZEROING);
            vadd(q0, q0, r0, mask, MODE_ZEROING);

            vdiv(q1, x1, d, mask, MODE_ZEROING);
            vmuls(neg, q1, -1.0f, mask, MODE_ZEROING);
            vadds(r1, x1, 0.0f, mask, MODE_ZEROING);
            vmula(r1, neg, d, mask, MODE_ZEROING);
            vmula(r1, neg, de, mask, MODE_ZEROING);
            vdiv(r1, r1, d, mask, MODE_ZEROING);
            vadd(q1, q1, r1, mask, MODE_ZEROING);

            vcvt(bf0, q0, mask, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(bf1, q1, mask, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(bf0, bop, off, PK_B32, mask);
            vsts(bf1, bop, off + 64, PK_B32, mask);
        }
    }
}

template <bool StoreBf16Direct, typename OutTile, typename BfInTile, typename RowTile, typename FlagTile>
__tf__ PTO_INTERNAL void ConvSiluFastA5Vf(
    typename OutTile::TileDType __out__ out_tile,
    typename FlagTile::TileDType __out__ bad_flag,
    typename BfInTile::TileDType __in__ bf_input,
    typename RowTile::TileDType __in__ weights,
    typename RowTile::TileDType __in__ bias,
    uint16_t rows,
    uint16_t chunk_slot)
{
    using namespace pto;
    auto* bp = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(bf_input);
    auto* wp = (__ubuf__ float*)__cce_get_tile_ptr(weights);
    auto* biasp = (__ubuf__ float*)__cce_get_tile_ptr(bias);
    auto* fp = (__ubuf__ float*)__cce_get_tile_ptr(bad_flag);
    __VEC_SCOPE__ {
        RegTensor<bfloat16_t> bf;
        RegTensor<float> biasReg, abias, w0, w1, w2, w3, aw0, aw1, aw2, aw3;
        RegTensor<float> x0, x1, x2, x3, ax0, ax1, ax2, ax3;
        RegTensor<float> a, asum, t, aa, reg;
        RegTensor<float> bad_cnt, max_diff, min_a;
        MaskReg bfMask = PSetWithType<half>(PAT_ALL);
        MaskReg fp32Mask = PSetWithType<float>(PAT_ALL);
        MaskReg m_cancel, m_neg;
        uint32_t one = 1;
        MaskReg sMask = CreatePredicate<float>(one);
        constexpr auto dist = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();
        constexpr auto distOne = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_ONEPT>())>();

        vbr(bad_cnt, 0.0f);
        vbr(max_diff, 0.0f);
        vbr(min_a, 0.0f);

        // 4-way rotated 3-tap register sliding window: 1 vlds+vcvt+vabs/row instead of 4x!
#define A5_CONV_SLIDE_ROW(R_VAL, XA, AXA, XB, AXB, XC, AXC, XD, AXD) \
        do { \
            const uint32_t outOff = static_cast<uint32_t>(R_VAL) * 128 + hOff; \
            vlds(bf, bp, static_cast<uint32_t>((R_VAL) + 3) * 128 + hOff, UNPK_B16); \
            vcvt(XD, bf, bfMask, PART_EVEN); \
            vabs(AXD, XD, fp32Mask, MODE_ZEROING); \
            a = biasReg; \
            asum = abias; \
            vmula(a, XA, w0, fp32Mask, MODE_ZEROING); \
            vmula(asum, AXA, aw0, fp32Mask, MODE_ZEROING); \
            vmula(a, XB, w1, fp32Mask, MODE_ZEROING); \
            vmula(asum, AXB, aw1, fp32Mask, MODE_ZEROING); \
            vmula(a, XC, w2, fp32Mask, MODE_ZEROING); \
            vmula(asum, AXC, aw2, fp32Mask, MODE_ZEROING); \
            vmula(a, XD, w3, fp32Mask, MODE_ZEROING); \
            vmula(asum, AXD, aw3, fp32Mask, MODE_ZEROING); \
            vmuls(t, asum, 0.0f, fp32Mask, MODE_ZEROING); \
            vadd(bad_cnt, bad_cnt, t, fp32Mask, MODE_ZEROING); \
            vabs(aa, a, fp32Mask, MODE_ZEROING); \
            vmaxs(aa, aa, 0x1p-16f, fp32Mask, MODE_ZEROING); \
            vmuls(aa, aa, 131072.0f, fp32Mask, MODE_ZEROING); \
            vsub(t, asum, aa, fp32Mask, MODE_ZEROING); \
            vmax(max_diff, max_diff, t, fp32Mask, MODE_ZEROING); \
            vmin(min_a, min_a, a, fp32Mask, MODE_ZEROING); \
            vmuls(reg, a, -1.0f, fp32Mask, MODE_ZEROING); \
            vexp(reg, reg, fp32Mask, MODE_ZEROING); \
            vadds(reg, reg, 1.0f, fp32Mask, MODE_ZEROING); \
            vdiv(reg, a, reg, fp32Mask, MODE_ZEROING); \
            vcvt(bf, reg, fp32Mask, ROUND_R, RS_DISABLE, PART_EVEN); \
            if constexpr (StoreBf16Direct) { \
                auto* bop = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(out_tile); \
                vsts(bf, bop, outOff, PK_B32, fp32Mask); \
            } else { \
                auto* fop = (__ubuf__ float*)__cce_get_tile_ptr(out_tile); \
                vcvt(reg, bf, bfMask, PART_EVEN); \
                vsts(reg, fop, outOff, dist, fp32Mask); \
            } \
        } while (0)

        for (uint16_t half = 0; half < 2; ++half) {
            const uint32_t hOff = static_cast<uint32_t>(half) * 64;
            vlds(biasReg, biasp, hOff, NORM);
            vabs(abias, biasReg, fp32Mask, MODE_ZEROING);
            vlds(w0, wp, 0 * 128 + hOff, NORM);
            vlds(w1, wp, 1 * 128 + hOff, NORM);
            vlds(w2, wp, 2 * 128 + hOff, NORM);
            vlds(w3, wp, 3 * 128 + hOff, NORM);
            vabs(aw0, w0, fp32Mask, MODE_ZEROING);
            vabs(aw1, w1, fp32Mask, MODE_ZEROING);
            vabs(aw2, w2, fp32Mask, MODE_ZEROING);
            vabs(aw3, w3, fp32Mask, MODE_ZEROING);

            // Preload initial 3-tap history window (rows 0, 1, 2)
            vlds(bf, bp, 0 * 128 + hOff, UNPK_B16);
            vcvt(x0, bf, bfMask, PART_EVEN);
            vabs(ax0, x0, fp32Mask, MODE_ZEROING);
            vlds(bf, bp, 1 * 128 + hOff, UNPK_B16);
            vcvt(x1, bf, bfMask, PART_EVEN);
            vabs(ax1, x1, fp32Mask, MODE_ZEROING);
            vlds(bf, bp, 2 * 128 + hOff, UNPK_B16);
            vcvt(x2, bf, bfMask, PART_EVEN);
            vabs(ax2, x2, fp32Mask, MODE_ZEROING);

            const uint16_t blocks4 = static_cast<uint16_t>(rows >> 2);
            const uint16_t rows4 = static_cast<uint16_t>(blocks4 << 2);
            const uint16_t tail = static_cast<uint16_t>(rows - rows4);
            for (uint16_t b4 = 0; b4 < blocks4; ++b4) {
                const uint16_t row = static_cast<uint16_t>(b4 << 2);
                A5_CONV_SLIDE_ROW(row + 0, x0, ax0, x1, ax1, x2, ax2, x3, ax3);
                A5_CONV_SLIDE_ROW(row + 1, x1, ax1, x2, ax2, x3, ax3, x0, ax0);
                A5_CONV_SLIDE_ROW(row + 2, x2, ax2, x3, ax3, x0, ax0, x1, ax1);
                A5_CONV_SLIDE_ROW(row + 3, x3, ax3, x0, ax0, x1, ax1, x2, ax2);
            }
            for (uint16_t rem = 0; rem < tail; ++rem) {
                const uint16_t row = static_cast<uint16_t>(rows4 + rem);
                A5_CONV_SLIDE_ROW(row, x0, ax0, x1, ax1, x2, ax2, x3, ax3);
                x0 = x1; ax0 = ax1;
                x1 = x2; ax1 = ax2;
                x2 = x3; ax2 = ax3;
            }
        }
#undef A5_CONV_SLIDE_ROW
        vbr(x0, 1.0f);
        vbr(x1, 0.0f);
        vcmps_gt(m_cancel, max_diff, 0.0f, fp32Mask);
        vsel(t, x0, x1, m_cancel);
        vadd(bad_cnt, bad_cnt, t, fp32Mask, MODE_ZEROING);
        vcmps_lt(m_neg, min_a, -80.0f, fp32Mask);
        vsel(t, x0, x1, m_neg);
        vadd(bad_cnt, bad_cnt, t, fp32Mask, MODE_ZEROING);
        vcadd(bad_cnt, bad_cnt, fp32Mask, MODE_ZEROING);
        // Record per-chunk flag (fp[16..263] or sink fp[15]) and accumulate into group fp[0].
        vsts(bad_cnt, fp, static_cast<uint32_t>(chunk_slot), distOne, sMask);
        mem_bar(VST_VLD);
        vlds(t, fp, 0, BRC_B32);
        vadd(bad_cnt, bad_cnt, t, sMask, MODE_ZEROING);
        vsts(bad_cnt, fp, 0, distOne, sMask);
    }
}

template <typename BfOutTile, typename AccTile>
__tf__ PTO_INTERNAL void PackFp32ToBf16RowsA5Vf(
    typename BfOutTile::TileDType __out__ bf_out,
    typename AccTile::TileDType __in__ acc_in,
    uint16_t rows)
{
    using namespace pto;
    auto* bop = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(bf_out);
    auto* xp = (__ubuf__ float*)__cce_get_tile_ptr(acc_in);
    __VEC_SCOPE__ {
        RegTensor<float> x;
        RegTensor<bfloat16_t> bf;
        MaskReg mask = PSetWithType<float>(PAT_ALL);
        const uint16_t blks = static_cast<uint16_t>(rows * 2);
        for (uint16_t b = 0; b < blks; ++b) {
            const uint32_t off = static_cast<uint32_t>(b) * 64;
            vlds(x, xp, off, NORM);
            vcvt(bf, x, mask, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(bf, bop, off, PK_B32, mask);
        }
    }
}

template <typename BfOutTile, typename AccTile, typename ScratchTile, typename FlagTile>
__tf__ PTO_INTERNAL void NormalizeFastA5Vf(
    typename BfOutTile::TileDType __out__ bf_out,
    typename ScratchTile::TileDType __out__ sc_buf,
    typename FlagTile::TileDType __out__ flag_buf,
    typename AccTile::TileDType __in__ acc_in,
    uint16_t rows,
    uint16_t chunk_slot)
{
    using namespace pto;
    auto* bop = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(bf_out);
    auto* sc = (__ubuf__ float*)__cce_get_tile_ptr(sc_buf);
    auto* fp = (__ubuf__ float*)__cce_get_tile_ptr(flag_buf);
    auto* xp = (__ubuf__ float*)__cce_get_tile_ptr(acc_in);
    // sc[0..63]: sum_sq; sc[64..127]: inv_norm; fp[8]: accumulated large_flag (0.0f if all <= 2^60).
    __VEC_SCOPE__ {
        RegTensor<float> x0a, x1a, x0b, x1b, p0a, p0b, a0, a1, s, m, inva, invb, one_v, zero_v, bad;
        RegTensor<bfloat16_t> bf0a, bf1a, bf0b, bf1b;
        MaskReg mask = PSetWithType<float>(PAT_ALL);
        MaskReg large;
        uint32_t one = 1;
        MaskReg sMask = CreatePredicate<float>(one);
        uint32_t row_count = rows;
        MaskReg row_mask = CreatePredicate<float>(row_count);
        constexpr auto dist = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();
        constexpr auto distOne = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_ONEPT>())>();

        mem_bar(VST_VLD);
        vbr(bad, 0.0f);
        vbr(one_v, 1.0f);
        vbr(zero_v, 0.0f);
        const uint16_t rPairs = static_cast<uint16_t>(rows >> 1);
        for (uint16_t p = 0; p < rPairs; ++p) {
            const uint32_t oA = static_cast<uint32_t>(p * 2) * 128;
            const uint32_t oB = oA + 128;
            vlds(x0a, xp, oA, NORM);
            vlds(x1a, xp, oA + 64, NORM);
            vlds(x0b, xp, oB, NORM);
            vlds(x1b, xp, oB + 64, NORM);
            vabs(a0, x0a, mask, MODE_ZEROING);
            vabs(a1, x1a, mask, MODE_ZEROING);
            vmax(a0, a0, a1, mask, MODE_ZEROING);
            vmax(bad, bad, a0, mask, MODE_ZEROING);
            vabs(a0, x0b, mask, MODE_ZEROING);
            vabs(a1, x1b, mask, MODE_ZEROING);
            vmax(a0, a0, a1, mask, MODE_ZEROING);
            vmax(bad, bad, a0, mask, MODE_ZEROING);
            vmul(p0a, x0a, x0a, mask, MODE_ZEROING);
            vmul(p0b, x0b, x0b, mask, MODE_ZEROING);
            vmula(p0a, x1a, x1a, mask, MODE_ZEROING);
            vmula(p0b, x1b, x1b, mask, MODE_ZEROING);
            vcadd(s, p0a, mask, MODE_ZEROING);
            vcadd(m, p0b, mask, MODE_ZEROING);
            vsts(s, sc, p * 2, distOne, sMask);
            vsts(m, sc, p * 2 + 1, distOne, sMask);
        }
        if (rows & 1) {
            const uint16_t row = static_cast<uint16_t>(rows - 1);
            const uint32_t off = static_cast<uint32_t>(row) * 128;
            vlds(x0a, xp, off, NORM);
            vlds(x1a, xp, off + 64, NORM);
            vabs(a0, x0a, mask, MODE_ZEROING);
            vabs(a1, x1a, mask, MODE_ZEROING);
            vmax(a0, a0, a1, mask, MODE_ZEROING);
            vmax(bad, bad, a0, mask, MODE_ZEROING);
            vmul(p0a, x0a, x0a, mask, MODE_ZEROING);
            vmula(p0a, x1a, x1a, mask, MODE_ZEROING);
            vcadd(s, p0a, mask, MODE_ZEROING);
            vsts(s, sc, row, distOne, sMask);
        }
        mem_bar(VST_VLD);

        vlds(s, sc, 0, NORM);
        // Check large absmax (> 2^60) OR any non-finite sum-of-squares s and accumulate into fp[8]!
        vcmps_gt(large, bad, 0x1p60f, mask);
        vsel(a0, one_v, zero_v, large);
        vmuls(p0a, s, 0.0f, row_mask, MODE_ZEROING);
        vadd(a0, a0, p0a, mask, MODE_ZEROING);
        vcadd(bad, a0, mask, MODE_ZEROING);
        vsts(bad, fp, static_cast<uint32_t>(chunk_slot), distOne, sMask);
        vlds(p0b, fp, 8, BRC_B32);
        vadd(bad, bad, p0b, sMask, MODE_ZEROING);
        vsts(bad, fp, 8, distOne, sMask);

        vadds(s, s, 1.0e-6f, row_mask, MODE_ZEROING);
        vsqrt(m, s, row_mask, MODE_ZEROING);
        vdiv(inva, one_v, m, row_mask, MODE_ZEROING);
        vsts(inva, sc, 64, dist, row_mask);
        mem_bar(VST_VLD);

        for (uint16_t p = 0; p < rPairs; ++p) {
            const uint32_t oA = static_cast<uint32_t>(p * 2) * 128;
            const uint32_t oB = oA + 128;
            vlds(inva, sc, 64 + p * 2, BRC_B32);
            vlds(invb, sc, 64 + p * 2 + 1, BRC_B32);
            vlds(x0a, xp, oA, NORM);
            vlds(x1a, xp, oA + 64, NORM);
            vlds(x0b, xp, oB, NORM);
            vlds(x1b, xp, oB + 64, NORM);
            vmul(x0a, x0a, inva, mask, MODE_ZEROING);
            vmul(x1a, x1a, inva, mask, MODE_ZEROING);
            vmul(x0b, x0b, invb, mask, MODE_ZEROING);
            vmul(x1b, x1b, invb, mask, MODE_ZEROING);
            vcvt(bf0a, x0a, mask, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(bf1a, x1a, mask, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(bf0b, x0b, mask, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(bf1b, x1b, mask, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(bf0a, bop, oA, PK_B32, mask);
            vsts(bf1a, bop, oA + 64, PK_B32, mask);
            vsts(bf0b, bop, oB, PK_B32, mask);
            vsts(bf1b, bop, oB + 64, PK_B32, mask);
        }
        if (rows & 1) {
            const uint16_t row = static_cast<uint16_t>(rows - 1);
            const uint32_t off = static_cast<uint32_t>(row) * 128;
            vlds(inva, sc, 64 + row, BRC_B32);
            vlds(x0a, xp, off, NORM);
            vlds(x1a, xp, off + 64, NORM);
            vmul(x0a, x0a, inva, mask, MODE_ZEROING);
            vmul(x1a, x1a, inva, mask, MODE_ZEROING);
            vcvt(bf0a, x0a, mask, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(bf1a, x1a, mask, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(bf0a, bop, off, PK_B32, mask);
            vsts(bf1a, bop, off + 64, PK_B32, mask);
        }
    }
}

template <typename BfTile>
__tf__ PTO_INTERNAL void ZeroBf16RowsA5Vf(
    typename BfTile::TileDType __out__ bf_out,
    uint16_t rows)
{
    using namespace pto;
    auto* dst = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(bf_out);
    __VEC_SCOPE__ {
        RegTensor<float> z;
        RegTensor<bfloat16_t> bf;
        MaskReg mask = PSetWithType<float>(PAT_ALL);
        vbr(z, 0.0f);
        vcvt(bf, z, mask, ROUND_R, RS_DISABLE, PART_EVEN);
        const uint16_t blks = static_cast<uint16_t>(rows * 2);
        for (uint16_t b = 0; b < blks; ++b) {
            vsts(bf, dst, static_cast<uint32_t>(b) * 64, PK_B32, mask);
        }
    }
}

AICORE inline void WaitConvPrefetchA5(uint32_t id)
{
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(id));
}

template <typename TileT>
AICORE inline void LoadConvPrefetchA5(TileT& tile, __gm__ bfloat16_t* ptr,
                                      int rows, int cols, int stride, uint32_t id)
{
    const event_t event = static_cast<event_t>(id);
    set_flag(PIPE_V, PIPE_MTE2, event);
    wait_flag(PIPE_V, PIPE_MTE2, event);
    GM<bfloat16_t> gm(ptr, GS(1, 1, 1, rows, cols), ST(stride));
    TLOAD(tile, gm);
    set_flag(PIPE_MTE2, PIPE_V, event);
}
#endif
#endif

#if defined(__DAV_C310_VEC__)
template <typename Matrix, typename BfMatrix, typename Row>
__tf__ PTO_INTERNAL void GateRowsVFA5(
    typename Matrix::TileDType __out__ output,
    typename Row::TileDType __out__ carry,
    typename BfMatrix::TileDType __in__ bf_input,
    typename Row::TileDType __in__ bias,
    typename Row::TileDType __in__ scale,
    typename Row::TileDType __in__ cumulative,
    uint16_t rows)
{
    using namespace pto;
    auto* gp = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(bf_input);
    auto* bp = (__ubuf__ float*)__cce_get_tile_ptr(bias);
    auto* xp = (__ubuf__ float*)__cce_get_tile_ptr(scale);
    auto* cp = (__ubuf__ float*)__cce_get_tile_ptr(cumulative);
    auto* op = (__ubuf__ float*)__cce_get_tile_ptr(output);
    auto* np = (__ubuf__ float*)__cce_get_tile_ptr(carry);
    __VEC_SCOPE__ {
        RegTensor<bfloat16_t> bf;
        RegTensor<float> gate, biasReg, sPre, scale1, scale2, sum, value, negFive;
        MaskReg bfMask = PSetWithType<half>(PAT_ALL);
        MaskReg fp32Mask = PSetWithType<float>(PAT_ALL);
        constexpr auto dist = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();
        vlds(sPre, xp, 0, BRC_B32);
        vlds(scale1, xp, 1, BRC_B32);
        vlds(scale2, xp, 2, BRC_B32);
        vmuls(scale2, scale2, -1.0f, fp32Mask, MODE_ZEROING);
        vbr(negFive, -5.0f);
        for (uint16_t half = 0; half < 2; ++half) {
            const uint32_t halfOffset = static_cast<uint32_t>(half) * 64;
            vlds(biasReg, bp, halfOffset, NORM);
            vlds(sum, cp, halfOffset, NORM);
            for (uint16_t row = 0; row < rows; ++row) {
                const uint32_t offset = static_cast<uint32_t>(row) * 128 + halfOffset;
                vlds(bf, gp, offset, UNPK_B16);
                vcvt(gate, bf, bfMask, PART_EVEN);
                vmadd(gate, sPre, biasReg, fp32Mask, MODE_ZEROING);
                vmul(gate, gate, scale1, fp32Mask, MODE_ZEROING);
                vmul(gate, gate, scale2, fp32Mask, MODE_ZEROING);
                vexp(gate, gate, fp32Mask, MODE_ZEROING);
                vadds(gate, gate, 1.0f, fp32Mask, MODE_ZEROING);
                vdiv(value, negFive, gate, fp32Mask, MODE_ZEROING);
                vadd(sum, sum, value, fp32Mask, MODE_ZEROING);
                vsts(sum, op, offset, dist, fp32Mask);
            }
            vsts(sum, np, halfOffset, dist, fp32Mask);
        }
    }
}

template <typename Matrix, typename BfMatrix, typename Row>
__tf__ PTO_INTERNAL void GateChunk64VFA5(
    typename Matrix::TileDType __out__ output,
    typename BfMatrix::TileDType __in__ bf_input,
    typename Row::TileDType __in__ bias,
    typename Row::TileDType __in__ scale,
    uint16_t rows)
{
    using namespace pto;
    auto* gp = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(bf_input);
    auto* bp = (__ubuf__ float*)__cce_get_tile_ptr(bias);
    auto* xp = (__ubuf__ float*)__cce_get_tile_ptr(scale);
    auto* op = (__ubuf__ float*)__cce_get_tile_ptr(output);
    __VEC_SCOPE__ {
        // 4-way (2 rows x 2 halves) interleaved vexp/vdiv hides full latency while
        // preserving exact sequential FP32 row-by-row cumsum order!
        RegTensor<bfloat16_t> bf0a, bf1a, bf0b, bf1b;
        RegTensor<float> sPre, scale1, scale2, negFive;
        RegTensor<float> bias0, bias1, sum0, sum1;
        RegTensor<float> g0a, g1a, g0b, g1b, v0a, v1a, v0b, v1b;
        MaskReg bfMask = PSetWithType<half>(PAT_ALL);
        MaskReg fp32Mask = PSetWithType<float>(PAT_ALL);
        constexpr auto dist = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();

        vlds(sPre, xp, 0, BRC_B32);
        vlds(scale1, xp, 1, BRC_B32);
        vlds(scale2, xp, 2, BRC_B32);
        vmuls(scale2, scale2, -1.0f, fp32Mask, MODE_ZEROING);
        vbr(negFive, -5.0f);
        vlds(bias0, bp, 0, NORM);
        vlds(bias1, bp, 64, NORM);
        vbr(sum0, 0.0f);
        vbr(sum1, 0.0f);

        const uint16_t rPairs = static_cast<uint16_t>(rows >> 1);
        for (uint16_t p = 0; p < rPairs; ++p) {
            const uint32_t oA = static_cast<uint32_t>(p * 2) * 128;
            const uint32_t oB = oA + 128;
            vlds(bf0a, gp, oA, UNPK_B16);
            vlds(bf1a, gp, oA + 64, UNPK_B16);
            vlds(bf0b, gp, oB, UNPK_B16);
            vlds(bf1b, gp, oB + 64, UNPK_B16);
            vcvt(g0a, bf0a, bfMask, PART_EVEN);
            vcvt(g1a, bf1a, bfMask, PART_EVEN);
            vcvt(g0b, bf0b, bfMask, PART_EVEN);
            vcvt(g1b, bf1b, bfMask, PART_EVEN);
            vmadd(g0a, sPre, bias0, fp32Mask, MODE_ZEROING);
            vmadd(g1a, sPre, bias1, fp32Mask, MODE_ZEROING);
            vmadd(g0b, sPre, bias0, fp32Mask, MODE_ZEROING);
            vmadd(g1b, sPre, bias1, fp32Mask, MODE_ZEROING);
            vmul(g0a, g0a, scale1, fp32Mask, MODE_ZEROING);
            vmul(g1a, g1a, scale1, fp32Mask, MODE_ZEROING);
            vmul(g0b, g0b, scale1, fp32Mask, MODE_ZEROING);
            vmul(g1b, g1b, scale1, fp32Mask, MODE_ZEROING);
            vmul(g0a, g0a, scale2, fp32Mask, MODE_ZEROING);
            vmul(g1a, g1a, scale2, fp32Mask, MODE_ZEROING);
            vmul(g0b, g0b, scale2, fp32Mask, MODE_ZEROING);
            vmul(g1b, g1b, scale2, fp32Mask, MODE_ZEROING);
            vexp(g0a, g0a, fp32Mask, MODE_ZEROING);
            vexp(g1a, g1a, fp32Mask, MODE_ZEROING);
            vexp(g0b, g0b, fp32Mask, MODE_ZEROING);
            vexp(g1b, g1b, fp32Mask, MODE_ZEROING);
            vadds(g0a, g0a, 1.0f, fp32Mask, MODE_ZEROING);
            vadds(g1a, g1a, 1.0f, fp32Mask, MODE_ZEROING);
            vadds(g0b, g0b, 1.0f, fp32Mask, MODE_ZEROING);
            vadds(g1b, g1b, 1.0f, fp32Mask, MODE_ZEROING);
            vdiv(v0a, negFive, g0a, fp32Mask, MODE_ZEROING);
            vdiv(v1a, negFive, g1a, fp32Mask, MODE_ZEROING);
            vdiv(v0b, negFive, g0b, fp32Mask, MODE_ZEROING);
            vdiv(v1b, negFive, g1b, fp32Mask, MODE_ZEROING);
            vadd(sum0, sum0, v0a, fp32Mask, MODE_ZEROING);
            vadd(sum1, sum1, v1a, fp32Mask, MODE_ZEROING);
            vsts(sum0, op, oA, dist, fp32Mask);
            vsts(sum1, op, oA + 64, dist, fp32Mask);
            vadd(sum0, sum0, v0b, fp32Mask, MODE_ZEROING);
            vadd(sum1, sum1, v1b, fp32Mask, MODE_ZEROING);
            vsts(sum0, op, oB, dist, fp32Mask);
            vsts(sum1, op, oB + 64, dist, fp32Mask);
        }
        if (rows & 1) {
            const uint32_t oA = static_cast<uint32_t>(rows - 1) * 128;
            vlds(bf0a, gp, oA, UNPK_B16);
            vlds(bf1a, gp, oA + 64, UNPK_B16);
            vcvt(g0a, bf0a, bfMask, PART_EVEN);
            vcvt(g1a, bf1a, bfMask, PART_EVEN);
            vmadd(g0a, sPre, bias0, fp32Mask, MODE_ZEROING);
            vmadd(g1a, sPre, bias1, fp32Mask, MODE_ZEROING);
            vmul(g0a, g0a, scale1, fp32Mask, MODE_ZEROING);
            vmul(g1a, g1a, scale1, fp32Mask, MODE_ZEROING);
            vmul(g0a, g0a, scale2, fp32Mask, MODE_ZEROING);
            vmul(g1a, g1a, scale2, fp32Mask, MODE_ZEROING);
            vexp(g0a, g0a, fp32Mask, MODE_ZEROING);
            vexp(g1a, g1a, fp32Mask, MODE_ZEROING);
            vadds(g0a, g0a, 1.0f, fp32Mask, MODE_ZEROING);
            vadds(g1a, g1a, 1.0f, fp32Mask, MODE_ZEROING);
            vdiv(v0a, negFive, g0a, fp32Mask, MODE_ZEROING);
            vdiv(v1a, negFive, g1a, fp32Mask, MODE_ZEROING);
            vadd(sum0, sum0, v0a, fp32Mask, MODE_ZEROING);
            vadd(sum1, sum1, v1a, fp32Mask, MODE_ZEROING);
            vsts(sum0, op, oA, dist, fp32Mask);
            vsts(sum1, op, oA + 64, dist, fp32Mask);
        }
    }
}

AICORE inline void GateRowsA5(FrontScratch& s, const Args& a, const TilingData& t,
                              __gm__ uint8_t* ws, const Workspace& w,
                              int64_t head, int64_t gtoken, int64_t ltoken,
                              int64_t win_tokens, int rows)
{
    constexpr int R = kFrontendRowsA5;
    ND<float, R, 128, DYNAMIC> gate(rows);
    ND<bfloat16_t, R, 128, DYNAMIC> bf(rows);
    ND<float, R, 8, DYNAMIC, 1> betas(rows);
    ND<float, 1, 128> bias, scale;
    constexpr int Base = 24576, F = R * 128 * sizeof(float);
    TASSIGN(gate, Base);
    TASSIGN(bf, Base + F);
    TASSIGN(betas, Base + F + F / 2);
    TASSIGN(bias, 16384);
    TASSIGN(scale, 16896);

    SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
    {
        GM<bfloat16_t> ggm(a.gate + (gtoken * t.heads + head) * 128,
                           GS(1, 1, 1, rows, 128), ST(t.heads * 128));
        TLOAD(bf, ggm);
        GM<float> bgm(a.beta + gtoken * t.heads + head,
                      GS(1, 1, 1, rows, 1), ST(t.heads));
        TLOAD(betas, bgm);
    }
    SetWaitFlag<PIPE_MTE2, PIPE_V>(0);

    GateRowsVFA5<decltype(gate), decltype(bf), decltype(bias)>(
        gate.data(), s.cumulative.data(), bf.data(), bias.data(), scale.data(),
        s.cumulative.data(), static_cast<uint16_t>(rows));

    SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
    {
        GM<float> gdst(reinterpret_cast<__gm__ float*>(ws + w.g) +
                           (head * win_tokens + ltoken) * 128,
                       GS(1, 1, 1, rows, 128), ST(128));
        TSTORE(gdst, gate);
        GM<float> bdst(reinterpret_cast<__gm__ float*>(ws + w.beta) +
                           head * win_tokens + ltoken,
                       GS(1, 1, 1, rows, 1), ST(1));
        TSTORE(bdst, betas);
    }
    SetWaitFlag<PIPE_MTE3, PIPE_V>(0);
    SetWaitFlag<PIPE_MTE3, PIPE_MTE2>(0);
}

// A5 C=64 High-Throughput Windowed Prepare:
//   - Phase 1: Conv+SiLU+Norm split across (head, part in {0,1,2}, chunk_64) = 3*chunks*heads tasks!
//     Saturates all 64 AIVs even at short T=128, eliminates scalar first-3-tokens loop,
//     uses fast-path ConvSiluFastA5Vf + NormalizeFastA5Vf with exact fallback on extreme/cancel rows,
//     stores V directly as BF16 (2x less GM traffic), and writes conv_state_out directly from UB!
//   - Phase 2: Gate+Beta split across (head, chunk_64) with chunk-local 64-token cumsum.
AICORE inline void ResolveChunkA5(const Args& a, const TilingData& t,
                                  int64_t win_start, int64_t win_len, bool streaming,
                                  int64_t chunk_in, int64_t& b_out, int64_t& seq_begin,
                                  int64_t& seq_end, int64_t& gstart, int64_t& gend, int64_t& lstart)
{
    constexpr int64_t C = kA5ChunkSize;
    if (streaming) {
        b_out = 0;
        seq_begin = 0;
        seq_end = t.tokens;
        lstart = chunk_in * C;
        const int64_t lend = (lstart + C < win_len) ? (lstart + C) : win_len;
        gstart = win_start + lstart;
        gend = win_start + lend;
    } else {
        int64_t ch = chunk_in;
        int64_t b = 0;
        for (; b < t.batch; ++b) {
            const int64_t n = (a.cu[b + 1] - a.cu[b] + C - 1) / C;
            if (ch < n) break;
            ch -= n;
        }
        b_out = b;
        seq_begin = a.cu[b];
        seq_end = a.cu[b + 1];
        gstart = seq_begin + ch * C;
        gend = (gstart + C < seq_end) ? (gstart + C) : seq_end;
        lstart = gstart;
    }
}

AICORE KDA_ARCH_INLINE void PrepareWindowA5(const Args& a, const TilingData& t, __gm__ uint8_t* ws,
                                            const Workspace& w, int64_t win_start, int64_t win_len,
                                            bool streaming)
{
    constexpr int64_t C = kA5ChunkSize;  // 64
    constexpr int R = 64;
    constexpr int InputRows = R + 3;
    set_mask_norm();
    set_vector_mask(-1, -1);
    const int64_t core = get_block_idx() * 2 + get_subblockid();
    const int64_t cores = get_block_num() * 2;
    const int64_t channels = t.heads * 384;

    int64_t chunks = 0;
    if (streaming) {
        chunks = (win_len + C - 1) / C;
    } else {
        for (int64_t b = 0; b < t.batch; ++b) {
            chunks += (a.cu[b + 1] - a.cu[b] + C - 1) / C;
        }
    }
    if (chunks == 0) return;

    FrontScratch s;
    s.Init();

    // ─── Phase 1: Conv + SiLU + Norm across (head, part, chunk_64) ──────────
    const int64_t total_conv = t.heads * 3 * chunks;
    const int64_t conv_begin = (core * total_conv) / cores;
    const int64_t conv_end = ((core + 1) * total_conv) / cores;
    if (conv_begin < conv_end) {
        // UB layout (<= 132 KiB <= 256 KiB), double-buffered bf_in[2] + bf_out[2]:
        //   8192:  param_w [4, 128] FP32 (2048 B)
        //  10240:  param_b [1, 128] FP32 (512 B)
        //  24576:  acc [64, 128] FP32 (32768 B)
        //  57344:  bf_out0 [64, 128] BF16 (16384 B)
        //  73728:  bf_out1 [64, 128] BF16 (16384 B)
        //  90112:  norm_scratch [8, 64] FP32 (2048 B)
        //  92160:  conv_flag [1, 512] FP32 (2048 B; [0]: group conv_bad, [8]: group large_norm,
        //          [15]: overflow sink, [16..263]: per-chunk conv_bad, [264..511]: per-chunk large_norm)
        //  94208:  bf_in0 [67, 128] BF16 (17152 B -> pad 17408 B)
        // 111616:  bf_in1 [67, 128] BF16 (17152 B -> ends 128768 B)
        constexpr int W_UB = 8192;
        constexpr int B_UB = 10240;
        constexpr int ACC_UB = 24576;
        constexpr int BFOUT0_UB = 57344;
        constexpr int BFOUT1_UB = 73728;
        constexpr int SC_UB = 90112;
        constexpr int CONV_FLAG_UB = 92160;  // 2048 B, disjoint from norm_scratch [90112..92160) and bf_in0 [94208..)
        constexpr int BFIN0_UB = 94208;
        constexpr int BFIN1_UB = 111616;

        ND<float, 1, 128> param_w, param_b;
        TASSIGN(param_w, W_UB);
        TASSIGN(param_b, B_UB);
        ND<float, 8, 64> norm_scratch;
        TASSIGN(norm_scratch, SC_UB);
        ND<float, 1, 512> conv_flag;
        TASSIGN(conv_flag, CONV_FLAG_UB);

        int64_t cached_hp = -1;
        int64_t group_start = conv_begin;
        int64_t my_conv = 0;
        bool prefetched = false;
        for (int64_t task = conv_begin; task < conv_end; ++task) {
            const int64_t hp = task / chunks;
            const int64_t chunk = task % chunks;
            const int64_t h = hp / 3;
            const int part = static_cast<int>(hp % 3);
            const int64_t channel = (part * t.heads + h) * 128;

            if (cached_hp != hp) {
                ND<float, 1, 128> cached;
                for (int tap = 0; tap < 4; ++tap) {
                    TASSIGN(cached, W_UB + tap * 512);
                    s.BfLoad(cached, a.weight + tap * channels + channel);
                }
                TASSIGN(cached, B_UB);
                if (a.bias) {
                    s.BfLoad(cached, a.bias + channel);
                } else {
                    TEXPANDS(cached, 0.0f);
                    PipeBarrierVec();
                }
                SetWaitFlag<PIPE_V, PIPE_S>(0);
                conv_flag.data()[0] = 0.0f;
                conv_flag.data()[8] = 0.0f;
                SetWaitFlag<PIPE_S, PIPE_V>(0);
                cached_hp = hp;
                group_start = task;
            }

            int64_t b = 0, seq_begin = 0, seq_end = 0, gstart = 0, gend = 0, lstart = 0;
            ResolveChunkA5(a, t, win_start, win_len, streaming, chunk, b, seq_begin, seq_end, gstart, gend, lstart);
            const int rows = static_cast<int>(gend - gstart);
            if (rows > 0) {
                const int slot = static_cast<int>(my_conv & 1);
                const int out_ub_addr = slot ? BFOUT1_UB : BFOUT0_UB;
                const int in_ub_addr = slot ? BFIN1_UB : BFIN0_UB;
                const event_t out_ev = slot ? EVENT_ID3 : EVENT_ID2;
                const event_t in_ev = slot ? EVENT_ID7 : EVENT_ID6;
                if (my_conv >= 2) {
                    wait_flag(PIPE_MTE3, PIPE_V, out_ev);
                }

                // Load (or consume prefetched) (rows + 3) raw BF16 QKV rows into bf_in[slot].
                ND<bfloat16_t, InputRows, 128, DYNAMIC> bf_in(rows + 3);
                TASSIGN(bf_in, in_ub_addr);
                if (prefetched) {
                    wait_flag(PIPE_MTE2, PIPE_V, in_ev);
                    prefetched = false;
                } else {
                    if (my_conv >= 2) {
                        wait_flag(PIPE_V, PIPE_MTE2, in_ev);
                    }
                    if (gstart >= seq_begin + 3) {
                        GM<bfloat16_t> qkv_gm(a.qkv + (gstart - 3) * channels + channel,
                                              GS(1, 1, 1, rows + 3, 128), ST(channels));
                        TLOAD(bf_in, qkv_gm);
                    } else {
                        const int hist = static_cast<int>(3 - (gstart - seq_begin));
                        const int cr = a.conv_read[b];
                        if (cr < 0) {
                            ND<bfloat16_t, 4, 128, DYNAMIC> htile(hist);
                            TASSIGN(htile, in_ub_addr);
                            ZeroBf16RowsA5Vf<decltype(htile)>(htile.data(), static_cast<uint16_t>(hist));
                            SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
                        } else {
                            ND<bfloat16_t, 4, 128, DYNAMIC> htile(hist);
                            TASSIGN(htile, in_ub_addr);
                            GM<bfloat16_t> hgm(
                                a.conv_in + (static_cast<int64_t>(cr) * 3 + (3 - hist)) * channels + channel,
                                GS(1, 1, 1, hist, 128), ST(channels));
                            TLOAD(htile, hgm);
                        }
                        const int pre_qkv = 3 - hist;
                        ND<bfloat16_t, InputRows, 128, DYNAMIC> qtile(rows + pre_qkv);
                        TASSIGN(qtile, in_ub_addr + hist * 256);
                        GM<bfloat16_t> qgm(a.qkv + (gstart - pre_qkv) * channels + channel,
                                           GS(1, 1, 1, rows + pre_qkv, 128), ST(channels));
                        TLOAD(qtile, qgm);
                    }
                    set_flag(PIPE_MTE2, PIPE_V, in_ev);
                    wait_flag(PIPE_MTE2, PIPE_V, in_ev);
                }

                // Write conv_state_out directly from UB tail rows [rows .. rows+2] if end of sequence!
                if (gend == seq_end && a.conv_write[b] >= 0) {
                    SetWaitFlag<PIPE_MTE2, PIPE_MTE3>(1);
                    SetWaitFlag<PIPE_V, PIPE_MTE3>(1);
                    ND<bfloat16_t, 3, 128> ctail;
                    TASSIGN(ctail, in_ub_addr + rows * 256);
                    GM<bfloat16_t> cdst(
                        a.conv_out + static_cast<int64_t>(a.conv_write[b]) * 3 * channels + channel,
                        GS(1, 1, 1, 3, 128), ST(channels));
                    TSTORE(cdst, ctail);
                }

                // Prefetch next task's QKV into bf_in[slot^1] concurrently with PIPE_V Conv+SiLU+Norm!
                if (task + 1 < conv_end && ((task + 1) / chunks) == hp) {
                    int64_t nb = 0, nsb = 0, nse = 0, ngs = 0, nge = 0, nls = 0;
                    ResolveChunkA5(a, t, win_start, win_len, streaming, (task + 1) % chunks,
                                   nb, nsb, nse, ngs, nge, nls);
                    const int nrows = static_cast<int>(nge - ngs);
                    if (nrows > 0 && ngs >= nsb + 3) {
                        const int nxt_ub = slot ? BFIN0_UB : BFIN1_UB;
                        const event_t nxt_ev = slot ? EVENT_ID6 : EVENT_ID7;
                        if (my_conv >= 1) {
                            wait_flag(PIPE_V, PIPE_MTE2, nxt_ev);
                        }
                        ND<bfloat16_t, InputRows, 128, DYNAMIC> nxt_in(nrows + 3);
                        TASSIGN(nxt_in, nxt_ub);
                        GM<bfloat16_t> nqkv_gm(a.qkv + (ngs - 3) * channels + channel,
                                               GS(1, 1, 1, nrows + 3, 128), ST(channels));
                        TLOAD(nxt_in, nqkv_gm);
                        set_flag(PIPE_MTE2, PIPE_V, nxt_ev);
                        prefetched = true;
                    }
                }

                ND<float, R, 128, DYNAMIC> acc(rows);
                ND<bfloat16_t, R, 128, DYNAMIC> bf_out(rows);
                TASSIGN(acc, ACC_UB);
                TASSIGN(bf_out, out_ub_addr);

                const int64_t cidx = task - group_start;
                const uint16_t conv_cslot = (cidx < 248) ? static_cast<uint16_t>(16 + cidx) : static_cast<uint16_t>(15);
                const uint16_t norm_cslot = (cidx < 248) ? static_cast<uint16_t>(264 + cidx) : static_cast<uint16_t>(15);
                if (part == 2) {
                    ConvSiluFastA5Vf<true, decltype(bf_out), decltype(bf_in), decltype(param_w), decltype(conv_flag)>(
                        bf_out.data(), conv_flag.data(), bf_in.data(), param_w.data(), param_b.data(),
                        static_cast<uint16_t>(rows), conv_cslot);
                    set_flag(PIPE_V, PIPE_MTE3, out_ev);
                    wait_flag(PIPE_V, PIPE_MTE3, out_ev);
                    GM<bfloat16_t> vdst(reinterpret_cast<__gm__ bfloat16_t*>(ws + w.value) +
                                            (h * win_len + lstart) * 128,
                                        GS(1, 1, 1, rows, 128), ST(128));
                    TSTORE(vdst, bf_out);
                    set_flag(PIPE_MTE3, PIPE_V, out_ev);
                } else {
                    // Q/K: Zero per-chunk PIPE_V->PIPE_S! Flags accumulate into conv_flag[0]/[8] + per-chunk slots!
                    ConvSiluFastA5Vf<false, decltype(acc), decltype(bf_in), decltype(param_w), decltype(conv_flag)>(
                        acc.data(), conv_flag.data(), bf_in.data(), param_w.data(), param_b.data(),
                        static_cast<uint16_t>(rows), conv_cslot);
                    NormalizeFastA5Vf<decltype(bf_out), decltype(acc), decltype(norm_scratch), decltype(conv_flag)>(
                        bf_out.data(), norm_scratch.data(), conv_flag.data(), acc.data(), static_cast<uint16_t>(rows),
                        norm_cslot);
                    set_flag(PIPE_V, PIPE_MTE3, out_ev);
                    wait_flag(PIPE_V, PIPE_MTE3, out_ev);
                    GM<bfloat16_t> dst(reinterpret_cast<__gm__ bfloat16_t*>(
                                           ws + (part == 0 ? w.q : w.k)) +
                                           (h * win_len + lstart) * 128,
                                       GS(1, 1, 1, rows, 128), ST(128));
                    TSTORE(dst, bf_out);
                    set_flag(PIPE_MTE3, PIPE_V, out_ev);
                }
                if (gend == seq_end && a.conv_write[b] >= 0) {
                    SetWaitFlag<PIPE_MTE3, PIPE_MTE2>(1);
                    SetWaitFlag<PIPE_MTE3, PIPE_V>(1);
                }
                set_flag(PIPE_V, PIPE_MTE2, in_ev);
                ++my_conv;
            }

            // Check accumulated fallback flags ONCE at the end of each (h, part) group!
            const bool group_end = (task + 1 == conv_end) || (((task + 1) / chunks) != hp);
            if (group_end) {
                SetWaitFlag<PIPE_V, PIPE_S>(0);
                const bool need_fb = !(conv_flag.data()[0] == 0.0f);
                const bool large_norm = (part != 2) && !(conv_flag.data()[8] == 0.0f);
                SetWaitFlag<PIPE_S, PIPE_V>(0);
                if (need_fb || large_norm) {
                    // Rare extreme-value fallback: drain async pipeline & re-run exact path on [group_start, task]
                    if (my_conv >= 1) {
                        const int s0 = static_cast<int>((my_conv - 1) & 1);
                        wait_flag(PIPE_MTE3, PIPE_V, s0 ? EVENT_ID3 : EVENT_ID2);
                        wait_flag(PIPE_V, PIPE_MTE2, s0 ? EVENT_ID7 : EVENT_ID6);
                    }
                    if (my_conv >= 2) {
                        const int s1 = static_cast<int>((my_conv - 2) & 1);
                        wait_flag(PIPE_MTE3, PIPE_V, s1 ? EVENT_ID3 : EVENT_ID2);
                        wait_flag(PIPE_V, PIPE_MTE2, s1 ? EVENT_ID7 : EVENT_ID6);
                    }
                    pipe_barrier(PIPE_ALL);
                    my_conv = 0;
                    prefetched = false;

                    for (int64_t ftask = group_start; ftask <= task; ++ftask) {
                        int64_t fb = 0, fsb = 0, fse = 0, fgs = 0, fge = 0, fls = 0;
                        ResolveChunkA5(a, t, win_start, win_len, streaming, ftask % chunks,
                                       fb, fsb, fse, fgs, fge, fls);
                        const int frows = static_cast<int>(fge - fgs);
                        if (frows <= 0) continue;
                        const int64_t fidx = ftask - group_start;
                        if (fidx < 248) {
                            const bool c_fb = !(conv_flag.data()[16 + fidx] == 0.0f);
                            const bool c_ln = (part != 2) && !(conv_flag.data()[264 + fidx] == 0.0f);
                            if (!c_fb && !c_ln) continue;
                        }
                        ND<bfloat16_t, InputRows, 128, DYNAMIC> f_in(frows + 3);
                        ND<float, R, 128, DYNAMIC> f_acc(frows);
                        ND<bfloat16_t, R, 128, DYNAMIC> f_out(frows);
                        TASSIGN(f_in, BFIN0_UB);
                        TASSIGN(f_acc, ACC_UB);
                        TASSIGN(f_out, BFOUT0_UB);
                        if (fgs >= fsb + 3) {
                            GM<bfloat16_t> qkv_gm(a.qkv + (fgs - 3) * channels + channel,
                                                  GS(1, 1, 1, frows + 3, 128), ST(channels));
                            TLOAD(f_in, qkv_gm);
                        } else {
                            const int hist = static_cast<int>(3 - (fgs - fsb));
                            const int cr = a.conv_read[fb];
                            if (cr < 0) {
                                ND<bfloat16_t, 4, 128, DYNAMIC> htile(hist);
                                TASSIGN(htile, BFIN0_UB);
                                ZeroBf16RowsA5Vf<decltype(htile)>(htile.data(), static_cast<uint16_t>(hist));
                                SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
                            } else {
                                ND<bfloat16_t, 4, 128, DYNAMIC> htile(hist);
                                TASSIGN(htile, BFIN0_UB);
                                GM<bfloat16_t> hgm(
                                    a.conv_in + (static_cast<int64_t>(cr) * 3 + (3 - hist)) * channels + channel,
                                    GS(1, 1, 1, hist, 128), ST(channels));
                                TLOAD(htile, hgm);
                            }
                            const int pre_qkv = 3 - hist;
                            ND<bfloat16_t, InputRows, 128, DYNAMIC> qtile(frows + pre_qkv);
                            TASSIGN(qtile, BFIN0_UB + hist * 256);
                            GM<bfloat16_t> qgm(a.qkv + (fgs - pre_qkv) * channels + channel,
                                               GS(1, 1, 1, frows + pre_qkv, 128), ST(channels));
                            TLOAD(qtile, qgm);
                        }
                        SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
                        ConvSiluRowsFusedA5<decltype(f_acc), decltype(f_in), decltype(param_w), decltype(norm_scratch)>(
                            f_acc.data(), norm_scratch.data(), f_in.data(), param_w.data(), param_b.data(),
                            static_cast<uint16_t>(frows));
                        SetWaitFlag<PIPE_V, PIPE_S>(0);
                        const bool ovf = !(norm_scratch.data()[0] == 0.0f);
                        SetWaitFlag<PIPE_S, PIPE_V>(0);
                        if (ovf) {
                            ConvSiluRowsScaledFallbackA5<decltype(f_acc), decltype(f_in), decltype(param_w)>(
                                f_acc.data(), f_in.data(), param_w.data(), param_b.data(),
                                static_cast<uint16_t>(frows));
                        }
                        if (part == 2) {
                            PackFp32ToBf16RowsA5Vf<decltype(f_out), decltype(f_acc)>(
                                f_out.data(), f_acc.data(), static_cast<uint16_t>(frows));
                            SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
                            GM<bfloat16_t> vdst(reinterpret_cast<__gm__ bfloat16_t*>(ws + w.value) +
                                                    (h * win_len + fls) * 128,
                                                GS(1, 1, 1, frows, 128), ST(128));
                            TSTORE(vdst, f_out);
                        } else {
                            NormalizeRowsFusedA5<decltype(f_out), decltype(f_acc), decltype(norm_scratch)>(
                                f_out.data(), f_acc.data(), norm_scratch.data(), static_cast<uint16_t>(frows));
                            SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
                            GM<bfloat16_t> dst(reinterpret_cast<__gm__ bfloat16_t*>(
                                                   ws + (part == 0 ? w.q : w.k)) +
                                                   (h * win_len + fls) * 128,
                                               GS(1, 1, 1, frows, 128), ST(128));
                            TSTORE(dst, f_out);
                        }
                        pipe_barrier(PIPE_ALL);
                    }
                }
            }
        }
        if (my_conv >= 1) {
            const int s0 = static_cast<int>((my_conv - 1) & 1);
            wait_flag(PIPE_MTE3, PIPE_V, s0 ? EVENT_ID3 : EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE2, s0 ? EVENT_ID7 : EVENT_ID6);
        }
        if (my_conv >= 2) {
            const int s1 = static_cast<int>((my_conv - 2) & 1);
            wait_flag(PIPE_MTE3, PIPE_V, s1 ? EVENT_ID3 : EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE2, s1 ? EVENT_ID7 : EVENT_ID6);
        }
        pipe_barrier(PIPE_ALL);
    }

    // ─── Phase 2: Double-buffered Gate + Beta across (head, chunk_64) ───────
    const int64_t total_gate = t.heads * chunks;
    const int64_t gate_begin = (core * total_gate) / cores;
    const int64_t gate_end = ((core + 1) * total_gate) / cores;
    if (gate_begin < gate_end) {
        // Double-buffered UB slots (128 KiB <= 256 KiB):
        //   bias  (16384, 512 B), scale (16896, 512 B)
        //   slot 0: gate0 (24576, 32K), bf0 (57344, 16K), beta0 (73728, 2K)
        //   slot 1: gate1 (75776, 32K), bf1 (108544, 16K), beta1 (124928, 2K)
        constexpr int G_SLOT_BASE[2] = {24576, 75776};
        constexpr int G_BF_OFF = 32768;
        constexpr int G_BETA_OFF = 49152;
        ND<float, 1, 128> gate_bias_cache, gate_scale_cache;
        TASSIGN(gate_bias_cache, 16384);
        TASSIGN(gate_scale_cache, 16896);

        int64_t cached_ghead = -1;
        int64_t my_gate = 0;
        bool g_prefetched = false;
        for (int64_t task = gate_begin; task < gate_end; ++task) {
            const int64_t h = task / chunks;
            const int64_t chunk = task % chunks;
            int64_t b = 0, seq_begin = 0, seq_end = 0, gstart = 0, gend = 0, lstart = 0;
            ResolveChunkA5(a, t, win_start, win_len, streaming, chunk, b, seq_begin, seq_end, gstart, gend, lstart);
            const int rows = static_cast<int>(gend - gstart);
            if (rows <= 0) continue;

            if (cached_ghead != h) {
                Load(gate_bias_cache, a.gate_bias + h * 128, 1, 128, 128);
                ExpGateScalesA5Vf<decltype(gate_scale_cache), decltype(gate_bias_cache)>(
                    gate_scale_cache.data(), gate_bias_cache.data(), a.a_log[h]);
                cached_ghead = h;
            }
            const int slot = static_cast<int>(my_gate & 1);
            const event_t ev = slot ? EVENT_ID5 : EVENT_ID4;
            const int base = G_SLOT_BASE[slot];
            ND<float, R, 128, DYNAMIC> gate(rows);
            ND<bfloat16_t, R, 128, DYNAMIC> bf(rows);
            ND<float, R, 8, DYNAMIC, 1> betas(rows);
            TASSIGN(gate, base);
            TASSIGN(bf, base + G_BF_OFF);
            TASSIGN(betas, base + G_BETA_OFF);

            if (g_prefetched) {
                g_prefetched = false;
            } else {
                if (my_gate >= 2) {
                    wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
                }
                GM<bfloat16_t> ggm(a.gate + (gstart * t.heads + h) * 128,
                                   GS(1, 1, 1, rows, 128), ST(t.heads * 128));
                TLOAD(bf, ggm);
                GM<float> bgm(a.beta + gstart * t.heads + h,
                              GS(1, 1, 1, rows, 1), ST(t.heads));
                TLOAD(betas, bgm);
                set_flag(PIPE_MTE2, PIPE_V, ev);
                set_flag(PIPE_MTE2, PIPE_MTE3, ev);
            }
            if (my_gate >= 2) {
                wait_flag(PIPE_MTE3, PIPE_V, ev);
            }
            wait_flag(PIPE_MTE2, PIPE_V, ev);

            // Prefetch next task's gate + beta into slot^1 while GateChunk64VFA5 runs on PIPE_V!
            if (task + 1 < gate_end && ((task + 1) / chunks) == h) {
                int64_t nb = 0, nsb = 0, nse = 0, ngs = 0, nge = 0, nls = 0;
                ResolveChunkA5(a, t, win_start, win_len, streaming, (task + 1) % chunks,
                               nb, nsb, nse, ngs, nge, nls);
                const int nrows = static_cast<int>(nge - ngs);
                if (nrows > 0) {
                    const int nslot = slot ^ 1;
                    const event_t nev = nslot ? EVENT_ID5 : EVENT_ID4;
                    const int nbase = G_SLOT_BASE[nslot];
                    if (my_gate >= 1) {
                        wait_flag(PIPE_MTE3, PIPE_MTE2, nev);
                    }
                    ND<bfloat16_t, R, 128, DYNAMIC> nbf(nrows);
                    ND<float, R, 8, DYNAMIC, 1> nbetas(nrows);
                    TASSIGN(nbf, nbase + G_BF_OFF);
                    TASSIGN(nbetas, nbase + G_BETA_OFF);
                    GM<bfloat16_t> nggm(a.gate + (ngs * t.heads + h) * 128,
                                        GS(1, 1, 1, nrows, 128), ST(t.heads * 128));
                    TLOAD(nbf, nggm);
                    GM<float> nbgm(a.beta + ngs * t.heads + h,
                                   GS(1, 1, 1, nrows, 1), ST(t.heads));
                    TLOAD(nbetas, nbgm);
                    set_flag(PIPE_MTE2, PIPE_V, nev);
                    set_flag(PIPE_MTE2, PIPE_MTE3, nev);
                    g_prefetched = true;
                }
            }

            GateChunk64VFA5<decltype(gate), decltype(bf), decltype(gate_bias_cache)>(
                gate.data(), bf.data(), gate_bias_cache.data(), gate_scale_cache.data(),
                static_cast<uint16_t>(rows));
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_MTE2, PIPE_MTE3, ev);

            GM<float> gdst(reinterpret_cast<__gm__ float*>(ws + w.g) +
                               (h * win_len + lstart) * 128,
                           GS(1, 1, 1, rows, 128), ST(128));
            TSTORE(gdst, gate);
            GM<float> bdst(reinterpret_cast<__gm__ float*>(ws + w.beta) +
                               h * win_len + lstart,
                           GS(1, 1, 1, rows, 1), ST(1));
            TSTORE(bdst, betas);
            set_flag(PIPE_MTE3, PIPE_V, ev);
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            ++my_gate;
        }
        if (my_gate >= 1) {
            const event_t e0 = ((my_gate - 1) & 1) ? EVENT_ID5 : EVENT_ID4;
            wait_flag(PIPE_MTE3, PIPE_V, e0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, e0);
        }
        if (my_gate >= 2) {
            const event_t e1 = ((my_gate - 2) & 1) ? EVENT_ID5 : EVENT_ID4;
            wait_flag(PIPE_MTE3, PIPE_V, e1);
            wait_flag(PIPE_MTE3, PIPE_MTE2, e1);
        }
    }
    pipe_barrier(PIPE_ALL);
}
#else
AICORE KDA_ARCH_INLINE void PrepareWindowA5(const Args&, const TilingData&, __gm__ uint8_t*,
                                            const Workspace&, int64_t, int64_t, bool) {}
#endif

template <bool Publish>
AICORE KDA_ARCH_INLINE void StateIO(const Args& a, const TilingData& t, __gm__ uint8_t* ws, const Workspace& w)
{
#if defined(__DAV_C310_VEC__)
    // A5 double-buffered 16x128 transpose DMA (48 KiB UB): overlaps MTE2/V/MTE3 across tasks!
    const int64_t core = get_block_idx() * 2 + get_subblockid(), cores = get_block_num() * 2;
    const int64_t total = t.batch * t.heads * 8;
    bool in_busy[2] = {false, false};
    bool out_busy[2] = {false, false};
    int64_t my_idx = 0;
    for (int64_t task = core; task < total; task += cores) {
        const int64_t b = task / (t.heads * 8), h = (task / 8) % t.heads, row = (task % 8) * 16;
        if (a.cu[b] == a.cu[b + 1]) continue;
        const int64_t slot = Publish ? a.ssm_write[b] : a.ssm_read[b];
        if constexpr (Publish) {
            if (slot < 0) continue;
        }
        const int s = static_cast<int>(my_idx & 1);
        const event_t ev = s ? EVENT_ID1 : EVENT_ID0;
        const int base = s * 24576;
        ND<float, 16, 128> src, tmp;
        ND<float, 128, 16> dst;
        TASSIGN(src, base); TASSIGN(dst, base + 8192); TASSIGN(tmp, base + 16384);
        if (in_busy[s]) {
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            in_busy[s] = false;
        }
        if constexpr (Publish) {
            GM<float> sgm(reinterpret_cast<__gm__ float*>(ws + w.final) + (b * t.heads + h) * 16384 + row * 128,
                          GS(1, 1, 1, 16, 128), ST(128));
            TLOAD(src, sgm);
            set_flag(PIPE_MTE2, PIPE_V, ev);
            wait_flag(PIPE_MTE2, PIPE_V, ev);
        } else if (slot >= 0) {
            GM<float> sgm(a.ssm_in + (slot * t.heads + h) * 16384 + row * 128,
                          GS(1, 1, 1, 16, 128), ST(128));
            TLOAD(src, sgm);
            set_flag(PIPE_MTE2, PIPE_V, ev);
            wait_flag(PIPE_MTE2, PIPE_V, ev);
        } else {
            TEXPANDS(src, 0.0f); PipeBarrierVec();
        }
        if (out_busy[s]) {
            wait_flag(PIPE_MTE3, PIPE_V, ev);
            out_busy[s] = false;
        }
        TTRANS(dst, src, tmp); PipeBarrierVec();
        set_flag(PIPE_V, PIPE_MTE2, ev);
        in_busy[s] = true;
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        if constexpr (Publish) {
            GM<float> dgm(a.ssm_out + (slot * t.heads + h) * 16384 + row,
                          GS(1, 1, 1, 128, 16), ST(128));
            TSTORE(dgm, dst);
        } else {
            GM<float> dgm(reinterpret_cast<__gm__ float*>(ws + w.initial) + (b * t.heads + h) * 16384 + row,
                          GS(1, 1, 1, 128, 16), ST(128));
            TSTORE(dgm, dst);
        }
        set_flag(PIPE_MTE3, PIPE_V, ev);
        out_busy[s] = true;
        ++my_idx;
    }
    for (int s = 0; s < 2; ++s) {
        const event_t ev = s ? EVENT_ID1 : EVENT_ID0;
        if (in_busy[s])  wait_flag(PIPE_V,    PIPE_MTE2, ev);
        if (out_busy[s]) wait_flag(PIPE_MTE3, PIPE_V,    ev);
    }
    pipe_barrier(PIPE_ALL);
#elif defined(__DAV_VEC__)
    const int64_t core = get_block_idx() * 2 + get_subblockid(), cores = get_block_num() * 2;
    ND<float, 16, 128> src;
    ND<float, 128, 16> dst;
    ND<float, 16, 128> tmp;
    TASSIGN(src, 0); TASSIGN(dst, 8192); TASSIGN(tmp, 16384);
    for (int64_t task = core; task < t.batch * t.heads * 8; task += cores) {
        const int64_t b = task / (t.heads * 8), h = task / 8 % t.heads, row = task % 8 * 16;
        if (a.cu[b] == a.cu[b + 1]) continue;
        if constexpr (Publish) {
            const int64_t slot = a.ssm_write[b];
            if (slot < 0) continue;
            Load(src, reinterpret_cast<__gm__ float*>(ws + w.final) + (b * t.heads + h) * 16384 + row * 128, 16, 128, 128);
            TTRANS(dst, src, tmp); PipeBarrierVec();
            Store(a.ssm_out + (slot * t.heads + h) * 16384 + row, dst, 128, 16, 128);
        } else {
            const int64_t slot = a.ssm_read[b];
            if (slot < 0) { TEXPANDS(src, 0.0f); PipeBarrierVec(); }
            else Load(src, a.ssm_in + (slot * t.heads + h) * 16384 + row * 128, 16, 128, 128);
            TTRANS(dst, src, tmp); PipeBarrierVec();
            Store(reinterpret_cast<__gm__ float*>(ws + w.initial) + (b * t.heads + h) * 16384 + row, dst, 128, 16, 128);
        }
    }
#endif
}

AICORE KDA_ARCH_INLINE void StateIOFinalA5(const Args& a, const TilingData& t, __gm__ float* final_src)
{
#if defined(__DAV_C310_VEC__)
    // A5 double-buffered 16x128 final state transpose DMA (48 KiB UB): overlaps MTE2/V/MTE3!
    const int64_t core = get_block_idx() * 2 + get_subblockid(), cores = get_block_num() * 2;
    const int64_t total = t.batch * t.heads * 8;
    bool in_busy[2] = {false, false};
    bool out_busy[2] = {false, false};
    int64_t my_idx = 0;
    for (int64_t task = core; task < total; task += cores) {
        const int64_t b = task / (t.heads * 8), h = (task / 8) % t.heads, row = (task % 8) * 16;
        if (a.cu[b] == a.cu[b + 1]) continue;
        const int64_t slot = a.ssm_write[b];
        if (slot < 0) continue;
        const int s = static_cast<int>(my_idx & 1);
        const event_t ev = s ? EVENT_ID1 : EVENT_ID0;
        const int base = s * 24576;
        ND<float, 16, 128> src, tmp;
        ND<float, 128, 16> dst;
        TASSIGN(src, base); TASSIGN(dst, base + 8192); TASSIGN(tmp, base + 16384);
        if (in_busy[s]) {
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            in_busy[s] = false;
        }
        GM<float> sgm(final_src + (b * t.heads + h) * 16384 + row * 128,
                      GS(1, 1, 1, 16, 128), ST(128));
        TLOAD(src, sgm);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (out_busy[s]) {
            wait_flag(PIPE_MTE3, PIPE_V, ev);
            out_busy[s] = false;
        }
        TTRANS(dst, src, tmp); PipeBarrierVec();
        set_flag(PIPE_V, PIPE_MTE2, ev);
        in_busy[s] = true;
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        GM<float> dgm(a.ssm_out + (slot * t.heads + h) * 16384 + row,
                      GS(1, 1, 1, 128, 16), ST(128));
        TSTORE(dgm, dst);
        set_flag(PIPE_MTE3, PIPE_V, ev);
        out_busy[s] = true;
        ++my_idx;
    }
    for (int s = 0; s < 2; ++s) {
        const event_t ev = s ? EVENT_ID1 : EVENT_ID0;
        if (in_busy[s])  wait_flag(PIPE_V,    PIPE_MTE2, ev);
        if (out_busy[s]) wait_flag(PIPE_MTE3, PIPE_V,    ev);
    }
    pipe_barrier(PIPE_ALL);
#elif defined(__DAV_VEC__)
    const int64_t core = get_block_idx() * 2 + get_subblockid(), cores = get_block_num() * 2;
    ND<float, 16, 128> src;
    ND<float, 128, 16> dst;
    ND<float, 16, 128> tmp;
    TASSIGN(src, 0); TASSIGN(dst, 8192); TASSIGN(tmp, 16384);
    for (int64_t task = core; task < t.batch * t.heads * 8; task += cores) {
        const int64_t b = task / (t.heads * 8), h = task / 8 % t.heads, row = task % 8 * 16;
        if (a.cu[b] == a.cu[b + 1]) continue;
        const int64_t slot = a.ssm_write[b];
        if (slot < 0) continue;
        Load(src, final_src + (b * t.heads + h) * 16384 + row * 128, 16, 128, 128);
        TTRANS(dst, src, tmp); PipeBarrierVec();
        Store(a.ssm_out + (slot * t.heads + h) * 16384 + row, dst, 128, 16, 128);
    }
#endif
}
} // namespace kda_prefill
