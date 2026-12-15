/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

namespace kda_prefill {
#if defined(__DAV_C310_VEC__)
// 16 rows/shard x 8 shards/head x 8 heads = 64 tasks -> 100% 64-AIV utilization on A5!
constexpr int kShortRows = 16;
constexpr int kShortShards = 128 / kShortRows;

struct ShortScratch {
    FrontScratch f;
    ND<float, kShortRows, 128> state;
    ND<float, 1, 128> q, k, v, g;
    ND<float, 1, 64> scratch;
    ND<bfloat16_t, 1, 128> gate_bf;
    ND<bfloat16_t, 1, kShortRows> output;

    AICORE KDA_ARCH_INLINE void Init()
    {
        f.Init();
        TASSIGN(q, 20480);
        TASSIGN(k, 20992);
        TASSIGN(v, 21504);
        TASSIGN(g, 22016);
        TASSIGN(scratch, 22528);
        TASSIGN(gate_bf, 22784);
        TASSIGN(output, 23040);
        TASSIGN(state, 32768);
        static_assert(32768 + kShortRows * 128 * sizeof(float) <= 256 * 1024,
                      "Short prefill exceeds the A5 UB");
    }
};

// Fused exact double-float ShortNormalize VF matching NormalizeRowsFusedA5 bit-for-bit:
// absmax > 2^60 rescale + split-square hi/lo reduction + compensated denominator + BF16 round-trip.
template <typename VecTile, typename ScratchTile>
__tf__ PTO_INTERNAL void ShortNormFusedVf(
    typename VecTile::TileDType __out__ dst_out,
    typename VecTile::TileDType __in__ acc_in,
    typename ScratchTile::TileDType __out__ sc_buf)
{
    using namespace pto;
    auto* dst = (__ubuf__ float*)__cce_get_tile_ptr(dst_out);
    auto* src = (__ubuf__ float*)__cce_get_tile_ptr(acc_in);
    auto* sc = (__ubuf__ float*)__cce_get_tile_ptr(sc_buf);
    __VEC_SCOPE__ {
        RegTensor<float> x0, x1, t0, t1, ms, m, scaled, eps, zero;
        RegTensor<float> p0, p1, hi0, hi1, lo0, lo1, hs, ls;
        RegTensor<float> s, b, e, tmp, d, de, neg, q0, q1, r0, r1;
        RegTensor<uint32_t> exponent, sbits, ibits, constant;
        RegTensor<bfloat16_t> bf0, bf1;
        MaskReg mask = PSetWithType<float>(PAT_ALL), large;
        MaskReg bfMask = PSetWithType<half>(PAT_ALL);
        uint32_t one = 1;
        MaskReg sMask = CreatePredicate<float>(one);
        constexpr auto dist = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();
        constexpr auto distOne = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_ONEPT>())>();

        mem_bar(VST_VLD);
        vlds(x0, src, 0, NORM);
        vlds(x1, src, 64, NORM);
        vabs(t0, x0, mask, MODE_ZEROING);
        vabs(t1, x1, mask, MODE_ZEROING);
        vmax(t0, t0, t1, mask, MODE_ZEROING);
        vcmax(ms, t0, mask, MODE_ZEROING);
        vsts(ms, sc, 0, distOne, sMask);
        mem_bar(VST_VLD);

        vlds(m, sc, 0, BRC_B32);
        vcmps_gt(large, m, 0x1p60f, mask);
        vbr(eps, 1.0e-6f);
        vbr(zero, 0.0f);
        vsel(eps, zero, eps, large);

        vmuls(scaled, x0, 0x1p-68f, mask, MODE_ZEROING);
        vsel(x0, scaled, x0, large);
        vmuls(scaled, x1, 0x1p-68f, mask, MODE_ZEROING);
        vsel(x1, scaled, x1, large);

        vmuls(scaled, m, 0x1p-68f, mask, MODE_ZEROING);
        vsel(m, scaled, m, large);
        vmul(m, m, m, mask, MODE_ZEROING);
        vmaxs(m, m, 0x1p-24f, mask, MODE_ZEROING);
        vshrs(exponent, (RegTensor<uint32_t>&)m, 23, mask, MODE_ZEROING);
        vbr(constant, uint32_t(269));
        vsub(sbits, constant, exponent, mask, MODE_ZEROING);
        vbr(constant, uint32_t(15));
        vsub(ibits, exponent, constant, mask, MODE_ZEROING);
        vshls(sbits, sbits, 23, mask, MODE_ZEROING);
        vshls(ibits, ibits, 23, mask, MODE_ZEROING);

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

        // TwoSum(hs, eps) + exact sqrt remainder
        vadd(s, hs, eps, sMask, MODE_ZEROING);
        vsub(b, s, hs, sMask, MODE_ZEROING);
        vsub(tmp, s, b, sMask, MODE_ZEROING);
        vsub(e, hs, tmp, sMask, MODE_ZEROING);
        vsub(tmp, eps, b, sMask, MODE_ZEROING);
        vadd(e, e, tmp, sMask, MODE_ZEROING);
        vadd(ls, ls, e, sMask, MODE_ZEROING);
        vsqrt(d, s, sMask, MODE_ZEROING);
        vmuls(neg, d, -1.0f, sMask, MODE_ZEROING);
        vmula(s, neg, d, sMask, MODE_ZEROING);
        vadd(s, s, ls, sMask, MODE_ZEROING);
        vmuls(tmp, d, 2.0f, sMask, MODE_ZEROING);
        vdiv(de, s, tmp, sMask, MODE_ZEROING);
        vsts(d, sc, 0, distOne, sMask);
        vsts(de, sc, 1, distOne, sMask);
        mem_bar(VST_VLD);

        vlds(d, sc, 0, BRC_B32);
        vlds(de, sc, 1, BRC_B32);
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
        vcvt(x0, bf0, bfMask, PART_EVEN);
        vcvt(x1, bf1, bfMask, PART_EVEN);
        vsts(x0, dst, 0, dist, mask);
        vsts(x1, dst, 64, dist, mask);
    }
}

// Fused gate: g = exp(-5 / (1 + exp(-((gate_bf16 * s_pre + gate_bias_scaled) * s1) * s2))).
template <typename VecTile, typename BfTile>
__tf__ PTO_INTERNAL void ShortGateFusedVf(
    typename VecTile::TileDType __out__ g_out,
    typename BfTile::TileDType __in__ gate_bf_in,
    typename VecTile::TileDType __in__ gate_bias,
    typename VecTile::TileDType __in__ gate_scale)
{
    using namespace pto;
    auto* go = (__ubuf__ float*)__cce_get_tile_ptr(g_out);
    auto* gb = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(gate_bf_in);
    auto* bp = (__ubuf__ float*)__cce_get_tile_ptr(gate_bias);
    auto* sp = (__ubuf__ float*)__cce_get_tile_ptr(gate_scale);
    __VEC_SCOPE__ {
        RegTensor<bfloat16_t> bf;
        RegTensor<float> x, bias, sPre, scale1, scale2, negFive;
        MaskReg mask = PSetWithType<float>(PAT_ALL);
        MaskReg bfMask = PSetWithType<half>(PAT_ALL);
        constexpr auto dist = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();
        vlds(sPre, sp, 0, BRC_B32);
        vlds(scale1, sp, 1, BRC_B32);
        vlds(scale2, sp, 2, BRC_B32);
        vbr(negFive, -5.0f);
        for (uint16_t half = 0; half < 2; ++half) {
            const uint32_t off = static_cast<uint32_t>(half) * 64;
            vlds(bf, gb, off, UNPK_B16);
            vcvt(x, bf, bfMask, PART_EVEN);
            vlds(bias, bp, off, NORM);
            vmadd(x, sPre, bias, mask, MODE_ZEROING);
            vmul(x, x, scale1, mask, MODE_ZEROING);
            vmul(x, x, scale2, mask, MODE_ZEROING);
            vmuls(x, x, -1.0f, mask, MODE_ZEROING);
            vexp(x, x, mask, MODE_ZEROING);
            vadds(x, x, 1.0f, mask, MODE_ZEROING);
            vdiv(x, negFive, x, mask, MODE_ZEROING);
            vexp(x, x, mask, MODE_ZEROING);
            vsts(x, go, off, dist, mask);
        }
    }
}

// Fused 1-token recurrence Pass 1 + Pass 2 for 16 state rows in ONE VF call!
// Eliminates expanded, product, reduction UB tiles and stays strictly in-bounds of every tile.
template <typename StateTile, typename VecTile, typename ScratchTile, typename OutBfTile>
__tf__ PTO_INTERNAL void ShortRecurrenceFusedVf(
    typename StateTile::TileDType __out__ state_inout,
    typename OutBfTile::TileDType __out__ out_bf16,
    typename ScratchTile::TileDType __out__ sc_buf,
    typename VecTile::TileDType __in__ q_in,
    typename VecTile::TileDType __in__ k_in,
    typename VecTile::TileDType __in__ v_in,
    typename VecTile::TileDType __in__ g_in,
    uint16_t first_v, float beta_val)
{
    using namespace pto;
    auto* sp = (__ubuf__ float*)__cce_get_tile_ptr(state_inout);
    auto* ob = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(out_bf16);
    auto* sc = (__ubuf__ float*)__cce_get_tile_ptr(sc_buf);
    auto* qp = (__ubuf__ float*)__cce_get_tile_ptr(q_in);
    auto* kp = (__ubuf__ float*)__cce_get_tile_ptr(k_in);
    auto* vp = (__ubuf__ float*)__cce_get_tile_ptr(v_in);
    auto* gp = (__ubuf__ float*)__cce_get_tile_ptr(g_in);
    __VEC_SCOPE__ {
        RegTensor<float> q0, q1, k0, k1, g0, g1, s0, s1, p0, p1, dot, d;
        RegTensor<float> vv, ov;
        RegTensor<bfloat16_t> bf;
        MaskReg mask = PSetWithType<float>(PAT_ALL);
        uint32_t one = 1;
        MaskReg sMask = CreatePredicate<float>(one);
        uint32_t c16 = 16;
        MaskReg m16 = CreatePredicate<float>(c16);
        constexpr auto dist = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();
        constexpr auto distOne = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_ONEPT>())>();

        mem_bar(VST_VLD);
        vlds(g0, gp, 0, NORM); vlds(g1, gp, 64, NORM);
        vlds(k0, kp, 0, NORM); vlds(k1, kp, 64, NORM);
        vlds(q0, qp, 0, NORM); vlds(q1, qp, 64, NORM);
        vmuls(q0, q0, 0.08838834764831845f, mask, MODE_ZEROING);
        vmuls(q1, q1, 0.08838834764831845f, mask, MODE_ZEROING);

        // Pass 1: state *= g; delta[r] = (v[first_v + r] - sum_d state[r, d] * k[d]) * beta_val
        for (uint16_t r = 0; r < kShortRows; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128;
            vlds(s0, sp, off, NORM);
            vlds(s1, sp, off + 64, NORM);
            vmul(s0, s0, g0, mask, MODE_ZEROING);
            vmul(s1, s1, g1, mask, MODE_ZEROING);
            vsts(s0, sp, off, dist, mask);
            vsts(s1, sp, off + 64, dist, mask);
            vmul(p0, s0, k0, mask, MODE_ZEROING);
            vmul(p1, s1, k1, mask, MODE_ZEROING);
            vadd(p0, p0, p1, mask, MODE_ZEROING);
            vcadd(dot, p0, mask, MODE_ZEROING);
            vlds(vv, vp, static_cast<uint32_t>(first_v + r), BRC_B32);
            vsub(dot, vv, dot, sMask, MODE_ZEROING);
            vmuls(dot, dot, beta_val, sMask, MODE_ZEROING);
            vsts(dot, sc, r, distOne, sMask);
        }
        mem_bar(VST_VLD);

        // Pass 2: state[r, :] += delta[r] * k[:]; out[r] = sum_d state[r, d] * (q[d] / sqrt(128)) -> sc[r]
        for (uint16_t r = 0; r < kShortRows; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128;
            vlds(d, sc, r, BRC_B32);
            vlds(s0, sp, off, NORM);
            vlds(s1, sp, off + 64, NORM);
            vmula(s0, d, k0, mask, MODE_ZEROING);
            vmula(s1, d, k1, mask, MODE_ZEROING);
            vsts(s0, sp, off, dist, mask);
            vsts(s1, sp, off + 64, dist, mask);
            vmul(p0, s0, q0, mask, MODE_ZEROING);
            vmul(p1, s1, q1, mask, MODE_ZEROING);
            vadd(p0, p0, p1, mask, MODE_ZEROING);
            vcadd(dot, p0, mask, MODE_ZEROING);
            vsts(dot, sc, r, distOne, sMask);
        }
        mem_bar(VST_VLD);

        // Convert 16 pre-scaled outputs to BF16 (reads strictly within sc[0..63])!
        vlds(ov, sc, 0, NORM);
        vcvt(bf, ov, m16, ROUND_R, RS_DISABLE, PART_EVEN);
        vsts(bf, ob, 0, PK_B32, m16);
    }
}

AICORE KDA_ARCH_INLINE void ShortParameters(ShortScratch& s, const Args& a,
                                           const TilingData& t, int64_t head)
{
    ND<float, 1, 128> parameter, gate_bias_tile;
    for (int part = 0; part < 3; ++part) {
        const int64_t channel = (part * t.heads + head) * 128;
        for (int tap = 0; tap < 4; ++tap) {
            TASSIGN(parameter, 8192 + (part * 4 + tap) * 512);
            s.f.BfLoad(parameter, a.weight + tap * t.heads * 384 + channel);
        }
        TASSIGN(parameter, 14336 + part * 512);
        if (a.bias) s.f.BfLoad(parameter, a.bias + channel);
        else { TEXPANDS(parameter, 0.0f); PipeBarrierVec(); }
    }
    TASSIGN(gate_bias_tile, 16384); Load(gate_bias_tile, a.gate_bias + head * 128, 1, 128, 128);
    TASSIGN(parameter, 16896);
    ExpGateScalesA5Vf<decltype(parameter), decltype(gate_bias_tile)>(
        parameter.data(), gate_bias_tile.data(), a.a_log[head]);
}

AICORE KDA_ARCH_INLINE void ShortCompute(const Args& a, const TilingData& t)
{
    set_mask_norm(); set_vector_mask(-1, -1);
    const int64_t core = get_block_idx() * 2 + get_subblockid(), cores = get_block_num() * 2;
    for (int64_t task = core; task < t.heads * kShortShards; task += cores) {
        const int64_t head = task / kShortShards, first_v = task % kShortShards * kShortRows;
        ShortScratch s; s.Init(); ShortParameters(s, a, t, head);
        if (a.ssm_read[0] < 0) { TEXPANDS(s.state, 0.0f); PipeBarrierVec(); }
        else Load(s.state, a.ssm_in + (a.ssm_read[0] * t.heads + head) * 16384 + first_v * 128,
                  kShortRows, 128, 128);
        ND<float, 1, 128> g_bias, g_scale;
        TASSIGN(g_bias, 16384);
        TASSIGN(g_scale, 16896);
        for (int64_t token = 0; token < t.tokens; ++token) {
            // Retain exact TwoSum Conv() for cancellation accuracy!
            Conv(s.f, a, t, 0, token, head * kHeadDim);
            ShortNormFusedVf<decltype(s.q), decltype(s.scratch)>(
                s.q.data(), s.f.acc.data(), s.scratch.data());
            Conv(s.f, a, t, 0, token, (t.heads + head) * kHeadDim);
            ShortNormFusedVf<decltype(s.k), decltype(s.scratch)>(
                s.k.data(), s.f.acc.data(), s.scratch.data());
            Conv(s.f, a, t, 0, token, (2 * t.heads + head) * kHeadDim);
            TMOV(s.v, s.f.acc); PipeBarrierVec();

            Load(s.gate_bf, a.gate + (token * t.heads + head) * 128, 1, 128, 128);
            ShortGateFusedVf<decltype(s.g), decltype(s.gate_bf)>(
                s.g.data(), s.gate_bf.data(), g_bias.data(), g_scale.data());

            const float beta_val = a.beta[token * t.heads + head];
            ShortRecurrenceFusedVf<decltype(s.state), decltype(s.q), decltype(s.scratch), decltype(s.output)>(
                s.state.data(), s.output.data(), s.scratch.data(),
                s.q.data(), s.k.data(), s.v.data(), s.g.data(),
                static_cast<uint16_t>(first_v), beta_val);
            Store(a.output + (token * t.heads + head) * 128 + first_v,
                  s.output, 1, kShortRows, kShortRows);
        }
        if (a.ssm_write[0] >= 0) {
            Store(a.ssm_out + (a.ssm_write[0] * t.heads + head) * 16384 + first_v * 128,
                  s.state, kShortRows, 128, 128);
        }
    }
}

AICORE KDA_ARCH_INLINE void ShortPublishConv(const Args& a, const TilingData& t)
{
    const int64_t core = get_block_idx() * 2 + get_subblockid(), cores = get_block_num() * 2;
    if (a.conv_write[0] < 0) return;
    const int64_t channels = t.heads * 384;
    FrontScratch f; f.Init();
    for (int64_t head = core; head < t.heads; head += cores) {
        for (int part = 0; part < 3; ++part) {
            const int64_t channel = (part * t.heads + head) * 128;
            for (int index = 0; index < 3; ++index) {
                const int64_t position = t.tokens - 3 + index;
                if (position < 0 && a.conv_read[0] < 0) {
                    TEXPANDS(f.tmp, 0.0f); PipeBarrierVec();
                    TCVT(f.bf, f.tmp, RoundMode::CAST_RINT); PipeBarrierVec();
                } else {
                    auto* input = position < 0
                        ? a.conv_in + (a.conv_read[0] * 3 + position + 3) * channels + channel
                        : a.qkv + position * channels + channel;
                    Load(f.bf, input, 1, 128, 128);
                }
                Store(a.conv_out + (a.conv_write[0] * 3 + index) * channels + channel,
                      f.bf, 1, 128, 128);
            }
        }
    }
}
#endif

AICORE KDA_ARCH_INLINE void RunShortA5(const Args& a, const TilingData& t)
{
#if defined(__DAV_C310_VEC__)
    ShortCompute(a, t);
#endif
    Rendezvous();
#if defined(__DAV_C310_VEC__)
    ShortPublishConv(a, t);
#endif
    Rendezvous();
}
} // namespace kda_prefill
