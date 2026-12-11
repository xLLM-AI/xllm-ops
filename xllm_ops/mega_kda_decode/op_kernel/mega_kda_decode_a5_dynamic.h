/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

// A5-only (__CCE_AICORE__ == 310) optimized implementation (v9):
//   1. Single-pass register-resident RecurrenceFusedVf (vdup POS_LOWEST broadcast,
//      zero intermediate state UB round-trip, zero in-loop mem_bar, FMA vmula).
//   2. Fast interleaved SiLU + mem_bar-free inv_norm L2Norm + interleaved Gate+Beta.
//   3. Bulk-DMA UB metadata cache + zero-division incremental task stepping + cached ssmWrite.
//   4. Split Small-before-State MTE2 loads so Frontend overlaps with 64 KiB ssm_in DMA.
//   5. MTP batched 2D beta TLOAD + cross-task double-buffered IO & state prefetch.
// Keep the non-A5 branches untouched so A2/A3 preprocessing and objects stay identical.
#if defined(__DAV_C310_VEC__)

constexpr float kA5QueryScale = 0.08838834764831845f;

template <typename T, int R, int C, int VR = R, int VC = C>
using TileA5 = Tile<TileType::Vec, T, R, C, BLayout::RowMajor, VR, VC,
                    SLayout::NoneBox, 512>;

using A5GmShape = Shape<1, 1, 1, DYNAMIC, DYNAMIC>;
using A5GmStride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
template <typename T>
using A5GmTensor = GlobalTensor<T, A5GmShape, A5GmStride>;

template <int R, int C>
AICORE inline void LoadF32Contig(TileA5<float, R, C>& dst, __gm__ float* ptr) {
    GlobalTensor<float, Shape<1, 1, 1, R, C>, pto::Stride<R * C, R * C, R * C, C, 1>> gm(ptr);
    TLOAD(dst, gm);
}

template <int R, int C>
AICORE inline void StoreF32Contig(__gm__ float* ptr, TileA5<float, R, C>& src) {
    GlobalTensor<float, Shape<1, 1, 1, R, C>, pto::Stride<R * C, R * C, R * C, C, 1>> gm(ptr);
    TSTORE(gm, src);
}

template <int R, int C>
AICORE inline void StoreBf16Contig(__gm__ bfloat16_t* ptr, TileA5<bfloat16_t, R, C>& src) {
    GlobalTensor<bfloat16_t, Shape<1, 1, 1, R, C>, pto::Stride<R * C, R * C, R * C, C, 1>> gm(ptr);
    TSTORE(gm, src);
}

template <int R>
AICORE inline void LoadBf16Strided(TileA5<bfloat16_t, R, 128>& dst,
                                   __gm__ bfloat16_t* ptr, int64_t rowStride) {
    using S = pto::Stride<1, 1, 1, DYNAMIC, 1>;
    GlobalTensor<bfloat16_t, Shape<1, 1, 1, R, 128>, S> gm(ptr, {}, S(rowStride));
    TLOAD(dst, gm);
}

template <int R>
AICORE inline void StoreBf16Strided(__gm__ bfloat16_t* ptr,
                                    TileA5<bfloat16_t, R, 128>& src, int64_t rowStride) {
    using S = pto::Stride<1, 1, 1, DYNAMIC, 1>;
    GlobalTensor<bfloat16_t, Shape<1, 1, 1, R, 128>, S> gm(ptr, {}, S(rowStride));
    TSTORE(gm, src);
}

template <int MaxR>
AICORE inline void LoadBf16DynStrided(TileA5<bfloat16_t, MaxR, 128, DYNAMIC, 128>& dst,
                                      __gm__ bfloat16_t* ptr, int32_t rows, int64_t rowStride) {
    A5GmTensor<bfloat16_t> gm(ptr, A5GmShape(1, 1, 1, rows, 128), A5GmStride(rowStride));
    TLOAD(dst, gm);
}

template <int MaxR>
AICORE inline void StoreBf16DynStrided(__gm__ bfloat16_t* ptr,
                                       TileA5<bfloat16_t, MaxR, 128, DYNAMIC, 128>& src,
                                       int32_t rows, int64_t rowStride) {
    A5GmTensor<bfloat16_t> gm(ptr, A5GmShape(1, 1, 1, rows, 128), A5GmStride(rowStride));
    TSTORE(gm, src);
}

AICORE inline void LoadBetaScalar(TileA5<bfloat16_t, 1, 16, 1, 1>& dst, __gm__ bfloat16_t* ptr) {
    GlobalTensor<bfloat16_t, Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>> gm(ptr);
    TLOAD(dst, gm);
}

template <int MaxR>
AICORE inline void LoadBetaMtpStrided(TileA5<bfloat16_t, MaxR, 16, DYNAMIC, 1>& dst,
                                      __gm__ bfloat16_t* ptr, int32_t rows, int64_t rowStride) {
    A5GmTensor<bfloat16_t> gm(ptr, A5GmShape(1, 1, 1, rows, 1), A5GmStride(rowStride));
    TLOAD(dst, gm);
}

template <typename T, int MaxCols>
AICORE inline void LoadMeta1D(int32_t ubAddr, __gm__ const T* ptr, int32_t count) {
    Tile<TileType::Vec, T, 1, MaxCols, BLayout::RowMajor, 1, DYNAMIC, SLayout::NoneBox, 512> tile(
        count);
    TASSIGN(tile, ubAddr);
    GlobalTensor<T, Shape<1, 1, 1, 1, DYNAMIC>, pto::Stride<1, 1, 1, DYNAMIC, 1>> gm(
        const_cast<__gm__ T*>(ptr), Shape<1, 1, 1, 1, DYNAMIC>(1, 1, 1, 1, count),
        pto::Stride<1, 1, 1, DYNAMIC, 1>(MaxCols));
    TLOAD(tile, gm);
}

// Convert BF16 [rows, 128] -> FP32 [rows, 128] once per cached head (2-way interleaved).
template <typename DstTile, typename SrcTile>
__tf__ PTO_INTERNAL void Bf16RowsToFp32Vf(typename DstTile::TileDType __out__ dst,
                                          typename SrcTile::TileDType __in__ src,
                                          uint16_t rows) {
    auto* sp = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(src);
    auto* dp = (__ubuf__ float*)__cce_get_tile_ptr(dst);
    __VEC_SCOPE__ {
        RegTensor<bfloat16_t> b0, b1;
        RegTensor<float> x0, x1;
        MaskReg mask = PSetWithType<float>(PAT_ALL);
        MaskReg bfMask = PSetWithType<half>(PAT_ALL);
        constexpr auto dist = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();
        for (uint16_t r = 0; r < rows; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128;
            vlds(b0, sp, off, UNPK_B16);
            vlds(b1, sp, off + 64, UNPK_B16);
            vcvt(x0, b0, bfMask, PART_EVEN);
            vcvt(x1, b1, bfMask, PART_EVEN);
            vsts(x0, dp, off, dist, mask);
            vsts(x1, dp, off + 64, dist, mask);
        }
    }
}

// MTP tap pre-narrowing: BF16 -> FP32 -> FP16(RINT) -> FP32 once per sequence (2-way interleaved).
template <typename DstTile, typename SrcTile>
__tf__ PTO_INTERNAL void NarrowMtpWindowVf(typename DstTile::TileDType __out__ dst,
                                           typename SrcTile::TileDType __in__ src,
                                           uint16_t rows) {
    auto* sp = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(src);
    auto* dp = (__ubuf__ float*)__cce_get_tile_ptr(dst);
    __VEC_SCOPE__ {
        RegTensor<bfloat16_t> b0, b1;
        RegTensor<half> h0, h1;
        RegTensor<float> x0, x1;
        MaskReg mask = PSetWithType<float>(PAT_ALL);
        MaskReg b16Mask = PSetWithType<half>(PAT_ALL);
        constexpr auto dist = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();
        for (uint16_t r = 0; r < rows; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128;
            vlds(b0, sp, off, UNPK_B16);
            vlds(b1, sp, off + 64, UNPK_B16);
            vcvt(x0, b0, b16Mask, PART_EVEN);
            vcvt(x1, b1, b16Mask, PART_EVEN);
            vcvt(h0, x0, mask, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(h1, x1, mask, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(x0, h0, b16Mask, PART_EVEN);
            vcvt(x1, h1, b16Mask, PART_EVEN);
            vsts(x0, dp, off, dist, mask);
            vsts(x1, dp, off + 64, dist, mask);
        }
    }
}

// Fused Plain (Mtp=false) Frontend: Conv(Q,K,V) + fast interleaved SiLU + BF16-round
// + mem_bar-free overflow-safe inv_norm L2Norm(Q,K) + interleaved Gate + Beta.
template <typename RawTile, typename WeightTile, typename BiasTile,
          typename GateInTile, typename VecTile, typename BetaInTile, typename ScalarTile>
__tf__ PTO_INTERNAL void FrontendPlainVf(
    typename RawTile::TileDType __in__ raw_bf16,
    typename WeightTile::TileDType __in__ w_f32,
    typename BiasTile::TileDType __in__ b_f32,
    typename GateInTile::TileDType __in__ gate_bf16,
    typename VecTile::TileDType __in__ gate_bias,
    typename ScalarTile::TileDType __in__ a_exp_in,
    typename BetaInTile::TileDType __in__ beta_bf16,
    typename VecTile::TileDType __out__ q_out,
    typename VecTile::TileDType __out__ k_out,
    typename VecTile::TileDType __out__ v_out,
    typename VecTile::TileDType __out__ g_out,
    typename ScalarTile::TileDType __out__ beta_out) {
    auto* rp = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(raw_bf16);
    auto* wp = (__ubuf__ float*)__cce_get_tile_ptr(w_f32);
    auto* bp = (__ubuf__ float*)__cce_get_tile_ptr(b_f32);
    auto* gip = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(gate_bf16);
    auto* gbp = (__ubuf__ float*)__cce_get_tile_ptr(gate_bias);
    auto* aep = (__ubuf__ float*)__cce_get_tile_ptr(a_exp_in);
    auto* bip = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(beta_bf16);
    auto* qp = (__ubuf__ float*)__cce_get_tile_ptr(q_out);
    auto* kp = (__ubuf__ float*)__cce_get_tile_ptr(k_out);
    auto* vp = (__ubuf__ float*)__cce_get_tile_ptr(v_out);
    auto* gp = (__ubuf__ float*)__cce_get_tile_ptr(g_out);
    auto* bop = (__ubuf__ float*)__cce_get_tile_ptr(beta_out);
    __VEC_SCOPE__ {
        RegTensor<float> acc0, acc1, x0, x1, w0, w1, tmp0, tmp1;
        RegTensor<float> den0, den1, res0, res1, sq0, s0, inv0;
        RegTensor<float> zero_v, one_v, eps_v, qscale_v, neg5_v;
        RegTensor<bfloat16_t> bf0, bf1, bf_b;
        MaskReg mask = PSetWithType<float>(PAT_ALL);
        MaskReg bfMask = PSetWithType<half>(PAT_ALL);
        MaskReg large, neg0, neg1;
        uint32_t one = 1;
        MaskReg sMask = CreatePredicate<float>(one);
        constexpr auto dist = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();
        constexpr auto distOne = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_ONEPT>())>();

        vbr(zero_v, 0.0f);
        vbr(one_v, 1.0f);
        vbr(eps_v, 1.0e-6f);
        vbr(qscale_v, kA5QueryScale);
        vbr(neg5_v, -5.0f);

        mem_bar(VST_VLD);
        // Unrolled Q (p=0), K (p=1), V (p=2) with FMA vmula and 2-way interleaved fast SiLU.
#define A5_PLAIN_CONV_SILU_FAST(P_IDX) \
        do { \
            vlds(acc0, bp, (P_IDX) * 128, NORM); \
            vlds(acc1, bp, (P_IDX) * 128 + 64, NORM); \
            for (uint16_t tap = 0; tap < 4; ++tap) { \
                const uint32_t off = (static_cast<uint32_t>(tap) * 3 + (P_IDX)) * 128; \
                vlds(bf0, rp, off, UNPK_B16); \
                vlds(bf1, rp, off + 64, UNPK_B16); \
                vlds(w0, wp, off, NORM); \
                vlds(w1, wp, off + 64, NORM); \
                vcvt(x0, bf0, bfMask, PART_EVEN); \
                vcvt(x1, bf1, bfMask, PART_EVEN); \
                vmula(acc0, x0, w0, mask, MODE_ZEROING); \
                vmula(acc1, x1, w1, mask, MODE_ZEROING); \
            } \
            vmuls(den0, acc0, -1.0f, mask, MODE_ZEROING); \
            vmuls(den1, acc1, -1.0f, mask, MODE_ZEROING); \
            vmins(den0, den0, 88.0f, mask, MODE_ZEROING); \
            vmins(den1, den1, 88.0f, mask, MODE_ZEROING); \
            vexp(den0, den0, mask, MODE_ZEROING); \
            vexp(den1, den1, mask, MODE_ZEROING); \
            vadds(den0, den0, 1.0f, mask, MODE_ZEROING); \
            vadds(den1, den1, 1.0f, mask, MODE_ZEROING); \
            vdiv(res0, acc0, den0, mask, MODE_ZEROING); \
            vdiv(res1, acc1, den1, mask, MODE_ZEROING); \
            vcmps_lt(neg0, acc0, -80.0f, mask); \
            vcmps_lt(neg1, acc1, -80.0f, mask); \
            vmuls(den0, acc0, 0.5f, mask, MODE_ZEROING); \
            vmuls(den1, acc1, 0.5f, mask, MODE_ZEROING); \
            vmins(den0, den0, 0.0f, mask, MODE_ZEROING); \
            vmins(den1, den1, 0.0f, mask, MODE_ZEROING); \
            vexp(den0, den0, mask, MODE_ZEROING); \
            vexp(den1, den1, mask, MODE_ZEROING); \
            vmins(tmp0, acc0, 0.0f, mask, MODE_ZEROING); \
            vmins(tmp1, acc1, 0.0f, mask, MODE_ZEROING); \
            vmaxs(tmp0, tmp0, -128.0f, mask, MODE_ZEROING); \
            vmaxs(tmp1, tmp1, -128.0f, mask, MODE_ZEROING); \
            vmul(tmp0, tmp0, den0, mask, MODE_ZEROING); \
            vmul(tmp1, tmp1, den1, mask, MODE_ZEROING); \
            vmul(tmp0, tmp0, den0, mask, MODE_ZEROING); \
            vmul(tmp1, tmp1, den1, mask, MODE_ZEROING); \
            vsel(res0, tmp0, res0, neg0); \
            vsel(res1, tmp1, res1, neg1); \
            vcvt(bf0, res0, mask, ROUND_R, RS_DISABLE, PART_EVEN); \
            vcvt(bf1, res1, mask, ROUND_R, RS_DISABLE, PART_EVEN); \
            vcvt(res0, bf0, bfMask, PART_EVEN); \
            vcvt(res1, bf1, bfMask, PART_EVEN); \
        } while (0)

        // Q (p=0): Conv + Fast SiLU + mem_bar-free overflow-safe L2Norm + QueryScale
        A5_PLAIN_CONV_SILU_FAST(0);
        vabs(tmp0, res0, mask, MODE_ZEROING);
        vabs(tmp1, res1, mask, MODE_ZEROING);
        vmax(tmp0, tmp0, tmp1, mask, MODE_ZEROING);
        vcmax(s0, tmp0, mask, MODE_ZEROING);
        vdup(den0, s0, mask, POS_LOWEST, MODE_ZEROING);
        vcmps_gt(large, den0, 0x1p60f, mask);
        vmuls(tmp0, res0, 0x1p-68f, mask, MODE_ZEROING);
        vmuls(tmp1, res1, 0x1p-68f, mask, MODE_ZEROING);
        vsel(res0, tmp0, res0, large);
        vsel(res1, tmp1, res1, large);
        vsel(tmp0, zero_v, eps_v, large);
        vmul(sq0, res0, res0, mask, MODE_ZEROING);
        vmula(sq0, res1, res1, mask, MODE_ZEROING);
        vcadd(s0, sq0, mask, MODE_ZEROING);
        vadd(s0, s0, tmp0, sMask, MODE_ZEROING);
        vsqrt(s0, s0, sMask, MODE_ZEROING);
        vdiv(inv0, qscale_v, s0, sMask, MODE_ZEROING);
        vdup(den0, inv0, mask, POS_LOWEST, MODE_ZEROING);
        vmul(res0, res0, den0, mask, MODE_ZEROING);
        vmul(res1, res1, den0, mask, MODE_ZEROING);
        vsts(res0, qp, 0, dist, mask);
        vsts(res1, qp, 64, dist, mask);

        // K (p=1): Conv + Fast SiLU + mem_bar-free overflow-safe L2Norm
        A5_PLAIN_CONV_SILU_FAST(1);
        vabs(tmp0, res0, mask, MODE_ZEROING);
        vabs(tmp1, res1, mask, MODE_ZEROING);
        vmax(tmp0, tmp0, tmp1, mask, MODE_ZEROING);
        vcmax(s0, tmp0, mask, MODE_ZEROING);
        vdup(den0, s0, mask, POS_LOWEST, MODE_ZEROING);
        vcmps_gt(large, den0, 0x1p60f, mask);
        vmuls(tmp0, res0, 0x1p-68f, mask, MODE_ZEROING);
        vmuls(tmp1, res1, 0x1p-68f, mask, MODE_ZEROING);
        vsel(res0, tmp0, res0, large);
        vsel(res1, tmp1, res1, large);
        vsel(tmp0, zero_v, eps_v, large);
        vmul(sq0, res0, res0, mask, MODE_ZEROING);
        vmula(sq0, res1, res1, mask, MODE_ZEROING);
        vcadd(s0, sq0, mask, MODE_ZEROING);
        vadd(s0, s0, tmp0, sMask, MODE_ZEROING);
        vsqrt(s0, s0, sMask, MODE_ZEROING);
        vdiv(inv0, one_v, s0, sMask, MODE_ZEROING);
        vdup(den0, inv0, mask, POS_LOWEST, MODE_ZEROING);
        vmul(res0, res0, den0, mask, MODE_ZEROING);
        vmul(res1, res1, den0, mask, MODE_ZEROING);
        vsts(res0, kp, 0, dist, mask);
        vsts(res1, kp, 64, dist, mask);

        // V (p=2): Conv + Fast SiLU
        A5_PLAIN_CONV_SILU_FAST(2);
        vsts(res0, vp, 0, dist, mask);
        vsts(res1, vp, 64, dist, mask);
#undef A5_PLAIN_CONV_SILU_FAST

        // Interleaved Gate decay (half=0 & half=1) + Beta sigmoid in parallel!
        vlds(w0, aep, 0, BRC_B32);
        vlds(w1, aep, 1, BRC_B32);
        vlds(sq0, aep, 2, BRC_B32);
        vlds(bf0, gip, 0, UNPK_B16);
        vlds(bf1, gip, 64, UNPK_B16);
        vlds(bf_b, bip, 0, UNPK_B16);
        vlds(tmp0, gbp, 0, NORM);
        vlds(tmp1, gbp, 64, NORM);
        vcvt(x0, bf0, bfMask, PART_EVEN);
        vcvt(x1, bf1, bfMask, PART_EVEN);
        vcvt(s0, bf_b, bfMask, PART_EVEN);
        vmadd(x0, w0, tmp0, mask, MODE_ZEROING);
        vmadd(x1, w0, tmp1, mask, MODE_ZEROING);
        vmul(x0, x0, w1, mask, MODE_ZEROING);
        vmul(x1, x1, w1, mask, MODE_ZEROING);
        vmul(x0, x0, sq0, mask, MODE_ZEROING);
        vmul(x1, x1, sq0, mask, MODE_ZEROING);
        vmuls(x0, x0, -1.0f, mask, MODE_ZEROING);
        vmuls(x1, x1, -1.0f, mask, MODE_ZEROING);
        vcmps_lt(neg0, s0, 0.0f, sMask);
        vabs(s0, s0, sMask, MODE_ZEROING);
        vmuls(s0, s0, -1.0f, sMask, MODE_ZEROING);
        vexp(x0, x0, mask, MODE_ZEROING);
        vexp(x1, x1, mask, MODE_ZEROING);
        vexp(s0, s0, sMask, MODE_ZEROING);
        vsel(res0, s0, one_v, neg0);
        vadds(x0, x0, 1.0f, mask, MODE_ZEROING);
        vadds(x1, x1, 1.0f, mask, MODE_ZEROING);
        vadds(s0, s0, 1.0f, sMask, MODE_ZEROING);
        vdiv(x0, neg5_v, x0, mask, MODE_ZEROING);
        vdiv(x1, neg5_v, x1, mask, MODE_ZEROING);
        vdiv(inv0, res0, s0, sMask, MODE_ZEROING);
        vexp(x0, x0, mask, MODE_ZEROING);
        vexp(x1, x1, mask, MODE_ZEROING);
        vsts(x0, gp, 0, dist, mask);
        vsts(x1, gp, 64, dist, mask);
        vsts(inv0, bop, 0, distOne, sMask);
    }
}

// Fused MTP (Mtp=true) Frontend for token `tokIdx` inside pre-narrowed FP32 window.
// Preserves exact A5 MTP boundaries (FP16-narrowed taps, pre-SiLU BF16 round, +1e-6 norm).
template <typename RawF32Tile, typename WeightTile, typename BiasTile,
          typename GateInTile, typename VecTile, typename BetaInTile, typename ScalarTile>
__tf__ PTO_INTERNAL void FrontendMtpVf(
    typename RawF32Tile::TileDType __in__ raw_f32,
    typename WeightTile::TileDType __in__ w_f32,
    typename BiasTile::TileDType __in__ b_f32,
    typename GateInTile::TileDType __in__ gate_bf16,
    typename VecTile::TileDType __in__ gate_bias,
    typename ScalarTile::TileDType __in__ a_exp_in,
    typename BetaInTile::TileDType __in__ beta_bf16,
    typename VecTile::TileDType __out__ q_out,
    typename VecTile::TileDType __out__ k_out,
    typename VecTile::TileDType __out__ v_out,
    typename VecTile::TileDType __out__ g_out,
    typename ScalarTile::TileDType __out__ beta_out,
    uint16_t tokIdx) {
    auto* rp = (__ubuf__ float*)__cce_get_tile_ptr(raw_f32);
    auto* wp = (__ubuf__ float*)__cce_get_tile_ptr(w_f32);
    auto* bp = (__ubuf__ float*)__cce_get_tile_ptr(b_f32);
    auto* gip = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(gate_bf16);
    auto* gbp = (__ubuf__ float*)__cce_get_tile_ptr(gate_bias);
    auto* aep = (__ubuf__ float*)__cce_get_tile_ptr(a_exp_in);
    auto* bip = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(beta_bf16);
    auto* qp = (__ubuf__ float*)__cce_get_tile_ptr(q_out);
    auto* kp = (__ubuf__ float*)__cce_get_tile_ptr(k_out);
    auto* vp = (__ubuf__ float*)__cce_get_tile_ptr(v_out);
    auto* gp = (__ubuf__ float*)__cce_get_tile_ptr(g_out);
    auto* bop = (__ubuf__ float*)__cce_get_tile_ptr(beta_out);
    __VEC_SCOPE__ {
        RegTensor<float> acc0, acc1, x0, x1, w0, w1, tmp0, tmp1;
        RegTensor<float> den0, den1, res0, res1, sq0, s0, inv0;
        RegTensor<float> zero_v, one_v, eps_v, qscale_v, neg5_v;
        RegTensor<bfloat16_t> bf0, bf1, bf_b;
        MaskReg mask = PSetWithType<float>(PAT_ALL);
        MaskReg bfMask = PSetWithType<half>(PAT_ALL);
        MaskReg large, neg0, neg1;
        uint32_t one = 1;
        MaskReg sMask = CreatePredicate<float>(one);
        constexpr auto dist = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();
        constexpr auto distOne = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_ONEPT>())>();

        vbr(zero_v, 0.0f);
        vbr(one_v, 1.0f);
        vbr(eps_v, 1.0e-6f);
        vbr(qscale_v, kA5QueryScale);
        vbr(neg5_v, -5.0f);

        mem_bar(VST_VLD);
#define A5_MTP_CONV_SILU_FAST(P_IDX) \
        do { \
            vlds(acc0, bp, (P_IDX) * 128, NORM); \
            vlds(acc1, bp, (P_IDX) * 128 + 64, NORM); \
            for (uint16_t tap = 0; tap < 4; ++tap) { \
                const uint32_t rOff = ((static_cast<uint32_t>(tokIdx) + tap) * 3 + (P_IDX)) * 128; \
                const uint32_t wOff = (static_cast<uint32_t>(tap) * 3 + (P_IDX)) * 128; \
                vlds(x0, rp, rOff, NORM); \
                vlds(x1, rp, rOff + 64, NORM); \
                vlds(w0, wp, wOff, NORM); \
                vlds(w1, wp, wOff + 64, NORM); \
                vmula(acc0, x0, w0, mask, MODE_ZEROING); \
                vmula(acc1, x1, w1, mask, MODE_ZEROING); \
            } \
            vcvt(bf0, acc0, mask, ROUND_R, RS_DISABLE, PART_EVEN); \
            vcvt(bf1, acc1, mask, ROUND_R, RS_DISABLE, PART_EVEN); \
            vcvt(acc0, bf0, bfMask, PART_EVEN); \
            vcvt(acc1, bf1, bfMask, PART_EVEN); \
            vmuls(den0, acc0, -1.0f, mask, MODE_ZEROING); \
            vmuls(den1, acc1, -1.0f, mask, MODE_ZEROING); \
            vmins(den0, den0, 88.0f, mask, MODE_ZEROING); \
            vmins(den1, den1, 88.0f, mask, MODE_ZEROING); \
            vexp(den0, den0, mask, MODE_ZEROING); \
            vexp(den1, den1, mask, MODE_ZEROING); \
            vadds(den0, den0, 1.0f, mask, MODE_ZEROING); \
            vadds(den1, den1, 1.0f, mask, MODE_ZEROING); \
            vdiv(res0, acc0, den0, mask, MODE_ZEROING); \
            vdiv(res1, acc1, den1, mask, MODE_ZEROING); \
            vcmps_lt(neg0, acc0, -80.0f, mask); \
            vcmps_lt(neg1, acc1, -80.0f, mask); \
            vmuls(den0, acc0, 0.5f, mask, MODE_ZEROING); \
            vmuls(den1, acc1, 0.5f, mask, MODE_ZEROING); \
            vmins(den0, den0, 0.0f, mask, MODE_ZEROING); \
            vmins(den1, den1, 0.0f, mask, MODE_ZEROING); \
            vexp(den0, den0, mask, MODE_ZEROING); \
            vexp(den1, den1, mask, MODE_ZEROING); \
            vmins(tmp0, acc0, 0.0f, mask, MODE_ZEROING); \
            vmins(tmp1, acc1, 0.0f, mask, MODE_ZEROING); \
            vmaxs(tmp0, tmp0, -128.0f, mask, MODE_ZEROING); \
            vmaxs(tmp1, tmp1, -128.0f, mask, MODE_ZEROING); \
            vmul(tmp0, tmp0, den0, mask, MODE_ZEROING); \
            vmul(tmp1, tmp1, den1, mask, MODE_ZEROING); \
            vmul(tmp0, tmp0, den0, mask, MODE_ZEROING); \
            vmul(tmp1, tmp1, den1, mask, MODE_ZEROING); \
            vsel(res0, tmp0, res0, neg0); \
            vsel(res1, tmp1, res1, neg1); \
            vcvt(bf0, res0, mask, ROUND_R, RS_DISABLE, PART_EVEN); \
            vcvt(bf1, res1, mask, ROUND_R, RS_DISABLE, PART_EVEN); \
            vcvt(res0, bf0, bfMask, PART_EVEN); \
            vcvt(res1, bf1, bfMask, PART_EVEN); \
        } while (0)

        A5_MTP_CONV_SILU_FAST(0);
        vabs(tmp0, res0, mask, MODE_ZEROING);
        vabs(tmp1, res1, mask, MODE_ZEROING);
        vmax(tmp0, tmp0, tmp1, mask, MODE_ZEROING);
        vcmax(s0, tmp0, mask, MODE_ZEROING);
        vdup(den0, s0, mask, POS_LOWEST, MODE_ZEROING);
        vcmps_gt(large, den0, 0x1p60f, mask);
        vmuls(tmp0, res0, 0x1p-68f, mask, MODE_ZEROING);
        vmuls(tmp1, res1, 0x1p-68f, mask, MODE_ZEROING);
        vsel(res0, tmp0, res0, large);
        vsel(res1, tmp1, res1, large);
        vsel(tmp0, zero_v, eps_v, large);
        vmul(sq0, res0, res0, mask, MODE_ZEROING);
        vmula(sq0, res1, res1, mask, MODE_ZEROING);
        vcadd(s0, sq0, mask, MODE_ZEROING);
        vadd(s0, s0, tmp0, sMask, MODE_ZEROING);
        vsqrt(s0, s0, sMask, MODE_ZEROING);
        vdiv(inv0, qscale_v, s0, sMask, MODE_ZEROING);
        vdup(den0, inv0, mask, POS_LOWEST, MODE_ZEROING);
        vmul(res0, res0, den0, mask, MODE_ZEROING);
        vmul(res1, res1, den0, mask, MODE_ZEROING);
        vsts(res0, qp, 0, dist, mask);
        vsts(res1, qp, 64, dist, mask);

        A5_MTP_CONV_SILU_FAST(1);
        vabs(tmp0, res0, mask, MODE_ZEROING);
        vabs(tmp1, res1, mask, MODE_ZEROING);
        vmax(tmp0, tmp0, tmp1, mask, MODE_ZEROING);
        vcmax(s0, tmp0, mask, MODE_ZEROING);
        vdup(den0, s0, mask, POS_LOWEST, MODE_ZEROING);
        vcmps_gt(large, den0, 0x1p60f, mask);
        vmuls(tmp0, res0, 0x1p-68f, mask, MODE_ZEROING);
        vmuls(tmp1, res1, 0x1p-68f, mask, MODE_ZEROING);
        vsel(res0, tmp0, res0, large);
        vsel(res1, tmp1, res1, large);
        vsel(tmp0, zero_v, eps_v, large);
        vmul(sq0, res0, res0, mask, MODE_ZEROING);
        vmula(sq0, res1, res1, mask, MODE_ZEROING);
        vcadd(s0, sq0, mask, MODE_ZEROING);
        vadd(s0, s0, tmp0, sMask, MODE_ZEROING);
        vsqrt(s0, s0, sMask, MODE_ZEROING);
        vdiv(inv0, one_v, s0, sMask, MODE_ZEROING);
        vdup(den0, inv0, mask, POS_LOWEST, MODE_ZEROING);
        vmul(res0, res0, den0, mask, MODE_ZEROING);
        vmul(res1, res1, den0, mask, MODE_ZEROING);
        vsts(res0, kp, 0, dist, mask);
        vsts(res1, kp, 64, dist, mask);

        A5_MTP_CONV_SILU_FAST(2);
        vsts(res0, vp, 0, dist, mask);
        vsts(res1, vp, 64, dist, mask);
#undef A5_MTP_CONV_SILU_FAST

        const uint32_t gBase = static_cast<uint32_t>(tokIdx) * 128;
        vlds(w0, aep, 0, BRC_B32);
        vlds(w1, aep, 1, BRC_B32);
        vlds(sq0, aep, 2, BRC_B32);
        vlds(bf0, gip, gBase, UNPK_B16);
        vlds(bf1, gip, gBase + 64, UNPK_B16);
        vlds(bf_b, bip, static_cast<uint32_t>(tokIdx) * 16, UNPK_B16);
        vlds(tmp0, gbp, 0, NORM);
        vlds(tmp1, gbp, 64, NORM);
        vcvt(x0, bf0, bfMask, PART_EVEN);
        vcvt(x1, bf1, bfMask, PART_EVEN);
        vcvt(s0, bf_b, bfMask, PART_EVEN);
        vmadd(x0, w0, tmp0, mask, MODE_ZEROING);
        vmadd(x1, w0, tmp1, mask, MODE_ZEROING);
        vmul(x0, x0, w1, mask, MODE_ZEROING);
        vmul(x1, x1, w1, mask, MODE_ZEROING);
        vmul(x0, x0, sq0, mask, MODE_ZEROING);
        vmul(x1, x1, sq0, mask, MODE_ZEROING);
        vmuls(x0, x0, -1.0f, mask, MODE_ZEROING);
        vmuls(x1, x1, -1.0f, mask, MODE_ZEROING);
        vcmps_lt(neg0, s0, 0.0f, sMask);
        vabs(s0, s0, sMask, MODE_ZEROING);
        vmuls(s0, s0, -1.0f, sMask, MODE_ZEROING);
        vexp(x0, x0, mask, MODE_ZEROING);
        vexp(x1, x1, mask, MODE_ZEROING);
        vexp(s0, s0, sMask, MODE_ZEROING);
        vsel(res0, s0, one_v, neg0);
        vadds(x0, x0, 1.0f, mask, MODE_ZEROING);
        vadds(x1, x1, 1.0f, mask, MODE_ZEROING);
        vadds(s0, s0, 1.0f, sMask, MODE_ZEROING);
        vdiv(x0, neg5_v, x0, mask, MODE_ZEROING);
        vdiv(x1, neg5_v, x1, mask, MODE_ZEROING);
        vdiv(inv0, res0, s0, sMask, MODE_ZEROING);
        vexp(x0, x0, mask, MODE_ZEROING);
        vexp(x1, x1, mask, MODE_ZEROING);
        vsts(x0, gp, 0, dist, mask);
        vsts(x1, gp, 64, dist, mask);
        vsts(inv0, bop, 0, distOne, sMask);
    }
}

// Single-pass 2-row interleaved register-resident Recurrence:
//   S_dec = S_src * g
//   kv[r] = sum(S_dec[r] * k)
//   delta[r] = (v[vStart+r] - kv[r]) * beta   (broadcast in-register via vdup POS_LOWEST!)
//   S_dst = S_dec + delta[r] * k
//   out_bf16[r] = round_bf16(sum(S_dst[r] * q))
// Reads S_src ONCE and writes S_dst ONCE (50% less UB traffic, ZERO in-loop mem_bar!).
template <int Rows, typename StateTile, typename VecTile, typename ScalarTile,
          typename RowTile, typename OutTile>
__tf__ PTO_INTERNAL void RecurrenceFusedVf(
    typename StateTile::TileDType __out__ s_dst,
    typename StateTile::TileDType __in__ s_src,
    typename VecTile::TileDType __in__ g_in,
    typename VecTile::TileDType __in__ k_in,
    typename VecTile::TileDType __in__ q_in,
    typename VecTile::TileDType __in__ v_in,
    typename ScalarTile::TileDType __in__ beta_in,
    typename RowTile::TileDType __out__ reduced_tmp,
    typename OutTile::TileDType __out__ out_bf16,
    uint16_t vStart) {
    auto* sd = (__ubuf__ float*)__cce_get_tile_ptr(s_dst);
    auto* ss = (__ubuf__ float*)__cce_get_tile_ptr(s_src);
    auto* gp = (__ubuf__ float*)__cce_get_tile_ptr(g_in);
    auto* kp = (__ubuf__ float*)__cce_get_tile_ptr(k_in);
    auto* qp = (__ubuf__ float*)__cce_get_tile_ptr(q_in);
    auto* vp = (__ubuf__ float*)__cce_get_tile_ptr(v_in);
    auto* bp = (__ubuf__ float*)__cce_get_tile_ptr(beta_in);
    auto* rp = (__ubuf__ float*)__cce_get_tile_ptr(reduced_tmp);
    auto* op = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(out_bf16);
    __VEC_SCOPE__ {
        RegTensor<float> g0, g1, k0, k1, q0, q1, beta_r;
        RegTensor<float> s0a, s1a, s0b, s1b, p0a, p0b, ra, rb, va, vb;
        RegTensor<bfloat16_t> ob;
        MaskReg mask = PSetWithType<float>(PAT_ALL);
        uint32_t one = 1;
        MaskReg sMask = CreatePredicate<float>(one);
        constexpr auto dist = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();
        constexpr auto distOne = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_ONEPT>())>();

        mem_bar(VST_VLD);
        vlds(g0, gp, 0, NORM);
        vlds(g1, gp, 64, NORM);
        vlds(k0, kp, 0, NORM);
        vlds(k1, kp, 64, NORM);
        vlds(q0, qp, 0, NORM);
        vlds(q1, qp, 64, NORM);
        vlds(beta_r, bp, 0, BRC_B32);

        constexpr uint16_t kHalfRows = static_cast<uint16_t>(Rows / 2);
        for (uint16_t r = 0; r < kHalfRows; ++r) {
            const uint32_t oA = static_cast<uint32_t>(r) * 256;
            const uint32_t oB = oA + 128;
            // 1. Load S_src once & decay in-register
            vlds(s0a, ss, oA, NORM);
            vlds(s1a, ss, oA + 64, NORM);
            vlds(s0b, ss, oB, NORM);
            vlds(s1b, ss, oB + 64, NORM);
            vmul(s0a, s0a, g0, mask, MODE_ZEROING);
            vmul(s1a, s1a, g1, mask, MODE_ZEROING);
            vmul(s0b, s0b, g0, mask, MODE_ZEROING);
            vmul(s1b, s1b, g1, mask, MODE_ZEROING);
            // 2. kv = sum(S_dec * k)
            vmul(p0a, s0a, k0, mask, MODE_ZEROING);
            vmul(p0b, s0b, k0, mask, MODE_ZEROING);
            vmula(p0a, s1a, k1, mask, MODE_ZEROING);
            vmula(p0b, s1b, k1, mask, MODE_ZEROING);
            vcadd(ra, p0a, mask, MODE_ZEROING);
            vcadd(rb, p0b, mask, MODE_ZEROING);
            // 3. delta = (v - kv) * beta in lane 0 -> in-register broadcast!
            vlds(va, vp, static_cast<uint32_t>(vStart) + r * 2, BRC_B32);
            vlds(vb, vp, static_cast<uint32_t>(vStart) + r * 2 + 1, BRC_B32);
            vsub(ra, va, ra, sMask, MODE_ZEROING);
            vsub(rb, vb, rb, sMask, MODE_ZEROING);
            vmul(ra, ra, beta_r, sMask, MODE_ZEROING);
            vmul(rb, rb, beta_r, sMask, MODE_ZEROING);
            vdup(va, ra, mask, POS_LOWEST, MODE_ZEROING);
            vdup(vb, rb, mask, POS_LOWEST, MODE_ZEROING);
            // 4. Rank-1 update S_dst = S_dec + delta * k & store once
            vmula(s0a, k0, va, mask, MODE_ZEROING);
            vmula(s1a, k1, va, mask, MODE_ZEROING);
            vmula(s0b, k0, vb, mask, MODE_ZEROING);
            vmula(s1b, k1, vb, mask, MODE_ZEROING);
            vsts(s0a, sd, oA, dist, mask);
            vsts(s1a, sd, oA + 64, dist, mask);
            vsts(s0b, sd, oB, dist, mask);
            vsts(s1b, sd, oB + 64, dist, mask);
            // 5. out = sum(S_dst * q)
            vmul(p0a, s0a, q0, mask, MODE_ZEROING);
            vmul(p0b, s0b, q0, mask, MODE_ZEROING);
            vmula(p0a, s1a, q1, mask, MODE_ZEROING);
            vmula(p0b, s1b, q1, mask, MODE_ZEROING);
            vcadd(ra, p0a, mask, MODE_ZEROING);
            vcadd(rb, p0b, mask, MODE_ZEROING);
            vsts(ra, rp, r * 2, distOne, sMask);
            vsts(rb, rp, r * 2 + 1, distOne, sMask);
        }
        mem_bar(VST_VLD);
        if constexpr (Rows == 32) {
            uint32_t cnt = 32;
            MaskReg rMask = CreatePredicate<float>(cnt);
            vlds(s0a, rp, 0, NORM);
            vcvt(ob, s0a, rMask, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(ob, op, 0, PK_B32, rMask);
        } else if constexpr (Rows == 64) {
            vlds(s0a, rp, 0, NORM);
            vcvt(ob, s0a, mask, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(ob, op, 0, PK_B32, mask);
        } else {
            vlds(s0a, rp, 0, NORM);
            vlds(s0b, rp, 64, NORM);
            vcvt(ob, s0a, mask, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(ob, op, 0, PK_B32, mask);
            vcvt(ob, s0b, mask, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(ob, op, 64, PK_B32, mask);
        }
    }
}

template <typename ScalarTile, typename BiasTile>
__tf__ PTO_INTERNAL void ExpScalarVf(typename ScalarTile::TileDType __out__ dst,
                                     typename BiasTile::TileDType __out__ gate_bias_inout,
                                     float a_log_val) {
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

template <typename DstTile>
__tf__ PTO_INTERNAL void ZeroRowsVf(typename DstTile::TileDType __out__ dst, uint16_t rows) {
    auto* dp = (__ubuf__ float*)__cce_get_tile_ptr(dst);
    __VEC_SCOPE__ {
        RegTensor<float> z;
        MaskReg mask = PSetWithType<float>(PAT_ALL);
        constexpr auto dist = std::integral_constant<::DistVST,
            static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();
        vbr(z, 0.0f);
        const uint16_t blocks = static_cast<uint16_t>(rows * 2);
        for (uint16_t blk = 0; blk < blocks; ++blk) {
            vsts(z, dp, blk * 64, dist, mask);
        }
    }
}

struct A5TaskInfo {
    int64_t batch;
    int64_t head;
    int64_t vStart;
    int64_t begin;
    int64_t count;
    int64_t accepted;
    int64_t convRead;
    int64_t convWrite;
    int64_t ssmRead;
    int32_t ssmWrite[17];
};

// Zero-division incremental task stepper for (batch, head, vShard) with step = blockNum.
template <int Rows>
struct A5TaskCursor {
    static constexpr int32_t kVShards = 128 / Rows;
    static constexpr int32_t kVShift  = (kVShards == 1) ? 0 : ((kVShards == 2) ? 1 : 2);
    static constexpr int32_t kVMask   = kVShards - 1;

    int64_t tid;
    int64_t totalTasks;
    int64_t blockNum;
    int32_t heads;
    int32_t batch;
    int32_t head;
    int32_t vShard;
    int32_t stepBatch;
    int32_t stepHead;
    int32_t stepVShard;

    AICORE inline void Init(int64_t startTid, int64_t total, int64_t bNum, int64_t numHeads) {
        tid = startTid;
        totalTasks = total;
        blockNum = bNum;
        heads = static_cast<int32_t>(numHeads);
        const int32_t s32 = static_cast<int32_t>(startTid);
        vShard = s32 & kVMask;
        const int32_t hTask = s32 >> kVShift;
        batch = hTask / heads;
        head = hTask - batch * heads;

        const int32_t bn32 = static_cast<int32_t>(bNum);
        stepVShard = bn32 & kVMask;
        const int32_t stepHT = bn32 >> kVShift;
        stepBatch = stepHT / heads;
        stepHead = stepHT - stepBatch * heads;
    }

    AICORE inline void Advance() {
        tid += blockNum;
        int32_t carryH = 0;
        if constexpr (kVShards > 1) {
            vShard += stepVShard;
            if (vShard >= kVShards) {
                vShard -= kVShards;
                carryH = 1;
            }
        }
        head += stepHead + carryH;
        batch += stepBatch;
        if (head >= heads) {
            head -= heads;
            ++batch;
        }
    }
};

struct A5MetaView {
    bool cacheBatch;
    bool cacheSsm;
    bool cacheALog;
    __ubuf__ int32_t* offsetsUb;
    __ubuf__ int32_t* convReadUb;
    __ubuf__ int32_t* convWriteUb;
    __ubuf__ int32_t* acceptedUb;
    __ubuf__ int32_t* ssmReadUb;
    __ubuf__ int32_t* ssmWriteUb;
    __ubuf__ float* aLogUb;

    AICORE inline float GetALog(const Args& a, int64_t head) const {
        return cacheALog ? aLogUb[head] : a.a_log[head];
    }
};

template <bool Mtp, int Rows>
AICORE inline bool ValidateA5TaskCached(const Args& a, const TilingData& t,
                                        const A5MetaView& mv,
                                        int32_t batch32, int32_t head32, int32_t vShard,
                                        A5TaskInfo& info) {
    const int64_t batch = batch32;
    const int64_t head = head32;
    const int64_t vStart = static_cast<int64_t>(vShard) * Rows;
    const int64_t begin = mv.cacheBatch ? mv.offsetsUb[batch] : a.offsets[batch];
    const int64_t end = mv.cacheBatch ? mv.offsetsUb[batch + 1] : a.offsets[batch + 1];
    const int64_t count = end - begin;
    const int64_t accepted = Mtp ? (mv.cacheBatch ? mv.acceptedUb[batch] : a.accepted[batch]) : 1;
    if (begin < 0 || end > t.tokens || count <= 0 || count > t.max_query_tokens ||
        (!Mtp && (begin != batch || count != 1)) ||
        accepted < 1 || accepted > t.max_query_tokens) {
        return false;
    }
    const int64_t convRead = mv.cacheBatch ? mv.convReadUb[batch] : a.conv_read[batch];
    const int64_t convWrite = mv.cacheBatch ? mv.convWriteUb[batch] : a.conv_write[batch];
    const int64_t ssmBase = batch * t.max_query_tokens;
    const int64_t ssmRead = mv.cacheSsm
        ? mv.ssmReadUb[ssmBase + accepted - 1]
        : a.ssm_read[ssmBase + accepted - 1];
    if (convRead < 0 || convRead >= t.conv_input_slots ||
        ssmRead < 0 || ssmRead >= t.ssm_input_slots ||
        convWrite < -1 || convWrite >= t.conv_output_slots) {
        return false;
    }
    for (int64_t i = 0; i < count; ++i) {
        const int32_t slot = mv.cacheSsm
            ? mv.ssmWriteUb[ssmBase + i]
            : a.ssm_write[ssmBase + i];
        if (slot < -1 || slot >= t.ssm_output_slots) {
            return false;
        }
        info.ssmWrite[i] = slot;
    }
    info.batch = batch;
    info.head = head;
    info.vStart = vStart;
    info.begin = begin;
    info.count = count;
    info.accepted = accepted;
    info.convRead = convRead;
    info.convWrite = convWrite;
    info.ssmRead = ssmRead;
    return true;
}

template <bool Mtp, int Rows>
AICORE inline bool FetchValidTaskA5(const Args& a, const TilingData& t,
                                    const A5MetaView& mv,
                                    A5TaskCursor<Rows>& cur, A5TaskInfo& info) {
    while (cur.tid < cur.totalTasks) {
        const int32_t b = cur.batch;
        const int32_t h = cur.head;
        const int32_t v = cur.vShard;
        cur.Advance();
        if (ValidateA5TaskCached<Mtp, Rows>(a, t, mv, b, h, v, info)) {
            return true;
        }
    }
    return false;
}

template <int Rows>
struct PlainA5Ub {
    static_assert(Rows == 32 || Rows == 64 || Rows == 128, "Rows must be 32/64/128");
    static constexpr int32_t kMaxCachedBatch = 256;
    static constexpr int32_t kMaxCachedHeads = 128;
    static constexpr int32_t kStateBytes = Rows * 128 * 4;
    static constexpr int32_t kState0 = 0;
    static constexpr int32_t kState1 = kStateBytes;
    static constexpr int32_t kParamBase = 2 * kStateBytes;
    static constexpr int32_t kWF32 = kParamBase;                // 12 * 512 = 6144
    static constexpr int32_t kBF32 = kWF32 + 6144;              // 3 * 512 = 1536
    static constexpr int32_t kGateBias = kBF32 + 1536;          // 512
    static constexpr int32_t kAExp = kGateBias + 512;           // 512
    static constexpr int32_t kParamBfTmp = kAExp + 512;         // 12 * 256 = 3072
    static constexpr int32_t kBiasBfTmp = kParamBfTmp + 3072;   // 3 * 256 = 768 -> align 1024
    static constexpr int32_t kIoBase = kBiasBfTmp + 1024;
    static constexpr int32_t kSlotBytes = 3072 + 512 + 512 + 512; // 4608
    static constexpr int32_t kSlot0 = kIoBase;
    static constexpr int32_t kSlot1 = kIoBase + kSlotBytes;
    static constexpr int32_t kVecBase = kSlot1 + kSlotBytes;
    static constexpr int32_t kQ = kVecBase;
    static constexpr int32_t kK = kQ + 512;
    static constexpr int32_t kV = kK + 512;
    static constexpr int32_t kG = kV + 512;
    static constexpr int32_t kReduced = kG + 512;
    static constexpr int32_t kBetaF32 = kReduced + 512;
    // Bulk-DMA metadata cache (6144 B total, 512B-aligned)
    static constexpr int32_t kMetaOffsets   = kBetaF32 + 512;         // 384 * 4 = 1536
    static constexpr int32_t kMetaConvRead  = kMetaOffsets + 1536;    // 256 * 4 = 1024
    static constexpr int32_t kMetaConvWrite = kMetaConvRead + 1024;   // 256 * 4 = 1024
    static constexpr int32_t kMetaSsmRead   = kMetaConvWrite + 1024;  // 256 * 4 = 1024
    static constexpr int32_t kMetaSsmWrite  = kMetaSsmRead + 1024;    // 256 * 4 = 1024
    static constexpr int32_t kMetaALog      = kMetaSsmWrite + 1024;   // 128 * 4 = 512
    static constexpr int32_t kUbEnd         = kMetaALog + 512;
    static_assert(kUbEnd <= 262144, "PlainA5Ub exceeds 256 KiB UB");

    static constexpr int32_t SlotRaw(int b) { return (b ? kSlot1 : kSlot0); }
    static constexpr int32_t SlotGate(int b) { return (b ? kSlot1 : kSlot0) + 3072; }
    static constexpr int32_t SlotBeta(int b) { return (b ? kSlot1 : kSlot0) + 3584; }
    static constexpr int32_t SlotOut(int b) { return (b ? kSlot1 : kSlot0) + 4096; }
    static constexpr int32_t StateAddr(int b) { return b ? kState1 : kState0; }
};

template <int Rows>
AICORE inline void LoadHeadParamsA5(int32_t wF32Addr, int32_t bF32Addr,
                                    int32_t gateBiasAddr, int32_t aExpAddr,
                                    int32_t wBfAddr, int32_t bBfAddr,
                                    const Args& a, const TilingData& t,
                                    const A5MetaView& mv, int64_t head) {
    const int64_t partStride = t.heads * 128;
    const int64_t channel = head * 128;
    TileA5<bfloat16_t, 12, 128> wBf;
    TileA5<bfloat16_t, 3, 128> bBf;
    TileA5<float, 12, 128> wF;
    TileA5<float, 3, 128> bF;
    TileA5<float, 1, 128> gb;
    TileA5<float, 1, 8, 1, 1> aExp;
    TASSIGN(wBf, wBfAddr);
    TASSIGN(bBf, bBfAddr);
    TASSIGN(wF, wF32Addr);
    TASSIGN(bF, bF32Addr);
    TASSIGN(gb, gateBiasAddr);
    TASSIGN(aExp, aExpAddr);

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
    LoadBf16Strided<12>(wBf, a.conv_weight + channel, partStride);
    if (a.conv_bias) {
        LoadBf16Strided<3>(bBf, a.conv_bias + channel, partStride);
    }
    LoadF32Contig<1, 128>(gb, a.gate_bias + channel);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

    Bf16RowsToFp32Vf<decltype(wF), decltype(wBf)>(wF.data(), wBf.data(), 12);
    if (a.conv_bias) {
        Bf16RowsToFp32Vf<decltype(bF), decltype(bBf)>(bF.data(), bBf.data(), 3);
    } else {
        ZeroRowsVf<decltype(bF)>(bF.data(), 3);
    }
    ExpScalarVf<decltype(aExp), decltype(gb)>(aExp.data(), gb.data(), mv.GetALog(a, head));
}

// Split Small (3.3 KB) BEFORE State (64 KB) with separate events so Frontend overlaps ssm_in DMA!
template <int Rows>
AICORE inline void IssueLoadPlainSlotA5(int buf, const A5TaskInfo& info,
                                        const Args& a, const TilingData& t,
                                        int64_t partStride, int64_t channels) {
    using U = PlainA5Ub<Rows>;
    TileA5<float, Rows, 128> st;
    TileA5<bfloat16_t, 9, 128> hist;
    TileA5<bfloat16_t, 3, 128> curr;
    TileA5<bfloat16_t, 1, 128> gIn;
    TileA5<bfloat16_t, 1, 16, 1, 1> bIn;
    TASSIGN(st, U::StateAddr(buf));
    TASSIGN(hist, U::SlotRaw(buf));
    TASSIGN(curr, U::SlotRaw(buf) + 9 * 256);
    TASSIGN(gIn, U::SlotGate(buf));
    TASSIGN(bIn, U::SlotBeta(buf));
    const int64_t ch = info.head * 128;
    // Small tensors FIRST -> immediate Frontend start!
    LoadBf16Strided<9>(hist, a.conv_in + info.convRead * 3 * channels + ch, partStride);
    LoadBf16Strided<3>(curr, a.qkv + info.begin * channels + ch, partStride);
    LoadBf16Strided<1>(gIn, a.gate + (info.begin * t.heads + info.head) * 128, partStride);
    LoadBetaScalar(bIn, a.beta + info.begin * t.heads + info.head);
    set_flag(PIPE_MTE2, PIPE_V, buf ? EVENT_ID1 : EVENT_ID0);
    // Large 64 KB state streams concurrently with FrontendPlainVf!
    LoadF32Contig<Rows, 128>(
        st, a.ssm_in + (info.ssmRead * t.heads + info.head) * 16384 + info.vStart * 128);
    set_flag(PIPE_MTE2, PIPE_V, buf ? EVENT_ID7 : EVENT_ID6);
}

template <int Rows>
AICORE inline void RunPlainA5(const Args& a, const TilingData& t) {
    using U = PlainA5Ub<Rows>;
    constexpr int kVShards = 128 / Rows;
    const int64_t totalTasks = t.batch * t.heads * kVShards;
    const int64_t blockNum = get_block_num();
    const int64_t partStride = t.heads * 128;
    const int64_t channels = 3 * partStride;

    set_mask_norm();
    set_vector_mask(-1, -1);

    // Bulk-DMA small metadata arrays into UB ONCE to eliminate ~200-cyc uncached GM scalar reads!
    Tile<TileType::Vec, int32_t, 1, 384, BLayout::RowMajor, 1, 384, SLayout::NoneBox, 512> metaOffsetsT;
    Tile<TileType::Vec, int32_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512> metaConvReadT;
    Tile<TileType::Vec, int32_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512> metaConvWriteT;
    Tile<TileType::Vec, int32_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512> metaSsmReadT;
    Tile<TileType::Vec, int32_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512> metaSsmWriteT;
    Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, 1, 128, SLayout::NoneBox, 512> metaALogT;
    TASSIGN(metaOffsetsT, U::kMetaOffsets);
    TASSIGN(metaConvReadT, U::kMetaConvRead);
    TASSIGN(metaConvWriteT, U::kMetaConvWrite);
    TASSIGN(metaSsmReadT, U::kMetaSsmRead);
    TASSIGN(metaSsmWriteT, U::kMetaSsmWrite);
    TASSIGN(metaALogT, U::kMetaALog);

    A5MetaView mv{};
    mv.cacheBatch = (t.batch > 0 && t.batch <= U::kMaxCachedBatch);
    mv.cacheSsm = (mv.cacheBatch && t.max_query_tokens == 1);
    mv.cacheALog = (t.heads > 0 && t.heads <= U::kMaxCachedHeads);
    mv.offsetsUb   = metaOffsetsT.data();
    mv.convReadUb  = metaConvReadT.data();
    mv.convWriteUb = metaConvWriteT.data();
    mv.acceptedUb  = nullptr;
    mv.ssmReadUb   = metaSsmReadT.data();
    mv.ssmWriteUb  = metaSsmWriteT.data();
    mv.aLogUb      = metaALogT.data();
    if (mv.cacheBatch || mv.cacheALog) {
        if (mv.cacheBatch) {
            const int32_t b32 = static_cast<int32_t>(t.batch);
            LoadMeta1D<int32_t, 384>(U::kMetaOffsets, a.offsets, b32 + 1);
            LoadMeta1D<int32_t, 256>(U::kMetaConvRead, a.conv_read, b32);
            LoadMeta1D<int32_t, 256>(U::kMetaConvWrite, a.conv_write, b32);
            if (mv.cacheSsm) {
                LoadMeta1D<int32_t, 256>(U::kMetaSsmRead, a.ssm_read, b32);
                LoadMeta1D<int32_t, 256>(U::kMetaSsmWrite, a.ssm_write, b32);
            }
        }
        if (mv.cacheALog) {
            LoadMeta1D<float, 128>(U::kMetaALog, a.a_log, static_cast<int32_t>(t.heads));
        }
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
    }

    A5TaskCursor<Rows> cur;
    cur.Init(get_block_idx(), totalTasks, blockNum, t.heads);
    A5TaskInfo curInfo, nextInfo;
    if (!FetchValidTaskA5<false, Rows>(a, t, mv, cur, curInfo)) {
        return;
    }

    TileA5<float, 12, 128> wF;
    TileA5<float, 3, 128> bF;
    TileA5<float, 1, 128> gateBias, qVec, kVec, vVec, gVec, reducedVec;
    TileA5<float, 1, 8, 1, 1> aExp, betaF32;
    TASSIGN(wF, U::kWF32);
    TASSIGN(bF, U::kBF32);
    TASSIGN(gateBias, U::kGateBias);
    TASSIGN(aExp, U::kAExp);
    TASSIGN(qVec, U::kQ);
    TASSIGN(kVec, U::kK);
    TASSIGN(vVec, U::kV);
    TASSIGN(gVec, U::kG);
    TASSIGN(reducedVec, U::kReduced);
    TASSIGN(betaF32, U::kBetaF32);

    int curBuf = 0;
    bool slotInFlight[2] = {false, false};
    // Issue tiny head params (4 KB) BEFORE slot 0 so parameter conversion overlaps with ssm_in!
    const int64_t ch0 = curInfo.head * 128;
    TileA5<bfloat16_t, 12, 128> wBf0;
    TileA5<bfloat16_t, 3, 128> bBf0;
    TASSIGN(wBf0, U::kParamBfTmp);
    TASSIGN(bBf0, U::kBiasBfTmp);
    LoadBf16Strided<12>(wBf0, a.conv_weight + ch0, partStride);
    if (a.conv_bias) {
        LoadBf16Strided<3>(bBf0, a.conv_bias + ch0, partStride);
    }
    LoadF32Contig<1, 128>(gateBias, a.gate_bias + ch0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

    IssueLoadPlainSlotA5<Rows>(curBuf, curInfo, a, t, partStride, channels);
    bool hasNext = FetchValidTaskA5<false, Rows>(a, t, mv, cur, nextInfo);
    if (hasNext) {
        IssueLoadPlainSlotA5<Rows>(1, nextInfo, a, t, partStride, channels);
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    Bf16RowsToFp32Vf<decltype(wF), decltype(wBf0)>(wF.data(), wBf0.data(), 12);
    if (a.conv_bias) {
        Bf16RowsToFp32Vf<decltype(bF), decltype(bBf0)>(bF.data(), bBf0.data(), 3);
    } else {
        ZeroRowsVf<decltype(bF)>(bF.data(), 3);
    }
    ExpScalarVf<decltype(aExp), decltype(gateBias)>(
        aExp.data(), gateBias.data(), mv.GetALog(a, curInfo.head));
    int64_t cachedHead = curInfo.head;

    while (true) {
        const event_t evSmall = curBuf ? EVENT_ID1 : EVENT_ID0;
        const event_t evState = curBuf ? EVENT_ID7 : EVENT_ID6;
        const event_t evStore = curBuf ? EVENT_ID3 : EVENT_ID2;

        if (curInfo.head != cachedHead) {
            LoadHeadParamsA5<Rows>(U::kWF32, U::kBF32, U::kGateBias, U::kAExp,
                                   U::kParamBfTmp, U::kBiasBfTmp, a, t, mv, curInfo.head);
            cachedHead = curInfo.head;
        }

        TileA5<float, Rows, 128> st;
        TileA5<bfloat16_t, 12, 128> rawWin;
        TileA5<bfloat16_t, 9, 128> convOutWin;
        TileA5<bfloat16_t, 1, 128> gIn;
        TileA5<bfloat16_t, 1, 16, 1, 1> bIn;
        TileA5<bfloat16_t, 1, Rows> outTile;
        TASSIGN(st, U::StateAddr(curBuf));
        TASSIGN(rawWin, U::SlotRaw(curBuf));
        TASSIGN(convOutWin, U::SlotRaw(curBuf) + 3 * 256);
        TASSIGN(gIn, U::SlotGate(curBuf));
        TASSIGN(bIn, U::SlotBeta(curBuf));
        TASSIGN(outTile, U::SlotOut(curBuf));

        // Wait ONLY on Small tensors -> overlap FrontendPlainVf with 64 KB ssm_in DMA!
        wait_flag(PIPE_MTE2, PIPE_V, evSmall);
        FrontendPlainVf<decltype(rawWin), decltype(wF), decltype(bF),
                        decltype(gIn), decltype(gateBias), decltype(bIn), decltype(aExp)>(
            rawWin.data(), wF.data(), bF.data(), gIn.data(), gateBias.data(),
            aExp.data(), bIn.data(), qVec.data(), kVec.data(), vVec.data(),
            gVec.data(), betaF32.data());

        // Now wait for 64 KB state & any prior MTE3 store on curBuf, then run single-pass Recurrence!
        wait_flag(PIPE_MTE2, PIPE_V, evState);
        if (slotInFlight[curBuf]) {
            wait_flag(PIPE_MTE3, PIPE_V, evStore);
            slotInFlight[curBuf] = false;
        }
        RecurrenceFusedVf<Rows, decltype(st), decltype(gVec), decltype(betaF32),
                          decltype(reducedVec), decltype(outTile)>(
            st.data(), st.data(), gVec.data(), kVec.data(), qVec.data(), vVec.data(),
            betaF32.data(), reducedVec.data(), outTile.data(),
            static_cast<uint16_t>(curInfo.vStart));

        set_flag(PIPE_V, PIPE_MTE3, evStore);
        set_flag(PIPE_V, PIPE_MTE2, evStore);
        wait_flag(PIPE_V, PIPE_MTE3, evStore);

        const int64_t ssmSlot = curInfo.ssmWrite[0];
        if (ssmSlot >= 0) {
            StoreF32Contig<Rows, 128>(
                a.ssm_out + (ssmSlot * t.heads + curInfo.head) * 16384 + curInfo.vStart * 128, st);
        }
        StoreBf16Contig<1, Rows>(
            a.output + (curInfo.begin * t.heads + curInfo.head) * 128 + curInfo.vStart, outTile);
        if (curInfo.vStart == 0 && curInfo.convWrite >= 0) {
            StoreBf16Strided<9>(
                a.conv_out + curInfo.convWrite * 3 * channels + curInfo.head * 128,
                convOutWin, partStride);
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, evStore);
        set_flag(PIPE_MTE3, PIPE_V, evStore);
        slotInFlight[curBuf] = true;

        if (!hasNext) {
            wait_flag(PIPE_V, PIPE_MTE2, evStore);
            wait_flag(PIPE_MTE3, PIPE_MTE2, evStore);
            break;
        }
        const int prevBuf = curBuf;
        curInfo = nextInfo;
        curBuf ^= 1;
        hasNext = FetchValidTaskA5<false, Rows>(a, t, mv, cur, nextInfo);
        wait_flag(PIPE_V, PIPE_MTE2, evStore);
        wait_flag(PIPE_MTE3, PIPE_MTE2, evStore);
        if (hasNext) {
            IssueLoadPlainSlotA5<Rows>(prevBuf, nextInfo, a, t, partStride, channels);
        }
    }
    for (int b = 0; b < 2; ++b) {
        if (slotInFlight[b]) {
            wait_flag(PIPE_MTE3, PIPE_V, b ? EVENT_ID3 : EVENT_ID2);
        }
    }
    pipe_barrier(PIPE_ALL);
}

template <int Rows>
struct MtpA5Ub {
    static_assert(Rows == 32 || Rows == 64 || Rows == 128, "Rows must be 32/64/128");
    static constexpr int32_t kMaxTokens = 17;
    static constexpr int32_t kMaxWinRows = (kMaxTokens + 3) * 3; // 60 rows
    static constexpr int32_t kMaxCachedBatch = 256;
    static constexpr int32_t kMaxCachedSsm = 256;
    static constexpr int32_t kMaxCachedHeads = 128;

    static constexpr int32_t kStateBytes = Rows * 128 * 4;
    static constexpr int32_t kState0 = 0;
    static constexpr int32_t kState1 = kStateBytes;
    static constexpr int32_t kParamBase = 2 * kStateBytes;
    static constexpr int32_t kWF32 = kParamBase;                // 6144
    static constexpr int32_t kBF32 = kWF32 + 6144;              // 1536
    static constexpr int32_t kGateBias = kBF32 + 1536;          // 512
    static constexpr int32_t kAExp = kGateBias + 512;           // 512
    static constexpr int32_t kParamBfTmp = kAExp + 512;         // 3072
    static constexpr int32_t kBiasBfTmp = kParamBfTmp + 3072;   // 1024
    // Double-buffered IO slots (2 * 20992 = 41984 B) for cross-task prefetch!
    static constexpr int32_t kIoSlotBytes = 15360 + 4608 + 1024; // 20992
    static constexpr int32_t kIoSlot0 = kBiasBfTmp + 1024;
    static constexpr int32_t kIoSlot1 = kIoSlot0 + kIoSlotBytes;
    static constexpr int32_t kRawWinF32 = kIoSlot1 + kIoSlotBytes; // 60 * 512 = 30720
    static constexpr int32_t kOut0 = kRawWinF32 + 30720;        // 512
    static constexpr int32_t kOut1 = kOut0 + 512;               // 512
    static constexpr int32_t kQ = kOut1 + 512;                  // 512
    static constexpr int32_t kK = kQ + 512;                     // 512
    static constexpr int32_t kV = kK + 512;                     // 512
    static constexpr int32_t kG = kV + 512;                     // 512
    static constexpr int32_t kReduced = kG + 512;               // 512
    static constexpr int32_t kBetaF32 = kReduced + 512;         // 512
    // Bulk-DMA metadata cache (7168 B)
    static constexpr int32_t kMetaOffsets   = kBetaF32 + 512;         // 384 * 4 = 1536
    static constexpr int32_t kMetaConvRead  = kMetaOffsets + 1536;    // 256 * 4 = 1024
    static constexpr int32_t kMetaConvWrite = kMetaConvRead + 1024;   // 256 * 4 = 1024
    static constexpr int32_t kMetaAccepted  = kMetaConvWrite + 1024;  // 256 * 4 = 1024
    static constexpr int32_t kMetaSsmRead   = kMetaAccepted + 1024;   // 256 * 4 = 1024
    static constexpr int32_t kMetaSsmWrite  = kMetaSsmRead + 1024;    // 256 * 4 = 1024
    static constexpr int32_t kMetaALog      = kMetaSsmWrite + 1024;   // 128 * 4 = 512
    static constexpr int32_t kUbEnd         = kMetaALog + 512;
    static_assert(kUbEnd <= 262144, "MtpA5Ub exceeds 256 KiB UB");

    static constexpr int32_t StateAddr(int b) { return b ? kState1 : kState0; }
    static constexpr int32_t OutAddr(int b) { return b ? kOut1 : kOut0; }
    static constexpr int32_t SlotRawBf(int b) { return b ? kIoSlot1 : kIoSlot0; }
    static constexpr int32_t SlotGate(int b) { return (b ? kIoSlot1 : kIoSlot0) + 15360; }
    static constexpr int32_t SlotBeta(int b) { return (b ? kIoSlot1 : kIoSlot0) + 19968; }
};

template <int Rows>
AICORE inline void IssueLoadMtpSmallA5(int ioBuf, const A5TaskInfo& info,
                                       const Args& a, const TilingData& t,
                                       int64_t partStride, int64_t channels) {
    using U = MtpA5Ub<Rows>;
    const int32_t count = static_cast<int32_t>(info.count);
    const int64_t ch = info.head * 128;
    const event_t evIo = ioBuf ? EVENT_ID1 : EVENT_ID0;

    TileA5<bfloat16_t, 9, 128> histBf;
    TileA5<bfloat16_t, U::kMaxWinRows, 128, DYNAMIC, 128> qkvBf(count * 3);
    TileA5<bfloat16_t, U::kMaxTokens, 128, DYNAMIC, 128> gateBf(count);
    TileA5<bfloat16_t, U::kMaxTokens, 16, DYNAMIC, 1> betaBf(count);
    TASSIGN(histBf, U::SlotRawBf(ioBuf));
    TASSIGN(qkvBf, U::SlotRawBf(ioBuf) + 9 * 256);
    TASSIGN(gateBf, U::SlotGate(ioBuf));
    TASSIGN(betaBf, U::SlotBeta(ioBuf));

    LoadBf16Strided<9>(
        histBf, a.conv_in + (info.convRead * t.conv_history + info.accepted - 1) * channels + ch,
        partStride);
    LoadBf16DynStrided<U::kMaxWinRows>(qkvBf, a.qkv + info.begin * channels + ch,
                                       count * 3, partStride);
    LoadBf16DynStrided<U::kMaxTokens>(gateBf, a.gate + (info.begin * t.heads + info.head) * 128,
                                      count, partStride);
    LoadBetaMtpStrided<U::kMaxTokens>(betaBf, a.beta + info.begin * t.heads + info.head,
                                      count, t.heads);
    set_flag(PIPE_MTE2, PIPE_V, evIo);
    set_flag(PIPE_MTE2, PIPE_MTE3, evIo);
}

template <int Rows>
AICORE inline void IssueLoadMtpStateA5(int stateBuf, const A5TaskInfo& info,
                                       const Args& a, const TilingData& t) {
    using U = MtpA5Ub<Rows>;
    TileA5<float, Rows, 128> st;
    TASSIGN(st, U::StateAddr(stateBuf));
    LoadF32Contig<Rows, 128>(
        st, a.ssm_in + (info.ssmRead * t.heads + info.head) * 16384 + info.vStart * 128);
    set_flag(PIPE_MTE2, PIPE_V, stateBuf ? EVENT_ID7 : EVENT_ID6);
}

template <int Rows>
AICORE inline void RunMtpA5(const Args& a, const TilingData& t) {
    using U = MtpA5Ub<Rows>;
    constexpr int kVShards = 128 / Rows;
    const int64_t totalTasks = t.batch * t.heads * kVShards;
    const int64_t blockNum = get_block_num();
    const int64_t partStride = t.heads * 128;
    const int64_t channels = 3 * partStride;

    set_mask_norm();
    set_vector_mask(-1, -1);

    Tile<TileType::Vec, int32_t, 1, 384, BLayout::RowMajor, 1, 384, SLayout::NoneBox, 512> metaOffsetsT;
    Tile<TileType::Vec, int32_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512> metaConvReadT;
    Tile<TileType::Vec, int32_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512> metaConvWriteT;
    Tile<TileType::Vec, int32_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512> metaAcceptedT;
    Tile<TileType::Vec, int32_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512> metaSsmReadT;
    Tile<TileType::Vec, int32_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512> metaSsmWriteT;
    Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, 1, 128, SLayout::NoneBox, 512> metaALogT;
    TASSIGN(metaOffsetsT, U::kMetaOffsets);
    TASSIGN(metaConvReadT, U::kMetaConvRead);
    TASSIGN(metaConvWriteT, U::kMetaConvWrite);
    TASSIGN(metaAcceptedT, U::kMetaAccepted);
    TASSIGN(metaSsmReadT, U::kMetaSsmRead);
    TASSIGN(metaSsmWriteT, U::kMetaSsmWrite);
    TASSIGN(metaALogT, U::kMetaALog);

    A5MetaView mv{};
    mv.cacheBatch = (t.batch > 0 && t.batch <= U::kMaxCachedBatch);
    mv.cacheSsm = (mv.cacheBatch && (t.batch * t.max_query_tokens) <= U::kMaxCachedSsm);
    mv.cacheALog = (t.heads > 0 && t.heads <= U::kMaxCachedHeads);
    mv.offsetsUb   = metaOffsetsT.data();
    mv.convReadUb  = metaConvReadT.data();
    mv.convWriteUb = metaConvWriteT.data();
    mv.acceptedUb  = metaAcceptedT.data();
    mv.ssmReadUb   = metaSsmReadT.data();
    mv.ssmWriteUb  = metaSsmWriteT.data();
    mv.aLogUb      = metaALogT.data();
    if (mv.cacheBatch || mv.cacheALog) {
        if (mv.cacheBatch) {
            const int32_t b32 = static_cast<int32_t>(t.batch);
            LoadMeta1D<int32_t, 384>(U::kMetaOffsets, a.offsets, b32 + 1);
            LoadMeta1D<int32_t, 256>(U::kMetaConvRead, a.conv_read, b32);
            LoadMeta1D<int32_t, 256>(U::kMetaConvWrite, a.conv_write, b32);
            LoadMeta1D<int32_t, 256>(U::kMetaAccepted, a.accepted, b32);
            if (mv.cacheSsm) {
                const int32_t s32 = static_cast<int32_t>(t.batch * t.max_query_tokens);
                LoadMeta1D<int32_t, 256>(U::kMetaSsmRead, a.ssm_read, s32);
                LoadMeta1D<int32_t, 256>(U::kMetaSsmWrite, a.ssm_write, s32);
            }
        }
        if (mv.cacheALog) {
            LoadMeta1D<float, 128>(U::kMetaALog, a.a_log, static_cast<int32_t>(t.heads));
        }
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
    }

    A5TaskCursor<Rows> cur;
    cur.Init(get_block_idx(), totalTasks, blockNum, t.heads);
    A5TaskInfo curInfo, nextInfo;
    if (!FetchValidTaskA5<true, Rows>(a, t, mv, cur, curInfo)) {
        return;
    }

    TileA5<float, 12, 128> wF;
    TileA5<float, 3, 128> bF;
    TileA5<float, 1, 128> gateBias, qVec, kVec, vVec, gVec, reducedVec;
    TileA5<float, 1, 8, 1, 1> aExp, betaF32;
    TileA5<float, U::kMaxWinRows, 128> rawWinF32Full;

    TASSIGN(wF, U::kWF32);
    TASSIGN(bF, U::kBF32);
    TASSIGN(gateBias, U::kGateBias);
    TASSIGN(aExp, U::kAExp);
    TASSIGN(qVec, U::kQ);
    TASSIGN(kVec, U::kK);
    TASSIGN(vVec, U::kV);
    TASSIGN(gVec, U::kG);
    TASSIGN(reducedVec, U::kReduced);
    TASSIGN(betaF32, U::kBetaF32);
    TASSIGN(rawWinF32Full, U::kRawWinF32);

    // Prologue: head params FIRST, then Task 0 Small (so Narrow+Frontend0 overlap ssm_in!),
    // then Task 0 State into stateBuf 0, and prefetch Task 1 Small into ioBuf 1!
    const int64_t ch0 = curInfo.head * 128;
    TileA5<bfloat16_t, 12, 128> wBf0;
    TileA5<bfloat16_t, 3, 128> bBf0;
    TASSIGN(wBf0, U::kParamBfTmp);
    TASSIGN(bBf0, U::kBiasBfTmp);
    LoadBf16Strided<12>(wBf0, a.conv_weight + ch0, partStride);
    if (a.conv_bias) {
        LoadBf16Strided<3>(bBf0, a.conv_bias + ch0, partStride);
    }
    LoadF32Contig<1, 128>(gateBias, a.gate_bias + ch0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

    int curIoBuf = 0;
    int curStateBuf = 0;
    IssueLoadMtpSmallA5<Rows>(curIoBuf, curInfo, a, t, partStride, channels);
    IssueLoadMtpStateA5<Rows>(curStateBuf, curInfo, a, t);

    bool hasNext = FetchValidTaskA5<true, Rows>(a, t, mv, cur, nextInfo);
    if (hasNext) {
        IssueLoadMtpSmallA5<Rows>(1, nextInfo, a, t, partStride, channels);
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    Bf16RowsToFp32Vf<decltype(wF), decltype(wBf0)>(wF.data(), wBf0.data(), 12);
    if (a.conv_bias) {
        Bf16RowsToFp32Vf<decltype(bF), decltype(bBf0)>(bF.data(), bBf0.data(), 3);
    } else {
        ZeroRowsVf<decltype(bF)>(bF.data(), 3);
    }
    ExpScalarVf<decltype(aExp), decltype(gateBias)>(
        aExp.data(), gateBias.data(), mv.GetALog(a, curInfo.head));
    int64_t cachedHead = curInfo.head;

    bool storeInFlight[2] = {false, false};
    bool ioVBusy[2] = {false, false};
    bool ioConvBusy[2] = {false, false};

    while (true) {
        const event_t evIo = curIoBuf ? EVENT_ID1 : EVENT_ID0;
        const event_t evState = curStateBuf ? EVENT_ID7 : EVENT_ID6;
        const int32_t count = static_cast<int32_t>(curInfo.count);
        const int64_t ch = curInfo.head * 128;

        if (curInfo.head != cachedHead) {
            LoadHeadParamsA5<Rows>(U::kWF32, U::kBF32, U::kGateBias, U::kAExp,
                                   U::kParamBfTmp, U::kBiasBfTmp, a, t, mv, curInfo.head);
            cachedHead = curInfo.head;
        }

        TileA5<bfloat16_t, U::kMaxWinRows, 128> rawWinBfFull;
        TileA5<bfloat16_t, U::kMaxTokens, 128> gateInFull;
        TileA5<bfloat16_t, U::kMaxTokens, 16> betaInFull;
        TASSIGN(rawWinBfFull, U::SlotRawBf(curIoBuf));
        TASSIGN(gateInFull, U::SlotGate(curIoBuf));
        TASSIGN(betaInFull, U::SlotBeta(curIoBuf));

        // 1. Write conv_out as soon as Small MTE2 finishes (overlapped behind Narrow + Frontend!)
        wait_flag(PIPE_MTE2, PIPE_MTE3, evIo);
        const bool writeConv = (curInfo.vStart == 0 && curInfo.convWrite >= 0);
        if (writeConv) {
            TileA5<bfloat16_t, U::kMaxWinRows, 128, DYNAMIC, 128> convOut((count + 2) * 3);
            TASSIGN(convOut, U::SlotRawBf(curIoBuf) + 3 * 256);
            StoreBf16DynStrided<U::kMaxWinRows>(
                a.conv_out + curInfo.convWrite * t.conv_history * channels + ch,
                convOut, (count + 2) * 3, partStride);
            set_flag(PIPE_MTE3, PIPE_MTE2, evIo);
            ioConvBusy[curIoBuf] = true;
        }

        // 2. Narrow window immediately when Small arrives (overlapped with 64 KB ssm_in DMA!)
        wait_flag(PIPE_MTE2, PIPE_V, evIo);
        NarrowMtpWindowVf<decltype(rawWinF32Full), decltype(rawWinBfFull)>(
            rawWinF32Full.data(), rawWinBfFull.data(), static_cast<uint16_t>((count + 3) * 3));

        int prevBuf = curStateBuf;
        bool stM2NeedWait = false;
        int nextStartStateBuf = 0;

        for (int32_t i = 0; i < count; ++i) {
            const int srcBuf = prevBuf;
            const int dstBuf = srcBuf ^ 1;
            const event_t evDst = dstBuf ? EVENT_ID3 : EVENT_ID2;

            // FrontendMtpVf(0) overlaps with 64 KB ssm_in DMA!
            FrontendMtpVf<decltype(rawWinF32Full), decltype(wF), decltype(bF),
                          decltype(gateInFull), decltype(gateBias), decltype(betaInFull), decltype(aExp)>(
                rawWinF32Full.data(), wF.data(), bF.data(), gateInFull.data(), gateBias.data(),
                aExp.data(), betaInFull.data(), qVec.data(), kVec.data(), vVec.data(),
                gVec.data(), betaF32.data(), static_cast<uint16_t>(i));

            if (i == 0) {
                wait_flag(PIPE_MTE2, PIPE_V, evState);
            }
            if (storeInFlight[dstBuf]) {
                wait_flag(PIPE_MTE3, PIPE_V, evDst);
                storeInFlight[dstBuf] = false;
            }
            TileA5<float, Rows, 128> stSrc, stDst;
            TileA5<bfloat16_t, 1, Rows> outTile;
            TASSIGN(stSrc, U::StateAddr(srcBuf));
            TASSIGN(stDst, U::StateAddr(dstBuf));
            TASSIGN(outTile, U::OutAddr(dstBuf));

            RecurrenceFusedVf<Rows, decltype(stDst), decltype(gVec), decltype(betaF32),
                              decltype(reducedVec), decltype(outTile)>(
                stDst.data(), stSrc.data(), gVec.data(), kVec.data(), qVec.data(), vVec.data(),
                betaF32.data(), reducedVec.data(), outTile.data(),
                static_cast<uint16_t>(curInfo.vStart));

            // On the last token, srcBuf is immediately free for next task's 64 KB ssm_in prefetch!
            if (i == count - 1) {
                nextStartStateBuf = srcBuf;
                set_flag(PIPE_V, PIPE_MTE2, evIo);
                ioVBusy[curIoBuf] = true;
                if (hasNext) {
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                    if (stM2NeedWait) {
                        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
                        stM2NeedWait = false;
                    }
                    IssueLoadMtpStateA5<Rows>(nextStartStateBuf, nextInfo, a, t);
                } else if (stM2NeedWait) {
                    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
                    stM2NeedWait = false;
                }
            }

            set_flag(PIPE_V, PIPE_MTE3, evDst);
            wait_flag(PIPE_V, PIPE_MTE3, evDst);
            const int64_t slot = curInfo.ssmWrite[i];
            if (slot >= 0) {
                StoreF32Contig<Rows, 128>(
                    a.ssm_out + (slot * t.heads + curInfo.head) * 16384 + curInfo.vStart * 128, stDst);
            }
            StoreBf16Contig<1, Rows>(
                a.output + ((curInfo.begin + i) * t.heads + curInfo.head) * 128 + curInfo.vStart, outTile);
            set_flag(PIPE_MTE3, PIPE_V, evDst);
            storeInFlight[dstBuf] = true;
            // On the second-to-last token, dstBuf becomes srcBuf of the last token -> signal MTE2!
            if (i == count - 2) {
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
                stM2NeedWait = true;
            }
            prevBuf = dstBuf;
        }

        if (!hasNext) {
            break;
        }
        const int prevIoBuf = curIoBuf;
        curInfo = nextInfo;
        curIoBuf ^= 1;
        curStateBuf = nextStartStateBuf;
        hasNext = FetchValidTaskA5<true, Rows>(a, t, mv, cur, nextInfo);
        if (hasNext) {
            const event_t evPrevIo = prevIoBuf ? EVENT_ID1 : EVENT_ID0;
            if (ioVBusy[prevIoBuf]) {
                wait_flag(PIPE_V, PIPE_MTE2, evPrevIo);
                ioVBusy[prevIoBuf] = false;
            }
            if (ioConvBusy[prevIoBuf]) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, evPrevIo);
                ioConvBusy[prevIoBuf] = false;
            }
            IssueLoadMtpSmallA5<Rows>(prevIoBuf, nextInfo, a, t, partStride, channels);
        }
    }

    for (int b = 0; b < 2; ++b) {
        if (storeInFlight[b]) {
            wait_flag(PIPE_MTE3, PIPE_V, b ? EVENT_ID3 : EVENT_ID2);
        }
        if (ioVBusy[b]) {
            wait_flag(PIPE_V, PIPE_MTE2, b ? EVENT_ID1 : EVENT_ID0);
        }
        if (ioConvBusy[b]) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, b ? EVENT_ID1 : EVENT_ID0);
        }
    }
    pipe_barrier(PIPE_ALL);
}

#endif  // defined(__DAV_C310_VEC__)

template <bool Mtp, int Rows>
AICORE inline void RunOptA5(const Args& a, const TilingData& t) {
#if defined(__DAV_C310_VEC__)
    if constexpr (Mtp) {
        RunMtpA5<Rows>(a, t);
    } else {
        RunPlainA5<Rows>(a, t);
    }
#endif
}

template <bool Mtp>
AICORE inline void Run(const Args& a, const TilingData& t) {
#if defined(__DAV_C310_VEC__)
    if (t.batch * t.heads >= get_block_num()) {
        RunOptA5<Mtp, 128>(a, t);
    } else if (t.batch * t.heads * 2 >= get_block_num()) {
        RunOptA5<Mtp, 64>(a, t);
    } else {
        RunOptA5<Mtp, 32>(a, t);
    }
#endif
}
