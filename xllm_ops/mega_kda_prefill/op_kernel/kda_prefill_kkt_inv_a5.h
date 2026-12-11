/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once
#include "kda_prefill_chunk_h_a5.h"

// A5 V5 Fused C=64 KKT + Aqk + Blockwise 4x16x16 SIMD Inverse + Cube Schur Complement:
//   - Phase A (AIV): Midpoint-pivot 3x32x32 decomposition (p1 = g[16], p2 = g[32], p3 = g[48])
//     with algebraic vexp reuse -> ONLY 65 vexp rows/AIV, 11 vector regs (0 spills!), 50/50 balanced!
//   - Phase B-Cube1: ONLY 3 fused 32x32 TF32 pairs (6 matmuls vs 10 in V4!) -> WsAqk, WsAkk.
//   - Phase B-Vec1:
//       * Owner AIV inverts ALL FOUR 16x16 diagonal blocks IN PARALLEL (64-wide SIMD, 15 steps vs
//         63 steps = 8.4x fewer ops!), writes diagonal/upper-zero A2 blocks directly to inv_out,
//         and publishes tiny 16x16/32x32 Schur blocks to Cube2.
//       * Peer AIV masks + scales Aqk by (16/sqrt(128)) and stores balanced FP16 directly to aqk_out.
//   - Phase B-Cube2: Overlapped behind next chunk's Phase A! Computes B10b, B32, B32b, Off32b in
//     7 tiny 16x16/32x32 TF32 matmuls and stores off-diagonal A2 blocks directly to inv_out!
namespace mega_kda_prefill_kkt_inv_a5 {
#if __CCE_AICORE__ == 310
using namespace pto;
using namespace mega_kda_prefill_utils;
namespace H = mega_kda_prefill_chunk_h_kda;
using GS = Shape<1, 1, 1, DYNAMIC, DYNAMIC>;
using ST = pto::Stride<1, 1, 1, DYNAMIC, 1>;
template <typename T>
using GM = GlobalTensor<T, GS, ST>;
template <typename T, int R, int C, int VR = R, int VC = C>
using VecT = Tile<TileType::Vec, T, R, C, BLayout::RowMajor, VR, VC, SLayout::NoneBox, 512>;

// Per-slot FP32 scratch layout (46080 floats = 180 KiB/slot; 2 slots = 92160 <= 114688):
constexpr int32_t kOffTopQ    = 0;      // 32x128 (4096) -- contiguous with kOffTopK => 64x128!
constexpr int32_t kOffTopK    = 4096;   // 32x128 (4096)
constexpr int32_t kOffTopKc   = 8192;   // 32x128 (4096)
constexpr int32_t kOffOAKc    = 12288;  // 32x128 (4096)
constexpr int32_t kOffBotQ    = 16384;  // 32x128 (4096) -- contiguous with kOffBotK => 64x128!
constexpr int32_t kOffBotK    = 20480;  // 32x128 (4096)
constexpr int32_t kOffBotKc   = 24576;  // 32x128 (4096)
constexpr int32_t kOffOAQ     = 28672;  // 32x128 (4096) -- contiguous with kOffOAK => 64x128!
constexpr int32_t kOffOAK     = 32768;  // 32x128 (4096)
// Fused 64x32 Cube1 outputs: top 32x32 = Aqk quadrant, bottom 32x32 = Akk quadrant (25% less GM!).
constexpr int32_t kOffWsPair0 = 36864;  // 64x32  (2048): [Aqk00; Akk00]
constexpr int32_t kOffWsPair1 = 38912;  // 64x32  (2048): [Aqk10; Akk10]
constexpr int32_t kOffWsPair2 = 40960;  // 64x32  (2048): [Aqk11; Akk11]
// Compact Schur complement inputs (12 KiB total; ZERO GM intermediates via on-chip L0C->L1 TMOV!):
constexpr int32_t kOffD0b     = 43008;  // 16x16  (256)
constexpr int32_t kOffD1      = 43264;  // 16x16  (256)
constexpr int32_t kOffD1b     = 43520;  // 16x16  (256)
constexpr int32_t kOffD2      = 43776;  // 16x16  (256)
constexpr int32_t kOffD2b     = 44032;  // 16x16  (256)
constexpr int32_t kOffD3      = 44288;  // 16x16  (256)
constexpr int32_t kOffNegA10  = 44544;  // 16x16  (256)
constexpr int32_t kOffNegA32  = 44800;  // 16x16  (256)
constexpr int32_t kOffNegAbt  = 45056;  // 32x32  (1024): [NegAbtTop (16x32); NegAbtBot (16x32)]
constexpr int32_t kSlotStride = 46080;
constexpr int32_t kCoreStride = 2 * kSlotStride;  // 92160 <= kA5StageWsElementsPerCore (114688)

#if defined(__DAV_C310_VEC__)

// 2-half interleaved midpoint-pivot scaler for a 32-row panel:
// Overlaps all 4 vexps per row and hides BF16 Q/K loads & converts behind vexp!
template <typename Out32, typename G32, typename Bf32>
__tf__ PTO_INTERNAL void Scale32MidVf(
    typename Out32::TileDType __out__ q_out,
    typename Out32::TileDType __out__ k_out,
    typename Out32::TileDType __out__ kc_out,
    typename G32::TileDType __in__ g_in,
    typename Bf32::TileDType __in__ q_bf_in,
    typename Bf32::TileDType __in__ k_bf_in,
    uint16_t local_n, uint16_t piv_row) {
  auto* qo = (__ubuf__ float*)__cce_get_tile_ptr(q_out);
  auto* ko = (__ubuf__ float*)__cce_get_tile_ptr(k_out);
  auto* kco = (__ubuf__ float*)__cce_get_tile_ptr(kc_out);
  auto* gp = (__ubuf__ float*)__cce_get_tile_ptr(g_in);
  auto* qp = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(q_bf_in);
  auto* kp = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(k_bf_in);
  __VEC_SCOPE__ {
    RegTensor<float> piv0, piv1, g0, g1, d0, d1, dn0, dn1, ep0, ep1, en0, en1;
    RegTensor<float> qv0, qv1, kv0, kv1, p0, p1;
    RegTensor<bfloat16_t> bq0, bq1, bk0, bk1;
    MaskReg mask = PSetWithType<float>(PAT_ALL);
    MaskReg bfMask = PSetWithType<half>(PAT_ALL);
    constexpr auto dist = std::integral_constant<::DistVST,
        static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();

    const uint32_t pivOff = static_cast<uint32_t>(piv_row) * 128;
    vlds(piv0, gp, pivOff, NORM);
    vlds(piv1, gp, pivOff + 64, NORM);
    for (uint16_t r = 0; r < local_n; ++r) {
      const uint32_t off = static_cast<uint32_t>(r) * 128;
      vlds(g0, gp, off, NORM);
      vlds(g1, gp, off + 64, NORM);
      vsub(d0, g0, piv0, mask, MODE_ZEROING);
      vsub(d1, g1, piv1, mask, MODE_ZEROING);
      vmaxs(d0, d0, -80.0f, mask, MODE_ZEROING);
      vmaxs(d1, d1, -80.0f, mask, MODE_ZEROING);
      vmins(d0, d0, 80.0f, mask, MODE_ZEROING);
      vmins(d1, d1, 80.0f, mask, MODE_ZEROING);
      vmuls(dn0, d0, -1.0f, mask, MODE_ZEROING);
      vmuls(dn1, d1, -1.0f, mask, MODE_ZEROING);
      vexp(ep0, d0, mask, MODE_ZEROING);
      vexp(ep1, d1, mask, MODE_ZEROING);
      vexp(en0, dn0, mask, MODE_ZEROING);
      vexp(en1, dn1, mask, MODE_ZEROING);
      vlds(bq0, qp, off, UNPK_B16);
      vlds(bq1, qp, off + 64, UNPK_B16);
      vlds(bk0, kp, off, UNPK_B16);
      vlds(bk1, kp, off + 64, UNPK_B16);
      vcvt(qv0, bq0, bfMask, PART_EVEN);
      vcvt(qv1, bq1, bfMask, PART_EVEN);
      vcvt(kv0, bk0, bfMask, PART_EVEN);
      vcvt(kv1, bk1, bfMask, PART_EVEN);
      vmul(p0, qv0, ep0, mask, MODE_ZEROING);
      vmul(p1, qv1, ep1, mask, MODE_ZEROING);
      vsts(p0, qo, off, dist, mask);
      vsts(p1, qo, off + 64, dist, mask);
      vmul(p0, kv0, ep0, mask, MODE_ZEROING);
      vmul(p1, kv1, ep1, mask, MODE_ZEROING);
      vsts(p0, ko, off, dist, mask);
      vsts(p1, ko, off + 64, dist, mask);
      vmul(p0, kv0, en0, mask, MODE_ZEROING);
      vmul(p1, kv1, en1, mask, MODE_ZEROING);
      vsts(p0, kco, off, dist, mask);
      vsts(p1, kco, off + 64, dist, mask);
    }
    if (local_n < 32) {
      const uint16_t pblks = static_cast<uint16_t>((32 - local_n) * 2);
      const uint32_t pbase = static_cast<uint32_t>(local_n) * 128;
      vbr(p0, 0.0f);
      for (uint16_t b = 0; b < pblks; ++b) {
        const uint32_t off = pbase + static_cast<uint32_t>(b) * 64;
        vsts(p0, qo, off, dist, mask);
        vsts(p0, ko, off, dist, mask);
        vsts(p0, kco, off, dist, mask);
      }
    }
  }
}

// 2-half interleaved algebraic reuse for vid 0: kc_oa[r] = kc_top[r] * exp(min(g[32] - g[16], 0)).
template <typename Out32, typename G32, typename Piv1>
__tf__ PTO_INTERNAL void ScaleRatio1Tile32Vf(
    typename Out32::TileDType __out__ dst_out,
    typename Out32::TileDType __in__ src_in,
    typename G32::TileDType __in__ g_in,
    typename Piv1::TileDType __in__ piv32_in) {
  auto* dst = (__ubuf__ float*)__cce_get_tile_ptr(dst_out);
  auto* src = (__ubuf__ float*)__cce_get_tile_ptr(src_in);
  auto* gp = (__ubuf__ float*)__cce_get_tile_ptr(g_in);
  auto* p32 = (__ubuf__ float*)__cce_get_tile_ptr(piv32_in);
  __VEC_SCOPE__ {
    RegTensor<float> g16_0, g16_1, g32_0, g32_1, sc0, sc1, x0, x1;
    MaskReg mask = PSetWithType<float>(PAT_ALL);
    constexpr auto dist = std::integral_constant<::DistVST,
        static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();

    vlds(g16_0, gp, 16 * 128, NORM);
    vlds(g16_1, gp, 16 * 128 + 64, NORM);
    vlds(g32_0, p32, 0, NORM);
    vlds(g32_1, p32, 64, NORM);
    vsub(sc0, g32_0, g16_0, mask, MODE_ZEROING);
    vsub(sc1, g32_1, g16_1, mask, MODE_ZEROING);
    vmins(sc0, sc0, 0.0f, mask, MODE_ZEROING);
    vmins(sc1, sc1, 0.0f, mask, MODE_ZEROING);
    vexp(sc0, sc0, mask, MODE_ZEROING);
    vexp(sc1, sc1, mask, MODE_ZEROING);
    for (uint16_t r = 0; r < 32; ++r) {
      const uint32_t off = static_cast<uint32_t>(r) * 128;
      vlds(x0, src, off, NORM);
      vlds(x1, src, off + 64, NORM);
      vmul(x0, x0, sc0, mask, MODE_ZEROING);
      vmul(x1, x1, sc1, mask, MODE_ZEROING);
      vsts(x0, dst, off, dist, mask);
      vsts(x1, dst, off + 64, dist, mask);
    }
  }
}

// 2-half interleaved algebraic reuse for vid 1: q_oa, k_oa *= exp(min(g[48]-g[32], 0)).
template <typename Out32, typename G32>
__tf__ PTO_INTERNAL void ScaleRatio2Tile32Vf(
    typename Out32::TileDType __out__ dst0_out,
    typename Out32::TileDType __out__ dst1_out,
    typename Out32::TileDType __in__ src0_in,
    typename Out32::TileDType __in__ src1_in,
    typename G32::TileDType __in__ g_in,
    uint16_t local_n) {
  auto* d0 = (__ubuf__ float*)__cce_get_tile_ptr(dst0_out);
  auto* d1 = (__ubuf__ float*)__cce_get_tile_ptr(dst1_out);
  auto* s0 = (__ubuf__ float*)__cce_get_tile_ptr(src0_in);
  auto* s1 = (__ubuf__ float*)__cce_get_tile_ptr(src1_in);
  auto* gp = (__ubuf__ float*)__cce_get_tile_ptr(g_in);
  __VEC_SCOPE__ {
    RegTensor<float> g32_0, g32_1, g48_0, g48_1, sc0, sc1, x0, x1, y0, y1;
    MaskReg mask = PSetWithType<float>(PAT_ALL);
    constexpr auto dist = std::integral_constant<::DistVST,
        static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();

    vlds(g32_0, gp, 0, NORM);
    vlds(g32_1, gp, 64, NORM);
    vlds(g48_0, gp, 16 * 128, NORM);
    vlds(g48_1, gp, 16 * 128 + 64, NORM);
    vsub(sc0, g48_0, g32_0, mask, MODE_ZEROING);
    vsub(sc1, g48_1, g32_1, mask, MODE_ZEROING);
    vmins(sc0, sc0, 0.0f, mask, MODE_ZEROING);
    vmins(sc1, sc1, 0.0f, mask, MODE_ZEROING);
    vexp(sc0, sc0, mask, MODE_ZEROING);
    vexp(sc1, sc1, mask, MODE_ZEROING);
    for (uint16_t r = 0; r < local_n; ++r) {
      const uint32_t off = static_cast<uint32_t>(r) * 128;
      vlds(x0, s0, off, NORM);
      vlds(x1, s0, off + 64, NORM);
      vlds(y0, s1, off, NORM);
      vlds(y1, s1, off + 64, NORM);
      vmul(x0, x0, sc0, mask, MODE_ZEROING);
      vmul(x1, x1, sc1, mask, MODE_ZEROING);
      vmul(y0, y0, sc0, mask, MODE_ZEROING);
      vmul(y1, y1, sc1, mask, MODE_ZEROING);
      vsts(x0, d0, off, dist, mask);
      vsts(x1, d0, off + 64, dist, mask);
      vsts(y0, d1, off, dist, mask);
      vsts(y1, d1, off + 64, dist, mask);
    }
    if (local_n < 32) {
      const uint16_t pblks = static_cast<uint16_t>((32 - local_n) * 2);
      const uint32_t pbase = static_cast<uint32_t>(local_n) * 128;
      vbr(x0, 0.0f);
      for (uint16_t b = 0; b < pblks; ++b) {
        const uint32_t off = pbase + static_cast<uint32_t>(b) * 64;
        vsts(x0, d0, off, dist, mask);
        vsts(x0, d1, off, dist, mask);
      }
    }
  }
}

// 4-way 64-lane SIMD 16x16 Diagonal Inverse + Off-Diagonal Negation + Unpacking into contiguous
// 16x16 / 32x32 UB tiles! ONLY 15 outer steps (120 FMAs vs 2016 in 64x64)!
template <typename Mat64, typename Pack16x64, typename Blk16, typename Blk32, typename BetaTile>
__tf__ PTO_INTERNAL void BlockDiagInv16x4Vf(
    typename Pack16x64::TileDType __out__ dinv_pack,
    typename Blk16::TileDType __out__ d0b_out,
    typename Blk16::TileDType __out__ d1_out,
    typename Blk16::TileDType __out__ d1b_out,
    typename Blk16::TileDType __out__ d2_out,
    typename Blk16::TileDType __out__ d2b_out,
    typename Blk16::TileDType __out__ d3_out,
    typename Blk16::TileDType __out__ d3b_out,
    typename Blk16::TileDType __out__ negA10_out,
    typename Blk16::TileDType __out__ negA32_out,
    typename Blk32::TileDType __out__ negAbt_out,
    typename Mat64::TileDType __out__ akk_inout,
    typename BetaTile::TileDType __in__ beta_in,
    typename Pack16x64::TileDType __in__ eye16x4_in,
    uint16_t valid) {
  auto* dp  = (__ubuf__ float*)__cce_get_tile_ptr(dinv_pack);
  auto* d0b = (__ubuf__ float*)__cce_get_tile_ptr(d0b_out);
  auto* d1  = (__ubuf__ float*)__cce_get_tile_ptr(d1_out);
  auto* d1b = (__ubuf__ float*)__cce_get_tile_ptr(d1b_out);
  auto* d2  = (__ubuf__ float*)__cce_get_tile_ptr(d2_out);
  auto* d2b = (__ubuf__ float*)__cce_get_tile_ptr(d2b_out);
  auto* d3  = (__ubuf__ float*)__cce_get_tile_ptr(d3_out);
  auto* d3b = (__ubuf__ float*)__cce_get_tile_ptr(d3b_out);
  auto* na10 = (__ubuf__ float*)__cce_get_tile_ptr(negA10_out);
  auto* na32 = (__ubuf__ float*)__cce_get_tile_ptr(negA32_out);
  auto* nabt = (__ubuf__ float*)__cce_get_tile_ptr(negAbt_out);
  auto* lp  = (__ubuf__ float*)__cce_get_tile_ptr(akk_inout);
  auto* bp  = (__ubuf__ float*)__cce_get_tile_ptr(beta_in);
  auto* ep  = (__ubuf__ float*)__cce_get_tile_ptr(eye16x4_in);

  __VEC_SCOPE__ {
    RegTensor<float> zero, br, bc, lv, rhs, sum0, x0, c0, c1, c2, c3, c01, c23;
    MaskReg m64 = PSetWithType<float>(PAT_ALL);
    uint32_t n16 = 16, n32 = 32, n48 = 48;
    MaskReg m16 = CreatePredicate<float>(n16);
    MaskReg m32 = CreatePredicate<float>(n32);
    MaskReg m48 = CreatePredicate<float>(n48);
    constexpr auto dist = std::integral_constant<::DistVST,
        static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();

    // 1. Strict lower-triangular mask * beta[row] for rows [0, valid), zero for [valid, 64).
    vbr(zero, 0.0f);
    vsts(zero, lp, 0, dist, m64);
    for (uint16_t r = 1; r < valid; ++r) {
      const uint32_t off = static_cast<uint32_t>(r) * 64;
      uint32_t cnt = r;
      MaskReg m_low = CreatePredicate<float>(cnt);
      vlds(br, bp, r, BRC_B32);
      vlds(lv, lp, off, NORM);
      vsel(lv, lv, zero, m_low);
      vmul(lv, lv, br, m64, MODE_ZEROING);
      vsts(lv, lp, off, dist, m64);
    }
    for (uint16_t r = valid; r < 64; ++r) {
      vsts(zero, lp, static_cast<uint32_t>(r) * 64, dist, m64);
    }
    mem_bar(VST_VLD);

    // 2. 4-way parallel 16x16 unit lower-triangular forward substitution (ONLY 15 steps!).
    vlds(rhs, ep, 0, NORM);
    vsts(rhs, dp, 0, dist, m64);
    for (uint16_t r = 1; r < 16; ++r) {
      mem_bar(VST_VLD);
      vbr(sum0, 0.0f);
      for (uint16_t j = 0; j < r; ++j) {
        vlds(x0, dp, static_cast<uint32_t>(j) * 64, NORM);
        vlds(c0, lp, static_cast<uint32_t>(r) * 64 + j, BRC_B32);
        vlds(c1, lp, static_cast<uint32_t>(16 + r) * 64 + (16 + j), BRC_B32);
        vlds(c2, lp, static_cast<uint32_t>(32 + r) * 64 + (32 + j), BRC_B32);
        vlds(c3, lp, static_cast<uint32_t>(48 + r) * 64 + (48 + j), BRC_B32);
        vsel(c01, c0, c1, m16);
        vsel(c23, c2, c3, m48);
        vsel(c0, c01, c23, m32);
        vmula(sum0, x0, c0, m64, MODE_ZEROING);
      }
      vlds(rhs, ep, static_cast<uint32_t>(r) * 64, NORM);
      vsub(sum0, rhs, sum0, m64, MODE_ZEROING);
      vsts(sum0, dp, static_cast<uint32_t>(r) * 64, dist, m64);
    }
    mem_bar(VST_VLD);

    // 3. Unpack D1, D2, D3 (unscaled) AND D0b, D1b, D2b, D3b (scaled by beta[col]) into contiguous
    //    16x16 tiles, AND extract negated off-diagonal blocks -A10, -A32, -A_bot_top!
    uint32_t vcnt = valid;
    MaskReg m_val = CreatePredicate<float>(vcnt);
    vlds(bc, bp, 0, NORM);
    vsel(bc, bc, zero, m_val);
    // Keep beta[0..63] masked in lp[0, :] (row 0 of L is unused!) for fast 16-lane slice loads!
    vsts(bc, lp, 0, dist, m64);
    mem_bar(VST_VLD);

    RegTensor<float> b0, b1, b2, b3;
    vlds(b0, lp, 0, NORM);
    vlds(b1, lp, 16, NORM);
    vlds(b2, lp, 32, NORM);
    vlds(b3, lp, 48, NORM);
    for (uint16_t r = 0; r < 16; ++r) {
      const uint32_t r64 = static_cast<uint32_t>(r) * 64;
      const uint32_t r16 = static_cast<uint32_t>(r) * 16;
      // D0b
      vlds(x0, dp, r64 + 0, NORM);
      vmul(c0, x0, b0, m16, MODE_ZEROING);
      vsts(c0, d0b, r16, dist, m16);
      // D1 & D1b
      vlds(x0, dp, r64 + 16, NORM);
      vsts(x0, d1, r16, dist, m16);
      vmul(c0, x0, b1, m16, MODE_ZEROING);
      vsts(c0, d1b, r16, dist, m16);
      // D2 & D2b
      vlds(x0, dp, r64 + 32, NORM);
      vsts(x0, d2, r16, dist, m16);
      vmul(c0, x0, b2, m16, MODE_ZEROING);
      vsts(c0, d2b, r16, dist, m16);
      // D3 & D3b
      vlds(x0, dp, r64 + 48, NORM);
      vsts(x0, d3, r16, dist, m16);
      vmul(c0, x0, b3, m16, MODE_ZEROING);
      vsts(c0, d3b, r16, dist, m16);

      // -A10 (lp[16+r, 0..15]) and -A32 (lp[48+r, 32..47])
      vlds(lv, lp, static_cast<uint32_t>(16 + r) * 64 + 0, NORM);
      vmuls(lv, lv, -1.0f, m16, MODE_ZEROING);
      vsts(lv, na10, r16, dist, m16);

      vlds(lv, lp, static_cast<uint32_t>(48 + r) * 64 + 32, NORM);
      vmuls(lv, lv, -1.0f, m16, MODE_ZEROING);
      vsts(lv, na32, r16, dist, m16);
    }
    // -A_bot_top (lp[32..63, 0..31]) -> contiguous 32x32 tile
    for (uint16_t r = 0; r < 32; ++r) {
      vlds(lv, lp, static_cast<uint32_t>(32 + r) * 64 + 0, NORM);
      vmuls(lv, lv, -1.0f, m32, MODE_ZEROING);
      vsts(lv, nabt, static_cast<uint32_t>(r) * 32, dist, m32);
    }
    mem_bar(VST_VLD);
    // 4. Coalesce upper-right diagonal+zero bands in-place inside lp (mat_ub, now dead!)
    //    so RunPhaseBA5 issues ONLY 4 coalesced MTE3 stores instead of 8 fragmented 16x16 stores:
    //      [0..1024):     Band 0 = [d0b | 0 | 0 | 0] (16x64, stride 64)
    //      [1024..1792):  Band 1 = [d1b | 0 | 0]     (16x48, stride 48)
    //      [1792..2304):  Band 2 = [d2b | 0]         (16x32, stride 32)
    for (uint16_t r = 0; r < 16; ++r) {
      const uint32_t r16 = static_cast<uint32_t>(r) * 16;
      vlds(x0, d0b, r16, NORM);
      vsel(c0, x0, zero, m16);
      vsts(c0, lp, static_cast<uint32_t>(r) * 64, dist, m64);
      vlds(x0, d1b, r16, NORM);
      vsel(c0, x0, zero, m16);
      vsts(c0, lp, 1024 + static_cast<uint32_t>(r) * 48, dist, m48);
      vlds(x0, d2b, r16, NORM);
      vsel(c0, x0, zero, m16);
      vsts(c0, lp, 1792 + static_cast<uint32_t>(r) * 32, dist, m32);
    }
  }
}

// 2-row interleaved Mask(lower-triangular incl diag) * (16 / sqrt(128)) -> packed balanced FP16!
template <typename Mat64Fp16, typename Mat64F32>
__tf__ PTO_INTERNAL void MaskScaleAqk64x64Fp16Vf(
    typename Mat64Fp16::TileDType __out__ aqk_fp16_out,
    typename Mat64F32::TileDType __in__ aqk_in,
    uint16_t valid) {
  auto* dst = (__ubuf__ half*)__cce_get_tile_ptr(aqk_fp16_out);
  auto* mp = (__ubuf__ float*)__cce_get_tile_ptr(aqk_in);
  __VEC_SCOPE__ {
    RegTensor<float> zero, x0, x1;
    RegTensor<half> xh0, xh1;
    MaskReg m64 = PSetWithType<float>(PAT_ALL);
    vbr(zero, 0.0f);
    const uint16_t rPairs = static_cast<uint16_t>(valid >> 1);
    for (uint16_t p = 0; p < rPairs; ++p) {
      const uint16_t r0 = static_cast<uint16_t>(p * 2);
      const uint32_t o0 = static_cast<uint32_t>(r0) * 64;
      const uint32_t o1 = o0 + 64;
      uint32_t c0 = static_cast<uint32_t>(r0) + 1;
      uint32_t c1 = c0 + 1;
      MaskReg m0 = CreatePredicate<float>(c0);
      MaskReg m1 = CreatePredicate<float>(c1);
      vlds(x0, mp, o0, NORM);
      vlds(x1, mp, o1, NORM);
      vsel(x0, x0, zero, m0);
      vsel(x1, x1, zero, m1);
      vmuls(x0, x0, 1.4142135623730951f, m64, MODE_ZEROING);
      vmuls(x1, x1, 1.4142135623730951f, m64, MODE_ZEROING);
      vcvt(xh0, x0, m64, ROUND_R, RS_DISABLE, PART_EVEN);
      vcvt(xh1, x1, m64, ROUND_R, RS_DISABLE, PART_EVEN);
      vsts(xh0, dst, o0, PK_B32, m64);
      vsts(xh1, dst, o1, PK_B32, m64);
    }
    if (valid & 1) {
      const uint16_t r = static_cast<uint16_t>(valid - 1);
      const uint32_t off = static_cast<uint32_t>(r) * 64;
      uint32_t cnt = static_cast<uint32_t>(r) + 1;
      MaskReg m_ld = CreatePredicate<float>(cnt);
      vlds(x0, mp, off, NORM);
      vsel(x0, x0, zero, m_ld);
      vmuls(x0, x0, 1.4142135623730951f, m64, MODE_ZEROING);
      vcvt(xh0, x0, m64, ROUND_R, RS_DISABLE, PART_EVEN);
      vsts(xh0, dst, off, PK_B32, m64);
    }
  }
}

// Unpack 3 lower-triangular 32x32 tiles from fused 64x32 Cube1 outputs into 64x64 mat_ub.
template <typename Mat64, typename Blk32>
__tf__ PTO_INTERNAL void Unpack32x32To64x64Vf(
    typename Mat64::TileDType __out__ mat_out,
    typename Blk32::TileDType __in__ b00_in,
    typename Blk32::TileDType __in__ b10_in,
    typename Blk32::TileDType __in__ b11_in,
    uint16_t valid) {
  auto* mp  = (__ubuf__ float*)__cce_get_tile_ptr(mat_out);
  auto* p00 = (__ubuf__ float*)__cce_get_tile_ptr(b00_in);
  auto* p10 = (__ubuf__ float*)__cce_get_tile_ptr(b10_in);
  auto* p11 = (__ubuf__ float*)__cce_get_tile_ptr(b11_in);
  __VEC_SCOPE__ {
    RegTensor<float> x;
    uint32_t n32 = 32;
    MaskReg m32 = CreatePredicate<float>(n32);
    constexpr auto dist = std::integral_constant<::DistVST,
        static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();
    const uint16_t r_top = (valid < 32) ? valid : 32;
    for (uint16_t r = 0; r < r_top; ++r) {
      vlds(x, p00, static_cast<uint32_t>(r) * 32, NORM);
      vsts(x, mp, static_cast<uint32_t>(r) * 64, dist, m32);
    }
    if (valid > 32) {
      const uint16_t r_bot = static_cast<uint16_t>(valid - 32);
      for (uint16_t r = 0; r < r_bot; ++r) {
        vlds(x, p10, static_cast<uint32_t>(r) * 32, NORM);
        vsts(x, mp, static_cast<uint32_t>(32 + r) * 64, dist, m32);
        // 64-lane vlds on row 31 reads 128 B past b11_ub into PAIR_UB's
        // reserved tail padding; m32 masks out lanes [32..63] on vsts.
        vlds(x, p11, static_cast<uint32_t>(r) * 32, NORM);
        vsts(x, mp, static_cast<uint32_t>(32 + r) * 64 + 32, dist, m32);
      }
    }
    mem_bar(VST_VLD);
  }
}

// Phase B-Vec1:
//   - Owner AIV: 4-way 16x16 SIMD diag inverse -> writes diag/upper-zero A2 blocks to inv_out &
//     compact 12 KiB Schur inputs to slot_base -> signals fDiagReady!
//   - Peer AIV: masks/scales Aqk -> stores balanced FP16 to aqk_out -> signals fDiagReady!
AICORE PTO_INLINE void RunPhaseBA5(
    __gm__ float* slot_base, __gm__ float* beta, __gm__ float* inv_out,
    __gm__ half* aqk_out, int64_t tokens, int64_t start,
    int head, int valid, int vid, int64_t iter_idx,
    uint16_t fKktReady, uint16_t fKktFree, uint16_t fDiagReady, uint16_t fDiagFree,
    int32_t eye_ub_addr, int32_t mat_ub_addr,
    int32_t work_ub_addr, int32_t beta_ub_addr, int32_t pair_ub_addr,
    bool& phaseb_pending) {
  wait_intra_block(PIPE_MTE2, fKktReady);
  const bool do_inv = (vid == static_cast<int>(iter_idx & 1));
  VecT<float, 64, 64> mat_ub;
  VecT<float, 32, 32> b00_ub, b10_ub, b11_ub;
  TASSIGN(mat_ub, mat_ub_addr);
  TASSIGN(b00_ub, pair_ub_addr);
  TASSIGN(b10_ub, pair_ub_addr + 4096);
  TASSIGN(b11_ub, pair_ub_addr + 8192);
  const int64_t hm_off = (static_cast<int64_t>(head) * tokens + start) * 64;
  const int32_t quad_off = do_inv ? 1024 : 0;  // top 32x32 = Aqk, bottom 32x32 = Akk

  if (do_inv) {
    Tile<TileType::Vec, float, 1, 64, BLayout::RowMajor, 1, DYNAMIC, SLayout::NoneBox, 512> bt(valid);
    TASSIGN(bt, beta_ub_addr);
    GM<float> bg(beta + static_cast<int64_t>(head) * tokens + start,
                 GS(1, 1, 1, 1, valid), ST(64));
    TLOAD(bt, bg);
    GM<float> g00(slot_base + kOffWsPair0 + quad_off, GS(1, 1, 1, 32, 32), ST(32));
    TLOAD(b00_ub, g00);
    if (valid > 32) {
      GM<float> g10(slot_base + kOffWsPair1 + quad_off, GS(1, 1, 1, 32, 32), ST(32));
      GM<float> g11(slot_base + kOffWsPair2 + quad_off, GS(1, 1, 1, 32, 32), ST(32));
      TLOAD(b10_ub, g10);
      TLOAD(b11_ub, g11);
    }
    set_intra_block(PIPE_MTE2, fKktFree);
    SetWaitFlag<PIPE_MTE2, PIPE_V>(1);
    if (phaseb_pending) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
      phaseb_pending = false;
    }

    Unpack32x32To64x64Vf<decltype(mat_ub), decltype(b00_ub)>(
        mat_ub.data(), b00_ub.data(), b10_ub.data(), b11_ub.data(),
        static_cast<uint16_t>(valid));

    // Sub-allocate work_ub_addr (18 KiB total):
    //   +0:     dinv_pack (16x64, 4K)
    //   +4096:  d0b (1K), +5120: d1 (1K), +6144: d1b (1K), +7168: d2 (1K),
    //   +8192:  d2b (1K), +9216: d3 (1K), +10240: d3b (1K),
    //   +11264: negA10 (1K), +12288: negA32 (1K), +13312: negAbt (32x32, 4K)
    VecT<float, 16, 64> eye_ub, dinv_pack;
    VecT<float, 16, 16> d0b_u, d1_u, d1b_u, d2_u, d2b_u, d3_u, d3b_u, na10_u, na32_u;
    VecT<float, 32, 32> nabt_u;
    TASSIGN(eye_ub, eye_ub_addr);
    TASSIGN(dinv_pack, work_ub_addr + 0);
    TASSIGN(d0b_u,  work_ub_addr + 4096);
    TASSIGN(d1_u,   work_ub_addr + 5120);
    TASSIGN(d1b_u,  work_ub_addr + 6144);
    TASSIGN(d2_u,   work_ub_addr + 7168);
    TASSIGN(d2b_u,  work_ub_addr + 8192);
    TASSIGN(d3_u,   work_ub_addr + 9216);
    TASSIGN(d3b_u,  work_ub_addr + 10240);
    TASSIGN(na10_u, work_ub_addr + 11264);
    TASSIGN(na32_u, work_ub_addr + 12288);
    TASSIGN(nabt_u, work_ub_addr + 13312);

    BlockDiagInv16x4Vf<decltype(mat_ub), decltype(dinv_pack), decltype(d0b_u), decltype(nabt_u), decltype(bt)>(
        dinv_pack.data(), d0b_u.data(), d1_u.data(), d1b_u.data(),
        d2_u.data(), d2b_u.data(), d3_u.data(), d3b_u.data(),
        na10_u.data(), na32_u.data(), nabt_u.data(),
        mat_ub.data(), bt.data(), eye_ub.data(), static_cast<uint16_t>(valid));
    SetWaitFlag<PIPE_V, PIPE_MTE2>(1);
    SetWaitFlag<PIPE_V, PIPE_MTE3>(1);

    if (iter_idx >= 2) {
      wait_intra_block(PIPE_MTE3, fDiagFree);
    }

    // 1. Publish compact contiguous Schur blocks to slot_base for Cube2 (only if valid > 16!).
    if (valid > 16) {
      GM<float> g_d0b(slot_base + kOffD0b, GS(1, 1, 1, 16, 16), ST(16));
      GM<float> g_d1(slot_base + kOffD1, GS(1, 1, 1, 16, 16), ST(16));
      GM<float> g_d1b(slot_base + kOffD1b, GS(1, 1, 1, 16, 16), ST(16));
      GM<float> g_na10(slot_base + kOffNegA10, GS(1, 1, 1, 16, 16), ST(16));
      TSTORE(g_d0b, d0b_u);
      TSTORE(g_d1, d1_u);
      TSTORE(g_d1b, d1b_u);
      TSTORE(g_na10, na10_u);
    }
    if (valid > 32) {
      GM<float> g_d2(slot_base + kOffD2, GS(1, 1, 1, 16, 16), ST(16));
      GM<float> g_d2b(slot_base + kOffD2b, GS(1, 1, 1, 16, 16), ST(16));
      GM<float> g_d3(slot_base + kOffD3, GS(1, 1, 1, 16, 16), ST(16));
      GM<float> g_na32(slot_base + kOffNegA32, GS(1, 1, 1, 16, 16), ST(16));
      GM<float> g_nabt(slot_base + kOffNegAbt, GS(1, 1, 1, 32, 32), ST(32));
      TSTORE(g_d2, d2_u);
      TSTORE(g_d2b, d2b_u);
      TSTORE(g_d3, d3_u);
      TSTORE(g_na32, na32_u);
      TSTORE(g_nabt, nabt_u);
    }
    // Fire fDiagReady IMMEDIATELY so Cube2 starts Schur complement while AIV finishes inv_out!
    set_intra_block(PIPE_MTE3, fDiagReady);

    // 2. Write 4 coalesced diagonal & upper-zero row-bands directly to inv_out!
    const int r0 = (valid < 16) ? valid : 16;
    {
      VecT<float, 16, 64, DYNAMIC> s_b0(r0);
      TASSIGN(s_b0, mat_ub_addr);
      GM<float> g0(inv_out + hm_off, GS(1, 1, 1, r0, 64), ST(64));
      TSTORE(g0, s_b0);
    }
    if (valid > 16) {
      const int r1 = (valid < 32) ? (valid - 16) : 16;
      VecT<float, 16, 48, DYNAMIC> s_b1(r1);
      TASSIGN(s_b1, mat_ub_addr + 4096);
      GM<float> g1(inv_out + hm_off + 16 * 64 + 16, GS(1, 1, 1, r1, 48), ST(64));
      TSTORE(g1, s_b1);
    }
    if (valid > 32) {
      const int r2 = (valid < 48) ? (valid - 32) : 16;
      VecT<float, 16, 32, DYNAMIC> s_b2(r2);
      TASSIGN(s_b2, mat_ub_addr + 7168);
      GM<float> g2(inv_out + hm_off + 32 * 64 + 32, GS(1, 1, 1, r2, 32), ST(64));
      TSTORE(g2, s_b2);
    }
    if (valid > 48) {
      const int r3 = valid - 48;
      VecT<float, 16, 16, DYNAMIC> s_d3b(r3);
      TASSIGN(s_d3b, work_ub_addr + 10240);
      GM<float> g3(inv_out + hm_off + 48 * 64 + 48, GS(1, 1, 1, r3, 16), ST(64));
      TSTORE(g3, s_d3b);
    }
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    phaseb_pending = true;
  } else {
    GM<float> g00(slot_base + kOffWsPair0 + quad_off, GS(1, 1, 1, 32, 32), ST(32));
    TLOAD(b00_ub, g00);
    if (valid > 32) {
      GM<float> g10(slot_base + kOffWsPair1 + quad_off, GS(1, 1, 1, 32, 32), ST(32));
      GM<float> g11(slot_base + kOffWsPair2 + quad_off, GS(1, 1, 1, 32, 32), ST(32));
      TLOAD(b10_ub, g10);
      TLOAD(b11_ub, g11);
    }
    set_intra_block(PIPE_MTE2, fKktFree);
    if (iter_idx >= 2) {
      wait_intra_block(PIPE_MTE3, fDiagFree);
    }
    set_intra_block(PIPE_MTE3, fDiagReady);
    SetWaitFlag<PIPE_MTE2, PIPE_V>(1);
    if (phaseb_pending) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
      phaseb_pending = false;
    }

    Unpack32x32To64x64Vf<decltype(mat_ub), decltype(b00_ub)>(
        mat_ub.data(), b00_ub.data(), b10_ub.data(), b11_ub.data(),
        static_cast<uint16_t>(valid));

    VecT<half, 64, 64> aqk_fp16_ub;
    TASSIGN(aqk_fp16_ub, work_ub_addr);
    MaskScaleAqk64x64Fp16Vf<decltype(aqk_fp16_ub), decltype(mat_ub)>(
        aqk_fp16_ub.data(), mat_ub.data(), static_cast<uint16_t>(valid));
    SetWaitFlag<PIPE_V, PIPE_MTE2>(1);
    SetWaitFlag<PIPE_V, PIPE_MTE3>(1);

    VecT<half, 64, 64, DYNAMIC> store(valid);
    TASSIGN(store, work_ub_addr);
    GM<half> dst(aqk_out + hm_off, GS(1, 1, 1, valid, 64), ST(64));
    TSTORE(dst, store);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    phaseb_pending = true;
  }
}

#endif  // defined(__DAV_C310_VEC__)

AICORE PTO_INLINE void ResolveTask64(
    int64_t task, __gm__ int32_t* cu, int64_t batches, int64_t tokens, int heads,
    int64_t& start, int& valid, int& head) {
  constexpr int C = 64;
  head = static_cast<int>(task % heads);
  int64_t chunk = task / heads;
  int64_t bos = 0, len = 0;
  for (int64_t b = 0; b < batches; ++b) {
    bos = cu ? cu[b] : b * tokens;
    len = cu ? (cu[b + 1] - bos) : tokens;
    const int64_t count = (len + C - 1) / C;
    if (chunk < count) break;
    chunk -= count;
  }
  start = bos + chunk * C;
  const int64_t rem = len - chunk * C;
  valid = static_cast<int>(rem < C ? rem : C);
}

#if defined(__DAV_CUBE__)

template <int Rows, int Cols>
AICORE PTO_INLINE void LoadMatL1Strided(
    __gm__ float* src, int32_t l1_addr, int32_t stride) {
  H::TileMatL1<float, Rows, Cols> tile;
  TASSIGN(tile, l1_addr);
  GM<float> g(src, GS(1, 1, 1, Rows, Cols), ST(stride));
  TLOAD(tile, g);
}

// Phase B-Cube2: 100% on-chip L0C->L1 TMOV Schur complement on prev_slot
// (ZERO GM intermediate round-trips, ZERO gemm_v0 drains, early fDiagFree release!).
AICORE PTO_INLINE void RunSchurCube(
    __gm__ float* slot_base, __gm__ float* inv_out,
    int64_t tokens, int64_t start, int head, int valid,
    uint16_t fDiagReady, uint16_t fDiagFree,
    bool& l0_busy, bool& schur_fix_busy, bool& schur_l1_busy) {
  WaitBothVecOnA5<PIPE_MTE2>(fDiagReady);
  if (valid <= 16) {
    SignalBothVecOnA5<PIPE_MTE2>(fDiagFree);
    return;
  }
  if (schur_l1_busy) {
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    schur_l1_busy = false;
  }
  const int64_t hm_off = (static_cast<int64_t>(head) * tokens + start) * 64;

  // Disjoint L1 area [163840 .. 184320) for Schur inputs + on-chip TMOV intermediates:
  constexpr int32_t S_D0B     = 163840;  // 16x16 (1K)
  constexpr int32_t S_D1      = 164864;  // 16x16 (1K)
  constexpr int32_t S_D1B     = 165888;  // 16x16 (1K)
  constexpr int32_t S_NA10    = 166912;  // 16x16 (1K)
  constexpr int32_t S_D2      = 167936;  // 16x16 (1K)
  constexpr int32_t S_D2B     = 168960;  // 16x16 (1K)
  constexpr int32_t S_D3      = 169984;  // 16x16 (1K)
  constexpr int32_t S_NA32    = 171008;  // 16x16 (1K)
  constexpr int32_t S_NABT_T  = 172032;  // 16x32 (2K)
  constexpr int32_t S_NABT_B  = 174080;  // 16x32 (2K)
  constexpr int32_t S_T10     = 176128;  // 16x16 (1K, on-chip TMOV)
  constexpr int32_t S_T32     = 177152;  // 16x16 (1K, on-chip TMOV)
  constexpr int32_t S_TBT_TOP = 178176;  // 16x32 (2K, on-chip TMOV)
  constexpr int32_t S_B10B    = 180224;  // 16x16 (1K, on-chip TMOV)
  constexpr int32_t S_B32     = 181248;  // 16x16 (1K, on-chip TMOV)
  constexpr int32_t S_TBT_BOT = 182272;  // 16x32 (2K, on-chip TMOV)

  // Completely disjoint L0C slots [32768 .. 46080) (disjoint from Cube1 L0C [0..24576)!):
  constexpr int32_t C_T10     = 32768;   // 16x16 (1K)
  constexpr int32_t C_T32     = 33792;   // 16x16 (1K)
  constexpr int32_t C_TBT_TOP = 34816;   // 16x32 (2K)
  constexpr int32_t C_B10B    = 36864;   // 16x16 (1K)
  constexpr int32_t C_B32     = 37888;   // 16x16 (1K)
  constexpr int32_t C_B32B    = 38912;   // 16x16 (1K)
  constexpr int32_t C_TBT_BOT = 39936;   // 16x32 (2K)
  constexpr int32_t C_OFF_TL  = 41984;   // 16x16 (1K)
  constexpr int32_t C_OFF_TR  = 43008;   // 16x16 (1K)
  constexpr int32_t C_OFF_BL  = 44032;   // 16x16 (1K)
  constexpr int32_t C_OFF_BR  = 45056;   // 16x16 (1K)

  // Single burst MTE2 load of compact 12 KiB Schur inputs -> release fDiagFree IMMEDIATELY!
  LoadMatL1Strided<16, 16>(slot_base + kOffD0b, S_D0B, 16);
  LoadMatL1Strided<16, 16>(slot_base + kOffD1, S_D1, 16);
  LoadMatL1Strided<16, 16>(slot_base + kOffD1b, S_D1B, 16);
  LoadMatL1Strided<16, 16>(slot_base + kOffNegA10, S_NA10, 16);
  if (valid > 32) {
    LoadMatL1Strided<16, 16>(slot_base + kOffD2, S_D2, 16);
    LoadMatL1Strided<16, 16>(slot_base + kOffD2b, S_D2B, 16);
    LoadMatL1Strided<16, 16>(slot_base + kOffD3, S_D3, 16);
    LoadMatL1Strided<16, 16>(slot_base + kOffNegA32, S_NA32, 16);
    LoadMatL1Strided<16, 32>(slot_base + kOffNegAbt, S_NABT_T, 32);
    LoadMatL1Strided<16, 32>(slot_base + kOffNegAbt + 512, S_NABT_B, 32);
  }
  SignalBothVecOnA5<PIPE_MTE2>(fDiagFree);
  SetWaitFlag<PIPE_MTE2, PIPE_MTE1>(3);

  if (l0_busy) {
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    l0_busy = false;
  }
  if (schur_fix_busy) {
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    schur_fix_busy = false;
  }

  H::TileMatL1<float, 16, 16> s_d0b, s_d1, s_d1b, s_na10, s_d2, s_d2b, s_d3, s_na32;
  H::TileMatL1<float, 16, 16> s_t10, s_t32, s_b10b, s_b32;
  H::TileMatL1<float, 16, 32> s_nabt_t, s_nabt_b, s_tbt_top, s_tbt_bot;
  TASSIGN(s_d0b, S_D0B);     TASSIGN(s_d1, S_D1);       TASSIGN(s_d1b, S_D1B);
  TASSIGN(s_na10, S_NA10);   TASSIGN(s_d2, S_D2);       TASSIGN(s_d2b, S_D2B);
  TASSIGN(s_d3, S_D3);       TASSIGN(s_na32, S_NA32);
  TASSIGN(s_nabt_t, S_NABT_T); TASSIGN(s_nabt_b, S_NABT_B);
  TASSIGN(s_t10, S_T10);     TASSIGN(s_t32, S_T32);
  TASSIGN(s_b10b, S_B10B);   TASSIGN(s_b32, S_B32);
  TASSIGN(s_tbt_top, S_TBT_TOP); TASSIGN(s_tbt_bot, S_TBT_BOT);

  // ─── Wave 1: T10 = D1@NegA10, T32 = D3@NegA32, TbtTop = D2@NegAbtTop (all -> L1 via TMOV!) ───
  {
    H::TileMatL0A<float, 16, 16> a_d1, a_d3, a_d2;
    H::TileMatL0B<float, 16, 16> b_na10, b_na32;
    H::TileMatL0B<float, 16, 32> b_nabt_t;
    TileAcc<float, 16, 16> c_t10, c_t32;
    TileAcc<float, 16, 32> c_tbt_top;
    TASSIGN(a_d1, 0);        TASSIGN(a_d3, 1024);     TASSIGN(a_d2, 2048);
    TASSIGN(b_na10, 0);      TASSIGN(b_na32, 1024);   TASSIGN(b_nabt_t, 2048);
    TASSIGN(c_t10, C_T10);   TASSIGN(c_t32, C_T32);   TASSIGN(c_tbt_top, C_TBT_TOP);

    TEXTRACT(a_d1, s_d1, 0, 0);
    TEXTRACT(b_na10, s_na10, 0, 0);
    if (valid > 32) {
      TEXTRACT(a_d3, s_d3, 0, 0);
      TEXTRACT(b_na32, s_na32, 0, 0);
      TEXTRACT(a_d2, s_d2, 0, 0);
      TEXTRACT(b_nabt_t, s_nabt_t, 0, 0);
    }
    SetWaitFlag<PIPE_MTE1, PIPE_M>(3);
    TMATMUL(c_t10, a_d1, b_na10);
    if (valid > 32) {
      TMATMUL(c_t32, a_d3, b_na32);
      TMATMUL(c_tbt_top, a_d2, b_nabt_t);
    }
    SetWaitFlag<PIPE_M, PIPE_FIX>(3);
    TMOV(s_t10, c_t10);
    if (valid > 32) {
      TMOV(s_t32, c_t32);
      TMOV(s_tbt_top, c_tbt_top);
    }
    SetWaitFlag<PIPE_FIX, PIPE_MTE1>(3);
  }

  // ─── Wave 2: B10b = T10@D0b, B32 = T32@D2, B32b = T32@D2b (L0A [4K..6K), L0B [4K..7K)) ───
  {
    H::TileMatL0A<float, 16, 16> a_t10, a_t32;
    H::TileMatL0B<float, 16, 16> b_d0b, b_d2, b_d2b;
    TileAcc<float, 16, 16> c_b10b, c_b32, c_b32b;
    TASSIGN(a_t10, 4096);    TASSIGN(a_t32, 5120);
    TASSIGN(b_d0b, 4096);    TASSIGN(b_d2, 5120);     TASSIGN(b_d2b, 6144);
    TASSIGN(c_b10b, C_B10B); TASSIGN(c_b32, C_B32);   TASSIGN(c_b32b, C_B32B);

    TEXTRACT(a_t10, s_t10, 0, 0);
    TEXTRACT(b_d0b, s_d0b, 0, 0);
    if (valid > 32) {
      TEXTRACT(a_t32, s_t32, 0, 0);
      TEXTRACT(b_d2, s_d2, 0, 0);
      if (valid > 48) {
        TEXTRACT(b_d2b, s_d2b, 0, 0);
      }
    }
    SetWaitFlag<PIPE_MTE1, PIPE_M>(3);
    TMATMUL(c_b10b, a_t10, b_d0b);
    if (valid > 32) {
      TMATMUL(c_b32, a_t32, b_d2);
      if (valid > 48) {
        TMATMUL(c_b32b, a_t32, b_d2b);
      }
    }
    SetWaitFlag<PIPE_M, PIPE_FIX>(3);
    const int r1 = (valid < 32) ? (valid - 16) : 16;
    {
      H::DynAccTile<float, 16, 16> c_out(r1, 16);
      TASSIGN(c_out, C_B10B);
      GM<float> g_inv(inv_out + hm_off + 16 * 64 + 0, GS(1, 1, 1, r1, 16), ST(64));
      TSTORE(g_inv, c_out);
    }
    if (valid > 32) {
      TMOV(s_b10b, c_b10b);
      if (valid > 48) {
        TMOV(s_b32, c_b32);
        const int r3 = valid - 48;
        H::DynAccTile<float, 16, 16> c_out(r3, 16);
        TASSIGN(c_out, C_B32B);
        GM<float> g_inv(inv_out + hm_off + 48 * 64 + 32, GS(1, 1, 1, r3, 16), ST(64));
        TSTORE(g_inv, c_out);
      }
      SetWaitFlag<PIPE_FIX, PIPE_MTE1>(3);
    }
  }

  // ─── Wave 3 & Wave 4 (valid > 32): Off32b = Bot32 @ NegAbt @ Top32b, 100% on-chip! ───
  if (valid > 32) {
    H::TileMatL0A<float, 16, 16> a_b32, a_d3_w3, a_tbt_top_r;
    H::TileMatL0A<float, 16, 32> a_b32d3, a_tbt_top;
    H::TileMatL0B<float, 16, 32> b_nt, b_nb;
    H::TileMatL0B<float, 32, 32> b_nabt;
    H::TileMatL0B<float, 16, 16> b_d0b_w3, b_b10b_w3, b_d1b_w3;
    H::TileMatL0B<float, 32, 16> b_d0b_b10b;
    TileAcc<float, 16, 32> c_tbt_bot;
    TileAcc<float, 16, 16> c_off_tl, c_off_tr;

    TASSIGN(a_b32, 8192);       TASSIGN(a_d3_w3, 9216);      TASSIGN(a_b32d3, 8192);
    TASSIGN(a_tbt_top, 10240);  TASSIGN(a_tbt_top_r, 11264);  // cols 16..31 of a_tbt_top!
    TASSIGN(b_nt, 8192);        TASSIGN(b_nb, 10240);        TASSIGN(b_nabt, 8192);
    TASSIGN(b_d0b_w3, 12288);   TASSIGN(b_b10b_w3, 13312);   TASSIGN(b_d0b_b10b, 12288);
    TASSIGN(b_d1b_w3, 14336);
    TASSIGN(c_tbt_bot, C_TBT_BOT);
    TASSIGN(c_off_tl, C_OFF_TL); TASSIGN(c_off_tr, C_OFF_TR);

    TEXTRACT(a_tbt_top, s_tbt_top, 0, 0);
    TEXTRACT(b_d0b_w3, s_d0b, 0, 0);
    TEXTRACT(b_b10b_w3, s_b10b, 0, 0);
    TEXTRACT(b_d1b_w3, s_d1b, 0, 0);
    if (valid > 48) {
      TEXTRACT(a_b32, s_b32, 0, 0);
      TEXTRACT(a_d3_w3, s_d3, 0, 0);
      TEXTRACT(b_nt, s_nabt_t, 0, 0);
      TEXTRACT(b_nb, s_nabt_b, 0, 0);
    }
    SetWaitFlag<PIPE_MTE1, PIPE_M>(3);

    TMATMUL(c_off_tl, a_tbt_top, b_d0b_b10b);
    TMATMUL(c_off_tr, a_tbt_top_r, b_d1b_w3);
    if (valid > 48) {
      TMATMUL(c_tbt_bot, a_b32d3, b_nabt);
    }
    SetWaitFlag<PIPE_M, PIPE_FIX>(3);

    const int r2 = (valid < 48) ? (valid - 32) : 16;
    {
      H::DynAccTile<float, 16, 16> c_tl_out(r2, 16), c_tr_out(r2, 16);
      TASSIGN(c_tl_out, C_OFF_TL); TASSIGN(c_tr_out, C_OFF_TR);
      GM<float> g_tl(inv_out + hm_off + 32 * 64 + 0, GS(1, 1, 1, r2, 16), ST(64));
      GM<float> g_tr(inv_out + hm_off + 32 * 64 + 16, GS(1, 1, 1, r2, 16), ST(64));
      TSTORE(g_tl, c_tl_out);
      TSTORE(g_tr, c_tr_out);
    }
    if (valid > 48) {
      TMOV(s_tbt_bot, c_tbt_bot);
      SetWaitFlag<PIPE_FIX, PIPE_MTE1>(3);

      // Wave 4: reuses b_d0b_b10b @ 12288 & b_d1b_w3 @ 14336 STILL RESIDENT IN L0B!
      H::TileMatL0A<float, 16, 32> a_tbt_bot;
      H::TileMatL0A<float, 16, 16> a_tbt_bot_r;
      TileAcc<float, 16, 16> c_off_bl, c_off_br;
      TASSIGN(a_tbt_bot, 12288);
      TASSIGN(a_tbt_bot_r, 13312);  // cols 16..31 of a_tbt_bot!
      TASSIGN(c_off_bl, C_OFF_BL); TASSIGN(c_off_br, C_OFF_BR);

      TEXTRACT(a_tbt_bot, s_tbt_bot, 0, 0);
      SetWaitFlag<PIPE_MTE1, PIPE_M>(3);
      TMATMUL(c_off_bl, a_tbt_bot, b_d0b_b10b);
      TMATMUL(c_off_br, a_tbt_bot_r, b_d1b_w3);
      SetWaitFlag<PIPE_M, PIPE_FIX>(3);

      const int r3 = valid - 48;
      H::DynAccTile<float, 16, 16> c_bl_out(r3, 16), c_br_out(r3, 16);
      TASSIGN(c_bl_out, C_OFF_BL); TASSIGN(c_br_out, C_OFF_BR);
      GM<float> g_bl(inv_out + hm_off + 48 * 64 + 0, GS(1, 1, 1, r3, 16), ST(64));
      GM<float> g_br(inv_out + hm_off + 48 * 64 + 16, GS(1, 1, 1, r3, 16), ST(64));
      TSTORE(g_bl, c_bl_out);
      TSTORE(g_br, c_br_out);
    }
  }

  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
  l0_busy = true;
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
  schur_fix_busy = true;
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
  schur_l1_busy = true;
}

#endif  // defined(__DAV_CUBE__)

AICORE KDA_ARCH_INLINE void Run(
    __gm__ bfloat16_t* q, __gm__ bfloat16_t* k,
    __gm__ float* gates, __gm__ float* beta,
    __gm__ float* inv_out, __gm__ half* aqk_out,
    __gm__ float* scratch, __gm__ int32_t* cu,
    int64_t batches, int64_t tokens, int heads) {
  constexpr int C = 64, D = 128;
  const int core = get_block_idx();
  const int cores = get_block_num();

  int64_t chunks = 0;
  for (int64_t b = 0; b < batches; ++b) {
    const int64_t len = cu ? (cu[b + 1] - cu[b]) : tokens;
    chunks += (len + C - 1) / C;
  }
  const int64_t total_work = chunks * heads;
  auto* core_base = scratch + static_cast<int64_t>(core) * kCoreStride;

#if defined(__DAV_C310_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int vid = get_subblockid();

  // Disjoint Phase A + Phase B UB layout (163 KiB <= 256 KiB):
  constexpr int32_t G_UB    = 0;       // 32x128 FP32 (16K)
  constexpr int32_t Q_UB    = 16384;   // 32x128 BF16 (8K)
  constexpr int32_t K_UB    = 24576;   // 32x128 BF16 (8K)
  constexpr int32_t PIV_UB  = 32768;   //  1x128 FP32 (512B)
  constexpr int32_t OUT0_UB = 33280;   // 32x128 FP32 (16K)
  constexpr int32_t OUT1_UB = 49664;   // 32x128 FP32 (16K)
  constexpr int32_t OUT2_UB = 66048;   // 32x128 FP32 (16K)
  constexpr int32_t OUT3_UB = 82432;   // 32x128 FP32 (16K)
  constexpr int32_t OUT4_UB = 98816;   // 32x128 FP32 (16K) -> ends 115200
  constexpr int32_t EYE_UB  = 115200;  // 16x64  FP32 (4K)  -> 4x I_16 side-by-side
  constexpr int32_t MAT_UB  = 119296;  // 64x64  FP32 (16K)
  constexpr int32_t WORK_UB = 135680;  // 18K (diag unpack or 8K FP16 Aqk) -> ends 154112
  constexpr int32_t BETA_UB = 154112;  //  1x64  FP32 (256B -> pad 512B)
  constexpr int32_t PAIR_UB = 154624;  // 3 x 32x32 FP32 + 128B tail pad for 64-lane vlds on row 31 (12416B -> ends 167040 <= 262144)

  // Initialize 4x I_16 side-by-side in EYE_UB ONCE!
  VecT<float, 16, 64> eye_ub;
  TASSIGN(eye_ub, EYE_UB);
  TEXPANDS(eye_ub, 0.0f);
  SetWaitFlag<PIPE_V, PIPE_S>(0);
  for (int i = 0; i < 16; ++i) {
    eye_ub.data()[i * 64 + 0  + i] = 1.0f;
    eye_ub.data()[i * 64 + 16 + i] = 1.0f;
    eye_ub.data()[i * 64 + 32 + i] = 1.0f;
    eye_ub.data()[i * 64 + 48 + i] = 1.0f;
  }
  SetWaitFlag<PIPE_S, PIPE_V>(0);

  VecT<float, 32, D> g_ub, out0, out1, out2, out3, out4;
  VecT<bfloat16_t, 32, D> q_ub, k_ub;
  VecT<float, 1, D> piv_ub;
  TASSIGN(g_ub, G_UB);
  TASSIGN(q_ub, Q_UB);
  TASSIGN(k_ub, K_UB);
  TASSIGN(piv_ub, PIV_UB);
  TASSIGN(out0, OUT0_UB);
  TASSIGN(out1, OUT1_UB);
  TASSIGN(out2, OUT2_UB);
  TASSIGN(out3, OUT3_UB);
  TASSIGN(out4, OUT4_UB);

  bool has_prev = false;
  bool out_pending = false;
  bool in_pending = false;
  bool phaseb_pending = false;
  int prev_slot = 0, prev_head = 0, prev_valid = 0;
  int64_t prev_start = 0, prev_iter = 0;
  int64_t my_iters = 0;

  for (int64_t task = core; task < total_work; task += cores) {
    int64_t start = 0;
    int valid = 0, head = 0;
    ResolveTask64(task, cu, batches, tokens, heads, start, valid, head);
    const int slot = static_cast<int>(my_iters & 1);
    auto* slot_base = core_base + slot * kSlotStride;
    const uint16_t fInReady = slot ? 1 : 0;
    const uint16_t fInFree  = slot ? 3 : 2;
    const int64_t hbase = (static_cast<int64_t>(head) * tokens + start) * D;

    if (my_iters >= 2) {
      wait_intra_block(PIPE_MTE3, fInFree);
    }

    if (vid == 0) {
      const int local_n = (valid < 32) ? valid : 32;
      if (in_pending) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        in_pending = false;
      }
      {
        VecT<float, 32, D, DYNAMIC> g_ld(local_n);
        VecT<bfloat16_t, 32, D, DYNAMIC> q_ld(local_n), k_ld(local_n);
        TASSIGN(g_ld, G_UB);
        TASSIGN(q_ld, Q_UB);
        TASSIGN(k_ld, K_UB);
        GM<float> gg(gates + hbase, GS(1, 1, 1, local_n, D), ST(D));
        GM<bfloat16_t> qg(q + hbase, GS(1, 1, 1, local_n, D), ST(D));
        GM<bfloat16_t> kg(k + hbase, GS(1, 1, 1, local_n, D), ST(D));
        TLOAD(g_ld, gg);
        TLOAD(q_ld, qg);
        TLOAD(k_ld, kg);
        if (valid > 32) {
          GM<float> pg(gates + hbase + 32 * D, GS(1, 1, 1, 1, D), ST(D));
          TLOAD(piv_ub, pg);
        }
      }
      SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
      if (out_pending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        out_pending = false;
      }

      const uint16_t piv_row = (local_n > 16) ? 16 : 0;
      Scale32MidVf<decltype(out0), decltype(g_ub), decltype(q_ub)>(
          out0.data(), out1.data(), out2.data(),
          g_ub.data(), q_ub.data(), k_ub.data(),
          static_cast<uint16_t>(local_n), piv_row);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      {
        GM<float> dq(slot_base + kOffTopQ, GS(1, 1, 1, 32, D), ST(D));
        GM<float> dk(slot_base + kOffTopK, GS(1, 1, 1, 32, D), ST(D));
        GM<float> dkc(slot_base + kOffTopKc, GS(1, 1, 1, 32, D), ST(D));
        TSTORE(dq, out0);
        TSTORE(dk, out1);
        TSTORE(dkc, out2);
      }

      if (valid > 32) {
        ScaleRatio1Tile32Vf<decltype(out3), decltype(g_ub), decltype(piv_ub)>(
            out3.data(), out2.data(), g_ub.data(), piv_ub.data());
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        GM<float> akc(slot_base + kOffOAKc, GS(1, 1, 1, 32, D), ST(D));
        TSTORE(akc, out3);
      }
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
      out_pending = true;
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      in_pending = true;
    } else {
      const int local_n = (valid > 32) ? (valid - 32) : 0;
      if (local_n > 0) {
        if (in_pending) {
          wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
          in_pending = false;
        }
        {
          VecT<float, 32, D, DYNAMIC> g_ld(local_n);
          VecT<bfloat16_t, 32, D, DYNAMIC> q_ld(local_n), k_ld(local_n);
          TASSIGN(g_ld, G_UB);
          TASSIGN(q_ld, Q_UB);
          TASSIGN(k_ld, K_UB);
          GM<float> gg(gates + hbase + 32 * D, GS(1, 1, 1, local_n, D), ST(D));
          GM<bfloat16_t> qg(q + hbase + 32 * D, GS(1, 1, 1, local_n, D), ST(D));
          GM<bfloat16_t> kg(k + hbase + 32 * D, GS(1, 1, 1, local_n, D), ST(D));
          TLOAD(g_ld, gg);
          TLOAD(q_ld, qg);
          TLOAD(k_ld, kg);
        }
        SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
        if (out_pending) {
          wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
          out_pending = false;
        }

        const uint16_t piv_row = (local_n > 16) ? 16 : 0;
        Scale32MidVf<decltype(out0), decltype(g_ub), decltype(q_ub)>(
            out0.data(), out1.data(), out2.data(),
            g_ub.data(), q_ub.data(), k_ub.data(),
            static_cast<uint16_t>(local_n), piv_row);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        {
          GM<float> dq(slot_base + kOffBotQ, GS(1, 1, 1, 32, D), ST(D));
          GM<float> dk(slot_base + kOffBotK, GS(1, 1, 1, 32, D), ST(D));
          GM<float> dkc(slot_base + kOffBotKc, GS(1, 1, 1, 32, D), ST(D));
          TSTORE(dq, out0);
          TSTORE(dk, out1);
          TSTORE(dkc, out2);
        }

        if (local_n > 16) {
          ScaleRatio2Tile32Vf<decltype(out3), decltype(g_ub)>(
              out3.data(), out4.data(), out0.data(), out1.data(),
              g_ub.data(), static_cast<uint16_t>(local_n));
          set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
          wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
          GM<float> aq(slot_base + kOffOAQ, GS(1, 1, 1, 32, D), ST(D));
          GM<float> ak(slot_base + kOffOAK, GS(1, 1, 1, 32, D), ST(D));
          TSTORE(aq, out3);
          TSTORE(ak, out4);
        }
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        out_pending = true;
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        in_pending = true;
      }
    }
    set_intra_block(PIPE_MTE3, fInReady);

    if (has_prev) {
      RunPhaseBA5(core_base + prev_slot * kSlotStride, beta, inv_out, aqk_out,
                  tokens, prev_start, prev_head, prev_valid, vid, prev_iter,
                  prev_slot ? 5 : 4, prev_slot ? 7 : 6,
                  prev_slot ? 9 : 8, prev_slot ? 11 : 10,
                  EYE_UB, MAT_UB, WORK_UB, BETA_UB, PAIR_UB, phaseb_pending);
    }
    has_prev = true;
    prev_slot = slot;
    prev_start = start;
    prev_head = head;
    prev_valid = valid;
    prev_iter = my_iters;
    ++my_iters;
  }

  if (has_prev) {
    RunPhaseBA5(core_base + prev_slot * kSlotStride, beta, inv_out, aqk_out,
                tokens, prev_start, prev_head, prev_valid, vid, prev_iter,
                prev_slot ? 5 : 4, prev_slot ? 7 : 6,
                prev_slot ? 9 : 8, prev_slot ? 11 : 10,
                EYE_UB, MAT_UB, WORK_UB, BETA_UB, PAIR_UB, phaseb_pending);
  }
  if (out_pending) {
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
  }
  if (in_pending) {
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  }
  if (phaseb_pending) {
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
  }
  if (my_iters >= 1) {
    const int s0 = static_cast<int>((my_iters - 1) & 1);
    wait_intra_block(PIPE_MTE3, s0 ? 3 : 2);    // fInFree
    wait_intra_block(PIPE_MTE3, s0 ? 11 : 10);  // fDiagFree
  }
  if (my_iters >= 2) {
    const int s1 = static_cast<int>((my_iters - 2) & 1);
    wait_intra_block(PIPE_MTE3, s1 ? 3 : 2);    // fInFree
    wait_intra_block(PIPE_MTE3, s1 ? 11 : 10);  // fDiagFree
  }
  pipe_barrier(PIPE_ALL);
#endif  // defined(__DAV_C310_VEC__)

#if defined(__DAV_CUBE__)
  // Compact L1 layout for 3 fused 64x32x128 [Q; K] @ Kc^T pairs (144 KiB; Schur uses [163840..184320)):
  constexpr int32_t L1_TOPQK = 0;       // 64x128 (32K) = [TopQ; TopK]
  constexpr int32_t L1_TOPKC = 32768;   // 32x128 (16K)
  constexpr int32_t L1_OAKC  = 49152;   // 32x128 (16K)
  constexpr int32_t L1_BOTQK = 65536;   // 64x128 (32K) = [BotQ; BotK]
  constexpr int32_t L1_BOTKC = 98304;   // 32x128 (16K)
  constexpr int32_t L1_OAQK  = 114688;  // 64x128 (32K) = [OAQ; OAK]

  H::TileMatL1<float, 64, D> topqk_l1, botqk_l1, oaqk_l1;
  H::TileMatL1<float, 32, D> topkc_l1, oakc_l1, botkc_l1;
  TASSIGN(topqk_l1, L1_TOPQK);
  TASSIGN(topkc_l1, L1_TOPKC);
  TASSIGN(oakc_l1,  L1_OAKC);
  TASSIGN(botqk_l1, L1_BOTQK);
  TASSIGN(botkc_l1, L1_BOTKC);
  TASSIGN(oaqk_l1,  L1_OAQK);

  // Double-buffered L0A (2x32K = 64K) + triple-buffered disjoint L0B (3x16K = 48K) + 3x disjoint L0C (24K)!
  H::TileMatL0A<float, 64, D> l0a_0, l0a_1;
  H::TileMatL0B<float, D, 32> l0b_0, l0b_1, l0b_2;
  TileAcc<float, 64, 32> acc0, acc1, acc2;
  TASSIGN(l0a_0, 0);      TASSIGN(l0a_1, 32768);
  TASSIGN(l0b_0, 0);      TASSIGN(l0b_1, 16384);   TASSIGN(l0b_2, 32768);
  TASSIGN(acc0, 0);       TASSIGN(acc1, 8192);     TASSIGN(acc2, 16384);

  pipe_barrier(PIPE_ALL);
  topkc_l1.SetMadTF32Mode(pto::RoundMode::CAST_RINT);

  bool has_prev = false;
  bool l0_busy = false;
  bool cube1_l1_busy = false;
  bool cube1_fix_busy = false;
  bool schur_fix_busy = false;
  bool schur_l1_busy = false;
  int prev_slot = 0, prev_head = 0, prev_valid = 0;
  int64_t prev_start = 0;
  int64_t my_iters = 0;

  for (int64_t task = core; task < total_work; task += cores) {
    int64_t start = 0;
    int valid = 0, head = 0;
    ResolveTask64(task, cu, batches, tokens, heads, start, valid, head);
    const int slot = static_cast<int>(my_iters & 1);
    auto* slot_base = core_base + slot * kSlotStride;
    const uint16_t fInReady  = slot ? 1 : 0;
    const uint16_t fInFree   = slot ? 3 : 2;
    const uint16_t fKktReady = slot ? 5 : 4;
    const uint16_t fKktFree  = slot ? 7 : 6;

    if (cube1_l1_busy) {
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      cube1_l1_busy = false;
    }
    WaitBothVecOnA5<PIPE_MTE2>(fInReady);
    // Load pair 0 first & signal EVENT_ID0 early so MTE1 overlaps behind pairs 1 & 2 MTE2!
    LoadMatL1Strided<64, D>(slot_base + kOffTopQ, L1_TOPQK, D);
    LoadMatL1Strided<32, D>(slot_base + kOffTopKc, L1_TOPKC, D);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    if (valid > 32) {
      LoadMatL1Strided<32, D>(slot_base + kOffOAKc, L1_OAKC, D);
      LoadMatL1Strided<64, D>(slot_base + kOffBotQ, L1_BOTQK, D);
      LoadMatL1Strided<32, D>(slot_base + kOffBotKc, L1_BOTKC, D);
      if (valid > 48) {
        LoadMatL1Strided<64, D>(slot_base + kOffOAQ, L1_OAQK, D);
      }
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    }
    SignalBothVecOnA5<PIPE_MTE2>(fInFree);

    if (my_iters >= 2) {
      WaitBothVecOnA5<PIPE_FIX>(fKktFree);
    }
    if (l0_busy) {
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
      l0_busy = false;
    }
    if (cube1_fix_busy) {
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
      cube1_fix_busy = false;
    }

    // ─── Pair 0: [TopQ; TopK] @ TopKc^T -> acc0 (64x32), pipelined with Pairs 1 & 2! ───
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    TEXTRACT(l0a_0, topqk_l1, 0, 0);
    {
      H::TileMatL1ZN<float, D, 32> kc_t;
      TRESHAPE(kc_t, topkc_l1);
      TEXTRACT(l0b_0, kc_t, 0, 0);
    }
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    TMATMUL(acc0, l0a_0, l0b_0);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

    if (valid > 32) {
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);  // l0a_0 free after acc0!

      // Overlap Pair 1 TEXTRACT (into l0a_1, l0b_1) behind acc0 TMATMUL!
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
      if (valid > 48) {
        TEXTRACT(l0a_1, oaqk_l1, 0, 0);
      } else {
        TEXTRACT(l0a_1, botqk_l1, 0, 0);
      }
      {
        H::TileMatL1ZN<float, D, 32> kc_t;
        TRESHAPE(kc_t, oakc_l1);
        TEXTRACT(l0b_1, kc_t, 0, 0);
      }
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

      // Pair 2 TEXTRACT (into l0a_0, l0b_2) once acc0 finishes reading l0a_0!
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      TEXTRACT(l0a_0, botqk_l1, 0, 0);
      {
        H::TileMatL1ZN<float, D, 32> kc_t;
        TRESHAPE(kc_t, botkc_l1);
        TEXTRACT(l0b_2, kc_t, 0, 0);
      }
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      cube1_l1_busy = true;

      // Issue Pair 0 TSTORE + back-to-back Pair 1 & Pair 2 TMATMULs + TSTOREs!
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      {
        GM<float> dst0(slot_base + kOffWsPair0, GS(1, 1, 1, 64, 32), ST(32));
        TSTORE(dst0, acc0);
      }
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
      TMATMUL(acc1, l0a_1, l0b_1);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
      TMATMUL(acc2, l0a_0, l0b_2);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
      l0_busy = true;

      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
      {
        GM<float> dst1(slot_base + kOffWsPair1, GS(1, 1, 1, 64, 32), ST(32));
        TSTORE(dst1, acc1);
      }
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
      {
        GM<float> dst2(slot_base + kOffWsPair2, GS(1, 1, 1, 64, 32), ST(32));
        TSTORE(dst2, acc2);
      }
    } else {
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      cube1_l1_busy = true;
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
      l0_busy = true;
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      {
        GM<float> dst0(slot_base + kOffWsPair0, GS(1, 1, 1, 64, 32), ST(32));
        TSTORE(dst0, acc0);
      }
    }
    SignalBothVecOnA5<PIPE_FIX>(fKktReady);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    cube1_fix_busy = true;

    // Overlapped Phase B-Cube2: 100% on-chip L0C->L1 Schur complement for prev_slot!
    if (has_prev) {
      RunSchurCube(core_base + prev_slot * kSlotStride, inv_out,
                   tokens, prev_start, prev_head, prev_valid,
                   prev_slot ? 9 : 8, prev_slot ? 11 : 10,
                   l0_busy, schur_fix_busy, schur_l1_busy);
    }
    has_prev = true;
    prev_slot = slot;
    prev_start = start;
    prev_head = head;
    prev_valid = valid;
    ++my_iters;
  }

  if (has_prev) {
    RunSchurCube(core_base + prev_slot * kSlotStride, inv_out,
                 tokens, prev_start, prev_head, prev_valid,
                 prev_slot ? 9 : 8, prev_slot ? 11 : 10,
                 l0_busy, schur_fix_busy, schur_l1_busy);
  }
  if (l0_busy)        { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4); }
  if (cube1_l1_busy)  { wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0); }
  if (cube1_fix_busy) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0); }
  if (schur_fix_busy) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3); }
  if (schur_l1_busy)  { wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3); }
  if (my_iters >= 1) {
    const int s0 = static_cast<int>((my_iters - 1) & 1);
    WaitBothVecOnA5<PIPE_MTE2>(s0 ? 7 : 6);  // fKktFree
  }
  if (my_iters >= 2) {
    const int s1 = static_cast<int>((my_iters - 2) & 1);
    WaitBothVecOnA5<PIPE_MTE2>(s1 ? 7 : 6);  // fKktFree
  }
  pipe_barrier(PIPE_ALL);
  topkc_l1.ResetMadMode();
#endif  // defined(__DAV_CUBE__)
}

#endif  // __CCE_AICORE__ == 310
}  // namespace mega_kda_prefill_kkt_inv_a5
