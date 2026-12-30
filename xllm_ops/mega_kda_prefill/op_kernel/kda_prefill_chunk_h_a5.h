/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once
#include <pto/pto-inst.hpp>
#include <type_traits>
#include "kda_kernel_utils.h"

namespace mega_kda_prefill_chunk_h_kda {
// ============================================================================
// A5 V9 (Cut 6) 100% Native FP16 Cube C=64 Fused ChunkH + ChunkO Recurrence:
//   1. V-sharding (VParts in {1, 2, 4, 8}) saturates all 32 AIC / 64 AIV cores.
//   2. Native 144 TFLOPS FP16 Cube throughout (ZERO SetMadTF32Mode drains!):
//        - WS = W_16_fp16 @ S_16inv_fp16 (1-pass FP16, reuses s_fp16_ub)
//        - KV = K_hi^T @ V_hi + K_hi^T @ V_lo + K_lo^T @ V_hi (3-slice FP16)
//        - O  = [Q_eff | Aqk] @ [S; V_hi] fused in Gap B (0 S/V GM round-trip!)
//   3. Zero-initial-state fast path on ci == 0 when initial_state == nullptr:
//        skips S_0=0 pack/store, W_0 load, WS_0 GEMM, Decay_0, and Q_eff_0@0!
//   4. Shortened recurrence critical path:
//        - Removes synchronous SetWaitFlag<PIPE_MTE1, PIPE_MTE2>(2) before KV.
//        - Reorders Q_eff/Aqk DMA behind V_hi/V_lo so V_hi/V_lo jump to front
//          of PIPE_MTE2 and fire KV GEMM ASAP while Q_eff/Aqk hide under KV.
//        - 2-way interleaved SubUWsSplitFp16Vf, DecayStateVf, PackStateFp16Vf,
//          and AddKvPackFp16Vf hide multi-cycle vector latencies on AIV.
// ============================================================================

using namespace pto;
using namespace mega_kda_prefill_utils;

#ifdef __CCE_AICORE__

template <typename T, int Rows, int Cols, int RowValid = Rows,
          int ColValid = Cols>
using TileMatL1 = pto::Tile<pto::TileType::Mat, T, Rows, Cols,
                            pto::BLayout::ColMajor, RowValid, ColValid,
                            pto::SLayout::RowMajor, 512, pto::PadValue::Zero>;

template <typename T, int Rows, int Cols, int RowValid = Rows,
          int ColValid = Cols>
using TileMatL1ZN = pto::Tile<pto::TileType::Mat, T, Rows, Cols,
                              pto::BLayout::RowMajor, RowValid, ColValid,
                              pto::SLayout::ColMajor, 512, pto::PadValue::Zero>;

template <typename T, int Rows, int Cols, int RowValid = Rows,
          int ColValid = Cols>
using TileMatL0A =
    pto::Tile<pto::TileType::Left, T, Rows, Cols,
              mega_kda_prefill_utils::GetOuterLayout(/*is_left=*/true), RowValid,
              ColValid, pto::SLayout::RowMajor, 512, pto::PadValue::Zero>;

template <typename T, int Rows, int Cols, int RowValid = Rows,
          int ColValid = Cols>
using TileMatL0B =
    pto::Tile<pto::TileType::Right, T, Rows, Cols,
              mega_kda_prefill_utils::GetOuterLayout(/*is_left=*/false), RowValid,
              ColValid, pto::SLayout::ColMajor, 512, pto::PadValue::Zero>;

template <typename T, int Rows, int Cols, int RowValid = Rows,
          int ColValid = Cols, pto::PadValue PadVal = pto::PadValue::Null>
using TileUbDataND =
    pto::Tile<pto::TileType::Vec, T, Rows, Cols, pto::BLayout::RowMajor,
              RowValid, ColValid, pto::SLayout::NoneBox, 512, PadVal>;

template <typename T, int Rows, int Cols, int RowValid = Rows,
          int ColValid = Cols>
using TileUbDataDN =
    pto::Tile<pto::TileType::Vec, T, Rows, Cols, pto::BLayout::ColMajor,
              RowValid, ColValid, pto::SLayout::NoneBox, 512>;

using GmShape2D = pto::Shape<1, 1, 1, pto::DYNAMIC, pto::DYNAMIC>;
using GmStride2D = pto::Stride<1, 1, 1, pto::DYNAMIC, 1>;

template <typename T>
using GmTensor2D = pto::GlobalTensor<T, GmShape2D, GmStride2D>;

template <typename T, int32_t Rows, int32_t Cols>
using DynMatL1 = pto::Tile<pto::TileType::Mat, T, Rows, Cols,
                           pto::BLayout::ColMajor, pto::DYNAMIC, pto::DYNAMIC,
                           pto::SLayout::RowMajor, 512, pto::PadValue::Zero>;

template <typename T, int32_t Rows, int32_t Cols,
          pto::PadValue PadVal = pto::PadValue::Null>
using DynVecTile =
    pto::Tile<pto::TileType::Vec, T, Rows, Cols, pto::BLayout::RowMajor,
              pto::DYNAMIC, pto::DYNAMIC, pto::SLayout::NoneBox, 512, PadVal>;

template <typename T, int32_t Rows, int32_t Cols>
using DynAccTile = pto::TileAcc<T, Rows, Cols, pto::DYNAMIC, pto::DYNAMIC>;

template <typename T1, typename T2, uint32_t M, uint32_t N, uint32_t K,
          uint32_t validM = M, uint32_t validN = N, uint32_t validK = K,
          uint32_t K_tail, bool transpose_A = false, bool transpose_B = false>
AICORE PTO_INLINE void gemm_v0(
    std::conditional_t<transpose_A, TileMatL1<T1, K, M, validK, validM>,
                       TileMatL1<T1, M, K, validM, validK>> &A,
    std::conditional_t<transpose_B, TileMatL1<T1, N, K, validN, validK>,
                       TileMatL1<T1, K, N, validK, validN>> &B,
    pto::TileAcc<T2, M, N, validM, validN> &C, bool clear) {
  constexpr uint32_t kL0Size = 128;
  const uint32_t kL0split = (K + kL0Size - 1) / kL0Size;

  auto war_event_id = (event_t)(((int)EVENT_ID0 + 1) % 8);
  set_flag(PIPE_MTE2, PIPE_MTE1, war_event_id);
  wait_flag(PIPE_MTE2, PIPE_MTE1, war_event_id);

  for (uint32_t kL0Idx = 0; kL0Idx < kL0split; ++kL0Idx) {
    const bool initflag = clear && (kL0Idx == 0);
    const bool is_tail_block = (kL0Idx == kL0split - 1);

    if (is_tail_block) {
      TileMatL0A<T1, M, K_tail, M, K_tail> l0a;
      TileMatL0B<T1, K_tail, N, K_tail, N> l0b;
      pto::TASSIGN(l0a, 0x0);
      pto::TASSIGN(l0b, 0x0);

      set_flag(PIPE_M, PIPE_MTE1, war_event_id);
      wait_flag(PIPE_M, PIPE_MTE1, war_event_id);

      if constexpr (!transpose_A) {
        pto::TEXTRACT(l0a, A, 0, kL0Idx * kL0Size);
      } else {
        TileMatL1ZN<T1, M, K, validM, validK> A_t;
        pto::TRESHAPE(A_t, A);
        pto::TEXTRACT(l0a, A_t, 0, kL0Idx * kL0Size);
      }

      if constexpr (!transpose_B) {
        pto::TEXTRACT(l0b, B, kL0Idx * kL0Size, 0);
      } else {
        TileMatL1ZN<T1, K, N, validK, validN> B_t;
        pto::TRESHAPE(B_t, B);
        pto::TEXTRACT(l0b, B_t, kL0Idx * kL0Size, 0);
      }

      set_flag(PIPE_MTE1, PIPE_M, war_event_id);
      wait_flag(PIPE_MTE1, PIPE_M, war_event_id);

      if (initflag) {
        pto::TMATMUL(C, l0a, l0b);
      } else {
        pto::TMATMUL_ACC(C, C, l0a, l0b);
      }
    } else {
      TileMatL0A<T1, M, kL0Size, M, kL0Size> l0a;
      TileMatL0B<T1, kL0Size, N, kL0Size, N> l0b;
      pto::TASSIGN(l0a, 0x0);
      pto::TASSIGN(l0b, 0x0);

      set_flag(PIPE_M, PIPE_MTE1, war_event_id);
      wait_flag(PIPE_M, PIPE_MTE1, war_event_id);

      set_flag(PIPE_FIX, PIPE_M, war_event_id);
      wait_flag(PIPE_FIX, PIPE_M, war_event_id);

      if constexpr (!transpose_A) {
        pto::TEXTRACT(l0a, A, 0, kL0Idx * kL0Size);
      } else {
        TileMatL1ZN<T1, M, K, validM, validK> A_t;
        pto::TRESHAPE(A_t, A);
        pto::TEXTRACT(l0a, A_t, 0, kL0Idx * kL0Size);
      }

      if constexpr (!transpose_B) {
        pto::TEXTRACT(l0b, B, kL0Idx * kL0Size, 0);
      } else {
        TileMatL1ZN<T1, K, N, validK, validN> B_t;
        pto::TRESHAPE(B_t, B);
        pto::TEXTRACT(l0b, B_t, kL0Idx * kL0Size, 0);
      }

      set_flag(PIPE_MTE1, PIPE_M, war_event_id);
      wait_flag(PIPE_MTE1, PIPE_M, war_event_id);

      if (initflag) {
        pto::TMATMUL(C, l0a, l0b);
      } else {
        pto::TMATMUL_ACC(C, C, l0a, l0b);
      }

      set_flag(PIPE_MTE1, PIPE_MTE2, war_event_id);
      wait_flag(PIPE_MTE1, PIPE_MTE2, war_event_id);
    }
  }

  set_flag(PIPE_MTE1, PIPE_MTE2, war_event_id);
  wait_flag(PIPE_MTE1, PIPE_MTE2, war_event_id);

  set_flag(PIPE_M, PIPE_FIX, war_event_id);
  wait_flag(PIPE_M, PIPE_FIX, war_event_id);
}

#endif  // __CCE_AICORE__

#if defined(__DAV_C310_VEC__)

// 2-way interleaved v_scaled = (HasWs ? (u_in - ws_in) : u_in) * 0.0625f ->
// balanced 2-slice FP16 (v_hi + v_lo), zero-padding rows [valid_rows, HalfC).
template <int VShard, int HalfC, bool HasWs, typename Fp16TileT, typename TileT>
__tf__ PTO_INTERNAL void SubUWsSplitFp16Vf(
    typename Fp16TileT::TileDType __out__ v_hi_out,
    typename Fp16TileT::TileDType __out__ v_lo_out,
    typename TileT::TileDType __in__ u_in,
    typename TileT::TileDType __in__ ws_in,
    uint16_t valid_rows) {
  auto* vhdst = (__ubuf__ half*)__cce_get_tile_ptr(v_hi_out);
  auto* vldst = (__ubuf__ half*)__cce_get_tile_ptr(v_lo_out);
  auto* up = (__ubuf__ float*)__cce_get_tile_ptr(u_in);
  auto* wp = (__ubuf__ float*)__cce_get_tile_ptr(ws_in);
  __VEC_SCOPE__ {
    RegTensor<float> u0, u1, w0, w1, z, vs0, vs1, vf0, vf1, vr0, vr1;
    RegTensor<half> vh0, vh1, vl0, vl1, zh;
    MaskReg mask = PSetWithType<float>(PAT_ALL);
    MaskReg bfMask = PSetWithType<half>(PAT_ALL);
    vbr(z, 0.0f);
    vcvt(zh, z, mask, ROUND_R, RS_DISABLE, PART_EVEN);

#define A5_CH_SPLIT_PAIR(O0, O1) \
    do { \
      vlds(u0, up, (O0), NORM); \
      vlds(u1, up, (O1), NORM); \
      if constexpr (HasWs) { \
        vlds(w0, wp, (O0), NORM); \
        vlds(w1, wp, (O1), NORM); \
        vsub(u0, u0, w0, mask, MODE_ZEROING); \
        vsub(u1, u1, w1, mask, MODE_ZEROING); \
      } \
      vmuls(vs0, u0, 0.0625f, mask, MODE_ZEROING); \
      vmuls(vs1, u1, 0.0625f, mask, MODE_ZEROING); \
      vcvt(vh0, vs0, mask, ROUND_R, RS_DISABLE, PART_EVEN); \
      vcvt(vh1, vs1, mask, ROUND_R, RS_DISABLE, PART_EVEN); \
      vsts(vh0, vhdst, (O0), PK_B32, mask); \
      vsts(vh1, vhdst, (O1), PK_B32, mask); \
      vcvt(vf0, vh0, bfMask, PART_EVEN); \
      vcvt(vf1, vh1, bfMask, PART_EVEN); \
      vsub(vr0, vs0, vf0, mask, MODE_ZEROING); \
      vsub(vr1, vs1, vf1, mask, MODE_ZEROING); \
      vcvt(vl0, vr0, mask, ROUND_R, RS_DISABLE, PART_EVEN); \
      vcvt(vl1, vr1, mask, ROUND_R, RS_DISABLE, PART_EVEN); \
      vsts(vl0, vldst, (O0), PK_B32, mask); \
      vsts(vl1, vldst, (O1), PK_B32, mask); \
    } while (0)

#define A5_CH_SPLIT_ONE(OFF) \
    do { \
      vlds(u0, up, (OFF), NORM); \
      if constexpr (HasWs) { \
        vlds(w0, wp, (OFF), NORM); \
        vsub(u0, u0, w0, mask, MODE_ZEROING); \
      } \
      vmuls(vs0, u0, 0.0625f, mask, MODE_ZEROING); \
      vcvt(vh0, vs0, mask, ROUND_R, RS_DISABLE, PART_EVEN); \
      vsts(vh0, vhdst, (OFF), PK_B32, mask); \
      vcvt(vf0, vh0, bfMask, PART_EVEN); \
      vsub(vr0, vs0, vf0, mask, MODE_ZEROING); \
      vcvt(vl0, vr0, mask, ROUND_R, RS_DISABLE, PART_EVEN); \
      vsts(vl0, vldst, (OFF), PK_B32, mask); \
    } while (0)

    if constexpr (VShard == 16) {
      constexpr uint16_t kTotalQuads = static_cast<uint16_t>(HalfC / 4);
      const uint16_t vquads = static_cast<uint16_t>(valid_rows / 4);
      const uint16_t vrem = static_cast<uint16_t>(valid_rows & 3);
      const uint16_t qPairs = static_cast<uint16_t>(vquads >> 1);
      for (uint16_t p = 0; p < qPairs; ++p) {
        const uint32_t o0 = static_cast<uint32_t>(p * 2) * 64;
        A5_CH_SPLIT_PAIR(o0, o0 + 64);
      }
      if (vquads & 1) {
        A5_CH_SPLIT_ONE(static_cast<uint32_t>(vquads - 1) * 64);
      }
      uint16_t next_q = vquads;
      if (vrem > 0) {
        const uint32_t off = static_cast<uint32_t>(vquads) * 64;
        uint32_t cnt = static_cast<uint32_t>(vrem) * 16;
        MaskReg mq = CreatePredicate<float>(cnt);
        vlds(u0, up, off, NORM);
        if constexpr (HasWs) {
          vlds(w0, wp, off, NORM);
          vsub(u0, u0, w0, mq, MODE_ZEROING);
        }
        vsel(u0, u0, z, mq);
        vmuls(vs0, u0, 0.0625f, mask, MODE_ZEROING);
        vcvt(vh0, vs0, mask, ROUND_R, RS_DISABLE, PART_EVEN);
        vsts(vh0, vhdst, off, PK_B32, mask);
        vcvt(vf0, vh0, bfMask, PART_EVEN);
        vsub(vr0, vs0, vf0, mask, MODE_ZEROING);
        vcvt(vl0, vr0, mask, ROUND_R, RS_DISABLE, PART_EVEN);
        vsts(vl0, vldst, off, PK_B32, mask);
        next_q = static_cast<uint16_t>(vquads + 1);
      }
      for (uint16_t q = next_q; q < kTotalQuads; ++q) {
        const uint32_t off = static_cast<uint32_t>(q) * 64;
        vsts(zh, vhdst, off, PK_B32, mask);
        vsts(zh, vldst, off, PK_B32, mask);
      }
    } else if constexpr (VShard == 32) {
      constexpr uint16_t kTotalPairs = static_cast<uint16_t>(HalfC / 2);
      uint32_t c32 = 32;
      MaskReg m32 = CreatePredicate<float>(c32);
      const uint16_t vpairs = static_cast<uint16_t>(valid_rows / 2);
      const uint16_t dpairs = static_cast<uint16_t>(vpairs >> 1);
      for (uint16_t p = 0; p < dpairs; ++p) {
        const uint32_t o0 = static_cast<uint32_t>(p * 2) * 64;
        A5_CH_SPLIT_PAIR(o0, o0 + 64);
      }
      if (vpairs & 1) {
        A5_CH_SPLIT_ONE(static_cast<uint32_t>(vpairs - 1) * 64);
      }
      uint16_t next_pair = vpairs;
      if (valid_rows & 1) {
        const uint32_t off = static_cast<uint32_t>(vpairs) * 64;
        vlds(u0, up, off, NORM);
        if constexpr (HasWs) {
          vlds(w0, wp, off, NORM);
          vsub(u0, u0, w0, m32, MODE_ZEROING);
        }
        vsel(u0, u0, z, m32);
        vmuls(vs0, u0, 0.0625f, mask, MODE_ZEROING);
        vcvt(vh0, vs0, mask, ROUND_R, RS_DISABLE, PART_EVEN);
        vsts(vh0, vhdst, off, PK_B32, mask);
        vcvt(vf0, vh0, bfMask, PART_EVEN);
        vsub(vr0, vs0, vf0, mask, MODE_ZEROING);
        vcvt(vl0, vr0, mask, ROUND_R, RS_DISABLE, PART_EVEN);
        vsts(vl0, vldst, off, PK_B32, mask);
        next_pair = static_cast<uint16_t>(vpairs + 1);
      }
      for (uint16_t p = next_pair; p < kTotalPairs; ++p) {
        const uint32_t off = static_cast<uint32_t>(p) * 64;
        vsts(zh, vhdst, off, PK_B32, mask);
        vsts(zh, vldst, off, PK_B32, mask);
      }
    } else {
      constexpr uint16_t kColsPerRow = static_cast<uint16_t>(VShard / 64);
      const uint16_t vblks = static_cast<uint16_t>(valid_rows * kColsPerRow);
      const uint16_t bPairs = static_cast<uint16_t>(vblks >> 1);
      for (uint16_t p = 0; p < bPairs; ++p) {
        const uint32_t o0 = static_cast<uint32_t>(p * 2) * 64;
        A5_CH_SPLIT_PAIR(o0, o0 + 64);
      }
      if (vblks & 1) {
        A5_CH_SPLIT_ONE(static_cast<uint32_t>(vblks - 1) * 64);
      }
      const uint16_t pblks = static_cast<uint16_t>((HalfC - valid_rows) * kColsPerRow);
      const uint32_t pbase = static_cast<uint32_t>(valid_rows) * VShard;
      for (uint16_t b = 0; b < pblks; ++b) {
        const uint32_t off = pbase + static_cast<uint32_t>(b) * 64;
        vsts(zh, vhdst, off, PK_B32, mask);
        vsts(zh, vldst, off, PK_B32, mask);
      }
    }
#undef A5_CH_SPLIT_PAIR
#undef A5_CH_SPLIT_ONE
  }
}

template <int VShard, typename StateTile, typename GtTile>
__tf__ PTO_INTERNAL void DecayStateVf(
    typename StateTile::TileDType __out__ s_out,
    typename GtTile::TileDType __out__ exp_gt_out,
    typename StateTile::TileDType __in__ s_in,
    typename GtTile::TileDType __in__ gtotal_in,
    uint16_t k_row_offset) {
  auto* dst = (__ubuf__ float*)__cce_get_tile_ptr(s_out);
  auto* egt = (__ubuf__ float*)__cce_get_tile_ptr(exp_gt_out);
  auto* src = (__ubuf__ float*)__cce_get_tile_ptr(s_in);
  auto* gt = (__ubuf__ float*)__cce_get_tile_ptr(gtotal_in);
  __VEC_SCOPE__ {
    RegTensor<float> g0, g1, g2, g3, g01, g23, ga, gb, sv0, sv1;
    MaskReg mask = PSetWithType<float>(PAT_ALL);
    constexpr auto dist = std::integral_constant<::DistVST,
        static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();
    vlds(g0, gt, k_row_offset, NORM);
    vexp(g0, g0, mask, MODE_ZEROING);
    vsts(g0, egt, 0, dist, mask);
    mem_bar(VST_VLD);
    if constexpr (VShard == 16) {
      uint32_t c16 = 16, c32 = 32, c48 = 48;
      MaskReg m16 = CreatePredicate<float>(c16);
      MaskReg m32 = CreatePredicate<float>(c32);
      MaskReg m48 = CreatePredicate<float>(c48);
      for (uint16_t p = 0; p < 8; ++p) {
        const uint16_t qA = static_cast<uint16_t>(p * 2);
        const uint16_t qB = static_cast<uint16_t>(qA + 1);
        const uint32_t oA = static_cast<uint32_t>(qA) * 64;
        const uint32_t oB = oA + 64;
        vlds(sv0, src, oA, NORM);
        vlds(sv1, src, oB, NORM);
        vlds(g0, egt, qA * 4 + 0, BRC_B32);
        vlds(g1, egt, qA * 4 + 1, BRC_B32);
        vlds(g2, egt, qA * 4 + 2, BRC_B32);
        vlds(g3, egt, qA * 4 + 3, BRC_B32);
        vsel(g01, g0, g1, m16);
        vsel(g23, g2, g3, m48);
        vsel(ga, g01, g23, m32);
        vlds(g0, egt, qB * 4 + 0, BRC_B32);
        vlds(g1, egt, qB * 4 + 1, BRC_B32);
        vlds(g2, egt, qB * 4 + 2, BRC_B32);
        vlds(g3, egt, qB * 4 + 3, BRC_B32);
        vsel(g01, g0, g1, m16);
        vsel(g23, g2, g3, m48);
        vsel(gb, g01, g23, m32);
        vmul(sv0, sv0, ga, mask, MODE_ZEROING);
        vmul(sv1, sv1, gb, mask, MODE_ZEROING);
        vsts(sv0, dst, oA, dist, mask);
        vsts(sv1, dst, oB, dist, mask);
      }
    } else if constexpr (VShard == 32) {
      uint32_t c32 = 32;
      MaskReg m32 = CreatePredicate<float>(c32);
      for (uint16_t d = 0; d < 16; ++d) {
        const uint16_t pA = static_cast<uint16_t>(d * 2);
        const uint16_t pB = static_cast<uint16_t>(pA + 1);
        const uint32_t oA = static_cast<uint32_t>(pA) * 64;
        const uint32_t oB = oA + 64;
        vlds(sv0, src, oA, NORM);
        vlds(sv1, src, oB, NORM);
        vlds(g0, egt, pA * 2 + 0, BRC_B32);
        vlds(g1, egt, pA * 2 + 1, BRC_B32);
        vlds(g2, egt, pB * 2 + 0, BRC_B32);
        vlds(g3, egt, pB * 2 + 1, BRC_B32);
        vsel(ga, g0, g1, m32);
        vsel(gb, g2, g3, m32);
        vmul(sv0, sv0, ga, mask, MODE_ZEROING);
        vmul(sv1, sv1, gb, mask, MODE_ZEROING);
        vsts(sv0, dst, oA, dist, mask);
        vsts(sv1, dst, oB, dist, mask);
      }
    } else if constexpr (VShard == 64) {
      for (uint16_t p = 0; p < 32; ++p) {
        const uint16_t rA = static_cast<uint16_t>(p * 2);
        const uint32_t oA = static_cast<uint32_t>(rA) * 64;
        const uint32_t oB = oA + 64;
        vlds(ga, egt, rA, BRC_B32);
        vlds(gb, egt, rA + 1, BRC_B32);
        vlds(sv0, src, oA, NORM);
        vlds(sv1, src, oB, NORM);
        vmul(sv0, sv0, ga, mask, MODE_ZEROING);
        vmul(sv1, sv1, gb, mask, MODE_ZEROING);
        vsts(sv0, dst, oA, dist, mask);
        vsts(sv1, dst, oB, dist, mask);
      }
    } else {
      for (uint16_t r = 0; r < 64; ++r) {
        const uint32_t off = static_cast<uint32_t>(r) * 128;
        vlds(ga, egt, r, BRC_B32);
        vlds(sv0, src, off, NORM);
        vlds(sv1, src, off + 64, NORM);
        vmul(sv0, sv0, ga, mask, MODE_ZEROING);
        vmul(sv1, sv1, ga, mask, MODE_ZEROING);
        vsts(sv0, dst, off, dist, mask);
        vsts(sv1, dst, off + 64, dist, mask);
      }
    }
  }
}

template <int VShard, typename Fp16StateTile, typename StateTile>
__tf__ PTO_INTERNAL void PackStateFp16Vf(
    typename Fp16StateTile::TileDType __out__ s_fp16_out,
    typename StateTile::TileDType __in__ s_in) {
  auto* shdst = (__ubuf__ half*)__cce_get_tile_ptr(s_fp16_out);
  auto* sp = (__ubuf__ float*)__cce_get_tile_ptr(s_in);
  __VEC_SCOPE__ {
    RegTensor<float> s0, s1;
    RegTensor<half> sh0, sh1;
    MaskReg mask = PSetWithType<float>(PAT_ALL);
    constexpr uint16_t kPairs = static_cast<uint16_t>((64 * VShard) / 128);
    for (uint16_t p = 0; p < kPairs; ++p) {
      const uint32_t o0 = static_cast<uint32_t>(p * 2) * 64;
      vlds(s0, sp, o0, NORM);
      vlds(s1, sp, o0 + 64, NORM);
      vmuls(s0, s0, 0.0625f, mask, MODE_ZEROING);
      vmuls(s1, s1, 0.0625f, mask, MODE_ZEROING);
      vcvt(sh0, s0, mask, ROUND_R, RS_DISABLE, PART_EVEN);
      vcvt(sh1, s1, mask, ROUND_R, RS_DISABLE, PART_EVEN);
      vsts(sh0, shdst, o0, PK_B32, mask);
      vsts(sh1, shdst, o0 + 64, PK_B32, mask);
    }
  }
}

// 2-way interleaved S_out = (AccumulateS ? (s_in + kv_in) : kv_in) + optional FP16 pack!
template <int VShard, bool AccumulateS, bool PackFp16, typename StateTile, typename Fp16StateTile>
__tf__ PTO_INTERNAL void AddKvPackFp16Vf(
    typename StateTile::TileDType __out__ s_out,
    typename Fp16StateTile::TileDType __out__ s_fp16_out,
    typename StateTile::TileDType __in__ s_in,
    typename StateTile::TileDType __in__ kv_in) {
  auto* dst = (__ubuf__ float*)__cce_get_tile_ptr(s_out);
  auto* shdst = (__ubuf__ half*)__cce_get_tile_ptr(s_fp16_out);
  auto* sp = (__ubuf__ float*)__cce_get_tile_ptr(s_in);
  auto* kp = (__ubuf__ float*)__cce_get_tile_ptr(kv_in);
  __VEC_SCOPE__ {
    RegTensor<float> s0, s1, k0, k1;
    RegTensor<half> sh0, sh1;
    MaskReg mask = PSetWithType<float>(PAT_ALL);
    constexpr auto dist = std::integral_constant<::DistVST,
        static_cast<::DistVST>(GetDistVst<float, pto::DistVST::DIST_NORM>())>();
    constexpr uint16_t kPairs = static_cast<uint16_t>((64 * VShard) / 128);
    for (uint16_t p = 0; p < kPairs; ++p) {
      const uint32_t o0 = static_cast<uint32_t>(p * 2) * 64;
      vlds(k0, kp, o0, NORM);
      vlds(k1, kp, o0 + 64, NORM);
      if constexpr (AccumulateS) {
        vlds(s0, sp, o0, NORM);
        vlds(s1, sp, o0 + 64, NORM);
        vadd(s0, s0, k0, mask, MODE_ZEROING);
        vadd(s1, s1, k1, mask, MODE_ZEROING);
      } else {
        s0 = k0;
        s1 = k1;
      }
      vsts(s0, dst, o0, dist, mask);
      vsts(s1, dst, o0 + 64, dist, mask);
      if constexpr (PackFp16) {
        vmuls(s0, s0, 0.0625f, mask, MODE_ZEROING);
        vmuls(s1, s1, 0.0625f, mask, MODE_ZEROING);
        vcvt(sh0, s0, mask, ROUND_R, RS_DISABLE, PART_EVEN);
        vcvt(sh1, s1, mask, ROUND_R, RS_DISABLE, PART_EVEN);
        vsts(sh0, shdst, o0, PK_B32, mask);
        vsts(sh1, shdst, o0 + 64, PK_B32, mask);
      }
    }
  }
}

#endif  // defined(__DAV_C310_VEC__)

template <int32_t HiddenSize, int32_t ChunkSize, int32_t VParts = 1>
AICORE KDA_ARCH_INLINE void chunk_h_kda_kernel(
    __gm__ half* K_rest_handle, __gm__ half* W_handle, __gm__ float* U_handle,
    __gm__ float* G_handle, __gm__ half* Q_eff_handle, __gm__ half* Aqk_handle,
    __gm__ bfloat16_t* O_handle,
    __gm__ float* workspace_handle, __gm__ int32_t* cu_seqlens,
    int64_t batch_size, int64_t seq_len, int64_t total_tokens,
    int32_t num_heads, uint64_t ffts_addr,
    __gm__ float* initial_state = nullptr,
    __gm__ float* final_state = nullptr,
    __gm__ int32_t* ssm_read = nullptr) {
  constexpr int32_t K_DIM = HiddenSize;
  constexpr int32_t V_DIM = HiddenSize;
  constexpr int32_t V_SHARD = V_DIM / VParts;
  constexpr int32_t C = ChunkSize;
  constexpr int32_t HalfC = C / 2;
  constexpr int32_t HalfK = K_DIM / 2;
  constexpr int32_t KV = K_DIM * V_DIM;
  constexpr int32_t KV_SHARD = K_DIM * V_SHARD;
  constexpr int32_t CV_SHARD = C * V_SHARD;

  const int32_t H = num_heads;
  const int32_t BSND_STRIDE = H * V_DIM;
  const int64_t krest_plane_elems = static_cast<int64_t>(H) * total_tokens * K_DIM;

  // Per-core float offsets inside workspace_handle (<= 4*KV <= 7*KV):
  constexpr int32_t WS_S   = 0;                             // KV_SHARD halfs (KV_SHARD/2 floats)
  constexpr int32_t WS_WS  = KV_SHARD;                      // CV_SHARD floats
  constexpr int32_t WS_VHI = WS_WS + CV_SHARD;              // CV_SHARD halfs (CV_SHARD/2 floats)
  constexpr int32_t WS_VLO = WS_VHI + (CV_SHARD / 2);       // CV_SHARD halfs (CV_SHARD/2 floats)
  constexpr int32_t WS_KV  = WS_VHI + CV_SHARD;             // KV_SHARD floats
  constexpr int32_t WS_PER_CORE = 7 * KV;

  auto cid = get_block_idx();
  auto block_num = get_block_num();
  auto vid = get_subblockid();

  int64_t num_seqs = batch_size;
  int64_t total_work = num_seqs * static_cast<int64_t>(H) * VParts;

#if defined(__DAV_CUBE__)
  // Compact 100% FP16 L1 layout for Fused ChunkH + ChunkO (max 152 KiB <= 512 KiB):
  constexpr int32_t L1_S    = 0;                       // 128 x V_SHARD half (<= 32K)
  constexpr int32_t L1_W0   = KV_SHARD * 2;            // 64 x 128 half (16K)
  constexpr int32_t L1_W1   = L1_W0 + C * K_DIM * 2;   // 64 x 128 half (16K)
  constexpr int32_t L1_KH   = L1_W1 + C * K_DIM * 2;   // 64 x 128 half (16K)
  constexpr int32_t L1_KL   = L1_KH + C * K_DIM * 2;   // 64 x 128 half (16K)
  constexpr int32_t L1_VH   = L1_KL + C * K_DIM * 2;   // 64 x V_SHARD half (<= 16K)
  constexpr int32_t L1_VL   = L1_VH + CV_SHARD * 2;    // 64 x V_SHARD half (<= 16K)
  constexpr int32_t L1_QEFF = L1_VL + CV_SHARD * 2;    // 64 x 128 half (16K)
  constexpr int32_t L1_AQK  = L1_QEFF + C * K_DIM * 2; // 64 x 64  half (8K)

  TileMatL1<half, K_DIM, V_SHARD> s_l1;
  TASSIGN(s_l1, L1_S);
  TileMatL1<half, C, K_DIM> w_l1_0, w_l1_1, k_hi_l1, k_lo_l1, qeff_l1;
  TASSIGN(w_l1_0, L1_W0);
  TASSIGN(w_l1_1, L1_W1);
  TASSIGN(k_hi_l1, L1_KH);
  TASSIGN(k_lo_l1, L1_KL);
  TASSIGN(qeff_l1, L1_QEFF);
  TileMatL1<half, C, C> aqk_l1;
  TASSIGN(aqk_l1, L1_AQK);
  TileMatL1<half, C, V_SHARD> v_hi_l1, v_lo_l1;
  TASSIGN(v_hi_l1, L1_VH);
  TASSIGN(v_lo_l1, L1_VL);

  TileAcc<float, C, V_SHARD> ws_l0;  // Reused as o_l0 in fused ChunkO (Step 5)!
  TASSIGN(ws_l0, 0);
  TileAcc<float, K_DIM, V_SHARD> kv_l0;
  TASSIGN(kv_l0, CV_SHARD * 4);

  for (int64_t wi = 0; wi < (total_work + block_num - 1) / block_num; ++wi) {
    int64_t pid = wi * block_num + cid;
    if (pid >= total_work) break;

    int64_t vp = pid % VParts;
    int64_t v_col_off = vp * V_SHARD;
    int64_t head = (pid / VParts) % H;
    int64_t seq_idx = pid / (static_cast<int64_t>(H) * VParts);

    int64_t bos, slen;
    if (cu_seqlens != nullptr) {
      bos = static_cast<int64_t>(cu_seqlens[seq_idx]);
      slen = static_cast<int64_t>(cu_seqlens[seq_idx + 1]) - bos;
    } else {
      bos = seq_idx * seq_len;
      slen = seq_len;
    }
    int64_t num_chunks = (slen + C - 1) / C;
    if (num_chunks == 0) continue;
    int64_t ws_base = static_cast<int64_t>(cid) * WS_PER_CORE;
    const int64_t head_tok_base = static_cast<int64_t>(head) * total_tokens;
    __gm__ half* ws_s_ptr   = reinterpret_cast<__gm__ half*>(workspace_handle + ws_base + WS_S);
    __gm__ half* ws_vhi_ptr = reinterpret_cast<__gm__ half*>(workspace_handle + ws_base + WS_VHI);
    __gm__ half* ws_vlo_ptr = reinterpret_cast<__gm__ half*>(workspace_handle + ws_base + WS_VLO);

    const bool has_init = (initial_state != nullptr) &&
                          (ssm_read == nullptr || ssm_read[seq_idx] >= 0);
    // Prologue: only preload W(0) if has_init! (When !has_init, S_0 == 0 so WS_0 == 0
    // is skipped and W(1) is loaded in Step 4 of ci == 0 into L1_W1.)
    if (has_init) {
      int64_t valid0 = slen < C ? slen : C;
      int64_t w_off = (head_tok_base + bos) * K_DIM;
      GmTensor2D<half> w_global(W_handle + w_off, GmShape2D(valid0, K_DIM), GmStride2D(K_DIM));
      DynMatL1<half, C, K_DIM> w_load(valid0, K_DIM);
      TASSIGN(w_load, L1_W0);
      TLOAD(w_load, w_global);
      if (valid0 != C) {
        pipe_barrier(PIPE_MTE2);
        TFILLPAD(w_load, w_load);
      }
    }

    bool ws_l1_pending  = false;
    bool ws_m_pending   = false;
    bool ws_fix_pending = false;
    bool k_l1_pending   = false;
    bool kv_fix_pending = false;
    bool o_l1_pending   = false;
    bool o_m_pending    = false;
    bool o_fix_pending  = false;

    for (int32_t ci = 0; ci < static_cast<int32_t>(num_chunks); ++ci) {
      int64_t chunk_start = bos + static_cast<int64_t>(ci) * C;
      int64_t valid = slen - static_cast<int64_t>(ci) * C;
      if (valid > C) valid = C;
      const int wslot = ci & 1;
      const bool zero_state = (ci == 0 && !has_init);

      if (o_l1_pending) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);  // s_l1, qeff_l1, aqk_l1, v_hi_l1, v_lo_l1 free
        o_l1_pending = false;
      }

      if (!zero_state) {
        // 1. Wait Vec: FP16 S_16inv ready in WS_S (flag 3), load into s_l1.
        WaitBothVecOnA5<PIPE_MTE2>(3);
        {
          GmTensor2D<half> s_global(ws_s_ptr, GmShape2D(K_DIM, V_SHARD), GmStride2D(V_SHARD));
          TLOAD(s_l1, s_global);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

        // 2. Native FP16 Cube WS = W_16 @ S_16inv (144 TFLOPS, 0 set_ctrl!).
        {
          TileMatL0A<half, C, K_DIM> l0a_w;
          TileMatL0B<half, K_DIM, V_SHARD> l0b_s;
          TASSIGN(l0a_w, 0);
          TASSIGN(l0b_s, 0);
          if (o_m_pending) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);  // L0A/L0B free from prev Step 5 O TMATMUL
            o_m_pending = false;
          }
          wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
          if (wslot == 0) {
            TEXTRACT(l0a_w, w_l1_0, 0, 0);
          } else {
            TEXTRACT(l0a_w, w_l1_1, 0, 0);
          }
          TEXTRACT(l0b_s, s_l1, 0, 0);
          set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
          ws_l1_pending = true;
          set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
          if (o_fix_pending) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);  // ws_l0/o_l0 @ 0 free from prev Step 5 TSTORE
            o_fix_pending = false;
          }
          wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
          TMATMUL(ws_l0, l0a_w, l0b_s);
          set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
          set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
          ws_m_pending = true;
        }
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        {
          GmTensor2D<float> ws_global(workspace_handle + ws_base + WS_WS,
                                      GmShape2D(C, V_SHARD), GmStride2D(V_SHARD));
          TSTORE(ws_global, ws_l0);
        }
        SignalBothVecOnA5<PIPE_FIX>(0);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);  // ws_l0 @ 0 free for Step 5 fused ChunkO!
        ws_fix_pending = true;
      }

      // 3. Gap A: Load K_hi/K_lo(ci) & pre-extract [K_hi^T | K_hi^T | K_lo^T] into L0A!
      //    For V_SHARD <= 32 (VParts >= 4), KV GEMM is short so keep Q_eff/Aqk loads in Gap A
      //    (overlapped with Vec SubUWsSplitFp16Vf). For V_SHARD >= 64 (VParts <= 2), KV GEMM is
      //    large so defer Q_eff/Aqk behind V_hi/V_lo to shorten the recurrence critical path!
      constexpr bool kDeferChunkOLoads = (V_SHARD >= 64);
      if (ws_l1_pending) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        ws_l1_pending = false;
      }
      if (k_l1_pending) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        k_l1_pending = false;
      }
      {
        int64_t kr_off = (head_tok_base + chunk_start) * K_DIM;
        GmTensor2D<half> kh_gm(K_rest_handle + kr_off, GmShape2D(valid, K_DIM), GmStride2D(K_DIM));
        DynMatL1<half, C, K_DIM> kh_ld(valid, K_DIM);
        TASSIGN(kh_ld, L1_KH);
        TLOAD(kh_ld, kh_gm);

        GmTensor2D<half> kl_gm(K_rest_handle + krest_plane_elems + kr_off,
                               GmShape2D(valid, K_DIM), GmStride2D(K_DIM));
        DynMatL1<half, C, K_DIM> kl_ld(valid, K_DIM);
        TASSIGN(kl_ld, L1_KL);
        TLOAD(kl_ld, kl_gm);

        if (valid != C) {
          pipe_barrier(PIPE_MTE2);
          TFILLPAD(kh_ld, kh_ld);
          TFILLPAD(kl_ld, kl_ld);
        }
      }
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

      if constexpr (!kDeferChunkOLoads) {
        if (!zero_state) {
          int64_t q_off = (head_tok_base + chunk_start) * K_DIM;
          GmTensor2D<half> q_gm(Q_eff_handle + q_off, GmShape2D(valid, K_DIM), GmStride2D(K_DIM));
          DynMatL1<half, C, K_DIM> q_ld(valid, K_DIM);
          TASSIGN(q_ld, L1_QEFF);
          TLOAD(q_ld, q_gm);
          if (valid != C) {
            pipe_barrier(PIPE_MTE2);
            TFILLPAD(q_ld, q_ld);
          }
        }
        {
          int64_t qk_off = (head_tok_base + chunk_start) * C;
          GmTensor2D<half> qk_gm(Aqk_handle + qk_off, GmShape2D(valid, C), GmStride2D(C));
          DynMatL1<half, C, C> qk_ld(valid, C);
          TASSIGN(qk_ld, L1_AQK);
          TLOAD(qk_ld, qk_gm);
          if (valid != C) {
            pipe_barrier(PIPE_MTE2);
            TFILLPAD(qk_ld, qk_ld);
          }
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
      }

      TileMatL0A<half, K_DIM, C> l0a_kh0, l0a_kh1, l0a_kl;
      TileMatL0A<half, K_DIM, C * 3> l0a_k3;
      TASSIGN(l0a_kh0, 0);
      TASSIGN(l0a_kh1, 16384);
      TASSIGN(l0a_kl, 32768);
      TASSIGN(l0a_k3, 0);
      {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        if (ws_m_pending) {
          wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
          ws_m_pending = false;
        }
        TileMatL1ZN<half, K_DIM, C> kh_t, kl_t;
        TRESHAPE(kh_t, k_hi_l1);
        TRESHAPE(kl_t, k_lo_l1);
        TEXTRACT(l0a_kh0, kh_t, 0, 0);
        TEXTRACT(l0a_kh1, kh_t, 0, 0);
        TEXTRACT(l0a_kl, kl_t, 0, 0);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        k_l1_pending = true;
      }

      // 4. Wait Vec: balanced FP16 V_hi & V_lo ready (flag 1), load V_hi/V_lo FIRST,
      //    then overlap deferred Q_eff/Aqk (V_SHARD>=64) and W(ci+1) loads behind KV TMATMUL!
      WaitBothVecOnA5<PIPE_MTE2>(1);
      {
        constexpr int32_t L0B_V_BYTES = CV_SHARD * 2;
        TileMatL0B<half, C, V_SHARD> l0b_vh0, l0b_vl, l0b_vh1;
        TileMatL0B<half, C * 3, V_SHARD> l0b_v3;
        TASSIGN(l0b_vh0, 0);
        TASSIGN(l0b_vl, L0B_V_BYTES);
        TASSIGN(l0b_vh1, 2 * L0B_V_BYTES);
        TASSIGN(l0b_v3, 0);

        GmTensor2D<half> vh_gm(ws_vhi_ptr, GmShape2D(C, V_SHARD), GmStride2D(V_SHARD));
        GmTensor2D<half> vl_gm(ws_vlo_ptr, GmShape2D(C, V_SHARD), GmStride2D(V_SHARD));
        TLOAD(v_hi_l1, vh_gm);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        TLOAD(v_lo_l1, vl_gm);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

        if constexpr (kDeferChunkOLoads) {
          if (!zero_state) {
            int64_t q_off = (head_tok_base + chunk_start) * K_DIM;
            GmTensor2D<half> q_gm(Q_eff_handle + q_off, GmShape2D(valid, K_DIM), GmStride2D(K_DIM));
            DynMatL1<half, C, K_DIM> q_ld(valid, K_DIM);
            TASSIGN(q_ld, L1_QEFF);
            TLOAD(q_ld, q_gm);
            if (valid != C) {
              pipe_barrier(PIPE_MTE2);
              TFILLPAD(q_ld, q_ld);
            }
          }
          {
            int64_t qk_off = (head_tok_base + chunk_start) * C;
            GmTensor2D<half> qk_gm(Aqk_handle + qk_off, GmShape2D(valid, C), GmStride2D(C));
            DynMatL1<half, C, C> qk_ld(valid, C);
            TASSIGN(qk_ld, L1_AQK);
            TLOAD(qk_ld, qk_gm);
            if (valid != C) {
              pipe_barrier(PIPE_MTE2);
              TFILLPAD(qk_ld, qk_ld);
            }
          }
          set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        }

        if (ci + 1 < static_cast<int32_t>(num_chunks)) {
          int64_t nxt_start = bos + static_cast<int64_t>(ci + 1) * C;
          int64_t nxt_valid = slen - static_cast<int64_t>(ci + 1) * C;
          if (nxt_valid > C) nxt_valid = C;
          const int32_t nxt_w_addr = (wslot == 0) ? L1_W1 : L1_W0;
          GmTensor2D<half> w_global(W_handle + (head_tok_base + nxt_start) * K_DIM,
                                    GmShape2D(nxt_valid, K_DIM), GmStride2D(K_DIM));
          DynMatL1<half, C, K_DIM> w_load(nxt_valid, K_DIM);
          TASSIGN(w_load, nxt_w_addr);
          TLOAD(w_load, w_global);
          if (nxt_valid != C) {
            pipe_barrier(PIPE_MTE2);
            TFILLPAD(w_load, w_load);
          }
        }

        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        TEXTRACT(l0b_vh0, v_hi_l1, 0, 0);
        TEXTRACT(l0b_vh1, v_hi_l1, 0, 0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        TEXTRACT(l0b_vl, v_lo_l1, 0, 0);

        // v_lo_l1 stays live until Step 5 fused ChunkO finishes extracting it (EVENT_ID6).
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        if (kv_fix_pending) {
          wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);  // kv_l0 free from prev TSTORE
          kv_fix_pending = false;
        }
        TMATMUL(kv_l0, l0a_k3, l0b_v3);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);  // L0A/L0B free for Step 5 fused ChunkO!
      }
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
      {
        GmTensor2D<float> kv_global(workspace_handle + ws_base + WS_KV,
                                    GmShape2D(K_DIM, V_SHARD), GmStride2D(V_SHARD));
        TSTORE(kv_global, kv_l0);
      }
      SignalBothVecOnA5<PIPE_FIX>(2);
      set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
      kv_fix_pending = true;

      // 5. Gap B (FUSED ChunkO!): O = [Q_eff | Aqk | Aqk] @ [S; V_hi; V_lo]
      //    (or [Aqk | Aqk] @ [V_hi; V_lo] when S_0 == 0!), preserving V_lo precision!
      {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        if (zero_state) {
          TileMatL0A<half, C, C> l0a_qk0, l0a_qk1;
          TileMatL0A<half, C, C * 2> l0a_o;
          TileMatL0B<half, C, V_SHARD> l0b_ovh, l0b_ovl;
          TileMatL0B<half, C * 2, V_SHARD> l0b_o;
          TASSIGN(l0a_qk0, 0);
          TASSIGN(l0a_qk1, 8192);
          TASSIGN(l0a_o, 0);
          TASSIGN(l0b_ovh, 0);
          TASSIGN(l0b_ovl, CV_SHARD * 2);
          TASSIGN(l0b_o, 0);
          TEXTRACT(l0a_qk0, aqk_l1, 0, 0);
          TEXTRACT(l0a_qk1, aqk_l1, 0, 0);
          TEXTRACT(l0b_ovh, v_hi_l1, 0, 0);
          TEXTRACT(l0b_ovl, v_lo_l1, 0, 0);
          set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
          o_l1_pending = true;
          set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

          wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
          TMATMUL(ws_l0, l0a_o, l0b_o);
        } else {
          TileMatL0A<half, C, K_DIM> l0a_q;
          TileMatL0A<half, C, C> l0a_qk0, l0a_qk1;
          TileMatL0A<half, C, K_DIM + C * 2> l0a_o;
          TileMatL0B<half, K_DIM, V_SHARD> l0b_os;
          TileMatL0B<half, C, V_SHARD> l0b_ovh, l0b_ovl;
          TileMatL0B<half, K_DIM + C * 2, V_SHARD> l0b_o;
          TASSIGN(l0a_q, 0);
          TASSIGN(l0a_qk0, 16384);
          TASSIGN(l0a_qk1, 24576);
          TASSIGN(l0a_o, 0);
          TASSIGN(l0b_os, 0);
          TASSIGN(l0b_ovh, KV_SHARD * 2);
          TASSIGN(l0b_ovl, KV_SHARD * 2 + CV_SHARD * 2);
          TASSIGN(l0b_o, 0);

          TEXTRACT(l0a_q, qeff_l1, 0, 0);
          TEXTRACT(l0b_os, s_l1, 0, 0);
          TEXTRACT(l0a_qk0, aqk_l1, 0, 0);
          TEXTRACT(l0a_qk1, aqk_l1, 0, 0);
          TEXTRACT(l0b_ovh, v_hi_l1, 0, 0);
          TEXTRACT(l0b_ovl, v_lo_l1, 0, 0);
          set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
          o_l1_pending = true;
          set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

          wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
          if (ws_fix_pending) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);  // ws_l0 @ 0 free from Step 2 TSTORE
            ws_fix_pending = false;
          }
          TMATMUL(ws_l0, l0a_o, l0b_o);
        }
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
        o_m_pending = true;
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);

        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        {
          int64_t o_off = (chunk_start * H + head) * V_DIM + v_col_off;
          GmTensor2D<bfloat16_t> o_gm(O_handle + o_off,
                                      GmShape2D(valid, V_SHARD),
                                      GmStride2D(BSND_STRIDE));
          DynAccTile<float, C, V_SHARD> o_st(valid, V_SHARD);
          TASSIGN(o_st, 0);
          TSTORE(o_gm, o_st);
        }
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
        o_fix_pending = true;
      }
    }
    if (ws_l1_pending)  { wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0); }
    if (ws_m_pending)   { wait_flag(PIPE_M,    PIPE_MTE1, EVENT_ID1); }
    if (ws_fix_pending) { wait_flag(PIPE_FIX,  PIPE_M,    EVENT_ID0); }
    if (k_l1_pending)   { wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5); }
    if (kv_fix_pending) { wait_flag(PIPE_FIX,  PIPE_M,    EVENT_ID1); }
    if (o_l1_pending)   { wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6); }
    if (o_m_pending)    { wait_flag(PIPE_M,    PIPE_MTE1, EVENT_ID6); }
    if (o_fix_pending)  { wait_flag(PIPE_FIX,  PIPE_M,    EVENT_ID6); }
    pipe_barrier(PIPE_ALL);
  }
#endif  // __DAV_CUBE__

#if defined(__DAV_C310_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);

  constexpr int32_t S_BYTES      = HalfK * V_SHARD * 4;
  constexpr int32_t U_BYTES      = HalfC * V_SHARD * 4;
  constexpr int32_t S_FP16_BYTES = HalfK * V_SHARD * 2;
  constexpr int32_t V_FP16_BYTES = HalfC * V_SHARD * 2;
  constexpr int32_t S_UB          = 0;
  constexpr int32_t KV_UB         = S_UB + S_BYTES;
  constexpr int32_t U_UB          = KV_UB + S_BYTES;
  constexpr int32_t WS_UB         = U_UB + U_BYTES;
  constexpr int32_t S_FP16_UB     = WS_UB + U_BYTES;
  constexpr int32_t V_HI_UB       = S_FP16_UB + S_FP16_BYTES;
  constexpr int32_t V_LO_UB       = V_HI_UB + V_FP16_BYTES;
  constexpr int32_t GTOTAL_UB     = V_LO_UB + V_FP16_BYTES;
  constexpr int32_t EXP_GTOTAL_UB = GTOTAL_UB + 512;
  static_assert(EXP_GTOTAL_UB + 512 <= 262144, "ChunkH A5 UB exceeds 256 KiB");

  TileUbDataND<float, HalfK, V_SHARD> s_ub, kv_ub;
  TileUbDataND<float, HalfC, V_SHARD> u_ub, ws_ub;
  TileUbDataND<half, HalfK, V_SHARD> s_fp16_ub;
  TileUbDataND<half, HalfC, V_SHARD> v_hi_ub, v_lo_ub;
  TileUbDataND<float, 1, K_DIM> gtotal_ub, exp_gtotal_ub;
  TASSIGN(s_ub, S_UB);
  TASSIGN(kv_ub, KV_UB);
  TASSIGN(u_ub, U_UB);
  TASSIGN(ws_ub, WS_UB);
  TASSIGN(s_fp16_ub, S_FP16_UB);
  TASSIGN(v_hi_ub, V_HI_UB);
  TASSIGN(v_lo_ub, V_LO_UB);
  TASSIGN(gtotal_ub, GTOTAL_UB);
  TASSIGN(exp_gtotal_ub, EXP_GTOTAL_UB);

  for (int64_t wi = 0; wi < (total_work + block_num - 1) / block_num; ++wi) {
    int64_t pid = wi * block_num + cid;
    if (pid >= total_work) break;

    int64_t vp = pid % VParts;
    int64_t v_col_off = vp * V_SHARD;
    int64_t head = (pid / VParts) % H;
    int64_t seq_idx = pid / (static_cast<int64_t>(H) * VParts);

    int64_t bos, slen;
    if (cu_seqlens != nullptr) {
      bos = static_cast<int64_t>(cu_seqlens[seq_idx]);
      slen = static_cast<int64_t>(cu_seqlens[seq_idx + 1]) - bos;
    } else {
      bos = seq_idx * seq_len;
      slen = seq_len;
    }
    int64_t num_chunks = (slen + C - 1) / C;
    if (num_chunks == 0) continue;
    int64_t ws_base = static_cast<int64_t>(cid) * WS_PER_CORE;
    const int64_t head_tok_base = static_cast<int64_t>(head) * total_tokens;
    __gm__ half* ws_s_ptr   = reinterpret_cast<__gm__ half*>(workspace_handle + ws_base + WS_S);
    __gm__ half* ws_vhi_ptr = reinterpret_cast<__gm__ half*>(workspace_handle + ws_base + WS_VHI);
    __gm__ half* ws_vlo_ptr = reinterpret_cast<__gm__ half*>(workspace_handle + ws_base + WS_VLO);

    const bool has_init = (initial_state != nullptr) &&
                          (ssm_read == nullptr || ssm_read[seq_idx] >= 0);
    bool s_store_pending = false;
    bool v_store_pending = false;
    bool u_in_pending    = false;
    bool kv_in_pending   = false;

    if (has_init) {
      GmTensor2D<float> init_gm(
          initial_state + (seq_idx * H + head) * KV +
              static_cast<int64_t>(vid) * HalfK * V_DIM + v_col_off,
          GmShape2D(HalfK, V_SHARD), GmStride2D(V_DIM));
      TLOAD(s_ub, init_gm);
      SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
      PackStateFp16Vf<V_SHARD, decltype(s_fp16_ub), decltype(s_ub)>(
          s_fp16_ub.data(), s_ub.data());
      SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
      {
        GmTensor2D<half> s_gm(
            ws_s_ptr + static_cast<int64_t>(vid) * HalfK * V_SHARD,
            GmShape2D(HalfK, V_SHARD), GmStride2D(V_SHARD));
        TSTORE(s_gm, s_fp16_ub);
      }
      set_intra_block(PIPE_MTE3, 3);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);  // s_fp16_ub free after ws_s store
      s_store_pending = true;
    }

    for (int32_t ci = 0; ci < static_cast<int32_t>(num_chunks); ++ci) {
      int64_t chunk_start = bos + static_cast<int64_t>(ci) * C;
      int64_t valid = slen - static_cast<int64_t>(ci) * C;
      if (valid > C) valid = C;
      int32_t valid_rows =
          static_cast<int32_t>(valid - static_cast<int64_t>(vid) * HalfC);
      if (valid_rows < 0) valid_rows = 0;
      if (valid_rows > HalfC) valid_rows = HalfC;
      const bool zero_state = (ci == 0 && !has_init);

      // 1. Load head-major U (and g_total if !zero_state)!
      if (u_in_pending) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);  // u_ub, ws_ub, gtotal_ub free
        u_in_pending = false;
      }
      const int64_t hm_v_off =
          (head_tok_base + chunk_start + static_cast<int64_t>(vid) * HalfC) * V_DIM + v_col_off;
      if (valid_rows > 0) {
        GmTensor2D<float> u_gm(U_handle + hm_v_off,
                               GmShape2D(valid_rows, V_SHARD), GmStride2D(V_DIM));
        DynVecTile<float, HalfC, V_SHARD> u_ld(valid_rows, V_SHARD);
        TASSIGN(u_ld, U_UB);
        TLOAD(u_ld, u_gm);
      }
      if (!zero_state) {
        int64_t gt_off = (head_tok_base + chunk_start + (valid - 1)) * K_DIM;
        GmTensor2D<float> gt_gm(G_handle + gt_off, GmShape2D(1, K_DIM), GmStride2D(1));
        TLOAD(gtotal_ub, gt_gm);

        // 2. Wait Cube WS (flag 0) and load ws_ub!
        wait_intra_block(PIPE_MTE2, 0);
        {
          GmTensor2D<float> ws_gm(
              workspace_handle + ws_base + WS_WS +
                  static_cast<int64_t>(vid) * HalfC * V_SHARD,
              GmShape2D(HalfC, V_SHARD), GmStride2D(V_SHARD));
          TLOAD(ws_ub, ws_gm);
        }
      }
      SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
      if (v_store_pending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);  // v_hi_ub, v_lo_ub free from prev stores
        v_store_pending = false;
      }
      if (zero_state) {
        SubUWsSplitFp16Vf<V_SHARD, HalfC, false, decltype(v_hi_ub), decltype(u_ub)>(
            v_hi_ub.data(), v_lo_ub.data(), u_ub.data(), ws_ub.data(),
            static_cast<uint16_t>(valid_rows));
      } else {
        SubUWsSplitFp16Vf<V_SHARD, HalfC, true, decltype(v_hi_ub), decltype(u_ub)>(
            v_hi_ub.data(), v_lo_ub.data(), u_ub.data(), ws_ub.data(),
            static_cast<uint16_t>(valid_rows));
      }
      SetWaitFlag<PIPE_V, PIPE_MTE3>(0);

      // Publish WS_VHI & WS_VLO and fire flag 1 (0 V_handle GM write — Cube reuses L1 v_hi_l1!)
      {
        GmTensor2D<half> wsvh_gm(
            ws_vhi_ptr + static_cast<int64_t>(vid) * HalfC * V_SHARD,
            GmShape2D(HalfC, V_SHARD), GmStride2D(V_SHARD));
        GmTensor2D<half> wsvl_gm(
            ws_vlo_ptr + static_cast<int64_t>(vid) * HalfC * V_SHARD,
            GmShape2D(HalfC, V_SHARD), GmStride2D(V_SHARD));
        TSTORE(wsvh_gm, v_hi_ub);
        TSTORE(wsvl_gm, v_lo_ub);
      }
      set_intra_block(PIPE_MTE3, 1);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      v_store_pending = true;

      // 3. Decay S *= exp(g_total) in-place (skipped on ci == 0 when S_0 == 0!).
      if (!zero_state) {
        DecayStateVf<V_SHARD, decltype(s_ub), decltype(gtotal_ub)>(
            s_ub.data(), exp_gtotal_ub.data(), s_ub.data(), gtotal_ub.data(),
            static_cast<uint16_t>(vid * HalfK));
      }
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      u_in_pending = true;

      // 4. Wait Cube KV ready (flag 2), load KV, update S (+ pack next s_fp16_ub)!
      if (kv_in_pending) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);  // kv_ub free from prev AddKv
        kv_in_pending = false;
      }
      wait_intra_block(PIPE_MTE2, 2);
      {
        GmTensor2D<float> kv_gm(
            workspace_handle + ws_base + WS_KV +
                static_cast<int64_t>(vid) * HalfK * V_SHARD,
            GmShape2D(HalfK, V_SHARD), GmStride2D(V_SHARD));
        TLOAD(kv_ub, kv_gm);
      }
      SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
      if (s_store_pending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);  // s_fp16_ub free from prior ws_s store
        s_store_pending = false;
      }
      const bool pack_next = (ci + 1 < static_cast<int32_t>(num_chunks));
      if (zero_state) {
        if (pack_next) {
          AddKvPackFp16Vf<V_SHARD, false, true, decltype(s_ub), decltype(s_fp16_ub)>(
              s_ub.data(), s_fp16_ub.data(), s_ub.data(), kv_ub.data());
        } else {
          AddKvPackFp16Vf<V_SHARD, false, false, decltype(s_ub), decltype(s_fp16_ub)>(
              s_ub.data(), s_fp16_ub.data(), s_ub.data(), kv_ub.data());
        }
      } else {
        if (pack_next) {
          AddKvPackFp16Vf<V_SHARD, true, true, decltype(s_ub), decltype(s_fp16_ub)>(
              s_ub.data(), s_fp16_ub.data(), s_ub.data(), kv_ub.data());
        } else {
          AddKvPackFp16Vf<V_SHARD, true, false, decltype(s_ub), decltype(s_fp16_ub)>(
              s_ub.data(), s_fp16_ub.data(), s_ub.data(), kv_ub.data());
        }
      }
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
      kv_in_pending = true;
      SetWaitFlag<PIPE_V, PIPE_MTE3>(0);

      if (pack_next) {
        GmTensor2D<half> s_gm(
            ws_s_ptr + static_cast<int64_t>(vid) * HalfK * V_SHARD,
            GmShape2D(HalfK, V_SHARD), GmStride2D(V_SHARD));
        TSTORE(s_gm, s_fp16_ub);
        set_intra_block(PIPE_MTE3, 3);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        s_store_pending = true;
      } else if (final_state != nullptr) {
        GmTensor2D<float> final_gm(
            final_state + (seq_idx * H + head) * KV +
                static_cast<int64_t>(vid) * HalfK * V_DIM + v_col_off,
            GmShape2D(HalfK, V_SHARD), GmStride2D(V_DIM));
        TSTORE(final_gm, s_ub);
      }
    }
    if (s_store_pending) { wait_flag(PIPE_MTE3, PIPE_V,    EVENT_ID1); }
    if (v_store_pending) { wait_flag(PIPE_MTE3, PIPE_V,    EVENT_ID2); }
    if (u_in_pending)    { wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID0); }
    if (kv_in_pending)   { wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID1); }
    pipe_barrier(PIPE_ALL);
  }
#endif  // __DAV_C310_VEC__
}

AICORE KDA_ARCH_INLINE void chunk_h_kda_dispatch_a5(
    __gm__ half* K_rest_handle, __gm__ half* W_handle, __gm__ float* U_handle,
    __gm__ float* G_handle, __gm__ half* Q_eff_handle, __gm__ half* Aqk_handle,
    __gm__ bfloat16_t* O_handle,
    __gm__ float* workspace_handle, __gm__ int32_t* cu_seqlens,
    int64_t batch_size, int64_t seq_len, int64_t total_tokens,
    int32_t num_heads, uint64_t ffts_addr,
    __gm__ float* initial_state = nullptr,
    __gm__ float* final_state = nullptr,
    __gm__ int32_t* ssm_read = nullptr) {
  const int64_t cores = get_block_num();
  const int64_t seq_heads = batch_size * static_cast<int64_t>(num_heads);
  if (seq_heads * 8 <= cores) {
    chunk_h_kda_kernel<128, 64, 8>(
        K_rest_handle, W_handle, U_handle, G_handle, Q_eff_handle, Aqk_handle, O_handle,
        workspace_handle, cu_seqlens, batch_size, seq_len, total_tokens,
        num_heads, ffts_addr, initial_state, final_state, ssm_read);
  } else if (seq_heads * 4 <= cores) {
    chunk_h_kda_kernel<128, 64, 4>(
        K_rest_handle, W_handle, U_handle, G_handle, Q_eff_handle, Aqk_handle, O_handle,
        workspace_handle, cu_seqlens, batch_size, seq_len, total_tokens,
        num_heads, ffts_addr, initial_state, final_state, ssm_read);
  } else if (seq_heads * 2 <= cores) {
    chunk_h_kda_kernel<128, 64, 2>(
        K_rest_handle, W_handle, U_handle, G_handle, Q_eff_handle, Aqk_handle, O_handle,
        workspace_handle, cu_seqlens, batch_size, seq_len, total_tokens,
        num_heads, ffts_addr, initial_state, final_state, ssm_read);
  } else {
    chunk_h_kda_kernel<128, 64, 1>(
        K_rest_handle, W_handle, U_handle, G_handle, Q_eff_handle, Aqk_handle, O_handle,
        workspace_handle, cu_seqlens, batch_size, seq_len, total_tokens,
        num_heads, ffts_addr, initial_state, final_state, ssm_read);
  }
}

}  // namespace mega_kda_prefill_chunk_h_kda
