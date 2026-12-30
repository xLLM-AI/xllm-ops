/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once
#include <pto/pto-inst.hpp>
#include <type_traits>
#include "kda_kernel_utils.h"
#include "kda_prefill_chunk_h_a5.h"

namespace mega_kda_prefill_wy_kda {
// ============================================================================
// A5 V9 (Cut 3a) 100% Native FP16 Cube C=64 Async Double-Buffered WY Kernel:
//   - Zero synchronous SetWaitFlag on Cube: double-buffered L1 (96 KiB) +
//     double-buffered L0A (32 KiB) + disjoint L0B/L0C allow MTE2/MTE1/M/FIX
//     full pipeline overlap across U, W, and consecutive chunks!
//   - 2-way half-interleaved BuildKeffQeffKrestFp16Vf & 2-way PackVAndSplitA2Fp16Vf
//     hide multi-cycle vexp and vcvt latencies on AIV.
// ============================================================================

using namespace pto;
using namespace mega_kda_prefill_utils;
namespace H = mega_kda_prefill_chunk_h_kda;

#if defined(__DAV_C310_VEC__)

// Pack V_qtr = fp16(V * 0.25) AND split A2_hi, A2_lo = split_fp16(A2 * 4.0) (2-way interleaved).
template <int HalfChunk, typename VFp16Tile, typename VBfTile, typename A2Fp16Tile, typename A2F32Tile>
__tf__ PTO_INTERNAL void PackVAndSplitA2Fp16Vf(
    typename VFp16Tile::TileDType __out__ v_qtr_out,
    typename A2Fp16Tile::TileDType __out__ a2_hi_out,
    typename A2Fp16Tile::TileDType __out__ a2_lo_out,
    typename VBfTile::TileDType __in__ v_bf_in,
    typename A2F32Tile::TileDType __in__ a2_in,
    uint16_t local_rows) {
  auto* vdst = (__ubuf__ half*)__cce_get_tile_ptr(v_qtr_out);
  auto* ahdst = (__ubuf__ half*)__cce_get_tile_ptr(a2_hi_out);
  auto* aldst = (__ubuf__ half*)__cce_get_tile_ptr(a2_lo_out);
  auto* vp = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(v_bf_in);
  auto* ap = (__ubuf__ float*)__cce_get_tile_ptr(a2_in);
  __VEC_SCOPE__ {
    RegTensor<bfloat16_t> bf0, bf1;
    RegTensor<float> v0, v1, a0, a1, af0, af1, ar0, ar1, z;
    RegTensor<half> h0, h1, zh;
    MaskReg mask = PSetWithType<float>(PAT_ALL);
    MaskReg bfMask = PSetWithType<half>(PAT_ALL);

    vbr(z, 0.0f);
    vcvt(zh, z, mask, ROUND_R, RS_DISABLE, PART_EVEN);

    // 1. V BF16 -> balanced FP16 (V * 0.25), 2 halves interleaved per row
    for (uint16_t r = 0; r < local_rows; ++r) {
      const uint32_t off = static_cast<uint32_t>(r) * 128;
      vlds(bf0, vp, off, UNPK_B16);
      vlds(bf1, vp, off + 64, UNPK_B16);
      vcvt(v0, bf0, bfMask, PART_EVEN);
      vcvt(v1, bf1, bfMask, PART_EVEN);
      vmuls(v0, v0, 0.25f, mask, MODE_ZEROING);
      vmuls(v1, v1, 0.25f, mask, MODE_ZEROING);
      vcvt(h0, v0, mask, ROUND_R, RS_DISABLE, PART_EVEN);
      vcvt(h1, v1, mask, ROUND_R, RS_DISABLE, PART_EVEN);
      vsts(h0, vdst, off, PK_B32, mask);
      vsts(h1, vdst, off + 64, PK_B32, mask);
    }
    const uint16_t vpblks = static_cast<uint16_t>((HalfChunk - local_rows) * 2);
    const uint32_t vpbase = static_cast<uint32_t>(local_rows) * 128;
    for (uint16_t b = 0; b < vpblks; ++b) {
      vsts(zh, vdst, vpbase + static_cast<uint32_t>(b) * 64, PK_B32, mask);
    }

    // 2. A2 * 4.0 -> split_fp16(A2_hi, A2_lo), 2-row interleaved
    const uint16_t rPairs = static_cast<uint16_t>(local_rows >> 1);
    for (uint16_t p = 0; p < rPairs; ++p) {
      const uint32_t o0 = static_cast<uint32_t>(p * 2) * 64;
      const uint32_t o1 = o0 + 64;
      vlds(a0, ap, o0, NORM);
      vlds(a1, ap, o1, NORM);
      vmuls(a0, a0, 4.0f, mask, MODE_ZEROING);
      vmuls(a1, a1, 4.0f, mask, MODE_ZEROING);
      vcvt(h0, a0, mask, ROUND_R, RS_DISABLE, PART_EVEN);
      vcvt(h1, a1, mask, ROUND_R, RS_DISABLE, PART_EVEN);
      vsts(h0, ahdst, o0, PK_B32, mask);
      vsts(h1, ahdst, o1, PK_B32, mask);
      vcvt(af0, h0, bfMask, PART_EVEN);
      vcvt(af1, h1, bfMask, PART_EVEN);
      vsub(ar0, a0, af0, mask, MODE_ZEROING);
      vsub(ar1, a1, af1, mask, MODE_ZEROING);
      vcvt(h0, ar0, mask, ROUND_R, RS_DISABLE, PART_EVEN);
      vcvt(h1, ar1, mask, ROUND_R, RS_DISABLE, PART_EVEN);
      vsts(h0, aldst, o0, PK_B32, mask);
      vsts(h1, aldst, o1, PK_B32, mask);
    }
    if (local_rows & 1) {
      const uint32_t off = static_cast<uint32_t>(local_rows - 1) * 64;
      vlds(a0, ap, off, NORM);
      vmuls(a0, a0, 4.0f, mask, MODE_ZEROING);
      vcvt(h0, a0, mask, ROUND_R, RS_DISABLE, PART_EVEN);
      vsts(h0, ahdst, off, PK_B32, mask);
      vcvt(af0, h0, bfMask, PART_EVEN);
      vsub(ar0, a0, af0, mask, MODE_ZEROING);
      vcvt(h0, ar0, mask, ROUND_R, RS_DISABLE, PART_EVEN);
      vsts(h0, aldst, off, PK_B32, mask);
    }
    for (uint16_t r = local_rows; r < static_cast<uint16_t>(HalfChunk); ++r) {
      const uint32_t off = static_cast<uint32_t>(r) * 64;
      vsts(zh, ahdst, off, PK_B32, mask);
      vsts(zh, aldst, off, PK_B32, mask);
    }
  }
}

// 2-half interleaved Fused FP16 K_eff (*4) + Q_eff + 2-slice K_rest (hi+lo, *16):
// Overlaps all 4 vexp instructions per row and hides K/Q BF16 loads/converts behind vexp!
template <int HalfChunk, typename Fp16Tile, typename F32Tile, typename BfTile, typename GtTile>
__tf__ PTO_INTERNAL void BuildKeffQeffKrestFp16Vf(
    typename Fp16Tile::TileDType __out__ keff_fp16_out,
    typename Fp16Tile::TileDType __out__ qeff_fp16_out,
    typename Fp16Tile::TileDType __out__ krest_hi_out,
    typename Fp16Tile::TileDType __out__ krest_lo_out,
    typename BfTile::TileDType __in__ k_bf_in,
    typename BfTile::TileDType __in__ q_bf_in,
    typename F32Tile::TileDType __in__ gcs_in,
    typename GtTile::TileDType __in__ gtot_in,
    uint16_t local_rows) {
  auto* ke = (__ubuf__ half*)__cce_get_tile_ptr(keff_fp16_out);
  auto* qe = (__ubuf__ half*)__cce_get_tile_ptr(qeff_fp16_out);
  auto* krh = (__ubuf__ half*)__cce_get_tile_ptr(krest_hi_out);
  auto* krl = (__ubuf__ half*)__cce_get_tile_ptr(krest_lo_out);
  auto* kp = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(k_bf_in);
  auto* qp = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(q_bf_in);
  auto* gp = (__ubuf__ float*)__cce_get_tile_ptr(gcs_in);
  auto* gt = (__ubuf__ float*)__cce_get_tile_ptr(gtot_in);
  __VEC_SCOPE__ {
    RegTensor<bfloat16_t> bk0, bk1, bq0, bq1;
    RegTensor<float> gt0, gt1, g0, g1, eg0, eg1, er0, er1;
    RegTensor<float> kv0, kv1, qv0, qv1, t0, t1, r0, r1;
    RegTensor<half> h0, h1;
    MaskReg mask = PSetWithType<float>(PAT_ALL);
    MaskReg bfMask = PSetWithType<half>(PAT_ALL);

    if (local_rows > 0) {
      vlds(gt0, gt, 0, NORM);
      vlds(gt1, gt, 64, NORM);
    }
    for (uint16_t r = 0; r < local_rows; ++r) {
      const uint32_t off = static_cast<uint32_t>(r) * 128;
      vlds(g0, gp, off, NORM);
      vlds(g1, gp, off + 64, NORM);
      vsub(er0, gt0, g0, mask, MODE_ZEROING);
      vsub(er1, gt1, g1, mask, MODE_ZEROING);
      // Issue all 4 vexps back-to-back and overlap K/Q BF16 loads/converts behind them!
      vexp(eg0, g0, mask, MODE_ZEROING);
      vexp(eg1, g1, mask, MODE_ZEROING);
      vexp(er0, er0, mask, MODE_ZEROING);
      vexp(er1, er1, mask, MODE_ZEROING);

      vlds(bk0, kp, off, UNPK_B16);
      vlds(bk1, kp, off + 64, UNPK_B16);
      vlds(bq0, qp, off, UNPK_B16);
      vlds(bq1, qp, off + 64, UNPK_B16);
      vcvt(kv0, bk0, bfMask, PART_EVEN);
      vcvt(kv1, bk1, bfMask, PART_EVEN);
      vcvt(qv0, bq0, bfMask, PART_EVEN);
      vcvt(qv1, bq1, bfMask, PART_EVEN);

      // K_eff * 4 (FP16) -> A2_4_hi @ K_eff_4 = W_16 -> FixPipe F322F16!
      vmul(t0, kv0, eg0, mask, MODE_ZEROING);
      vmul(t1, kv1, eg1, mask, MODE_ZEROING);
      vmuls(t0, t0, 4.0f, mask, MODE_ZEROING);
      vmuls(t1, t1, 4.0f, mask, MODE_ZEROING);
      vcvt(h0, t0, mask, ROUND_R, RS_DISABLE, PART_EVEN);
      vcvt(h1, t1, mask, ROUND_R, RS_DISABLE, PART_EVEN);
      vsts(h0, ke, off, PK_B32, mask);
      vsts(h1, ke, off + 64, PK_B32, mask);

      // Balanced 2-slice FP16 K_rest * 16 = khi + klo
      vmul(t0, kv0, er0, mask, MODE_ZEROING);
      vmul(t1, kv1, er1, mask, MODE_ZEROING);
      vmuls(t0, t0, 16.0f, mask, MODE_ZEROING);
      vmuls(t1, t1, 16.0f, mask, MODE_ZEROING);
      vcvt(h0, t0, mask, ROUND_R, RS_DISABLE, PART_EVEN);
      vcvt(h1, t1, mask, ROUND_R, RS_DISABLE, PART_EVEN);
      vsts(h0, krh, off, PK_B32, mask);
      vsts(h1, krh, off + 64, PK_B32, mask);
      vcvt(r0, h0, bfMask, PART_EVEN);
      vcvt(r1, h1, bfMask, PART_EVEN);
      vsub(t0, t0, r0, mask, MODE_ZEROING);
      vsub(t1, t1, r1, mask, MODE_ZEROING);
      vcvt(h0, t0, mask, ROUND_R, RS_DISABLE, PART_EVEN);
      vcvt(h1, t1, mask, ROUND_R, RS_DISABLE, PART_EVEN);
      vsts(h0, krl, off, PK_B32, mask);
      vsts(h1, krl, off + 64, PK_B32, mask);

      // Balanced FP16 Q_eff * (16 / sqrt(128))
      vmul(t0, qv0, eg0, mask, MODE_ZEROING);
      vmul(t1, qv1, eg1, mask, MODE_ZEROING);
      vmuls(t0, t0, 1.4142135623730951f, mask, MODE_ZEROING);
      vmuls(t1, t1, 1.4142135623730951f, mask, MODE_ZEROING);
      vcvt(h0, t0, mask, ROUND_R, RS_DISABLE, PART_EVEN);
      vcvt(h1, t1, mask, ROUND_R, RS_DISABLE, PART_EVEN);
      vsts(h0, qe, off, PK_B32, mask);
      vsts(h1, qe, off + 64, PK_B32, mask);
    }
    if (local_rows < HalfChunk) {
      const uint16_t pblks = static_cast<uint16_t>((HalfChunk - local_rows) * 2);
      const uint32_t pbase = static_cast<uint32_t>(local_rows) * 128;
      vbr(t0, 0.0f);
      vcvt(h0, t0, mask, ROUND_R, RS_DISABLE, PART_EVEN);
      for (uint16_t b = 0; b < pblks; ++b) {
        vsts(h0, ke, pbase + static_cast<uint32_t>(b) * 64, PK_B32, mask);
      }
    }
  }
}

#endif  // defined(__DAV_C310_VEC__)

template <int32_t HiddenSize, int32_t ChunkSize>
AICORE KDA_ARCH_INLINE void wy_kda_kernel(
    __gm__ bfloat16_t* Q_handle, __gm__ bfloat16_t* K_handle,
    __gm__ bfloat16_t* V_handle, __gm__ float* G_handle,
    __gm__ float* A2_handle,
    __gm__ float* scratch_handle,
    __gm__ float* U_handle, __gm__ half* W_handle,
    __gm__ half* K_rest_handle, __gm__ half* Q_eff_handle,
    __gm__ int32_t* cu_seqlens, int64_t batch_size,
    int64_t seq_len, int64_t total_tokens,
    int32_t num_heads, uint64_t ffts_addr) {
  constexpr int32_t HalfChunk = ChunkSize / 2;
  // Compact 100% FP16 scratch (24576 halfs = 48 KiB/slot):
  constexpr int32_t WsVHalfs    = ChunkSize * HiddenSize;  // 8192 halfs (16K)
  constexpr int32_t WsA2Halfs   = ChunkSize * ChunkSize;   // 4096 halfs (8K)
  constexpr int32_t WsSlotHalfs = WsVHalfs + 2 * WsA2Halfs + WsVHalfs;  // 24576 halfs (48K)
  constexpr int32_t WsPerCoreFloats = WsSlotHalfs;  // 2 slots * 24576 halfs = 24576 floats <= 114688
  constexpr int32_t kOffV     = 0;
  constexpr int32_t kOffA2Hi  = WsVHalfs;
  constexpr int32_t kOffA2Lo  = WsVHalfs + WsA2Halfs;
  constexpr int32_t kOffKeff  = WsVHalfs + 2 * WsA2Halfs;

  const int32_t H = num_heads;

  auto cid = get_block_idx();
  auto block_num = get_block_num();
  int64_t num_seqs = batch_size;
  int64_t total_chunks = 0;
  for (int64_t s = 0; s < num_seqs; ++s) {
    int64_t slen = cu_seqlens ? (cu_seqlens[s + 1] - cu_seqlens[s]) : seq_len;
    total_chunks += (slen + ChunkSize - 1) / ChunkSize;
  }
  const int64_t total_work = total_chunks * H;
  const int64_t max_wi = (total_work + block_num - 1) / block_num;
  __gm__ half* core_ws = reinterpret_cast<__gm__ half*>(
      scratch_handle + static_cast<int64_t>(cid) * WsPerCoreFloats);

#if defined(__DAV_CUBE__)
  // Double-buffered 100% FP16 L1 layout (2 * 48 KiB = 96 KiB <= 512 KiB):
  constexpr int32_t kL1SlotBytes = 49152;
  constexpr int32_t kL1OffA2Hi   = 0;      // 64x64  half (8K)
  constexpr int32_t kL1OffA2Lo   = 8192;   // 64x64  half (8K)
  constexpr int32_t kL1OffV      = 16384;  // 64x128 half (16K)
  constexpr int32_t kL1OffKeff   = 32768;  // 64x128 half (16K)

  TileAcc<float, ChunkSize, HiddenSize> u_l0, w_l0;
  TASSIGN(u_l0, 0);
  TASSIGN(w_l0, ChunkSize * HiddenSize * 4);

  H::TileMatL0B<half, ChunkSize, HiddenSize> l0b_v0, l0b_v1, l0b_k0, l0b_k1;
  H::TileMatL0B<half, ChunkSize * 2, HiddenSize> l0b_v_both, l0b_k_both;
  TASSIGN(l0b_v0, 0);
  TASSIGN(l0b_v1, 16384);
  TASSIGN(l0b_v_both, 0);
  TASSIGN(l0b_k0, 32768);
  TASSIGN(l0b_k1, 49152);
  TASSIGN(l0b_k_both, 32768);

  bool l1_v_busy[2] = {false, false};
  bool l1_k_busy[2] = {false, false};
  bool l0a_busy[2]  = {false, false};
  bool l0b_v_busy   = false;
  bool l0b_k_busy   = false;
  bool fix_u_busy   = false;
  bool fix_w_busy   = false;

  int64_t my_iters = 0;
  for (int64_t wi = 0; wi < max_wi; ++wi) {
    int64_t pid = wi * block_num + cid;
    if (pid >= total_work) break;

    int64_t head_idx = pid % H;
    int64_t ci = pid / H, bos = 0, slen = 0;
    for (int64_t seq_idx = 0; seq_idx < num_seqs; ++seq_idx) {
      bos = cu_seqlens ? cu_seqlens[seq_idx] : seq_idx * seq_len;
      slen = cu_seqlens ? (cu_seqlens[seq_idx + 1] - bos) : seq_len;
      int64_t count = (slen + ChunkSize - 1) / ChunkSize;
      if (ci < count) break;
      ci -= count;
    }
    int64_t chunk_token_start = bos + ci * ChunkSize;
    int64_t remaining = slen - ci * ChunkSize;
    int32_t valid_rows = static_cast<int32_t>(
        remaining < ChunkSize ? remaining : ChunkSize);

    const int slot = static_cast<int>(my_iters & 1);
    const uint16_t fVReady    = slot ? 2 : 0;
    const uint16_t fKeffReady = slot ? 3 : 1;
    const uint16_t fVFree     = slot ? 6 : 4;
    const uint16_t fKeffFree  = slot ? 7 : 5;
    const event_t evV         = slot ? EVENT_ID1 : EVENT_ID0;
    const event_t evA2        = slot ? EVENT_ID3 : EVENT_ID2;
    const event_t evK         = slot ? EVENT_ID5 : EVENT_ID4;
    const event_t evL0A       = slot ? EVENT_ID3 : EVENT_ID2;
    __gm__ half* slot_ws = core_ws + slot * WsSlotHalfs;
    const int32_t l1_base = slot * kL1SlotBytes;

    H::TileMatL1<half, ChunkSize, ChunkSize> a2hi_l1, a2lo_l1;
    H::TileMatL1<half, ChunkSize, HiddenSize> v_l1, keff_l1;
    TASSIGN(a2hi_l1, l1_base + kL1OffA2Hi);
    TASSIGN(a2lo_l1, l1_base + kL1OffA2Lo);
    TASSIGN(v_l1,    l1_base + kL1OffV);
    TASSIGN(keff_l1, l1_base + kL1OffKeff);

    // Double-buffered L0A: slot 0 @ [0..16K), slot 1 @ [16K..32K)
    const int32_t l0a_base = slot * 16384;
    H::TileMatL0A<half, ChunkSize, ChunkSize> l0a_hi, l0a_lo;
    H::TileMatL0A<half, ChunkSize, ChunkSize * 2> l0a_both;
    TASSIGN(l0a_hi,   l0a_base);
    TASSIGN(l0a_lo,   l0a_base + 8192);
    TASSIGN(l0a_both, l0a_base);

    // 1. Async MTE2 load of V_qtr, A2_hi, A2_lo into L1[slot]
    if (l1_v_busy[slot]) {
      wait_flag(PIPE_MTE1, PIPE_MTE2, evV);
      l1_v_busy[slot] = false;
    }
    WaitBothVecOnA5<PIPE_MTE2>(fVReady);
    {
      H::GmTensor2D<half> v_gm(slot_ws + kOffV, H::GmShape2D(ChunkSize, HiddenSize),
                               H::GmStride2D(HiddenSize));
      H::GmTensor2D<half> ah_gm(slot_ws + kOffA2Hi, H::GmShape2D(ChunkSize, ChunkSize),
                                H::GmStride2D(ChunkSize));
      H::GmTensor2D<half> al_gm(slot_ws + kOffA2Lo, H::GmShape2D(ChunkSize, ChunkSize),
                                H::GmStride2D(ChunkSize));
      TLOAD(v_l1, v_gm);
      set_flag(PIPE_MTE2, PIPE_MTE1, evV);
      TLOAD(a2hi_l1, ah_gm);
      TLOAD(a2lo_l1, al_gm);
      set_flag(PIPE_MTE2, PIPE_MTE1, evA2);
    }
    SignalBothVecOnA5<PIPE_MTE2>(fVFree);

    // 2. Async MTE1 extract into L0B(v_both) & L0A[slot](a2hi|a2lo) -> fire U GEMM!
    if (l0b_v_busy) {
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      l0b_v_busy = false;
    }
    wait_flag(PIPE_MTE2, PIPE_MTE1, evV);
    TEXTRACT(l0b_v0, v_l1, 0, 0);
    TEXTRACT(l0b_v1, v_l1, 0, 0);

    if (l0a_busy[slot]) {
      wait_flag(PIPE_M, PIPE_MTE1, evL0A);
      l0a_busy[slot] = false;
    }
    wait_flag(PIPE_MTE2, PIPE_MTE1, evA2);
    TEXTRACT(l0a_hi, a2hi_l1, 0, 0);
    TEXTRACT(l0a_lo, a2lo_l1, 0, 0);
    set_flag(PIPE_MTE1, PIPE_MTE2, evV);
    l1_v_busy[slot] = true;
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    if (fix_u_busy) {
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
      fix_u_busy = false;
    }
    TMATMUL(u_l0, l0a_both, l0b_v_both);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    l0b_v_busy = true;
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

    // 3. Overlap K_eff MTE2 + MTE1(l0b_k) concurrently while U GEMM runs on PIPE_M!
    if (l1_k_busy[slot]) {
      wait_flag(PIPE_MTE1, PIPE_MTE2, evK);
      l1_k_busy[slot] = false;
    }
    WaitBothVecOnA5<PIPE_MTE2>(fKeffReady);
    {
      H::GmTensor2D<half> k_gm(slot_ws + kOffKeff, H::GmShape2D(ChunkSize, HiddenSize),
                               H::GmStride2D(HiddenSize));
      TLOAD(keff_l1, k_gm);
      set_flag(PIPE_MTE2, PIPE_MTE1, evK);
    }
    SignalBothVecOnA5<PIPE_MTE2>(fKeffFree);

    if (l0b_k_busy) {
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      l0b_k_busy = false;
    }
    wait_flag(PIPE_MTE2, PIPE_MTE1, evK);
    TEXTRACT(l0b_k0, keff_l1, 0, 0);
    TEXTRACT(l0b_k1, keff_l1, 0, 0);
    set_flag(PIPE_MTE1, PIPE_MTE2, evK);
    l1_k_busy[slot] = true;
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

    // 4. Fire U FixPipe TSTORE + overlapped W GEMM (reusing resident l0a_both[slot] = [A2_hi|A2_lo]!) + W TSTORE!
    const int64_t hm_off = (head_idx * total_tokens + chunk_token_start) * HiddenSize;
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    {
      H::GmTensor2D<float> u_gm(U_handle + hm_off, H::GmShape2D(valid_rows, HiddenSize),
                                H::GmStride2D(HiddenSize));
      H::DynAccTile<float, ChunkSize, HiddenSize> u_st(valid_rows, HiddenSize);
      TASSIGN(u_st, 0);
      TSTORE(u_gm, u_st);
    }
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    fix_u_busy = true;

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    if (fix_w_busy) {
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
      fix_w_busy = false;
    }
    TMATMUL(w_l0, l0a_both, l0b_k_both);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    l0b_k_busy = true;
    set_flag(PIPE_M, PIPE_MTE1, evL0A);
    l0a_busy[slot] = true;
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);

    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    {
      H::GmTensor2D<half> w_gm(W_handle + hm_off, H::GmShape2D(valid_rows, HiddenSize),
                               H::GmStride2D(HiddenSize));
      H::DynAccTile<float, ChunkSize, HiddenSize> w_st(valid_rows, HiddenSize);
      TASSIGN(w_st, ChunkSize * HiddenSize * 4);
      TSTORE(w_gm, w_st);
    }
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    fix_w_busy = true;

    ++my_iters;
  }

  for (int s = 0; s < 2; ++s) {
    if (l1_v_busy[s]) wait_flag(PIPE_MTE1, PIPE_MTE2, s ? EVENT_ID1 : EVENT_ID0);
    if (l1_k_busy[s]) wait_flag(PIPE_MTE1, PIPE_MTE2, s ? EVENT_ID5 : EVENT_ID4);
    if (l0a_busy[s])  wait_flag(PIPE_M,    PIPE_MTE1, s ? EVENT_ID3 : EVENT_ID2);
  }
  if (l0b_v_busy) wait_flag(PIPE_M,   PIPE_MTE1, EVENT_ID0);
  if (l0b_k_busy) wait_flag(PIPE_M,   PIPE_MTE1, EVENT_ID1);
  if (fix_u_busy) wait_flag(PIPE_FIX, PIPE_M,    EVENT_ID0);
  if (fix_w_busy) wait_flag(PIPE_FIX, PIPE_M,    EVENT_ID1);
  pipe_barrier(PIPE_ALL);
#endif  // __DAV_CUBE__

#if defined(__DAV_C310_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  auto vid = get_subblockid();

  // Compact disjoint UB layout (98.8 KiB <= 256 KiB):
  constexpr int32_t VBF_UB    = 0;      // 32x128 BF16 (8K)
  constexpr int32_t VQTR_UB   = 8192;   // 32x128 FP16 (8K)
  constexpr int32_t A2IN_UB   = 16384;  // 32x64  FP32 (8K)
  constexpr int32_t A2HI_UB   = 24576;  // 32x64  FP16 (4K)
  constexpr int32_t A2LO_UB   = 28672;  // 32x64  FP16 (4K)
  constexpr int32_t KBF_UB    = 32768;  // 32x128 BF16 (8K)
  constexpr int32_t QBF_UB    = 40960;  // 32x128 BF16 (8K)
  constexpr int32_t GCS_UB    = 49152;  // 32x128 FP32 (16K)
  constexpr int32_t GTOT_UB   = 65536;  //  1x128 FP32 (512B)
  constexpr int32_t KEFF_UB   = 66048;  // 32x128 FP16 (8K)
  constexpr int32_t QEFF_UB   = 74240;  // 32x128 FP16 (8K)
  constexpr int32_t KRESTH_UB = 82432;  // 32x128 FP16 (8K)
  constexpr int32_t KRESTL_UB = 90624;  // 32x128 FP16 (8K) -> ends 98816

  H::TileUbDataND<bfloat16_t, HalfChunk, HiddenSize> v_bf_ub, k_bf_ub, q_bf_ub;
  H::TileUbDataND<float, HalfChunk, HiddenSize> gcs_ub;
  H::TileUbDataND<half, HalfChunk, HiddenSize> v_qtr_ub, keff_ub, qeff_ub, krest_hi_ub, krest_lo_ub;
  H::TileUbDataND<float, HalfChunk, ChunkSize> a2_in_ub;
  H::TileUbDataND<half, HalfChunk, ChunkSize> a2_hi_ub, a2_lo_ub;
  H::TileUbDataND<float, 1, HiddenSize> gtot_ub;
  TASSIGN(v_bf_ub, VBF_UB);
  TASSIGN(v_qtr_ub, VQTR_UB);
  TASSIGN(a2_in_ub, A2IN_UB);
  TASSIGN(a2_hi_ub, A2HI_UB);
  TASSIGN(a2_lo_ub, A2LO_UB);
  TASSIGN(k_bf_ub, KBF_UB);
  TASSIGN(q_bf_ub, QBF_UB);
  TASSIGN(gcs_ub, GCS_UB);
  TASSIGN(gtot_ub, GTOT_UB);
  TASSIGN(keff_ub, KEFF_UB);
  TASSIGN(qeff_ub, QEFF_UB);
  TASSIGN(krest_hi_ub, KRESTH_UB);
  TASSIGN(krest_lo_ub, KRESTL_UB);
  const int64_t krest_plane_elems = static_cast<int64_t>(H) * total_tokens * HiddenSize;

  int64_t my_iters = 0;
  for (int64_t wi = 0; wi < max_wi; ++wi) {
    int64_t pid = wi * block_num + cid;
    if (pid >= total_work) break;

    int64_t head_idx = pid % H;
    int64_t ci = pid / H, bos = 0, slen = 0;
    for (int64_t seq_idx = 0; seq_idx < num_seqs; ++seq_idx) {
      bos = cu_seqlens ? cu_seqlens[seq_idx] : seq_idx * seq_len;
      slen = cu_seqlens ? (cu_seqlens[seq_idx + 1] - bos) : seq_len;
      int64_t count = (slen + ChunkSize - 1) / ChunkSize;
      if (ci < count) break;
      ci -= count;
    }
    int64_t chunk_token_start = bos + ci * ChunkSize;
    int64_t remaining = slen - ci * ChunkSize;
    int32_t valid_rows = static_cast<int32_t>(
        remaining < ChunkSize ? remaining : ChunkSize);
    int32_t local_rows = valid_rows - static_cast<int32_t>(vid) * HalfChunk;
    if (local_rows < 0) local_rows = 0;
    if (local_rows > HalfChunk) local_rows = HalfChunk;

    const int slot = static_cast<int>(my_iters & 1);
    const uint16_t fVReady    = slot ? 2 : 0;
    const uint16_t fKeffReady = slot ? 3 : 1;
    const uint16_t fVFree     = slot ? 6 : 4;
    const uint16_t fKeffFree  = slot ? 7 : 5;
    __gm__ half* slot_ws = core_ws + slot * WsSlotHalfs;

    const int64_t tok_base =
        static_cast<int64_t>(head_idx) * total_tokens +
        chunk_token_start + static_cast<int64_t>(vid) * HalfChunk;
    const int64_t hk_off = tok_base * HiddenSize;
    const int64_t ha_off = tok_base * ChunkSize;

    // ─── Back-to-back MTE2 loads for Phase 1 & Phase 2 ───
    if (my_iters >= 1) {
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
    if (local_rows > 0) {
      H::GmTensor2D<bfloat16_t> v_gm(V_handle + hk_off, H::GmShape2D(local_rows, HiddenSize),
                                     H::GmStride2D(HiddenSize));
      H::DynVecTile<bfloat16_t, HalfChunk, HiddenSize> v_ld(local_rows, HiddenSize);
      TASSIGN(v_ld, VBF_UB);
      TLOAD(v_ld, v_gm);

      H::GmTensor2D<float> a2_gm(A2_handle + ha_off, H::GmShape2D(local_rows, ChunkSize),
                                 H::GmStride2D(ChunkSize));
      H::DynVecTile<float, HalfChunk, ChunkSize> a2_ld(local_rows, ChunkSize);
      TASSIGN(a2_ld, A2IN_UB);
      TLOAD(a2_ld, a2_gm);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    if (my_iters >= 1) {
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    }
    if (local_rows > 0) {
      H::GmTensor2D<bfloat16_t> k_gm(K_handle + hk_off, H::GmShape2D(local_rows, HiddenSize),
                                     H::GmStride2D(HiddenSize));
      H::DynVecTile<bfloat16_t, HalfChunk, HiddenSize> k_ld(local_rows, HiddenSize);
      TASSIGN(k_ld, KBF_UB);
      TLOAD(k_ld, k_gm);

      H::GmTensor2D<bfloat16_t> q_gm(Q_handle + hk_off, H::GmShape2D(local_rows, HiddenSize),
                                     H::GmStride2D(HiddenSize));
      H::DynVecTile<bfloat16_t, HalfChunk, HiddenSize> q_ld(local_rows, HiddenSize);
      TASSIGN(q_ld, QBF_UB);
      TLOAD(q_ld, q_gm);

      H::GmTensor2D<float> g_gm(G_handle + hk_off, H::GmShape2D(local_rows, HiddenSize),
                                H::GmStride2D(HiddenSize));
      H::DynVecTile<float, HalfChunk, HiddenSize> g_ld(local_rows, HiddenSize);
      TASSIGN(g_ld, GCS_UB);
      TLOAD(g_ld, g_gm);

      const int64_t gt_off =
          (static_cast<int64_t>(head_idx) * total_tokens +
           chunk_token_start + (valid_rows - 1)) * HiddenSize;
      H::GmTensor2D<float> gt_gm(G_handle + gt_off, H::GmShape2D(1, HiddenSize),
                                 H::GmStride2D(HiddenSize));
      TLOAD(gtot_ub, gt_gm);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    // ─── Phase 1: Pack FP16 V_qtr & A2_hi, A2_lo -> 16 KiB/AIV to slot_ws ───
    if (local_rows > 0) {
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    if (my_iters >= 1) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    }
    PackVAndSplitA2Fp16Vf<HalfChunk, decltype(v_qtr_ub), decltype(v_bf_ub),
                          decltype(a2_hi_ub), decltype(a2_in_ub)>(
        v_qtr_ub.data(), a2_hi_ub.data(), a2_lo_ub.data(),
        v_bf_ub.data(), a2_in_ub.data(), static_cast<uint16_t>(local_rows));
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (my_iters >= 2) {
      wait_intra_block(PIPE_MTE3, fVFree);
    }
    {
      H::GmTensor2D<half> v_out_gm(
          slot_ws + kOffV + static_cast<int64_t>(vid) * HalfChunk * HiddenSize,
          H::GmShape2D(HalfChunk, HiddenSize), H::GmStride2D(HiddenSize));
      H::GmTensor2D<half> ah_out_gm(
          slot_ws + kOffA2Hi + static_cast<int64_t>(vid) * HalfChunk * ChunkSize,
          H::GmShape2D(HalfChunk, ChunkSize), H::GmStride2D(ChunkSize));
      H::GmTensor2D<half> al_out_gm(
          slot_ws + kOffA2Lo + static_cast<int64_t>(vid) * HalfChunk * ChunkSize,
          H::GmShape2D(HalfChunk, ChunkSize), H::GmStride2D(ChunkSize));
      TSTORE(v_out_gm, v_qtr_ub);
      TSTORE(ah_out_gm, a2_hi_ub);
      TSTORE(al_out_gm, a2_lo_ub);
    }
    set_intra_block(PIPE_MTE3, fVReady);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);

    // ─── Phase 2: Fused FP16 K_eff_4 + Q_eff + 2-slice K_rest (hi+lo) ───
    if (local_rows > 0) {
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    if (my_iters >= 1) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    }
    BuildKeffQeffKrestFp16Vf<HalfChunk, decltype(keff_ub), decltype(gcs_ub),
                             decltype(k_bf_ub), decltype(gtot_ub)>(
        keff_ub.data(), qeff_ub.data(), krest_hi_ub.data(), krest_lo_ub.data(),
        k_bf_ub.data(), q_bf_ub.data(), gcs_ub.data(), gtot_ub.data(),
        static_cast<uint16_t>(local_rows));
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    if (my_iters >= 2) {
      wait_intra_block(PIPE_MTE3, fKeffFree);
    }
    {
      H::GmTensor2D<half> keff_out_gm(
          slot_ws + kOffKeff + static_cast<int64_t>(vid) * HalfChunk * HiddenSize,
          H::GmShape2D(HalfChunk, HiddenSize), H::GmStride2D(HiddenSize));
      TSTORE(keff_out_gm, keff_ub);
    }
    set_intra_block(PIPE_MTE3, fKeffReady);

    if (local_rows > 0) {
      H::GmTensor2D<half> qeff_gm(Q_eff_handle + hk_off,
                                  H::GmShape2D(local_rows, HiddenSize),
                                  H::GmStride2D(HiddenSize));
      H::DynVecTile<half, HalfChunk, HiddenSize> qeff_st(local_rows, HiddenSize);
      TASSIGN(qeff_st, QEFF_UB);
      TSTORE(qeff_gm, qeff_st);

      H::GmTensor2D<half> krest_hi_gm(K_rest_handle + hk_off,
                                      H::GmShape2D(local_rows, HiddenSize),
                                      H::GmStride2D(HiddenSize));
      H::DynVecTile<half, HalfChunk, HiddenSize> krh_st(local_rows, HiddenSize);
      TASSIGN(krh_st, KRESTH_UB);
      TSTORE(krest_hi_gm, krh_st);

      H::GmTensor2D<half> krest_lo_gm(K_rest_handle + krest_plane_elems + hk_off,
                                      H::GmShape2D(local_rows, HiddenSize),
                                      H::GmStride2D(HiddenSize));
      H::DynVecTile<half, HalfChunk, HiddenSize> krl_st(local_rows, HiddenSize);
      TASSIGN(krl_st, KRESTL_UB);
      TSTORE(krest_lo_gm, krl_st);
    }
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);

    ++my_iters;
  }

  if (my_iters >= 1) {
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    int lastSlot = static_cast<int>((my_iters - 1) & 1);
    wait_intra_block(PIPE_MTE3, lastSlot ? 6 : 4);
    wait_intra_block(PIPE_MTE3, lastSlot ? 7 : 5);
  }
  if (my_iters >= 2) {
    int prevSlot = static_cast<int>((my_iters - 2) & 1);
    wait_intra_block(PIPE_MTE3, prevSlot ? 6 : 4);
    wait_intra_block(PIPE_MTE3, prevSlot ? 7 : 5);
  }
  pipe_barrier(PIPE_ALL);
#endif  // __DAV_C310_VEC__
}

}  // namespace mega_kda_prefill_wy_kda
