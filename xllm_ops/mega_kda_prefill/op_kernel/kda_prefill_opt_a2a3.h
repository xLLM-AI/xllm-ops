/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

#include <cstdint>
#include <pto/pto-inst.hpp>
#include <type_traits>

#include "kda_kernel_utils.h"
#include "kda_prefill_frontend.h"
#include "mega_kda_prefill_tiling_data.h"

namespace kda_prefill_opt {

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ != 310)

using namespace pto;
using namespace mega_kda_prefill_utils;

constexpr int32_t kC = static_cast<int32_t>(kda_prefill::kAscend910bSmallChunkSize);
static_assert(kC == 64, "kda_prefill_opt_a2a3 requires chunk size 64");
constexpr int32_t kHalfC = kC / 2;
constexpr int32_t kD = static_cast<int32_t>(kda_prefill::kHeadDim);
static_assert(kD == 128, "kda_prefill_opt_a2a3 requires head dim 128");
constexpr int32_t kHalfD = kD / 2;
constexpr float kScale = 0.08838834764831845f;
constexpr float kNormEps = 1.0e-6f;
constexpr uint64_t kStageWsPerCoreBytes = kda_prefill::kA2A3OptStageWsPerCoreBytes;

using GmShape2D = pto::Shape<1, 1, 1, pto::DYNAMIC, pto::DYNAMIC>;
using GmStride2D = pto::Stride<1, 1, 1, pto::DYNAMIC, 1>;
template <typename T>
using GmTensor2D = pto::GlobalTensor<T, GmShape2D, GmStride2D>;

template <typename T, int32_t R, int32_t C, int32_t VR = R, int32_t VC = C>
using VecTile = pto::Tile<pto::TileType::Vec, T, R, C,
                          pto::BLayout::RowMajor, VR, VC,
                          pto::SLayout::NoneBox, 512>;

template <int32_t R, int32_t VR = R>
using ColTile = pto::Tile<pto::TileType::Vec, float, R, 1,
                          pto::BLayout::ColMajor, VR, 1,
                          pto::SLayout::NoneBox, 512>;

template <typename T, int32_t R, int32_t C>
using MatL1 = pto::Tile<pto::TileType::Mat, T, R, C,
                        pto::BLayout::ColMajor, R, C,
                        pto::SLayout::RowMajor, 512, pto::PadValue::Zero>;

template <typename T, int32_t R, int32_t C>
using MatL1ZN = pto::Tile<pto::TileType::Mat, T, R, C,
                          pto::BLayout::RowMajor, R, C,
                          pto::SLayout::ColMajor, 512, pto::PadValue::Zero>;

template <typename T, int32_t R, int32_t C>
using MatL0A = pto::Tile<pto::TileType::Left, T, R, C,
                         pto::BLayout::RowMajor, R, C,
                         pto::SLayout::RowMajor, 512, pto::PadValue::Zero>;

template <typename T, int32_t R, int32_t C>
using MatL0B = pto::Tile<pto::TileType::Right, T, R, C,
                         pto::BLayout::RowMajor, R, C,
                         pto::SLayout::ColMajor, 512, pto::PadValue::Zero>;

template <typename T, int32_t R, int32_t C>
using DynAccTile = pto::TileAcc<T, R, C, pto::DYNAMIC, pto::DYNAMIC>;

struct WindowCtx {
  __gm__ const int32_t* cu;
  int64_t batch;
  int64_t win_start;
  int64_t win_tokens;
  int64_t total_tokens;
  int32_t heads;
  bool streaming;
};

AICORE inline int64_t SeqBeginLocal(const WindowCtx& ctx, int64_t seq) {
  return ctx.streaming ? 0 : static_cast<int64_t>(ctx.cu[seq]);
}

AICORE inline int64_t SeqLen(const WindowCtx& ctx, int64_t seq) {
  return ctx.streaming
             ? ctx.win_tokens
             : static_cast<int64_t>(ctx.cu[seq + 1] - ctx.cu[seq]);
}

AICORE inline int64_t CountWindowChunks(const WindowCtx& ctx) {
  if (ctx.streaming) {
    return (ctx.win_tokens + kC - 1) / kC;
  }
  int64_t total = 0;
  for (int64_t s = 0; s < ctx.batch; ++s) {
    total += (SeqLen(ctx, s) + kC - 1) / kC;
  }
  return total;
}

AICORE inline void DecodeChunk(const WindowCtx& ctx,
                               int64_t global_chunk,
                               int64_t& out_seq,
                               int64_t& out_chunk_in_seq,
                               int64_t& out_local_start,
                               int32_t& out_valid) {
  if (ctx.streaming) {
    out_seq = 0;
    out_chunk_in_seq = global_chunk;
    out_local_start = global_chunk * kC;
    const int64_t rem = ctx.win_tokens - out_local_start;
    out_valid = static_cast<int32_t>(rem < kC ? rem : kC);
    return;
  }
  int64_t c = global_chunk;
  for (int64_t s = 0; s < ctx.batch; ++s) {
    const int64_t bos = static_cast<int64_t>(ctx.cu[s]);
    const int64_t len = static_cast<int64_t>(ctx.cu[s + 1]) - bos;
    const int64_t nc = (len + kC - 1) / kC;
    if (c < nc) {
      out_seq = s;
      out_chunk_in_seq = c;
      out_local_start = bos + c * kC;
      const int64_t rem = len - c * kC;
      out_valid = static_cast<int32_t>(rem < kC ? rem : kC);
      return;
    }
    c -= nc;
  }
  out_seq = 0;
  out_chunk_in_seq = 0;
  out_local_start = 0;
  out_valid = 0;
}

// ============================================================================
// Pure PTO-ISA Vector Helpers (Davinci V220)
// ============================================================================
#if defined(__DAV_VEC__)

// Fast 1D pure-PTO-ISA helpers:
// - Cvt1D / Cvt1DStatic flatten contiguous 2D tiles to 1D and pass
//   NeedSetCtrl=false so TCVT emits a single multi-repeat vconv with zero
//   get_ctrl/set_ctrl serialization flushes (safe for FP32 <-> BF16/FP16).
// - Load1D / Store1D issue a single contiguous MTE2/MTE3 burst instead of
//   one burst per row when the GM buffer is contiguous (gmGap == 0).
template <typename DstT, typename SrcT, int32_t MaxElems>
AICORE inline void Cvt1D(int32_t dst_addr,
                         int32_t src_addr,
                         int32_t count,
                         RoundMode mode) {
  VecTile<DstT, 1, MaxElems, 1, pto::DYNAMIC> dst(count);
  VecTile<SrcT, 1, MaxElems, 1, pto::DYNAMIC> src(count);
  TASSIGN(dst, dst_addr);
  TASSIGN(src, src_addr);
  TCVT<false>(dst, src, mode);
}

template <typename DstT, typename SrcT, int32_t Elems>
AICORE inline void Cvt1DStatic(int32_t dst_addr,
                               int32_t src_addr,
                               RoundMode mode) {
  VecTile<DstT, 1, Elems> dst;
  VecTile<SrcT, 1, Elems> src;
  TASSIGN(dst, dst_addr);
  TASSIGN(src, src_addr);
  TCVT<false>(dst, src, mode);
}

template <typename T, int32_t MaxElems>
AICORE inline void Load1D(int32_t ub_addr, __gm__ T* gm_ptr, int32_t count) {
  VecTile<T, 1, MaxElems, 1, pto::DYNAMIC> tile(count);
  TASSIGN(tile, ub_addr);
  GmTensor2D<T> g(gm_ptr, GmShape2D(1, count), GmStride2D(count));
  TLOAD(tile, g);
}

template <typename T, int32_t Elems>
AICORE inline void Load1DStatic(int32_t ub_addr, __gm__ T* gm_ptr) {
  VecTile<T, 1, Elems> tile;
  TASSIGN(tile, ub_addr);
  GmTensor2D<T> g(gm_ptr, GmShape2D(1, Elems), GmStride2D(Elems));
  TLOAD(tile, g);
}

template <typename T, int32_t MaxElems>
AICORE inline void Store1D(__gm__ T* gm_ptr, int32_t ub_addr, int32_t count) {
  VecTile<T, 1, MaxElems, 1, pto::DYNAMIC> tile(count);
  TASSIGN(tile, ub_addr);
  GmTensor2D<T> g(gm_ptr, GmShape2D(1, count), GmStride2D(count));
  TSTORE(g, tile);
}

template <typename T, int32_t Elems>
AICORE inline void Store1DStatic(__gm__ T* gm_ptr, int32_t ub_addr) {
  VecTile<T, 1, Elems> tile;
  TASSIGN(tile, ub_addr);
  GmTensor2D<T> g(gm_ptr, GmShape2D(1, Elems), GmStride2D(Elems));
  TSTORE(g, tile);
}

template <int32_t MaxRows, int32_t Cols>
AICORE inline void ZeroBf16Rows(int32_t ub_addr, int32_t rows) {
  static_assert(Cols % 16 == 0);
  if (rows <= 0) {
    return;
  }
  VecTile<float, MaxRows, Cols / 2, pto::DYNAMIC, Cols / 2> z(rows);
  TASSIGN(z, ub_addr);
  TEXPANDS(z, 0.0f);
  pipe_barrier(PIPE_V);
}

template <int32_t MaxRows, int32_t Cols>
AICORE inline void ZeroF32Rows(int32_t ub_addr, int32_t rows) {
  static_assert(Cols % 8 == 0);
  if (rows <= 0) {
    return;
  }
  VecTile<float, MaxRows, Cols, pto::DYNAMIC, Cols> z(rows);
  TASSIGN(z, ub_addr);
  TEXPANDS(z, 0.0f);
  pipe_barrier(PIPE_V);
}

// Exact reference_910b row-wise reduction in <=32-row halves using a 32x64
// work buffer (8 KB), keeping `winFp32` intact and avoiding 64x128 vcgadd.
AICORE inline void RowSum128Chunked(int32_t dst_col_addr,
                                    int32_t src_addr,
                                    int32_t work32x64_addr,
                                    int32_t rows) {
  const int32_t n0 = (rows <= 32) ? rows : 32;
  {
    VecTile<float, 32, 128, pto::DYNAMIC, 128> src0(n0);
    VecTile<float, 32, 64, pto::DYNAMIC, 64> w0(n0);
    ColTile<32, pto::DYNAMIC> dst0(n0);
    TASSIGN(src0, src_addr);
    TASSIGN(w0, work32x64_addr);
    TASSIGN(dst0, dst_col_addr);
    TROWSUM(dst0, src0, w0);
    pipe_barrier(PIPE_V);
  }
  if (rows > 32) {
    const int32_t n1 = rows - 32;
    VecTile<float, 32, 128, pto::DYNAMIC, 128> src1(n1);
    VecTile<float, 32, 64, pto::DYNAMIC, 64> w1(n1);
    ColTile<32, pto::DYNAMIC> dst1(n1);
    TASSIGN(src1, src_addr + 32 * kD * sizeof(float));
    TASSIGN(w1, work32x64_addr);
    TASSIGN(dst1, dst_col_addr + 32 * sizeof(float));
    TROWSUM(dst1, src1, w1);
    pipe_barrier(PIPE_V);
  }
}

AICORE inline void RowMax128Chunked(int32_t dst_col_addr,
                                    int32_t src_addr,
                                    int32_t work32x64_addr,
                                    int32_t rows) {
  const int32_t n0 = (rows <= 32) ? rows : 32;
  {
    VecTile<float, 32, 128, pto::DYNAMIC, 128> src0(n0);
    VecTile<float, 32, 64, pto::DYNAMIC, 64> w0(n0);
    ColTile<32, pto::DYNAMIC> dst0(n0);
    TASSIGN(src0, src_addr);
    TASSIGN(w0, work32x64_addr);
    TASSIGN(dst0, dst_col_addr);
    TROWMAX(dst0, src0, w0);
    pipe_barrier(PIPE_V);
  }
  if (rows > 32) {
    const int32_t n1 = rows - 32;
    VecTile<float, 32, 128, pto::DYNAMIC, 128> src1(n1);
    VecTile<float, 32, 64, pto::DYNAMIC, 64> w1(n1);
    ColTile<32, pto::DYNAMIC> dst1(n1);
    TASSIGN(src1, src_addr + 32 * kD * sizeof(float));
    TASSIGN(w1, work32x64_addr);
    TASSIGN(dst1, dst_col_addr + 32 * sizeof(float));
    TROWMAX(dst1, src1, w1);
    pipe_barrier(PIPE_V);
  }
}

AICORE inline void RowMin128Chunked(int32_t dst_col_addr,
                                    int32_t src_addr,
                                    int32_t work32x64_addr,
                                    int32_t rows) {
  const int32_t n0 = (rows <= 32) ? rows : 32;
  {
    VecTile<float, 32, 128, pto::DYNAMIC, 128> src0(n0);
    VecTile<float, 32, 64, pto::DYNAMIC, 64> w0(n0);
    ColTile<32, pto::DYNAMIC> dst0(n0);
    TASSIGN(src0, src_addr);
    TASSIGN(w0, work32x64_addr);
    TASSIGN(dst0, dst_col_addr);
    TROWMIN(dst0, src0, w0);
    pipe_barrier(PIPE_V);
  }
  if (rows > 32) {
    const int32_t n1 = rows - 32;
    VecTile<float, 32, 128, pto::DYNAMIC, 128> src1(n1);
    VecTile<float, 32, 64, pto::DYNAMIC, 64> w1(n1);
    ColTile<32, pto::DYNAMIC> dst1(n1);
    TASSIGN(src1, src_addr + 32 * kD * sizeof(float));
    TASSIGN(w1, work32x64_addr);
    TASSIGN(dst1, dst_col_addr + 32 * sizeof(float));
    TROWMIN(dst1, src1, w1);
    pipe_barrier(PIPE_V);
  }
}

AICORE inline void IssueConvWindowLoad(const kda_prefill::Args& a,
                                       const WindowCtx& ctx,
                                       int64_t channels,
                                       int32_t h,
                                       int32_t part,
                                       int64_t seq_begin_global,
                                       int64_t start_global,
                                       int32_t rows,
                                       int64_t conv_read,
                                       int32_t dst_win_addr,
                                       int32_t& out_hist_taps) {
  const int64_t ch = (static_cast<int64_t>(part) * ctx.heads + h) * kD;
  int32_t hist_taps = 0;
  if (start_global - 3 < seq_begin_global) {
    hist_taps = static_cast<int32_t>(seq_begin_global - (start_global - 3));
    if (hist_taps > 3) {
      hist_taps = 3;
    }
  }
  out_hist_taps = hist_taps;
  for (int32_t k = 0; k < hist_taps; ++k) {
    if (conv_read >= 0) {
      const int64_t pos = start_global - 3 + k;
      const int64_t h_idx = pos - seq_begin_global + 3;
      VecTile<bfloat16_t, 1, kD> hist_row;
      TASSIGN(hist_row, dst_win_addr + k * kD * sizeof(bfloat16_t));
      GmTensor2D<bfloat16_t> g_hist(
          a.conv_in + (conv_read * 3 + h_idx) * channels + ch,
          GmShape2D(1, kD), GmStride2D(kD));
      TLOAD(hist_row, g_hist);
    }
  }
  const int32_t qkv_rows = (rows + 3) - hist_taps;
  if (qkv_rows > 0) {
    const int64_t qkv_first = start_global - 3 + hist_taps;
    VecTile<bfloat16_t, 67, kD, pto::DYNAMIC, kD> qkv_tile(qkv_rows);
    TASSIGN(qkv_tile, dst_win_addr + hist_taps * kD * sizeof(bfloat16_t));
    GmTensor2D<bfloat16_t> g_qkv(
        a.qkv + qkv_first * channels + ch,
        GmShape2D(qkv_rows, kD), GmStride2D(channels));
    TLOAD(qkv_tile, g_qkv);
  }
}

struct PrepareAuxAddrs {
  int32_t min1_col;
  int32_t min1_work;
  int32_t sel_tmp;
  int32_t row_mask;
  int32_t eps_vec;
  int32_t scale_vec;
  int32_t zeros64;
  int32_t eps64;
  int32_t scale64;
};

AICORE inline void ComputeConvPart(const kda_prefill::Args& a,
                                   const WindowCtx& ctx,
                                   int64_t channels,
                                   int32_t h,
                                   int32_t part,
                                   int64_t chunk_idx,
                                   int64_t local_start,
                                   int32_t rows,
                                   int32_t hist_taps,
                                   int64_t conv_read,
                                   int64_t conv_write,
                                   bool is_seq_tail,
                                   bool wait_acc_mte3,
                                   bool wait_out_mte3,
                                   int32_t raw_win_addr,
                                   int32_t win_fp32_addr,
                                   int32_t acc_addr,
                                   int32_t tmp_addr,
                                   int32_t out_bf_addr,
                                   int32_t conv_w_addr,
                                   int32_t conv_bias_addr,
                                   int32_t scalar_addr,
                                   int32_t inv_scalar_addr,
                                   int32_t ones_addr,
                                   int32_t brc_norm_addr,
                                   int32_t reduce_work_addr,
                                   const PrepareAuxAddrs& aux,
                                   __gm__ bfloat16_t* q_ws,
                                   __gm__ bfloat16_t* k_ws,
                                   __gm__ bfloat16_t* value_ws) {
  if (hist_taps > 0 && conv_read < 0) {
    ZeroBf16Rows<3, kD>(raw_win_addr, hist_taps);
  }

  if (is_seq_tail && conv_write >= 0) {
    const int64_t ch = (static_cast<int64_t>(part) * ctx.heads + h) * kD;
    VecTile<bfloat16_t, 3, kD> tail_tile;
    TASSIGN(tail_tile, raw_win_addr + rows * kD * sizeof(bfloat16_t));
    SetWaitFlag<PIPE_V, PIPE_MTE3>(5);
    GmTensor2D<bfloat16_t> g_out(
        a.conv_out + conv_write * 3 * channels + ch,
        GmShape2D(3, kD), GmStride2D(channels));
    TSTORE(g_out, tail_tile);
  }

  Cvt1D<float, bfloat16_t, 67 * kD>(
      win_fp32_addr, raw_win_addr, (rows + 3) * kD, RoundMode::CAST_NONE);
  pipe_barrier(PIPE_V);

  if (wait_acc_mte3) {
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
  }

  VecTile<float, kC, kD, pto::DYNAMIC, kD> acc_tile(rows);
  VecTile<float, kC, kD, pto::DYNAMIC, kD> tmp_tile(rows);
  VecTile<float, kC, kD, pto::DYNAMIC, kD> silu_tile(rows);
  TASSIGN(acc_tile, acc_addr);
  TASSIGN(tmp_tile, tmp_addr);
  TASSIGN(silu_tile, win_fp32_addr);

  // Depthwise Conv1d (4 taps) in exact tap order.
  {
    VecTile<float, kC, kD, pto::DYNAMIC, kD> win_tap(rows);
    VecTile<float, 1, kD> w_tap;
    TASSIGN(win_tap, win_fp32_addr);
    TASSIGN(w_tap, conv_w_addr);
    TCOLEXPANDMUL(acc_tile, win_tap, w_tap);
    pipe_barrier(PIPE_V);
    if (a.bias != nullptr) {
      VecTile<float, 1, kD> bias_row;
      TASSIGN(bias_row, conv_bias_addr);
      TCOLEXPANDADD(acc_tile, acc_tile, bias_row);
      pipe_barrier(PIPE_V);
    }
    for (int32_t tap = 1; tap < 4; ++tap) {
      TASSIGN(win_tap, win_fp32_addr + tap * kD * sizeof(float));
      TASSIGN(w_tap, conv_w_addr + tap * kD * sizeof(float));
      TCOLEXPANDMUL(tmp_tile, win_tap, w_tap);
      pipe_barrier(PIPE_V);
      TADD(acc_tile, acc_tile, tmp_tile);
      pipe_barrier(PIPE_V);
    }
  }

  // Zero-stall fast-path SiLU with async min(acc) check (acc kept intact for
  // rare x < -80 branchless exp(-|x|) fallback).
  VecTile<float, 1, kC> scalar_row64;
  ColTile<8, 1> min1_col;
  VecTile<float, 1, kC> min1_work;
  TASSIGN(scalar_row64, scalar_addr);
  TASSIGN(min1_col, aux.min1_col);
  TASSIGN(min1_work, aux.min1_work);

  TEXPANDS(scalar_row64, 0.0f);
  pipe_barrier(PIPE_V);
  RowMin128Chunked(scalar_addr, acc_addr, reduce_work_addr, rows);
  TROWMIN(min1_col, scalar_row64, min1_work);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);

  TMULS(tmp_tile, acc_tile, -1.0f);
  pipe_barrier(PIPE_V);
  TEXP(tmp_tile, tmp_tile);
  pipe_barrier(PIPE_V);
  TADDS(tmp_tile, tmp_tile, 1.0f);
  pipe_barrier(PIPE_V);
  TDIV(silu_tile, acc_tile, tmp_tile);
  pipe_barrier(PIPE_V);

  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  if (__builtin_expect(min1_col.GetValue(0) < -80.0f, 0)) {
    // Exact branchless exp(-|x|) SiLU: x_pos in silu_tile, x_neg in acc_tile.
    TMAXS(silu_tile, acc_tile, 0.0f);
    pipe_barrier(PIPE_V);
    TMINS(acc_tile, acc_tile, 0.0f);
    pipe_barrier(PIPE_V);
    TSUB(tmp_tile, acc_tile, silu_tile);
    pipe_barrier(PIPE_V);
    TEXP(tmp_tile, tmp_tile);
    TMAXS(acc_tile, acc_tile, -120.0f);
    pipe_barrier(PIPE_V);
    TMULADDDST(silu_tile, acc_tile, tmp_tile);
    pipe_barrier(PIPE_V);
    TADDS(tmp_tile, tmp_tile, 1.0f);
    pipe_barrier(PIPE_V);
    TDIV(silu_tile, silu_tile, tmp_tile);
    pipe_barrier(PIPE_V);
  }

  if (wait_out_mte3) {
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
  }
  Cvt1D<bfloat16_t, float, kC * kD>(
      out_bf_addr, win_fp32_addr, rows * kD, RoundMode::CAST_RINT);
  pipe_barrier(PIPE_V);

  if (part < 2) {
    // Fast-path L2Norm keeping silu_tile intact so rare BF16-overflowing FP32
    // rows can be recovered in fallback without Inf/Inf -> NaN.
    VecTile<float, 1, kC> ones64;
    VecTile<float, 1, kC> inv_row64;
    ColTile<kC, pto::DYNAMIC> inv_col(rows);
    VecTile<float, kC, 8> brc_norm;
    TASSIGN(ones64, ones_addr);
    TASSIGN(inv_row64, inv_scalar_addr);
    TASSIGN(inv_col, inv_scalar_addr);
    TASSIGN(brc_norm, brc_norm_addr);

    Cvt1D<float, bfloat16_t, kC * kD>(
        acc_addr, out_bf_addr, rows * kD, RoundMode::CAST_NONE);
    TEXPANDS(scalar_row64, 0.0f);
    pipe_barrier(PIPE_V);
    TMUL(tmp_tile, acc_tile, acc_tile);
    pipe_barrier(PIPE_V);
    RowSum128Chunked(scalar_addr, tmp_addr, reduce_work_addr, rows);
    TROWMAX(min1_col, scalar_row64, min1_work);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);

    TADDS(scalar_row64, scalar_row64, kNormEps);
    pipe_barrier(PIPE_V);
    TSQRT(scalar_row64, scalar_row64);
    pipe_barrier(PIPE_V);
    TDIV(inv_row64, ones64, scalar_row64);
    pipe_barrier(PIPE_V);
    TROWEXPANDMUL(tmp_tile, acc_tile, inv_col, brc_norm);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if (__builtin_expect(!(min1_col.GetValue(0) <= 0x1p119f), 0)) {
      // Recover finite FP32 SiLU elements that overflowed BF16 (> 0x1.fep127f)
      // before rescaling by 2^-68, avoiding Inf/Inf -> NaN.
      VecTile<uint8_t, kC, 32, pto::DYNAMIC, 32> ovf_mask(rows);
      VecTile<uint32_t, 1, 64> sel_tmp;
      TASSIGN(ovf_mask, reduce_work_addr);
      TASSIGN(sel_tmp, aux.sel_tmp);

      TABS(tmp_tile, silu_tile);
      pipe_barrier(PIPE_V);
      TCMPS(ovf_mask, tmp_tile, 0x1.fep127f, CmpMode::GT);
      pipe_barrier(PIPE_V);
      TSEL(acc_tile, ovf_mask, silu_tile, acc_tile, sel_tmp);
      pipe_barrier(PIPE_V);

      TABS(tmp_tile, acc_tile);
      TEXPANDS(scalar_row64, 0.0f);
      pipe_barrier(PIPE_V);
      RowMax128Chunked(scalar_addr, tmp_addr, reduce_work_addr, rows);

      VecTile<uint8_t, 1, 32> row_mask;
      VecTile<float, 1, kC> eps_vec;
      VecTile<float, 1, kC> scale_vec;
      VecTile<float, 1, kC> zeros64;
      VecTile<float, 1, kC> eps64;
      VecTile<float, 1, kC> scale64;
      ColTile<kC, pto::DYNAMIC> scale_col(rows);
      TASSIGN(row_mask, aux.row_mask);
      TASSIGN(eps_vec, aux.eps_vec);
      TASSIGN(scale_vec, aux.scale_vec);
      TASSIGN(zeros64, aux.zeros64);
      TASSIGN(eps64, aux.eps64);
      TASSIGN(scale64, aux.scale64);
      TASSIGN(scale_col, aux.scale_vec);

      TEXPANDS(zeros64, 0.0f);
      TEXPANDS(eps64, kNormEps);
      TEXPANDS(scale64, 0x1p-68f);
      TCMPS(row_mask, scalar_row64, 0x1p60f, CmpMode::GT);
      pipe_barrier(PIPE_V);
      TSEL(eps_vec, row_mask, zeros64, eps64, sel_tmp);
      pipe_barrier(PIPE_V);
      TSEL(scale_vec, row_mask, scale64, ones64, sel_tmp);
      pipe_barrier(PIPE_V);
      TROWEXPANDMUL(acc_tile, acc_tile, scale_col, brc_norm);
      pipe_barrier(PIPE_V);
      TMUL(tmp_tile, acc_tile, acc_tile);
      TEXPANDS(scalar_row64, 0.0f);
      pipe_barrier(PIPE_V);
      RowSum128Chunked(scalar_addr, tmp_addr, reduce_work_addr, rows);
      TADD(scalar_row64, scalar_row64, eps_vec);
      pipe_barrier(PIPE_V);
      TSQRT(scalar_row64, scalar_row64);
      pipe_barrier(PIPE_V);
      TDIV(inv_row64, ones64, scalar_row64);
      pipe_barrier(PIPE_V);
      TROWEXPANDMUL(tmp_tile, acc_tile, inv_col, brc_norm);
      pipe_barrier(PIPE_V);
    }

    Cvt1D<bfloat16_t, float, kC * kD>(
        out_bf_addr, tmp_addr, rows * kD, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_V);

    if (part == 0) {
      SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
      __gm__ bfloat16_t* dst_q = q_ws +
          (static_cast<int64_t>(h) * ctx.win_tokens + local_start) * kD;
      Store1D<bfloat16_t, kC * kD>(dst_q, out_bf_addr, rows * kD);
    } else {
      if (rows < kC) {
        ZeroBf16Rows<kC, kD>(out_bf_addr + rows * kD * sizeof(bfloat16_t),
                             kC - rows);
      }
      SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
      __gm__ bfloat16_t* dst_k =
          k_ws + (chunk_idx * ctx.heads + h) * (kC * kD);
      Store1DStatic<bfloat16_t, kC * kD>(dst_k, out_bf_addr);
    }
  } else {
    if (rows < kC) {
      ZeroBf16Rows<kC, kD>(out_bf_addr + rows * kD * sizeof(bfloat16_t),
                           kC - rows);
    }
    SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
    __gm__ bfloat16_t* dst_v =
        value_ws + (chunk_idx * ctx.heads + h) * (kC * kD);
    Store1DStatic<bfloat16_t, kC * kD>(dst_v, out_bf_addr);
  }
}
#endif

// ============================================================================
// Stage 0 / 7: State Transpose IO (ssm_in [H,V,K] <-> state [H,K,V] FP32)
// ============================================================================
template <bool Publish>
static AICORE __attribute__((noinline)) void StateIoOpt(const kda_prefill::Args& a,
                              const kda_prefill::TilingData& t,
                              __gm__ float* state_ws) {
#if defined(__DAV_VEC__)
  const int64_t core = get_block_idx() * 2 + get_subblockid();
  const int64_t cores = get_block_num() * 2;
  VecTile<float, 16, 128> src;
  VecTile<float, 128, 16> dst;
  VecTile<float, 16, 128> tmp;
  TASSIGN(src, 0);
  TASSIGN(dst, 8192);
  TASSIGN(tmp, 16384);
  for (int64_t task = core; task < t.batch * t.heads * 8; task += cores) {
    const int64_t b = task / (t.heads * 8);
    const int64_t h = (task / 8) % t.heads;
    const int64_t row = (task % 8) * 16;
    if (a.cu[b] == a.cu[b + 1]) {
      continue;
    }
    if constexpr (Publish) {
      const int64_t slot = a.ssm_write[b];
      if (slot < 0) {
        continue;
      }
      SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
      GmTensor2D<float> src_gm(state_ws + (b * t.heads + h) * 16384 + row * 128,
                               GmShape2D(16, 128), GmStride2D(128));
      TLOAD(src, src_gm);
      SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
      TTRANS(dst, src, tmp);
      pipe_barrier(PIPE_V);
      SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
      GmTensor2D<float> dst_gm(a.ssm_out + (slot * t.heads + h) * 16384 + row,
                               GmShape2D(128, 16), GmStride2D(128));
      TSTORE(dst_gm, dst);
      SetWaitFlag<PIPE_MTE3, PIPE_V>(0);
    } else {
      const int64_t slot = a.ssm_read[b];
      if (slot < 0) {
        TEXPANDS(src, 0.0f);
        pipe_barrier(PIPE_V);
      } else {
        SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
        GmTensor2D<float> src_gm(
            a.ssm_in + (slot * t.heads + h) * 16384 + row * 128,
            GmShape2D(16, 128), GmStride2D(128));
        TLOAD(src, src_gm);
        SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
      }
      TTRANS(dst, src, tmp);
      pipe_barrier(PIPE_V);
      SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
      GmTensor2D<float> dst_gm(state_ws + (b * t.heads + h) * 16384 + row,
                               GmShape2D(128, 16), GmStride2D(128));
      TSTORE(dst_gm, dst);
      SetWaitFlag<PIPE_MTE3, PIPE_V>(0);
    }
  }
  pipe_barrier(PIPE_ALL);
#endif
}

// ============================================================================
// Stage 1: PrepareOpt (All AIVs, 100% Pure PTO-ISA)
// ============================================================================
static AICORE __attribute__((noinline)) void PrepareOpt(const kda_prefill::Args& a,
                              const kda_prefill::TilingData& t,
                              const WindowCtx& ctx,
                              __gm__ bfloat16_t* q_ws,
                              __gm__ bfloat16_t* k_ws,
                              __gm__ bfloat16_t* value_ws,
                              __gm__ float* g_ws,
                              __gm__ float* beta_ws) {
#if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int64_t core = get_block_idx() * 2 + get_subblockid();
  const int64_t cores = get_block_num() * 2;
  const int64_t total_chunks = CountWindowChunks(ctx);
  const int64_t base_tasks = total_chunks * ctx.heads;
  const bool split_parts = base_tasks < cores;
  const int64_t task_count = base_tasks * (split_parts ? 3 : 1);

  const int64_t per_core = task_count / cores;
  const int64_t rem_tasks = task_count % cores;
  const int64_t task_begin =
      core * per_core + (core < rem_tasks ? core : rem_tasks);
  const int64_t task_end = task_begin + per_core + (core < rem_tasks ? 1 : 0);
  if (task_begin >= task_end) {
    pipe_barrier(PIPE_ALL);
    return;
  }

  // Static UB arena (186.3 KB <= 192 KB)
  constexpr int32_t kUbRawWin0    = 0;       // 67 * 128 BF16 = 17152 B -> 17408 B
  constexpr int32_t kUbRawWin1    = 17408;   // 17408 B
  constexpr int32_t kUbWinFp32    = 34816;   // 67 * 128 FP32 = 34304 B
  constexpr int32_t kUbAcc        = 69120;   // 64 * 128 FP32 = 32768 B
  constexpr int32_t kUbTmp        = 101888;  // 64 * 128 FP32 = 32768 B
  constexpr int32_t kUbOutBf0     = 134656;  // 64 * 128 BF16 = 16384 B
  constexpr int32_t kUbOutBf1     = 151040;  // 64 * 128 BF16 = 16384 B
  constexpr int32_t kUbConvWAll   = 167424;  // 3 * 4 * 128 FP32 = 6144 B
  constexpr int32_t kUbConvBAll   = 173568;  // 3 * 128 FP32     = 1536 B
  constexpr int32_t kUbGateBias   = 175104;  // 128 FP32         =  512 B
  constexpr int32_t kUbOnes       = 175616;  // 128 FP32         =  512 B
  constexpr int32_t kUbScalar     = 176128;  // 64 FP32          =  256 B
  constexpr int32_t kUbInvScalar  = 176384;  // 64 FP32          =  256 B
  constexpr int32_t kUbBrcNorm    = 176640;  // 64 * 8 FP32      = 2048 B
  constexpr int32_t kUbBetaBuf    = 178688;  // 64 * 8 FP32      = 2048 B
  constexpr int32_t kUbReduceWork = 180736;  // 32 * 64 FP32     = 8192 B
  constexpr int32_t kUbAuxBase    = 188928;
  constexpr int32_t kUbMin1Col    = kUbAuxBase + 0;     //   32 B
  constexpr int32_t kUbMin1Work   = kUbAuxBase + 32;    //  256 B
  constexpr int32_t kUbSelTmp     = kUbAuxBase + 288;   //  256 B
  constexpr int32_t kUbRowMask    = kUbAuxBase + 544;   //   32 B
  constexpr int32_t kUbEpsVec     = kUbAuxBase + 576;   //  256 B
  constexpr int32_t kUbScaleVec   = kUbAuxBase + 832;   //  256 B
  constexpr int32_t kUbZeros64    = kUbAuxBase + 1088;  //  256 B
  constexpr int32_t kUbEps64      = kUbAuxBase + 1344;  //  256 B
  constexpr int32_t kUbScale64    = kUbAuxBase + 1600;  //  256 B
  constexpr int32_t kUbALogTmp    = kUbAuxBase + 1856;  //   32 B
  static_assert(kUbALogTmp + 32 <= 196608, "PrepareOpt UB exceeds 192 KB");

  const int32_t raw_win_addr[2] = {kUbRawWin0, kUbRawWin1};
  const int32_t out_bf_addr[2] = {kUbOutBf0, kUbOutBf1};
  const PrepareAuxAddrs aux{kUbMin1Col,  kUbMin1Work, kUbSelTmp,
                            kUbRowMask,  kUbEpsVec,   kUbScaleVec,
                            kUbZeros64,  kUbEps64,    kUbScale64};

  {
    VecTile<float, 1, kD> ones128;
    TASSIGN(ones128, kUbOnes);
    TEXPANDS(ones128, 1.0f);
    pipe_barrier(PIPE_V);
  }

  const int64_t channels = static_cast<int64_t>(ctx.heads) * 3 * kD;
  const int64_t gate_stride = static_cast<int64_t>(ctx.heads) * kD;

  int32_t cached_head = -1;
  int32_t cached_part = -1;
  float gate_pre_scale = 1.0f;
  float neg_exp_a_scalar = -1.0f;
  float exp_a2_scalar = 1.0f;
  bool need_scale2 = false;
  bool gate_mte3_pending = false;
  bool out0_mte3_pending = false;
  bool out1_mte3_pending = false;
  bool prev_tail_write = false;

  for (int64_t task = task_begin; task < task_end; ++task) {
    int32_t h = 0;
    int64_t chunk_idx = 0;
    int32_t sel_part = -1;
    if (split_parts) {
      const int64_t logical = task / 3;
      sel_part = static_cast<int32_t>(task % 3);
      h = static_cast<int32_t>(logical / total_chunks);
      chunk_idx = logical % total_chunks;
    } else {
      h = static_cast<int32_t>(task / total_chunks);
      chunk_idx = task % total_chunks;
    }

    int64_t seq = 0, ci = 0, local_start = 0;
    int32_t rows = 0;
    DecodeChunk(ctx, chunk_idx, seq, ci, local_start, rows);
    if (rows <= 0) {
      continue;
    }

    // Reload immutable head weights ONLY on head/part change!
    if (h != cached_head || (split_parts && sel_part != cached_part)) {
      if (gate_mte3_pending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        gate_mte3_pending = false;
      }
      if (out0_mte3_pending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
        out0_mte3_pending = false;
      }
      if (out1_mte3_pending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        out1_mte3_pending = false;
      }
      pipe_barrier(PIPE_ALL);

      const int64_t h_ch = static_cast<int64_t>(h) * kD;
      const int32_t p_lo = split_parts ? sel_part : 0;
      const int32_t p_hi = split_parts ? (sel_part + 1) : 3;
      for (int32_t p = p_lo; p < p_hi; ++p) {
        const int64_t pch = (static_cast<int64_t>(p) * ctx.heads + h) * kD;
        VecTile<bfloat16_t, 4, kD> w_bf;
        TASSIGN(w_bf, kUbOutBf0 + p * 4 * kD * sizeof(bfloat16_t));
        GmTensor2D<bfloat16_t> g_w(a.weight + pch, GmShape2D(4, kD),
                                   GmStride2D(channels));
        TLOAD(w_bf, g_w);
        if (a.bias != nullptr) {
          VecTile<bfloat16_t, 1, kD> b_bf;
          TASSIGN(b_bf, kUbOutBf0 + (12 + p) * kD * sizeof(bfloat16_t));
          GmTensor2D<bfloat16_t> g_b(a.bias + pch, GmShape2D(1, kD),
                                     GmStride2D(kD));
          TLOAD(b_bf, g_b);
        }
      }
      const bool need_gate = (!split_parts || sel_part == 2);
      VecTile<float, 1, kD> gate_bias_tile;
      TASSIGN(gate_bias_tile, kUbGateBias);
      if (need_gate) {
        GmTensor2D<float> g_gb(a.gate_bias + h_ch, GmShape2D(1, kD),
                               GmStride2D(kD));
        TLOAD(gate_bias_tile, g_gb);
      }
      SetWaitFlag<PIPE_MTE2, PIPE_V>(0);

      if (split_parts) {
        Cvt1DStatic<float, bfloat16_t, 4 * kD>(
            kUbConvWAll + sel_part * 4 * kD * sizeof(float),
            kUbOutBf0 + sel_part * 4 * kD * sizeof(bfloat16_t),
            RoundMode::CAST_NONE);
        if (a.bias != nullptr) {
          Cvt1DStatic<float, bfloat16_t, kD>(
              kUbConvBAll + sel_part * kD * sizeof(float),
              kUbOutBf0 + (12 + sel_part) * kD * sizeof(bfloat16_t),
              RoundMode::CAST_NONE);
        }
      } else {
        Cvt1DStatic<float, bfloat16_t, 12 * kD>(
            kUbConvWAll, kUbOutBf0, RoundMode::CAST_NONE);
        if (a.bias != nullptr) {
          Cvt1DStatic<float, bfloat16_t, 3 * kD>(
              kUbConvBAll, kUbOutBf0 + 12 * kD * sizeof(bfloat16_t),
              RoundMode::CAST_NONE);
        }
      }
      if (need_gate) {
        const float a_log_val = a.a_log[h];
        float s_pre = 1.0f;
        float arg = a_log_val;
        float s2_const = 1.0f;
        bool dup_exp = false;
        if (a_log_val > 88.0f) {
          arg = (a_log_val < 176.0f ? a_log_val : 176.0f) * 0.5f;
          dup_exp = true;
        } else if (a_log_val < -87.0f) {
          s_pre = 0x1p-126f;
          arg = a_log_val + 87.33654475055512f;
        } else if (a_log_val < 0.0f) {
          s_pre = 0.5f;
          s2_const = 2.0f;
        }
        gate_pre_scale = s_pre;
        need_scale2 = (dup_exp || s2_const != 1.0f);
        if (s_pre != 1.0f) {
          TMULS(gate_bias_tile, gate_bias_tile, s_pre);
        }
        VecTile<float, 1, 8> a_log_tile;
        TASSIGN(a_log_tile, kUbALogTmp);
        TEXPANDS(a_log_tile, arg);
        pipe_barrier(PIPE_V);
        TEXP(a_log_tile, a_log_tile);
        pipe_barrier(PIPE_V);
        SetWaitFlag<PIPE_V, PIPE_S>(0);
        const float exp_arg = a_log_tile.GetValue(0);
        neg_exp_a_scalar = -exp_arg;
        exp_a2_scalar = dup_exp ? exp_arg : s2_const;
      }
      pipe_barrier(PIPE_V);
      cached_head = h;
      cached_part = sel_part;
    }

    const int64_t seq_begin_global =
        ctx.streaming ? 0 : static_cast<int64_t>(ctx.cu[seq]);
    const int64_t seq_end_global =
        ctx.streaming ? ctx.total_tokens
                      : static_cast<int64_t>(ctx.cu[seq + 1]);
    const int64_t start_global = ctx.win_start + local_start;
    const int64_t end_global = start_global + rows;
    const int64_t conv_read = a.conv_read[seq];
    const int64_t conv_write = a.conv_write[seq];
    const bool is_seq_tail = (end_global == seq_end_global);

    if (!split_parts) {
      int32_t hist_taps[2] = {0, 0};

      // Phase 0 prefetch: Part 0 (Q) into rawWin[0].
      SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
      if (prev_tail_write) {
        SetWaitFlag<PIPE_MTE3, PIPE_MTE2>(5);
        prev_tail_write = false;
      }
      IssueConvWindowLoad(a, ctx, channels, h, 0, seq_begin_global,
                          start_global, rows, conv_read, raw_win_addr[0],
                          hist_taps[0]);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

      // Phase 1 prefetch: Part 1 (K) into rawWin[1].
      IssueConvWindowLoad(a, ctx, channels, h, 1, seq_begin_global,
                          start_global, rows, conv_read, raw_win_addr[1],
                          hist_taps[1]);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

      // Compute Part 0 (Q) -> outBf[0].
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      ComputeConvPart(a, ctx, channels, h, 0, chunk_idx, local_start, rows,
                      hist_taps[0], conv_read, conv_write, is_seq_tail,
                      gate_mte3_pending, out0_mte3_pending, raw_win_addr[0],
                      kUbWinFp32, kUbAcc, kUbTmp, out_bf_addr[0],
                      kUbConvWAll + 0 * 4 * kD * sizeof(float),
                      kUbConvBAll + 0 * kD * sizeof(float), kUbScalar,
                      kUbInvScalar, kUbOnes, kUbBrcNorm, kUbReduceWork, aux,
                      q_ws, k_ws, value_ws);
      gate_mte3_pending = false;
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
      out0_mte3_pending = true;

      // Phase 2 prefetch: Part 2 (V) into rawWin[0].
      SetWaitFlag<PIPE_V, PIPE_MTE2>(2);
      if (is_seq_tail && conv_write >= 0) {
        SetWaitFlag<PIPE_MTE3, PIPE_MTE2>(5);
      }
      IssueConvWindowLoad(a, ctx, channels, h, 2, seq_begin_global,
                          start_global, rows, conv_read, raw_win_addr[0],
                          hist_taps[0]);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

      // Compute Part 1 (K) -> outBf[1].
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
      if (out1_mte3_pending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        out1_mte3_pending = false;
      }
      ComputeConvPart(a, ctx, channels, h, 1, chunk_idx, local_start, rows,
                      hist_taps[1], conv_read, conv_write, is_seq_tail, false,
                      false, raw_win_addr[1], kUbWinFp32, kUbAcc, kUbTmp,
                      out_bf_addr[1],
                      kUbConvWAll + 1 * 4 * kD * sizeof(float),
                      kUbConvBAll + 1 * kD * sizeof(float), kUbScalar,
                      kUbInvScalar, kUbOnes, kUbBrcNorm, kUbReduceWork, aux,
                      q_ws, k_ws, value_ws);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
      out1_mte3_pending = true;

      // Phase 3 prefetch: Gate + Beta into rawWin[1] + kUbBetaBuf.
      SetWaitFlag<PIPE_V, PIPE_MTE2>(3);
      if (is_seq_tail && conv_write >= 0) {
        SetWaitFlag<PIPE_MTE3, PIPE_MTE2>(5);
      }
      {
        VecTile<bfloat16_t, kC, kD, pto::DYNAMIC, kD> gate_bf(rows);
        TASSIGN(gate_bf, raw_win_addr[1]);
        GmTensor2D<bfloat16_t> g_gate(
            a.gate + (start_global * ctx.heads + h) * kD,
            GmShape2D(rows, kD), GmStride2D(gate_stride));
        TLOAD(gate_bf, g_gate);
      }
      if (ctx.heads == 1) {
        VecTile<float, 1, kC, 1, pto::DYNAMIC> beta_tile(rows);
        TASSIGN(beta_tile, kUbBetaBuf);
        GmTensor2D<float> g_beta(a.beta + start_global, GmShape2D(1, rows),
                                 GmStride2D(kC));
        TLOAD(beta_tile, g_beta);
      } else {
        VecTile<float, kC, 8, pto::DYNAMIC, 1> beta_strided(rows);
        TASSIGN(beta_strided, kUbBetaBuf);
        GmTensor2D<float> g_beta(a.beta + start_global * ctx.heads + h,
                                 GmShape2D(rows, 1), GmStride2D(ctx.heads));
        TLOAD(beta_strided, g_beta);
      }
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

      // Compute Part 2 (V) -> outBf[0].
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      ComputeConvPart(a, ctx, channels, h, 2, chunk_idx, local_start, rows,
                      hist_taps[0], conv_read, conv_write, is_seq_tail, false,
                      out0_mte3_pending, raw_win_addr[0], kUbWinFp32, kUbAcc,
                      kUbTmp, out_bf_addr[0],
                      kUbConvWAll + 2 * 4 * kD * sizeof(float),
                      kUbConvBAll + 2 * kD * sizeof(float), kUbScalar,
                      kUbInvScalar, kUbOnes, kUbBrcNorm, kUbReduceWork, aux,
                      q_ws, k_ws, value_ws);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
      out0_mte3_pending = true;
      if (is_seq_tail && conv_write >= 0) {
        prev_tail_write = true;
      }

      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    } else {
      if (gate_mte3_pending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        gate_mte3_pending = false;
      }
      int32_t ht = 0;
      SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
      SetWaitFlag<PIPE_MTE3, PIPE_MTE2>(0);
      IssueConvWindowLoad(a, ctx, channels, h, sel_part, seq_begin_global,
                          start_global, rows, conv_read, raw_win_addr[0], ht);
      SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
      ComputeConvPart(a, ctx, channels, h, sel_part, chunk_idx, local_start,
                      rows, ht, conv_read, conv_write, is_seq_tail, false,
                      false, raw_win_addr[0], kUbWinFp32, kUbAcc, kUbTmp,
                      out_bf_addr[0],
                      kUbConvWAll + sel_part * 4 * kD * sizeof(float),
                      kUbConvBAll + sel_part * kD * sizeof(float), kUbScalar,
                      kUbInvScalar, kUbOnes, kUbBrcNorm, kUbReduceWork, aux,
                      q_ws, k_ws, value_ws);
      SetWaitFlag<PIPE_MTE3, PIPE_V>(0);

      if (sel_part == 2) {
        SetWaitFlag<PIPE_V, PIPE_MTE2>(3);
        {
          VecTile<bfloat16_t, kC, kD, pto::DYNAMIC, kD> gate_bf(rows);
          TASSIGN(gate_bf, raw_win_addr[1]);
          GmTensor2D<bfloat16_t> g_gate(
              a.gate + (start_global * ctx.heads + h) * kD,
              GmShape2D(rows, kD), GmStride2D(gate_stride));
          TLOAD(gate_bf, g_gate);
        }
        if (ctx.heads == 1) {
          VecTile<float, 1, kC, 1, pto::DYNAMIC> beta_tile(rows);
          TASSIGN(beta_tile, kUbBetaBuf);
          GmTensor2D<float> g_beta(a.beta + start_global, GmShape2D(1, rows),
                                   GmStride2D(kC));
          TLOAD(beta_tile, g_beta);
        } else {
          VecTile<float, kC, 8, pto::DYNAMIC, 1> beta_strided(rows);
          TASSIGN(beta_strided, kUbBetaBuf);
          GmTensor2D<float> g_beta(a.beta + start_global * ctx.heads + h,
                                   GmShape2D(rows, 1), GmStride2D(ctx.heads));
          TLOAD(beta_strided, g_beta);
        }
        SetWaitFlag<PIPE_MTE2, PIPE_V>(3);
      }
    }

    // ---- Gate + Beta ----
    if (!split_parts || sel_part == 2) {
      VecTile<float, kC, kD, pto::DYNAMIC, kD> acc_tile(rows);
      VecTile<float, 1, kD> gate_bias_row;
      VecTile<float, 1, kD> ones128;
      TASSIGN(acc_tile, kUbAcc);
      TASSIGN(gate_bias_row, kUbGateBias);
      TASSIGN(ones128, kUbOnes);

      Cvt1D<float, bfloat16_t, kC * kD>(
          kUbAcc, raw_win_addr[1], rows * kD, RoundMode::CAST_NONE);
      pipe_barrier(PIPE_V);
      if (gate_pre_scale != 1.0f) {
        TMULS(acc_tile, acc_tile, gate_pre_scale);
        pipe_barrier(PIPE_V);
      }
      TCOLEXPANDADD(acc_tile, acc_tile, gate_bias_row);
      pipe_barrier(PIPE_V);
      TMULS(acc_tile, acc_tile, neg_exp_a_scalar);
      pipe_barrier(PIPE_V);
      if (need_scale2) {
        TMULS(acc_tile, acc_tile, exp_a2_scalar);
        pipe_barrier(PIPE_V);
      }
      TEXP(acc_tile, acc_tile);
      pipe_barrier(PIPE_V);
      TADDS(acc_tile, acc_tile, 1.0f);
      pipe_barrier(PIPE_V);
      // Match exact reference_910b FP32 rounding: (-5.0 * (1.0 / denom)) * inv_ln2
      TCOLEXPANDDIV(acc_tile, ones128, acc_tile);
      pipe_barrier(PIPE_V);
      TMULS(acc_tile, acc_tile, -5.0f);
      pipe_barrier(PIPE_V);
      TMULS(acc_tile, acc_tile, kGateInvLn2);
      pipe_barrier(PIPE_V);

      // Exact sequential prefix sum (bit-identical to reference_910b).
      VecTile<float, 1, kD> prev_row;
      VecTile<float, 1, kD> cur_row;
      for (int32_t r = 1; r < rows; ++r) {
        TASSIGN(prev_row, kUbAcc + (r - 1) * kD * sizeof(float));
        TASSIGN(cur_row, kUbAcc + r * kD * sizeof(float));
        TADD(cur_row, prev_row, cur_row);
        pipe_barrier(PIPE_V);
      }

      SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
      Store1D<float, kC * kD>(
          g_ws + (static_cast<int64_t>(h) * ctx.win_tokens + local_start) * kD,
          kUbAcc, rows * kD);
      if (ctx.heads == 1) {
        VecTile<float, 1, kC, 1, pto::DYNAMIC> beta_tile(rows);
        TASSIGN(beta_tile, kUbBetaBuf);
        GmTensor2D<float> beta_gm(
            beta_ws + static_cast<int64_t>(h) * ctx.win_tokens + local_start,
            GmShape2D(1, rows), GmStride2D(kC));
        TSTORE(beta_gm, beta_tile);
      } else {
        VecTile<float, kC, 8, pto::DYNAMIC, 1> beta_strided(rows);
        TASSIGN(beta_strided, kUbBetaBuf);
        GmTensor2D<float> beta_gm(
            beta_ws + static_cast<int64_t>(h) * ctx.win_tokens + local_start,
            GmShape2D(rows, 1), GmStride2D(1));
        TSTORE(beta_gm, beta_strided);
      }
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
      gate_mte3_pending = true;
    }
  }
  if (gate_mte3_pending) {
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
  }
  if (out0_mte3_pending) {
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
  }
  if (out1_mte3_pending) {
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
  }
  pipe_barrier(PIPE_ALL);
#endif
}

// ============================================================================
// Stage 2: Fused Cube+Vec KKT + Aqk (100% Pure PTO-ISA)
// ============================================================================
constexpr int32_t kKktInReady = 0;
constexpr int32_t kKktOutReady = 1;

constexpr uint64_t kKktSlotBytes = 88 * 1024;
constexpr uint64_t kKktOffKL0    = 0;       // 32 * 128 BF16 =  8 KB
constexpr uint64_t kKktOffQL0    = 8192;    // 32 * 128 BF16 =  8 KB
constexpr uint64_t kKktOffKR0    = 16384;   // 32 * 128 BF16 =  8 KB
constexpr uint64_t kKktOffKL1X   = 24576;   // 32 * 128 BF16 =  8 KB
constexpr uint64_t kKktOffQL1X   = 32768;   // 32 * 128 BF16 =  8 KB
constexpr uint64_t kKktOffKR1X   = 40960;   // 32 * 128 BF16 =  8 KB
constexpr uint64_t kKktOffKL1    = 49152;   // 32 * 128 BF16 =  8 KB
constexpr uint64_t kKktOffQL1    = 57344;   // 32 * 128 BF16 =  8 KB
constexpr uint64_t kKktOffKR1D   = 65536;   // 32 * 128 BF16 =  8 KB
constexpr uint64_t kKktOffQkOut  = 73728;   // 64 * 64  FP32 = 16 KB -> 88 KB
static_assert(kKktOffQkOut + 16384 == kKktSlotBytes);
static_assert(2 * kKktSlotBytes <= kStageWsPerCoreBytes);

#if defined(__DAV_VEC__)
AICORE inline void FinalizeAqkSlot(__gm__ uint8_t* core_ws,
                                   __gm__ bfloat16_t* aqk_ws,
                                   int32_t vid,
                                   int64_t prev_pid,
                                   int32_t prev_valid,
                                   uint64_t slot,
                                   bool& aqk_mte3_pending,
                                   int32_t qk_fp_addr,
                                   int32_t qk_bf_addr,
                                   int32_t zeros_8k_addr,
                                   int32_t mask_1d_addr,
                                   int32_t sel_tmp_addr) {
  __gm__ float* qk_src = reinterpret_cast<__gm__ float*>(
      core_ws + slot * kKktSlotBytes + kKktOffQkOut);
  __gm__ bfloat16_t* aqk_dst =
      aqk_ws + prev_pid * (kC * kC) + vid * (32 * 64);
  const int32_t my_rows = prev_valid - vid * 32;
  VecTile<bfloat16_t, 32, 64> qk_bf;
  TASSIGN(qk_bf, qk_bf_addr);
  if (my_rows <= 0) {
    if (aqk_mte3_pending) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      aqk_mte3_pending = false;
    }
    ZeroBf16Rows<32, 64>(qk_bf_addr, 32);
  } else {
    VecTile<float, 32, 64> qk_fp;
    VecTile<float, 1, 2048> qk_1d;
    VecTile<float, 1, 2048> zeros_1d;
    VecTile<uint8_t, 1, 256> mask_1d;
    VecTile<uint32_t, 1, 64> sel_tmp;
    TASSIGN(qk_fp, qk_fp_addr);
    TASSIGN(qk_1d, qk_fp_addr);
    TASSIGN(zeros_1d, zeros_8k_addr);
    TASSIGN(mask_1d, mask_1d_addr);
    TASSIGN(sel_tmp, sel_tmp_addr);

    SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
    Load1DStatic<float, 32 * 64>(qk_fp_addr, qk_src + vid * (32 * 64));
    SetWaitFlag<PIPE_MTE2, PIPE_V>(0);

    // 1-instruction NaN/Inf-safe strict upper-triangle zeroing via TSEL!
    TSEL(qk_1d, mask_1d, qk_1d, zeros_1d, sel_tmp);
    pipe_barrier(PIPE_V);
    if (my_rows < 32) {
      ZeroF32Rows<32, 64>(qk_fp_addr + my_rows * 64 * sizeof(float),
                          32 - my_rows);
    }
    TMULS(qk_fp, qk_fp, kScale);
    pipe_barrier(PIPE_V);
    if (aqk_mte3_pending) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      aqk_mte3_pending = false;
    }
    Cvt1DStatic<bfloat16_t, float, 32 * 64>(
        qk_bf_addr, qk_fp_addr, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_V);
  }
  SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
  Store1DStatic<bfloat16_t, 32 * 64>(aqk_dst, qk_bf_addr);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
  aqk_mte3_pending = true;
}
#endif

static AICORE __attribute__((noinline)) void KktAqkCubeOpt(const WindowCtx& ctx,
                                 __gm__ bfloat16_t* q_ws,
                                 __gm__ bfloat16_t* k_ws,
                                 __gm__ float* g_ws,
                                 __gm__ float* lower_ws,
                                 __gm__ bfloat16_t* aqk_ws,
                                 __gm__ uint8_t* stage_ws) {
  const int64_t cid = get_block_idx();
  const int64_t block_num = get_block_num();
  const int64_t total_chunks = CountWindowChunks(ctx);
  const int64_t total_work = total_chunks * ctx.heads;

  __gm__ uint8_t* core_ws = stage_ws + cid * kStageWsPerCoreBytes;

#if defined(__DAV_CUBE__)
  constexpr int32_t kL1SlotBytes = 73728;
  constexpr int32_t kL0CSlotBytes = 24576;

  MatL1<bfloat16_t, 32, 128> kl0_l1[2], ql0_l1[2], kr0_l1[2];
  MatL1<bfloat16_t, 32, 128> kl1x_l1[2], ql1x_l1[2], kr1x_l1[2];
  MatL1<bfloat16_t, 32, 128> kl1_l1[2], ql1_l1[2], kr1d_l1[2];
  pto::TileAcc<float, 32, 32, 32, 32> acc_kk0[2], acc_qk0[2];
  pto::TileAcc<float, 32, 32, 32, 32> acc_kk1x[2], acc_qk1x[2];
  pto::TileAcc<float, 32, 32, 32, 32> acc_kk1d[2], acc_qk1d[2];
  for (int s = 0; s < 2; ++s) {
    const int32_t l1b = s * kL1SlotBytes;
    TASSIGN(kl0_l1[s],  l1b + 0);
    TASSIGN(ql0_l1[s],  l1b + 8192);
    TASSIGN(kr0_l1[s],  l1b + 16384);
    TASSIGN(kl1x_l1[s], l1b + 24576);
    TASSIGN(ql1x_l1[s], l1b + 32768);
    TASSIGN(kr1x_l1[s], l1b + 40960);
    TASSIGN(kl1_l1[s],  l1b + 49152);
    TASSIGN(ql1_l1[s],  l1b + 57344);
    TASSIGN(kr1d_l1[s], l1b + 65536);

    const int32_t cb = s * kL0CSlotBytes;
    TASSIGN(acc_kk0[s],  cb + 0);
    TASSIGN(acc_qk0[s],  cb + 4096);
    TASSIGN(acc_kk1x[s], cb + 8192);
    TASSIGN(acc_qk1x[s], cb + 12288);
    TASSIGN(acc_kk1d[s], cb + 16384);
    TASSIGN(acc_qk1d[s], cb + 20480);
  }

  MatL0A<bfloat16_t, 32, 128> l0a_kl0, l0a_ql0, l0a_kl1x, l0a_ql1x, l0a_kl1, l0a_ql1;
  MatL0B<bfloat16_t, 128, 32> l0b_kr0, l0b_kr1x, l0b_kr1d;
  TASSIGN(l0a_kl0,  0);
  TASSIGN(l0a_ql0,  8192);
  TASSIGN(l0a_kl1x, 16384);
  TASSIGN(l0a_ql1x, 24576);
  TASSIGN(l0a_kl1,  32768);
  TASSIGN(l0a_ql1,  40960);
  TASSIGN(l0b_kr0,  0);
  TASSIGN(l0b_kr1x, 8192);
  TASSIGN(l0b_kr1d, 16384);

  int64_t iter = 0;
  for (int64_t pid = cid; pid < total_work; pid += block_num, ++iter) {
    const int64_t chunk_idx = pid / ctx.heads;
    int64_t seq = 0, ci = 0, local_start = 0;
    int32_t valid = 0;
    DecodeChunk(ctx, chunk_idx, seq, ci, local_start, valid);

    const uint64_t slot = static_cast<uint64_t>(iter & 1);
    const event_t ev_l1 = slot ? EVENT_ID1 : EVENT_ID0;
    const event_t ev_fix = slot ? EVENT_ID3 : EVENT_ID2;
    __gm__ uint8_t* sb = core_ws + slot * kKktSlotBytes;

    if (iter >= 2) {
      wait_flag(PIPE_MTE1, PIPE_MTE2, ev_l1);
    }
    wait_flag_dev(kKktInReady);

    {
      GmTensor2D<bfloat16_t> g_kl0(reinterpret_cast<__gm__ bfloat16_t*>(sb + kKktOffKL0),
                                   GmShape2D(32, 128), GmStride2D(128));
      GmTensor2D<bfloat16_t> g_ql0(reinterpret_cast<__gm__ bfloat16_t*>(sb + kKktOffQL0),
                                   GmShape2D(32, 128), GmStride2D(128));
      GmTensor2D<bfloat16_t> g_kr0(reinterpret_cast<__gm__ bfloat16_t*>(sb + kKktOffKR0),
                                   GmShape2D(32, 128), GmStride2D(128));
      TLOAD(kl0_l1[slot], g_kl0);
      TLOAD(ql0_l1[slot], g_ql0);
      TLOAD(kr0_l1[slot], g_kr0);
    }
    if (valid > 32) {
      GmTensor2D<bfloat16_t> g_kl1x(reinterpret_cast<__gm__ bfloat16_t*>(sb + kKktOffKL1X),
                                    GmShape2D(32, 128), GmStride2D(128));
      GmTensor2D<bfloat16_t> g_ql1x(reinterpret_cast<__gm__ bfloat16_t*>(sb + kKktOffQL1X),
                                    GmShape2D(32, 128), GmStride2D(128));
      GmTensor2D<bfloat16_t> g_kr1x(reinterpret_cast<__gm__ bfloat16_t*>(sb + kKktOffKR1X),
                                    GmShape2D(32, 128), GmStride2D(128));
      GmTensor2D<bfloat16_t> g_kl1(reinterpret_cast<__gm__ bfloat16_t*>(sb + kKktOffKL1),
                                   GmShape2D(32, 128), GmStride2D(128));
      GmTensor2D<bfloat16_t> g_ql1(reinterpret_cast<__gm__ bfloat16_t*>(sb + kKktOffQL1),
                                   GmShape2D(32, 128), GmStride2D(128));
      GmTensor2D<bfloat16_t> g_kr1d(reinterpret_cast<__gm__ bfloat16_t*>(sb + kKktOffKR1D),
                                    GmShape2D(32, 128), GmStride2D(128));
      TLOAD(kl1x_l1[slot], g_kl1x);
      TLOAD(ql1x_l1[slot], g_ql1x);
      TLOAD(kr1x_l1[slot], g_kr1x);
      TLOAD(kl1_l1[slot],  g_kl1);
      TLOAD(ql1_l1[slot],  g_ql1);
      TLOAD(kr1d_l1[slot], g_kr1d);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, ev_l1);

    wait_flag(PIPE_MTE2, PIPE_MTE1, ev_l1);
    if (iter >= 1) {
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    }
    TEXTRACT(l0a_kl0, kl0_l1[slot], 0, 0);
    TEXTRACT(l0a_ql0, ql0_l1[slot], 0, 0);
    {
      MatL1ZN<bfloat16_t, 128, 32> kr0_t;
      TRESHAPE(kr0_t, kr0_l1[slot]);
      TEXTRACT(l0b_kr0, kr0_t, 0, 0);
    }
    if (valid > 32) {
      TEXTRACT(l0a_kl1x, kl1x_l1[slot], 0, 0);
      TEXTRACT(l0a_ql1x, ql1x_l1[slot], 0, 0);
      TEXTRACT(l0a_kl1,  kl1_l1[slot],  0, 0);
      TEXTRACT(l0a_ql1,  ql1_l1[slot],  0, 0);
      MatL1ZN<bfloat16_t, 128, 32> kr1x_t, kr1d_t;
      TRESHAPE(kr1x_t, kr1x_l1[slot]);
      TEXTRACT(l0b_kr1x, kr1x_t, 0, 0);
      TRESHAPE(kr1d_t, kr1d_l1[slot]);
      TEXTRACT(l0b_kr1d, kr1d_t, 0, 0);
    }
    set_flag(PIPE_MTE1, PIPE_MTE2, ev_l1);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
    if (iter >= 2) {
      wait_flag(PIPE_FIX, PIPE_M, ev_fix);
    }
    TMATMUL(acc_kk0[slot], l0a_kl0, l0b_kr0);
    TMATMUL(acc_qk0[slot], l0a_ql0, l0b_kr0);
    if (valid > 32) {
      TMATMUL(acc_kk1x[slot], l0a_kl1x, l0b_kr1x);
      TMATMUL(acc_kk1d[slot], l0a_kl1,  l0b_kr1d);
      TMATMUL(acc_qk1x[slot], l0a_ql1x, l0b_kr1x);
      TMATMUL(acc_qk1d[slot], l0a_ql1,  l0b_kr1d);
    }
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    set_flag(PIPE_M, PIPE_FIX, ev_fix);

    __gm__ float* low_dst = lower_ws + pid * (kC * kC);
    __gm__ float* qk_dst = reinterpret_cast<__gm__ float*>(sb + kKktOffQkOut);
    wait_flag(PIPE_M, PIPE_FIX, ev_fix);
    {
      GmTensor2D<float> out_kk0(low_dst, GmShape2D(32, 32), GmStride2D(64));
      GmTensor2D<float> out_qk0(qk_dst, GmShape2D(32, 32), GmStride2D(64));
      TSTORE(out_kk0, acc_kk0[slot]);
      TSTORE(out_qk0, acc_qk0[slot]);
    }
    if (valid > 32) {
      GmTensor2D<float> out_kk1x(low_dst + 32 * 64, GmShape2D(32, 32), GmStride2D(64));
      GmTensor2D<float> out_kk1d(low_dst + 32 * 64 + 32, GmShape2D(32, 32), GmStride2D(64));
      GmTensor2D<float> out_qk1x(qk_dst + 32 * 64, GmShape2D(32, 32), GmStride2D(64));
      GmTensor2D<float> out_qk1d(qk_dst + 32 * 64 + 32, GmShape2D(32, 32), GmStride2D(64));
      TSTORE(out_kk1x, acc_kk1x[slot]);
      TSTORE(out_kk1d, acc_kk1d[slot]);
      TSTORE(out_qk1x, acc_qk1x[slot]);
      TSTORE(out_qk1d, acc_qk1d[slot]);
    }
    SetCrossFlag<PIPE_FIX>(kKktOutReady);
    set_flag(PIPE_FIX, PIPE_M, ev_fix);
  }
  if (iter >= 1) {
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    const event_t e0 = ((iter - 1) & 1) ? EVENT_ID1 : EVENT_ID0;
    const event_t f0 = ((iter - 1) & 1) ? EVENT_ID3 : EVENT_ID2;
    wait_flag(PIPE_MTE1, PIPE_MTE2, e0);
    wait_flag(PIPE_FIX, PIPE_M, f0);
  }
  if (iter >= 2) {
    const event_t e1 = ((iter - 2) & 1) ? EVENT_ID1 : EVENT_ID0;
    const event_t f1 = ((iter - 2) & 1) ? EVENT_ID3 : EVENT_ID2;
    wait_flag(PIPE_MTE1, PIPE_MTE2, e1);
    wait_flag(PIPE_FIX, PIPE_M, f1);
  }
  pipe_barrier(PIPE_ALL);
#endif

#if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int32_t vid = get_subblockid();

  // Disjoint MTE2-in / MTE3-out + 8 KB TSEL zeros UB layout (146.8 KB <= 192 KB)
  constexpr int32_t kUbPivot    = 0;       // 128 FP32       =   512 B
  constexpr int32_t kUbPiv32    = 512;     // 128 FP32       =   512 B
  constexpr int32_t kUbG0Row0   = 1024;    // 128 FP32       =   512 B
  constexpr int32_t kUbG0Fp     = 2048;    // 16 * 128 FP32  =  8192 B
  constexpr int32_t kUbK0Fp     = 10240;   // 16 * 128 FP32  =  8192 B
  constexpr int32_t kUbG1Fp     = 18432;   // 16 * 128 FP32  =  8192 B
  constexpr int32_t kUbK1Fp     = 26624;   // 16 * 128 FP32  =  8192 B
  constexpr int32_t kUbQFp      = 34816;   // 16 * 128 FP32  =  8192 B
  constexpr int32_t kUbDecay0   = 43008;   // 16 * 128 FP32  =  8192 B
  constexpr int32_t kUbDecay1   = 51200;   // 16 * 128 FP32  =  8192 B
  constexpr int32_t kUbDecay2   = 59392;   // 16 * 128 FP32  =  8192 B
  constexpr int32_t kUbProd0    = 67584;   // 16 * 128 FP32  =  8192 B
  constexpr int32_t kUbProd1    = 75776;   // 16 * 128 FP32  =  8192 B
  constexpr int32_t kUbKInBf    = 83968;   // 16 * 128 BF16  =  4096 B
  constexpr int32_t kUbQInBf    = 88064;   // 16 * 128 BF16  =  4096 B
  constexpr int32_t kUbKL0Bf    = 92160;   // 16 * 128 BF16  =  4096 B
  constexpr int32_t kUbQL0Bf    = 96256;   // 16 * 128 BF16  =  4096 B
  constexpr int32_t kUbKR0Bf    = 100352;  // 16 * 128 BF16  =  4096 B
  constexpr int32_t kUbKL1Xbf   = 104448;  // 16 * 128 BF16  =  4096 B
  constexpr int32_t kUbQL1Xbf   = 108544;  // 16 * 128 BF16  =  4096 B
  constexpr int32_t kUbKR1Xbf   = 112640;  // 16 * 128 BF16  =  4096 B
  constexpr int32_t kUbKL1Bf    = 116736;  // 16 * 128 BF16  =  4096 B
  constexpr int32_t kUbQL1Bf    = 120832;  // 16 * 128 BF16  =  4096 B
  constexpr int32_t kUbKR1Dbf   = 124928;  // 16 * 128 BF16  =  4096 B
  constexpr int32_t kUbQkFp     = 129024;  // 32 * 64 FP32   =  8192 B
  constexpr int32_t kUbQkBf     = 137216;  // 32 * 64 BF16   =  4096 B
  constexpr int32_t kUbZeros8k  = 141312;  // 32 * 64 FP32   =  8192 B
  constexpr int32_t kUbAqkMask  = 149504;  // 1 * 256 uint8  =   256 B
  constexpr int32_t kUbSelTmp   = 149760;  // 1 * 64 uint32  =   256 B
  constexpr int32_t kUbSpanCol  = 150016;  // 8 FP32         =    32 B
  constexpr int32_t kUbSpanWork = 150048;  // 64 FP32        =   256 B
  static_assert(kUbSpanWork + 256 <= 196608, "KktAqkCubeOpt UB exceeds 192 KB");

  // Precompute causal lower-triangular mask for vid's 32x64 slice via TTRI + TCMPS!
  {
    VecTile<float, 32, 64> tri_32x64;
    VecTile<float, 1, 2048> tri_1d;
    VecTile<float, 1, 2048> zeros_1d;
    VecTile<uint8_t, 1, 256> mask_1d;
    TASSIGN(tri_32x64, kUbQkFp);
    TASSIGN(tri_1d, kUbQkFp);
    TASSIGN(zeros_1d, kUbZeros8k);
    TASSIGN(mask_1d, kUbAqkMask);
    TTRI<decltype(tri_32x64), 0>(tri_32x64, vid * 32);
    TEXPANDS(zeros_1d, 0.0f);
    pipe_barrier(PIPE_V);
    TCMPS(mask_1d, tri_1d, 0.5f, CmpMode::GT);
    pipe_barrier(PIPE_V);
  }

  const float kLn2 = 0.6931471805599453f;
  const float kMaxExp = 120.0f * kLn2;
  const float kMinExp = -104.0f;

  int64_t slot_pid[2] = {0, 0};
  int32_t slot_valid[2] = {0, 0};
  bool band_mte3_pending = false;
  bool aqk_mte3_pending = false;
  int64_t iter = 0;

  VecTile<float, 1, kD> pivot_row;
  VecTile<float, 1, kD> piv32_row;
  VecTile<float, 1, kD> g0_row0;
  TASSIGN(pivot_row, kUbPivot);
  TASSIGN(piv32_row, kUbPiv32);
  TASSIGN(g0_row0, kUbG0Row0);

  for (int64_t pid = cid; pid < total_work; pid += block_num, ++iter) {
    const int32_t h = static_cast<int32_t>(pid % ctx.heads);
    const int64_t chunk_idx = pid / ctx.heads;
    int64_t seq = 0, ci = 0, local_start = 0;
    int32_t valid = 0;
    DecodeChunk(ctx, chunk_idx, seq, ci, local_start, valid);

    const uint64_t slot = static_cast<uint64_t>(iter & 1);
    if (iter >= 2) {
      wait_flag_dev(kKktOutReady);
      FinalizeAqkSlot(core_ws, aqk_ws, vid, slot_pid[slot], slot_valid[slot],
                      slot, aqk_mte3_pending, kUbQkFp, kUbQkBf, kUbZeros8k,
                      kUbAqkMask, kUbSelTmp);
    }

    __gm__ uint8_t* sb = core_ws + slot * kKktSlotBytes;
    const int64_t hbase =
        (static_cast<int64_t>(h) * ctx.win_tokens + local_start) * kD;

    // ---- Band 0: vid 0 owns [0..15], vid 1 owns [16..31]; keep g0Fp & k0Fp! ----
    {
      const int32_t end0 = valid < 32 ? valid : 32;
      const int32_t piv0 = end0 / 2;
      const int32_t r0 = vid * 16;
      int32_t n0 = end0 - r0;
      if (n0 < 0) n0 = 0;
      if (n0 > 16) n0 = 16;

      if (n0 > 0) {
        VecTile<float, 16, kD, pto::DYNAMIC, kD> g0_tile(n0);
        VecTile<float, 16, kD, pto::DYNAMIC, kD> k0_tile(n0);
        VecTile<float, 16, kD, pto::DYNAMIC, kD> q_tile(n0);
        VecTile<float, 16, kD, pto::DYNAMIC, kD> d0_tile(n0);
        VecTile<float, 16, kD, pto::DYNAMIC, kD> d1_tile(n0);
        VecTile<float, 16, kD, pto::DYNAMIC, kD> p0_tile(n0);
        VecTile<float, 16, kD, pto::DYNAMIC, kD> p1_tile(n0);
        VecTile<bfloat16_t, 16, kD, pto::DYNAMIC, kD> k_in(n0);
        VecTile<bfloat16_t, 16, kD, pto::DYNAMIC, kD> q_in(n0);
        VecTile<bfloat16_t, 16, kD, pto::DYNAMIC, kD> kl0_bf(n0);
        VecTile<bfloat16_t, 16, kD, pto::DYNAMIC, kD> ql0_bf(n0);
        VecTile<bfloat16_t, 16, kD, pto::DYNAMIC, kD> kr0_bf(n0);
        TASSIGN(g0_tile, kUbG0Fp);
        TASSIGN(k0_tile, kUbK0Fp);
        TASSIGN(q_tile,  kUbQFp);
        TASSIGN(d0_tile, kUbDecay0);
        TASSIGN(d1_tile, kUbDecay1);
        TASSIGN(p0_tile, kUbProd0);
        TASSIGN(p1_tile, kUbProd1);
        TASSIGN(k_in,    kUbKInBf);
        TASSIGN(q_in,    kUbQInBf);
        TASSIGN(kl0_bf,  kUbKL0Bf);
        TASSIGN(ql0_bf,  kUbQL0Bf);
        TASSIGN(kr0_bf,  kUbKR0Bf);

        SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
        Load1DStatic<float, kD>(kUbPivot, g_ws + hbase + piv0 * kD);
        Load1D<float, 16 * kD>(kUbG0Fp, g_ws + hbase + r0 * kD, n0 * kD);
        Load1D<bfloat16_t, 16 * kD>(kUbKInBf, k_ws + pid * (kC * kD) + r0 * kD, n0 * kD);
        Load1D<bfloat16_t, 16 * kD>(kUbQInBf, q_ws + hbase + r0 * kD, n0 * kD);
        SetWaitFlag<PIPE_MTE2, PIPE_V>(0);

        Cvt1D<float, bfloat16_t, 16 * kD>(kUbK0Fp, kUbKInBf, n0 * kD, RoundMode::CAST_NONE);
        Cvt1D<float, bfloat16_t, 16 * kD>(kUbQFp,  kUbQInBf, n0 * kD, RoundMode::CAST_NONE);
        TCOLEXPANDSUB(d0_tile, g0_tile,   pivot_row);
        TCOLEXPANDSUB(d1_tile, pivot_row, g0_tile);
        pipe_barrier(PIPE_V);

        TMULS(d0_tile, d0_tile, kLn2);
        TMULS(d1_tile, d1_tile, kLn2);
        pipe_barrier(PIPE_V);
        TMINS(d0_tile, d0_tile, kMaxExp);
        TMINS(d1_tile, d1_tile, kMaxExp);
        pipe_barrier(PIPE_V);
        TMAXS(d0_tile, d0_tile, kMinExp);
        TMAXS(d1_tile, d1_tile, kMinExp);
        pipe_barrier(PIPE_V);
        TEXP(d0_tile, d0_tile);
        TEXP(d1_tile, d1_tile);
        pipe_barrier(PIPE_V);

        TMUL(p0_tile, k0_tile, d0_tile);
        TMUL(q_tile,  q_tile,  d0_tile);
        TMUL(p1_tile, k0_tile, d1_tile);
        pipe_barrier(PIPE_V);

        if (band_mte3_pending) {
          wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
          band_mte3_pending = false;
        }
        Cvt1D<bfloat16_t, float, 16 * kD>(kUbKL0Bf, kUbProd0, n0 * kD, RoundMode::CAST_RINT);
        Cvt1D<bfloat16_t, float, 16 * kD>(kUbQL0Bf, kUbQFp,   n0 * kD, RoundMode::CAST_RINT);
        Cvt1D<bfloat16_t, float, 16 * kD>(kUbKR0Bf, kUbProd1, n0 * kD, RoundMode::CAST_RINT);
        pipe_barrier(PIPE_V);

        if (n0 < 16) {
          ZeroBf16Rows<16, kD>(kUbKL0Bf + n0 * kD * sizeof(bfloat16_t), 16 - n0);
          ZeroBf16Rows<16, kD>(kUbQL0Bf + n0 * kD * sizeof(bfloat16_t), 16 - n0);
          ZeroBf16Rows<16, kD>(kUbKR0Bf + n0 * kD * sizeof(bfloat16_t), 16 - n0);
        }
      } else {
        if (band_mte3_pending) {
          wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
          band_mte3_pending = false;
        }
        ZeroBf16Rows<16, kD>(kUbKL0Bf, 16);
        ZeroBf16Rows<16, kD>(kUbQL0Bf, 16);
        ZeroBf16Rows<16, kD>(kUbKR0Bf, 16);
      }

      SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
      Store1DStatic<bfloat16_t, 16 * kD>(reinterpret_cast<__gm__ bfloat16_t*>(sb + kKktOffKL0) + r0 * kD, kUbKL0Bf);
      Store1DStatic<bfloat16_t, 16 * kD>(reinterpret_cast<__gm__ bfloat16_t*>(sb + kKktOffQL0) + r0 * kD, kUbQL0Bf);
      Store1DStatic<bfloat16_t, 16 * kD>(reinterpret_cast<__gm__ bfloat16_t*>(sb + kKktOffKR0) + r0 * kD, kUbKR0Bf);
    }

    // ---- Band 1 (valid > 32): adaptive piv1 vs boundary pivot row 32 ----
    if (valid > 32) {
      const int32_t piv1 = 32 + (valid - 32) / 2;
      const int32_t lr0 = 32 + vid * 16;
      int32_t ln = valid - lr0;
      if (ln < 0) ln = 0;
      if (ln > 16) ln = 16;

      SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
      Load1DStatic<float, kD>(kUbPivot,  g_ws + hbase + piv1 * kD);
      Load1DStatic<float, kD>(kUbPiv32,  g_ws + hbase + 32 * kD);
      Load1DStatic<float, kD>(kUbG0Row0, g_ws + hbase);
      if (ln > 0) {
        Load1D<float, 16 * kD>(kUbG1Fp, g_ws + hbase + lr0 * kD, ln * kD);
        Load1D<bfloat16_t, 16 * kD>(kUbKInBf, k_ws + pid * (kC * kD) + lr0 * kD, ln * kD);
        Load1D<bfloat16_t, 16 * kD>(kUbQInBf, q_ws + hbase + lr0 * kD, ln * kD);
      }
      SetWaitFlag<PIPE_MTE2, PIPE_V>(0);

      // Both sub-blocks evaluate identical g[piv1] - g[0] span.
      bool use_piv32 = false;
      {
        VecTile<float, 1, kD> span_row;
        VecTile<float, 1, 64> span_work;
        ColTile<8, 1> span_col;
        TASSIGN(span_row,  kUbDecay0);
        TASSIGN(span_work, kUbSpanWork);
        TASSIGN(span_col,  kUbSpanCol);
        TSUB(span_row, pivot_row, g0_row0);
        pipe_barrier(PIPE_V);
        TROWMIN(span_col, span_row, span_work);
        SetWaitFlag<PIPE_V, PIPE_S>(0);
        use_piv32 = !(span_col.GetValue(0) >= -60.0f);
        SetWaitFlag<PIPE_S, PIPE_V>(0);
      }

      VecTile<float, 16, kD> g0_full, k0_full, d0_full, p0_full;
      TASSIGN(g0_full, kUbG0Fp);
      TASSIGN(k0_full, kUbK0Fp);
      TASSIGN(d0_full, kUbDecay0);
      TASSIGN(p0_full, kUbProd0);

      if (!use_piv32) {
        TCOLEXPANDSUB(d0_full, pivot_row, g0_full);
        pipe_barrier(PIPE_V);
        TMULS(d0_full, d0_full, kLn2);
        pipe_barrier(PIPE_V);
        TMINS(d0_full, d0_full, kMaxExp);
        pipe_barrier(PIPE_V);
        TMAXS(d0_full, d0_full, kMinExp);
        pipe_barrier(PIPE_V);
        TEXP(d0_full, d0_full);
        pipe_barrier(PIPE_V);
        TMUL(p0_full, k0_full, d0_full);
        pipe_barrier(PIPE_V);
        Cvt1DStatic<bfloat16_t, float, 16 * kD>(kUbKR1Xbf, kUbProd0, RoundMode::CAST_RINT);
        pipe_barrier(PIPE_V);

        if (ln > 0) {
          VecTile<float, 16, kD, pto::DYNAMIC, kD> g1_tile(ln), k1_tile(ln), q_tile(ln);
          VecTile<float, 16, kD, pto::DYNAMIC, kD> d1_tile(ln), d2_tile(ln), p1_tile(ln);
          TASSIGN(g1_tile, kUbG1Fp);
          TASSIGN(k1_tile, kUbK1Fp);
          TASSIGN(q_tile,  kUbQFp);
          TASSIGN(d1_tile, kUbDecay1);
          TASSIGN(d2_tile, kUbDecay2);
          TASSIGN(p1_tile, kUbProd1);

          Cvt1D<float, bfloat16_t, 16 * kD>(kUbK1Fp, kUbKInBf, ln * kD, RoundMode::CAST_NONE);
          Cvt1D<float, bfloat16_t, 16 * kD>(kUbQFp,  kUbQInBf, ln * kD, RoundMode::CAST_NONE);
          TCOLEXPANDSUB(d1_tile, g1_tile,   pivot_row);
          TCOLEXPANDSUB(d2_tile, pivot_row, g1_tile);
          pipe_barrier(PIPE_V);

          TMULS(d1_tile, d1_tile, kLn2);
          TMULS(d2_tile, d2_tile, kLn2);
          pipe_barrier(PIPE_V);
          TMINS(d1_tile, d1_tile, kMaxExp);
          TMINS(d2_tile, d2_tile, kMaxExp);
          pipe_barrier(PIPE_V);
          TMAXS(d1_tile, d1_tile, kMinExp);
          TMAXS(d2_tile, d2_tile, kMinExp);
          pipe_barrier(PIPE_V);
          TEXP(d1_tile, d1_tile);
          TEXP(d2_tile, d2_tile);
          pipe_barrier(PIPE_V);

          TMUL(p1_tile, k1_tile, d1_tile);
          TMUL(q_tile,  q_tile,  d1_tile);
          TMUL(d2_tile, k1_tile, d2_tile);
          pipe_barrier(PIPE_V);

          Cvt1D<bfloat16_t, float, 16 * kD>(kUbKL1Bf,  kUbProd1,  ln * kD, RoundMode::CAST_RINT);
          Cvt1D<bfloat16_t, float, 16 * kD>(kUbQL1Bf,  kUbQFp,    ln * kD, RoundMode::CAST_RINT);
          Cvt1D<bfloat16_t, float, 16 * kD>(kUbKR1Dbf, kUbDecay2, ln * kD, RoundMode::CAST_RINT);
          pipe_barrier(PIPE_V);

          if (ln < 16) {
            ZeroBf16Rows<16, kD>(kUbKL1Bf  + ln * kD * sizeof(bfloat16_t), 16 - ln);
            ZeroBf16Rows<16, kD>(kUbQL1Bf  + ln * kD * sizeof(bfloat16_t), 16 - ln);
            ZeroBf16Rows<16, kD>(kUbKR1Dbf + ln * kD * sizeof(bfloat16_t), 16 - ln);
          }
        } else {
          ZeroBf16Rows<16, kD>(kUbKL1Bf,  16);
          ZeroBf16Rows<16, kD>(kUbQL1Bf,  16);
          ZeroBf16Rows<16, kD>(kUbKR1Dbf, 16);
        }
      } else if (ln > 0) {
        VecTile<float, 16, kD, pto::DYNAMIC, kD> g1_tile(ln), k1_tile(ln), q_tile(ln);
        VecTile<float, 16, kD, pto::DYNAMIC, kD> d1_tile(ln), d2_tile(ln), p1_tile(ln);
        TASSIGN(g1_tile, kUbG1Fp);
        TASSIGN(k1_tile, kUbK1Fp);
        TASSIGN(q_tile,  kUbQFp);
        TASSIGN(d1_tile, kUbDecay1);
        TASSIGN(d2_tile, kUbDecay2);
        TASSIGN(p1_tile, kUbProd1);

        Cvt1D<float, bfloat16_t, 16 * kD>(kUbK1Fp, kUbKInBf, ln * kD, RoundMode::CAST_NONE);
        Cvt1D<float, bfloat16_t, 16 * kD>(kUbQFp,  kUbQInBf, ln * kD, RoundMode::CAST_NONE);
        TCOLEXPANDSUB(d0_full, piv32_row, g0_full);
        TCOLEXPANDSUB(d1_tile, g1_tile,   piv32_row);
        pipe_barrier(PIPE_V);

        TMULS(d0_full, d0_full, kLn2);
        TMULS(d1_tile, d1_tile, kLn2);
        pipe_barrier(PIPE_V);
        TMINS(d0_full, d0_full, 0.0f);
        TMINS(d1_tile, d1_tile, 0.0f);
        pipe_barrier(PIPE_V);
        TMAXS(d0_full, d0_full, kMinExp);
        TMAXS(d1_tile, d1_tile, kMinExp);
        pipe_barrier(PIPE_V);
        TEXP(d0_full, d0_full);
        TEXP(d1_tile, d1_tile);
        pipe_barrier(PIPE_V);

        TMUL(p0_full, k0_full, d0_full);
        TMUL(p1_tile, k1_tile, d1_tile);
        TMUL(d2_tile, q_tile,  d1_tile);
        pipe_barrier(PIPE_V);

        Cvt1DStatic<bfloat16_t, float, 16 * kD>(kUbKR1Xbf, kUbProd0, RoundMode::CAST_RINT);
        Cvt1D<bfloat16_t, float, 16 * kD>(kUbKL1Xbf, kUbProd1,  ln * kD, RoundMode::CAST_RINT);
        Cvt1D<bfloat16_t, float, 16 * kD>(kUbQL1Xbf, kUbDecay2, ln * kD, RoundMode::CAST_RINT);
        pipe_barrier(PIPE_V);

        // Diagonal [32..63]x[32..63] with midpoint pivot piv1.
        TCOLEXPANDSUB(d1_tile, g1_tile,   pivot_row);
        TCOLEXPANDSUB(d2_tile, pivot_row, g1_tile);
        pipe_barrier(PIPE_V);

        TMULS(d1_tile, d1_tile, kLn2);
        TMULS(d2_tile, d2_tile, kLn2);
        pipe_barrier(PIPE_V);
        TMINS(d1_tile, d1_tile, kMaxExp);
        TMINS(d2_tile, d2_tile, kMaxExp);
        pipe_barrier(PIPE_V);
        TMAXS(d1_tile, d1_tile, kMinExp);
        TMAXS(d2_tile, d2_tile, kMinExp);
        pipe_barrier(PIPE_V);
        TEXP(d1_tile, d1_tile);
        TEXP(d2_tile, d2_tile);
        pipe_barrier(PIPE_V);

        TMUL(p1_tile, k1_tile, d1_tile);
        TMUL(q_tile,  q_tile,  d1_tile);
        TMUL(d2_tile, k1_tile, d2_tile);
        pipe_barrier(PIPE_V);

        Cvt1D<bfloat16_t, float, 16 * kD>(kUbKL1Bf,  kUbProd1,  ln * kD, RoundMode::CAST_RINT);
        Cvt1D<bfloat16_t, float, 16 * kD>(kUbQL1Bf,  kUbQFp,    ln * kD, RoundMode::CAST_RINT);
        Cvt1D<bfloat16_t, float, 16 * kD>(kUbKR1Dbf, kUbDecay2, ln * kD, RoundMode::CAST_RINT);
        pipe_barrier(PIPE_V);

        if (ln < 16) {
          ZeroBf16Rows<16, kD>(kUbKL1Xbf + ln * kD * sizeof(bfloat16_t), 16 - ln);
          ZeroBf16Rows<16, kD>(kUbQL1Xbf + ln * kD * sizeof(bfloat16_t), 16 - ln);
          ZeroBf16Rows<16, kD>(kUbKL1Bf  + ln * kD * sizeof(bfloat16_t), 16 - ln);
          ZeroBf16Rows<16, kD>(kUbQL1Bf  + ln * kD * sizeof(bfloat16_t), 16 - ln);
          ZeroBf16Rows<16, kD>(kUbKR1Dbf + ln * kD * sizeof(bfloat16_t), 16 - ln);
        }
      } else {
        TCOLEXPANDSUB(d0_full, piv32_row, g0_full);
        pipe_barrier(PIPE_V);
        TMULS(d0_full, d0_full, kLn2);
        pipe_barrier(PIPE_V);
        TMINS(d0_full, d0_full, 0.0f);
        pipe_barrier(PIPE_V);
        TMAXS(d0_full, d0_full, kMinExp);
        pipe_barrier(PIPE_V);
        TEXP(d0_full, d0_full);
        pipe_barrier(PIPE_V);
        TMUL(p0_full, k0_full, d0_full);
        pipe_barrier(PIPE_V);
        Cvt1DStatic<bfloat16_t, float, 16 * kD>(kUbKR1Xbf, kUbProd0, RoundMode::CAST_RINT);
        pipe_barrier(PIPE_V);
        ZeroBf16Rows<16, kD>(kUbKL1Xbf, 16);
        ZeroBf16Rows<16, kD>(kUbQL1Xbf, 16);
        ZeroBf16Rows<16, kD>(kUbKL1Bf,  16);
        ZeroBf16Rows<16, kD>(kUbQL1Bf,  16);
        ZeroBf16Rows<16, kD>(kUbKR1Dbf, 16);
      }

      const int32_t src_kl1x_addr = use_piv32 ? kUbKL1Xbf : kUbKL1Bf;
      const int32_t src_ql1x_addr = use_piv32 ? kUbQL1Xbf : kUbQL1Bf;

      SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
      Store1DStatic<bfloat16_t, 16 * kD>(reinterpret_cast<__gm__ bfloat16_t*>(sb + kKktOffKR1X) + vid * 16 * kD, kUbKR1Xbf);
      Store1DStatic<bfloat16_t, 16 * kD>(reinterpret_cast<__gm__ bfloat16_t*>(sb + kKktOffKL1X) + vid * 16 * kD, src_kl1x_addr);
      Store1DStatic<bfloat16_t, 16 * kD>(reinterpret_cast<__gm__ bfloat16_t*>(sb + kKktOffQL1X) + vid * 16 * kD, src_ql1x_addr);
      Store1DStatic<bfloat16_t, 16 * kD>(reinterpret_cast<__gm__ bfloat16_t*>(sb + kKktOffKL1)  + vid * 16 * kD, kUbKL1Bf);
      Store1DStatic<bfloat16_t, 16 * kD>(reinterpret_cast<__gm__ bfloat16_t*>(sb + kKktOffQL1)  + vid * 16 * kD, kUbQL1Bf);
      Store1DStatic<bfloat16_t, 16 * kD>(reinterpret_cast<__gm__ bfloat16_t*>(sb + kKktOffKR1D) + vid * 16 * kD, kUbKR1Dbf);
    }

    slot_pid[slot] = pid;
    slot_valid[slot] = valid;
    SetCrossFlag<PIPE_MTE3>(kKktInReady);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    band_mte3_pending = true;
  }

  if (iter >= 2) {
    const uint64_t s0 = static_cast<uint64_t>((iter - 2) & 1);
    wait_flag_dev(kKktOutReady);
    FinalizeAqkSlot(core_ws, aqk_ws, vid, slot_pid[s0], slot_valid[s0], s0,
                    aqk_mte3_pending, kUbQkFp, kUbQkBf, kUbZeros8k,
                    kUbAqkMask, kUbSelTmp);
  }
  if (iter >= 1) {
    const uint64_t s1 = static_cast<uint64_t>((iter - 1) & 1);
    wait_flag_dev(kKktOutReady);
    FinalizeAqkSlot(core_ws, aqk_ws, vid, slot_pid[s1], slot_valid[s1], s1,
                    aqk_mte3_pending, kUbQkFp, kUbQkBf, kUbZeros8k,
                    kUbAqkMask, kUbSelTmp);
  }
  if (band_mte3_pending) {
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
  }
  if (aqk_mte3_pending) {
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
  }
  pipe_barrier(PIPE_ALL);
#endif
}

// ============================================================================
// Stage 3: InverseBf16Opt (All AIVs, 100% Pure PTO-ISA)
// - 1-instruction TSEL strict lower-triangle zeroing (NaN/Inf-safe!).
// - 2-way interleaved column-oriented forward substitution using TROWEXPAND +
//   TROWEXPANDMUL + TCOLEXPANDMUL + TADD (4x fewer barriers than row-tree!).
// ============================================================================
#if defined(__DAV_VEC__)
static AICORE __attribute__((noinline)) void PrepInverseMatrix(const WindowCtx& ctx,
                                     __gm__ float* lower_ws,
                                     __gm__ float* beta_ws,
                                     int64_t pid,
                                     int64_t local_start,
                                     int32_t valid,
                                     int32_t low_addr,
                                     int32_t lt_addr,
                                     int32_t tmp_addr,
                                     int32_t beta_addr,
                                     int32_t brc_addr,
                                     int32_t zeros_16k_addr,
                                     int32_t mask_1d_addr,
                                     int32_t sel_tmp_addr) {
  const int32_t h = static_cast<int32_t>(pid % ctx.heads);
  VecTile<float, 64, 64> low_tile, lt_tile, tmp_tile;
  VecTile<float, 1, 4096> low_1d, zeros_1d;
  VecTile<uint8_t, 1, 512> mask_1d;
  VecTile<uint32_t, 1, 64> sel_tmp;
  VecTile<float, 1, 64> beta_full;
  VecTile<float, 1, 64, 1, pto::DYNAMIC> beta_dyn(valid);
  ColTile<64> beta_col;
  VecTile<float, 64, 8> brc_tile;

  TASSIGN(low_tile, low_addr);
  TASSIGN(lt_tile,  lt_addr);
  TASSIGN(tmp_tile, tmp_addr);
  TASSIGN(low_1d,   low_addr);
  TASSIGN(zeros_1d, zeros_16k_addr);
  TASSIGN(mask_1d,  mask_1d_addr);
  TASSIGN(sel_tmp,  sel_tmp_addr);
  TASSIGN(beta_full, beta_addr);
  TASSIGN(beta_dyn,  beta_addr);
  TASSIGN(beta_col,  beta_addr);
  TASSIGN(brc_tile,  brc_addr);

  if (valid < kC) {
    TEXPANDS(beta_full, 0.0f);
    pipe_barrier(PIPE_V);
  }
  SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
  Load1DStatic<float, 64 * 64>(low_addr, lower_ws + pid * (kC * kC));
  GmTensor2D<float> g_beta(beta_ws + static_cast<int64_t>(h) * ctx.win_tokens + local_start,
                           GmShape2D(1, valid), GmStride2D(kC));
  TLOAD(beta_dyn, g_beta);
  SetWaitFlag<PIPE_MTE2, PIPE_V>(0);

  TSEL(low_1d, mask_1d, low_1d, zeros_1d, sel_tmp);
  pipe_barrier(PIPE_V);
  if (valid < kC) {
    ZeroF32Rows<64, 64>(low_addr + valid * 64 * sizeof(float), kC - valid);
  }
  TROWEXPANDMUL(low_tile, low_tile, beta_col, brc_tile);
  pipe_barrier(PIPE_V);
  TTRANS(lt_tile, low_tile, tmp_tile);
  pipe_barrier(PIPE_V);
  TMULS(lt_tile, lt_tile, -1.0f);
  pipe_barrier(PIPE_V);
}
#endif

#if defined(__DAV_VEC__)
template <int32_t kUbOnes, int32_t kUbX0, int32_t kUbX1, int32_t kUbX2,
          int32_t kUbLt0, int32_t kUbLt1, int32_t kUbLt2,
          int32_t kUbProd0, int32_t kUbProd1, int32_t kUbProd2,
          int32_t kCur0, int32_t kCur1, int32_t kCur2,
          int32_t kNxt0, int32_t kNxt1, int32_t kNxt2>
AICORE inline void InverseStep3Way(int32_t j, bool do_nxt) {
  const int32_t rem = 63 - j;
  VecTile<float, 64, 64, pto::DYNAMIC, 64> ones_rem(rem);
  VecTile<float, 64, 64, pto::DYNAMIC, 64> p0(rem), p1(rem), p2(rem);
  VecTile<float, 64, 64, pto::DYNAMIC, 64> x0(rem), x1(rem), x2(rem);
  VecTile<float, 64, 8, pto::DYNAMIC, 8> b0(rem), b1(rem), b2(rem);
  VecTile<float, 1, 64> xj0, xj1, xj2;
  TASSIGN(ones_rem, kUbOnes);
  TASSIGN(p0, kUbProd0);
  TASSIGN(p1, kUbProd1);
  TASSIGN(p2, kUbProd2);
  TASSIGN(x0, kUbX0 + (j + 1) * 64 * sizeof(float));
  TASSIGN(x1, kUbX1 + (j + 1) * 64 * sizeof(float));
  TASSIGN(x2, kUbX2 + (j + 1) * 64 * sizeof(float));
  TASSIGN(b0, kCur0 + (j + 1) * 8 * sizeof(float));
  TASSIGN(b1, kCur1 + (j + 1) * 8 * sizeof(float));
  TASSIGN(b2, kCur2 + (j + 1) * 8 * sizeof(float));
  TASSIGN(xj0, kUbX0 + j * 64 * sizeof(float));
  TASSIGN(xj1, kUbX1 + j * 64 * sizeof(float));
  TASSIGN(xj2, kUbX2 + j * 64 * sizeof(float));

  TCOLEXPANDMUL(p0, ones_rem, xj0);
  TCOLEXPANDMUL(p1, ones_rem, xj1);
  TCOLEXPANDMUL(p2, ones_rem, xj2);
  if (do_nxt) {
    ColTile<64> lt0_n, lt1_n, lt2_n;
    VecTile<float, 64, 8> bn0, bn1, bn2;
    TASSIGN(lt0_n, kUbLt0 + (j + 1) * 64 * sizeof(float));
    TASSIGN(lt1_n, kUbLt1 + (j + 1) * 64 * sizeof(float));
    TASSIGN(lt2_n, kUbLt2 + (j + 1) * 64 * sizeof(float));
    TASSIGN(bn0, kNxt0);
    TASSIGN(bn1, kNxt1);
    TASSIGN(bn2, kNxt2);
    TROWEXPAND(bn0, lt0_n);
    TROWEXPAND(bn1, lt1_n);
    TROWEXPAND(bn2, lt2_n);
  }
  pipe_barrier(PIPE_V);

  TROWEXPANDMUL(p0, p0, b0);
  TROWEXPANDMUL(p1, p1, b1);
  TROWEXPANDMUL(p2, p2, b2);
  pipe_barrier(PIPE_V);

  TADD(x0, x0, p0);
  TADD(x1, x1, p1);
  TADD(x2, x2, p2);
  pipe_barrier(PIPE_V);
}

template <int32_t kUbOnes, int32_t kUbX0, int32_t kUbLt0, int32_t kUbProd0,
          int32_t kCur0, int32_t kNxt0>
AICORE inline void InverseStep1Way(int32_t j, int32_t valid, bool do_nxt) {
  const int32_t rem = valid - 1 - j;
  VecTile<float, 64, 64, pto::DYNAMIC, 64> ones_rem(rem);
  VecTile<float, 64, 64, pto::DYNAMIC, 64> p0(rem), x0(rem);
  VecTile<float, 64, 8, pto::DYNAMIC, 8> b0(rem);
  VecTile<float, 1, 64> xj0;
  TASSIGN(ones_rem, kUbOnes);
  TASSIGN(p0, kUbProd0);
  TASSIGN(x0, kUbX0 + (j + 1) * 64 * sizeof(float));
  TASSIGN(b0, kCur0 + (j + 1) * 8 * sizeof(float));
  TASSIGN(xj0, kUbX0 + j * 64 * sizeof(float));

  TCOLEXPANDMUL(p0, ones_rem, xj0);
  if (do_nxt) {
    ColTile<64> lt0_n;
    VecTile<float, 64, 8> bn0;
    TASSIGN(lt0_n, kUbLt0 + (j + 1) * 64 * sizeof(float));
    TASSIGN(bn0, kNxt0);
    TROWEXPAND(bn0, lt0_n);
  }
  pipe_barrier(PIPE_V);

  TROWEXPANDMUL(p0, p0, b0);
  pipe_barrier(PIPE_V);

  TADD(x0, x0, p0);
  pipe_barrier(PIPE_V);
}
#endif

static AICORE __attribute__((noinline)) void InverseBf16Opt(
    const WindowCtx& ctx,
    __gm__ float* lower_ws,
    __gm__ float* beta_ws,
    __gm__ bfloat16_t* inv_ws) {
#if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int64_t core = get_block_idx() * 2 + get_subblockid();
  const int64_t cores = get_block_num() * 2;
  const int64_t total_chunks = CountWindowChunks(ctx);
  const int64_t total_work = total_chunks * ctx.heads;

  // Static UB layout for 3-way pure PTO-ISA solve (194,048 B <= 196,608 B).
  // kUbProd0 is reused as zeros during TSEL and as invBf0+invBf1 during store;
  // kUbProd1 is reused as TTRANS scratch and as invBf2 during store.
  constexpr int32_t kUbEye     = 0;       // 16 KB
  constexpr int32_t kUbOnes    = 16384;   // 16 KB
  constexpr int32_t kUbX0      = 32768;   // 16 KB
  constexpr int32_t kUbX1      = 49152;   // 16 KB
  constexpr int32_t kUbX2      = 65536;   // 16 KB
  constexpr int32_t kUbLt0     = 81920;   // 16 KB
  constexpr int32_t kUbLt1     = 98304;   // 16 KB
  constexpr int32_t kUbLt2     = 114688;  // 16 KB
  constexpr int32_t kUbProd0   = 131072;  // 16 KB (zeros / prod0 / invBf0+invBf1)
  constexpr int32_t kUbProd1   = 147456;  // 16 KB (TTRANS tmp / prod1 / invBf2)
  constexpr int32_t kUbProd2   = 163840;  // 16 KB (prod2)
  constexpr int32_t kUbBrc0    = 180224;  // 2 KB
  constexpr int32_t kUbBrc1    = 182272;  // 2 KB
  constexpr int32_t kUbBrc2    = 184320;  // 2 KB
  constexpr int32_t kUbBrc3    = 186368;  // 2 KB
  constexpr int32_t kUbBrc4    = 188416;  // 2 KB
  constexpr int32_t kUbBrc5    = 190464;  // 2 KB
  constexpr int32_t kUbBeta0   = 192512;  // 256 B
  constexpr int32_t kUbBeta1   = 192768;  // 256 B
  constexpr int32_t kUbBeta2   = 193024;  // 256 B
  constexpr int32_t kUbMask    = 193280;  // 512 B
  constexpr int32_t kUbSelTmp  = 193792;  // 256 B
  static_assert(kUbSelTmp + 256 <= 196608, "InverseBf16Opt 3-way UB exceeds 192 KB");

  VecTile<float, 64, 64> eye_tile, ones_tile, prod0_full, prod1_full;
  TASSIGN(eye_tile,   kUbEye);
  TASSIGN(ones_tile,  kUbOnes);
  TASSIGN(prod0_full, kUbProd0);
  TASSIGN(prod1_full, kUbProd1);
  {
    VecTile<float, 1, 4096> prod0_1d;
    VecTile<uint8_t, 1, 512> mask_1d;
    TASSIGN(prod0_1d, kUbProd0);
    TASSIGN(mask_1d,  kUbMask);
    TTRI<decltype(eye_tile), 0>(eye_tile, 0);
    TTRI<decltype(prod0_full), 0>(prod0_full, -1);
    pipe_barrier(PIPE_V);
    TSUB(eye_tile, eye_tile, prod0_full);
    TCMPS(mask_1d, prod0_1d, 0.5f, CmpMode::GT);
    TEXPANDS(ones_tile, 1.0f);
    pipe_barrier(PIPE_V);
  }

  int64_t full_pid[3];
  int64_t full_lstart[3];
  int32_t full_cnt = 0;

  for (int64_t pid = core; pid < total_work; pid += cores) {
    const int64_t chunk_idx = pid / ctx.heads;
    int64_t seq = 0, ci = 0, local_start = 0;
    int32_t valid = 0;
    DecodeChunk(ctx, chunk_idx, seq, ci, local_start, valid);

    if (valid == kC) {
      full_pid[full_cnt] = pid;
      full_lstart[full_cnt] = local_start;
      ++full_cnt;
      if (full_cnt < 3) {
        continue;
      }

      // ---- 3-Way Batched Load + Prep + Unroll-2 Interleaved Solve ----
      VecTile<float, 64, 64> x0, x1, x2, lt0, lt1, lt2;
      VecTile<float, 1, 4096> x0_1d, x1_1d, x2_1d, zeros_1d;
      VecTile<uint8_t, 1, 512> mask_1d;
      VecTile<uint32_t, 1, 64> sel_tmp;
      ColTile<64> beta0_c, beta1_c, beta2_c;
      VecTile<float, 64, 8> brc0, brc1, brc2;
      TASSIGN(x0, kUbX0); TASSIGN(x1, kUbX1); TASSIGN(x2, kUbX2);
      TASSIGN(lt0, kUbLt0); TASSIGN(lt1, kUbLt1); TASSIGN(lt2, kUbLt2);
      TASSIGN(x0_1d, kUbX0); TASSIGN(x1_1d, kUbX1); TASSIGN(x2_1d, kUbX2);
      TASSIGN(zeros_1d, kUbProd0);
      TASSIGN(mask_1d,  kUbMask);
      TASSIGN(sel_tmp,  kUbSelTmp);
      TASSIGN(beta0_c, kUbBeta0); TASSIGN(beta1_c, kUbBeta1); TASSIGN(beta2_c, kUbBeta2);
      TASSIGN(brc0, kUbBrc0); TASSIGN(brc1, kUbBrc1); TASSIGN(brc2, kUbBrc2);

      SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
      Load1DStatic<float, 64 * 64>(kUbX0, lower_ws + full_pid[0] * (kC * kC));
      Load1DStatic<float, 64 * 64>(kUbX1, lower_ws + full_pid[1] * (kC * kC));
      Load1DStatic<float, 64 * 64>(kUbX2, lower_ws + full_pid[2] * (kC * kC));
      Load1DStatic<float, 64>(kUbBeta0, beta_ws + static_cast<int64_t>(full_pid[0] % ctx.heads) * ctx.win_tokens + full_lstart[0]);
      Load1DStatic<float, 64>(kUbBeta1, beta_ws + static_cast<int64_t>(full_pid[1] % ctx.heads) * ctx.win_tokens + full_lstart[1]);
      Load1DStatic<float, 64>(kUbBeta2, beta_ws + static_cast<int64_t>(full_pid[2] % ctx.heads) * ctx.win_tokens + full_lstart[2]);
      TEXPANDS(prod0_full, 0.0f);
      SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
      pipe_barrier(PIPE_V);

      TSEL(x0_1d, mask_1d, x0_1d, zeros_1d, sel_tmp);
      pipe_barrier(PIPE_V);
      TSEL(x1_1d, mask_1d, x1_1d, zeros_1d, sel_tmp);
      pipe_barrier(PIPE_V);
      TSEL(x2_1d, mask_1d, x2_1d, zeros_1d, sel_tmp);
      pipe_barrier(PIPE_V);

      TROWEXPANDMUL(x0, x0, beta0_c, brc0);
      TROWEXPANDMUL(x1, x1, beta1_c, brc1);
      TROWEXPANDMUL(x2, x2, beta2_c, brc2);
      pipe_barrier(PIPE_V);

      TTRANS(lt0, x0, prod1_full);
      pipe_barrier(PIPE_V);
      TTRANS(lt1, x1, prod1_full);
      pipe_barrier(PIPE_V);
      TTRANS(lt2, x2, prod1_full);
      pipe_barrier(PIPE_V);

      TMULS(lt0, lt0, -1.0f);
      TMULS(lt1, lt1, -1.0f);
      TMULS(lt2, lt2, -1.0f);
      TADDS(x0, eye_tile, 0.0f);
      TADDS(x1, eye_tile, 0.0f);
      TADDS(x2, eye_tile, 0.0f);
      pipe_barrier(PIPE_V);

      {
        ColTile<64> lt0_j0, lt1_j0, lt2_j0;
        TASSIGN(lt0_j0, kUbLt0); TASSIGN(lt1_j0, kUbLt1); TASSIGN(lt2_j0, kUbLt2);
        TROWEXPAND(brc0, lt0_j0);
        TROWEXPAND(brc1, lt1_j0);
        TROWEXPAND(brc2, lt2_j0);
        pipe_barrier(PIPE_V);
      }

      for (int32_t j = 0; j < 62; j += 2) {
        InverseStep3Way<kUbOnes, kUbX0, kUbX1, kUbX2, kUbLt0, kUbLt1, kUbLt2,
                        kUbProd0, kUbProd1, kUbProd2,
                        kUbBrc0, kUbBrc1, kUbBrc2,
                        kUbBrc3, kUbBrc4, kUbBrc5>(j, true);
        InverseStep3Way<kUbOnes, kUbX0, kUbX1, kUbX2, kUbLt0, kUbLt1, kUbLt2,
                        kUbProd0, kUbProd1, kUbProd2,
                        kUbBrc3, kUbBrc4, kUbBrc5,
                        kUbBrc0, kUbBrc1, kUbBrc2>(j + 1, (j + 2) < 63);
      }
      InverseStep3Way<kUbOnes, kUbX0, kUbX1, kUbX2, kUbLt0, kUbLt1, kUbLt2,
                      kUbProd0, kUbProd1, kUbProd2,
                      kUbBrc0, kUbBrc1, kUbBrc2,
                      kUbBrc3, kUbBrc4, kUbBrc5>(62, false);

      Cvt1DStatic<bfloat16_t, float, 64 * 64>(kUbProd0,        kUbX0, RoundMode::CAST_RINT);
      Cvt1DStatic<bfloat16_t, float, 64 * 64>(kUbProd0 + 8192, kUbX1, RoundMode::CAST_RINT);
      Cvt1DStatic<bfloat16_t, float, 64 * 64>(kUbProd1,        kUbX2, RoundMode::CAST_RINT);
      pipe_barrier(PIPE_V);

      SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
      Store1DStatic<bfloat16_t, 64 * 64>(inv_ws + full_pid[0] * (kC * kC), kUbProd0);
      Store1DStatic<bfloat16_t, 64 * 64>(inv_ws + full_pid[1] * (kC * kC), kUbProd0 + 8192);
      Store1DStatic<bfloat16_t, 64 * 64>(inv_ws + full_pid[2] * (kC * kC), kUbProd1);
      SetWaitFlag<PIPE_MTE3, PIPE_V>(0);
      full_cnt = 0;
    } else {
      // Partial chunk: single-chunk pure PTO-ISA unroll-2 solve.
      TEXPANDS(prod0_full, 0.0f);
      pipe_barrier(PIPE_V);
      PrepInverseMatrix(ctx, lower_ws, beta_ws, pid, local_start, valid,
                        kUbX0, kUbLt0, kUbProd1, kUbBeta0,
                        kUbBrc0, kUbProd0, kUbMask, kUbSelTmp);
      VecTile<float, 64, 64> x0;
      VecTile<float, 64, 8> brc0;
      TASSIGN(x0, kUbX0);
      TASSIGN(brc0, kUbBrc0);
      TADDS(x0, eye_tile, 0.0f);
      if (valid > 1) {
        ColTile<64> lt0_j0;
        TASSIGN(lt0_j0, kUbLt0);
        TROWEXPAND(brc0, lt0_j0);
      }
      pipe_barrier(PIPE_V);
      int32_t j = 0;
      for (; j + 1 < valid - 1; j += 2) {
        InverseStep1Way<kUbOnes, kUbX0, kUbLt0, kUbProd0, kUbBrc0, kUbBrc3>(j, valid, true);
        InverseStep1Way<kUbOnes, kUbX0, kUbLt0, kUbProd0, kUbBrc3, kUbBrc0>(j + 1, valid, (j + 2) < (valid - 1));
      }
      if (j < valid - 1) {
        InverseStep1Way<kUbOnes, kUbX0, kUbLt0, kUbProd0, kUbBrc0, kUbBrc3>(j, valid, false);
      }
      if (valid < kC) {
        ZeroF32Rows<64, 64>(kUbX0 + valid * 64 * sizeof(float), kC - valid);
      }
      Cvt1DStatic<bfloat16_t, float, 64 * 64>(kUbProd0, kUbX0, RoundMode::CAST_RINT);
      pipe_barrier(PIPE_V);
      SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
      Store1DStatic<bfloat16_t, 64 * 64>(inv_ws + pid * (kC * kC), kUbProd0);
      SetWaitFlag<PIPE_MTE3, PIPE_V>(0);
    }
  }

  // Drain any remaining 1 or 2 buffered full chunks.
  for (int32_t rem_i = 0; rem_i < full_cnt; ++rem_i) {
    TEXPANDS(prod0_full, 0.0f);
    pipe_barrier(PIPE_V);
    PrepInverseMatrix(ctx, lower_ws, beta_ws, full_pid[rem_i], full_lstart[rem_i], kC,
                      kUbX0, kUbLt0, kUbProd1, kUbBeta0,
                      kUbBrc0, kUbProd0, kUbMask, kUbSelTmp);
    VecTile<float, 64, 64> x0;
    VecTile<float, 64, 8> brc0;
    TASSIGN(x0, kUbX0);
    TASSIGN(brc0, kUbBrc0);
    TADDS(x0, eye_tile, 0.0f);
    {
      ColTile<64> lt0_j0;
      TASSIGN(lt0_j0, kUbLt0);
      TROWEXPAND(brc0, lt0_j0);
    }
    pipe_barrier(PIPE_V);
    for (int32_t j = 0; j < 62; j += 2) {
      InverseStep1Way<kUbOnes, kUbX0, kUbLt0, kUbProd0, kUbBrc0, kUbBrc3>(j, kC, true);
      InverseStep1Way<kUbOnes, kUbX0, kUbLt0, kUbProd0, kUbBrc3, kUbBrc0>(j + 1, kC, (j + 2) < 63);
    }
    InverseStep1Way<kUbOnes, kUbX0, kUbLt0, kUbProd0, kUbBrc0, kUbBrc3>(62, kC, false);
    Cvt1DStatic<bfloat16_t, float, 64 * 64>(kUbProd0, kUbX0, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_V);
    SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
    Store1DStatic<bfloat16_t, 64 * 64>(inv_ws + full_pid[rem_i] * (kC * kC), kUbProd0);
    SetWaitFlag<PIPE_MTE3, PIPE_V>(0);
  }
#endif
}

// ============================================================================
// Stage 4: WyKdaOpt (Double-Buffered Cube + Early Seed Release + Fused Q_eff)
// ============================================================================
constexpr int32_t kWySeedsReady = 10;
constexpr int32_t kWySeedsFree = 11;

static AICORE __attribute__((noinline)) void WyKdaOpt(const WindowCtx& ctx,
                            __gm__ bfloat16_t* q_ws,
                            __gm__ bfloat16_t* k_ws,
                            __gm__ bfloat16_t* value_ws,
                            __gm__ float* beta_ws,
                            __gm__ float* g_ws,
                            __gm__ bfloat16_t* inv_ws,
                            __gm__ bfloat16_t* u_ws,
                            __gm__ bfloat16_t* w_ws,
                            __gm__ uint8_t* stage_ws) {
  const int64_t cid = get_block_idx();
  const int64_t block_num = get_block_num();
  const int64_t total_chunks = CountWindowChunks(ctx);
  const int64_t total_work = total_chunks * ctx.heads;

  constexpr uint64_t kSlotBytes = 32 * 1024;
  constexpr uint64_t kOffWSeed = 0;
  constexpr uint64_t kOffVSeed = 16384;
  __gm__ uint8_t* core_ws = stage_ws + cid * kStageWsPerCoreBytes;

#if defined(__DAV_CUBE__)
  constexpr int32_t kL1SlotBytes = 40960;
  constexpr int32_t kL0CSlotBytes = 65536;

  MatL1<bfloat16_t, 64, 64> inv_l1[2];
  MatL1<bfloat16_t, 64, 128> vseed_l1[2], wseed_l1[2];
  pto::TileAcc<float, 64, 128, 64, 128> u_l0[2], w_l0[2];
  for (int s = 0; s < 2; ++s) {
    const int32_t l1b = s * kL1SlotBytes;
    TASSIGN(inv_l1[s],   l1b + 0);
    TASSIGN(vseed_l1[s], l1b + 8192);
    TASSIGN(wseed_l1[s], l1b + 24576);

    const int32_t cb = s * kL0CSlotBytes;
    TASSIGN(u_l0[s], cb + 0);
    TASSIGN(w_l0[s], cb + 32768);
  }

  MatL0A<bfloat16_t, 64, 64> l0a_inv;
  MatL0B<bfloat16_t, 64, 128> l0b_v, l0b_w;
  TASSIGN(l0a_inv, 0);
  TASSIGN(l0b_v, 0);
  TASSIGN(l0b_w, 16384);

  int64_t iter = 0;
  for (int64_t pid = cid; pid < total_work; pid += block_num, ++iter) {
    const uint64_t slot = static_cast<uint64_t>(iter & 1);
    const event_t ev_l1 = slot ? EVENT_ID1 : EVENT_ID0;
    const event_t ev_fix = slot ? EVENT_ID3 : EVENT_ID2;
    __gm__ uint8_t* sb = core_ws + slot * kSlotBytes;

    if (iter >= 2) {
      wait_flag(PIPE_MTE1, PIPE_MTE2, ev_l1);
    }
    {
      GmTensor2D<bfloat16_t> g_inv(inv_ws + pid * (kC * kC),
                                   GmShape2D(64, 64), GmStride2D(64));
      TLOAD(inv_l1[slot], g_inv);
    }

    wait_flag_dev(kWySeedsReady);
    {
      GmTensor2D<bfloat16_t> g_v(
          reinterpret_cast<__gm__ bfloat16_t*>(sb + kOffVSeed),
          GmShape2D(64, 128), GmStride2D(128));
      GmTensor2D<bfloat16_t> g_w(
          reinterpret_cast<__gm__ bfloat16_t*>(sb + kOffWSeed),
          GmShape2D(64, 128), GmStride2D(128));
      TLOAD(vseed_l1[slot], g_v);
      TLOAD(wseed_l1[slot], g_w);
    }
    SetCrossFlag<PIPE_MTE2>(kWySeedsFree);
    set_flag(PIPE_MTE2, PIPE_MTE1, ev_l1);

    wait_flag(PIPE_MTE2, PIPE_MTE1, ev_l1);
    if (iter >= 1) {
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    }
    TEXTRACT(l0a_inv, inv_l1[slot], 0, 0);
    TEXTRACT(l0b_v,   vseed_l1[slot], 0, 0);
    TEXTRACT(l0b_w,   wseed_l1[slot], 0, 0);
    set_flag(PIPE_MTE1, PIPE_MTE2, ev_l1);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
    if (iter >= 2) {
      wait_flag(PIPE_FIX, PIPE_M, ev_fix);
    }
    TMATMUL(u_l0[slot], l0a_inv, l0b_v);
    TMATMUL(w_l0[slot], l0a_inv, l0b_w);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    set_flag(PIPE_M, PIPE_FIX, ev_fix);

    wait_flag(PIPE_M, PIPE_FIX, ev_fix);
    {
      GmTensor2D<bfloat16_t> out_u(u_ws + pid * (kC * kD),
                                   GmShape2D(64, 128), GmStride2D(128));
      GmTensor2D<bfloat16_t> out_w(w_ws + pid * (kC * kD),
                                   GmShape2D(64, 128), GmStride2D(128));
      TSTORE(out_u, u_l0[slot]);
      TSTORE(out_w, w_l0[slot]);
    }
    set_flag(PIPE_FIX, PIPE_M, ev_fix);
  }
  if (iter >= 1) {
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    const event_t e0 = ((iter - 1) & 1) ? EVENT_ID1 : EVENT_ID0;
    const event_t f0 = ((iter - 1) & 1) ? EVENT_ID3 : EVENT_ID2;
    wait_flag(PIPE_MTE1, PIPE_MTE2, e0);
    wait_flag(PIPE_FIX, PIPE_M, f0);
  }
  if (iter >= 2) {
    const event_t e1 = ((iter - 2) & 1) ? EVENT_ID1 : EVENT_ID0;
    const event_t f1 = ((iter - 2) & 1) ? EVENT_ID3 : EVENT_ID2;
    wait_flag(PIPE_MTE1, PIPE_MTE2, e1);
    wait_flag(PIPE_FIX, PIPE_M, f1);
  }
  pipe_barrier(PIPE_ALL);
#endif

#if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int32_t vid = get_subblockid();

  constexpr int32_t kUbKFp     = 0;       // 32 * 128 FP32 = 16384 B
  constexpr int32_t kUbGFp     = 16384;   // 32 * 128 FP32 = 16384 B
  constexpr int32_t kUbVFp     = 32768;   // 32 * 128 FP32 = 16384 B
  constexpr int32_t kUbWSeed   = 49152;   // 32 * 128 BF16 =  8192 B
  constexpr int32_t kUbVSeed   = 57344;   // 32 * 128 BF16 =  8192 B
  constexpr int32_t kUbBeta    = 65536;   // 64 FP32       =   256 B
  constexpr int32_t kUbBrcB    = 65792;   // 32 * 8 FP32   =  1024 B
  constexpr int32_t kUbGTotal  = 66816;   // 128 FP32      =   512 B
  constexpr int32_t kUbKRawFp  = 67328;   // 32 * 128 FP32 = 16384 B
  constexpr int32_t kUbGRest   = 83712;   // 32 * 128 FP32 = 16384 B
  constexpr int32_t kUbKRestBf = 100096;  // 32 * 128 BF16 =  8192 B
  constexpr int32_t kUbQOutBf  = 108288;  // 32 * 128 BF16 =  8192 B
  constexpr int32_t kUbQFp     = 116480;  // 32 * 128 FP32 = 16384 B
  constexpr int32_t kUbKInBf   = 132864;  // 32 * 128 BF16 =  8192 B
  constexpr int32_t kUbVInBf   = 141056;  // 32 * 128 BF16 =  8192 B
  constexpr int32_t kUbQInBf   = 149248;  // 32 * 128 BF16 =  8192 B
  static_assert(kUbQInBf + 8192 <= 196608, "WyKdaOpt UB exceeds 192 KB");

  int64_t iter = 0;
  for (int64_t pid = cid; pid < total_work; pid += block_num, ++iter) {
    const int32_t h = static_cast<int32_t>(pid % ctx.heads);
    const int64_t chunk_idx = pid / ctx.heads;
    int64_t seq = 0, ci = 0, local_start = 0;
    int32_t valid = 0;
    DecodeChunk(ctx, chunk_idx, seq, ci, local_start, valid);

    int32_t local_rows = valid - vid * kHalfC;
    if (local_rows < 0) local_rows = 0;
    if (local_rows > kHalfC) local_rows = kHalfC;

    if (local_rows > 0) {
      const int64_t row_off = vid * kHalfC;
      const int64_t hbase =
          (static_cast<int64_t>(h) * ctx.win_tokens + local_start + row_off) * kD;
      const int64_t gt_off =
          (static_cast<int64_t>(h) * ctx.win_tokens + local_start + (valid - 1)) * kD;

      VecTile<float, 1, kD> g_total_row;
      VecTile<float, kHalfC, kD, pto::DYNAMIC, kD> k_fp(local_rows), g_fp(local_rows), v_fp(local_rows);
      VecTile<float, kHalfC, kD, pto::DYNAMIC, kD> k_raw_fp(local_rows), g_rest(local_rows), q_fp(local_rows);
      VecTile<bfloat16_t, kHalfC, kD, pto::DYNAMIC, kD> k_in(local_rows), v_in(local_rows), q_in(local_rows);
      VecTile<bfloat16_t, kHalfC, kD, pto::DYNAMIC, kD> w_seed(local_rows), v_seed(local_rows);
      VecTile<bfloat16_t, kHalfC, kD, pto::DYNAMIC, kD> k_rest_bf(local_rows), q_out_bf(local_rows);
      VecTile<float, 1, kHalfC> beta_full;
      VecTile<float, 1, kHalfC, 1, pto::DYNAMIC> beta_dyn(local_rows);
      ColTile<kHalfC, pto::DYNAMIC> beta_col(local_rows);
      VecTile<float, kHalfC, 8> brc_beta;

      TASSIGN(g_total_row, kUbGTotal);
      TASSIGN(k_fp,        kUbKFp);
      TASSIGN(g_fp,        kUbGFp);
      TASSIGN(v_fp,        kUbVFp);
      TASSIGN(k_raw_fp,    kUbKRawFp);
      TASSIGN(g_rest,      kUbGRest);
      TASSIGN(q_fp,        kUbQFp);
      TASSIGN(k_in,        kUbKInBf);
      TASSIGN(v_in,        kUbVInBf);
      TASSIGN(q_in,        kUbQInBf);
      TASSIGN(w_seed,      kUbWSeed);
      TASSIGN(v_seed,      kUbVSeed);
      TASSIGN(k_rest_bf,   kUbKRestBf);
      TASSIGN(q_out_bf,    kUbQOutBf);
      TASSIGN(beta_full,   kUbBeta);
      TASSIGN(beta_dyn,    kUbBeta);
      TASSIGN(beta_col,    kUbBeta);
      TASSIGN(brc_beta,    kUbBrcB);

      if (local_rows < kHalfC) {
        TEXPANDS(beta_full, 0.0f);
        pipe_barrier(PIPE_V);
      }
      SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
      Load1DStatic<float, kD>(kUbGTotal, g_ws + gt_off);
      Load1D<bfloat16_t, kHalfC * kD>(kUbKInBf, k_ws + pid * (kC * kD) + row_off * kD, local_rows * kD);
      Load1D<float, kHalfC * kD>(kUbGFp, g_ws + hbase, local_rows * kD);
      Load1D<bfloat16_t, kHalfC * kD>(kUbVInBf, value_ws + pid * (kC * kD) + row_off * kD, local_rows * kD);
      Load1D<bfloat16_t, kHalfC * kD>(kUbQInBf, q_ws + hbase, local_rows * kD);
      GmTensor2D<float> g_b(beta_ws + static_cast<int64_t>(h) * ctx.win_tokens + local_start + row_off,
                            GmShape2D(1, local_rows), GmStride2D(kHalfC));
      TLOAD(beta_dyn, g_b);
      SetWaitFlag<PIPE_MTE2, PIPE_V>(0);

      Cvt1D<float, bfloat16_t, kHalfC * kD>(kUbKRawFp, kUbKInBf, local_rows * kD, RoundMode::CAST_NONE);
      Cvt1D<float, bfloat16_t, kHalfC * kD>(kUbVFp,    kUbVInBf, local_rows * kD, RoundMode::CAST_NONE);
      Cvt1D<float, bfloat16_t, kHalfC * kD>(kUbQFp,    kUbQInBf, local_rows * kD, RoundMode::CAST_NONE);
      TCOLEXPANDSUB(g_rest, g_total_row, g_fp);
      pipe_barrier(PIPE_V);

      TMULS(g_rest, g_rest, kGateLn2);
      TMULS(g_fp,   g_fp,   kGateLn2);
      pipe_barrier(PIPE_V);
      TMINS(g_rest, g_rest, 0.0f);
      TMINS(g_fp,   g_fp,   0.0f);
      pipe_barrier(PIPE_V);
      TMAXS(g_rest, g_rest, -104.0f);
      TMAXS(g_fp,   g_fp,   -104.0f);
      pipe_barrier(PIPE_V);
      TEXP(g_rest, g_rest);
      TEXP(g_fp,   g_fp);
      pipe_barrier(PIPE_V);

      TMUL(k_fp,   k_raw_fp, g_fp);
      TMUL(g_rest, k_raw_fp, g_rest);
      TMUL(q_fp,   q_fp,     g_fp);
      pipe_barrier(PIPE_V);

      if (iter > 0) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
      }
      Cvt1D<bfloat16_t, float, kHalfC * kD>(kUbWSeed,   kUbKFp,   local_rows * kD, RoundMode::CAST_RINT);
      Cvt1D<bfloat16_t, float, kHalfC * kD>(kUbKRestBf, kUbGRest, local_rows * kD, RoundMode::CAST_RINT);
      Cvt1D<bfloat16_t, float, kHalfC * kD>(kUbQOutBf,  kUbQFp,   local_rows * kD, RoundMode::CAST_RINT);
      pipe_barrier(PIPE_V);
      Cvt1D<float, bfloat16_t, kHalfC * kD>(kUbKFp, kUbWSeed,  local_rows * kD, RoundMode::CAST_NONE);
      Cvt1D<float, bfloat16_t, kHalfC * kD>(kUbQFp, kUbQOutBf, local_rows * kD, RoundMode::CAST_NONE);
      pipe_barrier(PIPE_V);

      TROWEXPANDMUL(k_fp, k_fp, beta_col, brc_beta);
      TMULS(q_fp, q_fp, kScale);
      pipe_barrier(PIPE_V);
      TROWEXPANDMUL(v_fp, v_fp, beta_col, brc_beta);
      pipe_barrier(PIPE_V);

      Cvt1D<bfloat16_t, float, kHalfC * kD>(kUbWSeed,  kUbKFp, local_rows * kD, RoundMode::CAST_RINT);
      Cvt1D<bfloat16_t, float, kHalfC * kD>(kUbVSeed,  kUbVFp, local_rows * kD, RoundMode::CAST_RINT);
      Cvt1D<bfloat16_t, float, kHalfC * kD>(kUbQOutBf, kUbQFp, local_rows * kD, RoundMode::CAST_RINT);
      pipe_barrier(PIPE_V);

      if (local_rows < kHalfC) {
        ZeroBf16Rows<kHalfC, kD>(kUbWSeed   + local_rows * kD * sizeof(bfloat16_t), kHalfC - local_rows);
        ZeroBf16Rows<kHalfC, kD>(kUbVSeed   + local_rows * kD * sizeof(bfloat16_t), kHalfC - local_rows);
        ZeroBf16Rows<kHalfC, kD>(kUbKRestBf + local_rows * kD * sizeof(bfloat16_t), kHalfC - local_rows);
        ZeroBf16Rows<kHalfC, kD>(kUbQOutBf  + local_rows * kD * sizeof(bfloat16_t), kHalfC - local_rows);
      }
    } else {
      if (iter > 0) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
      }
      ZeroBf16Rows<kHalfC, kD>(kUbWSeed,   kHalfC);
      ZeroBf16Rows<kHalfC, kD>(kUbVSeed,   kHalfC);
      ZeroBf16Rows<kHalfC, kD>(kUbKRestBf, kHalfC);
      ZeroBf16Rows<kHalfC, kD>(kUbQOutBf,  kHalfC);
    }

    const uint64_t slot = static_cast<uint64_t>(iter & 1);
    if (iter >= 2) {
      wait_flag_dev(kWySeedsFree);
    }
    __gm__ uint8_t* sb = core_ws + slot * kSlotBytes;
    SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
    Store1DStatic<bfloat16_t, kHalfC * kD>(reinterpret_cast<__gm__ bfloat16_t*>(sb + kOffWSeed) + vid * kHalfC * kD, kUbWSeed);
    Store1DStatic<bfloat16_t, kHalfC * kD>(reinterpret_cast<__gm__ bfloat16_t*>(sb + kOffVSeed) + vid * kHalfC * kD, kUbVSeed);
    SetCrossFlag<PIPE_MTE3>(kWySeedsReady);

    Store1DStatic<bfloat16_t, kHalfC * kD>(k_ws + pid * (kC * kD) + vid * kHalfC * kD, kUbKRestBf);
    Store1DStatic<bfloat16_t, kHalfC * kD>(value_ws + pid * (kC * kD) + vid * kHalfC * kD, kUbQOutBf);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
  }

  if (iter >= 1) {
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
  }
  if (iter >= 2) {
    wait_flag_dev(kWySeedsFree);
  }
  if (iter >= 1) {
    wait_flag_dev(kWySeedsFree);
  }
  pipe_barrier(PIPE_ALL);
#endif
}

// ============================================================================
// Stage 5 (Fused): ChunkHOFusedBf16Opt (ChunkH + ChunkO in ONE Pass!)
// ============================================================================
template <int32_t VParts>
AICORE inline void ChunkHOFusedBf16Impl(const WindowCtx& ctx,
                                        __gm__ bfloat16_t* k_ws,
                                        __gm__ bfloat16_t* w_ws,
                                        __gm__ bfloat16_t* u_ws,
                                        __gm__ float* g_ws,
                                        __gm__ bfloat16_t* qeff_ws,
                                        __gm__ bfloat16_t* aqk_ws,
                                        __gm__ uint8_t* stage_ws,
                                        __gm__ float* initial_state,
                                        __gm__ float* final_state,
                                        __gm__ bfloat16_t* o_out) {
  static_assert(VParts == 1 || VParts == 2 || VParts == 4);
  constexpr int32_t VDim = kD / VParts;
  constexpr int32_t HalfK = kD / 2;

  const int64_t cid = get_block_idx();
  const int64_t block_num = get_block_num();
  const int64_t total_work = ctx.batch * ctx.heads * VParts;

  __gm__ uint8_t* core_ws = stage_ws + cid * kStageWsPerCoreBytes;
  __gm__ float* ws_ws_ptr     = reinterpret_cast<__gm__ float*>(core_ws + 0);
  __gm__ bfloat16_t* ws_v_ptr = reinterpret_cast<__gm__ bfloat16_t*>(core_ws + 32768);
  __gm__ bfloat16_t* ws_s_ptr = reinterpret_cast<__gm__ bfloat16_t*>(core_ws + 65536);
  __gm__ float* ws_kv_ptr     = reinterpret_cast<__gm__ float*>(core_ws + 98304);

#if defined(__DAV_CUBE__)
  MatL1<bfloat16_t, kD, VDim> s_l1;
  MatL1<bfloat16_t, kC, VDim> v_l1;
  MatL1<bfloat16_t, kC, kD> w_l1[2], k_l1[2], qeff_l1;
  MatL1<bfloat16_t, kC, kC> aqk_l1;
  TASSIGN(s_l1,    0);
  TASSIGN(v_l1,    32768);
  TASSIGN(w_l1[0], 49152);
  TASSIGN(w_l1[1], 65536);
  TASSIGN(k_l1[0], 81920);
  TASSIGN(k_l1[1], 98304);
  TASSIGN(qeff_l1, 114688);
  TASSIGN(aqk_l1,  131072);

  MatL0A<bfloat16_t, kC, kD> l0a_w, l0a_q;
  MatL0A<bfloat16_t, kD, kC> l0a_k;
  MatL0A<bfloat16_t, kC, kC> l0a_aqk;
  TASSIGN(l0a_w,   0);
  TASSIGN(l0a_k,   16384);
  TASSIGN(l0a_q,   32768);
  TASSIGN(l0a_aqk, 49152);

  MatL0B<bfloat16_t, kD, VDim> l0b_s;
  MatL0B<bfloat16_t, kC, VDim> l0b_v;
  TASSIGN(l0b_s, 0);
  TASSIGN(l0b_v, 32768);

  pto::TileAcc<float, kC, VDim, kC, VDim> ws_l0;
  pto::TileAcc<float, kD, VDim, kD, VDim> kv_l0;
  pto::TileAcc<float, kC, VDim, kC, VDim> o_l0;
  TASSIGN(ws_l0, 0);
  TASSIGN(kv_l0, 32768);
  TASSIGN(o_l0,  98304);

  const int32_t out_stride = ctx.heads * kD;

  for (int64_t pid = cid; pid < total_work; pid += block_num) {
    const int64_t v_col = (pid % VParts) * VDim;
    const int64_t logical = pid / VParts;
    const int32_t head = static_cast<int32_t>(logical % ctx.heads);
    const int64_t seq = logical / ctx.heads;
    const int64_t bos = SeqBeginLocal(ctx, seq);
    const int64_t slen = SeqLen(ctx, seq);
    const int32_t nchunks = static_cast<int32_t>((slen + kC - 1) / kC);
    if (nchunks == 0) {
      continue;
    }
    int64_t chunk_offset = 0;
    if (!ctx.streaming) {
      for (int64_t s = 0; s < seq; ++s) {
        chunk_offset += (SeqLen(ctx, s) + kC - 1) / kC;
      }
    }

    {
      const int64_t pid0 = chunk_offset * ctx.heads + head;
      GmTensor2D<bfloat16_t> g_w0(w_ws + pid0 * (kC * kD), GmShape2D(kC, kD), GmStride2D(kD));
      GmTensor2D<bfloat16_t> g_k0(k_ws + pid0 * (kC * kD), GmShape2D(kC, kD), GmStride2D(kD));
      TLOAD(w_l1[0], g_w0);
      TLOAD(k_l1[0], g_k0);
    }

    for (int32_t ci = 0; ci < nchunks; ++ci) {
      const int32_t slot = ci & 1;
      const int32_t nxt = slot ^ 1;
      const int64_t chunk_pid = (chunk_offset + ci) * ctx.heads + head;
      const int64_t chunk_start = bos + static_cast<int64_t>(ci) * kC;
      const int64_t rem = slen - static_cast<int64_t>(ci) * kC;
      const int32_t valid = static_cast<int32_t>(rem < kC ? rem : kC);

      if (ci >= 1) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      }
      wait_flag_dev(3);
      {
        GmTensor2D<bfloat16_t> g_s(ws_s_ptr, GmShape2D(kD, VDim), GmStride2D(VDim));
        TLOAD(s_l1, g_s);
      }
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

      if (ci >= 1) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
      }
      if (ci + 1 < nchunks) {
        const int64_t next_pid = (chunk_offset + ci + 1) * ctx.heads + head;
        GmTensor2D<bfloat16_t> g_kn(k_ws + next_pid * (kC * kD), GmShape2D(kC, kD), GmStride2D(kD));
        TLOAD(k_l1[nxt], g_kn);
      }

      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
      if (ci >= 1) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      }
      TEXTRACT(l0a_w, w_l1[slot], 0, 0);
      TEXTRACT(l0b_s, s_l1, 0, 0);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
      if (ci >= 1) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
      }
      TMATMUL(ws_l0, l0a_w, l0b_s);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      {
        GmTensor2D<float> g_ws(ws_ws_ptr, GmShape2D(kC, VDim), GmStride2D(VDim));
        TSTORE(g_ws, ws_l0);
      }
      SetCrossFlag<PIPE_FIX>(0);
      set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);

      {
        MatL1ZN<bfloat16_t, kD, kC> kt;
        TRESHAPE(kt, k_l1[slot]);
        TEXTRACT(l0a_k, kt, 0, 0);
      }
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

      if (ci >= 1) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
      }
      wait_flag_dev(1);
      {
        GmTensor2D<bfloat16_t> g_v(ws_v_ptr, GmShape2D(kC, VDim), GmStride2D(VDim));
        TLOAD(v_l1, g_v);
      }
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

      if (ci >= 1) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
      }
      {
        GmTensor2D<bfloat16_t> g_qeff(qeff_ws + chunk_pid * (kC * kD), GmShape2D(kC, kD), GmStride2D(kD));
        GmTensor2D<bfloat16_t> g_aqk(aqk_ws + chunk_pid * (kC * kC), GmShape2D(kC, kC), GmStride2D(kC));
        TLOAD(qeff_l1, g_qeff);
        TLOAD(aqk_l1, g_aqk);
      }
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

      if (ci + 1 < nchunks) {
        const int64_t next_pid = (chunk_offset + ci + 1) * ctx.heads + head;
        GmTensor2D<bfloat16_t> g_wn(w_ws + next_pid * (kC * kD), GmShape2D(kC, kD), GmStride2D(kD));
        TLOAD(w_l1[nxt], g_wn);
      }

      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
      TEXTRACT(l0b_v, v_l1, 0, 0);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
      if (ci >= 1) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
      }
      TMATMUL(kv_l0, l0a_k, l0b_v);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);

      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
      {
        GmTensor2D<float> g_kv(ws_kv_ptr, GmShape2D(kD, VDim), GmStride2D(VDim));
        TSTORE(g_kv, kv_l0);
      }
      SetCrossFlag<PIPE_FIX>(2);
      set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);

      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
      TEXTRACT(l0a_q,   qeff_l1, 0, 0);
      TEXTRACT(l0a_aqk, aqk_l1,  0, 0);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
      if (ci >= 1) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
      }
      TMATMUL(o_l0, l0a_q, l0b_s);
      pipe_barrier(PIPE_M);
      TMATMUL_ACC(o_l0, o_l0, l0a_aqk, l0b_v);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);

      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
      {
        const int64_t out_off =
            ((ctx.win_start + chunk_start) * ctx.heads + head) * kD + v_col;
        GmTensor2D<bfloat16_t> g_out(o_out + out_off,
                                     GmShape2D(valid, VDim), GmStride2D(out_stride));
        DynAccTile<float, kC, VDim> o_store(valid, VDim);
        TASSIGN(o_store, 98304);
        TSTORE(g_out, o_store);
      }
      set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    }

    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    pipe_barrier(PIPE_ALL);
  }
  pipe_barrier(PIPE_ALL);
#endif

#if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int32_t vid = get_subblockid();

  constexpr int32_t kStateHalfF32 = HalfK * VDim * 4;
  constexpr int32_t kStateHalfBf  = HalfK * VDim * 2;
  constexpr int32_t kTileVF32     = kHalfC * VDim * 4;
  constexpr int32_t kTileVBf      = kHalfC * VDim * 2;

  constexpr int32_t kUbS      = 0;
  constexpr int32_t kUbSnapBf = kUbS + kStateHalfF32;
  constexpr int32_t kUbGTotal = kUbSnapBf + kStateHalfBf;
  constexpr int32_t kUbBrcGt  = kUbGTotal + 512;
  constexpr int32_t kUbUFp    = kUbBrcGt + 2048;
  constexpr int32_t kUbWsFp   = kUbUFp + kTileVF32;
  constexpr int32_t kUbKvFp   = kUbWsFp + kTileVF32;
  constexpr int32_t kUbUBf    = kUbKvFp + kStateHalfF32;
  constexpr int32_t kUbVBf    = kUbUBf + kTileVBf;
  static_assert(kUbVBf + kTileVBf <= 196608, "ChunkHOFused UB exceeds 192 KB");

  VecTile<float, HalfK, VDim> s_tile, kv_tile;
  VecTile<bfloat16_t, HalfK, VDim> snap_bf;
  VecTile<float, 1, HalfK> g_total_row;
  ColTile<HalfK> g_total_col;
  VecTile<float, HalfK, 8> brc_gt;
  VecTile<float, kHalfC, VDim> ws_fp;
  VecTile<bfloat16_t, kHalfC, VDim> v_bf_full;
  TASSIGN(s_tile,      kUbS);
  TASSIGN(kv_tile,     kUbKvFp);
  TASSIGN(snap_bf,     kUbSnapBf);
  TASSIGN(g_total_row, kUbGTotal);
  TASSIGN(g_total_col, kUbGTotal);
  TASSIGN(brc_gt,      kUbBrcGt);
  TASSIGN(ws_fp,       kUbWsFp);
  TASSIGN(v_bf_full,   kUbVBf);

  for (int64_t pid = cid; pid < total_work; pid += block_num) {
    const int64_t v_col = (pid % VParts) * VDim;
    const int64_t logical = pid / VParts;
    const int32_t head = static_cast<int32_t>(logical % ctx.heads);
    const int64_t seq = logical / ctx.heads;
    const int64_t bos = SeqBeginLocal(ctx, seq);
    const int64_t slen = SeqLen(ctx, seq);
    const int32_t nchunks = static_cast<int32_t>((slen + kC - 1) / kC);
    if (nchunks == 0) {
      continue;
    }
    int64_t chunk_offset = 0;
    if (!ctx.streaming) {
      for (int64_t s = 0; s < seq; ++s) {
        chunk_offset += (SeqLen(ctx, s) + kC - 1) / kC;
      }
    }

    SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
    {
      GmTensor2D<float> g_init(
          initial_state + (seq * ctx.heads + head) * (kD * kD) +
              vid * HalfK * kD + v_col,
          GmShape2D(HalfK, VDim), GmStride2D(kD));
      TLOAD(s_tile, g_init);
    }
    SetWaitFlag<PIPE_MTE2, PIPE_V>(0);

    Cvt1DStatic<bfloat16_t, float, HalfK * VDim>(kUbSnapBf, kUbS, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_V);
    SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
    Store1DStatic<bfloat16_t, HalfK * VDim>(ws_s_ptr + vid * HalfK * VDim, kUbSnapBf);
    SetCrossFlag<PIPE_MTE3>(3);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);

    for (int32_t ci = 0; ci < nchunks; ++ci) {
      const int64_t chunk_start = bos + static_cast<int64_t>(ci) * kC;
      const int64_t rem = slen - static_cast<int64_t>(ci) * kC;
      const int32_t valid = static_cast<int32_t>(rem < kC ? rem : kC);
      int32_t local_rows = valid - vid * kHalfC;
      if (local_rows < 0) local_rows = 0;
      if (local_rows > kHalfC) local_rows = kHalfC;
      const int64_t chunk_pid = (chunk_offset + ci) * ctx.heads + head;

      SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
      {
        const int64_t gt_off =
            (static_cast<int64_t>(head) * ctx.win_tokens + chunk_start +
             (valid - 1)) * kD + vid * HalfK;
        Load1DStatic<float, HalfK>(kUbGTotal, g_ws + gt_off);
      }
      if (local_rows > 0) {
        if constexpr (VParts == 1) {
          Load1D<bfloat16_t, kHalfC * kD>(
              kUbUBf, u_ws + chunk_pid * (kC * kD) + vid * kHalfC * kD,
              local_rows * kD);
        } else {
          VecTile<bfloat16_t, kHalfC, VDim, pto::DYNAMIC, VDim> u_bf(local_rows);
          TASSIGN(u_bf, kUbUBf);
          GmTensor2D<bfloat16_t> g_u(
              u_ws + chunk_pid * (kC * kD) + vid * kHalfC * kD + v_col,
              GmShape2D(local_rows, VDim), GmStride2D(kD));
          TLOAD(u_bf, g_u);
        }
      }
      SetWaitFlag<PIPE_MTE2, PIPE_V>(0);

      if (local_rows > 0) {
        Cvt1D<float, bfloat16_t, kHalfC * VDim>(
            kUbUFp, kUbUBf, local_rows * VDim, RoundMode::CAST_NONE);
      } else {
        ZeroF32Rows<kHalfC, VDim>(kUbUFp, kHalfC);
      }
      TMULS(g_total_row, g_total_row, kGateLn2);
      pipe_barrier(PIPE_V);
      TMINS(g_total_row, g_total_row, 0.0f);
      pipe_barrier(PIPE_V);
      TMAXS(g_total_row, g_total_row, -104.0f);
      pipe_barrier(PIPE_V);
      TEXP(g_total_row, g_total_row);
      pipe_barrier(PIPE_V);

      wait_flag_dev(0);
      SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
      Load1DStatic<float, kHalfC * VDim>(kUbWsFp, ws_ws_ptr + vid * kHalfC * VDim);
      SetWaitFlag<PIPE_MTE2, PIPE_V>(0);

      if (ci >= 1) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
      }
      if (local_rows > 0) {
        VecTile<float, kHalfC, VDim, pto::DYNAMIC, VDim> u_fp(local_rows);
        VecTile<float, kHalfC, VDim, pto::DYNAMIC, VDim> ws_dyn(local_rows);
        TASSIGN(u_fp,   kUbUFp);
        TASSIGN(ws_dyn, kUbWsFp);
        TSUB(u_fp, u_fp, ws_dyn);
        pipe_barrier(PIPE_V);
        Cvt1D<bfloat16_t, float, kHalfC * VDim>(
            kUbVBf, kUbUFp, local_rows * VDim, RoundMode::CAST_RINT);
        pipe_barrier(PIPE_V);
        if (local_rows < kHalfC) {
          ZeroBf16Rows<kHalfC, VDim>(kUbVBf + local_rows * VDim * sizeof(bfloat16_t),
                                     kHalfC - local_rows);
        }
      } else {
        ZeroBf16Rows<kHalfC, VDim>(kUbVBf, kHalfC);
      }

      SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
      Store1DStatic<bfloat16_t, kHalfC * VDim>(ws_v_ptr + vid * kHalfC * VDim, kUbVBf);
      SetCrossFlag<PIPE_MTE3>(1);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);

      // FP32 state decay S *= exp(g_total) for all VParts in {1, 2, 4}!
      TROWEXPANDMUL(s_tile, s_tile, g_total_col, brc_gt);
      pipe_barrier(PIPE_V);

      wait_flag_dev(2);
      SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
      Load1DStatic<float, HalfK * VDim>(kUbKvFp, ws_kv_ptr + vid * HalfK * VDim);
      SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
      TADD(s_tile, s_tile, kv_tile);
      pipe_barrier(PIPE_V);

      if (ci + 1 < nchunks) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        Cvt1DStatic<bfloat16_t, float, HalfK * VDim>(kUbSnapBf, kUbS, RoundMode::CAST_RINT);
        pipe_barrier(PIPE_V);
        SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
        Store1DStatic<bfloat16_t, HalfK * VDim>(ws_s_ptr + vid * HalfK * VDim, kUbSnapBf);
        SetCrossFlag<PIPE_MTE3>(3);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      } else {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
        GmTensor2D<float> g_fin(
            final_state + (seq * ctx.heads + head) * (kD * kD) +
                vid * HalfK * kD + v_col,
            GmShape2D(HalfK, VDim), GmStride2D(kD));
        TSTORE(g_fin, s_tile);
        SetWaitFlag<PIPE_MTE3, PIPE_V>(0);
      }
    }
    pipe_barrier(PIPE_ALL);
  }
  pipe_barrier(PIPE_ALL);
#endif
}

static AICORE __attribute__((noinline)) void ChunkHOFusedBf16Opt(const WindowCtx& ctx,
                                       __gm__ bfloat16_t* k_ws,
                                       __gm__ bfloat16_t* w_ws,
                                       __gm__ bfloat16_t* u_ws,
                                       __gm__ float* g_ws,
                                       __gm__ bfloat16_t* qeff_ws,
                                       __gm__ bfloat16_t* aqk_ws,
                                       __gm__ uint8_t* stage_ws,
                                       __gm__ float* initial_state,
                                       __gm__ float* final_state,
                                       __gm__ bfloat16_t* o_out) {
  const int64_t sh = ctx.batch * ctx.heads;
  const int64_t cores = static_cast<int64_t>(get_block_num());
  if (sh * 4 <= cores && ctx.win_tokens >= 128) {
    ChunkHOFusedBf16Impl<4>(ctx, k_ws, w_ws, u_ws, g_ws, qeff_ws, aqk_ws,
                            stage_ws, initial_state, final_state, o_out);
  } else if (sh * 2 <= cores && ctx.win_tokens >= 128) {
    ChunkHOFusedBf16Impl<2>(ctx, k_ws, w_ws, u_ws, g_ws, qeff_ws, aqk_ws,
                            stage_ws, initial_state, final_state, o_out);
  } else {
    ChunkHOFusedBf16Impl<1>(ctx, k_ws, w_ws, u_ws, g_ws, qeff_ws, aqk_ws,
                            stage_ws, initial_state, final_state, o_out);
  }
}

// ============================================================================
// Top-Level A2/A3 Pipeline Entry (TILING_KEY_IS(2))
// ============================================================================
AICORE inline void run_pipeline_a2a3(const kda_prefill::Args& a,
                                     const kda_prefill::TilingData& t,
                                     GM_ADDR workspace) {
  if (!kda_prefill::valid_metadata(a, t)) {
    return;
  }
  set_ffts_base_addr(t.ffts_addr);
  auto* ws = AscendC::GetUserWorkspace(workspace);
  const kda_prefill::Workspace w(t, kda_prefill::kAscend910bSmallChunkSize);

  auto* q_ws      = reinterpret_cast<__gm__ bfloat16_t*>(ws + w.q);
  auto* k_ws      = reinterpret_cast<__gm__ bfloat16_t*>(ws + w.k);
  auto* beta_ws   = reinterpret_cast<__gm__ float*>(ws + w.beta);
  auto* g_ws      = reinterpret_cast<__gm__ float*>(ws + w.g);
  auto* value_ws  = reinterpret_cast<__gm__ bfloat16_t*>(ws + w.value);
  auto* lower_ws  = reinterpret_cast<__gm__ float*>(ws + w.lower);
  auto* inv_ws    = reinterpret_cast<__gm__ bfloat16_t*>(ws + w.inverse);
  auto* aqk_ws    = reinterpret_cast<__gm__ bfloat16_t*>(ws + w.aqk);
  auto* u_ws      = reinterpret_cast<__gm__ bfloat16_t*>(ws + w.u);
  auto* w_ws      = reinterpret_cast<__gm__ bfloat16_t*>(ws + w.w);
  auto* stage_ws  = reinterpret_cast<__gm__ uint8_t*>(ws + w.h_ws);
  __gm__ float* state_buf[2] = {
      reinterpret_cast<__gm__ float*>(ws + w.initial),
      reinterpret_cast<__gm__ float*>(ws + w.final)};

  StateIoOpt<false>(a, t, state_buf[0]);

  const int64_t a2a3_win = kda_prefill::a2a3_stream_window_tokens(t.heads);
  const bool streaming = (t.batch == 1 && t.tokens > a2a3_win);
  const int64_t step = streaming ? a2a3_win : t.tokens;
  int32_t win_idx = 0;

  for (int64_t win_start = 0; win_start < t.tokens;
       win_start += step, ++win_idx) {
    const int64_t win_end =
        (win_start + step < t.tokens) ? (win_start + step) : t.tokens;
    WindowCtx ctx{a.cu,
                  t.batch,
                  win_start,
                  win_end - win_start,
                  t.tokens,
                  static_cast<int32_t>(t.heads),
                  streaming};

    PrepareOpt(a, t, ctx, q_ws, k_ws, value_ws, g_ws, beta_ws);
    kda_prefill::rendezvous();

    KktAqkCubeOpt(ctx, q_ws, k_ws, g_ws, lower_ws, aqk_ws, stage_ws);
    kda_prefill::rendezvous();

    InverseBf16Opt(ctx, lower_ws, beta_ws, inv_ws);
    kda_prefill::rendezvous();

    WyKdaOpt(ctx, q_ws, k_ws, value_ws, beta_ws, g_ws, inv_ws, u_ws, w_ws,
             stage_ws);
    kda_prefill::rendezvous();

    ChunkHOFusedBf16Opt(ctx, k_ws, w_ws, u_ws, g_ws, value_ws, aqk_ws,
                        stage_ws, state_buf[win_idx & 1],
                        state_buf[(win_idx + 1) & 1], a.output);
    kda_prefill::rendezvous();
  }

  StateIoOpt<true>(a, t, state_buf[win_idx & 1]);
  kda_prefill::rendezvous();
}

#endif  // defined(__CCE_AICORE__) && (__CCE_AICORE__ != 310)

}  // namespace kda_prefill_opt
