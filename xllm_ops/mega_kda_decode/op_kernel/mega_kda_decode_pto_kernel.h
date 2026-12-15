/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

#include <pto/pto-inst.hpp>

#include "kernel_operator.h"
#include "mega_kda_decode_tiling_data.h"

namespace mega_kda {
using namespace pto;

template <typename T, int R, int C, int VR = R, int VC = C>
using TileND = Tile<TileType::Vec, T, R, C, BLayout::RowMajor, VR, VC>;
template <int R, int VR = R>
using Column = Tile<TileType::Vec, float, R, 1, BLayout::ColMajor, VR, 1>;

AICORE inline void v_barrier() {
#if __CCE_AICORE__ == 220
  pipe_barrier(PIPE_V);
#endif
}

template <typename T, int R, int C, typename TileT>
AICORE inline void load(TileT& tile, __gm__ T* ptr) {
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<R * C, R * C, R * C, C, 1>> gm(
      ptr);
  TLOAD(tile, gm);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

template <typename T, int R, int C, typename TileT>
AICORE inline void store(__gm__ T* ptr, TileT& tile) {
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<R * C, R * C, R * C, C, 1>> gm(
      ptr);
  TSTORE(gm, tile);
  // A subsequent token/task may reuse every UB address below.
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}

struct Args {
  __gm__ bfloat16_t* qkv;
  __gm__ bfloat16_t* gate;
  __gm__ bfloat16_t* beta;
  __gm__ float* a_log;
  __gm__ float* gate_bias;
  __gm__ bfloat16_t* conv_weight;
  __gm__ bfloat16_t* conv_bias;
  __gm__ bfloat16_t* conv_in;
  __gm__ float* ssm_in;
  __gm__ const int32_t* offsets;
  __gm__ const int32_t* conv_read;
  __gm__ const int32_t* conv_write;
  __gm__ const int32_t* ssm_read;
  __gm__ const int32_t* ssm_write;
  __gm__ const int32_t* accepted;
  __gm__ bfloat16_t* output;
  __gm__ bfloat16_t* conv_out;
  __gm__ float* ssm_out;
};

#if __CCE_AICORE__ == 310
#include "mega_kda_decode_a5_dynamic.h"
#elif defined(__DAV_C220_VEC__)

// FP32 rounding of 1 / sqrt(kHeadDim).
constexpr float kQueryScale = 0.08838834764831845f;
static_assert(kHeadDim == 128, "Update the query scale for the head dimension");
constexpr int64_t kSsmHeadStride = kHeadDim * kHeadDim;

using StridedRow = Stride<1, 1, 1, DYNAMIC, 1>;

// ============================================================================
// Pure PTO-ISA A2/A3 (DAV_C220) Helpers (--cce-auto-sync=off)
// ============================================================================

template <typename DstT, typename SrcT, int32_t Elems>
AICORE inline void cvt_1d_static(int32_t dst_addr,
                                 int32_t src_addr,
                                 RoundMode mode) {
  TileND<DstT, 1, Elems> dst;
  TileND<SrcT, 1, Elems> src;
  TASSIGN(dst, dst_addr);
  TASSIGN(src, src_addr);
  TCVT<false>(dst, src, mode);
}

template <typename DstT, typename SrcT, int32_t MaxElems>
AICORE inline void cvt_1d_dyn(int32_t dst_addr,
                              int32_t src_addr,
                              int32_t count,
                              RoundMode mode) {
  TileND<DstT, 1, MaxElems, 1, DYNAMIC> dst(count);
  TileND<SrcT, 1, MaxElems, 1, DYNAMIC> src(count);
  TASSIGN(dst, dst_addr);
  TASSIGN(src, src_addr);
  TCVT<false>(dst, src, mode);
}

template <typename T, int R, int C, typename TileT>
AICORE inline void load_contiguous_async(TileT& tile, __gm__ T* ptr) {
  GlobalTensor<T, Shape<1, 1, 1, R, C>, Stride<R * C, R * C, R * C, C, 1>> gm(
      ptr);
  TLOAD(tile, gm);
}

template <typename T, int32_t Elems>
AICORE inline void load_1d_static_async(int32_t ub_addr, __gm__ T* ptr) {
  TileND<T, 1, Elems> tile;
  TASSIGN(tile, ub_addr);
  GlobalTensor<T, Shape<1, 1, 1, 1, Elems>,
               Stride<Elems, Elems, Elems, Elems, 1>> gm(ptr);
  TLOAD(tile, gm);
}

template <typename T, int R, int C, typename TileT>
AICORE inline void store_contiguous_async(__gm__ T* ptr, TileT& tile) {
  GlobalTensor<T, Shape<1, 1, 1, R, C>, Stride<R * C, R * C, R * C, C, 1>> gm(
      ptr);
  TSTORE(gm, tile);
}

template <typename T, int32_t Elems>
AICORE inline void store_1d_static_async(__gm__ T* ptr, int32_t ub_addr) {
  TileND<T, 1, Elems> tile;
  TASSIGN(tile, ub_addr);
  GlobalTensor<T, Shape<1, 1, 1, 1, Elems>,
               Stride<Elems, Elems, Elems, Elems, 1>> gm(ptr);
  TSTORE(gm, tile);
}

template <typename T, int R, int C, typename TileT>
AICORE inline void load_strided_static_async(TileT& tile,
                                             __gm__ T* ptr,
                                             int64_t row_stride) {
  GlobalTensor<T, Shape<1, 1, 1, R, C>, StridedRow> gm(
      ptr, {}, StridedRow(row_stride));
  TLOAD(tile, gm);
}

template <typename T, int R, int C, typename TileT>
AICORE inline void store_strided_static_async(__gm__ T* ptr,
                                              TileT& tile,
                                              int64_t row_stride) {
  GlobalTensor<T, Shape<1, 1, 1, R, C>, StridedRow> gm(
      ptr, {}, StridedRow(row_stride));
  TSTORE(gm, tile);
}

template <typename T, int C, typename TileT>
AICORE inline void load_strided_dyn_async(TileT& tile,
                                          __gm__ T* ptr,
                                          int64_t rows,
                                          int64_t row_stride) {
  using DynShape = Shape<1, 1, 1, DYNAMIC, C>;
  GlobalTensor<T, DynShape, StridedRow> gm(
      ptr, DynShape(rows), StridedRow(row_stride));
  TLOAD(tile, gm);
}

template <typename T, int C, typename TileT>
AICORE inline void store_strided_dyn_async(__gm__ T* ptr,
                                           TileT& tile,
                                           int64_t rows,
                                           int64_t row_stride) {
  using DynShape = Shape<1, 1, 1, DYNAMIC, C>;
  GlobalTensor<T, DynShape, StridedRow> gm(
      ptr, DynShape(rows), StridedRow(row_stride));
  TSTORE(gm, tile);
}

struct HeadWeightInfo {
  float gate_pre_scale;
  float neg_exp_a_log;
  float exp_a_log2;
  bool need_scale2;
};

// Issue async MTE2 load of per-head conv weights/bias into `work_addr` and
// gate bias into `gate_bias_addr` so small head weights precede 64 KB ssm_in.
AICORE inline void issue_head_weights_load(const Args& a,
                                           const TilingData& t,
                                           int64_t head,
                                           int32_t gate_bias_addr,
                                           int32_t work_addr) {
  const int64_t part_stride = t.heads * kHeadDim;
  const int64_t ch = head * kHeadDim;
  TileND<bfloat16_t, 12, 128> w_bf16;
  TileND<bfloat16_t, 3, 128> b_bf16;
  TileND<float, 1, 128> gate_bias;
  TASSIGN(w_bf16, work_addr);
  TASSIGN(b_bf16, work_addr + 12 * kHeadDim * sizeof(bfloat16_t));
  TASSIGN(gate_bias, gate_bias_addr);
  load_strided_static_async<bfloat16_t, 12, 128>(
      w_bf16, a.conv_weight + ch, part_stride);
  if (a.conv_bias != nullptr) {
    load_strided_static_async<bfloat16_t, 3, 128>(
        b_bf16, a.conv_bias + ch, part_stride);
  }
  load_contiguous_async<float, 1, 128>(gate_bias, a.gate_bias + ch);
}

// Convert loaded head weights in UB and derive overflow-safe a_log factors.
AICORE inline HeadWeightInfo convert_head_weights(const Args& a,
                                                  int64_t head,
                                                  int32_t conv_w_addr,
                                                  int32_t conv_bias_addr,
                                                  int32_t gate_bias_addr,
                                                  int32_t work_addr) {
  TileND<float, 3, 128> conv_bias;
  TileND<float, 1, 128> gate_bias;
  TileND<float, 1, 8> a_log_tmp;
  TASSIGN(conv_bias, conv_bias_addr);
  TASSIGN(gate_bias, gate_bias_addr);
  TASSIGN(a_log_tmp, work_addr + 16 * kHeadDim * sizeof(bfloat16_t));

  cvt_1d_static<float, bfloat16_t, 12 * 128>(
      conv_w_addr, work_addr, RoundMode::CAST_NONE);
  if (a.conv_bias != nullptr) {
    cvt_1d_static<float, bfloat16_t, 3 * 128>(
        conv_bias_addr, work_addr + 12 * kHeadDim * sizeof(bfloat16_t),
        RoundMode::CAST_NONE);
  } else {
    TEXPANDS(conv_bias, 0.0f);
  }

  const float a_log_val = a.a_log[head];
  float s_pre = 1.0f;
  float arg = a_log_val;
  float s2_const = 1.0f;
  bool dup_exp = false;
  if (a_log_val > 88.0f) {
    arg = (a_log_val < 176.0f ? a_log_val : 176.0f) * 0.5f;
    dup_exp = true;
  } else if (a_log_val < -87.0f) {
    s_pre = 0x1p-126f;
    arg = a_log_val + 87.33654475055512f;  // 126 * ln(2)
  } else if (a_log_val < 0.0f) {
    s_pre = 0.5f;
    s2_const = 2.0f;
  }
  if (s_pre != 1.0f) {
    TMULS(gate_bias, gate_bias, s_pre);
  }
  TEXPANDS(a_log_tmp, arg);
  v_barrier();
  TEXP(a_log_tmp, a_log_tmp);
  v_barrier();
  set_flag(PIPE_V, PIPE_S, EVENT_ID7);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
  const float exp_arg = a_log_tmp.GetValue(0);
  return HeadWeightInfo{
      s_pre, -exp_arg, dup_exp ? exp_arg : s2_const, dup_exp || (s2_const != 1.0f)};
}

AICORE inline HeadWeightInfo load_head_weights_sync(const Args& a,
                                                    const TilingData& t,
                                                    int64_t head,
                                                    int32_t conv_w_addr,
                                                    int32_t conv_bias_addr,
                                                    int32_t gate_bias_addr,
                                                    int32_t work_addr) {
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  issue_head_weights_load(a, t, head, gate_bias_addr, work_addr);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  return convert_head_weights(
      a, head, conv_w_addr, conv_bias_addr, gate_bias_addr, work_addr);
}

// ============================================================================
// Pure PTO-ISA Recurrence Primitives
// - Uses Dynamic ValidRow when SubRows == 64 so TROWSUM uses the exact
//   vadd(lo, hi) + vcadd reduction order matching 32-row PUBLIC_COMPAT.
// ============================================================================

template <int32_t VRows, int32_t SubRows>
AICORE inline void matvec_row_major(int32_t dst_addr,
                                    int32_t h_addr,
                                    TileND<float, 1, 128>& vec,
                                    int32_t product_addr,
                                    int32_t reduce_work_addr) {
  static_assert(VRows % SubRows == 0);
  constexpr int32_t kChunks = VRows / SubRows;
  constexpr int32_t kRowBytes = kHeadDim * sizeof(float);
  if constexpr (SubRows == 64) {
    TileND<float, 64, 128, DYNAMIC, 128> h_chunk(64);
    TileND<float, 64, 128, DYNAMIC, 128> prod(64);
    TileND<float, 64, 64, DYNAMIC, 64> work(64);
    Column<64, DYNAMIC> dst_chunk(64);
    TASSIGN(prod, product_addr);
    TASSIGN(work, reduce_work_addr);
    for (int32_t c = 0; c < kChunks; ++c) {
      TASSIGN(h_chunk, h_addr + c * SubRows * kRowBytes);
      TASSIGN(dst_chunk, dst_addr + c * SubRows * sizeof(float));
      TCOLEXPANDMUL(prod, h_chunk, vec);
      v_barrier();
      TROWSUM(dst_chunk, prod, work);
      v_barrier();
    }
  } else {
    TileND<float, SubRows, 128> h_chunk;
    TileND<float, SubRows, 128> prod;
    TileND<float, SubRows, 64> work;
    Column<SubRows> dst_chunk;
    TASSIGN(prod, product_addr);
    TASSIGN(work, reduce_work_addr);
    for (int32_t c = 0; c < kChunks; ++c) {
      TASSIGN(h_chunk, h_addr + c * SubRows * kRowBytes);
      TASSIGN(dst_chunk, dst_addr + c * SubRows * sizeof(float));
      TCOLEXPANDMUL(prod, h_chunk, vec);
      v_barrier();
      TROWSUM(dst_chunk, prod, work);
      v_barrier();
    }
  }
}

template <int32_t VRows, int32_t SubRows>
AICORE inline void decay_and_matvec_k(int32_t h_dst_addr,
                                      int32_t h_src_addr,
                                      TileND<float, 1, 128>& decay_row,
                                      TileND<float, 1, 128>& k_row,
                                      int32_t pred_addr,
                                      int32_t product_addr,
                                      int32_t reduce_work_addr) {
  TileND<float, VRows, 128> h_dst;
  TileND<float, VRows, 128> h_src;
  TASSIGN(h_dst, h_dst_addr);
  TASSIGN(h_src, h_src_addr);
  TCOLEXPANDMUL(h_dst, h_src, decay_row);
  v_barrier();
  matvec_row_major<VRows, SubRows>(
      pred_addr, h_dst_addr, k_row, product_addr, reduce_work_addr);
}

template <int32_t VRows, int32_t SubRows, bool HoistBrc = true>
AICORE inline void compute_delta_and_rank1(int32_t h_dst_addr,
                                           TileND<float, 1, 128>& k_row,
                                           int32_t v_slice_addr,
                                           int32_t pred_addr,
                                           int32_t delta_addr,
                                           float beta_val,
                                           int32_t product_addr,
                                           int32_t k_mat_addr,
                                           int32_t brc_delta_addr) {
  static_assert(VRows % SubRows == 0);
  constexpr int32_t kChunks = VRows / SubRows;
  constexpr int32_t kRowBytes = kHeadDim * sizeof(float);

  TileND<float, 1, VRows> v_slice;
  TileND<float, 1, VRows> pred_row;
  TileND<float, 1, VRows> delta_row;
  TASSIGN(v_slice, v_slice_addr);
  TASSIGN(pred_row, pred_addr);
  TASSIGN(delta_row, delta_addr);

  TSUB(delta_row, v_slice, pred_row);
  v_barrier();
  TMULS(delta_row, delta_row, beta_val);
  v_barrier();

  if constexpr (kChunks == 1) {
    // Single-chunk path (VRows == 32 or 64): build k_row matrix directly in
    // product_addr and broadcast delta once via TROWEXPAND (1 vbrcb).
    TileND<float, SubRows, 128> h_chunk;
    TileND<float, SubRows, 128> prod;
    TileND<float, SubRows, 8> brc_delta;
    Column<SubRows> delta_col;
    TASSIGN(h_chunk, h_dst_addr);
    TASSIGN(prod, product_addr);
    TASSIGN(brc_delta, brc_delta_addr);
    TASSIGN(delta_col, delta_addr);

    TROWEXPAND(brc_delta, delta_col);
    TEXPANDS(prod, 0.0f);
    v_barrier();
    TCOLEXPANDADD(prod, prod, k_row);
    v_barrier();
    TROWEXPANDMUL(prod, prod, brc_delta);
    v_barrier();
    TADD(h_chunk, h_chunk, prod);
    v_barrier();
  } else {
    // Multi-chunk path (VRows == 128): build SubRows x 128 k_mat ONCE so the
    // per-chunk loop only issues TROWEXPANDMUL (1 vmul) + TADD (1 vadd)!
    TileND<float, SubRows, 128> k_mat;
    TileND<float, SubRows, 128> prod;
    TileND<float, SubRows, 128> h_chunk;
    TASSIGN(k_mat, k_mat_addr);
    TASSIGN(prod, product_addr);

    if constexpr (HoistBrc) {
      TileND<float, VRows, 8> brc_all;
      Column<VRows> delta_all;
      TASSIGN(brc_all, brc_delta_addr);
      TASSIGN(delta_all, delta_addr);
      TROWEXPAND(brc_all, delta_all);
    }
    TEXPANDS(k_mat, 0.0f);
    v_barrier();
    TCOLEXPANDADD(k_mat, k_mat, k_row);
    v_barrier();

    TileND<float, SubRows, 8> brc_chunk;
    if constexpr (HoistBrc) {
      for (int32_t c = 0; c < kChunks; ++c) {
        TASSIGN(h_chunk, h_dst_addr + c * SubRows * kRowBytes);
        TASSIGN(brc_chunk, brc_delta_addr + c * SubRows * 8 * sizeof(float));
        TROWEXPANDMUL(prod, k_mat, brc_chunk);
        v_barrier();
        TADD(h_chunk, h_chunk, prod);
        v_barrier();
      }
    } else {
      Column<SubRows> delta_col;
      TASSIGN(brc_chunk, brc_delta_addr);
      for (int32_t c = 0; c < kChunks; ++c) {
        TASSIGN(h_chunk, h_dst_addr + c * SubRows * kRowBytes);
        TASSIGN(delta_col, delta_addr + c * SubRows * sizeof(float));
        TROWEXPANDMUL(prod, k_mat, delta_col, brc_chunk);
        v_barrier();
        TADD(h_chunk, h_chunk, prod);
        v_barrier();
      }
    }
  }
}

// ============================================================================
// Pure PTO-ISA Single-Token Frontend:
// Conv1d(4 taps) + SiLU (fast path + x<-80 fallback) + Q/K L2Norm (fast path
// + zero/subnormal/overflow 16/max fallback) + Gate (+ optional Beta).
// Requires `work_addr` >= 13,216 bytes of scratch UB.
// ============================================================================
template <bool PublicCompat, bool ComputeBeta>
AICORE inline float conv_silu_norm_gate_beta(int32_t qkv_out_addr,
                                             int32_t decay_addr,
                                             int32_t win_bf16_addr,
                                             int32_t gate_bf16_addr,
                                             int32_t conv_w_addr,
                                             int32_t conv_bias_addr,
                                             int32_t gate_bias_addr,
                                             const HeadWeightInfo& hw,
                                             int32_t work_addr,
                                             int32_t ones_addr,
                                             int32_t neg_five_addr,
                                             int32_t beta_bf16_addr,
                                             int32_t beta_fp32_addr) {
  constexpr int32_t kTapBytes = 3 * kHeadDim * sizeof(float);  // 1536 B
  const int32_t win_fp_addr = work_addr;                       // 6144 B
  const int32_t acc3_addr = work_addr + 6144;                  // 1536 B
  const int32_t tmp3_addr = work_addr + 7680;                  // 1536 B
  const int32_t narrow_addr = work_addr + 9216;                // 3072 B (aliases round_bf16)
  const int32_t norm_work_addr = work_addr + 12288;            // 512 B
  const int32_t min_col_addr = work_addr + 12800;              // 32 B
  const int32_t norm_row_addr = work_addr + 12832;             // 32 B
  const int32_t sqrt_row_addr = work_addr + 12864;             // 32 B
  const int32_t sixteen_addr = work_addr + 12896;              // 32 B
  const int32_t inv_m_addr = work_addr + 12928;                // 32 B
  const int32_t brc_norm_addr = work_addr + 12960;             // 256 B (end 13216)

  TileND<bfloat16_t, 12, 128> win_bf16;
  TileND<bfloat16_t, 1, 128> gate_bf16;
  TileND<float, 12, 128> win_fp32;
  TileND<half, 12, 128> narrow_fp16;
  TileND<float, 3, 128> acc3;
  TileND<float, 3, 128> tmp3;
  TileND<float, 3, 128> conv_bias;
  TileND<float, 1, 128> gate_bias;
  TileND<float, 1, 128> decay;
  TileND<float, 1, 128> ones128;
  TileND<float, 1, 128> neg_five128;
  TileND<bfloat16_t, 3, 128> round_bf16;
  TileND<float, 3, 128> qkv_out;

  TASSIGN(win_bf16, win_bf16_addr);
  TASSIGN(gate_bf16, gate_bf16_addr);
  TASSIGN(win_fp32, win_fp_addr);
  TASSIGN(narrow_fp16, narrow_addr);
  TASSIGN(acc3, acc3_addr);
  TASSIGN(tmp3, tmp3_addr);
  TASSIGN(conv_bias, conv_bias_addr);
  TASSIGN(gate_bias, gate_bias_addr);
  TASSIGN(decay, decay_addr);
  TASSIGN(ones128, ones_addr);
  TASSIGN(neg_five128, neg_five_addr);
  TASSIGN(round_bf16, narrow_addr);
  TASSIGN(qkv_out, qkv_out_addr);

  TileND<bfloat16_t, 1, 16> beta_bf16;
  TileND<float, 1, 16> beta_fp32;
  TileND<float, 1, 16> ones16;
  if constexpr (ComputeBeta) {
    TASSIGN(beta_bf16, beta_bf16_addr);
    TASSIGN(beta_fp32, beta_fp32_addr);
    TASSIGN(ones16, ones_addr);
  }

  // 1. Convert 4 conv taps + gate (+ beta) using 1D TCVT<false>.
  cvt_1d_static<float, bfloat16_t, 12 * 128>(
      win_fp_addr, win_bf16_addr, RoundMode::CAST_NONE);
  TCVT<false>(decay, gate_bf16, RoundMode::CAST_NONE);
  if constexpr (ComputeBeta) {
    TCVT<false>(beta_fp32, beta_bf16, RoundMode::CAST_NONE);
  }
  v_barrier();

  if constexpr (!PublicCompat) {
    cvt_1d_static<half, float, 12 * 128>(
        narrow_addr, win_fp_addr, RoundMode::CAST_RINT);
    if (hw.gate_pre_scale != 1.0f) {
      TMULS(decay, decay, hw.gate_pre_scale);
    }
    if constexpr (ComputeBeta) {
      TMULS(beta_fp32, beta_fp32, -1.0f);
    }
    v_barrier();
    cvt_1d_static<float, half, 12 * 128>(
        win_fp_addr, narrow_addr, RoundMode::CAST_NONE);
    TADD(decay, decay, gate_bias);
    if constexpr (ComputeBeta) {
      TMINS(beta_fp32, beta_fp32, 88.5f);
    }
    v_barrier();
  } else {
    if (hw.gate_pre_scale != 1.0f) {
      TMULS(decay, decay, hw.gate_pre_scale);
    }
    if constexpr (ComputeBeta) {
      TMULS(beta_fp32, beta_fp32, -1.0f);
    }
    if (hw.gate_pre_scale != 1.0f || ComputeBeta) {
      v_barrier();
    }
    TADD(decay, decay, gate_bias);
    if constexpr (ComputeBeta) {
      TMINS(beta_fp32, beta_fp32, 88.5f);
    }
    v_barrier();
  }

  // 2. Conv1d 4 taps in exact tap order + interleaved Gate & Beta.
  TileND<float, 3, 128> win_tap;
  TileND<float, 3, 128> w_tap;
  TASSIGN(win_tap, win_fp_addr);
  TASSIGN(w_tap, conv_w_addr);
  TMUL(tmp3, win_tap, w_tap);
  TMULS(decay, decay, hw.neg_exp_a_log);
  if constexpr (ComputeBeta) {
    TEXP(beta_fp32, beta_fp32);
  }
  v_barrier();

  TADD(acc3, conv_bias, tmp3);
  if (hw.need_scale2) {
    TMULS(decay, decay, hw.exp_a_log2);
  }
  if constexpr (ComputeBeta) {
    TADDS(beta_fp32, beta_fp32, 1.0f);
  }
  v_barrier();

  // Tap 1
  TASSIGN(win_tap, win_fp_addr + kTapBytes);
  TASSIGN(w_tap, conv_w_addr + kTapBytes);
  TMULADDDST(acc3, win_tap, w_tap);
  TEXP(decay, decay);
  if constexpr (ComputeBeta) {
    TDIV(beta_fp32, ones16, beta_fp32);
  }
  v_barrier();

  // Tap 2
  TASSIGN(win_tap, win_fp_addr + 2 * kTapBytes);
  TASSIGN(w_tap, conv_w_addr + 2 * kTapBytes);
  TMULADDDST(acc3, win_tap, w_tap);
  TADDS(decay, decay, 1.0f);
  v_barrier();

  // Tap 3
  TASSIGN(win_tap, win_fp_addr + 3 * kTapBytes);
  TASSIGN(w_tap, conv_w_addr + 3 * kTapBytes);
  TMULADDDST(acc3, win_tap, w_tap);
  if constexpr (PublicCompat) {
    TDIV(decay, ones128, decay);
  } else {
    TDIV(decay, neg_five128, decay);
  }
  v_barrier();

  // 3. Pre-SiLU BF16 rounding + finish Gate.
  cvt_1d_static<bfloat16_t, float, 3 * 128>(
      narrow_addr, acc3_addr, RoundMode::CAST_RINT);
  if constexpr (PublicCompat) {
    TMULS(decay, decay, -5.0f);
  } else {
    TEXP(decay, decay);
  }
  v_barrier();

  cvt_1d_static<float, bfloat16_t, 3 * 128>(
      acc3_addr, narrow_addr, RoundMode::CAST_NONE);
  if constexpr (PublicCompat) {
    TEXP(decay, decay);
  }
  v_barrier();

  // 4. Zero-stall fast-path SiLU with hidden min(acc3) check (+ beta sync!).
  TileND<float, 3, 128> silu_reg;
  TileND<float, 3, 64> min_work3;
  Column<8, 3> min_col3;
  TASSIGN(silu_reg, win_fp_addr);
  TASSIGN(min_work3, win_fp_addr + kTapBytes);
  TASSIGN(min_col3, min_col_addr);

  TMULS(tmp3, acc3, -1.0f);
  TROWMIN(min_col3, acc3, min_work3);
  set_flag(PIPE_V, PIPE_S, EVENT_ID7);
  v_barrier();

  TEXP(tmp3, tmp3);
  v_barrier();
  TADDS(tmp3, tmp3, 1.0f);
  v_barrier();
  TDIV(silu_reg, acc3, tmp3);
  v_barrier();
  cvt_1d_static<bfloat16_t, float, 3 * 128>(
      narrow_addr, win_fp_addr, RoundMode::CAST_RINT);
  v_barrier();
  cvt_1d_static<float, bfloat16_t, 3 * 128>(
      qkv_out_addr, narrow_addr, RoundMode::CAST_NONE);
  v_barrier();

  wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
  float beta_val = 0.0f;
  if constexpr (ComputeBeta) {
    beta_val = beta_fp32.GetValue(0);
  }
  const float m0 = min_col3.GetValue(0);
  const float m1 = min_col3.GetValue(1);
  const float m2 = min_col3.GetValue(2);
  const float min_acc = (m0 < m1 ? (m0 < m2 ? m0 : m2) : (m1 < m2 ? m1 : m2));
  if (__builtin_expect(min_acc < -80.0f, 0)) {
    TileND<float, 3, 128> x_pos;
    TileND<float, 3, 128> x_neg;
    TASSIGN(x_pos, win_fp_addr);
    TASSIGN(x_neg, win_fp_addr + kTapBytes);
    TMAXS(x_pos, acc3, 0.0f);
    TMINS(x_neg, acc3, 0.0f);
    v_barrier();
    TSUB(tmp3, x_neg, x_pos);
    v_barrier();
    TEXP(tmp3, tmp3);
    TMAXS(x_neg, x_neg, -120.0f);
    v_barrier();
    TMULADDDST(x_pos, x_neg, tmp3);
    v_barrier();
    TADDS(tmp3, tmp3, 1.0f);
    v_barrier();
    TDIV(x_pos, x_pos, tmp3);
    v_barrier();
    cvt_1d_static<bfloat16_t, float, 3 * 128>(
        narrow_addr, win_fp_addr, RoundMode::CAST_RINT);
    v_barrier();
    cvt_1d_static<float, bfloat16_t, 3 * 128>(
        qkv_out_addr, narrow_addr, RoundMode::CAST_NONE);
    v_barrier();
  }

  // 5. Zero-stall fast-path L2Norm on Q and K (contiguous 2x128 at qkv_out_addr).
  TileND<float, 2, 128> qk_out;
  TileND<float, 2, 128> tmp2;
  TileND<float, 2, 64> norm_work2;
  TileND<float, 1, 8> norm_row8;
  Column<8, 2> norm_col2;
  TileND<float, 1, 8> sqrt_row8;
  Column<8, 2> sqrt_col2;
  TileND<float, 8, 8> brc_norm2;
  TileND<float, 1, 128> q_row;
  TASSIGN(qk_out, qkv_out_addr);
  TASSIGN(tmp2, tmp3_addr);
  TASSIGN(norm_work2, norm_work_addr);
  TASSIGN(norm_row8, norm_row_addr);
  TASSIGN(norm_col2, norm_row_addr);
  TASSIGN(sqrt_row8, sqrt_row_addr);
  TASSIGN(sqrt_col2, sqrt_row_addr);
  TASSIGN(brc_norm2, brc_norm_addr);
  TASSIGN(q_row, qkv_out_addr);

  TEXPANDS(norm_row8, 1.0f);
  TMUL(tmp2, qk_out, qk_out);
  v_barrier();
  TROWSUM(norm_col2, tmp2, norm_work2);
  set_flag(PIPE_V, PIPE_S, EVENT_ID7);
  v_barrier();

  TSQRT(sqrt_row8, norm_row8);
  v_barrier();
  TROWEXPANDDIV(qk_out, qk_out, sqrt_col2, brc_norm2);
  v_barrier();
  TMULS(q_row, q_row, kQueryScale);
  v_barrier();

  wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
  const float nq = norm_row8.GetValue(0);
  const float nk = norm_row8.GetValue(1);
  if (__builtin_expect(
          !(nq >= 0x1p-112f && nq <= 0x1p119f && nk >= 0x1p-112f && nk <= 0x1p119f),
          0)) {
    TileND<float, 1, 8> sixteen_row8;
    TileND<float, 1, 8> inv_m_row8;
    Column<8, 2> inv_m_col2;
    TASSIGN(sixteen_row8, sixteen_addr);
    TASSIGN(inv_m_row8, inv_m_addr);
    TASSIGN(inv_m_col2, inv_m_addr);

    cvt_1d_static<float, bfloat16_t, 2 * 128>(
        qkv_out_addr, narrow_addr, RoundMode::CAST_NONE);
    TEXPANDS(sixteen_row8, 16.0f);
    TEXPANDS(norm_row8, 1.0f);
    v_barrier();
    TABS(tmp2, qk_out);
    v_barrier();
    TROWMAX(norm_col2, tmp2, norm_work2);
    v_barrier();
    TMAXS(norm_row8, norm_row8, 0x1p-120f);
    v_barrier();
    TDIV(inv_m_row8, sixteen_row8, norm_row8);
    v_barrier();
    TROWEXPANDMUL(qk_out, qk_out, inv_m_col2, brc_norm2);
    v_barrier();
    TMUL(tmp2, qk_out, qk_out);
    v_barrier();
    TROWSUM(norm_col2, tmp2, norm_work2);
    v_barrier();
    TMAXS(norm_row8, norm_row8, 0x1p-24f);
    v_barrier();
    TSQRT(norm_row8, norm_row8);
    v_barrier();
    TROWEXPANDDIV(qk_out, qk_out, norm_col2, brc_norm2);
    v_barrier();
    TMULS(q_row, q_row, kQueryScale);
    v_barrier();
  }
  return beta_val;
}

// ============================================================================
// Pure PTO-ISA Batched MTP Frontend (B in [1..4] tokens + all cnt betas).
// Uses h1_scratch_addr (>= 16,384 B) and work_addr (>= 18,432 B).
// ============================================================================
template <int32_t MaxBetaRows>
AICORE inline void batch_mtp_frontend(int32_t B,
                                      int32_t qk_batch_addr,
                                      int32_t v_batch_addr,
                                      int32_t decay_batch_addr,
                                      int32_t win_bf16_addr,
                                      int32_t gate_bf16_addr,
                                      int32_t beta_bf16_addr,
                                      int32_t beta_fp32_addr,
                                      int32_t conv_w_addr,
                                      int32_t conv_bias_addr,
                                      int32_t gate_bias_addr,
                                      const HeadWeightInfo& hw,
                                      int32_t h1_scratch_addr,
                                      int32_t work_addr,
                                      int32_t ones_addr,
                                      int32_t neg_five_addr) {
  constexpr int32_t kTapBytes = 3 * kHeadDim * sizeof(float);  // 1536 B
  const int32_t win_rows = (B + 3) * 3;
  const int32_t tok_rows = B * 3;
  const int32_t qk_rows = B * 2;

  // h1_scratch_addr (>= 16384 B):
  //   Conv phase: [0..10752) win_fp32 (21x128), [10752..16128) narrow_fp16 (21x128)
  //   SiLU phase: [0..6144) silu_reg/x_pos (12x128), [6144..12288) x_neg (12x128),
  //               [12288..15360) min_work (12x64)
  // work_addr (>= 18432 B):
  //   [0..6144) acc_batch, [6144..12288) tmp_batch, [12288..15360) round_bf16,
  //   [15360..17408) norm_work (8x64), [17408..17856) scalar cols + brc_norm
  const int32_t win_fp_addr = h1_scratch_addr;
  const int32_t narrow_fp16_addr = h1_scratch_addr + 10752;
  const int32_t acc_batch_addr = work_addr;
  const int32_t tmp_batch_addr = work_addr + 6144;
  const int32_t round_bf16_addr = work_addr + 12288;
  const int32_t norm_work_addr = work_addr + 15360;
  const int32_t min_col_addr = work_addr + 17408;
  const int32_t norm_row_addr = work_addr + 17472;
  const int32_t sqrt_row_addr = work_addr + 17504;
  const int32_t sixteen_addr = work_addr + 17536;
  const int32_t inv_m_addr = work_addr + 17568;
  const int32_t brc_norm_addr = work_addr + 17600;

  TileND<float, 4, 128, DYNAMIC, 128> decay_view(B);
  TileND<float, MaxBetaRows, 16> beta_fp_all;
  TileND<float, 1, 16> ones16;
  TileND<float, 1, 128> gate_bias;
  TileND<float, 1, 128> neg_five128;
  TileND<float, 3, 128> conv_bias;

  TASSIGN(decay_view, decay_batch_addr);
  TASSIGN(beta_fp_all, beta_fp32_addr);
  TASSIGN(ones16, ones_addr);
  TASSIGN(gate_bias, gate_bias_addr);
  TASSIGN(neg_five128, neg_five_addr);
  TASSIGN(conv_bias, conv_bias_addr);

  // 1. Convert all (B+3) unique conv taps + all B gates + all betas via 1D TCVT<false>.
  cvt_1d_dyn<float, bfloat16_t, 21 * 128>(
      win_fp_addr, win_bf16_addr, win_rows * 128, RoundMode::CAST_NONE);
  cvt_1d_dyn<float, bfloat16_t, 4 * 128>(
      decay_batch_addr, gate_bf16_addr, B * 128, RoundMode::CAST_NONE);
  cvt_1d_static<float, bfloat16_t, MaxBetaRows * 16>(
      beta_fp32_addr, beta_bf16_addr, RoundMode::CAST_NONE);
  v_barrier();

  cvt_1d_dyn<half, float, 21 * 128>(
      narrow_fp16_addr, win_fp_addr, win_rows * 128, RoundMode::CAST_RINT);
  if (hw.gate_pre_scale != 1.0f) {
    TMULS(decay_view, decay_view, hw.gate_pre_scale);
  }
  TMULS(beta_fp_all, beta_fp_all, -1.0f);
  v_barrier();

  cvt_1d_dyn<float, half, 21 * 128>(
      win_fp_addr, narrow_fp16_addr, win_rows * 128, RoundMode::CAST_NONE);
  TCOLEXPANDADD(decay_view, decay_view, gate_bias);
  TMINS(beta_fp_all, beta_fp_all, 88.5f);
  v_barrier();

  TEXP(beta_fp_all, beta_fp_all);
  // 2. Conv1d across all B tokens in exact tap order + interleaved Gate & Beta.
  TileND<float, 3, 128> win_tap;
  TileND<float, 3, 128> w_tap;
  TileND<float, 3, 128> acc_b;
  TileND<float, 3, 128> tmp_b;

  TASSIGN(w_tap, conv_w_addr);
  for (int32_t b = 0; b < B; ++b) {
    TASSIGN(win_tap, win_fp_addr + b * kTapBytes);
    TASSIGN(tmp_b, tmp_batch_addr + b * kTapBytes);
    TMUL(tmp_b, win_tap, w_tap);
  }
  TMULS(decay_view, decay_view, hw.neg_exp_a_log);
  v_barrier();

  for (int32_t b = 0; b < B; ++b) {
    TASSIGN(acc_b, acc_batch_addr + b * kTapBytes);
    TASSIGN(tmp_b, tmp_batch_addr + b * kTapBytes);
    TADD(acc_b, conv_bias, tmp_b);
  }
  if (hw.need_scale2) {
    TMULS(decay_view, decay_view, hw.exp_a_log2);
  }
  TADDS(beta_fp_all, beta_fp_all, 1.0f);
  v_barrier();

  TASSIGN(w_tap, conv_w_addr + kTapBytes);
  for (int32_t b = 0; b < B; ++b) {
    TASSIGN(acc_b, acc_batch_addr + b * kTapBytes);
    TASSIGN(win_tap, win_fp_addr + (b + 1) * kTapBytes);
    TMULADDDST(acc_b, win_tap, w_tap);
  }
  TEXP(decay_view, decay_view);
  TCOLEXPANDDIV(beta_fp_all, ones16, beta_fp_all);
  v_barrier();

  TASSIGN(w_tap, conv_w_addr + 2 * kTapBytes);
  for (int32_t b = 0; b < B; ++b) {
    TASSIGN(acc_b, acc_batch_addr + b * kTapBytes);
    TASSIGN(win_tap, win_fp_addr + (b + 2) * kTapBytes);
    TMULADDDST(acc_b, win_tap, w_tap);
  }
  TADDS(decay_view, decay_view, 1.0f);
  v_barrier();

  TASSIGN(w_tap, conv_w_addr + 3 * kTapBytes);
  for (int32_t b = 0; b < B; ++b) {
    TASSIGN(acc_b, acc_batch_addr + b * kTapBytes);
    TASSIGN(win_tap, win_fp_addr + (b + 3) * kTapBytes);
    TMULADDDST(acc_b, win_tap, w_tap);
  }
  TCOLEXPANDDIV(decay_view, neg_five128, decay_view);
  v_barrier();

  // 3. Pre-SiLU BF16 rounding + finish all B Gates.
  TileND<float, 12, 128, DYNAMIC, 128> acc_all(tok_rows);
  TileND<float, 12, 128, DYNAMIC, 128> tmp_all(tok_rows);
  TileND<float, 12, 128, DYNAMIC, 128> silu_reg(tok_rows);
  TileND<float, 12, 64, DYNAMIC, 64> min_work(tok_rows);
  Column<16, DYNAMIC> min_col(tok_rows);

  TASSIGN(acc_all, acc_batch_addr);
  TASSIGN(tmp_all, tmp_batch_addr);
  TASSIGN(silu_reg, h1_scratch_addr);
  TASSIGN(min_work, h1_scratch_addr + 12288);
  TASSIGN(min_col, min_col_addr);

  cvt_1d_dyn<bfloat16_t, float, 12 * 128>(
      round_bf16_addr, acc_batch_addr, tok_rows * 128, RoundMode::CAST_RINT);
  TEXP(decay_view, decay_view);
  v_barrier();

  cvt_1d_dyn<float, bfloat16_t, 12 * 128>(
      acc_batch_addr, round_bf16_addr, tok_rows * 128, RoundMode::CAST_NONE);
  v_barrier();

  // 4. Zero-stall fast-path SiLU across all 3*B rows.
  TMULS(tmp_all, acc_all, -1.0f);
  TROWMIN(min_col, acc_all, min_work);
  set_flag(PIPE_V, PIPE_S, EVENT_ID7);
  v_barrier();

  TEXP(tmp_all, tmp_all);
  v_barrier();
  TADDS(tmp_all, tmp_all, 1.0f);
  v_barrier();
  TDIV(silu_reg, acc_all, tmp_all);
  v_barrier();
  cvt_1d_dyn<bfloat16_t, float, 12 * 128>(
      round_bf16_addr, h1_scratch_addr, tok_rows * 128, RoundMode::CAST_RINT);
  v_barrier();

  TileND<bfloat16_t, 1, 128> src_bf;
  TileND<float, 1, 128> dst_fp;
  for (int32_t b = 0; b < B; ++b) {
    TASSIGN(src_bf, round_bf16_addr + (3 * b + 0) * 256);
    TASSIGN(dst_fp, qk_batch_addr + b * 512);
    TCVT<false>(dst_fp, src_bf, RoundMode::CAST_NONE);
    TASSIGN(src_bf, round_bf16_addr + (3 * b + 1) * 256);
    TASSIGN(dst_fp, qk_batch_addr + (B + b) * 512);
    TCVT<false>(dst_fp, src_bf, RoundMode::CAST_NONE);
    TASSIGN(src_bf, round_bf16_addr + (3 * b + 2) * 256);
    TASSIGN(dst_fp, v_batch_addr + b * 512);
    TCVT<false>(dst_fp, src_bf, RoundMode::CAST_NONE);
  }
  v_barrier();

  wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
  float min_acc = 0.0f;
  for (int32_t r = 0; r < tok_rows; ++r) {
    const float v = min_col.GetValue(r);
    if (v < min_acc) {
      min_acc = v;
    }
  }
  if (__builtin_expect(min_acc < -80.0f, 0)) {
    TileND<float, 12, 128, DYNAMIC, 128> x_pos(tok_rows);
    TileND<float, 12, 128, DYNAMIC, 128> x_neg(tok_rows);
    TASSIGN(x_pos, h1_scratch_addr);
    TASSIGN(x_neg, h1_scratch_addr + 6144);
    TMAXS(x_pos, acc_all, 0.0f);
    TMINS(x_neg, acc_all, 0.0f);
    v_barrier();
    TSUB(tmp_all, x_neg, x_pos);
    v_barrier();
    TEXP(tmp_all, tmp_all);
    TMAXS(x_neg, x_neg, -120.0f);
    v_barrier();
    TMULADDDST(x_pos, x_neg, tmp_all);
    v_barrier();
    TADDS(tmp_all, tmp_all, 1.0f);
    v_barrier();
    TDIV(x_pos, x_pos, tmp_all);
    v_barrier();
    cvt_1d_dyn<bfloat16_t, float, 12 * 128>(
        round_bf16_addr, h1_scratch_addr, tok_rows * 128, RoundMode::CAST_RINT);
    v_barrier();
    for (int32_t b = 0; b < B; ++b) {
      TASSIGN(src_bf, round_bf16_addr + (3 * b + 0) * 256);
      TASSIGN(dst_fp, qk_batch_addr + b * 512);
      TCVT<false>(dst_fp, src_bf, RoundMode::CAST_NONE);
      TASSIGN(src_bf, round_bf16_addr + (3 * b + 1) * 256);
      TASSIGN(dst_fp, qk_batch_addr + (B + b) * 512);
      TCVT<false>(dst_fp, src_bf, RoundMode::CAST_NONE);
      TASSIGN(src_bf, round_bf16_addr + (3 * b + 2) * 256);
      TASSIGN(dst_fp, v_batch_addr + b * 512);
      TCVT<false>(dst_fp, src_bf, RoundMode::CAST_NONE);
    }
    v_barrier();
  }

  // 5. Zero-stall batched L2Norm on all 2*B contiguous Q & K rows.
  TileND<float, 8, 128, DYNAMIC, 128> qk_view(qk_rows);
  TileND<float, 8, 128, DYNAMIC, 128> tmp_qk(qk_rows);
  TileND<float, 8, 64, DYNAMIC, 64> norm_work(qk_rows);
  TileND<float, 4, 128, DYNAMIC, 128> q_batch_view(B);
  TileND<float, 1, 8> norm_row8;
  Column<8, DYNAMIC> norm_col(qk_rows);
  TileND<float, 1, 8> sqrt_row8;
  Column<8, DYNAMIC> sqrt_col(qk_rows);
  TileND<float, 8, 8> brc_norm;

  TASSIGN(qk_view, qk_batch_addr);
  TASSIGN(tmp_qk, tmp_batch_addr);
  TASSIGN(norm_work, norm_work_addr);
  TASSIGN(q_batch_view, qk_batch_addr);
  TASSIGN(norm_row8, norm_row_addr);
  TASSIGN(norm_col, norm_row_addr);
  TASSIGN(sqrt_row8, sqrt_row_addr);
  TASSIGN(sqrt_col, sqrt_row_addr);
  TASSIGN(brc_norm, brc_norm_addr);

  TEXPANDS(norm_row8, 1.0f);
  TMUL(tmp_qk, qk_view, qk_view);
  v_barrier();
  TROWSUM(norm_col, tmp_qk, norm_work);
  set_flag(PIPE_V, PIPE_S, EVENT_ID7);
  v_barrier();

  TSQRT(sqrt_row8, norm_row8);
  v_barrier();
  TROWEXPANDDIV(qk_view, qk_view, sqrt_col, brc_norm);
  v_barrier();
  TMULS(q_batch_view, q_batch_view, kQueryScale);
  v_barrier();

  wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
  bool need_norm_fallback = false;
  for (int32_t j = 0; j < qk_rows; ++j) {
    const float s = norm_row8.GetValue(j);
    if (!(s >= 0x1p-112f && s <= 0x1p119f)) {
      need_norm_fallback = true;
    }
  }
  if (__builtin_expect(need_norm_fallback, 0)) {
    TileND<float, 1, 8> sixteen_row8;
    TileND<float, 1, 8> inv_m_row8;
    Column<8, DYNAMIC> inv_m_col(qk_rows);
    TASSIGN(sixteen_row8, sixteen_addr);
    TASSIGN(inv_m_row8, inv_m_addr);
    TASSIGN(inv_m_col, inv_m_addr);

    for (int32_t b = 0; b < B; ++b) {
      TASSIGN(src_bf, round_bf16_addr + (3 * b + 0) * 256);
      TASSIGN(dst_fp, qk_batch_addr + b * 512);
      TCVT<false>(dst_fp, src_bf, RoundMode::CAST_NONE);
      TASSIGN(src_bf, round_bf16_addr + (3 * b + 1) * 256);
      TASSIGN(dst_fp, qk_batch_addr + (B + b) * 512);
      TCVT<false>(dst_fp, src_bf, RoundMode::CAST_NONE);
    }
    TEXPANDS(sixteen_row8, 16.0f);
    TEXPANDS(norm_row8, 1.0f);
    v_barrier();
    TABS(tmp_qk, qk_view);
    v_barrier();
    TROWMAX(norm_col, tmp_qk, norm_work);
    v_barrier();
    TMAXS(norm_row8, norm_row8, 0x1p-120f);
    v_barrier();
    TDIV(inv_m_row8, sixteen_row8, norm_row8);
    v_barrier();
    TROWEXPANDMUL(qk_view, qk_view, inv_m_col, brc_norm);
    v_barrier();
    TMUL(tmp_qk, qk_view, qk_view);
    v_barrier();
    TROWSUM(norm_col, tmp_qk, norm_work);
    v_barrier();
    TMAXS(norm_row8, norm_row8, 0x1p-24f);
    v_barrier();
    TSQRT(norm_row8, norm_row8);
    v_barrier();
    TROWEXPANDDIV(qk_view, qk_view, norm_col, brc_norm);
    v_barrier();
    TMULS(q_batch_view, q_batch_view, kQueryScale);
    v_barrier();
  }
}

// ============================================================================
// Plain Decode (S = 1: NATIVE and PUBLIC_COMPAT)
// ============================================================================
struct PlainTaskInfo {
  int64_t batch;
  int64_t head;
  int64_t v_start;
  int64_t conv_read;
  int64_t conv_write;
  int64_t ssm_read;
  int64_t ssm_write;
};

template <int32_t VRows>
AICORE inline bool find_next_valid_plain_task(const Args& a,
                                              const TilingData& t,
                                              int64_t& cursor,
                                              int64_t end_task,
                                              PlainTaskInfo& info) {
  constexpr int64_t kVShards = kHeadDim / VRows;
  while (cursor < end_task) {
    const int64_t task = cursor++;
    // Contiguous head-major ordering: (head, v_shard, batch).
    const int64_t batch = task % t.batch;
    const int64_t hv = task / t.batch;
    const int64_t v_shard = hv % kVShards;
    const int64_t head = hv / kVShards;

    const int64_t begin = a.offsets[batch];
    const int64_t end = a.offsets[batch + 1];
    if (begin != batch || end != batch + 1) {
      continue;
    }
    const int64_t conv_read = a.conv_read[batch];
    const int64_t conv_write = a.conv_write[batch];
    const int64_t ssm_read = a.ssm_read[batch];
    const int64_t ssm_write = a.ssm_write[batch];
    if (conv_read < 0 || conv_read >= t.conv_input_slots || ssm_read < 0 ||
        ssm_read >= t.ssm_input_slots || conv_write < -1 ||
        conv_write >= t.conv_output_slots || ssm_write < -1 ||
        ssm_write >= t.ssm_output_slots) {
      continue;
    }
    info.batch = batch;
    info.head = head;
    info.v_start = v_shard * VRows;
    info.conv_read = conv_read;
    info.conv_write = conv_write;
    info.ssm_read = ssm_read;
    info.ssm_write = ssm_write;
    return true;
  }
  return false;
}

AICORE inline void issue_plain_small_load(const Args& a,
                                          const TilingData& t,
                                          const PlainTaskInfo& info,
                                          int64_t channels,
                                          int64_t part_stride,
                                          int32_t win_addr,
                                          int32_t gate_addr,
                                          int32_t beta_addr) {
  const int64_t ch = info.head * kHeadDim;
  TileND<bfloat16_t, 9, 128> win_hist;
  TileND<bfloat16_t, 3, 128> win_cur;
  TileND<bfloat16_t, 1, 128> gate_tile;
  TileND<bfloat16_t, 1, 16, 1, 1> beta_tile;
  TASSIGN(win_hist, win_addr);
  TASSIGN(win_cur, win_addr + 9 * kHeadDim * sizeof(bfloat16_t));
  TASSIGN(gate_tile, gate_addr);
  TASSIGN(beta_tile, beta_addr);

  load_strided_static_async<bfloat16_t, 9, 128>(
      win_hist, a.conv_in + info.conv_read * 3 * channels + ch, part_stride);
  load_strided_static_async<bfloat16_t, 3, 128>(
      win_cur, a.qkv + info.batch * channels + ch, part_stride);
  load_contiguous_async<bfloat16_t, 1, 128>(
      gate_tile, a.gate + (info.batch * t.heads + info.head) * kHeadDim);
  load_contiguous_async<bfloat16_t, 1, 1>(
      beta_tile, a.beta + info.batch * t.heads + info.head);
}

template <int32_t VRows>
AICORE inline void issue_plain_state_load(const Args& a,
                                          const TilingData& t,
                                          const PlainTaskInfo& info,
                                          int32_t h_addr) {
  load_1d_static_async<float, VRows * 128>(
      h_addr,
      a.ssm_in + (info.ssm_read * t.heads + info.head) * kSsmHeadStride +
          info.v_start * kHeadDim);
}

template <bool PublicCompat, int32_t VRows>
AICORE inline void RunPlainOpt(const Args& a, const TilingData& t) {
  static_assert(VRows == 32 || VRows == 64 || VRows == 128);
  set_mask_norm();
  set_vector_mask(-1, -1);

  constexpr int64_t kVShards = kHeadDim / VRows;
  const int64_t total_tasks = t.batch * t.heads * kVShards;
  const int64_t cid = get_block_idx();
  const int64_t block_num = get_block_num();
  const int64_t base_tasks = total_tasks / block_num;
  const int64_t rem_tasks = total_tasks % block_num;
  int64_t cursor = cid * base_tasks + (cid < rem_tasks ? cid : rem_tasks);
  const int64_t end_task = cursor + base_tasks + (cid < rem_tasks ? 1 : 0);

  PlainTaskInfo cur_info;
  if (!find_next_valid_plain_task<VRows>(a, t, cursor, end_task, cur_info)) {
    return;
  }

  // ---- Static 192 KB UB Layout ----
  constexpr int32_t kStateBytes = VRows * kHeadDim * sizeof(float);
  constexpr int32_t kSubRows = (VRows == 128) ? 32 : VRows;
  constexpr int32_t kProductBytes = kSubRows * kHeadDim * sizeof(float);
  constexpr int32_t kReduceWorkBytes = kSubRows * 64 * sizeof(float);
  // For multi-chunk VRows==128, kUbKMat (16 KB) aliases kUbReduceWork (8 KB)
  // because matvec and rank-1 never overlap.
  constexpr int32_t kAuxWorkBytes =
      (VRows == 128) ? kProductBytes : kReduceWorkBytes;
  constexpr int32_t kBrcDeltaBytes = VRows * 8 * sizeof(float);

  constexpr int32_t kUbH0 = 0;
  constexpr int32_t kUbH1 = kStateBytes;
  constexpr int32_t kUbProduct = 2 * kStateBytes;
  constexpr int32_t kUbReduceWork = kUbProduct + kProductBytes;
  constexpr int32_t kUbKMat = kUbReduceWork;
  constexpr int32_t kUbQkv = kUbReduceWork + kAuxWorkBytes;     // 1536 B (Q, K, V)
  constexpr int32_t kUbGateBias = kUbQkv + 1536;                // 512 B
  constexpr int32_t kUbDecay = kUbGateBias + 512;               // 512 B
  constexpr int32_t kUbPred = kUbDecay + 512;                   // 512 B
  constexpr int32_t kUbDelta = kUbPred + 512;                   // 512 B
  constexpr int32_t kUbOut0 = kUbDelta + 512;                   // 256 B
  constexpr int32_t kUbOut1 = kUbOut0 + 256;                    // 256 B
  constexpr int32_t kUbBrcDelta = kUbOut1 + 256;                // VRows * 32 B
  constexpr int32_t kUbOnes = kUbBrcDelta + kBrcDeltaBytes;     // 512 B
  constexpr int32_t kUbNegFive = kUbOnes + 512;                 // 512 B
  constexpr int32_t kUbBetaFp32 = kUbNegFive + 512;             // 64 B
  constexpr int32_t kUbConvW = kUbBetaFp32 + 64;                // 6144 B
  constexpr int32_t kUbConvBias = kUbConvW + 6144;              // 1536 B
  constexpr int32_t kUbWin0 = kUbConvBias + 1536;               // 3072 B
  constexpr int32_t kUbWin1 = kUbWin0 + 3072;                   // 3072 B
  constexpr int32_t kUbGate0 = kUbWin1 + 3072;                  // 256 B
  constexpr int32_t kUbGate1 = kUbGate0 + 256;                  // 256 B
  constexpr int32_t kUbBeta0 = kUbGate1 + 256;                  // 64 B
  constexpr int32_t kUbBeta1 = kUbBeta0 + 64;                   // 64 B
  constexpr int32_t kUbEnd = kUbBeta1 + 64;
  static_assert(kProductBytes + kAuxWorkBytes >= 13216,
                "Plain frontend scratch must hold >= 13216 B");
  static_assert(kUbEnd <= 196608, "MegaKdaDecode plain UB exceeds 192 KB");

  const int32_t h_addr[2] = {kUbH0, kUbH1};
  const int32_t win_addr[2] = {kUbWin0, kUbWin1};
  const int32_t gate_addr[2] = {kUbGate0, kUbGate1};
  const int32_t beta_addr[2] = {kUbBeta0, kUbBeta1};
  const int32_t out_addr[2] = {kUbOut0, kUbOut1};

  const int64_t part_stride = t.heads * kHeadDim;
  const int64_t channels = 3 * part_stride;

  // Zero both beta ping-pong buffers (128 B = 32 floats) before MTE2 writes lane 0.
  {
    TileND<float, 1, 32> beta_zero;
    TASSIGN(beta_zero, kUbBeta0);
    TEXPANDS(beta_zero, 0.0f);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  }

  constexpr bool kSplitSmallState = (VRows >= 64);
  int64_t cached_head = -1;
  HeadWeightInfo hw{1.0f, -1.0f, 1.0f, false};

  TileND<float, 1, 128> ones128;
  TileND<float, 1, 128> neg_five128;
  TASSIGN(ones128, kUbOnes);
  TASSIGN(neg_five128, kUbNegFive);

  if constexpr (kSplitSmallState) {
    issue_plain_small_load(a, t, cur_info, channels, part_stride, win_addr[0],
                           gate_addr[0], beta_addr[0]);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);  // evSmall[0]
    issue_head_weights_load(a, t, cur_info.head, kUbGateBias, kUbProduct);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    issue_plain_state_load<VRows>(a, t, cur_info, h_addr[0]);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);  // evState[0]

    TEXPANDS(ones128, 1.0f);
    TEXPANDS(neg_five128, -5.0f);
    v_barrier();

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    hw = convert_head_weights(
        a, cur_info.head, kUbConvW, kUbConvBias, kUbGateBias, kUbProduct);
    cached_head = cur_info.head;
  } else {
    issue_plain_small_load(a, t, cur_info, channels, part_stride, win_addr[0],
                           gate_addr[0], beta_addr[0]);
    issue_plain_state_load<VRows>(a, t, cur_info, h_addr[0]);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    TEXPANDS(ones128, 1.0f);
    TEXPANDS(neg_five128, -5.0f);
    v_barrier();
  }

  TileND<float, 1, 128> q_row;
  TileND<float, 1, 128> k_row;
  TileND<float, 1, 128> decay_row;
  TileND<float, 1, VRows> pred_row;
  TASSIGN(q_row, kUbQkv);
  TASSIGN(k_row, kUbQkv + 512);
  TASSIGN(decay_row, kUbDecay);
  TASSIGN(pred_row, kUbPred);

  int32_t step = 0;
  while (true) {
    const int32_t cur = step & 1;
    const int32_t nxt = 1 - cur;
    const event_t ev_cur = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
    const event_t ev_nxt = (nxt == 0) ? EVENT_ID0 : EVENT_ID1;
    const event_t ev_small_cur = (cur == 0) ? EVENT_ID5 : EVENT_ID6;
    const event_t ev_small_nxt = (nxt == 0) ? EVENT_ID5 : EVENT_ID6;

    PlainTaskInfo next_info;
    const bool has_next =
        find_next_valid_plain_task<VRows>(a, t, cursor, end_task, next_info);

    if constexpr (kSplitSmallState) {
      const bool need_head_reload = (cur_info.head != cached_head);
      if (has_next && !need_head_reload) {
        if (step >= 1) {
          wait_flag(PIPE_V, PIPE_MTE2, ev_nxt);
          wait_flag(PIPE_MTE3, PIPE_MTE2, ev_nxt);
        }
        issue_plain_small_load(a, t, next_info, channels, part_stride,
                               win_addr[nxt], gate_addr[nxt], beta_addr[nxt]);
        set_flag(PIPE_MTE2, PIPE_V, ev_small_nxt);
        issue_plain_state_load<VRows>(a, t, next_info, h_addr[nxt]);
        set_flag(PIPE_MTE2, PIPE_V, ev_nxt);
      }

      wait_flag(PIPE_MTE2, PIPE_V, ev_small_cur);
      if (need_head_reload) {
        hw = load_head_weights_sync(
            a, t, cur_info.head, kUbConvW, kUbConvBias, kUbGateBias, kUbProduct);
        cached_head = cur_info.head;
        if (has_next) {
          if (step >= 1) {
            wait_flag(PIPE_V, PIPE_MTE2, ev_nxt);
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev_nxt);
          }
          issue_plain_small_load(a, t, next_info, channels, part_stride,
                                 win_addr[nxt], gate_addr[nxt], beta_addr[nxt]);
          set_flag(PIPE_MTE2, PIPE_V, ev_small_nxt);
          issue_plain_state_load<VRows>(a, t, next_info, h_addr[nxt]);
          set_flag(PIPE_MTE2, PIPE_V, ev_nxt);
        }
      }
    } else {
      if (has_next) {
        if (step >= 1) {
          wait_flag(PIPE_V, PIPE_MTE2, ev_nxt);
          wait_flag(PIPE_MTE3, PIPE_MTE2, ev_nxt);
        }
        issue_plain_small_load(a, t, next_info, channels, part_stride,
                               win_addr[nxt], gate_addr[nxt], beta_addr[nxt]);
        issue_plain_state_load<VRows>(a, t, next_info, h_addr[nxt]);
        set_flag(PIPE_MTE2, PIPE_V, ev_nxt);
      }
      wait_flag(PIPE_MTE2, PIPE_V, ev_cur);
      if (cur_info.head != cached_head) {
        hw = load_head_weights_sync(
            a, t, cur_info.head, kUbConvW, kUbConvBias, kUbGateBias, kUbProduct);
        cached_head = cur_info.head;
      }
    }

    // Zero-reload conv_state_out MTE3 (taps 1,2,3 are already in win_addr[cur]!).
    if (cur_info.v_start == 0 && cur_info.conv_write >= 0) {
      TileND<bfloat16_t, 9, 128> conv_out_tile;
      TASSIGN(conv_out_tile, win_addr[cur] + 3 * kHeadDim * sizeof(bfloat16_t));
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
      store_strided_static_async<bfloat16_t, 9, 128>(
          a.conv_out + cur_info.conv_write * 3 * channels +
              cur_info.head * kHeadDim,
          conv_out_tile, part_stride);
    }

    // 1+2. Fused Conv1d + SiLU + Q/K L2Norm + Gate + Beta.
    const float beta_val = conv_silu_norm_gate_beta<PublicCompat, true>(
        kUbQkv, kUbDecay, win_addr[cur], gate_addr[cur], kUbConvW, kUbConvBias,
        kUbGateBias, hw, kUbProduct, kUbOnes, kUbNegFive, beta_addr[cur],
        kUbBetaFp32);

    // 3. Wait for large h_addr[cur] when split, then run decay + delta rank-1.
    if constexpr (kSplitSmallState) {
      wait_flag(PIPE_MTE2, PIPE_V, ev_cur);
    }
    decay_and_matvec_k<VRows, kSubRows>(
        h_addr[cur], h_addr[cur], decay_row, k_row, kUbPred, kUbProduct,
        kUbReduceWork);
    compute_delta_and_rank1<VRows, kSubRows, true>(
        h_addr[cur], k_row, kUbQkv + 1024 + cur_info.v_start * sizeof(float),
        kUbPred, kUbDelta, beta_val, kUbProduct, kUbKMat, kUbBrcDelta);

    // 4. Async ssm_state_out MTE3 BEFORE readout (overlaps with H @ q).
    if (cur_info.ssm_write >= 0) {
      set_flag(PIPE_V, PIPE_MTE3, ev_cur);
      wait_flag(PIPE_V, PIPE_MTE3, ev_cur);
      store_1d_static_async<float, VRows * 128>(
          a.ssm_out +
              (cur_info.ssm_write * t.heads + cur_info.head) * kSsmHeadStride +
              cur_info.v_start * kHeadDim,
          h_addr[cur]);
    }

    // 5. Readout out = BF16(H @ q).
    matvec_row_major<VRows, kSubRows>(
        kUbPred, h_addr[cur], q_row, kUbProduct, kUbReduceWork);
    TileND<bfloat16_t, 1, VRows> out_tile;
    TASSIGN(out_tile, out_addr[cur]);
    TCVT<false>(out_tile, pred_row, RoundMode::CAST_RINT);
    v_barrier();

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    store_contiguous_async<bfloat16_t, 1, VRows>(
        a.output + (cur_info.batch * t.heads + cur_info.head) * kHeadDim +
            cur_info.v_start,
        out_tile);

    set_flag(PIPE_V, PIPE_MTE2, ev_cur);
    set_flag(PIPE_MTE3, PIPE_MTE2, ev_cur);

    ++step;
    if (!has_next) {
      break;
    }
    cur_info = next_info;
  }

  // Exact 1:1 drain of trailing set_flag(V/MTE3 -> MTE2) before exit.
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  if (step >= 2) {
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  }
  pipe_barrier(PIPE_ALL);
}

// ============================================================================
// MTP Decode (mode == MTP, 1 <= max_query_tokens <= 17, ragged cu_seqlens)
// ============================================================================
struct MtpTaskInfo {
  int64_t batch;
  int64_t head;
  int64_t v_start;
  int64_t begin;
  int64_t count;
  int64_t accepted;
  int64_t conv_read;
  int64_t conv_write;
  int64_t ssm_read;
};

template <int32_t VRows>
AICORE inline bool find_next_valid_mtp_task(const Args& a,
                                            const TilingData& t,
                                            int64_t& cursor,
                                            int64_t end_task,
                                            MtpTaskInfo& info) {
  constexpr int64_t kVShards = kHeadDim / VRows;
  while (cursor < end_task) {
    const int64_t task = cursor++;
    const int64_t batch = task % t.batch;
    const int64_t hv = task / t.batch;
    const int64_t v_shard = hv % kVShards;
    const int64_t head = hv / kVShards;

    const int64_t begin = a.offsets[batch];
    const int64_t end = a.offsets[batch + 1];
    const int64_t count = end - begin;
    const int64_t accepted = a.accepted[batch];
    if (begin < 0 || end > t.tokens || count <= 0 ||
        count > t.max_query_tokens || accepted < 1 ||
        accepted > t.max_query_tokens) {
      continue;
    }
    const int64_t conv_read = a.conv_read[batch];
    const int64_t conv_write = a.conv_write[batch];
    const int64_t ssm_read =
        a.ssm_read[batch * t.max_query_tokens + accepted - 1];
    if (conv_read < 0 || conv_read >= t.conv_input_slots || ssm_read < 0 ||
        ssm_read >= t.ssm_input_slots || conv_write < -1 ||
        conv_write >= t.conv_output_slots) {
      continue;
    }
    bool valid = true;
    for (int64_t i = 0; i < count; ++i) {
      const int64_t sw = a.ssm_write[batch * t.max_query_tokens + i];
      valid = valid && sw >= -1 && sw < t.ssm_output_slots;
    }
    if (!valid) {
      continue;
    }
    info.batch = batch;
    info.head = head;
    info.v_start = v_shard * VRows;
    info.begin = begin;
    info.count = count;
    info.accepted = accepted;
    info.conv_read = conv_read;
    info.conv_write = conv_write;
    info.ssm_read = ssm_read;
    return true;
  }
  return false;
}

template <int32_t VRows, int32_t MaxTokens>
AICORE inline void RunMtpOptImpl(const Args& a, const TilingData& t) {
  static_assert(VRows == 32 || VRows == 64 || VRows == 128);
  static_assert(MaxTokens == 4 || MaxTokens == 17);
  set_mask_norm();
  set_vector_mask(-1, -1);

  constexpr int64_t kVShards = kHeadDim / VRows;
  const int64_t total_tasks = t.batch * t.heads * kVShards;
  const int64_t cid = get_block_idx();
  const int64_t block_num = get_block_num();
  const int64_t base_tasks = total_tasks / block_num;
  const int64_t rem_tasks = total_tasks % block_num;
  int64_t cursor = cid * base_tasks + (cid < rem_tasks ? cid : rem_tasks);
  const int64_t end_task = cursor + base_tasks + (cid < rem_tasks ? 1 : 0);

  MtpTaskInfo info;
  if (!find_next_valid_mtp_task<VRows>(a, t, cursor, end_task, info)) {
    return;
  }

  // ---- Static 192 KB UB Layout ----
  // MaxTokens==4 (MTP 1..4) unlocks kSubRows=32 + hoisted TROWEXPAND + 16 KB
  // k_mat for VRows==128 (cutting rank-1 ops/barriers by 5x).
  // MaxTokens==17 (MTP 5..17) keeps full 20-tap conv window and 8 KB k_mat.
  constexpr int32_t kStateBytes = VRows * kHeadDim * sizeof(float);
  constexpr int32_t kSubRows =
      (VRows == 128) ? ((MaxTokens <= 4) ? 32 : 16) : VRows;
  constexpr bool kHoistBrc = (VRows != 128) || (MaxTokens <= 4);
  constexpr int32_t kProductBytes = kSubRows * kHeadDim * sizeof(float);
  constexpr int32_t kReduceWorkBytes = kSubRows * 64 * sizeof(float);
  constexpr int32_t kAuxWorkBytes =
      (VRows == 128) ? kProductBytes : kReduceWorkBytes;
  constexpr int32_t kWorkTotal =
      (kProductBytes + kAuxWorkBytes >= 18432)
          ? (kProductBytes + kAuxWorkBytes)
          : 18432;
  constexpr int32_t kBrcDeltaBytes =
      (kHoistBrc ? VRows : kSubRows) * 8 * sizeof(float);
  constexpr int32_t kMaxBetaRows = (MaxTokens <= 4) ? 4 : 20;
  constexpr int32_t kMaxWinRows = (MaxTokens + 3) * 3;
  constexpr int32_t kMaxQkvRows = MaxTokens * 3;
  constexpr int32_t kMaxConvOutRows = (MaxTokens + 2) * 3;
  constexpr int32_t kWinBf16Bytes = kMaxWinRows * kHeadDim * sizeof(bfloat16_t);
  constexpr int32_t kGateBf16Bytes = MaxTokens * kHeadDim * sizeof(bfloat16_t);
  constexpr int32_t kBetaFp32Bytes = kMaxBetaRows * 16 * sizeof(float);
  constexpr int32_t kOutBf16Bytes = MaxTokens * kHeadDim * sizeof(bfloat16_t);

  constexpr int32_t kUbH0 = 0;
  constexpr int32_t kUbH1 = kStateBytes;
  constexpr int32_t kUbWork = 2 * kStateBytes;
  constexpr int32_t kUbReduceWork = kUbWork + kProductBytes;
  constexpr int32_t kUbKMat = kUbReduceWork;
  constexpr int32_t kUbQkBatch = kUbWork + kWorkTotal;        // 4096 B (4 Q + 4 K)
  constexpr int32_t kUbVBatch = kUbQkBatch + 4096;            // 2048 B (4 V)
  constexpr int32_t kUbDecayBatch = kUbVBatch + 2048;         // 2048 B (4 decay)
  constexpr int32_t kUbGateBias = kUbDecayBatch + 2048;       // 512 B
  constexpr int32_t kUbPred = kUbGateBias + 512;              // 512 B
  constexpr int32_t kUbDelta = kUbPred + 512;                 // 512 B
  constexpr int32_t kUbBrcDelta = kUbDelta + 512;             // kBrcDeltaBytes
  constexpr int32_t kUbOnes = kUbBrcDelta + kBrcDeltaBytes;   // 512 B
  constexpr int32_t kUbNegFive = kUbOnes + 512;               // 512 B
  constexpr int32_t kUbConvW = kUbNegFive + 512;              // 6144 B
  constexpr int32_t kUbConvBias = kUbConvW + 6144;            // 1536 B
  constexpr int32_t kUbWinBf16 = kUbConvBias + 1536;          // kWinBf16Bytes
  constexpr int32_t kUbGateBf16 = kUbWinBf16 + kWinBf16Bytes; // kGateBf16Bytes
  constexpr int32_t kUbBetaFp32 = kUbGateBf16 + kGateBf16Bytes; // kBetaFp32Bytes
  constexpr int32_t kUbOutBf16 = kUbBetaFp32 + kBetaFp32Bytes;  // aliases betaBf16
  constexpr int32_t kUbEnd = kUbOutBf16 + kOutBf16Bytes;
  static_assert(kUbEnd <= 196608, "MegaKdaDecode MTP UB exceeds 192 KB");

  const int32_t h_addr[2] = {kUbH0, kUbH1};
  const int64_t part_stride = t.heads * kHeadDim;
  const int64_t channels = 3 * part_stride;

  {
    TileND<float, 1, 128> ones128;
    TileND<float, 1, 128> neg_five128;
    TASSIGN(ones128, kUbOnes);
    TASSIGN(neg_five128, kUbNegFive);
    TEXPANDS(ones128, 1.0f);
    TEXPANDS(neg_five128, -5.0f);
    v_barrier();
  }

  int64_t cached_head = -1;
  HeadWeightInfo hw{1.0f, -1.0f, 1.0f, false};
  bool first_task = true;

  TileND<float, kMaxBetaRows, 16> beta_fp_all;
  TileND<float, 1, VRows> pred_row;
  TASSIGN(beta_fp_all, kUbBetaFp32);
  TASSIGN(pred_row, kUbPred);

  while (true) {
    const int64_t ch = info.head * kHeadDim;
    const int32_t cnt = static_cast<int32_t>(info.count);

    if (!first_task) {
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    }

    // Zero beta_bf16 (kMaxBetaRows*16 BF16 inside kUbOutBf16) before strided load.
    {
      TileND<float, kMaxBetaRows, 8> beta_bf_zero;
      TASSIGN(beta_bf_zero, kUbOutBf16);
      TEXPANDS(beta_bf_zero, 0.0f);
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    }

    // 1. Issue small per-task inputs (+ HeadWeights if VRows >= 64) BEFORE ssm_in.
    {
      TileND<bfloat16_t, 9, 128> win_hist;
      TileND<bfloat16_t, kMaxQkvRows, 128, DYNAMIC, 128> win_qkv(3 * cnt);
      TileND<bfloat16_t, MaxTokens, 128, DYNAMIC, 128> gate_tile(cnt);
      TileND<bfloat16_t, kMaxBetaRows, 16, DYNAMIC, 1> beta_tile(cnt);
      TASSIGN(win_hist, kUbWinBf16);
      TASSIGN(win_qkv, kUbWinBf16 + 9 * kHeadDim * sizeof(bfloat16_t));
      TASSIGN(gate_tile, kUbGateBf16);
      TASSIGN(beta_tile, kUbOutBf16);

      load_strided_static_async<bfloat16_t, 9, 128>(
          win_hist,
          a.conv_in +
              (info.conv_read * t.conv_history + info.accepted - 1) * channels +
              ch,
          part_stride);
      load_strided_dyn_async<bfloat16_t, 128>(
          win_qkv, a.qkv + info.begin * channels + ch, 3 * cnt, part_stride);
      load_strided_dyn_async<bfloat16_t, 128>(
          gate_tile, a.gate + (info.begin * t.heads + info.head) * kHeadDim,
          cnt, part_stride);
      load_strided_dyn_async<bfloat16_t, 1>(
          beta_tile, a.beta + info.begin * t.heads + info.head, cnt, t.heads);
    }

    const bool reload_head = (info.head != cached_head);
    if constexpr (VRows >= 64) {
      if (reload_head) {
        issue_head_weights_load(a, t, info.head, kUbGateBias, kUbWork);
      }
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    // Start 64 KB initial state load in parallel with Batched Frontend (1D burst!).
    {
      load_1d_static_async<float, VRows * 128>(
          h_addr[0],
          a.ssm_in + (info.ssm_read * t.heads + info.head) * kSsmHeadStride +
              info.v_start * kHeadDim);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    if (reload_head) {
      if constexpr (VRows >= 64) {
        hw = convert_head_weights(
            a, info.head, kUbConvW, kUbConvBias, kUbGateBias, kUbWork);
      } else {
        hw = load_head_weights_sync(
            a, t, info.head, kUbConvW, kUbConvBias, kUbGateBias, kUbWork);
      }
      cached_head = info.head;
    }

    // Launch async conv_state_out MTE3 immediately (overlaps with all cnt tokens).
    if (info.v_start == 0 && info.conv_write >= 0) {
      TileND<bfloat16_t, kMaxConvOutRows, 128, DYNAMIC, 128> conv_out_tile(
          3 * (cnt + 2));
      TASSIGN(conv_out_tile, kUbWinBf16 + 3 * kHeadDim * sizeof(bfloat16_t));
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
      store_strided_dyn_async<bfloat16_t, 128>(
          a.conv_out + info.conv_write * t.conv_history * channels + ch,
          conv_out_tile, 3 * (cnt + 2), part_stride);
    }

    // Precompute first B = min(cnt, 4) tokens + all cnt sigmoid(beta) in one pass.
    const int32_t batch_cnt = (cnt <= 4) ? cnt : 4;
    batch_mtp_frontend<kMaxBetaRows>(
        batch_cnt, kUbQkBatch, kUbVBatch, kUbDecayBatch, kUbWinBf16,
        kUbGateBf16, kUbOutBf16, kUbBetaFp32, kUbConvW, kUbConvBias,
        kUbGateBias, hw, h_addr[1], kUbWork, kUbOnes, kUbNegFive);

    bool slot_mte3_active[2] = {false, false};
    TileND<float, 1, 128> cur_q;
    TileND<float, 1, 128> cur_k;
    TileND<float, 1, 128> cur_decay;

    for (int32_t i = 0; i < cnt; ++i) {
      int32_t cur_q_addr;
      int32_t cur_k_addr;
      int32_t cur_v_addr;
      int32_t cur_decay_addr;
      if (i < batch_cnt) {
        cur_q_addr = kUbQkBatch + i * 512;
        cur_k_addr = kUbQkBatch + (batch_cnt + i) * 512;
        cur_v_addr = kUbVBatch + i * 512;
        cur_decay_addr = kUbDecayBatch + i * 512;
      } else {
        cur_q_addr = kUbQkBatch;
        cur_k_addr = kUbQkBatch + 512;
        cur_v_addr = kUbQkBatch + 1024;
        cur_decay_addr = kUbDecayBatch;
        conv_silu_norm_gate_beta<false, false>(
            kUbQkBatch, kUbDecayBatch,
            kUbWinBf16 + i * 3 * kHeadDim * sizeof(bfloat16_t),
            kUbGateBf16 + i * kHeadDim * sizeof(bfloat16_t), kUbConvW,
            kUbConvBias, kUbGateBias, hw, kUbWork, kUbOnes, kUbNegFive, 0, 0);
      }
      TASSIGN(cur_q, cur_q_addr);
      TASSIGN(cur_k, cur_k_addr);
      TASSIGN(cur_decay, cur_decay_addr);

      const int32_t src_slot = (i == 0) ? 0 : ((i - 1) & 1);
      const int32_t dst_slot = i & 1;
      const event_t ev_dst = (dst_slot == 0) ? EVENT_ID0 : EVENT_ID1;

      if (i == 0) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      } else if (slot_mte3_active[dst_slot]) {
        wait_flag(PIPE_MTE3, PIPE_V, ev_dst);
        slot_mte3_active[dst_slot] = false;
      }

      const float beta_val = beta_fp_all.GetValue(i * 16);
      decay_and_matvec_k<VRows, kSubRows>(
          h_addr[dst_slot], h_addr[src_slot], cur_decay, cur_k, kUbPred,
          kUbWork, kUbReduceWork);
      compute_delta_and_rank1<VRows, kSubRows, kHoistBrc>(
          h_addr[dst_slot], cur_k, cur_v_addr + info.v_start * sizeof(float),
          kUbPred, kUbDelta, beta_val, kUbWork, kUbKMat, kUbBrcDelta);

      const int64_t sw = a.ssm_write[info.batch * t.max_query_tokens + i];
      if (sw >= 0) {
        set_flag(PIPE_V, PIPE_MTE3, ev_dst);
        wait_flag(PIPE_V, PIPE_MTE3, ev_dst);
        store_1d_static_async<float, VRows * 128>(
            a.ssm_out + (sw * t.heads + info.head) * kSsmHeadStride +
                info.v_start * kHeadDim,
            h_addr[dst_slot]);
        set_flag(PIPE_MTE3, PIPE_V, ev_dst);
        slot_mte3_active[dst_slot] = true;
      }

      matvec_row_major<VRows, kSubRows>(
          kUbPred, h_addr[dst_slot], cur_q, kUbWork, kUbReduceWork);
      TileND<bfloat16_t, 1, VRows> out_row;
      TASSIGN(out_row, kUbOutBf16 + i * VRows * sizeof(bfloat16_t));
      TCVT<false>(out_row, pred_row, RoundMode::CAST_RINT);
      v_barrier();
    }

    // Coalesced output store chains directly behind final ssm_out in MTE3 FIFO.
    {
      TileND<bfloat16_t, MaxTokens, VRows, DYNAMIC, VRows> out_all(cnt);
      TASSIGN(out_all, kUbOutBf16);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
      store_strided_dyn_async<bfloat16_t, VRows>(
          a.output + (info.begin * t.heads + info.head) * kHeadDim +
              info.v_start,
          out_all, cnt, part_stride);
    }

    if (slot_mte3_active[0]) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
    if (slot_mte3_active[1]) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    }

    first_task = false;
    if (!find_next_valid_mtp_task<VRows>(a, t, cursor, end_task, info)) {
      break;
    }
  }

  pipe_barrier(PIPE_ALL);
}

template <int32_t VRows>
AICORE inline void RunMtpOpt(const Args& a, const TilingData& t) {
  if (t.max_query_tokens <= 4) {
    RunMtpOptImpl<VRows, 4>(a, t);
  } else {
    RunMtpOptImpl<VRows, 17>(a, t);
  }
}

#endif
}  // namespace mega_kda
