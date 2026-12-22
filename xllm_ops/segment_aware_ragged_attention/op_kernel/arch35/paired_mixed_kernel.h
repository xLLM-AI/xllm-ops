/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

#ifndef SEGMENT_ATTENTION_PAIRED_MIXED_H
#define SEGMENT_ATTENTION_PAIRED_MIXED_H
#include "../segment_metadata.h"
#include "../segment_task_schedule.h"
#include "../third_party/tilelang/common.h"
#include "paired_ub_layout.h"

// AIC: QK for a stage batch, then two PV MMAs per L0C output.
// AIV: two 64x128 score tiles share one online maximum and output update.
// Public S/P/O buffers are BF16. Non-default scales reuse consumed FP32
// score slots for partial O; consumed BF16 S slots hold P residuals.
// Cross-core flags: 0=S ready, 1=S consumed, 2=P ready, 3=P consumed,
// 4=O ready, 5=O consumed. All producers/consumers use the same tiling.
// The 950 UB layout reserves 16 pairs for at most 32 stages.

constexpr int32_t kPairedAccurateQueryRows = 2 * 128;

// P.low shares the consumed S slot. Both cores must make the same decision:
// reading it without a matching Vector store would consume raw QK scores.
__aicore__ inline bool PairedUseProbabilityResidual(int32_t q_start,
                                                    bool non_default_scale) {
  return q_start < kPairedAccurateQueryRows || non_default_scale;
}

// Native Ascend950 vector-register implementation. neg_max holds the
// negative running row maximum, matching the existing online-softmax state.
CATLASS_DEVICE_SIMD_VF void PairedExpSumVf(__ubuf__ float* score,
                                           __ubuf__ float* neg_max,
                                           __ubuf__ float* row_sum) {
  using namespace AscendC::MicroAPI;
  RegTensor<float> max_v, src0, src1, p0, p1, sum_v, reduced;
  UnalignReg sum_ureg;
  MaskReg full = CreateMask<float, MaskPattern::ALL>();
  for (uint16_t row = 0; row < 64; ++row) {
    LoadAlign<float, LoadDist::DIST_BRC_B32>(max_v, neg_max + row);
    LoadAlign(src0, score + row * 128);
    LoadAlign(src1, score + row * 128 + 64);
    Add(p0, src0, max_v, full);
    Add(p1, src1, max_v, full);
    Exp(p0, p0, full);
    Exp(p1, p1, full);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(score + row * 128, p0, full);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(
        score + row * 128 + 64, p1, full);
    Add(sum_v, p0, p1, full);
    ReduceSum(reduced, sum_v, full);
    StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(
        row_sum, reduced, sum_ureg, 1);
  }
  StoreUnAlignPost(row_sum, sum_ureg, 0);
}

// Keep the row rescale factor in a register through the entire output
// row. This removes the 64xD broadcast buffer and separate UB Mul/Add passes.
template <int D>
CATLASS_DEVICE_SIMD_VF void PairedRescaleAddVf(__ubuf__ float* acc,
                                               __ubuf__ float* current,
                                               __ubuf__ float* factors) {
  using namespace AscendC::MicroAPI;
  RegTensor<float> factor, old_v, cur_v, scaled, result;
  uint32_t count = D < 64 ? D : 64;
  MaskReg mask = UpdateMask<float>(count);
  for (uint16_t row = 0; row < 64; ++row) {
    LoadAlign<float, LoadDist::DIST_BRC_B32>(factor, factors + row);
    for (uint16_t col = 0; col < D; col += 64) {
      LoadAlign(old_v, acc + row * D + col);
      LoadAlign(cur_v, current + row * D + col);
      Mul(scaled, old_v, factor, mask);
      Add(result, scaled, cur_v, mask);
      StoreAlign<float, StoreDist::DIST_NORM_B32>(
          acc + row * D + col, result, mask);
    }
  }
}

template <int D>
CATLASS_DEVICE_SIMD_VF void PairedNormalizeVf(__ubuf__ float* acc,
                                              __ubuf__ float* row_sum) {
  using namespace AscendC::MicroAPI;
  RegTensor<float> denom, value, result;
  uint32_t count = D < 64 ? D : 64;
  MaskReg mask = UpdateMask<float>(count);
  for (uint16_t row = 0; row < 32; ++row) {
    LoadAlign<float, LoadDist::DIST_BRC_B32>(denom, row_sum + row);
    Maxs(denom, denom, 1.0f, mask);
    for (uint16_t col = 0; col < D; col += 64) {
      LoadAlign(value, acc + row * D + col);
      Div(result, value, denom, mask);
      StoreAlign<float, StoreDist::DIST_NORM_B32>(
          acc + row * D + col, result, mask);
    }
  }
}

// Normal probability tiles do not need a FP32 P residual. Convert Exp
// results directly to BF16 registers instead of writing and rereading FP32 P.
CATLASS_DEVICE_SIMD_VF void PairedExpSumBf16Vf(__ubuf__ bfloat16_t* output,
                                               __ubuf__ float* score,
                                               __ubuf__ float* neg_max,
                                               __ubuf__ float* row_sum) {
  using namespace AscendC::MicroAPI;
  constexpr static CastTrait zero = {RegLayout::ZERO,
                                     SatMode::SAT,
                                     MaskMergeMode::ZEROING,
                                     AscendC::RoundMode::CAST_RINT};
  constexpr static CastTrait one = {RegLayout::ONE,
                                    SatMode::SAT,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::CAST_RINT};
  RegTensor<float> mx, even, odd, sum, reduced;
  RegTensor<bfloat16_t> lo, hi, packed;
  MaskReg full = CreateMask<float, MaskPattern::ALL>();
  MaskReg full16 = CreateMask<uint16_t, MaskPattern::ALL>();
  UnalignReg sum_pack;
  for (uint16_t row = 0; row < 64; ++row) {
    LoadAlign<float, LoadDist::DIST_BRC_B32>(mx, neg_max + row);
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(even, odd, score + row * 128);
    Add(even, even, mx, full);
    Add(odd, odd, mx, full);
    Exp(even, even, full);
    Exp(odd, odd, full);
    Add(sum, even, odd, full);
    ReduceSum(reduced, sum, full);
    Cast<bfloat16_t, float, zero>(lo, even, full);
    Cast<bfloat16_t, float, one>(hi, odd, full);
    Or((RegTensor<uint16_t>&)packed,
       (RegTensor<uint16_t>&)lo,
       (RegTensor<uint16_t>&)hi,
       full16);
    StoreAlign<bfloat16_t, StoreDist::DIST_NORM_B16>(
        output + row * 128, packed, full16);
    StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(
        row_sum, reduced, sum_pack, 1);
  }
  StoreUnAlignPost(row_sum, sum_pack, 0);
}

// Mask row spans directly in score storage; no token-level mask is built.
__aicore__ inline void PairedMaskRows(const AscendC::LocalTensor<float>& s,
                                      const AscendC::LocalTensor<int>& rules,
                                      const AscendC::LocalTensor<int>& starts,
                                      const AscendC::LocalTensor<int>& ends,
                                      bool uniform,
                                      int rule,
                                      int start,
                                      int end,
                                      int first,
                                      int kv,
                                      int size,
                                      float scale) {
  using namespace AscendC;
  SetMaskNorm();
  SetVectorMask<uint8_t>(0, 0xffffffffffffffffULL);
  PipeBarrier<PIPE_V>();
  Muls<float, false>(s, s, scale, MASK_PLACEHOLDER, 128, UnaryRepeatParams());
  PipeBarrier<PIPE_V>();
  // The first row's metadata is already available in scalar registers.
  // Avoid three UB scalar reads on every fully visible KV tile, even when
  // the query half spans many short candidate segments.
  const int r0 = rule;
  const int st0 = start;
  const int en0 = end;
  const bool full = size == 128 && ((r0 == 0 && kv + size <= first + 1) ||
                                    (r0 == 1 && kv + size <= en0) ||
                                    (r0 == 2 && kv + size <= st0));
  if (!full) {
    const bool shared =
        uniform &&
        (rule == 1 || (rule == 2 && (kv + size <= first || kv > first + 63)) ||
         (rule == 0 && kv + size <= first + 1));
    const int count = shared ? 1 : 64;
    for (int row = 0; row < count; ++row) {
      const int rr = uniform ? rule : rules.GetValue(row);
      const int upper = rr == 0   ? first + row + 1
                        : rr == 1 ? (uniform ? end : ends.GetValue(row))
                                  : (uniform ? start : starts.GetValue(row));
      int valid = upper - kv;
      valid = valid < size ? valid : size;
      valid = valid > 0 ? valid : 0;
      const int diag = first + row - kv;
      for (int half = 0; half < 2; ++half) {
        int keep = valid - half * 64;
        uint64_t mask = keep >= 64  ? 0ULL
                        : keep <= 0 ? 0xffffffffffffffffULL
                                    : (0xffffffffffffffffULL << keep);
        int lane = diag - half * 64;
        if (!shared && rr == 2 && diag >= 0 && diag < size && lane >= 0 &&
            lane < 64)
          mask &= ~(1ULL << lane);
        if (mask) {
          SetMaskNorm();
          SetVectorMask<uint8_t>(0, mask);
          Adds<float, false>(s[row * 128 + half * 64],
                             s[row * 128 + half * 64],
                             -1073741824.0f,
                             MASK_PLACEHOLDER,
                             shared ? 64 : 1,
                             UnaryRepeatParams{1, 1, 16, 16});
        }
      }
    }
  }
  SetMaskNorm();
  SetVectorMask<uint8_t>(0, 0xffffffffffffffffULL);
  PipeBarrier<PIPE_V>();
}

// Convert a 64x128 row-major BF16 tile to zN in UB before the MTE3 copy.
CATLASS_DEVICE_SIMD_VF void SaraPackPzN(__ubuf__ bfloat16_t* dst,
                                        __ubuf__ bfloat16_t* src) {
  using namespace AscendC::MicroAPI;
  RegTensor<bfloat16_t> row;
  MaskReg full = CreateMask<bfloat16_t, MaskPattern::ALL>();
  for (uint16_t r = 0; r < 64; ++r) {
    LoadAlign(row, src + r * 128);
    StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
        dst + r * 16, row, 64, full);
  }
}

__aicore__ inline void SaraStorePDirect(
    const AscendC::LocalTensor<bfloat16_t>& ring,
    const AscendC::LocalTensor<bfloat16_t>& packed,
    const AscendC::LocalTensor<bfloat16_t>& rowmajor,
    int tile,
    int lane) {
  using namespace AscendC;
  WaitFlag<HardEvent::MTE3_V>(0);
  SaraPackPzN((__ubuf__ bfloat16_t*)packed.GetPhyAddr(),
              (__ubuf__ bfloat16_t*)rowmajor.GetPhyAddr());
  SetFlag<HardEvent::V_MTE3>(0);
  WaitFlag<HardEvent::V_MTE3>(0);
  const int slot = tile & 1;
  CrossCoreWaitFlag<4, PIPE_MTE3>(6 + slot);
  // zN: eight column groups, 64 rows each, full destination has 128 rows.
  DataCopy(
      ring[slot * 16384 + lane * 1024], packed, DataCopyParams(8, 64, 0, 64));
  CrossCoreSetFlag<4, PIPE_MTE3>(6 + slot);
  // Exactly one outstanding UB-DMA-free token, including the last tile.
  SetFlag<HardEvent::MTE3_V>(0);
}

// 950 native FIX writes row halves to the two AIV UBs at the same offset.
constexpr AscendC::FixpipeConfig SARA_FIX_UB_CFG = {
    AscendC::CO2Layout::ROW_MAJOR,
    true};
template <typename T>
__aicore__ inline void SaraFixToUb(const AscendC::LocalTensor<T>& dst,
                                   const AscendC::LocalTensor<float>& src,
                                   int n) {
  AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> cp;
  cp.nSize = n;
  cp.mSize = 128;
  cp.srcStride = 128;
  cp.dstStride = n;
  cp.quantPre = AscendC::IsSameType<T, float>::value  ? QuantMode_t::NoQuant
                : AscendC::IsSameType<T, half>::value ? QuantMode_t::F322F16
                                                      : QuantMode_t::F322BF16;
  cp.reluEn = false;
  cp.unitFlag = 0;
  if constexpr (AscendC::IsSameType<T, float>::value) {
    cp.dualDstCtl = 1;
    AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src, cp);
  } else {
    // 950 dual destination mode requires NoQuant. Split 16-bit conversion
    // manually.
    cp.mSize = 64;
    cp.dualDstCtl = 0;
    cp.subBlockId = false;
    AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src, cp);
    cp.subBlockId = true;
    AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src[1024], cp);
  }
}

__aicore__ inline void PairedStoreP(
    const AscendC::LocalTensor<float>& p,
    const AscendC::LocalTensor<bfloat16_t>& buffer,
    const AscendC::LocalTensor<float>& scratch,
    const AscendC::GlobalTensor<bfloat16_t>& high,
    const AscendC::GlobalTensor<bfloat16_t>& low,
    int core,
    int lane,
    int stages,
    int index,
    int iterations,
    int cross,
    bool accurate,
    bool preconverted) {
  using namespace AscendC;
  SetMaskNorm();
  SetVectorMask<uint8_t>(0, 0xffffffffffffffffULL);
  WaitFlag<HardEvent::MTE3_V>(0);
  PipeBarrier<PIPE_V>();
  if (!preconverted)
    tl::ascend::copy_ub_to_ub<bfloat16_t, float, 8192>(
        buffer, p, 64, 128, 128, 64, 128, 128);
  SetFlag<HardEvent::V_MTE3>(0);
  WaitFlag<HardEvent::V_MTE3>(0);
  AscendC::DataCopy(
      high[(core * stages + index) * 16384 + lane * 8192], buffer, 8192);
  SetFlag<HardEvent::MTE3_V>(0);
  if (accurate) {
    PipeBarrier<PIPE_V>();
    tl::ascend::copy_ub_to_ub<float, bfloat16_t, 8192>(
        scratch, buffer, 64, 128, 128, 64, 128, 128);
    PipeBarrier<PIPE_V>();
    SetMaskNorm();
    SetVectorMask<uint8_t>(0, 0xffffffffffffffffULL);
    Sub<float, false>(
        scratch, p, scratch, MASK_PLACEHOLDER, 128, BinaryRepeatParams());
    WaitFlag<HardEvent::MTE3_V>(0);
    PipeBarrier<PIPE_V>();
    tl::ascend::copy_ub_to_ub<bfloat16_t, float, 8192>(
        buffer, scratch, 64, 128, 128, 64, 128, 128);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    tl::ascend::copy_ub_to_gm<bfloat16_t, 128, 64>(
        low[(core * stages + index) * 16384 + lane * 8192],
        buffer,
        128,
        64,
        128);
    SetFlag<HardEvent::MTE3_V>(0);
  }
  if ((index + 1) % cross == 0 || index + 1 == iterations)
    CrossCoreSetFlag<0x2, PIPE_MTE3>(2);
}

template <int32_t HEAD_DIM>
__aicore__ inline void SegmentAttentionPaired(GM_ADDR Q_handle,
                                              GM_ADDR K_handle,
                                              GM_ADDR V_handle,
                                              GM_ADDR Output_handle,
                                              GM_ADDR q_seq_starts_handle,
                                              GM_ADDR segment_offsets_handle,
                                              GM_ADDR segment_rules_handle,
                                              GM_ADDR workspace_1_handle,
                                              GM_ADDR workspace_2_handle,
                                              GM_ADDR workspace_3_handle,
                                              GM_ADDR workspace_s_fp32_handle,
                                              GM_ADDR key_cache_handle,
                                              GM_ADDR value_cache_handle,
                                              GM_ADDR block_table_handle,
                                              GM_ADDR prefix_lens_handle,
                                              GM_ADDR sm_scale_handle,
                                              int64_t num_kv_heads,
                                              int64_t kv_group,
                                              int32_t core_num,
                                              int32_t num_stages,
                                              int32_t cross_interval,
                                              int64_t total_q,
                                              int64_t batch,
                                              int64_t max_segs,
                                              int64_t max_blocks) {
  // Two QK tiles form one softmax/PV pair and fit entirely in AIV UB.
  if constexpr (HEAD_DIM == 128) {
    num_stages = 2;
    cross_interval = 1;
  }
  static_assert(HEAD_DIM == 32 || HEAD_DIM == 64,
                "Paired attention supports small heads");
  using UbLayout = sara::PairedUbLayout950;
  constexpr int32_t head_dim = HEAD_DIM;
  constexpr int32_t output_tile_elements = 128 * HEAD_DIM;
  AscendC::TPipe pipe;

  AscendC::GlobalTensor<bfloat16_t> Q;
  Q.SetGlobalBuffer((__gm__ bfloat16_t*)Q_handle);
  AscendC::GlobalTensor<bfloat16_t> K;
  K.SetGlobalBuffer((__gm__ bfloat16_t*)K_handle);
  AscendC::GlobalTensor<bfloat16_t> V;
  V.SetGlobalBuffer((__gm__ bfloat16_t*)V_handle);
  AscendC::GlobalTensor<bfloat16_t> Output;
  Output.SetGlobalBuffer((__gm__ bfloat16_t*)Output_handle);
  AscendC::GlobalTensor<int> q_seq_starts;
  q_seq_starts.SetGlobalBuffer((__gm__ int*)q_seq_starts_handle);
  AscendC::GlobalTensor<int> segment_offsets;
  segment_offsets.SetGlobalBuffer((__gm__ int*)segment_offsets_handle);
  AscendC::GlobalTensor<int> segment_rules;
  segment_rules.SetGlobalBuffer((__gm__ int*)segment_rules_handle);
  AscendC::GlobalTensor<bfloat16_t> workspace_1;
  workspace_1.SetGlobalBuffer((__gm__ bfloat16_t*)workspace_1_handle);
  AscendC::GlobalTensor<bfloat16_t> probability_residual;
  probability_residual.SetGlobalBuffer((__gm__ bfloat16_t*)workspace_1_handle);
  AscendC::GlobalTensor<bfloat16_t> workspace_2;
  workspace_2.SetGlobalBuffer((__gm__ bfloat16_t*)workspace_2_handle);
  AscendC::GlobalTensor<bfloat16_t> workspace_3_bf16;
  workspace_3_bf16.SetGlobalBuffer((__gm__ bfloat16_t*)workspace_3_handle);
  AscendC::GlobalTensor<float> workspace_s_fp32;
  workspace_s_fp32.SetGlobalBuffer((__gm__ float*)workspace_s_fp32_handle);
  AscendC::GlobalTensor<bfloat16_t> key_cache;
  key_cache.SetGlobalBuffer((__gm__ bfloat16_t*)key_cache_handle);
  AscendC::GlobalTensor<bfloat16_t> value_cache;
  value_cache.SetGlobalBuffer((__gm__ bfloat16_t*)value_cache_handle);
  AscendC::GlobalTensor<int> block_table;
  block_table.SetGlobalBuffer((__gm__ int*)block_table_handle);
  AscendC::GlobalTensor<int> prefix_lens;
  prefix_lens.SetGlobalBuffer((__gm__ int*)prefix_lens_handle);
  AscendC::GlobalTensor<float> sm_scale;
  sm_scale.SetGlobalBuffer((__gm__ float*)sm_scale_handle);
  const float scale_value = sm_scale.GetValue(0);
  constexpr float default_scale =
      HEAD_DIM == 128 ? 0.0883883461356163f
                      : (HEAD_DIM == 64 ? 0.125f : 0.1767766922712326f);
  const bool non_default_scale = scale_value != default_scale;

  AscendC::TBuf<AscendC::TPosition::A2> ascend_l0a;
  pipe.InitBuffer(ascend_l0a, 65536);
  AscendC::TBuf<AscendC::TPosition::B2> ascend_l0b;
  pipe.InitBuffer(ascend_l0b, 65536);
  AscendC::TBuf<AscendC::TPosition::A1> ascend_l1;
  pipe.InitBuffer(ascend_l1, 524032);
  AscendC::TBuf<AscendC::TPosition::CO1> ascend_l0c;
  pipe.InitBuffer(ascend_l0c, 131072);
  AscendC::TBuf<AscendC::TPosition::VECCALC> ascend_ub;
  pipe.InitBuffer(ascend_ub, UbLayout::kUbBytes);
  pipe.Destroy();
  auto cid = AscendC::GetBlockIdx();
  if ASCEND_IS_AIV {
    cid = cid / 2;
  }
  int total_seq_tiles = 0;
  int b_i = 0;
  int s_local = 0;
  int total_seq_len_b = 0;
  int k_upper_bound = 0;
  int num_k_tiles = 0;
  int last_seg_start = 0;
  int gap_k_start = 0;
  int gap_k_end = 0;
  int gap_size = 0;
  int num_effective_k = 0;
  int kv_start = 0;
  int kv_size = 0;
  int seg_id = 0;
  auto q_l1 = ascend_l1.GetWithOffset<bfloat16_t>(16384, 0);
  auto k_l1 = ascend_l1.GetWithOffset<bfloat16_t>(16384, 32768);
  constexpr int32_t cached_candidate_tiles = 4;
  static_assert(
      131072 + 2 * cached_candidate_tiles * 128 * HEAD_DIM *
                   sizeof(bfloat16_t) <=
          524032,
      "Tagged candidate K cache must fit in L1 alongside Q/K/V/P staging");
  auto k_cached_l1 = ascend_l1.GetWithOffset<bfloat16_t>(
      2 * cached_candidate_tiles * 128 * HEAD_DIM, 131072);
  auto l0a_s = ascend_l0a.GetWithOffset<bfloat16_t>(32768, 0);
  auto l0b_s = ascend_l0b.GetWithOffset<bfloat16_t>(32768, 0);
  auto l0c_s = ascend_l0c.GetWithOffset<float>(32768, 0);
  auto v_l1 = ascend_l1.GetWithOffset<bfloat16_t>(16384, 65536);
  auto p_l1 = ascend_l1.GetWithOffset<bfloat16_t>(16384, 98304);
  constexpr uint32_t kDirectPBase = 393216;
  static_assert(
      131072 + 2 * cached_candidate_tiles * 128 * HEAD_DIM * 2 <= kDirectPBase,
      "K cache overlaps P ring");
  static_assert(kDirectPBase + 2 * 32768 <= 524032, "P ring exceeds L1");
  auto direct_p_l1 = ascend_l1.GetWithOffset<bfloat16_t>(32768, kDirectPBase);
  auto l0b_o = ascend_l0b.GetWithOffset<bfloat16_t>(32768, 0);
  auto l0a_o = ascend_l0a.GetWithOffset<bfloat16_t>(32768, 0);
  auto row_rule_buf = AscendC::LocalTensor<int>(
      AscendC::TPosition::VECCALC, UbLayout::kRowRules, 64);
  auto row_seg_start_buf = AscendC::LocalTensor<int>(
      AscendC::TPosition::VECCALC, UbLayout::kRowStarts, 64);
  auto row_seg_end_buf = AscendC::LocalTensor<int>(
      AscendC::TPosition::VECCALC, UbLayout::kRowEnds, 64);
  auto acc_o = AscendC::LocalTensor<float>(
      AscendC::TPosition::VECCALC, UbLayout::kAccO, 64 * head_dim);
  auto sumexp = AscendC::LocalTensor<float>(
      AscendC::TPosition::VECCALC, UbLayout::kSumexp, 64);
  auto neg_sm = AscendC::LocalTensor<float>(
      AscendC::TPosition::VECCALC, UbLayout::kNegMax, 128);
  auto tmp_ub = AscendC::LocalTensor<uint8_t>(
      AscendC::TPosition::VECCALC, UbLayout::kScratch, 4672);
  auto bcast_buf = AscendC::LocalTensor<float>(
      AscendC::TPosition::VECCALC, UbLayout::kBroadcast, 64 * head_dim);
  auto sumexp_is = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC,
                                               UbLayout::kPairSums,
                                               UbLayout::kPairStateElements);
  auto r_factors = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC,
                                               UbLayout::kFactors,
                                               UbLayout::kPairStateElements);
  auto buf_2d = AscendC::LocalTensor<float>(
      AscendC::TPosition::VECCALC, UbLayout::kBroadcast, 8192);
  auto score_pair = AscendC::LocalTensor<float>(
      AscendC::TPosition::VECCALC, UbLayout::kScorePair, 8192);
  auto work_ub = AscendC::LocalTensor<float>(
      AscendC::TPosition::VECCALC, UbLayout::kWork, 8192);
  auto acc_s_half = AscendC::LocalTensor<bfloat16_t>(
      AscendC::TPosition::VECCALC, UbLayout::kProbHalf, 8192);
  auto o_io_buf = AscendC::LocalTensor<bfloat16_t>(
      AscendC::TPosition::VECCALC, UbLayout::kOIO, 8192);
  auto o_work_buf = AscendC::LocalTensor<float>(
      AscendC::TPosition::VECCALC, UbLayout::kWork, 64 * head_dim);
  auto o_acc_half = AscendC::LocalTensor<bfloat16_t>(
      AscendC::TPosition::VECCALC, UbLayout::kProbHalf, 64 * head_dim);
  auto vid = AscendC::GetSubBlockIdx();
  total_seq_tiles = 0;
  // Request metadata is immutable for this launch. The common single-
  // request path keeps it in scalar registers across every query/head task.
  const int32_t single_q_start = batch == 1 ? q_seq_starts.GetValue(0) : 0;
  const int32_t single_prefix = batch == 1 ? prefix_lens.GetValue(0) : 0;
  const int32_t single_length =
      batch == 1 ? segment_offsets.GetValue(max_segs) : 0;
  for (int32_t request = 0; request < batch; ++request)
    total_seq_tiles += (q_seq_starts.GetValue(request + 1) -
                        q_seq_starts.GetValue(request) + 127) /
                       128;
  int32_t total_tasks = (total_seq_tiles * 8);
  if ASCEND_IS_AIC {
    int64_t key_cache_tag0 = -1, key_cache_tag1 = -1;
    uint32_t key_cache_mask0 = 0, key_cache_mask1 = 0;
    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(3);
    AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(6);
    AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(22);
    AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(7);
    AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(23);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(1);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(2);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(3);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(1);
    int32_t condval;
    if (cid < total_tasks) {
      condval = ((total_tasks - cid + core_num - 1) / core_num);
    } else {
      condval = 0;
    }
    for (int32_t core_index = 0; core_index < condval; ++core_index) {
      const int32_t task_id =
          sara::TaskId(core_index, cid, core_num, total_tasks);
      b_i = 0;
      s_local = task_id / 8;
      if (batch != 1) {
        for (int32_t request = 0; request < batch; ++request) {
          const int32_t live_tiles = (q_seq_starts.GetValue(request + 1) -
                                      q_seq_starts.GetValue(request) + 127) /
                                     128;
          if (s_local < live_tiles) {
            b_i = request;
            break;
          }
          s_local -= live_tiles;
        }
      }
      total_seq_len_b = batch == 1
                            ? single_length
                            : segment_offsets.GetValue(
                                  (int64_t)b_i * (max_segs + 1) + max_segs);
      int32_t q_start =
          (batch == 1 ? single_prefix : prefix_lens.GetValue(b_i)) +
          s_local * 128;
      int32_t condval_3;
      if ((q_start + 128) < total_seq_len_b) {
        condval_3 = (q_start + 128);
      } else {
        condval_3 = total_seq_len_b;
      }
      int32_t q_end = condval_3;
      int32_t prefix_len_b =
          (batch == 1 ? single_prefix : prefix_lens.GetValue(b_i));
      int32_t condval_4;
      if (prefix_len_b <= q_start) {
        condval_4 = q_start;
      } else {
        condval_4 = prefix_len_b;
      }
      int32_t q_packed_start =
          (((batch == 1 ? single_q_start : q_seq_starts.GetValue(b_i)) +
            condval_4) -
           prefix_len_b);
      const auto interaction =
          GetSegmentInteraction(segment_offsets,
                                segment_rules,
                                static_cast<int64_t>(b_i) * (max_segs + 1),
                                max_segs);
      // Keep a few candidate KV blocks in unused L1 across query tiles.
      // A core normally alternates two heads; tags also handle arbitrary
      // core limits, GQA groups and request changes safely.
      const int32_t query_head = task_id % 8;
      const int32_t cached_head_slot = query_head / 4;
      const int64_t requested_key_tag =
          (int64_t)b_i * 8 + query_head / kv_group;
      if (cached_head_slot == 0) {
        if (key_cache_tag0 != requested_key_tag) {
          key_cache_tag0 = requested_key_tag;
          key_cache_mask0 = 0;
        }
      } else {
        if (key_cache_tag1 != requested_key_tag) {
          key_cache_tag1 = requested_key_tag;
          key_cache_mask1 = 0;
        }
      }
      const int32_t first_cached_k = 0;
      bool _overlaps =
          ((q_start < interaction.end) & (interaction.begin < q_end));
      int32_t condval_5;
      if (_overlaps & (q_end < interaction.end)) {
        condval_5 = interaction.end;
      } else {
        condval_5 = q_end;
      }
      k_upper_bound = condval_5;
      num_k_tiles = ((k_upper_bound + 127) / 128);
      last_seg_start = SegmentGapPrefix(
          segment_offsets, segment_rules, b_i, max_segs, q_start, q_end);
      gap_k_start = ((last_seg_start + 127) / 128);
      gap_k_end = (q_start / 128);
      int32_t condval_6;
      if ((last_seg_start <= q_start) & (gap_k_start < gap_k_end)) {
        condval_6 = (gap_k_end - gap_k_start);
      } else {
        condval_6 = 0;
      }
      gap_size = condval_6;
      num_effective_k = (num_k_tiles - gap_size);
      AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(3);
      int32_t condval_8;
      if (prefix_len_b <= q_start) {
        condval_8 = q_start;
      } else {
        condval_8 = prefix_len_b;
      }
      int32_t condval_7;
      if (0 < (q_end - condval_8)) {
        int32_t condval_9;
        if (prefix_len_b <= q_start) {
          condval_9 = q_start;
        } else {
          condval_9 = prefix_len_b;
        }
        condval_7 = (q_end - condval_9);
      } else {
        condval_7 = 0;
      }
      int32_t condval_11;
      if (prefix_len_b <= q_start) {
        condval_11 = q_start;
      } else {
        condval_11 = prefix_len_b;
      }
      int32_t condval_10;
      if (0 < (q_end - condval_11)) {
        int32_t condval_12;
        if (prefix_len_b <= q_start) {
          condval_12 = q_start;
        } else {
          condval_12 = prefix_len_b;
        }
        condval_10 = (q_end - condval_12);
      } else {
        condval_10 = 0;
      }
      tl::ascend::copy_gm_to_l1<bfloat16_t, 128, HEAD_DIM>(
          q_l1[0],
          Q[(((int64_t)q_packed_start * (8 * head_dim)) +
             ((task_id % 8) * head_dim))],
          (8 * head_dim),
          ((condval_7 <= (total_q - q_packed_start))
               ? condval_10
               : ((0 < (total_q - q_packed_start)) ? (total_q - q_packed_start)
                                                   : 0)),
          head_dim,
          true);
      AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(3);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(3);
      int32_t num_outer = ((num_effective_k + num_stages - 1) / num_stages);
      for (int32_t k_outer = 0; k_outer < num_outer; ++k_outer) {
        int32_t _remaining = (num_effective_k - (k_outer * num_stages));
        AscendC::CrossCoreWaitFlag(1);
        // Non-default scales reuse consumed FP32 score slots for partial O.
        // Finish consuming the previous O batch before overwriting its slots
        // with new scores, including when advancing to another query tile.
        if (HEAD_DIM == 128 || non_default_scale) AscendC::CrossCoreWaitFlag(5);
        int32_t condval_13;
        if (_remaining < num_stages) {
          condval_13 = _remaining;
        } else {
          condval_13 = num_stages;
        }
        for (int32_t i = 0; i < condval_13; ++i) {
          int32_t condval_14;
          if (((last_seg_start <= q_start) &
               (gap_k_start <= ((k_outer * num_stages) + i))) &
              (0 < gap_size)) {
            condval_14 = (((k_outer * num_stages) + i) + gap_size);
          } else {
            condval_14 = ((k_outer * num_stages) + i);
          }
          int32_t k_idx = condval_14;
          kv_start = (k_idx * 128);
          int32_t condval_15;
          if ((kv_start + 128) < k_upper_bound) {
            condval_15 = 128;
          } else {
            condval_15 = (k_upper_bound - kv_start);
          }
          kv_size = condval_15;
          AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(0);
          const int32_t cache_entry = k_idx - first_cached_k;
          const bool use_cached_slot = kv_size == 128 && cache_entry >= 0 &&
                                       cache_entry < cached_candidate_tiles;
          const uint32_t cache_bit = use_cached_slot ? 1U << cache_entry : 0;
          const uint32_t loaded_tiles =
              cached_head_slot == 0 ? key_cache_mask0 : key_cache_mask1;
          const bool key_resident =
              cache_bit != 0 && (loaded_tiles & cache_bit) != 0;
          auto k_source = k_l1;
          if (use_cached_slot)
            k_source = k_cached_l1[(cached_head_slot * cached_candidate_tiles +
                                    cache_entry) *
                                   128 * HEAD_DIM];
          if (!key_resident) {
            if (kv_start < prefix_len_b) {
              int32_t cache_block_idx = (kv_start / 128);
              int32_t physical_block = block_table.GetValue(
                  ((((int64_t)b_i) * ((int64_t)max_blocks)) +
                   ((int64_t)cache_block_idx)));
              int32_t block_offset_start = (kv_start % 128);
              int32_t condval_16;
              if ((kv_size + block_offset_start) <= 128) {
                condval_16 = kv_size;
              } else {
                condval_16 =
                    ((block_offset_start < 128) ? (128 - block_offset_start)
                                                : 0);
              }
              tl::ascend::copy_gm_to_l1<bfloat16_t, 128, HEAD_DIM>(
                  k_source,
                  key_cache[(((int64_t)physical_block *
                              (128 * num_kv_heads * head_dim)) +
                             ((int64_t)block_offset_start *
                              (num_kv_heads * head_dim)) +
                             (((task_id % 8) / kv_group) * head_dim))],
                  (num_kv_heads * head_dim),
                  condval_16,
                  head_dim,
                  true);
            } else {
              int32_t kv_packed_start = q_packed_start + kv_start - q_start;
              int32_t condval_17;
              if (kv_size <= (total_q - kv_packed_start)) {
                condval_17 = kv_size;
              } else {
                condval_17 = ((0 < (total_q - kv_packed_start))
                                  ? (total_q - kv_packed_start)
                                  : 0);
              }
              tl::ascend::copy_gm_to_l1<bfloat16_t, 128, HEAD_DIM>(
                  k_source,
                  K[((kv_packed_start * (num_kv_heads * head_dim)) +
                     (((task_id % 8) / kv_group) * head_dim))],
                  (num_kv_heads * head_dim),
                  condval_17,
                  head_dim,
                  true);
            }
            if (use_cached_slot) {
              if (cached_head_slot == 0)
                key_cache_mask0 |= cache_bit;
              else
                key_cache_mask1 |= cache_bit;
            }
          }
          AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
          AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>((i % 2));
          if (i < 2) {
            tl::ascend::copy_l1_to_l0a<bfloat16_t, 128, HEAD_DIM, false>(
                l0a_s[(i * 16384)], q_l1[0], 128, head_dim);
          }
          AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
          tl::ascend::copy_l1_to_l0b<bfloat16_t, 128, HEAD_DIM, true>(
              l0b_s[((i % 2) * 16384)], k_source, head_dim, 128);
          AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(0);
          AscendC::SetFlag<AscendC::HardEvent::MTE1_M>((i % 2));
          AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>((i % 2));
          AscendC::WaitFlag<AscendC::HardEvent::FIX_M>((i % 2));
          tl::ascend::mma<bfloat16_t, float, 128, 128>(l0a_s[((i % 2) * 16384)],
                                                       l0b_s[((i % 2) * 16384)],
                                                       l0c_s[((i % 2) * 16384)],
                                                       (bool)1,
                                                       head_dim);
          AscendC::SetFlag<AscendC::HardEvent::M_MTE1>((i % 2));
          AscendC::SetFlag<AscendC::HardEvent::M_FIX>((i % 2));
          AscendC::WaitFlag<AscendC::HardEvent::M_FIX>((i % 2));
          // The paired small-head path keeps QK scores in FP32 through the
          // Vector softmax.
          tl::ascend::copy_l0c_to_gm<float,
                                     float,
                                     Catlass::layout::RowMajor,
                                     128,
                                     128,
                                     0>(
              workspace_s_fp32[(cid * num_stages + i) * 16384],
              l0c_s[(i % 2) * 16384],
              128,
              128,
              128,
              0);
          AscendC::SetFlag<AscendC::HardEvent::FIX_M>((i % 2));
          if ((i + 1) % cross_interval == 0 || i + 1 == condval_13)
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(0);
        }
        if (HEAD_DIM != 128 && !non_default_scale)
          AscendC::CrossCoreWaitFlag(5);
        int32_t condval_18;
        if (_remaining < num_stages) {
          condval_18 = _remaining;
        } else {
          condval_18 = num_stages;
        }
        for (int32_t i_1 = 0; i_1 < condval_18; ++i_1) {
          int32_t condval_19;
          if (((last_seg_start <= q_start) &
               (gap_k_start <= ((k_outer * num_stages) + i_1))) &
              (0 < gap_size)) {
            condval_19 = (((k_outer * num_stages) + i_1) + gap_size);
          } else {
            condval_19 = ((k_outer * num_stages) + i_1);
          }
          int32_t k_idx_1 = condval_19;
          kv_start = (k_idx_1 * 128);
          int32_t condval_20;
          if ((kv_start + 128) < k_upper_bound) {
            condval_20 = 128;
          } else {
            condval_20 = (k_upper_bound - kv_start);
          }
          kv_size = condval_20;
          AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(2);
          if (kv_start < prefix_len_b) {
            int32_t cache_block_idx_1 = (kv_start / 128);
            int32_t physical_block_1 =
                block_table.GetValue(((((int64_t)b_i) * ((int64_t)max_blocks)) +
                                      ((int64_t)cache_block_idx_1)));
            int32_t block_offset_start_1 = (kv_start % 128);
            int32_t condval_21;
            if ((kv_size + block_offset_start_1) <= 128) {
              condval_21 = kv_size;
            } else {
              condval_21 =
                  ((block_offset_start_1 < 128) ? (128 - block_offset_start_1)
                                                : 0);
            }
            tl::ascend::copy_gm_to_l1<bfloat16_t, 128, HEAD_DIM>(
                v_l1[0],
                value_cache[(((int64_t)physical_block_1 *
                              (128 * num_kv_heads * head_dim)) +
                             ((int64_t)block_offset_start_1 *
                              (num_kv_heads * head_dim)) +
                             (((task_id % 8) / kv_group) * head_dim))],
                (num_kv_heads * head_dim),
                condval_21,
                head_dim,
                true);
          } else {
            int32_t kv_packed_start_1 = q_packed_start + kv_start - q_start;
            int32_t condval_22;
            if (kv_size <= (total_q - kv_packed_start_1)) {
              condval_22 = kv_size;
            } else {
              condval_22 = ((0 < (total_q - kv_packed_start_1))
                                ? (total_q - kv_packed_start_1)
                                : 0);
            }
            tl::ascend::copy_gm_to_l1<bfloat16_t, 128, HEAD_DIM>(
                v_l1[0],
                V[((kv_packed_start_1 * (num_kv_heads * head_dim)) +
                   (((task_id % 8) / kv_group) * head_dim))],
                (num_kv_heads * head_dim),
                condval_22,
                head_dim,
                true);
          }
          AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(2);
          const int32_t side = i_1 % 2;
          const int32_t pair = i_1 / 2;
          const int32_t out_side = pair % 2;
          const bool finish_pair = side == 1 || i_1 + 1 == condval_18;
          const bool direct_p =
              HEAD_DIM == 128 &&
              !PairedUseProbabilityResidual(q_start, non_default_scale) &&
              num_effective_k > 1;
          if (direct_p) {
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(6 + (i_1 & 1));
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(22 + (i_1 & 1));
          } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(1);
            if (i_1 % cross_interval == 0) AscendC::CrossCoreWaitFlag(2);
            tl::ascend::copy_gm_to_l1<bfloat16_t, 128, 128>(
                p_l1,
                workspace_2[(cid * num_stages + i_1) * 16384],
                128,
                128,
                128,
                true);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(1);
          }
          AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(2);
          AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(side);
          tl::ascend::copy_l1_to_l0b<bfloat16_t, 128, HEAD_DIM, false>(
              l0b_o[side * 16384], v_l1, 128, HEAD_DIM);
          AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(2);
          if (!direct_p) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(1);
          auto p_source = direct_p ? direct_p_l1[(i_1 & 1) * 16384] : p_l1;
          tl::ascend::copy_l1_to_l0a<bfloat16_t, 128, 128, false>(
              l0a_o[side * 16384], p_source, 128, 128);
          if (direct_p) {
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(6 + (i_1 & 1));
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(22 + (i_1 & 1));
          } else {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(1);
          }
          AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(side);
          AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(side);
          if (side == 0) AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(out_side);
          tl::ascend::mma<bfloat16_t, float, 128, 128>(l0a_o[side * 16384],
                                                       l0b_o[side * 16384],
                                                       l0c_s[out_side * 16384],
                                                       side == 0,
                                                       128,
                                                       HEAD_DIM);
          if (PairedUseProbabilityResidual(q_start, non_default_scale)) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(side);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(side);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(1);
            tl::ascend::copy_gm_to_l1<bfloat16_t, 128, 128>(
                p_l1,
                probability_residual[(cid * num_stages + i_1) * 16384],
                128,
                128,
                128,
                true);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(1);
            tl::ascend::copy_l1_to_l0a<bfloat16_t, 128, 128, false>(
                l0a_o[side * 16384], p_l1, 128, 128);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(side);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(side);
            tl::ascend::mma<bfloat16_t, float, 128, 128>(
                l0a_o[side * 16384],
                l0b_o[side * 16384],
                l0c_s[out_side * 16384],
                false,
                128,
                HEAD_DIM);
          }
          AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(side);
          if (finish_pair) {
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(out_side);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out_side);
            if constexpr (HEAD_DIM == 128) {
              if (non_default_scale)
                SaraFixToUb(o_work_buf, l0c_s[out_side * 16384], HEAD_DIM);
              else
                SaraFixToUb(o_io_buf, l0c_s[out_side * 16384], HEAD_DIM);
            } else {
              if (non_default_scale) {
                // Pair p has consumed score slots 2p and 2p+1. Reusing slot p
                // cannot overwrite an unread score; D<=128 fits in one slot.
                tl::ascend::copy_l0c_to_gm<float,
                                           float,
                                           Catlass::layout::RowMajor,
                                           128,
                                           128,
                                           0>(
                    workspace_s_fp32[(cid * num_stages + pair) * 16384],
                    l0c_s[out_side * 16384],
                    HEAD_DIM,
                    128,
                    HEAD_DIM,
                    0);
              } else {
                tl::ascend::copy_l0c_to_gm<float,
                                           bfloat16_t,
                                           Catlass::layout::RowMajor,
                                           128,
                                           128,
                                           0>(
                    workspace_3_bf16[(cid * num_stages + pair) *
                                     output_tile_elements],
                    l0c_s[out_side * 16384],
                    HEAD_DIM,
                    128,
                    HEAD_DIM,
                    0);
              }
            }
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out_side);
            if ((pair + 1) % cross_interval == 0 || i_1 + 1 == condval_18)
              AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(4);
          }
        }
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(3);
      }
      AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(3);
    }
    // Consume the final buffer-available tokens, including on idle blocks.
    // The corresponding AIV producers issue one initial token plus one for
    // each outer iteration; the loop above consumes only the iteration tokens.
    AscendC::CrossCoreWaitFlag(1);
    AscendC::CrossCoreWaitFlag(5);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(3);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(1);
  }
  if ASCEND_IS_AIV {
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(1);
    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(5);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
    int32_t condval_23;
    if (cid < total_tasks) {
      condval_23 = ((total_tasks - cid + core_num - 1) / core_num);
    } else {
      condval_23 = 0;
    }
    for (int32_t core_index_1 = 0; core_index_1 < condval_23; ++core_index_1) {
      const int32_t task_id =
          sara::TaskId(core_index_1, cid, core_num, total_tasks);
      b_i = 0;
      s_local = task_id / 8;
      if (batch != 1) {
        for (int32_t request = 0; request < batch; ++request) {
          const int32_t live_tiles = (q_seq_starts.GetValue(request + 1) -
                                      q_seq_starts.GetValue(request) + 127) /
                                     128;
          if (s_local < live_tiles) {
            b_i = request;
            break;
          }
          s_local -= live_tiles;
        }
      }
      total_seq_len_b = batch == 1
                            ? single_length
                            : segment_offsets.GetValue(
                                  (int64_t)b_i * (max_segs + 1) + max_segs);
      int32_t q_start_1 =
          (batch == 1 ? single_prefix : prefix_lens.GetValue(b_i)) +
          s_local * 128;
      int32_t condval_26;
      if ((q_start_1 + 128) < total_seq_len_b) {
        condval_26 = (q_start_1 + 128);
      } else {
        condval_26 = total_seq_len_b;
      }
      int32_t q_end_1 = condval_26;
      int32_t prefix_len_b_1 =
          (batch == 1 ? single_prefix : prefix_lens.GetValue(b_i));
      int32_t condval_27;
      if (prefix_len_b_1 <= q_start_1) {
        condval_27 = q_start_1;
      } else {
        condval_27 = prefix_len_b_1;
      }
      int32_t q_packed_start_1 =
          (((batch == 1 ? single_q_start : q_seq_starts.GetValue(b_i)) +
            condval_27) -
           prefix_len_b_1);
      const auto interaction =
          GetSegmentInteraction(segment_offsets,
                                segment_rules,
                                static_cast<int64_t>(b_i) * (max_segs + 1),
                                max_segs);
      bool _overlaps_1 =
          ((q_start_1 < interaction.end) & (interaction.begin < q_end_1));
      int32_t condval_28;
      if (_overlaps_1 & (q_end_1 < interaction.end)) {
        condval_28 = interaction.end;
      } else {
        condval_28 = q_end_1;
      }
      k_upper_bound = condval_28;
      num_k_tiles = ((k_upper_bound + 127) / 128);
      last_seg_start = SegmentGapPrefix(
          segment_offsets, segment_rules, b_i, max_segs, q_start_1, q_end_1);
      gap_k_start = ((last_seg_start + 127) / 128);
      gap_k_end = (q_start_1 / 128);
      int32_t condval_29;
      if ((last_seg_start <= q_start_1) & (gap_k_start < gap_k_end)) {
        condval_29 = (gap_k_end - gap_k_start);
      } else {
        condval_29 = 0;
      }
      gap_size = condval_29;
      num_effective_k = (num_k_tiles - gap_size);
      const int64_t off_base = (int64_t)b_i * (max_segs + 1);
      const int32_t first_row = q_start_1 + vid * 64;
      int32_t lo = 0, hi = max_segs;
      while (lo < hi) {
        const int32_t mid = (lo + hi) / 2;
        if (segment_offsets.GetValue(off_base + mid + 1) <= first_row)
          lo = mid + 1;
        else
          hi = mid;
      }
      seg_id = lo < max_segs ? lo : max_segs - 1;
      int32_t row_start = segment_offsets.GetValue(off_base + seg_id);
      int32_t row_end = segment_offsets.GetValue(off_base + seg_id + 1);
      int32_t row_rule = segment_rules.GetValue(seg_id);
      const int32_t mask_first_rule = row_rule;
      const int32_t mask_first_start = row_start;
      const int32_t mask_first_end = row_end;
      const bool uniform_rows = first_row + 63 < row_end;
      if (!uniform_rows) {
        for (int32_t row = 0; row < 64; ++row) {
          while (first_row + row >= row_end && seg_id + 1 < max_segs) {
            ++seg_id;
            row_start = row_end;
            row_end = segment_offsets.GetValue(off_base + seg_id + 1);
            row_rule = segment_rules.GetValue(seg_id);
          }
          row_rule_buf.SetValue(row, row_rule);
          row_seg_start_buf.SetValue(row, row_start);
          row_seg_end_buf.SetValue(row, row_end);
        }
      }
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::SetMaskCount();
      AscendC::SetVectorMask<uint8_t>((uint64_t)0, 8192);
      AscendC::SetVectorMask<uint8_t>(0, 64 * head_dim);
      AscendC::Duplicate<float, false>(
          acc_o[0], 0.000000e+00f, AscendC::MASK_PLACEHOLDER, 1, 1, 8);
      AscendC::SetVectorMask<uint8_t>((uint64_t)0, 64);
      AscendC::Duplicate<float, false>(
          sumexp[0], 0.000000e+00f, AscendC::MASK_PLACEHOLDER, 1, 1, 8);
      AscendC::SetVectorMask<uint8_t>((uint64_t)0, 128);
      AscendC::Duplicate<float, false>(
          neg_sm[0], 1073741824, AscendC::MASK_PLACEHOLDER, 1, 1, 8);
      int32_t num_outer_1 = ((num_effective_k + num_stages - 1) / num_stages);
      for (int32_t k_outer_1 = 0; k_outer_1 < num_outer_1; ++k_outer_1) {
        int32_t _remaining_1 = (num_effective_k - (k_outer_1 * num_stages));
        AscendC::CrossCoreWaitFlag(3);
        int32_t condval_32;
        if (_remaining_1 < num_stages) {
          condval_32 = _remaining_1;
        } else {
          condval_32 = num_stages;
        }
        const int32_t pairs = (condval_32 + 1) / 2;
        for (int32_t pair = 0; pair < pairs; ++pair) {
          const int32_t i0 = pair * 2;
          const int32_t i1 = i0 + 1;
          const bool second = i1 < condval_32;
          const int32_t compact0 = k_outer_1 * num_stages + i0;
          const int32_t k0 = compact0 >= gap_k_start && gap_size > 0
                                 ? compact0 + gap_size
                                 : compact0;
          const int32_t compact1 = compact0 + 1;
          const int32_t k1 = compact1 >= gap_k_start && gap_size > 0
                                 ? compact1 + gap_size
                                 : compact1;
          const int32_t size0 =
              k_upper_bound - k0 * 128 < 128 ? k_upper_bound - k0 * 128 : 128;
          const int32_t size1 =
              k_upper_bound - k1 * 128 < 128 ? k_upper_bound - k1 * 128 : 128;
          AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
          if (i0 % cross_interval == 0) AscendC::CrossCoreWaitFlag(0);
          AscendC::DataCopy(
              work_ub,
              workspace_s_fp32[(cid * num_stages + i0) * 16384 + vid * 8192],
              8192);
          if (second) {
            if (i1 % cross_interval == 0) AscendC::CrossCoreWaitFlag(0);
            AscendC::DataCopy(
                score_pair,
                workspace_s_fp32[(cid * num_stages + i1) * 16384 + vid * 8192],
                8192);
          }
          AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
          AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
          AscendC::PipeBarrier<PIPE_V>();
          PairedMaskRows(work_ub,
                         row_rule_buf,
                         row_seg_start_buf,
                         row_seg_end_buf,
                         uniform_rows,
                         mask_first_rule,
                         mask_first_start,
                         mask_first_end,
                         first_row,
                         k0 * 128,
                         size0,
                         scale_value);
          if (second)
            PairedMaskRows(score_pair,
                           row_rule_buf,
                           row_seg_start_buf,
                           row_seg_end_buf,
                           uniform_rows,
                           mask_first_rule,
                           mask_first_start,
                           mask_first_end,
                           first_row,
                           k1 * 128,
                           size1,
                           scale_value);
          const int32_t cur = (k_outer_1 * (num_stages / 2) + pair) % 2;
          const int32_t prv = 1 - cur;
          tl::ascend::reduce_2d<float,
                                reduce2d_v2::Reduce2DKind::kMax,
                                true,
                                64,
                                128,
                                -1,
                                128,
                                false>(
              neg_sm[cur * 64], work_ub, tmp_ub.ReinterpretCast<float>());
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Muls<float, false>(neg_sm[cur * 64],
                                      neg_sm[cur * 64],
                                      -1.0f,
                                      AscendC::MASK_PLACEHOLDER,
                                      1,
                                      AscendC::UnaryRepeatParams());
          if (second) {
            tl::ascend::reduce_2d<float,
                                  reduce2d_v2::Reduce2DKind::kMax,
                                  true,
                                  64,
                                  128,
                                  -1,
                                  128,
                                  false>(sumexp_is[pair * 64],
                                         score_pair,
                                         tmp_ub.ReinterpretCast<float>());
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls<float, false>(sumexp_is[pair * 64],
                                        sumexp_is[pair * 64],
                                        -1.0f,
                                        AscendC::MASK_PLACEHOLDER,
                                        1,
                                        AscendC::UnaryRepeatParams());
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Min<float, false>(neg_sm[cur * 64],
                                       neg_sm[cur * 64],
                                       sumexp_is[pair * 64],
                                       AscendC::MASK_PLACEHOLDER,
                                       1,
                                       AscendC::BinaryRepeatParams());
          }
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Min<float, false>(neg_sm[cur * 64],
                                     neg_sm[cur * 64],
                                     neg_sm[prv * 64],
                                     AscendC::MASK_PLACEHOLDER,
                                     1,
                                     AscendC::BinaryRepeatParams());
          AscendC::PipeBarrier<PIPE_V>();
          const bool fast_p_cast =
              !PairedUseProbabilityResidual(q_start_1, non_default_scale) &&
              num_effective_k > 1;
          if (fast_p_cast) {
            // acc_s_half may still feed the previous pair's MTE3 write.
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            PairedExpSumBf16Vf(
                (__ubuf__ bfloat16_t*)acc_s_half.GetPhyAddr(),
                (__ubuf__ float*)work_ub.GetPhyAddr(),
                (__ubuf__ float*)neg_sm[cur * 64].GetPhyAddr(),
                (__ubuf__ float*)sumexp_is[pair * 64].GetPhyAddr());
            if (second)
              PairedExpSumBf16Vf(
                  (__ubuf__ bfloat16_t*)o_io_buf.GetPhyAddr(),
                  (__ubuf__ float*)score_pair.GetPhyAddr(),
                  (__ubuf__ float*)neg_sm[cur * 64].GetPhyAddr(),
                  (__ubuf__ float*)r_factors[pair * 64].GetPhyAddr());
          } else {
            PairedExpSumVf((__ubuf__ float*)work_ub.GetPhyAddr(),
                           (__ubuf__ float*)neg_sm[cur * 64].GetPhyAddr(),
                           (__ubuf__ float*)sumexp_is[pair * 64].GetPhyAddr());
            if (second)
              PairedExpSumVf(
                  (__ubuf__ float*)score_pair.GetPhyAddr(),
                  (__ubuf__ float*)neg_sm[cur * 64].GetPhyAddr(),
                  (__ubuf__ float*)r_factors[pair * 64].GetPhyAddr());
          }
          AscendC::PipeBarrier<PIPE_V>();
          // A single-KV first tile has no later online updates. Normalize P
          // before PV so its BF16 O is rounded in final-output units, avoiding
          // a second rounding error from dividing an unnormalized BF16 sum.
          if (num_effective_k == 1) {
            AscendC::PipeBarrier<PIPE_V>();
            tl::ascend::reduce_2d<float,
                                  reduce2d_v2::Reduce2DKind::kSum,
                                  true,
                                  64,
                                  128,
                                  -1,
                                  128,
                                  false>(
                sumexp_is[pair * 64], work_ub, tmp_ub.ReinterpretCast<float>());
            AscendC::PipeBarrier<PIPE_V>();
            tl::ascend::Broadcast<float, 2, 1, false>(buf_2d,
                                                      sumexp_is[pair * 64],
                                                      tmp_ub,
                                                      (uint32_t[]){64, 128},
                                                      (uint32_t[]){64, 1});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Div<float, false>(work_ub,
                                       work_ub,
                                       buf_2d,
                                       AscendC::MASK_PLACEHOLDER,
                                       128,
                                       AscendC::BinaryRepeatParams());
            AscendC::PipeBarrier<PIPE_V>();
            tl::ascend::reduce_2d<float,
                                  reduce2d_v2::Reduce2DKind::kSum,
                                  true,
                                  64,
                                  128,
                                  -1,
                                  128,
                                  false>(
                sumexp_is[pair * 64], work_ub, tmp_ub.ReinterpretCast<float>());
          }
          if (HEAD_DIM == 128 && fast_p_cast) {
            SaraStorePDirect(direct_p_l1,
                             buf_2d.ReinterpretCast<bfloat16_t>(),
                             acc_s_half,
                             i0,
                             vid);
            if (second)
              SaraStorePDirect(direct_p_l1,
                               buf_2d.ReinterpretCast<bfloat16_t>(),
                               o_io_buf,
                               i1,
                               vid);
          } else {
            PairedStoreP(
                work_ub,
                acc_s_half,
                buf_2d,
                workspace_2,
                probability_residual,
                cid,
                vid,
                num_stages,
                i0,
                condval_32,
                cross_interval,
                PairedUseProbabilityResidual(q_start_1, non_default_scale),
                fast_p_cast);
            if (second) {
              auto second_p = fast_p_cast ? o_io_buf : acc_s_half;
              PairedStoreP(
                  score_pair,
                  second_p,
                  buf_2d,
                  workspace_2,
                  probability_residual,
                  cid,
                  vid,
                  num_stages,
                  i1,
                  condval_32,
                  cross_interval,
                  PairedUseProbabilityResidual(q_start_1, non_default_scale),
                  fast_p_cast);
            }
          }
          if (second) {
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(sumexp_is[pair * 64],
                                       sumexp_is[pair * 64],
                                       r_factors[pair * 64],
                                       AscendC::MASK_PLACEHOLDER,
                                       1,
                                       AscendC::BinaryRepeatParams());
          }
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Sub<float, false>(r_factors[pair * 64],
                                     neg_sm[cur * 64],
                                     neg_sm[prv * 64],
                                     AscendC::MASK_PLACEHOLDER,
                                     1,
                                     AscendC::BinaryRepeatParams());
          AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        }
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(1);
        // The fast softmax uses o_io_buf as the second P tile's MTE3
        // source. Finish that DMA before MTE2 reuses o_io_buf for O.
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        int32_t condval_41;
        if (_remaining_1 < num_stages) {
          condval_41 = _remaining_1;
        } else {
          condval_41 = num_stages;
        }
        for (int32_t i_3 = 0; i_3 < (condval_41 + 1) / 2; ++i_3) {
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::SetMaskNorm();
          AscendC::SetVectorMask<uint8_t>((uint64_t)0, 0xffffffffffffffffULL);
          AscendC::Exp<float, false>(r_factors[(i_3 * 64)],
                                     r_factors[(i_3 * 64)],
                                     AscendC::MASK_PLACEHOLDER,
                                     1,
                                     AscendC::UnaryRepeatParams());
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Mul<float, false>(sumexp[0],
                                     sumexp[0],
                                     r_factors[(i_3 * 64)],
                                     AscendC::MASK_PLACEHOLDER,
                                     1,
                                     AscendC::BinaryRepeatParams());
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Add<float, false>(sumexp[0],
                                     sumexp[0],
                                     sumexp_is[(i_3 * 64)],
                                     AscendC::MASK_PLACEHOLDER,
                                     1,
                                     AscendC::BinaryRepeatParams());
          AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
          if (i_3 % cross_interval == 0) AscendC::CrossCoreWaitFlag(4);
          if (non_default_scale) {
            {
              if constexpr (HEAD_DIM != 128)
                AscendC::DataCopy(
                    o_work_buf,
                    workspace_s_fp32[(cid * num_stages + i_3) * 16384 +
                                     vid * (64 * HEAD_DIM)],
                    64 * HEAD_DIM);
            }
          } else {
            {
              if constexpr (HEAD_DIM != 128)
                AscendC::DataCopy(o_io_buf,
                                  workspace_3_bf16[(cid * num_stages + i_3) *
                                                       output_tile_elements +
                                                   vid * (64 * HEAD_DIM)],
                                  64 * HEAD_DIM);
            }
          }
          AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
          AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
          if (!non_default_scale) {
            tl::ascend::copy_ub_to_ub<float, bfloat16_t, 64 * HEAD_DIM>(
                o_work_buf,
                o_io_buf,
                64,
                HEAD_DIM,
                HEAD_DIM,
                64,
                HEAD_DIM,
                HEAD_DIM);
          }
          AscendC::PipeBarrier<PIPE_V>();
          PairedRescaleAddVf<HEAD_DIM>(
              (__ubuf__ float*)acc_o.GetPhyAddr(),
              (__ubuf__ float*)o_work_buf.GetPhyAddr(),
              (__ubuf__ float*)r_factors[i_3 * 64].GetPhyAddr());
          AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        }
        if constexpr (HEAD_DIM == 128) {
          AscendC::CrossCoreSetFlag<0x2, PIPE_V>(5);
        } else {
          AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(5);
        }
      }
      for (int32_t sub = 0; sub < 2; ++sub) {
        constexpr int32_t SUB_ELEMENTS = 32 * HEAD_DIM;
        const int32_t ub_offset = sub * SUB_ELEMENTS;
        const int32_t row_offset = vid * 64 + sub * 32;
        const int32_t remaining = q_end_1 - q_start_1 - row_offset;
        const int32_t valid_rows = remaining <= 0   ? 0
                                   : remaining < 32 ? remaining
                                                    : 32;
        AscendC::PipeBarrier<PIPE_V>();
        PairedNormalizeVf<HEAD_DIM>(
            (__ubuf__ float*)acc_o[ub_offset].GetPhyAddr(),
            (__ubuf__ float*)sumexp[sub * 32].GetPhyAddr());
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::PipeBarrier<PIPE_V>();
        tl::ascend::copy_ub_to_ub<bfloat16_t, float, SUB_ELEMENTS>(
            o_acc_half[ub_offset],
            acc_o[ub_offset],
            32,
            HEAD_DIM,
            HEAD_DIM,
            32,
            HEAD_DIM,
            HEAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        const int32_t head = task_id % 8;
        const int64_t out_offset =
            ((int64_t)(q_packed_start_1 + row_offset) * 8 + head) * HEAD_DIM;
        tl::ascend::copy_ub_to_gm<bfloat16_t, HEAD_DIM, 32>(
            Output[out_offset],
            o_acc_half[ub_offset],
            8 * HEAD_DIM,
            valid_rows,
            HEAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
      }
    }
    // Drain the two seeded free tokens; each direct tile returns its token.
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(6);
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(7);
    // Match the AIC's final P-consumed token before leaving the mixed block.
    AscendC::CrossCoreWaitFlag(3);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
  }
}

#endif
