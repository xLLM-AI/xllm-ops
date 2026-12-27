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

#ifndef SARA_STREAM_HELPERS_H
#define SARA_STREAM_HELPERS_H

#include "paired_mixed_kernel.h"

template <bool NARROW_CURRENT,
          typename CurrentType = bfloat16_t,
          typename AccType = float>
CATLASS_DEVICE_SIMD_VF void SaraFinalize128(__ubuf__ AccType* acc,
                                            __ubuf__ float* currentFloat,
                                            __ubuf__ CurrentType* currentNarrow,
                                            __ubuf__ float* factors,
                                            __ubuf__ float* sums,
                                            __ubuf__ bfloat16_t* output) {
  using namespace AscendC::MicroAPI;
  constexpr static CastTrait up0 = {RegLayout::ZERO,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  constexpr static CastTrait up1 = {RegLayout::ONE,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  constexpr static CastTrait zero = {RegLayout::ZERO,
                                     SatMode::SAT,
                                     MaskMergeMode::ZEROING,
                                     AscendC::RoundMode::CAST_RINT};
  constexpr static CastTrait one = {RegLayout::ONE,
                                    SatMode::SAT,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::CAST_RINT};
  auto full = CreateMask<float, MaskPattern::ALL>();
  auto full16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
  RegTensor<float> a0, a1, b0, b1, f, d, oneFloat;
  RegTensor<bfloat16_t> packed, lo, hi;
  RegTensor<CurrentType> currentPacked;
  RegTensor<half> accPacked;
  Duplicate(oneFloat, 1.0f, full);
  LoadAlign(d, sums);
  Maxs(d, d, 1.0f, full);
  Div(d, oneFloat, d, full);
  StoreAlign(sums, d, full);
  LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
  for (uint16_t r = 0; r < 64; r += 2) {
    {
      const uint16_t row = r;
      LoadAlign<float, LoadDist::DIST_BRC_B32>(f, factors + row);
      LoadAlign<float, LoadDist::DIST_BRC_B32>(d, sums + row);

      if constexpr (AscendC::IsSameType<AccType, half>::value) {
        LoadAlign(accPacked, acc + row * 128);
        Cast<float, half, up0>(a0, accPacked, full16);
        Cast<float, half, up1>(a1, accPacked, full16);
      } else {
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(a0, a1, acc + row * 128);
      }
      if constexpr (NARROW_CURRENT) {
        LoadAlign(currentPacked, currentNarrow + row * 128);
        Cast<float, CurrentType, up0>(b0, currentPacked, full16);
        Cast<float, CurrentType, up1>(b1, currentPacked, full16);
      } else
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(
            b0, b1, currentFloat + row * 128);
      FusedMulDstAdd(a0, f, b0, full);
      FusedMulDstAdd(a1, f, b1, full);

      Mul(a0, a0, d, full);
      Mul(a1, a1, d, full);
      Cast<bfloat16_t, float, zero>(lo, a0, full);
      Cast<bfloat16_t, float, one>(hi, a1, full);
      Or((RegTensor<uint16_t>&)packed,
         (RegTensor<uint16_t>&)lo,
         (RegTensor<uint16_t>&)hi,
         full16);
      StoreAlign(output + row * 128, packed, full16);
    }
    {
      const uint16_t row = r + 1;
      LoadAlign<float, LoadDist::DIST_BRC_B32>(f, factors + row);
      LoadAlign<float, LoadDist::DIST_BRC_B32>(d, sums + row);

      if constexpr (AscendC::IsSameType<AccType, half>::value) {
        LoadAlign(accPacked, acc + row * 128);
        Cast<float, half, up0>(a0, accPacked, full16);
        Cast<float, half, up1>(a1, accPacked, full16);
      } else {
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(a0, a1, acc + row * 128);
      }
      if constexpr (NARROW_CURRENT) {
        LoadAlign(currentPacked, currentNarrow + row * 128);
        Cast<float, CurrentType, up0>(b0, currentPacked, full16);
        Cast<float, CurrentType, up1>(b1, currentPacked, full16);
      } else
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(
            b0, b1, currentFloat + row * 128);
      FusedMulDstAdd(a0, f, b0, full);
      FusedMulDstAdd(a1, f, b1, full);

      Mul(a0, a0, d, full);
      Mul(a1, a1, d, full);
      Cast<bfloat16_t, float, zero>(lo, a0, full);
      Cast<bfloat16_t, float, one>(hi, a1, full);
      Or((RegTensor<uint16_t>&)packed,
         (RegTensor<uint16_t>&)lo,
         (RegTensor<uint16_t>&)hi,
         full16);
      StoreAlign(output + row * 128, packed, full16);
    }
  }
}

// P is copied before this update: row state and P occupy disjoint UB regions.
// Each lane owns one query row. Avoid broadcasting one row's alpha
// through 64 lanes and repeating the exponential separately for every row.
CATLASS_DEVICE_SIMD_VF void SaraUpdateRows(__ubuf__ float* mx,
                                           __ubuf__ float* sums,
                                           __ubuf__ float* factors,
                                           __ubuf__ float* nextMax) {
  using namespace AscendC::MicroAPI;
  auto full = CreateMask<float, MaskPattern::ALL>();
  RegTensor<float> oldm, newm, af, oldsum, step;
  LoadAlign(oldm, mx);
  LoadAlign(newm, nextMax);
  LoadAlign(oldsum, sums);
  LoadAlign(step, factors);
  FusedExpSub(af, oldm, newm, full);
  FusedMulDstAdd(oldsum, af, step, full);
  StoreAlign(mx, newm, full);
  StoreAlign(sums, oldsum, full);
  StoreAlign(factors, af, full);
}

CATLASS_DEVICE_SIMD_VF void SaraParseRows(__ubuf__ int* offsets,
                                          __ubuf__ int* rules,
                                          __ubuf__ int* rr,
                                          __ubuf__ int* st,
                                          __ubuf__ int* en,
                                          int first,
                                          int n,
                                          int steps) {
  using namespace AscendC::MicroAPI;
  auto full = CreateMask<int, MaskPattern::ALL>();
  RegTensor<int> lo, hi, mid, idx, bound, pos, next, rv, sv, ev;
  MaskReg cmp;
  Duplicate(lo, 0, full);
  Duplicate(hi, n - 1, full);
  Arange(pos, first);
  for (uint16_t i = 0; i < steps; ++i) {
    Add(mid, lo, hi, full);
    ShiftRights(mid, mid, (int16_t)1, full);
    Adds(idx, mid, 1, full);
    DataCopyGather(bound, offsets, (RegTensor<uint32_t>&)idx, full);
    Compare<int, AscendC::CMPMODE::LE>(cmp, bound, pos, full);
    Min(next, idx, hi, full);
    Select(lo, next, lo, cmp);
    Select(hi, hi, mid, cmp);
  }
  DataCopyGather(sv, offsets, (RegTensor<uint32_t>&)lo, full);
  Adds(idx, lo, 1, full);
  DataCopyGather(ev, offsets, (RegTensor<uint32_t>&)idx, full);
  DataCopyGather(rv, rules, (RegTensor<uint32_t>&)lo, full);
  StoreAlign(rr, rv, full);
  StoreAlign(st, sv, full);
  StoreAlign(en, ev, full);
}

CATLASS_DEVICE_SIMD_VF void SaraStreamRescale(
    __ubuf__ float* __restrict__ acc,
    __ubuf__ float* __restrict__ current,
    __ubuf__ float* __restrict__ factors) {
  using namespace AscendC::MicroAPI;
  auto full = CreateMask<float, MaskPattern::ALL>();
  RegTensor<float> f, a0, a1, b0, b1;
  for (uint16_t r = 0; r < 64; ++r) {
    LoadAlign<float, LoadDist::DIST_BRC_B32>(f, factors + r);
    LoadAlign(a0, acc + r * 128);
    LoadAlign(a1, acc + r * 128 + 64);
    LoadAlign(b0, current + r * 128);
    LoadAlign(b1, current + r * 128 + 64);
    FusedMulDstAdd(a0, f, b0, full);
    FusedMulDstAdd(a1, f, b1, full);
    StoreAlign(acc + r * 128, a0, full);
    StoreAlign(acc + r * 128 + 64, a1, full);
  }
}

__aicore__ inline void SaraStreamBothSetMte1(int id) {
  AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(id);
  AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(id + 16);
}

__aicore__ inline void SaraStreamBothWaitMte1(int id) {
  AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(id);
  AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(id + 16);
}

__aicore__ inline void SaraStreamBothSetFix(int id) {
  AscendC::CrossCoreSetFlag<4, PIPE_FIX>(id);
  AscendC::CrossCoreSetFlag<4, PIPE_FIX>(id + 16);
}

__aicore__ inline void SaraStreamBothWaitFix(int id) {
  AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(id);
  AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(id + 16);
}

template <typename CurrentType, typename AccType = float>
CATLASS_DEVICE_SIMD_VF void SaraNarrowRescale(__ubuf__ AccType* acc,
                                              __ubuf__ CurrentType* current,
                                              __ubuf__ float* factors) {
  using namespace AscendC::MicroAPI;
  constexpr static CastTrait up0 = {RegLayout::ZERO,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  constexpr static CastTrait up1 = {RegLayout::ONE,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  auto full = CreateMask<float, MaskPattern::ALL>();
  auto full16 = CreateMask<CurrentType, MaskPattern::ALL>();
  RegTensor<CurrentType> b;
  RegTensor<half> ap, al, ah, packed;
  constexpr static CastTrait down0 = {RegLayout::ZERO,
                                      SatMode::SAT,
                                      MaskMergeMode::ZEROING,
                                      AscendC::RoundMode::CAST_RINT};
  constexpr static CastTrait down1 = {RegLayout::ONE,
                                      SatMode::SAT,
                                      MaskMergeMode::ZEROING,
                                      AscendC::RoundMode::CAST_RINT};
  RegTensor<float> a0, a1, b0, b1, lo, hi, f;
  for (uint16_t row = 0; row < 64; ++row) {
    LoadAlign<float, LoadDist::DIST_BRC_B32>(f, factors + row);
    LoadAlign(b, current + row * 128);
    Cast<float, CurrentType, up0>(b0, b, full16);
    Cast<float, CurrentType, up1>(b1, b, full16);
    if constexpr (AscendC::IsSameType<AccType, half>::value) {
      LoadAlign(ap, acc + row * 128);
      Cast<float, half, up0>(a0, ap, full16);
      Cast<float, half, up1>(a1, ap, full16);
    } else {
      LoadAlign<float, LoadDist::DIST_DINTLV_B32>(a0, a1, acc + row * 128);
    }
    FusedMulDstAdd(a0, f, b0, full);
    FusedMulDstAdd(a1, f, b1, full);
    if constexpr (AscendC::IsSameType<AccType, half>::value) {
      Cast<half, float, down0>(al, a0, full);
      Cast<half, float, down1>(ah, a1, full);
      Or((RegTensor<uint16_t>&)packed,
         (RegTensor<uint16_t>&)al,
         (RegTensor<uint16_t>&)ah,
         full16);
      StoreAlign(acc + row * 128, packed, full16);
    } else {
      Interleave(lo, hi, a0, a1);
      StoreAlign(acc + row * 128, lo, full);
      StoreAlign(acc + row * 128 + 64, hi, full);
    }
  }
}

// Two 256-row operand slots share L1; each half owns its ready/free event.
// Each physical operand slot holds 256 rows. The two slots share 128 KiB
// of L1 and use their half index as a ready/free event ID.
__aicore__ inline void SaraLoadKVHalf(
    const AscendC::LocalTensor<bfloat16_t>& dst,
    const AscendC::GlobalTensor<bfloat16_t>& live,
    const AscendC::GlobalTensor<bfloat16_t>& cache,
    const AscendC::GlobalTensor<int>& bt,
    int request,
    int maxBlocks,
    int prefix,
    int packed,
    int qstart,
    int heads,
    int head,
    int kend,
    int smallTiles,
    int gap0,
    int gap,
    int stage,
    int pages,
    int half) {
  using namespace AscendC;
  const int i0 = stage * pages + half * 2, i1 = i0 + 1;
  const int k0 = i0 >= gap0 && gap > 0 ? i0 + gap : i0,
            k1 = i1 >= gap0 && gap > 0 ? i1 + gap : i1;
  const int ks0 = k0 * 128, ks1 = k1 * 128;
  const int n0 = i0 < smallTiles ? (kend - ks0 < 128 ? kend - ks0 : 128) : 0;
  const int n1 = i1 < smallTiles ? (kend - ks1 < 128 ? kend - ks1 : 128) : 0;
  if (n0 <= 0 && n1 <= 0) return;
  if ((n0 > 0 && n0 != 128) || (n1 > 0 && n1 != 128)) {
    InitConstValue(dst, {1, 2048, 0, 0});
    PipeBarrier<PIPE_MTE2>();
  }
  const bool c0 = ks0 < prefix, c1 = ks1 < prefix;
  const int page0 =
      c0 && n0 > 0 ? bt.GetValue((int64_t)request * maxBlocks + k0) : 0;
  const int page1 =
      c1 && n1 > 0 ? bt.GetValue((int64_t)request * maxBlocks + k1) : 0;
  const bool continuous = n0 == 128 && n1 > 0 && k1 == k0 + 1 && c0 == c1 &&
                          (!c0 || page1 == page0 + 1);
  if (continuous) {
    if (c0)
      tl::ascend::copy_gm_to_l1<bfloat16_t, 256, 128>(
          dst,
          cache[((int64_t)page0 * 128 * heads + head) * 128],
          heads * 128,
          128 + n1,
          128,
          false);
    else
      tl::ascend::copy_gm_to_l1<bfloat16_t, 256, 128>(
          dst,
          live[((int64_t)(packed + ks0 - qstart) * heads + head) * 128],
          heads * 128,
          128 + n1,
          128,
          false);
  } else {
    if (n0 > 0) {
      if (c0)
        tl::ascend::copy_gm_to_l1<bfloat16_t, 256, 128>(
            dst,
            cache[((int64_t)page0 * 128 * heads + head) * 128],
            heads * 128,
            n0,
            128,
            false);
      else
        tl::ascend::copy_gm_to_l1<bfloat16_t, 256, 128>(
            dst,
            live[((int64_t)(packed + ks0 - qstart) * heads + head) * 128],
            heads * 128,
            n0,
            128,
            false);
    }
    if (n1 > 0) {
      if (c1)
        tl::ascend::copy_gm_to_l1<bfloat16_t, 256, 128>(
            dst[2048],
            cache[((int64_t)page1 * 128 * heads + head) * 128],
            heads * 128,
            n1,
            128,
            false);
      else
        tl::ascend::copy_gm_to_l1<bfloat16_t, 256, 128>(
            dst[2048],
            live[((int64_t)(packed + ks1 - qstart) * heads + head) * 128],
            heads * 128,
            n1,
            128,
            false);
    }
  }
}

// Finish a uniform rule-2 tile with its single private key per row.
// Prefix attention stays on Cube; the private diagonal never forms a square
// tile.
CATLASS_DEVICE_SIMD_VF void SaraFinishPrivateDiagonal(
    __ubuf__ float* acc,
    __ubuf__ half* current,
    __ubuf__ float* factors,
    __ubuf__ float* sums,
    __ubuf__ float* maxima,
    __ubuf__ bfloat16_t* q,
    __ubuf__ bfloat16_t* k,
    __ubuf__ bfloat16_t* v,
    __ubuf__ bfloat16_t* output,
    float scale,
    int rows) {
  using namespace AscendC::MicroAPI;
  constexpr static CastTrait up0 = {RegLayout::ZERO,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  constexpr static CastTrait up1 = {RegLayout::ONE,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  constexpr static CastTrait down0 = {RegLayout::ZERO,
                                      SatMode::SAT,
                                      MaskMergeMode::ZEROING,
                                      AscendC::RoundMode::CAST_RINT};
  constexpr static CastTrait down1 = {RegLayout::ONE,
                                      SatMode::SAT,
                                      MaskMergeMode::ZEROING,
                                      AscendC::RoundMode::CAST_RINT};
  auto full = CreateMask<float, MaskPattern::ALL>();
  auto full16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
  RegTensor<bfloat16_t> qb, kb, vb, lo, hi, packed;
  RegTensor<half> partial;
  RegTensor<float> q0, q1, k0, k1, a0, a1, b0, b1, v0, v1, diag, m, mnew, alpha,
      selfp, sum, f, denom, one;
  Duplicate(one, 1.0f, full);
  for (uint16_t row = 0; row < rows; ++row) {
    LoadAlign(qb, q + row * 128);
    LoadAlign(kb, k + row * 128);
    Cast<float, bfloat16_t, up0>(q0, qb, full16);
    Cast<float, bfloat16_t, up1>(q1, qb, full16);
    Cast<float, bfloat16_t, up0>(k0, kb, full16);
    Cast<float, bfloat16_t, up1>(k1, kb, full16);
    Mul(q0, q0, k0, full);
    Mul(q1, q1, k1, full);
    Add(diag, q0, q1, full);
    ReduceSum(diag, diag, full);
    Duplicate<float, HighLowPart::LOWEST>(diag, diag, full);
    Muls(diag, diag, scale, full);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(m, maxima + row);
    Max(mnew, m, diag, full);
    FusedExpSub(alpha, m, mnew, full);
    FusedExpSub(selfp, diag, mnew, full);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(sum, sums + row);
    Mul(denom, sum, alpha, full);
    Add(denom, denom, selfp, full);
    Div(denom, one, denom, full);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(f, factors + row);
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(a0, a1, acc + row * 128);
    LoadAlign(partial, current + row * 128);
    Cast<float, half, up0>(b0, partial, full16);
    Cast<float, half, up1>(b1, partial, full16);
    FusedMulDstAdd(a0, f, b0, full);
    FusedMulDstAdd(a1, f, b1, full);
    LoadAlign(vb, v + row * 128);
    Cast<float, bfloat16_t, up0>(v0, vb, full16);
    Cast<float, bfloat16_t, up1>(v1, vb, full16);
    Mul(a0, a0, alpha, full);
    Mul(a1, a1, alpha, full);
    Mul(v0, v0, selfp, full);
    Mul(v1, v1, selfp, full);
    Add(a0, a0, v0, full);
    Add(a1, a1, v1, full);
    Mul(a0, a0, denom, full);
    Mul(a1, a1, denom, full);
    Cast<bfloat16_t, float, down0>(lo, a0, full);
    Cast<bfloat16_t, float, down1>(hi, a1, full);
    Or((RegTensor<uint16_t>&)packed,
       (RegTensor<uint16_t>&)lo,
       (RegTensor<uint16_t>&)hi,
       full16);
    StoreAlign(output + row * 128, packed, full16);
  }
}
CATLASS_DEVICE_SIMD_VF void SaraFinishPrivatePacked(__ubuf__ float* acc,
                                                    __ubuf__ half* current,
                                                    __ubuf__ float* factors,
                                                    __ubuf__ float* sums,
                                                    __ubuf__ float* maxima,
                                                    __ubuf__ bfloat16_t* q,
                                                    __ubuf__ bfloat16_t* k,
                                                    __ubuf__ bfloat16_t* v,
                                                    __ubuf__ bfloat16_t* output,
                                                    float scale,
                                                    int rows,
                                                    __ubuf__ float* scratch) {
  using namespace AscendC::MicroAPI;
  constexpr static CastTrait up0 = {RegLayout::ZERO,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  constexpr static CastTrait up1 = {RegLayout::ONE,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  constexpr static CastTrait down0 = {RegLayout::ZERO,
                                      SatMode::SAT,
                                      MaskMergeMode::ZEROING,
                                      AscendC::RoundMode::CAST_RINT};
  constexpr static CastTrait down1 = {RegLayout::ONE,
                                      SatMode::SAT,
                                      MaskMergeMode::ZEROING,
                                      AscendC::RoundMode::CAST_RINT};
  auto full = CreateMask<float, MaskPattern::ALL>();
  auto full16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
  RegTensor<bfloat16_t> qb, kb, vb, lo, hi, packed;
  RegTensor<half> partial;
  RegTensor<float> q0, q1, k0, k1, a0, a1, b0, b1, v0, v1, diag, m, mnew, alpha,
      selfp, sum, f, denom, one;
  Duplicate(one, 1.0f, full);
  Duplicate(diag, 0.0f, full);
  StoreAlign(scratch, diag, full);
  UnalignReg diagPack;
  auto diagOut = scratch;
  for (uint16_t row = 0; row < rows; ++row) {
    LoadAlign(qb, q + row * 128);
    LoadAlign(kb, k + row * 128);
    Cast<float, bfloat16_t, up0>(q0, qb, full16);
    Cast<float, bfloat16_t, up1>(q1, qb, full16);
    Cast<float, bfloat16_t, up0>(k0, kb, full16);
    Cast<float, bfloat16_t, up1>(k1, kb, full16);
    Mul(q0, q0, k0, full);
    Mul(q1, q1, k1, full);
    Add(diag, q0, q1, full);
    ReduceSum(diag, diag, full);
    Duplicate<float, HighLowPart::LOWEST>(diag, diag, full);
    Muls(diag, diag, scale, full);
    StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(
        diagOut, diag, diagPack, 1);
  }
  StoreUnAlignPost(diagOut, diagPack, 0);
  LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
  LoadAlign(diag, scratch);
  LoadAlign(m, maxima);
  LoadAlign(sum, sums);
  Max(mnew, m, diag, full);
  FusedExpSub(alpha, m, mnew, full);
  FusedExpSub(selfp, diag, mnew, full);
  Mul(denom, sum, alpha, full);
  Add(denom, denom, selfp, full);
  Div(denom, one, denom, full);
  StoreAlign(scratch, alpha, full);
  StoreAlign(scratch + 64, selfp, full);
  StoreAlign(scratch + 128, denom, full);
  LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
  for (uint16_t row = 0; row < rows; ++row) {
    LoadAlign<float, LoadDist::DIST_BRC_B32>(alpha, scratch + row);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(selfp, scratch + 64 + row);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(denom, scratch + 128 + row);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(f, factors + row);
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(a0, a1, acc + row * 128);
    LoadAlign(partial, current + row * 128);
    Cast<float, half, up0>(b0, partial, full16);
    Cast<float, half, up1>(b1, partial, full16);
    FusedMulDstAdd(a0, f, b0, full);
    FusedMulDstAdd(a1, f, b1, full);
    LoadAlign(vb, v + row * 128);
    Cast<float, bfloat16_t, up0>(v0, vb, full16);
    Cast<float, bfloat16_t, up1>(v1, vb, full16);
    Mul(a0, a0, alpha, full);
    Mul(a1, a1, alpha, full);
    Mul(v0, v0, selfp, full);
    Mul(v1, v1, selfp, full);
    Add(a0, a0, v0, full);
    Add(a1, a1, v1, full);
    Mul(a0, a0, denom, full);
    Mul(a1, a1, denom, full);
    Cast<bfloat16_t, float, down0>(lo, a0, full);
    Cast<bfloat16_t, float, down1>(hi, a1, full);
    Or((RegTensor<uint16_t>&)packed,
       (RegTensor<uint16_t>&)lo,
       (RegTensor<uint16_t>&)hi,
       full16);
    StoreAlign(output + row * 128, packed, full16);
  }
}

template <typename T, int ELEMENTS, typename AccType = float>
CATLASS_DEVICE_SIMD_VF void SaraFirstPv(__ubuf__ AccType* acc,
                                        __ubuf__ T* current) {
  using namespace AscendC::MicroAPI;
  auto full = CreateMask<float, MaskPattern::ALL>();
  auto full16 = CreateMask<T, MaskPattern::ALL>();
  constexpr static CastTrait up0 = {RegLayout::ZERO,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  constexpr static CastTrait up1 = {RegLayout::ONE,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  RegTensor<T> packed;
  RegTensor<float> lo, hi, a, b;
  if constexpr (AscendC::IsSameType<AccType, half>::value) {
    for (uint16_t i = 0; i < ELEMENTS; i += 128) {
      LoadAlign(packed, current + i);
      StoreAlign(acc + i, packed, full16);
    }
  } else if constexpr (AscendC::IsSameType<T, float>::value) {
    for (uint16_t i = 0; i < ELEMENTS; i += 64) {
      LoadAlign(a, current + i);
      StoreAlign(acc + i, a, full);
    }
  } else {
    for (uint16_t i = 0; i < ELEMENTS; i += 128) {
      LoadAlign(packed, current + i);
      Cast<float, T, up0>(lo, packed, full16);
      Cast<float, T, up1>(hi, packed, full16);
      Interleave(a, b, lo, hi);
      StoreAlign(acc + i, a, full);
      StoreAlign(acc + i + 64, b, full);
    }
  }
}

template <int D>
CATLASS_DEVICE_SIMD_VF void SaraSmallNormalizeCached(__ubuf__ float* acc,
                                                     __ubuf__ float* sums) {
  using namespace AscendC::MicroAPI;
  auto full = CreateMask<float, MaskPattern::ALL>();
  uint32_t count = D < 64 ? D : 64;
  auto mask = UpdateMask<float>(count);
  RegTensor<float> denom, one, value;
  Duplicate(one, 1.0f, full);
  LoadAlign(denom, sums);
  Maxs(denom, denom, 1.0f, full);
  Div(denom, one, denom, full);
  StoreAlign(sums, denom, full);
  LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
  for (uint16_t row = 0; row < 64; ++row) {
    LoadAlign<float, LoadDist::DIST_BRC_B32>(denom, sums + row);
    for (uint16_t col = 0; col < D; col += 64) {
      LoadAlign(value, acc + row * D + col);
      Mul(value, value, denom, mask);
      StoreAlign(acc + row * D + col, value, mask);
    }
  }
}

#endif  // SARA_STREAM_HELPERS_H
