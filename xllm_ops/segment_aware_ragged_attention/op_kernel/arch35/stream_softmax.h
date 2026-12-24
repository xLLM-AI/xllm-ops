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

#ifndef SARA_STREAM_SOFTMAX_H
#define SARA_STREAM_SOFTMAX_H

#include "stream_helpers.h"
#include "tail_softmax.h"

template <bool MASK0, bool MASK1, bool GUARD_DIAGONAL = true, int PITCH = 64>
CATLASS_DEVICE_SIMD_VF void SaraStreamSoftmax(
    __ubuf__ float* __restrict__ score,
    __ubuf__ float* __restrict__ now,
    __ubuf__ float* __restrict__ mx,
    __ubuf__ float* __restrict__ sum,
    __ubuf__ float* __restrict__ alpha,
    __ubuf__ bfloat16_t* __restrict__ ph,
    __ubuf__ bfloat16_t* __restrict__ pl,
    bool accurate,
    float scale,
    __ubuf__ int* rules,
    __ubuf__ int* starts,
    __ubuf__ int* ends,
    bool uniform,
    int rule,
    int start,
    int end,
    int first,
    int ks0,
    int kn0,
    int ks1,
    int kn1) {
  using namespace AscendC::MicroAPI;
  constexpr static CastTrait zero = {RegLayout::ZERO,
                                     SatMode::SAT,
                                     MaskMergeMode::ZEROING,
                                     AscendC::RoundMode::CAST_RINT};
  constexpr static CastTrait one = {RegLayout::ONE,
                                    SatMode::SAT,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::CAST_RINT};
  constexpr static CastTrait up0 = {RegLayout::ZERO,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  constexpr static CastTrait up1 = {RegLayout::ONE,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  RegTensor<float> oldm, newm, p0, p1, p2, p3, s0, s1, s2, s3, rs, rs2, h0, h1;
  RegTensor<bfloat16_t> b0, b1, b;
  auto full = CreateMask<float, MaskPattern::ALL>();
  auto full16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
  RegTensor<int> idx0, idx1, idx2, idx3, rv, upper, endv, qv;
  RegTensor<float> neg;
  MaskReg is0, is1, is2, keep, diag, tail;
  if constexpr (MASK0 || MASK1) {
    Arange(idx0, 0);
    Muls(idx0, idx0, 2, full);
    Adds(idx2, idx0, ks1, full);
    Adds(idx3, idx2, 1, full);
    Adds(idx0, idx0, ks0, full);
    Adds(idx1, idx0, 1, full);
    Duplicate(neg, -CUDART_INF_F, full);
  }
  UnalignReg mpack, apack;
  auto mxout = now;
  auto alphaout = alpha;
  for (uint16_t r = 0; r < 64; r += 2) {
    {
      const uint16_t row = r;
      LoadAlign<float, LoadDist::DIST_BRC_B32>(oldm, mx + row);
      LoadAlign<float, LoadDist::DIST_DINTLV_B32>(s0, s1, score + row * 256);
      LoadAlign<float, LoadDist::DIST_DINTLV_B32>(
          s2, s3, score + row * 256 + 128);
      Muls(s2, s2, scale, full);
      Muls(s3, s3, scale, full);
      Muls(s0, s0, scale, full);
      Muls(s1, s1, scale, full);
      if constexpr (MASK0 || MASK1) {
        Duplicate(qv, first + (int)row + 1, full);
        if (uniform) {
          Duplicate(rv, rule, full);
          Duplicate(upper,
                    rule == 0   ? first + (int)row + 1
                    : rule == 1 ? end
                                : start,
                    full);
        } else {
          LoadAlign<int, LoadDist::DIST_BRC_B32>(rv, rules + row);
          LoadAlign<int, LoadDist::DIST_BRC_B32>(upper, starts + row);
          LoadAlign<int, LoadDist::DIST_BRC_B32>(endv, ends + row);
          CompareScalar<int, AscendC::CMPMODE::EQ>(is0, rv, 0, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(is1, rv, 1, full);
          Select(upper, endv, upper, is1);
          Select(upper, qv, upper, is0);
        }
        CompareScalar<int, AscendC::CMPMODE::EQ>(is2, rv, 2, full);
      }
      if constexpr (MASK0) {
        Compare<int, AscendC::CMPMODE::LT>(keep, idx0, upper, full);
        if (!GUARD_DIAGONAL || (ks0 < first + 64 && ks0 + kn0 > first)) {
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, idx0, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
        }
        CompareScalar<int, AscendC::CMPMODE::LT>(tail, idx0, ks0 + kn0, full);
        MaskAnd(keep, keep, tail, full);
        Select(s0, s0, neg, keep);
      }
      if constexpr (MASK0) {
        Compare<int, AscendC::CMPMODE::LT>(keep, idx1, upper, full);
        CompareScalar<int, AscendC::CMPMODE::EQ>(
            diag, idx1, first + (int)row, full);
        MaskAnd(diag, diag, is2, full);
        MaskOr(keep, keep, diag, full);
        CompareScalar<int, AscendC::CMPMODE::LT>(tail, idx1, ks0 + kn0, full);
        MaskAnd(keep, keep, tail, full);
        Select(s1, s1, neg, keep);
      }
      if constexpr (MASK1) {
        Compare<int, AscendC::CMPMODE::LT>(keep, idx2, upper, full);
        if (!GUARD_DIAGONAL || (ks1 < first + 64 && ks1 + kn1 > first)) {
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, idx2, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
        }
        CompareScalar<int, AscendC::CMPMODE::LT>(tail, idx2, ks1 + kn1, full);
        MaskAnd(keep, keep, tail, full);
        Select(s2, s2, neg, keep);
      }
      if constexpr (MASK1) {
        Compare<int, AscendC::CMPMODE::LT>(keep, idx3, upper, full);
        CompareScalar<int, AscendC::CMPMODE::EQ>(
            diag, idx3, first + (int)row, full);
        MaskAnd(diag, diag, is2, full);
        MaskOr(keep, keep, diag, full);
        CompareScalar<int, AscendC::CMPMODE::LT>(tail, idx3, ks1 + kn1, full);
        MaskAnd(keep, keep, tail, full);
        Select(s3, s3, neg, keep);
      }
      Max(rs, s0, s1, full);
      Max(rs2, s2, s3, full);
      Max(rs, rs, rs2, full);
      ReduceMax(rs, rs, full);
      Duplicate<float, HighLowPart::LOWEST>(newm, rs, full);
      Max(newm, newm, oldm, full);
      FusedExpSub(p0, s0, newm, full);
      FusedExpSub(p1, s1, newm, full);
      FusedExpSub(p2, s2, newm, full);
      FusedExpSub(p3, s3, newm, full);
      Add(rs, p0, p1, full);
      Add(rs2, p2, p3, full);
      Add(rs, rs, rs2, full);
      ReduceSum(rs, rs, full);

      Cast<bfloat16_t, float, zero>(b0, p0, full);
      Cast<bfloat16_t, float, one>(b1, p1, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16, b, PITCH, full16);
      if (accurate) {
        Cast<float, bfloat16_t, up0>(h0, b, full16);
        Cast<float, bfloat16_t, up1>(h1, b, full16);
        Sub(h0, p0, h0, full);
        Sub(h1, p1, h1, full);
        Cast<bfloat16_t, float, zero>(b0, h0, full);
        Cast<bfloat16_t, float, one>(b1, h1, full);
        Or((RegTensor<uint16_t>&)b,
           (RegTensor<uint16_t>&)b0,
           (RegTensor<uint16_t>&)b1,
           full16);
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
            pl + row * 16, b, PITCH, full16);
      }
      Cast<bfloat16_t, float, zero>(b0, p2, full);
      Cast<bfloat16_t, float, one>(b1, p3, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 1 * PITCH * 128, b, PITCH, full16);
      if (accurate) {
        Cast<float, bfloat16_t, up0>(h0, b, full16);
        Cast<float, bfloat16_t, up1>(h1, b, full16);
        Sub(h0, p2, h0, full);
        Sub(h1, p3, h1, full);
        Cast<bfloat16_t, float, zero>(b0, h0, full);
        Cast<bfloat16_t, float, one>(b1, h1, full);
        Or((RegTensor<uint16_t>&)b,
           (RegTensor<uint16_t>&)b0,
           (RegTensor<uint16_t>&)b1,
           full16);
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
            pl + row * 16 + 1 * PITCH * 128, b, PITCH, full16);
      }
      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(mxout, newm, mpack, 1);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(
          alphaout, rs, apack, 1);
    }
    {
      const uint16_t row = r + 1;
      LoadAlign<float, LoadDist::DIST_BRC_B32>(oldm, mx + row);
      LoadAlign<float, LoadDist::DIST_DINTLV_B32>(s0, s1, score + row * 256);
      LoadAlign<float, LoadDist::DIST_DINTLV_B32>(
          s2, s3, score + row * 256 + 128);
      Muls(s2, s2, scale, full);
      Muls(s3, s3, scale, full);
      Muls(s0, s0, scale, full);
      Muls(s1, s1, scale, full);
      if constexpr (MASK0 || MASK1) {
        Duplicate(qv, first + (int)row + 1, full);
        if (uniform) {
          Duplicate(rv, rule, full);
          Duplicate(upper,
                    rule == 0   ? first + (int)row + 1
                    : rule == 1 ? end
                                : start,
                    full);
        } else {
          LoadAlign<int, LoadDist::DIST_BRC_B32>(rv, rules + row);
          LoadAlign<int, LoadDist::DIST_BRC_B32>(upper, starts + row);
          LoadAlign<int, LoadDist::DIST_BRC_B32>(endv, ends + row);
          CompareScalar<int, AscendC::CMPMODE::EQ>(is0, rv, 0, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(is1, rv, 1, full);
          Select(upper, endv, upper, is1);
          Select(upper, qv, upper, is0);
        }
        CompareScalar<int, AscendC::CMPMODE::EQ>(is2, rv, 2, full);
      }
      if constexpr (MASK0) {
        Compare<int, AscendC::CMPMODE::LT>(keep, idx0, upper, full);
        if (!GUARD_DIAGONAL || (ks0 < first + 64 && ks0 + kn0 > first)) {
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, idx0, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
        }
        CompareScalar<int, AscendC::CMPMODE::LT>(tail, idx0, ks0 + kn0, full);
        MaskAnd(keep, keep, tail, full);
        Select(s0, s0, neg, keep);
      }
      if constexpr (MASK0) {
        Compare<int, AscendC::CMPMODE::LT>(keep, idx1, upper, full);
        CompareScalar<int, AscendC::CMPMODE::EQ>(
            diag, idx1, first + (int)row, full);
        MaskAnd(diag, diag, is2, full);
        MaskOr(keep, keep, diag, full);
        CompareScalar<int, AscendC::CMPMODE::LT>(tail, idx1, ks0 + kn0, full);
        MaskAnd(keep, keep, tail, full);
        Select(s1, s1, neg, keep);
      }
      if constexpr (MASK1) {
        Compare<int, AscendC::CMPMODE::LT>(keep, idx2, upper, full);
        if (!GUARD_DIAGONAL || (ks1 < first + 64 && ks1 + kn1 > first)) {
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, idx2, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
        }
        CompareScalar<int, AscendC::CMPMODE::LT>(tail, idx2, ks1 + kn1, full);
        MaskAnd(keep, keep, tail, full);
        Select(s2, s2, neg, keep);
      }
      if constexpr (MASK1) {
        Compare<int, AscendC::CMPMODE::LT>(keep, idx3, upper, full);
        CompareScalar<int, AscendC::CMPMODE::EQ>(
            diag, idx3, first + (int)row, full);
        MaskAnd(diag, diag, is2, full);
        MaskOr(keep, keep, diag, full);
        CompareScalar<int, AscendC::CMPMODE::LT>(tail, idx3, ks1 + kn1, full);
        MaskAnd(keep, keep, tail, full);
        Select(s3, s3, neg, keep);
      }
      Max(rs, s0, s1, full);
      Max(rs2, s2, s3, full);
      Max(rs, rs, rs2, full);
      ReduceMax(rs, rs, full);
      Duplicate<float, HighLowPart::LOWEST>(newm, rs, full);
      Max(newm, newm, oldm, full);
      FusedExpSub(p0, s0, newm, full);
      FusedExpSub(p1, s1, newm, full);
      FusedExpSub(p2, s2, newm, full);
      FusedExpSub(p3, s3, newm, full);
      Add(rs, p0, p1, full);
      Add(rs2, p2, p3, full);
      Add(rs, rs, rs2, full);
      ReduceSum(rs, rs, full);

      Cast<bfloat16_t, float, zero>(b0, p0, full);
      Cast<bfloat16_t, float, one>(b1, p1, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16, b, PITCH, full16);
      if (accurate) {
        Cast<float, bfloat16_t, up0>(h0, b, full16);
        Cast<float, bfloat16_t, up1>(h1, b, full16);
        Sub(h0, p0, h0, full);
        Sub(h1, p1, h1, full);
        Cast<bfloat16_t, float, zero>(b0, h0, full);
        Cast<bfloat16_t, float, one>(b1, h1, full);
        Or((RegTensor<uint16_t>&)b,
           (RegTensor<uint16_t>&)b0,
           (RegTensor<uint16_t>&)b1,
           full16);
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
            pl + row * 16, b, PITCH, full16);
      }
      Cast<bfloat16_t, float, zero>(b0, p2, full);
      Cast<bfloat16_t, float, one>(b1, p3, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 1 * PITCH * 128, b, PITCH, full16);
      if (accurate) {
        Cast<float, bfloat16_t, up0>(h0, b, full16);
        Cast<float, bfloat16_t, up1>(h1, b, full16);
        Sub(h0, p2, h0, full);
        Sub(h1, p3, h1, full);
        Cast<bfloat16_t, float, zero>(b0, h0, full);
        Cast<bfloat16_t, float, one>(b1, h1, full);
        Or((RegTensor<uint16_t>&)b,
           (RegTensor<uint16_t>&)b0,
           (RegTensor<uint16_t>&)b1,
           full16);
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
            pl + row * 16 + 1 * PITCH * 128, b, PITCH, full16);
      }
      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(mxout, newm, mpack, 1);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(
          alphaout, rs, apack, 1);
    }
  }
  StoreUnAlignPost(mxout, mpack, 0);
  StoreUnAlignPost(alphaout, apack, 0);
}

template <bool ANY_MASK,
          int STATIC_MASK = -1,
          bool GUARD_DIAGONAL = true,
          bool SCALED = false,
          int PITCH = 64>
CATLASS_DEVICE_SIMD_VF void SaraWideSoftmaxGeneral(
    __ubuf__ half* __restrict__ score,
    __ubuf__ float* __restrict__ mx,
    __ubuf__ float* __restrict__ sum,
    __ubuf__ float* __restrict__ alpha,
    __ubuf__ bfloat16_t* __restrict__ ph,
    __ubuf__ bfloat16_t* __restrict__ pl,
    bool accurate,
    float scale,
    __ubuf__ int* rules,
    __ubuf__ int* starts,
    __ubuf__ int* ends,
    bool uniform,
    int rule,
    int start,
    int end,
    int first,
    bool full0,
    int ks0,
    int kn0,
    bool full1,
    int ks1,
    int kn1,
    bool full2,
    int ks2,
    int kn2,
    bool full3,
    int ks3,
    int kn3,
    __ubuf__ float* now,
    int rows = 64) {
  using namespace AscendC::MicroAPI;
  constexpr static CastTrait zero = {RegLayout::ZERO,
                                     SatMode::SAT,
                                     MaskMergeMode::ZEROING,
                                     AscendC::RoundMode::CAST_RINT};
  constexpr static CastTrait one = {RegLayout::ONE,
                                    SatMode::SAT,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::CAST_RINT};
  constexpr static CastTrait up0 = {RegLayout::ZERO,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  constexpr static CastTrait up1 = {RegLayout::ONE,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  RegTensor<float> s0, s1, s2, s3, s4, s5, s6, s7, oldm, newm, rs, tmp, h0, h1,
      neg;
  RegTensor<int> idxBase, ie, io, rv, upper, endv, qv;
  RegTensor<bfloat16_t> b0, b1, b;
  RegTensor<half> sb;
  auto full = CreateMask<float, MaskPattern::ALL>();
  auto full16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
  MaskReg is0, is1, is2, keep, diag, tail;
  if constexpr (ANY_MASK) {
    Arange(idxBase, 0);
    Muls(idxBase, idxBase, 2, full);
    Duplicate(neg, -CUDART_INF_F, full);
  }
  UnalignReg mpack, apack;
  auto mxout = now;
  auto alphaout = alpha;
  for (uint16_t r = 0; r < rows; r += 2) {
    {
      const uint16_t row = r;
      LoadAlign<float, LoadDist::DIST_BRC_B32>(oldm, mx + row);
      if constexpr (ANY_MASK) {
        Duplicate(qv, first + (int)row + 1, full);
        if (uniform) {
          Duplicate(rv, rule, full);
          Duplicate(upper,
                    rule == 0   ? first + (int)row + 1
                    : rule == 1 ? end
                                : start,
                    full);
        } else {
          LoadAlign<int, LoadDist::DIST_BRC_B32>(rv, rules + row);
          LoadAlign<int, LoadDist::DIST_BRC_B32>(upper, starts + row);
          LoadAlign<int, LoadDist::DIST_BRC_B32>(endv, ends + row);
          CompareScalar<int, AscendC::CMPMODE::EQ>(is0, rv, 0, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(is1, rv, 1, full);
          Select(upper, endv, upper, is1);
          Select(upper, qv, upper, is0);
        }
        CompareScalar<int, AscendC::CMPMODE::EQ>(is2, rv, 2, full);
      }
      LoadAlign(sb, score + row * 512 + 0);
      Cast<float, half, up0>(s0, sb, full16);
      Cast<float, half, up1>(s1, sb, full16);
      if constexpr (!SCALED) Muls(s0, s0, scale, full);
      if constexpr (!SCALED) Muls(s1, s1, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full0) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 0)))) {
          Adds(ie, idxBase, ks0, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (!GUARD_DIAGONAL || (ks0 < first + 64 && ks0 + kn0 > first)) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks0 + kn0, full);
          MaskAnd(keep, keep, tail, full);
          Select(s0, s0, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks0 + kn0, full);
          MaskAnd(keep, keep, tail, full);
          Select(s1, s1, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 128);
      Cast<float, half, up0>(s2, sb, full16);
      Cast<float, half, up1>(s3, sb, full16);
      if constexpr (!SCALED) Muls(s2, s2, scale, full);
      if constexpr (!SCALED) Muls(s3, s3, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full1) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 1)))) {
          Adds(ie, idxBase, ks1, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (!GUARD_DIAGONAL || (ks1 < first + 64 && ks1 + kn1 > first)) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks1 + kn1, full);
          MaskAnd(keep, keep, tail, full);
          Select(s2, s2, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks1 + kn1, full);
          MaskAnd(keep, keep, tail, full);
          Select(s3, s3, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 256);
      Cast<float, half, up0>(s4, sb, full16);
      Cast<float, half, up1>(s5, sb, full16);
      if constexpr (!SCALED) Muls(s4, s4, scale, full);
      if constexpr (!SCALED) Muls(s5, s5, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full2) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 2)))) {
          Adds(ie, idxBase, ks2, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (!GUARD_DIAGONAL || (ks2 < first + 64 && ks2 + kn2 > first)) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks2 + kn2, full);
          MaskAnd(keep, keep, tail, full);
          Select(s4, s4, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks2 + kn2, full);
          MaskAnd(keep, keep, tail, full);
          Select(s5, s5, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 384);
      Cast<float, half, up0>(s6, sb, full16);
      Cast<float, half, up1>(s7, sb, full16);
      if constexpr (!SCALED) Muls(s6, s6, scale, full);
      if constexpr (!SCALED) Muls(s7, s7, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full3) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 3)))) {
          Adds(ie, idxBase, ks3, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (!GUARD_DIAGONAL || (ks3 < first + 64 && ks3 + kn3 > first)) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks3 + kn3, full);
          MaskAnd(keep, keep, tail, full);
          Select(s6, s6, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks3 + kn3, full);
          MaskAnd(keep, keep, tail, full);
          Select(s7, s7, neg, keep);
        }
      }
      Max(rs, s0, s1, full);
      Max(tmp, s2, s3, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s4, s5, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s6, s7, full);
      Max(rs, rs, tmp, full);
      ReduceMax(rs, rs, full);
      Duplicate<float, HighLowPart::LOWEST>(newm, rs, full);
      Max(newm, newm, oldm, full);
      FusedExpSub(s0, s0, newm, full);
      FusedExpSub(s1, s1, newm, full);
      FusedExpSub(s2, s2, newm, full);
      FusedExpSub(s3, s3, newm, full);
      FusedExpSub(s4, s4, newm, full);
      FusedExpSub(s5, s5, newm, full);
      FusedExpSub(s6, s6, newm, full);
      FusedExpSub(s7, s7, newm, full);
      Add(rs, s0, s1, full);
      Add(tmp, s2, s3, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s4, s5, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s6, s7, full);
      Add(rs, rs, tmp, full);
      ReduceSum(rs, rs, full);

      Cast<bfloat16_t, float, zero>(b0, s0, full);
      Cast<bfloat16_t, float, one>(b1, s1, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 0, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s2, full);
      Cast<bfloat16_t, float, one>(b1, s3, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 1 * PITCH * 128, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s4, full);
      Cast<bfloat16_t, float, one>(b1, s5, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 2 * PITCH * 128, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s6, full);
      Cast<bfloat16_t, float, one>(b1, s7, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 3 * PITCH * 128, b, PITCH, full16);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(mxout, newm, mpack, 1);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(
          alphaout, rs, apack, 1);
    }
    {
      const uint16_t row = r + 1;
      LoadAlign<float, LoadDist::DIST_BRC_B32>(oldm, mx + row);
      if constexpr (ANY_MASK) {
        Duplicate(qv, first + (int)row + 1, full);
        if (uniform) {
          Duplicate(rv, rule, full);
          Duplicate(upper,
                    rule == 0   ? first + (int)row + 1
                    : rule == 1 ? end
                                : start,
                    full);
        } else {
          LoadAlign<int, LoadDist::DIST_BRC_B32>(rv, rules + row);
          LoadAlign<int, LoadDist::DIST_BRC_B32>(upper, starts + row);
          LoadAlign<int, LoadDist::DIST_BRC_B32>(endv, ends + row);
          CompareScalar<int, AscendC::CMPMODE::EQ>(is0, rv, 0, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(is1, rv, 1, full);
          Select(upper, endv, upper, is1);
          Select(upper, qv, upper, is0);
        }
        CompareScalar<int, AscendC::CMPMODE::EQ>(is2, rv, 2, full);
      }
      LoadAlign(sb, score + row * 512 + 0);
      Cast<float, half, up0>(s0, sb, full16);
      Cast<float, half, up1>(s1, sb, full16);
      if constexpr (!SCALED) Muls(s0, s0, scale, full);
      if constexpr (!SCALED) Muls(s1, s1, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full0) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 0)))) {
          Adds(ie, idxBase, ks0, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (!GUARD_DIAGONAL || (ks0 < first + 64 && ks0 + kn0 > first)) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks0 + kn0, full);
          MaskAnd(keep, keep, tail, full);
          Select(s0, s0, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks0 + kn0, full);
          MaskAnd(keep, keep, tail, full);
          Select(s1, s1, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 128);
      Cast<float, half, up0>(s2, sb, full16);
      Cast<float, half, up1>(s3, sb, full16);
      if constexpr (!SCALED) Muls(s2, s2, scale, full);
      if constexpr (!SCALED) Muls(s3, s3, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full1) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 1)))) {
          Adds(ie, idxBase, ks1, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (!GUARD_DIAGONAL || (ks1 < first + 64 && ks1 + kn1 > first)) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks1 + kn1, full);
          MaskAnd(keep, keep, tail, full);
          Select(s2, s2, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks1 + kn1, full);
          MaskAnd(keep, keep, tail, full);
          Select(s3, s3, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 256);
      Cast<float, half, up0>(s4, sb, full16);
      Cast<float, half, up1>(s5, sb, full16);
      if constexpr (!SCALED) Muls(s4, s4, scale, full);
      if constexpr (!SCALED) Muls(s5, s5, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full2) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 2)))) {
          Adds(ie, idxBase, ks2, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (!GUARD_DIAGONAL || (ks2 < first + 64 && ks2 + kn2 > first)) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks2 + kn2, full);
          MaskAnd(keep, keep, tail, full);
          Select(s4, s4, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks2 + kn2, full);
          MaskAnd(keep, keep, tail, full);
          Select(s5, s5, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 384);
      Cast<float, half, up0>(s6, sb, full16);
      Cast<float, half, up1>(s7, sb, full16);
      if constexpr (!SCALED) Muls(s6, s6, scale, full);
      if constexpr (!SCALED) Muls(s7, s7, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full3) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 3)))) {
          Adds(ie, idxBase, ks3, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (!GUARD_DIAGONAL || (ks3 < first + 64 && ks3 + kn3 > first)) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks3 + kn3, full);
          MaskAnd(keep, keep, tail, full);
          Select(s6, s6, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks3 + kn3, full);
          MaskAnd(keep, keep, tail, full);
          Select(s7, s7, neg, keep);
        }
      }
      Max(rs, s0, s1, full);
      Max(tmp, s2, s3, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s4, s5, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s6, s7, full);
      Max(rs, rs, tmp, full);
      ReduceMax(rs, rs, full);
      Duplicate<float, HighLowPart::LOWEST>(newm, rs, full);
      Max(newm, newm, oldm, full);
      FusedExpSub(s0, s0, newm, full);
      FusedExpSub(s1, s1, newm, full);
      FusedExpSub(s2, s2, newm, full);
      FusedExpSub(s3, s3, newm, full);
      FusedExpSub(s4, s4, newm, full);
      FusedExpSub(s5, s5, newm, full);
      FusedExpSub(s6, s6, newm, full);
      FusedExpSub(s7, s7, newm, full);
      Add(rs, s0, s1, full);
      Add(tmp, s2, s3, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s4, s5, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s6, s7, full);
      Add(rs, rs, tmp, full);
      ReduceSum(rs, rs, full);

      Cast<bfloat16_t, float, zero>(b0, s0, full);
      Cast<bfloat16_t, float, one>(b1, s1, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 0, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s2, full);
      Cast<bfloat16_t, float, one>(b1, s3, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 1 * PITCH * 128, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s4, full);
      Cast<bfloat16_t, float, one>(b1, s5, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 2 * PITCH * 128, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s6, full);
      Cast<bfloat16_t, float, one>(b1, s7, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 3 * PITCH * 128, b, PITCH, full16);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(mxout, newm, mpack, 1);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(
          alphaout, rs, apack, 1);
    }
  }
  StoreUnAlignPost(mxout, mpack, 0);
  StoreUnAlignPost(alphaout, apack, 0);
}

template <bool ANY_MASK,
          int STATIC_MASK = -1,
          bool GUARD_DIAGONAL = true,
          bool SCALED = false,
          int PITCH = 64>
CATLASS_DEVICE_SIMD_VF void SaraWideSoftmaxCausal(
    __ubuf__ half* __restrict__ score,
    __ubuf__ float* __restrict__ mx,
    __ubuf__ float* __restrict__ sum,
    __ubuf__ float* __restrict__ alpha,
    __ubuf__ bfloat16_t* __restrict__ ph,
    __ubuf__ bfloat16_t* __restrict__ pl,
    bool accurate,
    float scale,
    __ubuf__ int* rules,
    __ubuf__ int* starts,
    __ubuf__ int* ends,
    bool uniform,
    int rule,
    int start,
    int end,
    int first,
    bool full0,
    int ks0,
    int kn0,
    bool full1,
    int ks1,
    int kn1,
    bool full2,
    int ks2,
    int kn2,
    bool full3,
    int ks3,
    int kn3,
    __ubuf__ float* now,
    int rows = 64) {
  using namespace AscendC::MicroAPI;
  constexpr static CastTrait zero = {RegLayout::ZERO,
                                     SatMode::SAT,
                                     MaskMergeMode::ZEROING,
                                     AscendC::RoundMode::CAST_RINT};
  constexpr static CastTrait one = {RegLayout::ONE,
                                    SatMode::SAT,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::CAST_RINT};
  constexpr static CastTrait up0 = {RegLayout::ZERO,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  constexpr static CastTrait up1 = {RegLayout::ONE,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  RegTensor<float> s0, s1, s2, s3, s4, s5, s6, s7, oldm, newm, rs, tmp, h0, h1,
      neg;
  RegTensor<int> idxBase, ie, io, rv, upper, endv, qv;
  RegTensor<bfloat16_t> b0, b1, b;
  RegTensor<half> sb;
  auto full = CreateMask<float, MaskPattern::ALL>();
  auto full16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
  MaskReg is0, is1, is2, keep, diag, tail;
  if constexpr (ANY_MASK) {
    Arange(idxBase, 0);
    Muls(idxBase, idxBase, 2, full);
    Duplicate(neg, -CUDART_INF_F, full);
  }
  UnalignReg mpack, apack;
  auto mxout = now;
  auto alphaout = alpha;
  for (uint16_t r = 0; r < rows; r += 2) {
    {
      const uint16_t row = r;
      LoadAlign<float, LoadDist::DIST_BRC_B32>(oldm, mx + row);
      if constexpr (ANY_MASK) {
        Duplicate(upper, first + (int)row + 1, full);
      }
      LoadAlign(sb, score + row * 512 + 0);
      Cast<float, half, up0>(s0, sb, full16);
      Cast<float, half, up1>(s1, sb, full16);
      if constexpr (!SCALED) Muls(s0, s0, scale, full);
      if constexpr (!SCALED) Muls(s1, s1, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full0) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 0)))) {
          Adds(ie, idxBase, ks0, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);

          Select(s0, s0, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          Select(s1, s1, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 128);
      Cast<float, half, up0>(s2, sb, full16);
      Cast<float, half, up1>(s3, sb, full16);
      if constexpr (!SCALED) Muls(s2, s2, scale, full);
      if constexpr (!SCALED) Muls(s3, s3, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full1) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 1)))) {
          Adds(ie, idxBase, ks1, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);

          Select(s2, s2, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          Select(s3, s3, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 256);
      Cast<float, half, up0>(s4, sb, full16);
      Cast<float, half, up1>(s5, sb, full16);
      if constexpr (!SCALED) Muls(s4, s4, scale, full);
      if constexpr (!SCALED) Muls(s5, s5, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full2) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 2)))) {
          Adds(ie, idxBase, ks2, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);

          Select(s4, s4, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          Select(s5, s5, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 384);
      Cast<float, half, up0>(s6, sb, full16);
      Cast<float, half, up1>(s7, sb, full16);
      if constexpr (!SCALED) Muls(s6, s6, scale, full);
      if constexpr (!SCALED) Muls(s7, s7, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full3) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 3)))) {
          Adds(ie, idxBase, ks3, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);

          Select(s6, s6, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          Select(s7, s7, neg, keep);
        }
      }
      Max(rs, s0, s1, full);
      Max(tmp, s2, s3, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s4, s5, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s6, s7, full);
      Max(rs, rs, tmp, full);
      ReduceMax(rs, rs, full);
      Duplicate<float, HighLowPart::LOWEST>(newm, rs, full);
      Max(newm, newm, oldm, full);
      FusedExpSub(s0, s0, newm, full);
      FusedExpSub(s1, s1, newm, full);
      FusedExpSub(s2, s2, newm, full);
      FusedExpSub(s3, s3, newm, full);
      FusedExpSub(s4, s4, newm, full);
      FusedExpSub(s5, s5, newm, full);
      FusedExpSub(s6, s6, newm, full);
      FusedExpSub(s7, s7, newm, full);
      Add(rs, s0, s1, full);
      Add(tmp, s2, s3, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s4, s5, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s6, s7, full);
      Add(rs, rs, tmp, full);
      ReduceSum(rs, rs, full);

      Cast<bfloat16_t, float, zero>(b0, s0, full);
      Cast<bfloat16_t, float, one>(b1, s1, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 0, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s2, full);
      Cast<bfloat16_t, float, one>(b1, s3, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 1 * PITCH * 128, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s4, full);
      Cast<bfloat16_t, float, one>(b1, s5, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 2 * PITCH * 128, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s6, full);
      Cast<bfloat16_t, float, one>(b1, s7, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 3 * PITCH * 128, b, PITCH, full16);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(mxout, newm, mpack, 1);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(
          alphaout, rs, apack, 1);
    }
    {
      const uint16_t row = r + 1;
      LoadAlign<float, LoadDist::DIST_BRC_B32>(oldm, mx + row);
      if constexpr (ANY_MASK) {
        Duplicate(upper, first + (int)row + 1, full);
      }
      LoadAlign(sb, score + row * 512 + 0);
      Cast<float, half, up0>(s0, sb, full16);
      Cast<float, half, up1>(s1, sb, full16);
      if constexpr (!SCALED) Muls(s0, s0, scale, full);
      if constexpr (!SCALED) Muls(s1, s1, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full0) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 0)))) {
          Adds(ie, idxBase, ks0, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);

          Select(s0, s0, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          Select(s1, s1, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 128);
      Cast<float, half, up0>(s2, sb, full16);
      Cast<float, half, up1>(s3, sb, full16);
      if constexpr (!SCALED) Muls(s2, s2, scale, full);
      if constexpr (!SCALED) Muls(s3, s3, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full1) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 1)))) {
          Adds(ie, idxBase, ks1, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);

          Select(s2, s2, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          Select(s3, s3, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 256);
      Cast<float, half, up0>(s4, sb, full16);
      Cast<float, half, up1>(s5, sb, full16);
      if constexpr (!SCALED) Muls(s4, s4, scale, full);
      if constexpr (!SCALED) Muls(s5, s5, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full2) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 2)))) {
          Adds(ie, idxBase, ks2, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);

          Select(s4, s4, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          Select(s5, s5, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 384);
      Cast<float, half, up0>(s6, sb, full16);
      Cast<float, half, up1>(s7, sb, full16);
      if constexpr (!SCALED) Muls(s6, s6, scale, full);
      if constexpr (!SCALED) Muls(s7, s7, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full3) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 3)))) {
          Adds(ie, idxBase, ks3, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);

          Select(s6, s6, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          Select(s7, s7, neg, keep);
        }
      }
      Max(rs, s0, s1, full);
      Max(tmp, s2, s3, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s4, s5, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s6, s7, full);
      Max(rs, rs, tmp, full);
      ReduceMax(rs, rs, full);
      Duplicate<float, HighLowPart::LOWEST>(newm, rs, full);
      Max(newm, newm, oldm, full);
      FusedExpSub(s0, s0, newm, full);
      FusedExpSub(s1, s1, newm, full);
      FusedExpSub(s2, s2, newm, full);
      FusedExpSub(s3, s3, newm, full);
      FusedExpSub(s4, s4, newm, full);
      FusedExpSub(s5, s5, newm, full);
      FusedExpSub(s6, s6, newm, full);
      FusedExpSub(s7, s7, newm, full);
      Add(rs, s0, s1, full);
      Add(tmp, s2, s3, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s4, s5, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s6, s7, full);
      Add(rs, rs, tmp, full);
      ReduceSum(rs, rs, full);

      Cast<bfloat16_t, float, zero>(b0, s0, full);
      Cast<bfloat16_t, float, one>(b1, s1, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 0, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s2, full);
      Cast<bfloat16_t, float, one>(b1, s3, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 1 * PITCH * 128, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s4, full);
      Cast<bfloat16_t, float, one>(b1, s5, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 2 * PITCH * 128, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s6, full);
      Cast<bfloat16_t, float, one>(b1, s7, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 3 * PITCH * 128, b, PITCH, full16);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(mxout, newm, mpack, 1);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(
          alphaout, rs, apack, 1);
    }
  }
  StoreUnAlignPost(mxout, mpack, 0);
  StoreUnAlignPost(alphaout, apack, 0);
}

template <bool ANY_MASK,
          int STATIC_MASK = -1,
          bool GUARD_DIAGONAL = true,
          bool SCALED = false,
          int PITCH = 64>
__aicore__ inline void SaraWideSoftmax(__ubuf__ half* __restrict__ score,
                                       __ubuf__ float* __restrict__ mx,
                                       __ubuf__ float* __restrict__ sum,
                                       __ubuf__ float* __restrict__ alpha,
                                       __ubuf__ bfloat16_t* __restrict__ ph,
                                       __ubuf__ bfloat16_t* __restrict__ pl,
                                       bool accurate,
                                       float scale,
                                       __ubuf__ int* rules,
                                       __ubuf__ int* starts,
                                       __ubuf__ int* ends,
                                       bool uniform,
                                       int rule,
                                       int start,
                                       int end,
                                       int first,
                                       bool full0,
                                       int ks0,
                                       int kn0,
                                       bool full1,
                                       int ks1,
                                       int kn1,
                                       bool full2,
                                       int ks2,
                                       int kn2,
                                       bool full3,
                                       int ks3,
                                       int kn3,
                                       __ubuf__ float* now,
                                       int rows = 64) {
  if constexpr (ANY_MASK) {
    if (uniform && rule == 0) {
      SaraWideSoftmaxCausal<ANY_MASK,
                            STATIC_MASK,
                            GUARD_DIAGONAL,
                            SCALED,
                            PITCH>(score,
                                   mx,
                                   sum,
                                   alpha,
                                   ph,
                                   pl,
                                   accurate,
                                   scale,
                                   rules,
                                   starts,
                                   ends,
                                   uniform,
                                   rule,
                                   start,
                                   end,
                                   first,
                                   full0,
                                   ks0,
                                   kn0,
                                   full1,
                                   ks1,
                                   kn1,
                                   full2,
                                   ks2,
                                   kn2,
                                   full3,
                                   ks3,
                                   kn3,
                                   now,
                                   rows);
      return;
    }
  }
  SaraWideSoftmaxGeneral<ANY_MASK, STATIC_MASK, GUARD_DIAGONAL, SCALED, PITCH>(
      score,
      mx,
      sum,
      alpha,
      ph,
      pl,
      accurate,
      scale,
      rules,
      starts,
      ends,
      uniform,
      rule,
      start,
      end,
      first,
      full0,
      ks0,
      kn0,
      full1,
      ks1,
      kn1,
      full2,
      ks2,
      kn2,
      full3,
      ks3,
      kn3,
      now,
      rows);
}

template <bool GUARD_DIAGONAL = true, bool SCALED = false, int PITCH = 64>
__aicore__ inline void SaraWideSoftmaxMasked(
    __ubuf__ half* __restrict__ score,
    __ubuf__ float* __restrict__ mx,
    __ubuf__ float* __restrict__ sum,
    __ubuf__ float* __restrict__ alpha,
    __ubuf__ bfloat16_t* __restrict__ ph,
    __ubuf__ bfloat16_t* __restrict__ pl,
    bool accurate,
    float scale,
    __ubuf__ int* rules,
    __ubuf__ int* starts,
    __ubuf__ int* ends,
    bool uniform,
    int rule,
    int start,
    int end,
    int first,
    bool full0,
    int ks0,
    int kn0,
    bool full1,
    int ks1,
    int kn1,
    bool full2,
    int ks2,
    int kn2,
    bool full3,
    int ks3,
    int kn3,
    __ubuf__ float* now) {
  if (full0 && full1 && full2)
    SaraWideSoftmax<true, 8, GUARD_DIAGONAL, SCALED, PITCH>(score,
                                                            mx,
                                                            sum,
                                                            alpha,
                                                            ph,
                                                            pl,
                                                            accurate,
                                                            scale,
                                                            rules,
                                                            starts,
                                                            ends,
                                                            uniform,
                                                            rule,
                                                            start,
                                                            end,
                                                            first,
                                                            full0,
                                                            ks0,
                                                            kn0,
                                                            full1,
                                                            ks1,
                                                            kn1,
                                                            full2,
                                                            ks2,
                                                            kn2,
                                                            full3,
                                                            ks3,
                                                            kn3,
                                                            now);
  else
    SaraWideSoftmax<true, -1, GUARD_DIAGONAL, SCALED, PITCH>(score,
                                                             mx,
                                                             sum,
                                                             alpha,
                                                             ph,
                                                             pl,
                                                             accurate,
                                                             scale,
                                                             rules,
                                                             starts,
                                                             ends,
                                                             uniform,
                                                             rule,
                                                             start,
                                                             end,
                                                             first,
                                                             full0,
                                                             ks0,
                                                             kn0,
                                                             full1,
                                                             ks1,
                                                             kn1,
                                                             full2,
                                                             ks2,
                                                             kn2,
                                                             full3,
                                                             ks3,
                                                             kn3,
                                                             now);
}

template <bool ANY_MASK, int STATIC_MASK = -1, int PITCH = 64>
CATLASS_DEVICE_SIMD_VF void SaraWideSoftmaxFp32(
    __ubuf__ float* __restrict__ score,
    __ubuf__ float* __restrict__ mx,
    __ubuf__ float* __restrict__ sum,
    __ubuf__ float* __restrict__ alpha,
    __ubuf__ bfloat16_t* __restrict__ ph,
    __ubuf__ bfloat16_t* __restrict__ pl,
    bool accurate,
    float scale,
    __ubuf__ int* rules,
    __ubuf__ int* starts,
    __ubuf__ int* ends,
    bool uniform,
    int rule,
    int start,
    int end,
    int first,
    bool full0,
    int ks0,
    int kn0,
    bool full1,
    int ks1,
    int kn1,
    bool full2,
    int ks2,
    int kn2,
    bool full3,
    int ks3,
    int kn3,
    __ubuf__ float* now,
    int rows = 64) {
  using namespace AscendC::MicroAPI;
  constexpr static CastTrait zero = {RegLayout::ZERO,
                                     SatMode::SAT,
                                     MaskMergeMode::ZEROING,
                                     AscendC::RoundMode::CAST_RINT};
  constexpr static CastTrait one = {RegLayout::ONE,
                                    SatMode::SAT,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::CAST_RINT};
  constexpr static CastTrait up0 = {RegLayout::ZERO,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  constexpr static CastTrait up1 = {RegLayout::ONE,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  RegTensor<float> s0, s1, s2, s3, s4, s5, s6, s7, oldm, newm, rs, tmp, h0, h1,
      neg;
  RegTensor<int> idxBase, ie, io, rv, upper, endv, qv;
  RegTensor<bfloat16_t> b0, b1, b;
  auto full = CreateMask<float, MaskPattern::ALL>();
  auto full16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
  MaskReg is0, is1, is2, keep, diag, tail;
  if constexpr (ANY_MASK) {
    Arange(idxBase, 0);
    Muls(idxBase, idxBase, 2, full);
    Duplicate(neg, -CUDART_INF_F, full);
  }
  UnalignReg mpack, apack;
  auto mxout = now;
  auto alphaout = alpha;
  for (uint16_t r = 0; r < rows; r += 2) {
    {
      const uint16_t row = r;
      LoadAlign<float, LoadDist::DIST_BRC_B32>(oldm, mx + row);
      if constexpr (ANY_MASK) {
        Duplicate(qv, first + (int)row + 1, full);
        if (uniform) {
          Duplicate(rv, rule, full);
          Duplicate(upper,
                    rule == 0   ? first + (int)row + 1
                    : rule == 1 ? end
                                : start,
                    full);
        } else {
          LoadAlign<int, LoadDist::DIST_BRC_B32>(rv, rules + row);
          LoadAlign<int, LoadDist::DIST_BRC_B32>(upper, starts + row);
          LoadAlign<int, LoadDist::DIST_BRC_B32>(endv, ends + row);
          CompareScalar<int, AscendC::CMPMODE::EQ>(is0, rv, 0, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(is1, rv, 1, full);
          Select(upper, endv, upper, is1);
          Select(upper, qv, upper, is0);
        }
        CompareScalar<int, AscendC::CMPMODE::EQ>(is2, rv, 2, full);
      }
      LoadAlign<float, LoadDist::DIST_DINTLV_B32>(
          s0, s1, score + row * 512 + 0);
      Muls(s0, s0, scale, full);
      Muls(s1, s1, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full0) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 0)))) {
          Adds(ie, idxBase, ks0, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (ks0 < first + 64 && ks0 + kn0 > first) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks0 + kn0, full);
          MaskAnd(keep, keep, tail, full);
          Select(s0, s0, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks0 + kn0, full);
          MaskAnd(keep, keep, tail, full);
          Select(s1, s1, neg, keep);
        }
      }
      LoadAlign<float, LoadDist::DIST_DINTLV_B32>(
          s2, s3, score + row * 512 + 128);
      Muls(s2, s2, scale, full);
      Muls(s3, s3, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full1) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 1)))) {
          Adds(ie, idxBase, ks1, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (ks1 < first + 64 && ks1 + kn1 > first) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks1 + kn1, full);
          MaskAnd(keep, keep, tail, full);
          Select(s2, s2, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks1 + kn1, full);
          MaskAnd(keep, keep, tail, full);
          Select(s3, s3, neg, keep);
        }
      }
      LoadAlign<float, LoadDist::DIST_DINTLV_B32>(
          s4, s5, score + row * 512 + 256);
      Muls(s4, s4, scale, full);
      Muls(s5, s5, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full2) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 2)))) {
          Adds(ie, idxBase, ks2, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (ks2 < first + 64 && ks2 + kn2 > first) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks2 + kn2, full);
          MaskAnd(keep, keep, tail, full);
          Select(s4, s4, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks2 + kn2, full);
          MaskAnd(keep, keep, tail, full);
          Select(s5, s5, neg, keep);
        }
      }
      LoadAlign<float, LoadDist::DIST_DINTLV_B32>(
          s6, s7, score + row * 512 + 384);
      Muls(s6, s6, scale, full);
      Muls(s7, s7, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full3) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 3)))) {
          Adds(ie, idxBase, ks3, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (ks3 < first + 64 && ks3 + kn3 > first) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks3 + kn3, full);
          MaskAnd(keep, keep, tail, full);
          Select(s6, s6, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks3 + kn3, full);
          MaskAnd(keep, keep, tail, full);
          Select(s7, s7, neg, keep);
        }
      }
      Max(rs, s0, s1, full);
      Max(tmp, s2, s3, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s4, s5, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s6, s7, full);
      Max(rs, rs, tmp, full);
      ReduceMax(rs, rs, full);
      Duplicate<float, HighLowPart::LOWEST>(newm, rs, full);
      Max(newm, newm, oldm, full);
      FusedExpSub(s0, s0, newm, full);
      FusedExpSub(s1, s1, newm, full);
      FusedExpSub(s2, s2, newm, full);
      FusedExpSub(s3, s3, newm, full);
      FusedExpSub(s4, s4, newm, full);
      FusedExpSub(s5, s5, newm, full);
      FusedExpSub(s6, s6, newm, full);
      FusedExpSub(s7, s7, newm, full);
      Add(rs, s0, s1, full);
      Add(tmp, s2, s3, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s4, s5, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s6, s7, full);
      Add(rs, rs, tmp, full);
      ReduceSum(rs, rs, full);

      Cast<bfloat16_t, float, zero>(b0, s0, full);
      Cast<bfloat16_t, float, one>(b1, s1, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 0, b, PITCH, full16);
      if (accurate) {
        Cast<float, bfloat16_t, up0>(h0, b, full16);
        Cast<float, bfloat16_t, up1>(h1, b, full16);
        Sub(h0, s0, h0, full);
        Sub(h1, s1, h1, full);
        Cast<bfloat16_t, float, zero>(b0, h0, full);
        Cast<bfloat16_t, float, one>(b1, h1, full);
        Or((RegTensor<uint16_t>&)b,
           (RegTensor<uint16_t>&)b0,
           (RegTensor<uint16_t>&)b1,
           full16);
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
            pl + row * 16 + 0, b, PITCH, full16);
      }
      Cast<bfloat16_t, float, zero>(b0, s2, full);
      Cast<bfloat16_t, float, one>(b1, s3, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 1 * PITCH * 128, b, PITCH, full16);
      if (accurate) {
        Cast<float, bfloat16_t, up0>(h0, b, full16);
        Cast<float, bfloat16_t, up1>(h1, b, full16);
        Sub(h0, s2, h0, full);
        Sub(h1, s3, h1, full);
        Cast<bfloat16_t, float, zero>(b0, h0, full);
        Cast<bfloat16_t, float, one>(b1, h1, full);
        Or((RegTensor<uint16_t>&)b,
           (RegTensor<uint16_t>&)b0,
           (RegTensor<uint16_t>&)b1,
           full16);
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
            pl + row * 16 + 1 * PITCH * 128, b, PITCH, full16);
      }
      Cast<bfloat16_t, float, zero>(b0, s4, full);
      Cast<bfloat16_t, float, one>(b1, s5, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 2 * PITCH * 128, b, PITCH, full16);
      if (accurate) {
        Cast<float, bfloat16_t, up0>(h0, b, full16);
        Cast<float, bfloat16_t, up1>(h1, b, full16);
        Sub(h0, s4, h0, full);
        Sub(h1, s5, h1, full);
        Cast<bfloat16_t, float, zero>(b0, h0, full);
        Cast<bfloat16_t, float, one>(b1, h1, full);
        Or((RegTensor<uint16_t>&)b,
           (RegTensor<uint16_t>&)b0,
           (RegTensor<uint16_t>&)b1,
           full16);
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
            pl + row * 16 + 2 * PITCH * 128, b, PITCH, full16);
      }
      Cast<bfloat16_t, float, zero>(b0, s6, full);
      Cast<bfloat16_t, float, one>(b1, s7, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 3 * PITCH * 128, b, PITCH, full16);
      if (accurate) {
        Cast<float, bfloat16_t, up0>(h0, b, full16);
        Cast<float, bfloat16_t, up1>(h1, b, full16);
        Sub(h0, s6, h0, full);
        Sub(h1, s7, h1, full);
        Cast<bfloat16_t, float, zero>(b0, h0, full);
        Cast<bfloat16_t, float, one>(b1, h1, full);
        Or((RegTensor<uint16_t>&)b,
           (RegTensor<uint16_t>&)b0,
           (RegTensor<uint16_t>&)b1,
           full16);
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
            pl + row * 16 + 3 * PITCH * 128, b, PITCH, full16);
      }
      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(mxout, newm, mpack, 1);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(
          alphaout, rs, apack, 1);
    }
    {
      const uint16_t row = r + 1;
      LoadAlign<float, LoadDist::DIST_BRC_B32>(oldm, mx + row);
      if constexpr (ANY_MASK) {
        Duplicate(qv, first + (int)row + 1, full);
        if (uniform) {
          Duplicate(rv, rule, full);
          Duplicate(upper,
                    rule == 0   ? first + (int)row + 1
                    : rule == 1 ? end
                                : start,
                    full);
        } else {
          LoadAlign<int, LoadDist::DIST_BRC_B32>(rv, rules + row);
          LoadAlign<int, LoadDist::DIST_BRC_B32>(upper, starts + row);
          LoadAlign<int, LoadDist::DIST_BRC_B32>(endv, ends + row);
          CompareScalar<int, AscendC::CMPMODE::EQ>(is0, rv, 0, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(is1, rv, 1, full);
          Select(upper, endv, upper, is1);
          Select(upper, qv, upper, is0);
        }
        CompareScalar<int, AscendC::CMPMODE::EQ>(is2, rv, 2, full);
      }
      LoadAlign<float, LoadDist::DIST_DINTLV_B32>(
          s0, s1, score + row * 512 + 0);
      Muls(s0, s0, scale, full);
      Muls(s1, s1, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full0) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 0)))) {
          Adds(ie, idxBase, ks0, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (ks0 < first + 64 && ks0 + kn0 > first) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks0 + kn0, full);
          MaskAnd(keep, keep, tail, full);
          Select(s0, s0, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks0 + kn0, full);
          MaskAnd(keep, keep, tail, full);
          Select(s1, s1, neg, keep);
        }
      }
      LoadAlign<float, LoadDist::DIST_DINTLV_B32>(
          s2, s3, score + row * 512 + 128);
      Muls(s2, s2, scale, full);
      Muls(s3, s3, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full1) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 1)))) {
          Adds(ie, idxBase, ks1, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (ks1 < first + 64 && ks1 + kn1 > first) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks1 + kn1, full);
          MaskAnd(keep, keep, tail, full);
          Select(s2, s2, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks1 + kn1, full);
          MaskAnd(keep, keep, tail, full);
          Select(s3, s3, neg, keep);
        }
      }
      LoadAlign<float, LoadDist::DIST_DINTLV_B32>(
          s4, s5, score + row * 512 + 256);
      Muls(s4, s4, scale, full);
      Muls(s5, s5, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full2) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 2)))) {
          Adds(ie, idxBase, ks2, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (ks2 < first + 64 && ks2 + kn2 > first) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks2 + kn2, full);
          MaskAnd(keep, keep, tail, full);
          Select(s4, s4, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks2 + kn2, full);
          MaskAnd(keep, keep, tail, full);
          Select(s5, s5, neg, keep);
        }
      }
      LoadAlign<float, LoadDist::DIST_DINTLV_B32>(
          s6, s7, score + row * 512 + 384);
      Muls(s6, s6, scale, full);
      Muls(s7, s7, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full3) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 3)))) {
          Adds(ie, idxBase, ks3, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (ks3 < first + 64 && ks3 + kn3 > first) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks3 + kn3, full);
          MaskAnd(keep, keep, tail, full);
          Select(s6, s6, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks3 + kn3, full);
          MaskAnd(keep, keep, tail, full);
          Select(s7, s7, neg, keep);
        }
      }
      Max(rs, s0, s1, full);
      Max(tmp, s2, s3, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s4, s5, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s6, s7, full);
      Max(rs, rs, tmp, full);
      ReduceMax(rs, rs, full);
      Duplicate<float, HighLowPart::LOWEST>(newm, rs, full);
      Max(newm, newm, oldm, full);
      FusedExpSub(s0, s0, newm, full);
      FusedExpSub(s1, s1, newm, full);
      FusedExpSub(s2, s2, newm, full);
      FusedExpSub(s3, s3, newm, full);
      FusedExpSub(s4, s4, newm, full);
      FusedExpSub(s5, s5, newm, full);
      FusedExpSub(s6, s6, newm, full);
      FusedExpSub(s7, s7, newm, full);
      Add(rs, s0, s1, full);
      Add(tmp, s2, s3, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s4, s5, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s6, s7, full);
      Add(rs, rs, tmp, full);
      ReduceSum(rs, rs, full);

      Cast<bfloat16_t, float, zero>(b0, s0, full);
      Cast<bfloat16_t, float, one>(b1, s1, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 0, b, PITCH, full16);
      if (accurate) {
        Cast<float, bfloat16_t, up0>(h0, b, full16);
        Cast<float, bfloat16_t, up1>(h1, b, full16);
        Sub(h0, s0, h0, full);
        Sub(h1, s1, h1, full);
        Cast<bfloat16_t, float, zero>(b0, h0, full);
        Cast<bfloat16_t, float, one>(b1, h1, full);
        Or((RegTensor<uint16_t>&)b,
           (RegTensor<uint16_t>&)b0,
           (RegTensor<uint16_t>&)b1,
           full16);
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
            pl + row * 16 + 0, b, PITCH, full16);
      }
      Cast<bfloat16_t, float, zero>(b0, s2, full);
      Cast<bfloat16_t, float, one>(b1, s3, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 1 * PITCH * 128, b, PITCH, full16);
      if (accurate) {
        Cast<float, bfloat16_t, up0>(h0, b, full16);
        Cast<float, bfloat16_t, up1>(h1, b, full16);
        Sub(h0, s2, h0, full);
        Sub(h1, s3, h1, full);
        Cast<bfloat16_t, float, zero>(b0, h0, full);
        Cast<bfloat16_t, float, one>(b1, h1, full);
        Or((RegTensor<uint16_t>&)b,
           (RegTensor<uint16_t>&)b0,
           (RegTensor<uint16_t>&)b1,
           full16);
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
            pl + row * 16 + 1 * PITCH * 128, b, PITCH, full16);
      }
      Cast<bfloat16_t, float, zero>(b0, s4, full);
      Cast<bfloat16_t, float, one>(b1, s5, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 2 * PITCH * 128, b, PITCH, full16);
      if (accurate) {
        Cast<float, bfloat16_t, up0>(h0, b, full16);
        Cast<float, bfloat16_t, up1>(h1, b, full16);
        Sub(h0, s4, h0, full);
        Sub(h1, s5, h1, full);
        Cast<bfloat16_t, float, zero>(b0, h0, full);
        Cast<bfloat16_t, float, one>(b1, h1, full);
        Or((RegTensor<uint16_t>&)b,
           (RegTensor<uint16_t>&)b0,
           (RegTensor<uint16_t>&)b1,
           full16);
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
            pl + row * 16 + 2 * PITCH * 128, b, PITCH, full16);
      }
      Cast<bfloat16_t, float, zero>(b0, s6, full);
      Cast<bfloat16_t, float, one>(b1, s7, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 3 * PITCH * 128, b, PITCH, full16);
      if (accurate) {
        Cast<float, bfloat16_t, up0>(h0, b, full16);
        Cast<float, bfloat16_t, up1>(h1, b, full16);
        Sub(h0, s6, h0, full);
        Sub(h1, s7, h1, full);
        Cast<bfloat16_t, float, zero>(b0, h0, full);
        Cast<bfloat16_t, float, one>(b1, h1, full);
        Or((RegTensor<uint16_t>&)b,
           (RegTensor<uint16_t>&)b0,
           (RegTensor<uint16_t>&)b1,
           full16);
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
            pl + row * 16 + 3 * PITCH * 128, b, PITCH, full16);
      }
      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(mxout, newm, mpack, 1);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(
          alphaout, rs, apack, 1);
    }
  }
  StoreUnAlignPost(mxout, mpack, 0);
  StoreUnAlignPost(alphaout, apack, 0);
}

template <int PITCH = 64>
__aicore__ inline void SaraWideSoftmaxFp32Masked(
    __ubuf__ float* __restrict__ score,
    __ubuf__ float* __restrict__ mx,
    __ubuf__ float* __restrict__ sum,
    __ubuf__ float* __restrict__ alpha,
    __ubuf__ bfloat16_t* __restrict__ ph,
    __ubuf__ bfloat16_t* __restrict__ pl,
    bool accurate,
    float scale,
    __ubuf__ int* rules,
    __ubuf__ int* starts,
    __ubuf__ int* ends,
    bool uniform,
    int rule,
    int start,
    int end,
    int first,
    bool full0,
    int ks0,
    int kn0,
    bool full1,
    int ks1,
    int kn1,
    bool full2,
    int ks2,
    int kn2,
    bool full3,
    int ks3,
    int kn3,
    __ubuf__ float* now) {
  if (full0 && full1 && full2)
    SaraWideSoftmaxFp32<true, 8, PITCH>(score,
                                        mx,
                                        sum,
                                        alpha,
                                        ph,
                                        pl,
                                        accurate,
                                        scale,
                                        rules,
                                        starts,
                                        ends,
                                        uniform,
                                        rule,
                                        start,
                                        end,
                                        first,
                                        full0,
                                        ks0,
                                        kn0,
                                        full1,
                                        ks1,
                                        kn1,
                                        full2,
                                        ks2,
                                        kn2,
                                        full3,
                                        ks3,
                                        kn3,
                                        now);
  else
    SaraWideSoftmaxFp32<true, -1, PITCH>(score,
                                         mx,
                                         sum,
                                         alpha,
                                         ph,
                                         pl,
                                         accurate,
                                         scale,
                                         rules,
                                         starts,
                                         ends,
                                         uniform,
                                         rule,
                                         start,
                                         end,
                                         first,
                                         full0,
                                         ks0,
                                         kn0,
                                         full1,
                                         ks1,
                                         kn1,
                                         full2,
                                         ks2,
                                         kn2,
                                         full3,
                                         ks3,
                                         kn3,
                                         now);
}
template <bool ANY_MASK,
          int STATIC_MASK = -1,
          bool GUARD_DIAGONAL = true,
          bool SCALED = false,
          int PITCH = 64>
CATLASS_DEVICE_SIMD_VF void SaraWideSoftmaxBf16General(
    __ubuf__ bfloat16_t* __restrict__ score,
    __ubuf__ float* __restrict__ mx,
    __ubuf__ float* __restrict__ sum,
    __ubuf__ float* __restrict__ alpha,
    __ubuf__ bfloat16_t* __restrict__ ph,
    __ubuf__ bfloat16_t* __restrict__ pl,
    bool accurate,
    float scale,
    __ubuf__ int* rules,
    __ubuf__ int* starts,
    __ubuf__ int* ends,
    bool uniform,
    int rule,
    int start,
    int end,
    int first,
    bool full0,
    int ks0,
    int kn0,
    bool full1,
    int ks1,
    int kn1,
    bool full2,
    int ks2,
    int kn2,
    bool full3,
    int ks3,
    int kn3,
    __ubuf__ float* now,
    int rows = 64) {
  using namespace AscendC::MicroAPI;
  constexpr static CastTrait zero = {RegLayout::ZERO,
                                     SatMode::SAT,
                                     MaskMergeMode::ZEROING,
                                     AscendC::RoundMode::CAST_RINT};
  constexpr static CastTrait one = {RegLayout::ONE,
                                    SatMode::SAT,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::CAST_RINT};
  constexpr static CastTrait up0 = {RegLayout::ZERO,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  constexpr static CastTrait up1 = {RegLayout::ONE,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  RegTensor<float> s0, s1, s2, s3, s4, s5, s6, s7, oldm, newm, rs, tmp, h0, h1,
      neg;
  RegTensor<int> idxBase, ie, io, rv, upper, endv, qv;
  RegTensor<bfloat16_t> b0, b1, b, sb;
  auto full = CreateMask<float, MaskPattern::ALL>();
  auto full16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
  MaskReg is0, is1, is2, keep, diag, tail;
  if constexpr (ANY_MASK) {
    Arange(idxBase, 0);
    Muls(idxBase, idxBase, 2, full);
    Duplicate(neg, -CUDART_INF_F, full);
  }
  UnalignReg mpack, apack;
  auto mxout = now;
  auto alphaout = alpha;
  for (uint16_t r = 0; r < rows; r += 2) {
    {
      const uint16_t row = r;
      LoadAlign<float, LoadDist::DIST_BRC_B32>(oldm, mx + row);
      if constexpr (ANY_MASK) {
        Duplicate(qv, first + (int)row + 1, full);
        if (uniform) {
          Duplicate(rv, rule, full);
          Duplicate(upper,
                    rule == 0   ? first + (int)row + 1
                    : rule == 1 ? end
                                : start,
                    full);
        } else {
          LoadAlign<int, LoadDist::DIST_BRC_B32>(rv, rules + row);
          LoadAlign<int, LoadDist::DIST_BRC_B32>(upper, starts + row);
          LoadAlign<int, LoadDist::DIST_BRC_B32>(endv, ends + row);
          CompareScalar<int, AscendC::CMPMODE::EQ>(is0, rv, 0, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(is1, rv, 1, full);
          Select(upper, endv, upper, is1);
          Select(upper, qv, upper, is0);
        }
        CompareScalar<int, AscendC::CMPMODE::EQ>(is2, rv, 2, full);
      }
      LoadAlign(sb, score + row * 512 + 0);
      Cast<float, bfloat16_t, up0>(s0, sb, full16);
      Cast<float, bfloat16_t, up1>(s1, sb, full16);
      if constexpr (!SCALED) Muls(s0, s0, scale, full);
      if constexpr (!SCALED) Muls(s1, s1, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full0) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 0)))) {
          Adds(ie, idxBase, ks0, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (!GUARD_DIAGONAL || (ks0 < first + 64 && ks0 + kn0 > first)) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks0 + kn0, full);
          MaskAnd(keep, keep, tail, full);
          Select(s0, s0, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks0 + kn0, full);
          MaskAnd(keep, keep, tail, full);
          Select(s1, s1, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 128);
      Cast<float, bfloat16_t, up0>(s2, sb, full16);
      Cast<float, bfloat16_t, up1>(s3, sb, full16);
      if constexpr (!SCALED) Muls(s2, s2, scale, full);
      if constexpr (!SCALED) Muls(s3, s3, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full1) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 1)))) {
          Adds(ie, idxBase, ks1, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (!GUARD_DIAGONAL || (ks1 < first + 64 && ks1 + kn1 > first)) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks1 + kn1, full);
          MaskAnd(keep, keep, tail, full);
          Select(s2, s2, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks1 + kn1, full);
          MaskAnd(keep, keep, tail, full);
          Select(s3, s3, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 256);
      Cast<float, bfloat16_t, up0>(s4, sb, full16);
      Cast<float, bfloat16_t, up1>(s5, sb, full16);
      if constexpr (!SCALED) Muls(s4, s4, scale, full);
      if constexpr (!SCALED) Muls(s5, s5, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full2) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 2)))) {
          Adds(ie, idxBase, ks2, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (!GUARD_DIAGONAL || (ks2 < first + 64 && ks2 + kn2 > first)) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks2 + kn2, full);
          MaskAnd(keep, keep, tail, full);
          Select(s4, s4, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks2 + kn2, full);
          MaskAnd(keep, keep, tail, full);
          Select(s5, s5, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 384);
      Cast<float, bfloat16_t, up0>(s6, sb, full16);
      Cast<float, bfloat16_t, up1>(s7, sb, full16);
      if constexpr (!SCALED) Muls(s6, s6, scale, full);
      if constexpr (!SCALED) Muls(s7, s7, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full3) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 3)))) {
          Adds(ie, idxBase, ks3, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (!GUARD_DIAGONAL || (ks3 < first + 64 && ks3 + kn3 > first)) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks3 + kn3, full);
          MaskAnd(keep, keep, tail, full);
          Select(s6, s6, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks3 + kn3, full);
          MaskAnd(keep, keep, tail, full);
          Select(s7, s7, neg, keep);
        }
      }
      Max(rs, s0, s1, full);
      Max(tmp, s2, s3, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s4, s5, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s6, s7, full);
      Max(rs, rs, tmp, full);
      ReduceMax(rs, rs, full);
      Duplicate<float, HighLowPart::LOWEST>(newm, rs, full);
      Max(newm, newm, oldm, full);
      FusedExpSub(s0, s0, newm, full);
      FusedExpSub(s1, s1, newm, full);
      FusedExpSub(s2, s2, newm, full);
      FusedExpSub(s3, s3, newm, full);
      FusedExpSub(s4, s4, newm, full);
      FusedExpSub(s5, s5, newm, full);
      FusedExpSub(s6, s6, newm, full);
      FusedExpSub(s7, s7, newm, full);
      Add(rs, s0, s1, full);
      Add(tmp, s2, s3, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s4, s5, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s6, s7, full);
      Add(rs, rs, tmp, full);
      ReduceSum(rs, rs, full);

      Cast<bfloat16_t, float, zero>(b0, s0, full);
      Cast<bfloat16_t, float, one>(b1, s1, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 0, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s2, full);
      Cast<bfloat16_t, float, one>(b1, s3, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 1 * PITCH * 128, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s4, full);
      Cast<bfloat16_t, float, one>(b1, s5, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 2 * PITCH * 128, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s6, full);
      Cast<bfloat16_t, float, one>(b1, s7, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 3 * PITCH * 128, b, PITCH, full16);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(mxout, newm, mpack, 1);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(
          alphaout, rs, apack, 1);
    }
    {
      const uint16_t row = r + 1;
      LoadAlign<float, LoadDist::DIST_BRC_B32>(oldm, mx + row);
      if constexpr (ANY_MASK) {
        Duplicate(qv, first + (int)row + 1, full);
        if (uniform) {
          Duplicate(rv, rule, full);
          Duplicate(upper,
                    rule == 0   ? first + (int)row + 1
                    : rule == 1 ? end
                                : start,
                    full);
        } else {
          LoadAlign<int, LoadDist::DIST_BRC_B32>(rv, rules + row);
          LoadAlign<int, LoadDist::DIST_BRC_B32>(upper, starts + row);
          LoadAlign<int, LoadDist::DIST_BRC_B32>(endv, ends + row);
          CompareScalar<int, AscendC::CMPMODE::EQ>(is0, rv, 0, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(is1, rv, 1, full);
          Select(upper, endv, upper, is1);
          Select(upper, qv, upper, is0);
        }
        CompareScalar<int, AscendC::CMPMODE::EQ>(is2, rv, 2, full);
      }
      LoadAlign(sb, score + row * 512 + 0);
      Cast<float, bfloat16_t, up0>(s0, sb, full16);
      Cast<float, bfloat16_t, up1>(s1, sb, full16);
      if constexpr (!SCALED) Muls(s0, s0, scale, full);
      if constexpr (!SCALED) Muls(s1, s1, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full0) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 0)))) {
          Adds(ie, idxBase, ks0, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (!GUARD_DIAGONAL || (ks0 < first + 64 && ks0 + kn0 > first)) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks0 + kn0, full);
          MaskAnd(keep, keep, tail, full);
          Select(s0, s0, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks0 + kn0, full);
          MaskAnd(keep, keep, tail, full);
          Select(s1, s1, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 128);
      Cast<float, bfloat16_t, up0>(s2, sb, full16);
      Cast<float, bfloat16_t, up1>(s3, sb, full16);
      if constexpr (!SCALED) Muls(s2, s2, scale, full);
      if constexpr (!SCALED) Muls(s3, s3, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full1) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 1)))) {
          Adds(ie, idxBase, ks1, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (!GUARD_DIAGONAL || (ks1 < first + 64 && ks1 + kn1 > first)) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks1 + kn1, full);
          MaskAnd(keep, keep, tail, full);
          Select(s2, s2, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks1 + kn1, full);
          MaskAnd(keep, keep, tail, full);
          Select(s3, s3, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 256);
      Cast<float, bfloat16_t, up0>(s4, sb, full16);
      Cast<float, bfloat16_t, up1>(s5, sb, full16);
      if constexpr (!SCALED) Muls(s4, s4, scale, full);
      if constexpr (!SCALED) Muls(s5, s5, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full2) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 2)))) {
          Adds(ie, idxBase, ks2, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (!GUARD_DIAGONAL || (ks2 < first + 64 && ks2 + kn2 > first)) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks2 + kn2, full);
          MaskAnd(keep, keep, tail, full);
          Select(s4, s4, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks2 + kn2, full);
          MaskAnd(keep, keep, tail, full);
          Select(s5, s5, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 384);
      Cast<float, bfloat16_t, up0>(s6, sb, full16);
      Cast<float, bfloat16_t, up1>(s7, sb, full16);
      if constexpr (!SCALED) Muls(s6, s6, scale, full);
      if constexpr (!SCALED) Muls(s7, s7, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full3) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 3)))) {
          Adds(ie, idxBase, ks3, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);
          if (!GUARD_DIAGONAL || (ks3 < first + 64 && ks3 + kn3 > first)) {
            CompareScalar<int, AscendC::CMPMODE::EQ>(
                diag, ie, first + (int)row, full);
            MaskAnd(diag, diag, is2, full);
            MaskOr(keep, keep, diag, full);
          }
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, ie, ks3 + kn3, full);
          MaskAnd(keep, keep, tail, full);
          Select(s6, s6, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          CompareScalar<int, AscendC::CMPMODE::EQ>(
              diag, io, first + (int)row, full);
          MaskAnd(diag, diag, is2, full);
          MaskOr(keep, keep, diag, full);
          CompareScalar<int, AscendC::CMPMODE::LT>(tail, io, ks3 + kn3, full);
          MaskAnd(keep, keep, tail, full);
          Select(s7, s7, neg, keep);
        }
      }
      Max(rs, s0, s1, full);
      Max(tmp, s2, s3, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s4, s5, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s6, s7, full);
      Max(rs, rs, tmp, full);
      ReduceMax(rs, rs, full);
      Duplicate<float, HighLowPart::LOWEST>(newm, rs, full);
      Max(newm, newm, oldm, full);
      FusedExpSub(s0, s0, newm, full);
      FusedExpSub(s1, s1, newm, full);
      FusedExpSub(s2, s2, newm, full);
      FusedExpSub(s3, s3, newm, full);
      FusedExpSub(s4, s4, newm, full);
      FusedExpSub(s5, s5, newm, full);
      FusedExpSub(s6, s6, newm, full);
      FusedExpSub(s7, s7, newm, full);
      Add(rs, s0, s1, full);
      Add(tmp, s2, s3, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s4, s5, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s6, s7, full);
      Add(rs, rs, tmp, full);
      ReduceSum(rs, rs, full);

      Cast<bfloat16_t, float, zero>(b0, s0, full);
      Cast<bfloat16_t, float, one>(b1, s1, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 0, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s2, full);
      Cast<bfloat16_t, float, one>(b1, s3, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 1 * PITCH * 128, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s4, full);
      Cast<bfloat16_t, float, one>(b1, s5, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 2 * PITCH * 128, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s6, full);
      Cast<bfloat16_t, float, one>(b1, s7, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 3 * PITCH * 128, b, PITCH, full16);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(mxout, newm, mpack, 1);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(
          alphaout, rs, apack, 1);
    }
  }
  StoreUnAlignPost(mxout, mpack, 0);
  StoreUnAlignPost(alphaout, apack, 0);
}

template <bool ANY_MASK,
          int STATIC_MASK = -1,
          bool GUARD_DIAGONAL = true,
          bool SCALED = false,
          int PITCH = 64>
CATLASS_DEVICE_SIMD_VF void SaraWideSoftmaxBf16Causal(
    __ubuf__ bfloat16_t* __restrict__ score,
    __ubuf__ float* __restrict__ mx,
    __ubuf__ float* __restrict__ sum,
    __ubuf__ float* __restrict__ alpha,
    __ubuf__ bfloat16_t* __restrict__ ph,
    __ubuf__ bfloat16_t* __restrict__ pl,
    bool accurate,
    float scale,
    __ubuf__ int* rules,
    __ubuf__ int* starts,
    __ubuf__ int* ends,
    bool uniform,
    int rule,
    int start,
    int end,
    int first,
    bool full0,
    int ks0,
    int kn0,
    bool full1,
    int ks1,
    int kn1,
    bool full2,
    int ks2,
    int kn2,
    bool full3,
    int ks3,
    int kn3,
    __ubuf__ float* now,
    int rows = 64) {
  using namespace AscendC::MicroAPI;
  constexpr static CastTrait zero = {RegLayout::ZERO,
                                     SatMode::SAT,
                                     MaskMergeMode::ZEROING,
                                     AscendC::RoundMode::CAST_RINT};
  constexpr static CastTrait one = {RegLayout::ONE,
                                    SatMode::SAT,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::CAST_RINT};
  constexpr static CastTrait up0 = {RegLayout::ZERO,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  constexpr static CastTrait up1 = {RegLayout::ONE,
                                    SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
  RegTensor<float> s0, s1, s2, s3, s4, s5, s6, s7, oldm, newm, rs, tmp, h0, h1,
      neg;
  RegTensor<int> idxBase, ie, io, rv, upper, endv, qv;
  RegTensor<bfloat16_t> b0, b1, b, sb;
  auto full = CreateMask<float, MaskPattern::ALL>();
  auto full16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
  MaskReg is0, is1, is2, keep, diag, tail;
  if constexpr (ANY_MASK) {
    Arange(idxBase, 0);
    Muls(idxBase, idxBase, 2, full);
    Duplicate(neg, -CUDART_INF_F, full);
  }
  UnalignReg mpack, apack;
  auto mxout = now;
  auto alphaout = alpha;
  for (uint16_t r = 0; r < rows; r += 2) {
    {
      const uint16_t row = r;
      LoadAlign<float, LoadDist::DIST_BRC_B32>(oldm, mx + row);
      if constexpr (ANY_MASK) {
        Duplicate(upper, first + (int)row + 1, full);
      }
      LoadAlign(sb, score + row * 512 + 0);
      Cast<float, bfloat16_t, up0>(s0, sb, full16);
      Cast<float, bfloat16_t, up1>(s1, sb, full16);
      if constexpr (!SCALED) Muls(s0, s0, scale, full);
      if constexpr (!SCALED) Muls(s1, s1, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full0) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 0)))) {
          Adds(ie, idxBase, ks0, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);

          Select(s0, s0, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          Select(s1, s1, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 128);
      Cast<float, bfloat16_t, up0>(s2, sb, full16);
      Cast<float, bfloat16_t, up1>(s3, sb, full16);
      if constexpr (!SCALED) Muls(s2, s2, scale, full);
      if constexpr (!SCALED) Muls(s3, s3, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full1) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 1)))) {
          Adds(ie, idxBase, ks1, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);

          Select(s2, s2, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          Select(s3, s3, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 256);
      Cast<float, bfloat16_t, up0>(s4, sb, full16);
      Cast<float, bfloat16_t, up1>(s5, sb, full16);
      if constexpr (!SCALED) Muls(s4, s4, scale, full);
      if constexpr (!SCALED) Muls(s5, s5, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full2) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 2)))) {
          Adds(ie, idxBase, ks2, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);

          Select(s4, s4, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          Select(s5, s5, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 384);
      Cast<float, bfloat16_t, up0>(s6, sb, full16);
      Cast<float, bfloat16_t, up1>(s7, sb, full16);
      if constexpr (!SCALED) Muls(s6, s6, scale, full);
      if constexpr (!SCALED) Muls(s7, s7, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full3) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 3)))) {
          Adds(ie, idxBase, ks3, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);

          Select(s6, s6, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          Select(s7, s7, neg, keep);
        }
      }
      Max(rs, s0, s1, full);
      Max(tmp, s2, s3, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s4, s5, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s6, s7, full);
      Max(rs, rs, tmp, full);
      ReduceMax(rs, rs, full);
      Duplicate<float, HighLowPart::LOWEST>(newm, rs, full);
      Max(newm, newm, oldm, full);
      FusedExpSub(s0, s0, newm, full);
      FusedExpSub(s1, s1, newm, full);
      FusedExpSub(s2, s2, newm, full);
      FusedExpSub(s3, s3, newm, full);
      FusedExpSub(s4, s4, newm, full);
      FusedExpSub(s5, s5, newm, full);
      FusedExpSub(s6, s6, newm, full);
      FusedExpSub(s7, s7, newm, full);
      Add(rs, s0, s1, full);
      Add(tmp, s2, s3, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s4, s5, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s6, s7, full);
      Add(rs, rs, tmp, full);
      ReduceSum(rs, rs, full);

      Cast<bfloat16_t, float, zero>(b0, s0, full);
      Cast<bfloat16_t, float, one>(b1, s1, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 0, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s2, full);
      Cast<bfloat16_t, float, one>(b1, s3, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 1 * PITCH * 128, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s4, full);
      Cast<bfloat16_t, float, one>(b1, s5, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 2 * PITCH * 128, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s6, full);
      Cast<bfloat16_t, float, one>(b1, s7, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 3 * PITCH * 128, b, PITCH, full16);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(mxout, newm, mpack, 1);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(
          alphaout, rs, apack, 1);
    }
    {
      const uint16_t row = r + 1;
      LoadAlign<float, LoadDist::DIST_BRC_B32>(oldm, mx + row);
      if constexpr (ANY_MASK) {
        Duplicate(upper, first + (int)row + 1, full);
      }
      LoadAlign(sb, score + row * 512 + 0);
      Cast<float, bfloat16_t, up0>(s0, sb, full16);
      Cast<float, bfloat16_t, up1>(s1, sb, full16);
      if constexpr (!SCALED) Muls(s0, s0, scale, full);
      if constexpr (!SCALED) Muls(s1, s1, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full0) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 0)))) {
          Adds(ie, idxBase, ks0, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);

          Select(s0, s0, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          Select(s1, s1, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 128);
      Cast<float, bfloat16_t, up0>(s2, sb, full16);
      Cast<float, bfloat16_t, up1>(s3, sb, full16);
      if constexpr (!SCALED) Muls(s2, s2, scale, full);
      if constexpr (!SCALED) Muls(s3, s3, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full1) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 1)))) {
          Adds(ie, idxBase, ks1, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);

          Select(s2, s2, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          Select(s3, s3, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 256);
      Cast<float, bfloat16_t, up0>(s4, sb, full16);
      Cast<float, bfloat16_t, up1>(s5, sb, full16);
      if constexpr (!SCALED) Muls(s4, s4, scale, full);
      if constexpr (!SCALED) Muls(s5, s5, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full2) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 2)))) {
          Adds(ie, idxBase, ks2, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);

          Select(s4, s4, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          Select(s5, s5, neg, keep);
        }
      }
      LoadAlign(sb, score + row * 512 + 384);
      Cast<float, bfloat16_t, up0>(s6, sb, full16);
      Cast<float, bfloat16_t, up1>(s7, sb, full16);
      if constexpr (!SCALED) Muls(s6, s6, scale, full);
      if constexpr (!SCALED) Muls(s7, s7, scale, full);
      if constexpr (ANY_MASK) {
        if ((STATIC_MASK < 0 && !full3) ||
            (STATIC_MASK >= 0 && (STATIC_MASK & (1 << 3)))) {
          Adds(ie, idxBase, ks3, full);
          Adds(io, ie, 1, full);
          Compare<int, AscendC::CMPMODE::LT>(keep, ie, upper, full);

          Select(s6, s6, neg, keep);
          Compare<int, AscendC::CMPMODE::LT>(keep, io, upper, full);
          Select(s7, s7, neg, keep);
        }
      }
      Max(rs, s0, s1, full);
      Max(tmp, s2, s3, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s4, s5, full);
      Max(rs, rs, tmp, full);
      Max(tmp, s6, s7, full);
      Max(rs, rs, tmp, full);
      ReduceMax(rs, rs, full);
      Duplicate<float, HighLowPart::LOWEST>(newm, rs, full);
      Max(newm, newm, oldm, full);
      FusedExpSub(s0, s0, newm, full);
      FusedExpSub(s1, s1, newm, full);
      FusedExpSub(s2, s2, newm, full);
      FusedExpSub(s3, s3, newm, full);
      FusedExpSub(s4, s4, newm, full);
      FusedExpSub(s5, s5, newm, full);
      FusedExpSub(s6, s6, newm, full);
      FusedExpSub(s7, s7, newm, full);
      Add(rs, s0, s1, full);
      Add(tmp, s2, s3, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s4, s5, full);
      Add(rs, rs, tmp, full);
      Add(tmp, s6, s7, full);
      Add(rs, rs, tmp, full);
      ReduceSum(rs, rs, full);

      Cast<bfloat16_t, float, zero>(b0, s0, full);
      Cast<bfloat16_t, float, one>(b1, s1, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 0, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s2, full);
      Cast<bfloat16_t, float, one>(b1, s3, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 1 * PITCH * 128, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s4, full);
      Cast<bfloat16_t, float, one>(b1, s5, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 2 * PITCH * 128, b, PITCH, full16);

      Cast<bfloat16_t, float, zero>(b0, s6, full);
      Cast<bfloat16_t, float, one>(b1, s7, full);
      Or((RegTensor<uint16_t>&)b,
         (RegTensor<uint16_t>&)b0,
         (RegTensor<uint16_t>&)b1,
         full16);
      StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
          ph + row * 16 + 3 * PITCH * 128, b, PITCH, full16);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(mxout, newm, mpack, 1);

      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(
          alphaout, rs, apack, 1);
    }
  }
  StoreUnAlignPost(mxout, mpack, 0);
  StoreUnAlignPost(alphaout, apack, 0);
}

template <bool ANY_MASK,
          int STATIC_MASK = -1,
          bool GUARD_DIAGONAL = true,
          bool SCALED = false,
          int PITCH = 64>
__aicore__ inline void SaraWideSoftmaxBf16(
    __ubuf__ bfloat16_t* __restrict__ score,
    __ubuf__ float* __restrict__ mx,
    __ubuf__ float* __restrict__ sum,
    __ubuf__ float* __restrict__ alpha,
    __ubuf__ bfloat16_t* __restrict__ ph,
    __ubuf__ bfloat16_t* __restrict__ pl,
    bool accurate,
    float scale,
    __ubuf__ int* rules,
    __ubuf__ int* starts,
    __ubuf__ int* ends,
    bool uniform,
    int rule,
    int start,
    int end,
    int first,
    bool full0,
    int ks0,
    int kn0,
    bool full1,
    int ks1,
    int kn1,
    bool full2,
    int ks2,
    int kn2,
    bool full3,
    int ks3,
    int kn3,
    __ubuf__ float* now,
    int rows = 64) {
  if constexpr (ANY_MASK) {
    if (uniform && rule == 0) {
      SaraWideSoftmaxBf16Causal<ANY_MASK,
                                STATIC_MASK,
                                GUARD_DIAGONAL,
                                SCALED,
                                PITCH>(score,
                                       mx,
                                       sum,
                                       alpha,
                                       ph,
                                       pl,
                                       accurate,
                                       scale,
                                       rules,
                                       starts,
                                       ends,
                                       uniform,
                                       rule,
                                       start,
                                       end,
                                       first,
                                       full0,
                                       ks0,
                                       kn0,
                                       full1,
                                       ks1,
                                       kn1,
                                       full2,
                                       ks2,
                                       kn2,
                                       full3,
                                       ks3,
                                       kn3,
                                       now,
                                       rows);
      return;
    }
  }
  SaraWideSoftmaxBf16General<ANY_MASK,
                             STATIC_MASK,
                             GUARD_DIAGONAL,
                             SCALED,
                             PITCH>(score,
                                    mx,
                                    sum,
                                    alpha,
                                    ph,
                                    pl,
                                    accurate,
                                    scale,
                                    rules,
                                    starts,
                                    ends,
                                    uniform,
                                    rule,
                                    start,
                                    end,
                                    first,
                                    full0,
                                    ks0,
                                    kn0,
                                    full1,
                                    ks1,
                                    kn1,
                                    full2,
                                    ks2,
                                    kn2,
                                    full3,
                                    ks3,
                                    kn3,
                                    now,
                                    rows);
}

#endif  // SARA_STREAM_SOFTMAX_H
