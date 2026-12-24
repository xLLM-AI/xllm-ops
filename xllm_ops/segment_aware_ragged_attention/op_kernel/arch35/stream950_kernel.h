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

#ifndef SARA_STREAM950_KERNEL_H
#define SARA_STREAM950_KERNEL_H

#include "prefix_stream_kernel.h"

// Default-scale tiles use hardware unit flags; the accurate path retains
// the software M/FIX ownership events.
template <typename T, bool UNIT>
__aicore__ inline void SaraUnitFixToUb(const AscendC::LocalTensor<T>& dst,
                                       const AscendC::LocalTensor<float>& src,
                                       int stride,
                                       int cols,
                                       int rows = 128) {
  AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> p;
  p.nSize = cols;
  p.mSize = rows;
  p.srcStride = rows;
  p.dstStride = stride;
  p.quantPre = AscendC::IsSameType<T, float>::value  ? QuantMode_t::NoQuant
               : AscendC::IsSameType<T, half>::value ? QuantMode_t::F322F16
                                                     : QuantMode_t::F322BF16;
  p.reluEn = false;
  p.unitFlag = UNIT ? 3 : 0;
  p.dualDstCtl = 0;
  p.subBlockId = false;
  if constexpr (AscendC::IsSameType<T, float>::value) {
    p.dualDstCtl = rows == 128 ? 1 : 0;
    AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src, p);
  } else {
    if (rows == 128) {
      p.mSize = 64;
      AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src, p);
      p.subBlockId = true;
      AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src[1024], p);
    } else {
      AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src, p);
    }
  }
}

template <typename T, bool UNIT>
__aicore__ inline void SaraScaledScoreFixToUb(
    const AscendC::LocalTensor<T>& dst,
    const AscendC::LocalTensor<float>& src,
    int stride,
    int cols,
    int rows = 128) {
  AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> p;
  p.nSize = cols;
  p.mSize = rows;
  p.srcStride = rows;
  p.dstStride = stride;
  p.quantPre = QuantMode_t::QF322F16_PRE;
  p.deqScalar = 0x3db504f3ULL;
  p.reluEn = false;
  p.unitFlag = UNIT ? 3 : 0;
  p.dualDstCtl = 0;
  p.subBlockId = false;
  if constexpr (AscendC::IsSameType<T, float>::value) {
    p.dualDstCtl = rows == 128 ? 1 : 0;
    AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src, p);
  } else {
    if (rows == 128) {
      p.mSize = 64;
      AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src, p);
      p.subBlockId = true;
      AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src[1024], p);
    } else {
      AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src, p);
    }
  }
}

// Materialize only the non-full score bands before the fused softmax.
template <int N>
CATLASS_DEVICE_SIMD_VF void SaraMaskMixedScoresVf(__ubuf__ float* score,
                                                  __ubuf__ int* rules,
                                                  __ubuf__ int* starts,
                                                  __ubuf__ int* ends,
                                                  int first,
                                                  int bits,
                                                  int ks0,
                                                  int kn0,
                                                  int ks1,
                                                  int kn1,
                                                  int ks2,
                                                  int kn2,
                                                  int ks3,
                                                  int kn3) {
  using namespace AscendC::MicroAPI;
  auto all = CreateMask<float, MaskPattern::ALL>();
  RegTensor<int> base, i0, i1, rv, upper, endv, qv;
  RegTensor<float> in0, in1, out0, out1, neg;
  MaskReg r0, r1, r2, keep, diag, tail;
  Arange(base, 0);
  Duplicate(neg, -1.e30f, all);
  for (uint16_t h = 0; h < N / 128; ++h) {
    if (bits & (1 << h)) {
      int ks = h == 0 ? ks0 : h == 1 ? ks1 : h == 2 ? ks2 : ks3;
      int kn = h == 0 ? kn0 : h == 1 ? kn1 : h == 2 ? kn2 : kn3;
      Adds(i0, base, ks, all);
      Adds(i1, i0, 64, all);
      for (uint16_t row = 0; row < 64; ++row) {
        LoadAlign<int, LoadDist::DIST_BRC_B32>(rv, rules + row);
        LoadAlign<int, LoadDist::DIST_BRC_B32>(upper, starts + row);
        LoadAlign<int, LoadDist::DIST_BRC_B32>(endv, ends + row);
        Duplicate(qv, first + (int)row + 1, all);
        CompareScalar<int, AscendC::CMPMODE::EQ>(r0, rv, 0, all);
        CompareScalar<int, AscendC::CMPMODE::EQ>(r1, rv, 1, all);
        CompareScalar<int, AscendC::CMPMODE::EQ>(r2, rv, 2, all);
        Select(upper, endv, upper, r1);
        Select(upper, qv, upper, r0);
        LoadAlign(in0, score + row * N + h * 128);
        LoadAlign(in1, score + row * N + h * 128 + 64);
#define SARA_MASK_HALF(IDX, OUT, IN)                                          \
  Compare<int, AscendC::CMPMODE::LT>(keep, IDX, upper, all);                  \
  CompareScalar<int, AscendC::CMPMODE::EQ>(diag, IDX, first + (int)row, all); \
  MaskAnd(diag, diag, r2, all);                                               \
  MaskOr(keep, keep, diag, all);                                              \
  CompareScalar<int, AscendC::CMPMODE::LT>(tail, IDX, ks + kn, all);          \
  MaskAnd(keep, keep, tail, all);                                             \
  Select(OUT, IN, neg, keep)
        SARA_MASK_HALF(i0, out0, in0);
        SARA_MASK_HALF(i1, out1, in1);
#undef SARA_MASK_HALF
        StoreAlign(score + row * N + h * 128, out0, all);
        StoreAlign(score + row * N + h * 128 + 64, out1, all);
      }
    }
  }
  LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

__aicore__ inline void SaraMaskMixedScores(
    const AscendC::LocalTensor<float>& scores,
    const AscendC::LocalTensor<int>& rules,
    const AscendC::LocalTensor<int>& starts,
    const AscendC::LocalTensor<int>& ends,
    int first,
    int pages,
    const int* ks,
    const int* kn,
    float scale,
    int bits) {
  using namespace AscendC;
  SetFlag<HardEvent::V_S>(0);
  WaitFlag<HardEvent::V_S>(0);
  SetMaskNorm();
  SetVectorMask<uint8_t>(0, ~0ULL);
  Muls(scores, scores, scale, 64 * pages * 128);
  PipeBarrier<PIPE_V>();
#define SARA_MIXED_VF(N, K2, L2, K3, L3)                         \
  SaraMaskMixedScoresVf<N>((__ubuf__ float*)scores.GetPhyAddr(), \
                           (__ubuf__ int*)rules.GetPhyAddr(),    \
                           (__ubuf__ int*)starts.GetPhyAddr(),   \
                           (__ubuf__ int*)ends.GetPhyAddr(),     \
                           first,                                \
                           bits,                                 \
                           ks[0],                                \
                           kn[0],                                \
                           ks[1],                                \
                           kn[1],                                \
                           K2,                                   \
                           L2,                                   \
                           K3,                                   \
                           L3)
  if (pages == 2)
    SARA_MIXED_VF(256, 0, 0, 0, 0);
  else
    SARA_MIXED_VF(512, ks[2], kn[2], ks[3], kn[3]);
#undef SARA_MIXED_VF
  PipeBarrier<PIPE_V>();
}
template <int N>
CATLASS_DEVICE_SIMD_VF void SaraMaskMixedScoresStreamVf(__ubuf__ float* score,
                                                        __ubuf__ int* rules,
                                                        __ubuf__ int* starts,
                                                        __ubuf__ int* ends,
                                                        int first,
                                                        int bits,
                                                        int ks0,
                                                        int kn0,
                                                        int ks1,
                                                        int kn1,
                                                        int ks2,
                                                        int kn2,
                                                        int ks3,
                                                        int kn3) {
  using namespace AscendC::MicroAPI;
  auto all = CreateMask<float, MaskPattern::ALL>();
  RegTensor<int> base, i0, i1, rv, upper, endv, qv;
  RegTensor<float> in0, in1, out0, out1, neg;
  MaskReg r0, r1, r2, keep, diag, tail;
  Arange(base, 0);
  Duplicate(neg, -1.e30f, all);
  for (uint16_t row = 0; row < 64; ++row) {
    LoadAlign<int, LoadDist::DIST_BRC_B32>(rv, rules + row);
    LoadAlign<int, LoadDist::DIST_BRC_B32>(upper, starts + row);
    LoadAlign<int, LoadDist::DIST_BRC_B32>(endv, ends + row);
    Duplicate(qv, first + (int)row + 1, all);
    CompareScalar<int, AscendC::CMPMODE::EQ>(r0, rv, 0, all);
    CompareScalar<int, AscendC::CMPMODE::EQ>(r1, rv, 1, all);
    CompareScalar<int, AscendC::CMPMODE::EQ>(r2, rv, 2, all);
    Select(upper, endv, upper, r1);
    Select(upper, qv, upper, r0);
    if (bits & 1) {
      int ks = ks0, kn = kn0;
      Adds(i0, base, ks, all);
      Adds(i1, i0, 64, all);
      LoadAlign(in0, score + row * N + 0 * 128);
      LoadAlign(in1, score + row * N + 0 * 128 + 64);
      Compare<int, AscendC::CMPMODE::LT>(keep, i0, upper, all);
      CompareScalar<int, AscendC::CMPMODE::EQ>(diag, i0, first + (int)row, all);
      MaskAnd(diag, diag, r2, all);
      MaskOr(keep, keep, diag, all);
      CompareScalar<int, AscendC::CMPMODE::LT>(tail, i0, ks + kn, all);
      MaskAnd(keep, keep, tail, all);
      Select(out0, in0, neg, keep);
      Compare<int, AscendC::CMPMODE::LT>(keep, i1, upper, all);
      CompareScalar<int, AscendC::CMPMODE::EQ>(diag, i1, first + (int)row, all);
      MaskAnd(diag, diag, r2, all);
      MaskOr(keep, keep, diag, all);
      CompareScalar<int, AscendC::CMPMODE::LT>(tail, i1, ks + kn, all);
      MaskAnd(keep, keep, tail, all);
      Select(out1, in1, neg, keep);
      StoreAlign(score + row * N + 0 * 128, out0, all);
      StoreAlign(score + row * N + 0 * 128 + 64, out1, all);
    }
    if (bits & 2) {
      int ks = ks1, kn = kn1;
      Adds(i0, base, ks, all);
      Adds(i1, i0, 64, all);
      LoadAlign(in0, score + row * N + 1 * 128);
      LoadAlign(in1, score + row * N + 1 * 128 + 64);
      Compare<int, AscendC::CMPMODE::LT>(keep, i0, upper, all);
      CompareScalar<int, AscendC::CMPMODE::EQ>(diag, i0, first + (int)row, all);
      MaskAnd(diag, diag, r2, all);
      MaskOr(keep, keep, diag, all);
      CompareScalar<int, AscendC::CMPMODE::LT>(tail, i0, ks + kn, all);
      MaskAnd(keep, keep, tail, all);
      Select(out0, in0, neg, keep);
      Compare<int, AscendC::CMPMODE::LT>(keep, i1, upper, all);
      CompareScalar<int, AscendC::CMPMODE::EQ>(diag, i1, first + (int)row, all);
      MaskAnd(diag, diag, r2, all);
      MaskOr(keep, keep, diag, all);
      CompareScalar<int, AscendC::CMPMODE::LT>(tail, i1, ks + kn, all);
      MaskAnd(keep, keep, tail, all);
      Select(out1, in1, neg, keep);
      StoreAlign(score + row * N + 1 * 128, out0, all);
      StoreAlign(score + row * N + 1 * 128 + 64, out1, all);
    }
    if constexpr (N >= 512) {
      if (bits & 4) {
        int ks = ks2, kn = kn2;
        Adds(i0, base, ks, all);
        Adds(i1, i0, 64, all);
        LoadAlign(in0, score + row * N + 2 * 128);
        LoadAlign(in1, score + row * N + 2 * 128 + 64);
        Compare<int, AscendC::CMPMODE::LT>(keep, i0, upper, all);
        CompareScalar<int, AscendC::CMPMODE::EQ>(
            diag, i0, first + (int)row, all);
        MaskAnd(diag, diag, r2, all);
        MaskOr(keep, keep, diag, all);
        CompareScalar<int, AscendC::CMPMODE::LT>(tail, i0, ks + kn, all);
        MaskAnd(keep, keep, tail, all);
        Select(out0, in0, neg, keep);
        Compare<int, AscendC::CMPMODE::LT>(keep, i1, upper, all);
        CompareScalar<int, AscendC::CMPMODE::EQ>(
            diag, i1, first + (int)row, all);
        MaskAnd(diag, diag, r2, all);
        MaskOr(keep, keep, diag, all);
        CompareScalar<int, AscendC::CMPMODE::LT>(tail, i1, ks + kn, all);
        MaskAnd(keep, keep, tail, all);
        Select(out1, in1, neg, keep);
        StoreAlign(score + row * N + 2 * 128, out0, all);
        StoreAlign(score + row * N + 2 * 128 + 64, out1, all);
      }
    }
    if constexpr (N >= 512) {
      if (bits & 8) {
        int ks = ks3, kn = kn3;
        Adds(i0, base, ks, all);
        Adds(i1, i0, 64, all);
        LoadAlign(in0, score + row * N + 3 * 128);
        LoadAlign(in1, score + row * N + 3 * 128 + 64);
        Compare<int, AscendC::CMPMODE::LT>(keep, i0, upper, all);
        CompareScalar<int, AscendC::CMPMODE::EQ>(
            diag, i0, first + (int)row, all);
        MaskAnd(diag, diag, r2, all);
        MaskOr(keep, keep, diag, all);
        CompareScalar<int, AscendC::CMPMODE::LT>(tail, i0, ks + kn, all);
        MaskAnd(keep, keep, tail, all);
        Select(out0, in0, neg, keep);
        Compare<int, AscendC::CMPMODE::LT>(keep, i1, upper, all);
        CompareScalar<int, AscendC::CMPMODE::EQ>(
            diag, i1, first + (int)row, all);
        MaskAnd(diag, diag, r2, all);
        MaskOr(keep, keep, diag, all);
        CompareScalar<int, AscendC::CMPMODE::LT>(tail, i1, ks + kn, all);
        MaskAnd(keep, keep, tail, all);
        Select(out1, in1, neg, keep);
        StoreAlign(score + row * N + 3 * 128, out0, all);
        StoreAlign(score + row * N + 3 * 128 + 64, out1, all);
      }
    }
  }
  LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

__aicore__ inline void SaraMaskMixedScoresStream(
    const AscendC::LocalTensor<float>& scores,
    const AscendC::LocalTensor<int>& rules,
    const AscendC::LocalTensor<int>& starts,
    const AscendC::LocalTensor<int>& ends,
    int first,
    int pages,
    const int* ks,
    const int* kn,
    float scale,
    int bits) {
  using namespace AscendC;
  SetFlag<HardEvent::V_S>(0);
  WaitFlag<HardEvent::V_S>(0);
  SetMaskNorm();
  SetVectorMask<uint8_t>(0, ~0ULL);
  Muls(scores, scores, scale, 64 * pages * 128);
  PipeBarrier<PIPE_V>();
#define SARA_MIXED_VF(N, K2, L2, K3, L3)                               \
  SaraMaskMixedScoresStreamVf<N>((__ubuf__ float*)scores.GetPhyAddr(), \
                                 (__ubuf__ int*)rules.GetPhyAddr(),    \
                                 (__ubuf__ int*)starts.GetPhyAddr(),   \
                                 (__ubuf__ int*)ends.GetPhyAddr(),     \
                                 first,                                \
                                 bits,                                 \
                                 ks[0],                                \
                                 kn[0],                                \
                                 ks[1],                                \
                                 kn[1],                                \
                                 K2,                                   \
                                 L2,                                   \
                                 K3,                                   \
                                 L3)
  if (pages == 2)
    SARA_MIXED_VF(256, 0, 0, 0, 0);
  else
    SARA_MIXED_VF(512, ks[2], kn[2], ks[3], kn[3]);
#undef SARA_MIXED_VF
  PipeBarrier<PIPE_V>();
}
// Materialize only the non-full score bands before the fused softmax.
template <int N>
CATLASS_DEVICE_SIMD_VF void SaraMaskMixedBf16StreamVf(__ubuf__ half* score,
                                                      __ubuf__ int* rules,
                                                      __ubuf__ int* starts,
                                                      __ubuf__ int* ends,
                                                      int first,
                                                      int bits,
                                                      int ks0,
                                                      int kn0,
                                                      int ks1,
                                                      int kn1,
                                                      int ks2,
                                                      int kn2,
                                                      int ks3,
                                                      int kn3) {
  using namespace AscendC::MicroAPI;
  auto all = CreateMask<float, MaskPattern::ALL>();
  RegTensor<int> base, i0, i1, rv, upper, endv, qv;
  RegTensor<float> in0, in1, out0, out1, neg;
  RegTensor<half> packed, lo, hi;
  auto all16 = CreateMask<half, MaskPattern::ALL>();
  constexpr static CastTrait uz = {RegLayout::ZERO,
                                   SatMode::UNKNOWN,
                                   MaskMergeMode::ZEROING,
                                   AscendC::RoundMode::UNKNOWN};
  constexpr static CastTrait uo = {RegLayout::ONE,
                                   SatMode::UNKNOWN,
                                   MaskMergeMode::ZEROING,
                                   AscendC::RoundMode::UNKNOWN};
  constexpr static CastTrait cz = {RegLayout::ZERO,
                                   SatMode::SAT,
                                   MaskMergeMode::ZEROING,
                                   AscendC::RoundMode::CAST_RINT};
  constexpr static CastTrait co = {RegLayout::ONE,
                                   SatMode::SAT,
                                   MaskMergeMode::ZEROING,
                                   AscendC::RoundMode::CAST_RINT};
  MaskReg r0, r1, r2, keep, diag, tail;
  Arange(base, 0);
  Muls(base, base, 2, all);
  Duplicate(neg, -1.e30f, all);
  for (uint16_t h = 0; h < N / 128; ++h) {
    if (bits & (1 << h)) {
      int ks = h == 0 ? ks0 : h == 1 ? ks1 : h == 2 ? ks2 : ks3;
      int kn = h == 0 ? kn0 : h == 1 ? kn1 : h == 2 ? kn2 : kn3;
      Adds(i0, base, ks, all);
      Adds(i1, i0, 1, all);
      for (uint16_t row = 0; row < 64; ++row) {
        LoadAlign<int, LoadDist::DIST_BRC_B32>(rv, rules + row);
        LoadAlign<int, LoadDist::DIST_BRC_B32>(upper, starts + row);
        LoadAlign<int, LoadDist::DIST_BRC_B32>(endv, ends + row);
        Duplicate(qv, first + (int)row + 1, all);
        CompareScalar<int, AscendC::CMPMODE::EQ>(r0, rv, 0, all);
        CompareScalar<int, AscendC::CMPMODE::EQ>(r1, rv, 1, all);
        CompareScalar<int, AscendC::CMPMODE::EQ>(r2, rv, 2, all);
        Select(upper, endv, upper, r1);
        Select(upper, qv, upper, r0);
        LoadAlign(packed, score + row * N + h * 128);
        Cast<float, half, uz>(in0, packed, all16);
        Cast<float, half, uo>(in1, packed, all16);
#define SARA_MASK_HALF(IDX, OUT, IN)                                          \
  Compare<int, AscendC::CMPMODE::LT>(keep, IDX, upper, all);                  \
  CompareScalar<int, AscendC::CMPMODE::EQ>(diag, IDX, first + (int)row, all); \
  MaskAnd(diag, diag, r2, all);                                               \
  MaskOr(keep, keep, diag, all);                                              \
  CompareScalar<int, AscendC::CMPMODE::LT>(tail, IDX, ks + kn, all);          \
  MaskAnd(keep, keep, tail, all);                                             \
  Select(OUT, IN, neg, keep)
        SARA_MASK_HALF(i0, out0, in0);
        SARA_MASK_HALF(i1, out1, in1);
#undef SARA_MASK_HALF
        Cast<half, float, cz>(lo, out0, all);
        Cast<half, float, co>(hi, out1, all);
        Or((RegTensor<uint16_t>&)packed,
           (RegTensor<uint16_t>&)lo,
           (RegTensor<uint16_t>&)hi,
           all16);
        StoreAlign(score + row * N + h * 128, packed, all16);
      }
    }
  }
  LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

__aicore__ inline void SaraMaskMixedBf16Stream(
    const AscendC::LocalTensor<half>& scores,
    const AscendC::LocalTensor<int>& rules,
    const AscendC::LocalTensor<int>& starts,
    const AscendC::LocalTensor<int>& ends,
    int first,
    int pages,
    const int* ks,
    const int* kn,
    int bits) {
  using namespace AscendC;
  SetFlag<HardEvent::V_S>(0);
  WaitFlag<HardEvent::V_S>(0);
  SaraMaskMixedBf16StreamVf<512>((__ubuf__ half*)scores.GetPhyAddr(),
                                 (__ubuf__ int*)rules.GetPhyAddr(),
                                 (__ubuf__ int*)starts.GetPhyAddr(),
                                 (__ubuf__ int*)ends.GetPhyAddr(),
                                 first,
                                 bits,
                                 ks[0],
                                 kn[0],
                                 ks[1],
                                 kn[1],
                                 ks[2],
                                 kn[2],
                                 ks[3],
                                 kn[3]);
  PipeBarrier<PIPE_V>();
}

__aicore__ inline void SaraMmaQueryRows(
    const AscendC::LocalTensor<bfloat16_t>& a,
    const AscendC::LocalTensor<bfloat16_t>& b,
    const AscendC::LocalTensor<float>& c,
    bool init,
    int k,
    int n,
    int rows,
    uint8_t flag) {
  AscendC::MmadParams p;
  p.m = rows;
  p.n = n;
  p.k = k;
  p.cmatrixInitVal = init;
  p.cmatrixSource = false;
  p.unitFlag = flag;
  AscendC::Mmad(c, a, b, p);
}
__aicore__ inline int SaraBalancedTile24(int tile) {
  if (tile < 12) {
    if (tile < 6) {
      if (tile < 3) {
        if (tile < 1) {
          return 0;
        } else {
          if (tile < 2) {
            return 2;
          } else {
            return 1;
          }
        }
      } else {
        if (tile < 4) {
          return 4;
        } else {
          if (tile < 5) {
            return 8;
          } else {
            return 3;
          }
        }
      }
    } else {
      if (tile < 9) {
        if (tile < 7) {
          return 5;
        } else {
          if (tile < 8) {
            return 6;
          } else {
            return 23;
          }
        }
      } else {
        if (tile < 10) {
          return 7;
        } else {
          if (tile < 11) {
            return 11;
          } else {
            return 9;
          }
        }
      }
    }
  } else {
    if (tile < 18) {
      if (tile < 15) {
        if (tile < 13) {
          return 13;
        } else {
          if (tile < 14) {
            return 21;
          } else {
            return 18;
          }
        }
      } else {
        if (tile < 16) {
          return 10;
        } else {
          if (tile < 17) {
            return 14;
          } else {
            return 22;
          }
        }
      }
    } else {
      if (tile < 21) {
        if (tile < 19) {
          return 12;
        } else {
          if (tile < 20) {
            return 20;
          } else {
            return 16;
          }
        }
      } else {
        if (tile < 22) {
          return 17;
        } else {
          if (tile < 23) {
            return 15;
          } else {
            return 19;
          }
        }
      }
    }
  }
}
__aicore__ inline void SaraPrivateDiagonalFix(
    const AscendC::LocalTensor<half>& dst,
    const AscendC::LocalTensor<float>& src,
    bool right) {
  AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> p;
  p.nSize = 64;
  p.mSize = 64;
  p.srcStride = 64;
  p.dstStride = 64;
  p.quantPre = QuantMode_t::QF322F16_PRE;
  p.deqScalar = 0x3db504f3ULL;
  p.reluEn = false;
  p.unitFlag = 3;
  p.dualDstCtl = 0;
  p.subBlockId = right;
  AscendC::Fixpipe<half, float, SARA_FIX_UB_CFG>(dst, src, p);
}
template <typename AccType = float>
CATLASS_DEVICE_SIMD_VF void SaraFinishPrivateFromCube(
    __ubuf__ AccType* acc,
    __ubuf__ half* current,
    __ubuf__ float* factors,
    __ubuf__ float* sums,
    __ubuf__ float* maxima,
    __ubuf__ half* scores,
    __ubuf__ bfloat16_t* value,
    __ubuf__ bfloat16_t* output,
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
  constexpr static CastTrait dn0 = {RegLayout::ZERO,
                                    SatMode::SAT,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::CAST_RINT};
  constexpr static CastTrait dn1 = {RegLayout::ONE,
                                    SatMode::SAT,
                                    MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::CAST_RINT};
  auto full = CreateMask<float, MaskPattern::ALL>();
  auto full16 = CreateMask<half, MaskPattern::ALL>();
  RegTensor<int> row, group, local, index, parity;
  RegTensor<uint32_t> word, upper, bits;
  RegTensor<float> diag, m, mnew, alpha, selfp, sum, denom, one, f, a0, a1, b0,
      b1, v0, v1;
  RegTensor<half> partial, ap;
  RegTensor<bfloat16_t> vb, lo, hi, packed;
  MaskReg odd;
  Arange(row, 0);
  ShiftRights(group, row, (int16_t)6, full);
  Muls(local, group, 64, full);
  Sub(local, row, local, full);
  Muls(index, local, 65, full);
  ShiftRights(index, index, (int16_t)1, full);
  Muls(group, group, 2048, full);
  Add(index, index, group, full);
  DataCopyGather(
      word, (__ubuf__ uint32_t*)scores, (RegTensor<uint32_t>&)index, full);
  ShiftRights(group, row, (int16_t)1, full);
  Muls(group, group, 2, full);
  Sub(parity, row, group, full);
  CompareScalar<int, AscendC::CMPMODE::NE>(odd, parity, 0, full);
  ShiftRights(upper, word, (int16_t)16, full);
  Select(word, upper, word, odd);
  Duplicate(bits, (uint32_t)65535, full);
  And(word, word, bits, full);
  Cast<float, half, up0>(diag, (RegTensor<half>&)word, full16);
  Duplicate(one, 1.0f, full);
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
  for (uint16_t r = 0; r < rows; ++r) {
    LoadAlign<float, LoadDist::DIST_BRC_B32>(alpha, scratch + r);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(selfp, scratch + 64 + r);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(denom, scratch + 128 + r);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(f, factors + r);
    if constexpr (AscendC::IsSameType<AccType, half>::value) {
      LoadAlign(ap, acc + r * 128);
      Cast<float, half, up0>(a0, ap, full16);
      Cast<float, half, up1>(a1, ap, full16);
    } else {
      LoadAlign<float, LoadDist::DIST_DINTLV_B32>(a0, a1, acc + r * 128);
    }
    LoadAlign(partial, current + r * 128);
    Cast<float, half, up0>(b0, partial, full16);
    Cast<float, half, up1>(b1, partial, full16);
    FusedMulDstAdd(a0, f, b0, full);
    FusedMulDstAdd(a1, f, b1, full);
    LoadAlign(vb, value + r * 128);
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
    Cast<bfloat16_t, float, dn0>(lo, a0, full);
    Cast<bfloat16_t, float, dn1>(hi, a1, full);
    Or((RegTensor<uint16_t>&)packed,
       (RegTensor<uint16_t>&)lo,
       (RegTensor<uint16_t>&)hi,
       full16);
    StoreAlign(output + r * 128, packed, full16);
  }
}
// Pair tasks from opposite ends so long and short requests share each core.
template <int MODE>
__aicore__ inline int SaraBatchSchedule(int wave,
                                        int core,
                                        int cores,
                                        int total) {
  if constexpr (MODE == 1)
    return (wave & 1) ? total - 1 - (wave / 2) * cores - core
                      : (wave / 2) * cores + core;
  return wave * cores + core;
}
template <int32_t HEAD_DIM,
          bool DEFAULT_SCALE = false,
          int FIXED_SEGS = 0,
          bool SINGLE_REQUEST = false,
          bool SPLIT_MASK = false,
          bool KEEP_QUERY = false,
          bool CLIP_QUERY = false,
          typename AccType = float,
          int FIRST_ROWS = 32,
          int BATCH_SCHEDULE = 0>
__aicore__ inline void SegmentAttentionStream(GM_ADDR Q_handle,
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
                                              int64_t runtime_batch,
                                              int64_t runtime_max_segs,
                                              int64_t max_blocks) {
  using namespace AscendC;
  static_assert(HEAD_DIM == 128, "stream path currently uses D=128");
  static_assert(!KEEP_QUERY || DEFAULT_SCALE,
                "persistent Q requires the default-scale stream");
  constexpr int PROB_PITCH = KEEP_QUERY ? 65 : 64;
  constexpr int UB_PAD = KEEP_QUERY ? 2048 : 0;
  const int64_t batch = SINGLE_REQUEST ? 1 : runtime_batch;
  const int64_t max_segs = FIXED_SEGS > 0 ? FIXED_SEGS : runtime_max_segs;
  InitSocState();
  if ASCEND_IS_AIC {
    if constexpr (DEFAULT_SCALE) AscendC::SetMMRowMajor();
  }
  GlobalTensor<bfloat16_t> Q, K, V, O, KC, VC;
  GlobalTensor<int> QS, OFF, RULE, PREF, BT;
  GlobalTensor<float> SCALE;
  Q.SetGlobalBuffer((__gm__ bfloat16_t*)Q_handle);
  K.SetGlobalBuffer((__gm__ bfloat16_t*)K_handle);
  V.SetGlobalBuffer((__gm__ bfloat16_t*)V_handle);
  O.SetGlobalBuffer((__gm__ bfloat16_t*)Output_handle);
  KC.SetGlobalBuffer((__gm__ bfloat16_t*)key_cache_handle);
  VC.SetGlobalBuffer((__gm__ bfloat16_t*)value_cache_handle);
  QS.SetGlobalBuffer((__gm__ int*)q_seq_starts_handle);
  OFF.SetGlobalBuffer((__gm__ int*)segment_offsets_handle);
  RULE.SetGlobalBuffer((__gm__ int*)segment_rules_handle);
  PREF.SetGlobalBuffer((__gm__ int*)prefix_lens_handle);
  BT.SetGlobalBuffer((__gm__ int*)block_table_handle);
  SCALE.SetGlobalBuffer((__gm__ float*)sm_scale_handle);
  if constexpr (SPLIT_MASK && KEEP_QUERY) {
    if (batch > 1) {
      Q.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
      O.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
  }
  const float scale = DEFAULT_SCALE ? 0.0883883461356163f : SCALE.GetValue(0);
  auto ql = LocalTensor<bfloat16_t>(TPosition::A1, 0, 16384);
  auto kl = LocalTensor<bfloat16_t>(TPosition::A1, 32768, 65536);
  auto vl = LocalTensor<bfloat16_t>(
      TPosition::A1, DEFAULT_SCALE ? 163840 : 32768, 65536);
  auto pr = LocalTensor<bfloat16_t>(TPosition::A1,
                                    DEFAULT_SCALE ? 294912 : 163840,
                                    DEFAULT_SCALE ? 65536 : 4 * 32768);
  auto a = LocalTensor<bfloat16_t>(TPosition::A2, 0, 32768);
  auto b = LocalTensor<bfloat16_t>(TPosition::B2, 0, 32768);
  auto c = LocalTensor<float>(TPosition::CO1, 0, 65536);
  auto privateKeys = LocalTensor<bfloat16_t>(TPosition::A1, 425984, 16384);

  auto scores = LocalTensor<float>(TPosition::VECCALC, 0, 32768);
  auto bscores = LocalTensor<half>(TPosition::VECCALC, 0, 65536);
  auto mx = LocalTensor<float>(TPosition::VECCALC, 245760 + UB_PAD, 64);
  auto sums = LocalTensor<float>(TPosition::VECCALC, 246016 + UB_PAD, 64);
  auto now = LocalTensor<float>(TPosition::VECCALC, 246272 + UB_PAD, 64);
  auto alphas = LocalTensor<float>(TPosition::VECCALC, 246528 + UB_PAD, 2 * 64);
  auto rr = LocalTensor<int>(TPosition::VECCALC, 247040 + UB_PAD, 64);
  auto st = LocalTensor<int>(TPosition::VECCALC, 247296 + UB_PAD, 64);
  auto en = LocalTensor<int>(TPosition::VECCALC, 247552 + UB_PAD, 64);
  auto metaOff = LocalTensor<int>(TPosition::VECCALC, 248064 + UB_PAD, 256);
  auto metaRule = LocalTensor<int>(TPosition::VECCALC, 249088 + UB_PAD, 256);
  uint32_t cid = GetBlockIdx(), vid = GetSubBlockIdx();
  if ASCEND_IS_AIV {
    cid /= 2;
  }
  int total_tiles = 0;
  for (int rq = 0; rq < batch; ++rq)
    total_tiles += (QS.GetValue(rq + 1) - QS.GetValue(rq) + 127) / 128;
  const int tasks = total_tiles * 8;
  const bool balancedTiles = KEEP_QUERY && batch == 1 && max_segs == 4 &&
                             total_tiles == 24 && total_q % 128 == 64 &&
                             PREF.GetValue(0) == 0;
  if ASCEND_IS_AIC {
    SetFlag<HardEvent::MTE1_MTE2>(0);
    SetFlag<HardEvent::MTE1_MTE2>(1);
    SetFlag<HardEvent::MTE1_MTE2>(2);
    if constexpr (KEEP_QUERY) SetFlag<HardEvent::MTE1_MTE2>(6);
    if constexpr (DEFAULT_SCALE) {
      SetFlag<HardEvent::MTE1_MTE2>(4);
      SetFlag<HardEvent::MTE1_MTE2>(5);
    }
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    if constexpr (KEEP_QUERY) SetFlag<HardEvent::M_MTE1>(6);
    if constexpr (!DEFAULT_SCALE) SetFlag<HardEvent::FIX_M>(0);
    for (int i = 2; i < 4; ++i) SaraStreamBothSetMte1(i);
  }
  if ASCEND_IS_AIV {
    CrossCoreSetFlag<4, PIPE_V>(0);
    CrossCoreSetFlag<4, PIPE_V>(1);
    CrossCoreSetFlag<4, PIPE_V>(5);
    SetFlag<HardEvent::MTE3_V>(0);
    if constexpr (KEEP_QUERY) SetFlag<HardEvent::MTE3_V>(2);
  }
  const bool balancedBatch =
      BATCH_SCHEDULE > 0 && batch > 1 && PREF.GetValue(0) > 0;
  const bool snakeSchedule = batch == 1 && tasks < 400;
  bool queryPrefetched = false;
  for (int it = 0; it < (tasks + core_num - 1) / core_num; ++it) {
    const int rank =
        it * core_num + ((it & 1) ? core_num - 1 - (int)cid : (int)cid);
    const bool folded = batch == 1 && (tasks >= 300 || PREF.GetValue(0) >= 512);
    if (snakeSchedule ? rank >= tasks : it * core_num + (int)cid >= tasks)
      break;
    const int rawTask = snakeSchedule ? tasks - 1 - rank
                        : folded
                            ? ((it & 1) ? tasks - 1 - (it / 2) * core_num - cid
                                        : (it / 2) * core_num + cid)
                            : sara::TaskId(it, cid, core_num, tasks);
    const int task = balancedBatch ? SaraBatchSchedule<BATCH_SCHEDULE>(
                                         it, cid, core_num, tasks)
                                   : rawTask;
    int tile = task / 8, request = 0, requestTiles = 0;
    for (int rq = 0; rq < batch; ++rq) {
      int nt = (QS.GetValue(rq + 1) - QS.GetValue(rq) + 127) / 128;
      if (tile < nt) {
        request = rq;
        if constexpr (SPLIT_MASK) requestTiles = nt;
        break;
      }
      tile -= nt;
    }
    if (balancedTiles) tile = SaraBalancedTile24(tile);
    const int prefix = PREF.GetValue(request);
    const int qstart = prefix + tile * 128;
    const int packed = QS.GetValue(request) + tile * 128;
    const int base = request * (max_segs + 1);
    const int length = OFF.GetValue(base + max_segs);
    const int qend = qstart + 128 < length ? qstart + 128 : length;
    const int queryRows =
        KEEP_QUERY && (qend - qstart == 64 ||
                       (CLIP_QUERY && batch > 1 && qend - qstart < 64))
            ? ((qend - qstart + 15) / 16) * 16
            : 128;
    const auto interaction = GetSegmentInteraction(OFF, RULE, base, max_segs);
    const bool overlap = qstart < interaction.end && interaction.begin < qend;
    const int originalKend =
        overlap && qend < interaction.end ? interaction.end : qend;
    const int gapPrefix =
        SegmentGapPrefix(OFF, RULE, request, max_segs, qstart, qend);
    const int gap0 = (gapPrefix + 127) / 128, gap1 = qstart / 128;
    const int gap = gapPrefix <= qstart && gap0 < gap1 ? gap1 - gap0 : 0;
    const int head = task % 8, kvhead = head / kv_group;
    const bool accurate = !DEFAULT_SCALE;
    const bool wideFp32 = false;
    const bool scoreFp32 = accurate || wideFp32;
    const bool privateDiagonal =
        !accurate && !wideFp32 && qstart >= interaction.end &&
        gapPrefix > 0 && gapPrefix <= qstart && gapPrefix >= interaction.end;
    const int kend = privateDiagonal ? gapPrefix : originalKend;
    const int smallTiles = privateDiagonal ? (gapPrefix + 127) / 128
                                           : (originalKend + 127) / 128 - gap;
    const bool residual = accurate;
    const int pages = accurate ? 2 : 4;
    const int tiles = (smallTiles + pages - 1) / pages;
    auto otmp = LocalTensor<float>(TPosition::VECCALC, 65536, 8192);
    auto obtmp = LocalTensor<half>(TPosition::VECCALC, 229376 + UB_PAD, 8192);
    auto acc = LocalTensor<AccType>(TPosition::VECCALC, 196608 + UB_PAD, 8192);
    auto ph = LocalTensor<bfloat16_t>(
        TPosition::VECCALC, 131072, KEEP_QUERY ? 33792 : PROB_PITCH * 512);
    auto privateTmp = LocalTensor<bfloat16_t>(TPosition::VECCALC, 0, 24960);
    auto privateScores = LocalTensor<half>(
        TPosition::VECCALC, ((((tiles - 1) & 1) ^ 1) * 65536) + 32768, 4096);
    auto pl = LocalTensor<bfloat16_t>(
        TPosition::VECCALC, 131072 + PROB_PITCH * 512, PROB_PITCH * 256);
    if ASCEND_IS_AIC {
      SaraStreamBothWaitFix(5);
      if (!queryPrefetched) {
        WaitFlag<HardEvent::MTE1_MTE2>(2);
        tl::ascend::copy_gm_to_l1<bfloat16_t, 128, 128>(
            ql,
            Q[((int64_t)packed * 8 + head) * 128],
            8 * 128,
            qend - qstart,
            128,
            true);
        SetFlag<HardEvent::MTE2_MTE1>(2);
      }
      WaitFlag<HardEvent::MTE2_MTE1>(2);
      queryPrefetched = false;
    }
    int rowRule = 0, rowStart = 0, rowEnd = 0;
    bool uniformRows = false;
    if ASCEND_IS_AIV {
      const int first = qstart + vid * 64;
      int lo = 0, hi = max_segs - 1;
      while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (OFF.GetValue(base + mid + 1) <= first)
          lo = mid + 1;
        else
          hi = mid;
      }
      int seg = lo;
      rowRule = RULE.GetValue(seg);
      rowStart = OFF.GetValue(base + seg);
      rowEnd = OFF.GetValue(base + seg + 1);
      uniformRows = first + 63 < rowEnd;
      if (!uniformRows) {
        const int last = first + 63 < length ? first + 63 : length - 1;
        int l = seg, h = max_segs - 1;
        while (l < h) {
          int m = (l + h) / 2;
          if (OFF.GetValue(base + m + 1) <= last)
            l = m + 1;
          else
            h = m;
        }
        const int count = l - seg + 1;
        if (count < 256) {
          DataCopyPad(metaOff,
                      OFF[base + seg],
                      DataCopyExtParams{1, (uint32_t)(count + 1) * 4, 0, 0, 0},
                      DataCopyPadExtParams<int>{false, 0, 0, 0});
          DataCopyPad(metaRule,
                      RULE[seg],
                      DataCopyExtParams{1, (uint32_t)count * 4, 0, 0, 0},
                      DataCopyPadExtParams<int>{false, 0, 0, 0});
          SetFlag<HardEvent::MTE2_V>(0);
          WaitFlag<HardEvent::MTE2_V>(0);
          int steps = 0;
          for (int x = count; x > 0; x >>= 1) ++steps;
          SaraParseRows((__ubuf__ int*)metaOff.GetPhyAddr(),
                        (__ubuf__ int*)metaRule.GetPhyAddr(),
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        first,
                        count,
                        steps);
        } else
          for (int r = 0; r < 64; ++r) {
            while (seg + 1 < max_segs &&
                   OFF.GetValue(base + seg + 1) <= first + r)
              ++seg;
            rr.SetValue(r, RULE.GetValue(seg));
            st.SetValue(r, OFF.GetValue(base + seg));
            en.SetValue(r, OFF.GetValue(base + seg + 1));
          }
      }
      SetMaskNorm();
      SetVectorMask<uint8_t>(0, ~0ULL);
      if (tiles <= 1) Duplicate(acc, (AccType)0.0f, 8192);
      Duplicate(mx, -1.0e30f, 64);
      Duplicate(sums, 0.0f, 64);
      PipeBarrier<PIPE_V>();
    }
    // QK produces S, then AIC computes the previous P/V while AIV
    // computes current softmax. PV tail stays outside the QK condition.
    for (int tick = 0; tick < tiles + 1; ++tick) {
      if (tick < tiles) {
        int ks[4], kn[4], ki[4];
        for (int h = 0; h < pages; ++h) {
          int i = tick * pages + h;
          ki[h] = i >= gap0 && gap > 0 ? i + gap : i;
          ks[h] = ki[h] * 128;
          kn[h] =
              i < smallTiles ? (kend - ks[h] < 128 ? kend - ks[h] : 128) : 0;
        }
        const int ss = scoreFp32 ? 0 : tick % 2, ps = tick % 2;
        if ASCEND_IS_AIC {
          for (int part = 0; part < pages / 2; ++part) {
            WaitFlag<HardEvent::MTE1_MTE2>(part);
            SaraLoadKVHalf(kl[part * 32768],
                           K,
                           KC,
                           BT,
                           request,
                           max_blocks,
                           prefix,
                           packed,
                           qstart,
                           num_kv_heads,
                           kvhead,
                           kend,
                           smallTiles,
                           gap0,
                           gap,
                           tick,
                           pages,
                           part);
            SetFlag<HardEvent::MTE2_MTE1>(part);
          }

          if constexpr (KEEP_QUERY) {
            if (privateDiagonal && tick + 1 == tiles) {
              WaitFlag<HardEvent::MTE1_MTE2>(6);
              tl::ascend::copy_gm_to_l1<bfloat16_t, 128, 128>(
                  privateKeys,
                  K[((int64_t)packed * num_kv_heads + kvhead) * 128],
                  num_kv_heads * 128,
                  qend - qstart,
                  128,
                  true);
              SetFlag<HardEvent::MTE2_MTE1>(6);
            }
          }
          if constexpr (!DEFAULT_SCALE) WaitFlag<HardEvent::FIX_M>(0);
          if constexpr (DEFAULT_SCALE) SaraStreamBothWaitFix(ss);
          for (int col = 0; col < pages; ++col) {
            const int slot = col & 1, part = col / 2;
            if (slot == 0) WaitFlag<HardEvent::MTE2_MTE1>(part);
            if (kn[col] > 0) {
              WaitFlag<HardEvent::M_MTE1>(slot);
              if constexpr (KEEP_QUERY) {
                if (tick == 0 && col == 0) {
                  WaitFlag<HardEvent::M_MTE1>(6);
                  tl::ascend::copy_l1_to_l0a<bfloat16_t, 128, 128, false>(
                      a, ql, queryRows, 128);
                }
              } else {
                if (col < 2)
                  tl::ascend::copy_l1_to_l0a<bfloat16_t, 128, 128, false>(
                      a[slot * 16384], ql, queryRows, 128);
              }
              tl::ascend::copy_l1_to_l0b<bfloat16_t, 256, 128, true>(
                  b[slot * 16384],
                  kl[part * 32768 + slot * 2048],
                  128,
                  DEFAULT_SCALE ? ((kn[col] + 15) / 16) * 16 : 128);
              SetFlag<HardEvent::MTE1_M>(slot);
              WaitFlag<HardEvent::MTE1_M>(slot);
              SaraMmaQueryRows(a[KEEP_QUERY ? 0 : slot * 16384],
                               b[slot * 16384],
                               c[col * queryRows * 128],
                               true,
                               128,
                               DEFAULT_SCALE ? ((kn[col] + 15) / 16) * 16 : 128,
                               queryRows,
                               DEFAULT_SCALE ? 3 : 0);
              SetFlag<HardEvent::M_MTE1>(slot);
              if constexpr (KEEP_QUERY) {
                if (tick + 1 == tiles && (col + 1 == pages || kn[col + 1] <= 0))
                  SetFlag<HardEvent::M_MTE1>(6);
              }
            }
            if (slot == 1) SetFlag<HardEvent::MTE1_MTE2>(part);
            // Drain each score block while Cube starts the following QK.
            if constexpr (DEFAULT_SCALE) {
              if (kn[col] > 0)
                SaraScaledScoreFixToUb<half, true>(
                    bscores[ss * 32768 + col * 128],
                    c[col * queryRows * 128],
                    512,
                    ((kn[col] + 15) / 16) * 16,
                    queryRows);
            }
            if (slot == 1 && tick >= 1) {
              WaitFlag<HardEvent::MTE1_MTE2>(part + (DEFAULT_SCALE ? 4 : 0));
              SaraLoadKVHalf(vl[part * 32768],
                             V,
                             VC,
                             BT,
                             request,
                             max_blocks,
                             prefix,
                             packed,
                             qstart,
                             num_kv_heads,
                             kvhead,
                             kend,
                             smallTiles,
                             gap0,
                             gap,
                             tick - 1,
                             pages,
                             part);
              SetFlag<HardEvent::MTE2_MTE1>(part + (DEFAULT_SCALE ? 4 : 0));
            }
          }
          if constexpr (!DEFAULT_SCALE) SetFlag<HardEvent::M_FIX>(0);
          if constexpr (!DEFAULT_SCALE) WaitFlag<HardEvent::M_FIX>(0);
          if constexpr (!DEFAULT_SCALE) {
            SaraStreamBothWaitFix(ss);
            SaraUnitFixToUb<float, false>(
                scores,
                c,
                pages * 128,
                ((smallTiles - tick * pages) < pages ? smallTiles - tick * pages
                                                     : pages) *
                    128);
          }
          SaraStreamBothSetFix(ss);
          if constexpr (!DEFAULT_SCALE) SetFlag<HardEvent::FIX_M>(0);
          if constexpr (KEEP_QUERY) {
            if (privateDiagonal && tick + 1 == tiles) {
              WaitFlag<HardEvent::MTE2_MTE1>(6);
              SaraStreamBothWaitFix(ss ^ 1);
              SetFlag<HardEvent::FIX_M>(7);
              WaitFlag<HardEvent::FIX_M>(7);
              for (int g = 0; g < 2; ++g) {
                const int slot = g & 1;
                WaitFlag<HardEvent::M_MTE1>(slot);
                tl::ascend::copy_l1_to_l0a<bfloat16_t, 128, 128, false>(
                    a[16384 + slot * 8192], ql[g * 1024], 64, 128);
                tl::ascend::copy_l1_to_l0b<bfloat16_t, 128, 128, true>(
                    b[slot * 16384], privateKeys[g * 1024], 128, 64);
                SetFlag<HardEvent::MTE1_M>(slot);
                WaitFlag<HardEvent::MTE1_M>(slot);
                tl::ascend::mma<bfloat16_t, float, 64, 64>(
                    a[16384 + slot * 8192],
                    b[slot * 16384],
                    c[49152],
                    true,
                    128,
                    64,
                    3);
                SetFlag<HardEvent::M_MTE1>(slot);
                SaraPrivateDiagonalFix(
                    privateScores[(g % 1) * 4096], c[49152], g >= 1);
                SetFlag<HardEvent::FIX_M>(7);
                WaitFlag<HardEvent::FIX_M>(7);
              }
              SetFlag<HardEvent::MTE1_MTE2>(6);
              SaraStreamBothSetFix(6);
            }
          }
        }
      }
      if (tick >= 1) {
        const int pv = tick - 1, ps = pv % 2;
        int ks[4], kn[4], ki[4];
        for (int h = 0; h < pages; ++h) {
          int i = pv * pages + h;
          ki[h] = i >= gap0 && gap > 0 ? i + gap : i;
          ks[h] = ki[h] * 128;
          kn[h] =
              i < smallTiles ? (kend - ks[h] < 128 ? kend - ks[h] : 128) : 0;
        }
        if ASCEND_IS_AIC {
          if (tick == tiles)
            for (int part = 0; part < pages / 2; ++part) {
              WaitFlag<HardEvent::MTE1_MTE2>(part + (DEFAULT_SCALE ? 4 : 0));
              SaraLoadKVHalf(vl[part * 32768],
                             V,
                             VC,
                             BT,
                             request,
                             max_blocks,
                             prefix,
                             packed,
                             qstart,
                             num_kv_heads,
                             kvhead,
                             kend,
                             smallTiles,
                             gap0,
                             gap,
                             pv,
                             pages,
                             part);
              SetFlag<HardEvent::MTE2_MTE1>(part + (DEFAULT_SCALE ? 4 : 0));
            }
          if (tick == tiles) {
            SetFlag<HardEvent::MTE1_MTE2>(2);
            const int nextWave = it + 1;
            const int nextRank =
                nextWave * core_num +
                ((nextWave & 1) ? core_num - 1 - (int)cid : (int)cid);
            if (batch == 1 && snakeSchedule && nextRank < tasks) {
              const int nextTask = tasks - 1 - nextRank,
                        nextTile = balancedTiles
                                       ? SaraBalancedTile24(nextTask / 8)
                                       : nextTask / 8,
                        nextHead = nextTask % 8;
              const int nextStart = prefix + nextTile * 128;
              const int nextEnd =
                  nextStart + 128 < length ? nextStart + 128 : length;
              const int nextPacked = QS.GetValue(0) + nextTile * 128;
              WaitFlag<HardEvent::MTE1_MTE2>(2);
              tl::ascend::copy_gm_to_l1<bfloat16_t, 128, 128>(
                  ql,
                  Q[((int64_t)nextPacked * 8 + nextHead) * 128],
                  8 * 128,
                  nextEnd - nextStart,
                  128,
                  true);
              SetFlag<HardEvent::MTE2_MTE1>(2);
              queryPrefetched = true;
            }
          }
          SaraStreamBothWaitMte1(2 + (DEFAULT_SCALE ? 0 : ps));
          if constexpr (!DEFAULT_SCALE) WaitFlag<HardEvent::FIX_M>(0);
          if constexpr (KEEP_QUERY) {
            for (int col = 0; col < pages; ++col) {
              const int part = col / 2, oldSlot = col & 1;
              if (oldSlot == 0) WaitFlag<HardEvent::MTE2_MTE1>(part + 4);
              const int valid = ((kn[col] + 15) / 16) * 16;
              for (int off = 0; off < valid; off += 64) {
                const int slot = off / 64;
                const int take = valid - off < 64 ? valid - off : 64;
                WaitFlag<HardEvent::M_MTE1>(slot);
                tl::ascend::copy_l1_to_l0a<bfloat16_t, 128, 512, false>(
                    a[16384 + slot * 8192],
                    pr[col * 16384 + slot * 8192],
                    queryRows,
                    take);
                tl::ascend::copy_l1_to_l0b<bfloat16_t, 256, 128, false>(
                    b[slot * 16384],
                    vl[part * 32768 + oldSlot * 2048 + slot * 1024],
                    take,
                    128);
                SetFlag<HardEvent::MTE1_M>(slot);
                WaitFlag<HardEvent::MTE1_M>(slot);
                const bool last = (col + 1 == pages || kn[col + 1] <= 0) &&
                                  off + take == valid;
                SaraMmaQueryRows(a[16384 + slot * 8192],
                                 b[slot * 16384],
                                 c[49152],
                                 col == 0 && off == 0,
                                 take,
                                 128,
                                 queryRows,
                                 last ? 3 : 2);
                SetFlag<HardEvent::M_MTE1>(slot);
              }
              if (oldSlot == 1) SetFlag<HardEvent::MTE1_MTE2>(part + 4);
            }
          } else {
            for (int col = 0; col < pages; ++col) {
              const int slot = col & 1, part = col / 2;
              if (slot == 0)
                WaitFlag<HardEvent::MTE2_MTE1>(part + (DEFAULT_SCALE ? 4 : 0));
              if (kn[col] > 0)
                for (int low = 0; low < (residual ? 2 : 1); ++low) {
                  WaitFlag<HardEvent::M_MTE1>(slot);
                  tl::ascend::copy_l1_to_l0a<bfloat16_t, 128, 512, false>(
                      a[slot * 16384],
                      pr[(DEFAULT_SCALE ? 0 : ps) * 65536 + low * 32768 +
                         col * 16384],
                      128,
                      DEFAULT_SCALE ? ((kn[col] + 15) / 16) * 16 : 128);
                  if (low == 0)
                    tl::ascend::copy_l1_to_l0b<bfloat16_t, 256, 128, false>(
                        b[slot * 16384],
                        vl[part * 32768 + slot * 2048],
                        DEFAULT_SCALE ? ((kn[col] + 15) / 16) * 16 : 128,
                        128);
                  SetFlag<HardEvent::MTE1_M>(slot);
                  WaitFlag<HardEvent::MTE1_M>(slot);
                  SaraMmaQueryRows(
                      a[slot * 16384],
                      b[slot * 16384],
                      c[DEFAULT_SCALE ? 49152 : 0],
                      col == 0 && low == 0,
                      DEFAULT_SCALE ? ((kn[col] + 15) / 16) * 16 : 128,
                      128,
                      queryRows,
                      DEFAULT_SCALE
                          ? ((col + 1 == pages || kn[col + 1] <= 0) ? 3 : 2)
                          : 0);
                  SetFlag<HardEvent::M_MTE1>(slot);
                }
              if (slot == 1)
                SetFlag<HardEvent::MTE1_MTE2>(part + (DEFAULT_SCALE ? 4 : 0));
            }
          }
          SaraStreamBothSetMte1(2 + (DEFAULT_SCALE ? 0 : ps));
          if constexpr (!DEFAULT_SCALE) SetFlag<HardEvent::M_FIX>(0);
          if constexpr (!DEFAULT_SCALE) WaitFlag<HardEvent::M_FIX>(0);
          if (pv > 0) SaraStreamBothWaitFix(5);
          if (accurate)
            SaraUnitFixToUb<float, DEFAULT_SCALE>(
                otmp, c[DEFAULT_SCALE ? 49152 : 0], 128, 128);
          else
            SaraUnitFixToUb<half, DEFAULT_SCALE>(
                obtmp, c[DEFAULT_SCALE ? 49152 : 0], 128, 128, queryRows);
          SaraStreamBothSetFix(5);
          if constexpr (!DEFAULT_SCALE) SetFlag<HardEvent::FIX_M>(0);
          if (SPLIT_MASK && batch > 1 && tick == tiles) {
            const int nextWave = it + 1;
            // Q for the following task is independent of the final PV.
            const int nextRaw = sara::TaskId(nextWave, cid, core_num, tasks);
            if (nextRaw < tasks) {
              const int nextTask = balancedBatch
                                       ? SaraBatchSchedule<BATCH_SCHEDULE>(
                                             nextWave, cid, core_num, tasks)
                                       : nextRaw;
              int nextRequest = balancedBatch ? 0 : request;
              int nextTile =
                  balancedBatch ? nextTask / 8 : tile + nextTask / 8 - task / 8;
              int nextRequestTiles =
                  balancedBatch ? (QS.GetValue(1) - QS.GetValue(0) + 127) / 128
                                : requestTiles;
              while (nextTile >= nextRequestTiles && nextRequest + 1 < batch) {
                nextTile -= nextRequestTiles;
                ++nextRequest;
                nextRequestTiles = (QS.GetValue(nextRequest + 1) -
                                    QS.GetValue(nextRequest) + 127) /
                                   128;
              }
              const int nextPrefix =
                  nextRequest == request ? prefix : PREF.GetValue(nextRequest);
              const int nextLength =
                  nextRequest == request
                      ? length
                      : OFF.GetValue(nextRequest * (max_segs + 1) + max_segs);
              const int nextStart = nextPrefix + nextTile * 128;
              const int nextEnd =
                  nextStart + 128 < nextLength ? nextStart + 128 : nextLength;
              const int nextPacked =
                  (nextRequest == request ? packed - tile * 128
                                          : QS.GetValue(nextRequest)) +
                  nextTile * 128;
              const int nextHead = nextTask % 8;
              WaitFlag<HardEvent::MTE1_MTE2>(2);
              tl::ascend::copy_gm_to_l1<bfloat16_t, 128, 128>(
                  ql,
                  Q[((int64_t)nextPacked * 8 + nextHead) * 128],
                  8 * 128,
                  nextEnd - nextStart,
                  128,
                  true);
              SetFlag<HardEvent::MTE2_MTE1>(2);
              queryPrefetched = true;
            }
          }
        }
      }
      if (tick < tiles) {
        int ks[4], kn[4], ki[4];
        for (int h = 0; h < pages; ++h) {
          int i = tick * pages + h;
          ki[h] = i >= gap0 && gap > 0 ? i + gap : i;
          ks[h] = ki[h] * 128;
          kn[h] =
              i < smallTiles ? (kend - ks[h] < 128 ? kend - ks[h] : 128) : 0;
        }
        const int ss = scoreFp32 ? 0 : tick % 2, ps = tick % 2;
        if ASCEND_IS_AIV {
          CrossCoreWaitFlag<4, PIPE_V>(ss);
          const int first = qstart + vid * 64;
          bool full[4];
          bool anyMask = false;
          for (int h = 0; h < pages; ++h) {
            full[h] =
                kn[h] == 128 && ((rowRule == 0 && ks[h] + 128 <= first + 1) ||
                                 (rowRule == 1 && ks[h] + 128 <= rowEnd) ||
                                 (rowRule == 2 && ks[h] + 128 <= rowStart));
            anyMask = anyMask || !full[h];
          }
          if constexpr (KEEP_QUERY) {
            const bool preMasked = SPLIT_MASK && !uniformRows && anyMask &&
                                   (queryRows == 128 || vid == 0);
            if (preMasked) {
              int bits = 0;
              for (int h = 0; h < pages; ++h)
                if (!full[h]) bits |= 1 << h;
              SaraMaskMixedBf16Stream(
                  bscores[ss * 32768], rr, st, en, first, pages, ks, kn, bits);
            }

            for (int chunk = 0; chunk < 2; ++chunk) {
              const int rowBase = chunk ? FIRST_ROWS : 0;
              const int chunkRows = chunk ? 64 - FIRST_ROWS : FIRST_ROWS;
              const int chunkPitch = chunkRows + 1;
              const int first = qstart + (int)vid * 64 + rowBase;
              WaitFlag<HardEvent::MTE3_V>((chunk & 1) ? 2 : 0);
              bool full[4], anyMask = false;
              for (int h = 0; h < 4; ++h) {
                full[h] = kn[h] == 128 &&
                          ((rowRule == 0 && ks[h] + 128 <= first + 1) ||
                           (rowRule == 1 && ks[h] + 128 <= rowEnd) ||
                           (rowRule == 2 && ks[h] + 128 <= rowStart));
                if (preMasked) full[h] = true;
                anyMask = anyMask || (h < pages && !full[h]);
              }
#define SARA_CHUNK_ARGS                                                        \
  (__ubuf__ half*)bscores[ss * 32768 + rowBase * 512].GetPhyAddr(),            \
      (__ubuf__ float*)mx[rowBase].GetPhyAddr(),                               \
      (__ubuf__ float*)sums[rowBase].GetPhyAddr(),                             \
      (__ubuf__ float*)alphas[ps * 64 + rowBase].GetPhyAddr(),                 \
      (__ubuf__ bfloat16_t*)ph[(chunk ? (FIRST_ROWS + 1) * 512 : 0)]           \
          .GetPhyAddr(),                                                       \
      (__ubuf__ bfloat16_t*)ph[(chunk ? (FIRST_ROWS + 1) * 512 : 0)]           \
          .GetPhyAddr(),                                                       \
      false, 1.0f, (__ubuf__ int*)rr[rowBase].GetPhyAddr(),                    \
      (__ubuf__ int*)st[rowBase].GetPhyAddr(),                                 \
      (__ubuf__ int*)en[rowBase].GetPhyAddr(), uniformRows, rowRule, rowStart, \
      rowEnd, first, full[0], ks[0], kn[0], full[1], ks[1], kn[1], full[2],    \
      ks[2], kn[2], full[3], ks[3], kn[3],                                     \
      (__ubuf__ float*)now[rowBase].GetPhyAddr(), chunkRows
#define SARA_CHUNK_TAIL_P(N, MASK, STATIC, PITCH)                              \
  do {                                                                         \
    if constexpr (MASK) {                                                      \
      if (privateDiagonal)                                                     \
        SaraTailSoftmax<N, MASK, half, 512, false, STATIC, true, PITCH, true>( \
            SARA_CHUNK_ARGS);                                                  \
      else                                                                     \
        SaraTailSoftmax<N, MASK, half, 512, false, STATIC, true, PITCH>(       \
            SARA_CHUNK_ARGS);                                                  \
    } else                                                                     \
      SaraTailSoftmax<N, MASK, half, 512, false, STATIC, true, PITCH>(         \
          SARA_CHUNK_ARGS);                                                    \
  } while (0)
#define SARA_CHUNK_TAIL(N, MASK, STATIC)                   \
  do {                                                     \
    if (chunk == 0) {                                      \
      SARA_CHUNK_TAIL_P(N, MASK, STATIC, FIRST_ROWS + 1);  \
    } else {                                               \
      SARA_CHUNK_TAIL_P(N, MASK, STATIC, 65 - FIRST_ROWS); \
    }                                                      \
  } while (0)
#define SARA_CHUNK_WIDE(MASK, STATIC)                             \
  do {                                                            \
    if (chunk == 0)                                               \
      SaraWideSoftmax<MASK, STATIC, true, true, FIRST_ROWS + 1>(  \
          SARA_CHUNK_ARGS);                                       \
    else                                                          \
      SaraWideSoftmax<MASK, STATIC, true, true, 65 - FIRST_ROWS>( \
          SARA_CHUNK_ARGS);                                       \
  } while (0)
              if (queryRows == 128 || vid == 0) {
                const int remaining = smallTiles - tick * pages;
                if (remaining == 1) {
                  if (anyMask)
                    SARA_CHUNK_TAIL(1, true, 1);
                  else
                    SARA_CHUNK_TAIL(1, false, -1);
                } else if (remaining == 2) {
                  if (!anyMask)
                    SARA_CHUNK_TAIL(2, false, -1);
                  else if (full[0])
                    SARA_CHUNK_TAIL(2, true, 2);
                  else
                    SARA_CHUNK_TAIL(2, true, -1);
                } else if (remaining == 3) {
                  if (!anyMask)
                    SARA_CHUNK_TAIL(3, false, -1);
                  else if (full[0] && full[1])
                    SARA_CHUNK_TAIL(3, true, 4);
                  else
                    SARA_CHUNK_TAIL(3, true, -1);
                } else {
                  if (!anyMask)
                    SARA_CHUNK_WIDE(false, -1);
                  else if (privateDiagonal) {
                    if (full[0] && full[1] && full[2])
                      SARA_CHUNK_TAIL(4, true, 8);
                    else
                      SARA_CHUNK_TAIL(4, true, -1);
                  } else if (full[0] && full[1] && full[2])
                    SARA_CHUNK_WIDE(true, 8);
                  else
                    SARA_CHUNK_WIDE(true, -1);
                }
              }
#undef SARA_CHUNK_WIDE
#undef SARA_CHUNK_TAIL_P
#undef SARA_CHUNK_TAIL
#undef SARA_CHUNK_ARGS
              if (chunk == 0) CrossCoreWaitFlag<4, PIPE_V>(2);
              SetFlag<HardEvent::V_MTE3>(0);
              WaitFlag<HardEvent::V_MTE3>(0);
              const int workPages = smallTiles - tick * pages < pages
                                        ? smallTiles - tick * pages
                                        : pages;
              if (queryRows == 128 || vid == 0)
                DataCopy(pr[vid * 1024 + rowBase * 16],
                         ph[(chunk ? (FIRST_ROWS + 1) * 512 : 0)],
                         DataCopyParams(workPages * 8,
                                        chunkRows,
                                        chunkPitch - chunkRows,
                                        128 - chunkRows));
              SetFlag<HardEvent::MTE3_V>((chunk & 1) ? 2 : 0);
            }
            CrossCoreSetFlag<4, PIPE_V>(ss);
            CrossCoreSetFlag<4, PIPE_MTE3>(2);
            if (queryRows == 128 || vid == 0)
              SaraUpdateRows((__ubuf__ float*)mx.GetPhyAddr(),
                             (__ubuf__ float*)sums.GetPhyAddr(),
                             (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                             (__ubuf__ float*)now.GetPhyAddr());
          } else {
            WaitFlag<HardEvent::MTE3_V>(0);
            if constexpr (!DEFAULT_SCALE) CrossCoreWaitFlag<4, PIPE_V>(2 + ps);
            if (queryRows == 128 || vid == 0) {
              float vfscale = DEFAULT_SCALE ? 1.0f : scale;
              if (SPLIT_MASK && !uniformRows && anyMask) {
                int bits = 0;
                for (int h = 0; h < pages; ++h)
                  if (!full[h]) bits |= (1 << h);
                if (scoreFp32) {
                  SaraMaskMixedScoresStream(
                      scores, rr, st, en, first, pages, ks, kn, scale, bits);
                  vfscale = 1.0f;
                } else
                  SaraMaskMixedBf16Stream(bscores[ss * 32768],
                                          rr,
                                          st,
                                          en,
                                          first,
                                          pages,
                                          ks,
                                          kn,
                                          bits);
                anyMask = false;
                for (int h = 0; h < pages; ++h) full[h] = true;
              }

              if (accurate) {
                if (kn[1] <= 0) {
                  if (full[0])
                    SaraTailSoftmax<1,
                                    false,
                                    float,
                                    256,
                                    true,
                                    -1,
                                    false,
                                    PROB_PITCH>(
                        (__ubuf__ float*)scores.GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                        true,
                        vfscale,
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        uniformRows,
                        rowRule,
                        rowStart,
                        rowEnd,
                        first,
                        full[0],
                        ks[0],
                        kn[0],
                        false,
                        0,
                        0,
                        false,
                        0,
                        0,
                        false,
                        0,
                        0,
                        (__ubuf__ float*)now.GetPhyAddr());
                  else
                    SaraTailSoftmaxMasked<1,
                                          float,
                                          256,
                                          true,
                                          false,
                                          PROB_PITCH>(
                        (__ubuf__ float*)scores.GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                        true,
                        vfscale,
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        uniformRows,
                        rowRule,
                        rowStart,
                        rowEnd,
                        first,
                        full[0],
                        ks[0],
                        kn[0],
                        false,
                        0,
                        0,
                        false,
                        0,
                        0,
                        false,
                        0,
                        0,
                        (__ubuf__ float*)now.GetPhyAddr());
                } else {
                  if (full[0] && full[1])
                    SaraStreamSoftmax<false, false, true, PROB_PITCH>(
                        (__ubuf__ float*)scores.GetPhyAddr(),
                        (__ubuf__ float*)now.GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                        residual,
                        vfscale,
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        uniformRows,
                        rowRule,
                        rowStart,
                        rowEnd,
                        first,
                        ks[0],
                        kn[0],
                        ks[1],
                        kn[1]);
                  else
                    SaraStreamSoftmax<true, true, true, PROB_PITCH>(
                        (__ubuf__ float*)scores.GetPhyAddr(),
                        (__ubuf__ float*)now.GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                        residual,
                        vfscale,
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        uniformRows,
                        rowRule,
                        rowStart,
                        rowEnd,
                        first,
                        ks[0],
                        kn[0],
                        ks[1],
                        kn[1]);
                }
              } else if (wideFp32) {
                if (smallTiles - tick * pages < 4) {
                  if (smallTiles - tick * pages == 1) {
                    if (anyMask)
                      SaraTailSoftmaxMasked<1,
                                            float,
                                            512,
                                            false,
                                            false,
                                            PROB_PITCH>(
                          (__ubuf__ float*)scores.GetPhyAddr(),
                          (__ubuf__ float*)mx.GetPhyAddr(),
                          (__ubuf__ float*)sums.GetPhyAddr(),
                          (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                          false,
                          vfscale,
                          (__ubuf__ int*)rr.GetPhyAddr(),
                          (__ubuf__ int*)st.GetPhyAddr(),
                          (__ubuf__ int*)en.GetPhyAddr(),
                          uniformRows,
                          rowRule,
                          rowStart,
                          rowEnd,
                          first,
                          full[0],
                          ks[0],
                          kn[0],
                          full[1],
                          ks[1],
                          kn[1],
                          full[2],
                          ks[2],
                          kn[2],
                          full[3],
                          ks[3],
                          kn[3],
                          (__ubuf__ float*)now.GetPhyAddr());
                    else
                      SaraTailSoftmax<1,
                                      false,
                                      float,
                                      512,
                                      false,
                                      -1,
                                      false,
                                      PROB_PITCH>(
                          (__ubuf__ float*)scores.GetPhyAddr(),
                          (__ubuf__ float*)mx.GetPhyAddr(),
                          (__ubuf__ float*)sums.GetPhyAddr(),
                          (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                          false,
                          vfscale,
                          (__ubuf__ int*)rr.GetPhyAddr(),
                          (__ubuf__ int*)st.GetPhyAddr(),
                          (__ubuf__ int*)en.GetPhyAddr(),
                          uniformRows,
                          rowRule,
                          rowStart,
                          rowEnd,
                          first,
                          full[0],
                          ks[0],
                          kn[0],
                          full[1],
                          ks[1],
                          kn[1],
                          full[2],
                          ks[2],
                          kn[2],
                          full[3],
                          ks[3],
                          kn[3],
                          (__ubuf__ float*)now.GetPhyAddr());
                  } else if (smallTiles - tick * pages == 2) {
                    if (anyMask)
                      SaraTailSoftmaxMasked<2,
                                            float,
                                            512,
                                            false,
                                            false,
                                            PROB_PITCH>(
                          (__ubuf__ float*)scores.GetPhyAddr(),
                          (__ubuf__ float*)mx.GetPhyAddr(),
                          (__ubuf__ float*)sums.GetPhyAddr(),
                          (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                          false,
                          vfscale,
                          (__ubuf__ int*)rr.GetPhyAddr(),
                          (__ubuf__ int*)st.GetPhyAddr(),
                          (__ubuf__ int*)en.GetPhyAddr(),
                          uniformRows,
                          rowRule,
                          rowStart,
                          rowEnd,
                          first,
                          full[0],
                          ks[0],
                          kn[0],
                          full[1],
                          ks[1],
                          kn[1],
                          full[2],
                          ks[2],
                          kn[2],
                          full[3],
                          ks[3],
                          kn[3],
                          (__ubuf__ float*)now.GetPhyAddr());
                    else
                      SaraTailSoftmax<2,
                                      false,
                                      float,
                                      512,
                                      false,
                                      -1,
                                      false,
                                      PROB_PITCH>(
                          (__ubuf__ float*)scores.GetPhyAddr(),
                          (__ubuf__ float*)mx.GetPhyAddr(),
                          (__ubuf__ float*)sums.GetPhyAddr(),
                          (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                          false,
                          vfscale,
                          (__ubuf__ int*)rr.GetPhyAddr(),
                          (__ubuf__ int*)st.GetPhyAddr(),
                          (__ubuf__ int*)en.GetPhyAddr(),
                          uniformRows,
                          rowRule,
                          rowStart,
                          rowEnd,
                          first,
                          full[0],
                          ks[0],
                          kn[0],
                          full[1],
                          ks[1],
                          kn[1],
                          full[2],
                          ks[2],
                          kn[2],
                          full[3],
                          ks[3],
                          kn[3],
                          (__ubuf__ float*)now.GetPhyAddr());
                  } else if (smallTiles - tick * pages == 3) {
                    if (anyMask)
                      SaraTailSoftmaxMasked<3,
                                            float,
                                            512,
                                            false,
                                            false,
                                            PROB_PITCH>(
                          (__ubuf__ float*)scores.GetPhyAddr(),
                          (__ubuf__ float*)mx.GetPhyAddr(),
                          (__ubuf__ float*)sums.GetPhyAddr(),
                          (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                          false,
                          vfscale,
                          (__ubuf__ int*)rr.GetPhyAddr(),
                          (__ubuf__ int*)st.GetPhyAddr(),
                          (__ubuf__ int*)en.GetPhyAddr(),
                          uniformRows,
                          rowRule,
                          rowStart,
                          rowEnd,
                          first,
                          full[0],
                          ks[0],
                          kn[0],
                          full[1],
                          ks[1],
                          kn[1],
                          full[2],
                          ks[2],
                          kn[2],
                          full[3],
                          ks[3],
                          kn[3],
                          (__ubuf__ float*)now.GetPhyAddr());
                    else
                      SaraTailSoftmax<3,
                                      false,
                                      float,
                                      512,
                                      false,
                                      -1,
                                      false,
                                      PROB_PITCH>(
                          (__ubuf__ float*)scores.GetPhyAddr(),
                          (__ubuf__ float*)mx.GetPhyAddr(),
                          (__ubuf__ float*)sums.GetPhyAddr(),
                          (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                          false,
                          vfscale,
                          (__ubuf__ int*)rr.GetPhyAddr(),
                          (__ubuf__ int*)st.GetPhyAddr(),
                          (__ubuf__ int*)en.GetPhyAddr(),
                          uniformRows,
                          rowRule,
                          rowStart,
                          rowEnd,
                          first,
                          full[0],
                          ks[0],
                          kn[0],
                          full[1],
                          ks[1],
                          kn[1],
                          full[2],
                          ks[2],
                          kn[2],
                          full[3],
                          ks[3],
                          kn[3],
                          (__ubuf__ float*)now.GetPhyAddr());
                  }
                } else if (anyMask)
                  SaraWideSoftmaxFp32Masked<PROB_PITCH>(
                      (__ubuf__ float*)scores.GetPhyAddr(),
                      (__ubuf__ float*)mx.GetPhyAddr(),
                      (__ubuf__ float*)sums.GetPhyAddr(),
                      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                      false,
                      vfscale,
                      (__ubuf__ int*)rr.GetPhyAddr(),
                      (__ubuf__ int*)st.GetPhyAddr(),
                      (__ubuf__ int*)en.GetPhyAddr(),
                      uniformRows,
                      rowRule,
                      rowStart,
                      rowEnd,
                      first,
                      full[0],
                      ks[0],
                      kn[0],
                      full[1],
                      ks[1],
                      kn[1],
                      full[2],
                      ks[2],
                      kn[2],
                      full[3],
                      ks[3],
                      kn[3],
                      (__ubuf__ float*)now.GetPhyAddr());
                else
                  SaraWideSoftmaxFp32<false, -1, PROB_PITCH>(
                      (__ubuf__ float*)scores.GetPhyAddr(),
                      (__ubuf__ float*)mx.GetPhyAddr(),
                      (__ubuf__ float*)sums.GetPhyAddr(),
                      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                      false,
                      vfscale,
                      (__ubuf__ int*)rr.GetPhyAddr(),
                      (__ubuf__ int*)st.GetPhyAddr(),
                      (__ubuf__ int*)en.GetPhyAddr(),
                      uniformRows,
                      rowRule,
                      rowStart,
                      rowEnd,
                      first,
                      full[0],
                      ks[0],
                      kn[0],
                      full[1],
                      ks[1],
                      kn[1],
                      full[2],
                      ks[2],
                      kn[2],
                      full[3],
                      ks[3],
                      kn[3],
                      (__ubuf__ float*)now.GetPhyAddr());
              } else {
                if (smallTiles - tick * pages < 4) {
                  if (smallTiles - tick * pages == 1) {
                    if (anyMask)
                      SaraTailSoftmaxMasked<1,
                                            half,
                                            512,
                                            false,
                                            true,
                                            PROB_PITCH>(
                          (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                          (__ubuf__ float*)mx.GetPhyAddr(),
                          (__ubuf__ float*)sums.GetPhyAddr(),
                          (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                          false,
                          vfscale,
                          (__ubuf__ int*)rr.GetPhyAddr(),
                          (__ubuf__ int*)st.GetPhyAddr(),
                          (__ubuf__ int*)en.GetPhyAddr(),
                          uniformRows,
                          rowRule,
                          rowStart,
                          rowEnd,
                          first,
                          full[0],
                          ks[0],
                          kn[0],
                          full[1],
                          ks[1],
                          kn[1],
                          full[2],
                          ks[2],
                          kn[2],
                          full[3],
                          ks[3],
                          kn[3],
                          (__ubuf__ float*)now.GetPhyAddr());
                    else
                      SaraTailSoftmax<1,
                                      false,
                                      half,
                                      512,
                                      false,
                                      -1,
                                      true,
                                      PROB_PITCH>(
                          (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                          (__ubuf__ float*)mx.GetPhyAddr(),
                          (__ubuf__ float*)sums.GetPhyAddr(),
                          (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                          false,
                          vfscale,
                          (__ubuf__ int*)rr.GetPhyAddr(),
                          (__ubuf__ int*)st.GetPhyAddr(),
                          (__ubuf__ int*)en.GetPhyAddr(),
                          uniformRows,
                          rowRule,
                          rowStart,
                          rowEnd,
                          first,
                          full[0],
                          ks[0],
                          kn[0],
                          full[1],
                          ks[1],
                          kn[1],
                          full[2],
                          ks[2],
                          kn[2],
                          full[3],
                          ks[3],
                          kn[3],
                          (__ubuf__ float*)now.GetPhyAddr());
                  } else if (smallTiles - tick * pages == 2) {
                    if (anyMask)
                      SaraTailSoftmaxMasked<2,
                                            half,
                                            512,
                                            false,
                                            true,
                                            PROB_PITCH>(
                          (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                          (__ubuf__ float*)mx.GetPhyAddr(),
                          (__ubuf__ float*)sums.GetPhyAddr(),
                          (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                          false,
                          vfscale,
                          (__ubuf__ int*)rr.GetPhyAddr(),
                          (__ubuf__ int*)st.GetPhyAddr(),
                          (__ubuf__ int*)en.GetPhyAddr(),
                          uniformRows,
                          rowRule,
                          rowStart,
                          rowEnd,
                          first,
                          full[0],
                          ks[0],
                          kn[0],
                          full[1],
                          ks[1],
                          kn[1],
                          full[2],
                          ks[2],
                          kn[2],
                          full[3],
                          ks[3],
                          kn[3],
                          (__ubuf__ float*)now.GetPhyAddr());
                    else
                      SaraTailSoftmax<2,
                                      false,
                                      half,
                                      512,
                                      false,
                                      -1,
                                      true,
                                      PROB_PITCH>(
                          (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                          (__ubuf__ float*)mx.GetPhyAddr(),
                          (__ubuf__ float*)sums.GetPhyAddr(),
                          (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                          false,
                          vfscale,
                          (__ubuf__ int*)rr.GetPhyAddr(),
                          (__ubuf__ int*)st.GetPhyAddr(),
                          (__ubuf__ int*)en.GetPhyAddr(),
                          uniformRows,
                          rowRule,
                          rowStart,
                          rowEnd,
                          first,
                          full[0],
                          ks[0],
                          kn[0],
                          full[1],
                          ks[1],
                          kn[1],
                          full[2],
                          ks[2],
                          kn[2],
                          full[3],
                          ks[3],
                          kn[3],
                          (__ubuf__ float*)now.GetPhyAddr());
                  } else if (smallTiles - tick * pages == 3) {
                    if (anyMask)
                      SaraTailSoftmaxMasked<3,
                                            half,
                                            512,
                                            false,
                                            true,
                                            PROB_PITCH>(
                          (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                          (__ubuf__ float*)mx.GetPhyAddr(),
                          (__ubuf__ float*)sums.GetPhyAddr(),
                          (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                          false,
                          vfscale,
                          (__ubuf__ int*)rr.GetPhyAddr(),
                          (__ubuf__ int*)st.GetPhyAddr(),
                          (__ubuf__ int*)en.GetPhyAddr(),
                          uniformRows,
                          rowRule,
                          rowStart,
                          rowEnd,
                          first,
                          full[0],
                          ks[0],
                          kn[0],
                          full[1],
                          ks[1],
                          kn[1],
                          full[2],
                          ks[2],
                          kn[2],
                          full[3],
                          ks[3],
                          kn[3],
                          (__ubuf__ float*)now.GetPhyAddr());
                    else
                      SaraTailSoftmax<3,
                                      false,
                                      half,
                                      512,
                                      false,
                                      -1,
                                      true,
                                      PROB_PITCH>(
                          (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                          (__ubuf__ float*)mx.GetPhyAddr(),
                          (__ubuf__ float*)sums.GetPhyAddr(),
                          (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                          false,
                          vfscale,
                          (__ubuf__ int*)rr.GetPhyAddr(),
                          (__ubuf__ int*)st.GetPhyAddr(),
                          (__ubuf__ int*)en.GetPhyAddr(),
                          uniformRows,
                          rowRule,
                          rowStart,
                          rowEnd,
                          first,
                          full[0],
                          ks[0],
                          kn[0],
                          full[1],
                          ks[1],
                          kn[1],
                          full[2],
                          ks[2],
                          kn[2],
                          full[3],
                          ks[3],
                          kn[3],
                          (__ubuf__ float*)now.GetPhyAddr());
                  }
                } else if (anyMask)
                  SaraWideSoftmaxMasked<true, true, PROB_PITCH>(
                      (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                      (__ubuf__ float*)mx.GetPhyAddr(),
                      (__ubuf__ float*)sums.GetPhyAddr(),
                      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                      false,
                      vfscale,
                      (__ubuf__ int*)rr.GetPhyAddr(),
                      (__ubuf__ int*)st.GetPhyAddr(),
                      (__ubuf__ int*)en.GetPhyAddr(),
                      uniformRows,
                      rowRule,
                      rowStart,
                      rowEnd,
                      first,
                      full[0],
                      ks[0],
                      kn[0],
                      full[1],
                      ks[1],
                      kn[1],
                      full[2],
                      ks[2],
                      kn[2],
                      full[3],
                      ks[3],
                      kn[3],
                      (__ubuf__ float*)now.GetPhyAddr());
                else
                  SaraWideSoftmax<false, -1, true, true, PROB_PITCH>(
                      (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                      (__ubuf__ float*)mx.GetPhyAddr(),
                      (__ubuf__ float*)sums.GetPhyAddr(),
                      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                      false,
                      vfscale,
                      (__ubuf__ int*)rr.GetPhyAddr(),
                      (__ubuf__ int*)st.GetPhyAddr(),
                      (__ubuf__ int*)en.GetPhyAddr(),
                      uniformRows,
                      rowRule,
                      rowStart,
                      rowEnd,
                      first,
                      full[0],
                      ks[0],
                      kn[0],
                      full[1],
                      ks[1],
                      kn[1],
                      full[2],
                      ks[2],
                      kn[2],
                      full[3],
                      ks[3],
                      kn[3],
                      (__ubuf__ float*)now.GetPhyAddr());
              }
            }
            CrossCoreSetFlag<4, PIPE_V>(ss);
            if constexpr (DEFAULT_SCALE) CrossCoreWaitFlag<4, PIPE_V>(2);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            if (queryRows == 128 || vid == 0) {
              DataCopy(pr[(DEFAULT_SCALE ? 0 : ps) * 65536 + vid * 1024],
                       ph,
                       DataCopyParams(((smallTiles - tick * pages) < pages
                                           ? smallTiles - tick * pages
                                           : pages) *
                                          8,
                                      64,
                                      PROB_PITCH - 64,
                                      64));
              if (residual)
                DataCopy(
                    pr[(DEFAULT_SCALE ? 0 : ps) * 65536 + 32768 + vid * 1024],
                    pl,
                    DataCopyParams(16, 64, PROB_PITCH - 64, 64));
            }
            CrossCoreSetFlag<4, PIPE_MTE3>(2 + (DEFAULT_SCALE ? 0 : ps));
            SetFlag<HardEvent::MTE3_V>(0);
            if (queryRows == 128 || vid == 0) {
              SaraUpdateRows((__ubuf__ float*)mx.GetPhyAddr(),
                             (__ubuf__ float*)sums.GetPhyAddr(),
                             (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                             (__ubuf__ float*)now.GetPhyAddr());
            }
          }
          if (privateDiagonal && tick + 1 == tiles) {
            int rows = qend - qstart - (int)vid * 64;
            rows = rows < 0 ? 0 : rows > 64 ? 64 : rows;
            if (rows > 0) {
              SetFlag<HardEvent::V_MTE2>(0);
              WaitFlag<HardEvent::V_MTE2>(0);
              if constexpr (KEEP_QUERY) {
                DataCopyPad(
                    privateTmp,
                    V[((int64_t)(packed + vid * 64) * num_kv_heads + kvhead) *
                      128],
                    DataCopyExtParams{(uint16_t)rows,
                                      256,
                                      (uint32_t)(num_kv_heads - 1) * 256,
                                      0,
                                      0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
              } else {
                DataCopyPad(privateTmp,
                            Q[((int64_t)(packed + vid * 64) * 8 + head) * 128],
                            DataCopyExtParams{(uint16_t)rows, 256, 1792, 0, 0},
                            DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                DataCopyPad(
                    privateTmp[8192],
                    K[((int64_t)(packed + vid * 64) * num_kv_heads + kvhead) *
                      128],
                    DataCopyExtParams{(uint16_t)rows,
                                      256,
                                      (uint32_t)(num_kv_heads - 1) * 256,
                                      0,
                                      0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                DataCopyPad(
                    privateTmp[16384],
                    V[((int64_t)(packed + vid * 64) * num_kv_heads + kvhead) *
                      128],
                    DataCopyExtParams{(uint16_t)rows,
                                      256,
                                      (uint32_t)(num_kv_heads - 1) * 256,
                                      0,
                                      0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
              }
              SetFlag<HardEvent::MTE2_V>(1);
            }
          }
        }
      }
      if (tick >= 1) {
        const int pv = tick - 1, ps = pv % 2;
        int ks[4], kn[4], ki[4];
        for (int h = 0; h < pages; ++h) {
          int i = pv * pages + h;
          ki[h] = i >= gap0 && gap > 0 ? i + gap : i;
          ks[h] = ki[h] * 128;
          kn[h] =
              i < smallTiles ? (kend - ks[h] < 128 ? kend - ks[h] : 128) : 0;
        }
        if ASCEND_IS_AIV {
          CrossCoreWaitFlag<4, PIPE_V>(5);
          if constexpr (KEEP_QUERY) {
            if (tick == tiles && privateDiagonal)
              CrossCoreWaitFlag<4, PIPE_V>(6);
          }
          if (queryRows == 128 || vid == 0) {
            if (tick == tiles) {
              WaitFlag<HardEvent::MTE3_V>(0);
#define SARA_FINISH(LOW)                             \
  SaraFinalize128<LOW, half, AccType>(               \
      (__ubuf__ AccType*)acc.GetPhyAddr(),           \
      (__ubuf__ float*)otmp.GetPhyAddr(),            \
      (__ubuf__ half*)obtmp.GetPhyAddr(),            \
      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(), \
      (__ubuf__ float*)sums.GetPhyAddr(),            \
      (__ubuf__ bfloat16_t*)ph.GetPhyAddr())
              if (privateDiagonal) {
                int rows = qend - qstart - (int)vid * 64;
                rows = rows < 0 ? 0 : rows > 64 ? 64 : rows;
                if (rows > 0) {
                  WaitFlag<HardEvent::MTE2_V>(1);
                  if constexpr (KEEP_QUERY) {
                    SaraFinishPrivateFromCube<AccType>(
                        (__ubuf__ AccType*)acc.GetPhyAddr(),
                        (__ubuf__ half*)obtmp.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ half*)privateScores.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)privateTmp.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph[24576].GetPhyAddr(),
                        rows,
                        (__ubuf__ float*)privateTmp[8192].GetPhyAddr());
                  } else {
                    SaraFinishPrivatePacked(
                        (__ubuf__ float*)acc.GetPhyAddr(),
                        (__ubuf__ half*)obtmp.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)privateTmp.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)privateTmp[8192].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)privateTmp[16384].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph[24576].GetPhyAddr(),
                        scale,
                        rows,
                        (__ubuf__ float*)privateTmp[24576].GetPhyAddr());
                  }
                  PipeBarrier<PIPE_ALL>();
                }
              } else if (accurate)
                SARA_FINISH(false);
              else
                SARA_FINISH(true);
#undef SARA_FINISH
            } else if (pv == 0) {
              if constexpr (AscendC::IsSameType<AccType, half>::value)
                SaraFirstPv<half, 8192, half>(
                    (__ubuf__ half*)acc.GetPhyAddr(),
                    (__ubuf__ half*)obtmp.GetPhyAddr());
              else {
                if (accurate)
                  SaraFirstPv<float, 8192>((__ubuf__ float*)acc.GetPhyAddr(),
                                           (__ubuf__ float*)otmp.GetPhyAddr());
                else
                  SaraFirstPv<half, 8192>((__ubuf__ float*)acc.GetPhyAddr(),
                                          (__ubuf__ half*)obtmp.GetPhyAddr());
              }
            } else {
              if (accurate)
                SaraStreamRescale(
                    (__ubuf__ float*)acc.GetPhyAddr(),
                    (__ubuf__ float*)otmp.GetPhyAddr(),
                    (__ubuf__ float*)alphas[ps * 64].GetPhyAddr());
              else
                SaraNarrowRescale<half, AccType>(
                    (__ubuf__ AccType*)acc.GetPhyAddr(),
                    (__ubuf__ half*)obtmp.GetPhyAddr(),
                    (__ubuf__ float*)alphas[ps * 64].GetPhyAddr());
            }
          } else if (tick == tiles) {
            WaitFlag<HardEvent::MTE3_V>(0);
          }
          if constexpr (KEEP_QUERY) {
            if (tick == tiles && privateDiagonal)
              CrossCoreSetFlag<4, PIPE_V>(((tiles - 1) & 1) ^ 1);
          }
          CrossCoreSetFlag<4, PIPE_V>(5);
        }
      }
    }

    if ASCEND_IS_AIV {
      SetFlag<HardEvent::V_MTE3>(0);
      WaitFlag<HardEvent::V_MTE3>(0);
      int valid = qend - qstart - (int)vid * 64;
      valid = valid < 0 ? 0 : valid > 64 ? 64 : valid;
      tl::ascend::copy_ub_to_gm<bfloat16_t, 128, 64>(
          O[((int64_t)(packed + vid * 64) * 8 + head) * 128],
          privateDiagonal ? ph[24576] : ph,
          8 * 128,
          valid,
          128);
      SetFlag<HardEvent::MTE3_V>(0);
    }
  }
  if ASCEND_IS_AIC {
    WaitFlag<HardEvent::MTE1_MTE2>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(1);
    WaitFlag<HardEvent::MTE1_MTE2>(2);
    if constexpr (KEEP_QUERY) WaitFlag<HardEvent::MTE1_MTE2>(6);
    if constexpr (DEFAULT_SCALE) {
      WaitFlag<HardEvent::MTE1_MTE2>(4);
      WaitFlag<HardEvent::MTE1_MTE2>(5);
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    if constexpr (KEEP_QUERY) WaitFlag<HardEvent::M_MTE1>(6);
    if constexpr (!DEFAULT_SCALE) WaitFlag<HardEvent::FIX_M>(0);
    SaraStreamBothWaitFix(0);
    SaraStreamBothWaitFix(1);
    SaraStreamBothWaitFix(5);
  }
  if ASCEND_IS_AIV {
    for (int i = 2; i < 4; ++i) CrossCoreWaitFlag<4, PIPE_V>(i);
    WaitFlag<HardEvent::MTE3_V>(0);
    if constexpr (KEEP_QUERY) WaitFlag<HardEvent::MTE3_V>(2);
  }
  PipeBarrier<PIPE_ALL>();
}
// Prepare all row normalization coefficients together, then update channels.
template <int32_t DIM>
CATLASS_DEVICE_SIMD_VF void SaraPreparePrivateSmallWeights(
    __ubuf__ float* sums,
    __ubuf__ float* maxima,
    __ubuf__ bfloat16_t* q,
    __ubuf__ bfloat16_t* k,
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
  auto all = CreateMask<float, MaskPattern::ALL>();
  auto full16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
  uint32_t dc = DIM / 2;
  auto dotMask = UpdateMask<float>(dc);
  RegTensor<bfloat16_t> qb, kb;
  RegTensor<float> q0, q1, k0, k1, diag, m, mnew, alpha, selfp, sum, denom, one;
  Duplicate(diag, 0.0f, all);
  StoreAlign(scratch, diag, all);
  UnalignReg pack;
  auto ptr = scratch;
  uint16_t row = 0;
  if constexpr (DIM == 64) {
    // Each half-register holds the even or odd products for one row.
    MaskReg secondRow;
    MaskNot(secondRow, dotMask, all);
    for (; row + 1 < rows; row += 2) {
      LoadAlign(qb, q + row * DIM);
      LoadAlign(kb, k + row * DIM);
      Cast<float, bfloat16_t, up0>(q0, qb, full16);
      Cast<float, bfloat16_t, up1>(q1, qb, full16);
      Cast<float, bfloat16_t, up0>(k0, kb, full16);
      Cast<float, bfloat16_t, up1>(k1, kb, full16);
      Mul(q0, q0, k0, all);
      Mul(q1, q1, k1, all);
      Add(diag, q0, q1, all);
      ReduceSum(q0, diag, dotMask);
      ReduceSum(q1, diag, secondRow);
      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(ptr, q0, pack, 1);
      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(ptr, q1, pack, 1);
    }
  }
  for (; row < rows; ++row) {
    LoadAlign(qb, q + row * DIM);
    LoadAlign(kb, k + row * DIM);
    Cast<float, bfloat16_t, up0>(q0, qb, full16);
    Cast<float, bfloat16_t, up1>(q1, qb, full16);
    Cast<float, bfloat16_t, up0>(k0, kb, full16);
    Cast<float, bfloat16_t, up1>(k1, kb, full16);
    Mul(q0, q0, k0, dotMask);
    Mul(q1, q1, k1, dotMask);
    Add(diag, q0, q1, dotMask);
    ReduceSum(diag, diag, dotMask);
    StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(ptr, diag, pack, 1);
  }
  StoreUnAlignPost(ptr, pack, 0);
  LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
  LoadAlign(diag, scratch);
  Muls(diag, diag, scale, all);
  LoadAlign(m, maxima);
  LoadAlign(sum, sums);
  Max(mnew, m, diag, all);
  FusedExpSub(alpha, m, mnew, all);
  FusedExpSub(selfp, diag, mnew, all);
  Mul(denom, sum, alpha, all);
  Add(denom, denom, selfp, all);
  Duplicate(one, 1.0f, all);
  Div(denom, one, denom, all);
  StoreAlign(scratch, alpha, all);
  StoreAlign(scratch + 64, selfp, all);
  StoreAlign(scratch + 128, denom, all);
  LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

template <int32_t DIM>
CATLASS_DEVICE_SIMD_VF void SaraFinishPrivateSmallPacked(
    __ubuf__ float* acc,
    __ubuf__ float* current,
    __ubuf__ float* factors,
    __ubuf__ bfloat16_t* v,
    int rows,
    __ubuf__ float* scratch,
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
  constexpr static CastTrait roundBf16 = {RegLayout::ZERO,
                                          SatMode::SAT,
                                          MaskMergeMode::ZEROING,
                                          AscendC::RoundMode::CAST_RINT};
  auto full16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
  uint32_t count = DIM;
  auto outMask = UpdateMask<float>(count);
  RegTensor<bfloat16_t> vb;
  RegTensor<float> v0, v1, vlo, vhi, a, b, alpha, selfp, f, denom;
  for (uint16_t row = 0; row < rows; ++row) {
    LoadAlign<float, LoadDist::DIST_BRC_B32>(alpha, scratch + row);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(selfp, scratch + 64 + row);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(denom, scratch + 128 + row);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(f, factors + row);
    LoadAlign(a, acc + row * DIM);
    LoadAlign(b, current + row * DIM);
    FusedMulDstAdd(a, f, b, outMask);
    Mul(a, a, alpha, outMask);
    LoadAlign(vb, v + row * DIM);
    Cast<float, bfloat16_t, up0>(v0, vb, full16);
    Cast<float, bfloat16_t, up1>(v1, vb, full16);
    Interleave(vlo, vhi, v0, v1);
    Mul(vlo, vlo, selfp, outMask);
    Add(a, a, vlo, outMask);
    Mul(a, a, denom, outMask);
    if constexpr (DIM == 64) {
      Cast<bfloat16_t, float, roundBf16>(vb, a, outMask);
      StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(
          output + row * DIM, vb, outMask);
    } else {
      StoreAlign(acc + row * DIM, a, outMask);
    }
  }
}

template <int32_t HEAD_DIM>
CATLASS_DEVICE_SIMD_VF void SaraStreamRescaleSmall(__ubuf__ float* acc,
                                                   __ubuf__ float* current,
                                                   __ubuf__ float* factors) {
  using namespace AscendC::MicroAPI;
  uint32_t count = HEAD_DIM;
  auto mask = UpdateMask<float>(count);
  RegTensor<float> f, a0, b0;
  for (uint16_t r = 0; r < 64; ++r) {
    LoadAlign<float, LoadDist::DIST_BRC_B32>(f, factors + r);
    LoadAlign(a0, acc + r * HEAD_DIM);
    LoadAlign(b0, current + r * HEAD_DIM);
    FusedMulDstAdd(a0, f, b0, mask);
    StoreAlign(acc + r * HEAD_DIM, a0, mask);
  }
}

template <int32_t HEAD_DIM>
__aicore__ inline void SaraLoadKVHalfSmall(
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
    InitConstValue(dst, {1, 16 * HEAD_DIM, 0, 0});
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
      tl::ascend::copy_gm_to_l1<bfloat16_t, 256, HEAD_DIM>(
          dst,
          cache[((int64_t)page0 * 128 * heads + head) * HEAD_DIM],
          heads * HEAD_DIM,
          128 + n1,
          HEAD_DIM,
          false);
    else
      tl::ascend::copy_gm_to_l1<bfloat16_t, 256, HEAD_DIM>(
          dst,
          live[((int64_t)(packed + ks0 - qstart) * heads + head) * HEAD_DIM],
          heads * HEAD_DIM,
          128 + n1,
          HEAD_DIM,
          false);
  } else {
    if (n0 > 0) {
      if (c0)
        tl::ascend::copy_gm_to_l1<bfloat16_t, 256, HEAD_DIM>(
            dst,
            cache[((int64_t)page0 * 128 * heads + head) * HEAD_DIM],
            heads * HEAD_DIM,
            n0,
            HEAD_DIM,
            false);
      else
        tl::ascend::copy_gm_to_l1<bfloat16_t, 256, HEAD_DIM>(
            dst,
            live[((int64_t)(packed + ks0 - qstart) * heads + head) * HEAD_DIM],
            heads * HEAD_DIM,
            n0,
            HEAD_DIM,
            false);
    }
    if (n1 > 0) {
      if (c1)
        tl::ascend::copy_gm_to_l1<bfloat16_t, 256, HEAD_DIM>(
            dst[2048],
            cache[((int64_t)page1 * 128 * heads + head) * HEAD_DIM],
            heads * HEAD_DIM,
            n1,
            HEAD_DIM,
            false);
      else
        tl::ascend::copy_gm_to_l1<bfloat16_t, 256, HEAD_DIM>(
            dst[2048],
            live[((int64_t)(packed + ks1 - qstart) * heads + head) * HEAD_DIM],
            heads * HEAD_DIM,
            n1,
            HEAD_DIM,
            false);
    }
  }
}

template <int DIM>
__aicore__ inline void SaraSmallScaledScoreFix(
    const AscendC::LocalTensor<half>& dst,
    const AscendC::LocalTensor<float>& src,
    int stride,
    int cols) {
  AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> p;
  p.mSize = 64;
  p.nSize = cols;
  p.srcStride = 128;
  p.dstStride = stride;
  p.quantPre = QuantMode_t::QF322F16_PRE;
  p.deqScalar = DIM == 64 ? 0x3e000000ULL : 0x3e3504f3ULL;
  p.reluEn = false;
  p.unitFlag = 3;
  p.dualDstCtl = 0;
  p.subBlockId = false;
  AscendC::Fixpipe<half, float, SARA_FIX_UB_CFG>(dst, src, p);
  p.subBlockId = true;
  AscendC::Fixpipe<half, float, SARA_FIX_UB_CFG>(dst, src[1024], p);
}
template <int32_t HeadDim>
__aicore__ inline int SaraSmallWaveRank(int wave, int core,
                                       int cores, int tasks) {
  const int start = wave * cores;
  const bool fullWave = tasks - start >= cores;
  const bool reverse = (wave & 1) && (HeadDim != 64 || fullWave);
  return start + (reverse ? cores - 1 - core : core);
}

template <int32_t HEAD_DIM>
__aicore__ inline void SegmentAttentionStreamSmall(
    GM_ADDR Q_handle,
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
    int64_t runtime_batch,
    int64_t max_segs,
    int64_t max_blocks) {
  using namespace AscendC;
  constexpr int64_t batch = 1;

  InitSocState();
  if ASCEND_IS_AIC {
    AscendC::SetMMRowMajor();
  }
  GlobalTensor<bfloat16_t> Q, K, V, O, KC, VC;
  GlobalTensor<int> QS, OFF, RULE, PREF, BT;
  GlobalTensor<float> SCALE;
  Q.SetGlobalBuffer((__gm__ bfloat16_t*)Q_handle);
  K.SetGlobalBuffer((__gm__ bfloat16_t*)K_handle);
  V.SetGlobalBuffer((__gm__ bfloat16_t*)V_handle);
  O.SetGlobalBuffer((__gm__ bfloat16_t*)Output_handle);
  KC.SetGlobalBuffer((__gm__ bfloat16_t*)key_cache_handle);
  VC.SetGlobalBuffer((__gm__ bfloat16_t*)value_cache_handle);
  QS.SetGlobalBuffer((__gm__ int*)q_seq_starts_handle);
  OFF.SetGlobalBuffer((__gm__ int*)segment_offsets_handle);
  RULE.SetGlobalBuffer((__gm__ int*)segment_rules_handle);
  PREF.SetGlobalBuffer((__gm__ int*)prefix_lens_handle);
  BT.SetGlobalBuffer((__gm__ int*)block_table_handle);
  SCALE.SetGlobalBuffer((__gm__ float*)sm_scale_handle);
  const float scale = SCALE.GetValue(0);
  auto ql = LocalTensor<bfloat16_t>(TPosition::A1, 0, 16384);
  auto kl = LocalTensor<bfloat16_t>(TPosition::A1, 32768, 65536);
  auto vl = LocalTensor<bfloat16_t>(TPosition::A1, 32768, 65536);
  auto pr = LocalTensor<bfloat16_t>(TPosition::A1, 163840, 4 * 32768);
  auto a = LocalTensor<bfloat16_t>(TPosition::A2, 0, 32768);
  auto b = LocalTensor<bfloat16_t>(TPosition::B2, 0, 32768);
  auto c = LocalTensor<float>(TPosition::CO1, 0, 65536);
  auto scores = LocalTensor<float>(TPosition::VECCALC, 0, 32768);
  auto bscores = LocalTensor<half>(TPosition::VECCALC, 0, 65536);
  auto mx = LocalTensor<float>(TPosition::VECCALC, 247808, 64);
  auto sums = LocalTensor<float>(TPosition::VECCALC, 248064, 64);
  auto now = LocalTensor<float>(TPosition::VECCALC, 248320, 64);
  auto alphas = LocalTensor<float>(TPosition::VECCALC, 248576, 2 * 64);
  auto rr = LocalTensor<int>(TPosition::VECCALC, 249088, 64);
  auto st = LocalTensor<int>(TPosition::VECCALC, 249344, 64);
  auto en = LocalTensor<int>(TPosition::VECCALC, 249600, 64);
  auto metaOff = LocalTensor<int>(TPosition::VECCALC, 250112, 256);
  auto metaRule = LocalTensor<int>(TPosition::VECCALC, 251136, 256);
  uint32_t cid = GetBlockIdx(), vid = GetSubBlockIdx();
  if ASCEND_IS_AIV {
    cid /= 2;
  }
  constexpr int request = 0, base = 0;
  const int firstPacked = QS.GetValue(0);
  const int prefix = PREF.GetValue(0);
  const int length = OFF.GetValue(max_segs);
  const auto interaction = GetSegmentInteraction(OFF, RULE, 0, max_segs);
  const int suffixStart = OFF.GetValue(max_segs - 1);
  const int tasks = ((QS.GetValue(1) - firstPacked + 127) / 128) * 8;
  if ASCEND_IS_AIC {
    SetFlag<HardEvent::MTE1_MTE2>(0);
    SetFlag<HardEvent::MTE1_MTE2>(1);
    SetFlag<HardEvent::MTE1_MTE2>(2);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);

    for (int i = 2; i < 4; ++i) SaraStreamBothSetMte1(i);
  }
  if ASCEND_IS_AIV {
    CrossCoreSetFlag<4, PIPE_V>(0);
    CrossCoreSetFlag<4, PIPE_V>(1);
    CrossCoreSetFlag<4, PIPE_V>(5);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(2);
  }
  bool queryPrefetched = false;
  for (int it = 0; it < (tasks + core_num - 1) / core_num; ++it) {
    const int rank = SaraSmallWaveRank<HEAD_DIM>(it, cid, core_num, tasks);
    if (rank >= tasks) break;
    const int task = tasks - 1 - rank;
    const int tile = task / 8;
    const int qstart = prefix + tile * 128;
    const int packed = firstPacked + tile * 128;
    const int qend = qstart + 128 < length ? qstart + 128 : length;
    const bool overlap = qstart < interaction.end && interaction.begin < qend;
    const int originalKend =
        overlap && qend < interaction.end ? interaction.end : qend;
    const int gapPrefix =
        max_segs < 3 || qstart < interaction.end
            ? qstart
            : qstart >= suffixStart
                ? suffixStart
                : SegmentGapPrefix(OFF, RULE, request, max_segs, qstart, qend);
    const int gap0 = (gapPrefix + 127) / 128, gap1 = qstart / 128;
    const int gap = gapPrefix <= qstart && gap0 < gap1 ? gap1 - gap0 : 0;

    const int head = task % 8, kvhead = head / kv_group;
    constexpr float defaultScale =
        HEAD_DIM == 64 ? 0.125f : 0.1767766922712326f;
    const bool accurate = (qstart - prefix < 128) || scale != defaultScale;
    const bool residual = scale != defaultScale;
    const bool privateDiagonal = gapPrefix > 0 &&
                                 !accurate && qstart >= interaction.end &&
                                 gapPrefix <= qstart &&
                                 gapPrefix >= interaction.end;
    const int kend = privateDiagonal ? gapPrefix : originalKend;
    const int smallTiles = privateDiagonal ? (gapPrefix + 127) / 128
                                           : (originalKend + 127) / 128 - gap;

    const int pages = accurate ? 2 : 4;
    const int tiles = (smallTiles + pages - 1) / pages;
    auto otmp = LocalTensor<float>(TPosition::VECCALC, 231424, 64 * HEAD_DIM);
    auto obtmp = LocalTensor<bfloat16_t>(TPosition::VECCALC, 231424, 8192);
    auto acc = LocalTensor<float>(TPosition::VECCALC, 198656, 8192);
    auto ph = LocalTensor<bfloat16_t>(TPosition::VECCALC, 131072, 33792);
    // The last score is consumed before these row inputs reuse its UB storage.
    constexpr int privateElems = HEAD_DIM == 64 ? 12288 + 64 : 6144 + 128;
    constexpr int privateScratch = (privateElems + 127) / 128 * 128;
    auto privateInputs =
        LocalTensor<bfloat16_t>(TPosition::VECCALC, 0, privateScratch + 384);

    auto pl = LocalTensor<bfloat16_t>(TPosition::VECCALC, 164352, 16640);
    if ASCEND_IS_AIC {
      SaraStreamBothWaitFix(5);
      if (!queryPrefetched) {
        WaitFlag<HardEvent::MTE1_MTE2>(2);
        tl::ascend::copy_gm_to_l1<bfloat16_t, 128, HEAD_DIM>(
            ql,
            Q[((int64_t)packed * 8 + head) * HEAD_DIM],
            8 * HEAD_DIM,
            qend - qstart,
            HEAD_DIM,
            true);
        SetFlag<HardEvent::MTE2_MTE1>(2);
      }
      WaitFlag<HardEvent::MTE2_MTE1>(2);
      queryPrefetched = false;
    }
    int rowRule = 0, rowStart = 0, rowEnd = 0;
    bool uniformRows = false;
    if ASCEND_IS_AIV {
      const int first = qstart + vid * 64;
      int lo = first >= suffixStart ? max_segs - 1 : 0;
      int hi = first < interaction.begin ? 0 : max_segs - 1;
      while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (OFF.GetValue(base + mid + 1) <= first)
          lo = mid + 1;
        else
          hi = mid;
      }
      int seg = lo;
      rowRule = RULE.GetValue(seg);
      rowStart = OFF.GetValue(base + seg);
      rowEnd = OFF.GetValue(base + seg + 1);
      uniformRows = first + 63 < rowEnd;
      if (!uniformRows) {
        const int last = first + 63 < length ? first + 63 : length - 1;
        int l = seg, h = max_segs - 1;
        while (l < h) {
          int m = (l + h) / 2;
          if (OFF.GetValue(base + m + 1) <= last)
            l = m + 1;
          else
            h = m;
        }
        const int count = l - seg + 1;
        if (count < 256) {
          DataCopyPad(metaOff,
                      OFF[base + seg],
                      DataCopyExtParams{1, (uint32_t)(count + 1) * 4, 0, 0, 0},
                      DataCopyPadExtParams<int>{false, 0, 0, 0});
          DataCopyPad(metaRule,
                      RULE[seg],
                      DataCopyExtParams{1, (uint32_t)count * 4, 0, 0, 0},
                      DataCopyPadExtParams<int>{false, 0, 0, 0});
          SetFlag<HardEvent::MTE2_V>(0);
          WaitFlag<HardEvent::MTE2_V>(0);
          int steps = 0;
          for (int x = count; x > 0; x >>= 1) ++steps;
          SaraParseRows((__ubuf__ int*)metaOff.GetPhyAddr(),
                        (__ubuf__ int*)metaRule.GetPhyAddr(),
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        first,
                        count,
                        steps);
        } else
          for (int r = 0; r < 64; ++r) {
            while (seg + 1 < max_segs &&
                   OFF.GetValue(base + seg + 1) <= first + r)
              ++seg;
            rr.SetValue(r, RULE.GetValue(seg));
            st.SetValue(r, OFF.GetValue(base + seg));
            en.SetValue(r, OFF.GetValue(base + seg + 1));
          }
      }
      SetMaskNorm();
      SetVectorMask<uint8_t>(0, ~0ULL);
      // First PV assigns every accumulator element before any rescale reads it.
      if (privateDiagonal && tiles <= 1) Duplicate(acc, 0.0f, 64 * HEAD_DIM);

      Duplicate(mx, -1.0e30f, 64);
      Duplicate(sums, 0.0f, 64);
      PipeBarrier<PIPE_V>();
    }
    // QK produces S, then AIC computes the previous P/V while AIV
    // computes current softmax. PV tail stays outside the QK condition.
    for (int tick = 0; tick < tiles + 1; ++tick) {
      if (tick < tiles) {
        int ks[4], kn[4], ki[4];
        for (int h = 0; h < pages; ++h) {
          int i = tick * pages + h;
          ki[h] = i >= gap0 && gap > 0 ? i + gap : i;
          ks[h] = ki[h] * 128;
          kn[h] =
              i < smallTiles ? (kend - ks[h] < 128 ? kend - ks[h] : 128) : 0;
        }
        const int ss = accurate ? 0 : tick % 2, ps = tick % 2;
        if ASCEND_IS_AIC {
          for (int part = 0; part < pages / 2; ++part) {
            WaitFlag<HardEvent::MTE1_MTE2>(part);
            SaraLoadKVHalfSmall<HEAD_DIM>(kl[part * 256 * HEAD_DIM],
                                          K,
                                          KC,
                                          BT,
                                          request,
                                          max_blocks,
                                          prefix,
                                          packed,
                                          qstart,
                                          num_kv_heads,
                                          kvhead,
                                          kend,
                                          smallTiles,
                                          gap0,
                                          gap,
                                          tick,
                                          pages,
                                          part);
            SetFlag<HardEvent::MTE2_MTE1>(part);
          }

          SaraStreamBothWaitFix(ss);
          for (int col = 0; col < pages; ++col) {
            const int slot = col & 1, part = col / 2;
            if (slot == 0) WaitFlag<HardEvent::MTE2_MTE1>(part);
            if (kn[col] > 0) {
              WaitFlag<HardEvent::M_MTE1>(slot);
              if (col < 2)
                tl::ascend::copy_l1_to_l0a<bfloat16_t, 128, HEAD_DIM, false>(
                    a[slot * 16384], ql, 128, HEAD_DIM);
              tl::ascend::copy_l1_to_l0b<bfloat16_t, 256, HEAD_DIM, true>(
                  b[slot * 16384],
                  kl[part * 256 * HEAD_DIM + slot * 2048],
                  HEAD_DIM,
                  accurate ? 128 : ((kn[col] + 15) / 16) * 16);
              SetFlag<HardEvent::MTE1_M>(slot);
              WaitFlag<HardEvent::MTE1_M>(slot);
              tl::ascend::mma<bfloat16_t, float, 128, 128>(
                  a[slot * 16384],
                  b[slot * 16384],
                  c[col * 16384],
                  true,
                  HEAD_DIM,
                  accurate ? 128 : ((kn[col] + 15) / 16) * 16,
                  3);
              SetFlag<HardEvent::M_MTE1>(slot);
            }
            if (slot == 1) SetFlag<HardEvent::MTE1_MTE2>(part);
            if (kn[col] > 0) {
              if (accurate)
                SaraUnitFixToUb<float, true>(
                    scores[col * 128], c[col * 16384], pages * 128, 128);
              else
                SaraSmallScaledScoreFix<HEAD_DIM>(
                    bscores[ss * 32768 + col * 128],
                    c[col * 16384],
                    512,
                    ((kn[col] + 15) / 16) * 16);
            }
            if (slot == 1 && tick >= 1) {
              WaitFlag<HardEvent::MTE1_MTE2>(part);
              SaraLoadKVHalfSmall<HEAD_DIM>(vl[part * 256 * HEAD_DIM],
                                            V,
                                            VC,
                                            BT,
                                            request,
                                            max_blocks,
                                            prefix,
                                            packed,
                                            qstart,
                                            num_kv_heads,
                                            kvhead,
                                            kend,
                                            smallTiles,
                                            gap0,
                                            gap,
                                            tick - 1,
                                            pages,
                                            part);
              SetFlag<HardEvent::MTE2_MTE1>(part);
            }
          }

          SaraStreamBothSetFix(ss);
        }
      }
      if (tick >= 1) {
        const int pv = tick - 1, ps = pv % 2;
        int ks[4], kn[4], ki[4];
        for (int h = 0; h < pages; ++h) {
          int i = pv * pages + h;
          ki[h] = i >= gap0 && gap > 0 ? i + gap : i;
          ks[h] = ki[h] * 128;
          kn[h] =
              i < smallTiles ? (kend - ks[h] < 128 ? kend - ks[h] : 128) : 0;
        }
        if ASCEND_IS_AIC {
          if (tick == tiles)
            for (int part = 0; part < pages / 2; ++part) {
              WaitFlag<HardEvent::MTE1_MTE2>(part);
              SaraLoadKVHalfSmall<HEAD_DIM>(vl[part * 256 * HEAD_DIM],
                                            V,
                                            VC,
                                            BT,
                                            request,
                                            max_blocks,
                                            prefix,
                                            packed,
                                            qstart,
                                            num_kv_heads,
                                            kvhead,
                                            kend,
                                            smallTiles,
                                            gap0,
                                            gap,
                                            pv,
                                            pages,
                                            part);
              SetFlag<HardEvent::MTE2_MTE1>(part);
            }
          if (tick == tiles) {
            SetFlag<HardEvent::MTE1_MTE2>(2);
            const int nextIt = it + 1;
            const int nextRank =
                SaraSmallWaveRank<HEAD_DIM>(nextIt, cid, core_num, tasks);
            if (batch == 1 && nextRank < tasks) {
              const int nextTask = tasks - 1 - nextRank;
              const int nextTile = nextTask / 8, nextHead = nextTask % 8;
              const int nextStart = prefix + nextTile * 128;
              const int nextEnd =
                  nextStart + 128 < length ? nextStart + 128 : length;
              const int nextPacked = firstPacked + nextTile * 128;
              WaitFlag<HardEvent::MTE1_MTE2>(2);
              tl::ascend::copy_gm_to_l1<bfloat16_t, 128, HEAD_DIM>(
                  ql,
                  Q[((int64_t)nextPacked * 8 + nextHead) * HEAD_DIM],
                  8 * HEAD_DIM,
                  nextEnd - nextStart,
                  HEAD_DIM,
                  true);
              SetFlag<HardEvent::MTE2_MTE1>(2);
              queryPrefetched = true;
            }
          }
          SaraStreamBothWaitMte1(2 + ps);

          for (int col = 0; col < pages; ++col) {
            const int slot = col & 1, part = col / 2;
            if (slot == 0) WaitFlag<HardEvent::MTE2_MTE1>(part);
            if (kn[col] > 0)
              for (int low = 0; low < (residual ? 2 : 1); ++low) {
                WaitFlag<HardEvent::M_MTE1>(slot);
                tl::ascend::copy_l1_to_l0a<bfloat16_t, 128, 512, false>(
                    a[slot * 16384],
                    pr[ps * 65536 + low * 32768 + col * 16384],
                    128,
                    accurate ? 128 : ((kn[col] + 15) / 16) * 16);
                if (low == 0)
                  tl::ascend::copy_l1_to_l0b<bfloat16_t, 256, HEAD_DIM, false>(
                      b[slot * 16384],
                      vl[part * 256 * HEAD_DIM + slot * 2048],
                      accurate ? 128 : ((kn[col] + 15) / 16) * 16,
                      HEAD_DIM);
                SetFlag<HardEvent::MTE1_M>(slot);
                WaitFlag<HardEvent::MTE1_M>(slot);
                tl::ascend::mma<bfloat16_t, float, 128, 128>(
                    a[slot * 16384],
                    b[slot * 16384],
                    c,
                    col == 0 && low == 0,
                    accurate ? 128 : ((kn[col] + 15) / 16) * 16,
                    HEAD_DIM,
                    ((col + 1 == pages || kn[col + 1] <= 0) &&
                     low + 1 == (residual ? 2 : 1))
                        ? 3
                        : 2);
                SetFlag<HardEvent::M_MTE1>(slot);
              }
            if (slot == 1) SetFlag<HardEvent::MTE1_MTE2>(part);
          }
          SaraStreamBothSetMte1(2 + ps);

          if (pv > 0) SaraStreamBothWaitFix(5);
          SaraUnitFixToUb<float, true>(otmp, c, HEAD_DIM, HEAD_DIM);
          SaraStreamBothSetFix(5);
        }
      }
      if (tick < tiles) {
        int ks[4], kn[4], ki[4];
        for (int h = 0; h < pages; ++h) {
          int i = tick * pages + h;
          ki[h] = i >= gap0 && gap > 0 ? i + gap : i;
          ks[h] = ki[h] * 128;
          kn[h] =
              i < smallTiles ? (kend - ks[h] < 128 ? kend - ks[h] : 128) : 0;
        }
        const int ss = accurate ? 0 : tick % 2, ps = tick % 2;
        if ASCEND_IS_AIV {
          CrossCoreWaitFlag<4, PIPE_V>(ss);
          const int first = qstart + vid * 64;
          bool full[4];
          bool anyMask = false;
          for (int h = 0; h < pages; ++h) {
            full[h] =
                kn[h] == 128 && ((rowRule == 0 && ks[h] + 128 <= first + 1) ||
                                 (rowRule == 1 && ks[h] + 128 <= rowEnd) ||
                                 (rowRule == 2 && ks[h] + 128 <= rowStart));
            anyMask = anyMask || !full[h];
          }
          if (!accurate) {
            const bool preMasked = !uniformRows && anyMask;
            if (preMasked) {
              int bits = 0;
              for (int h = 0; h < pages; ++h)
                if (!full[h]) bits |= 1 << h;
              SaraMaskMixedBf16Stream(
                  bscores[ss * 32768], rr, st, en, first, pages, ks, kn, bits);
            }
            constexpr int firstRows = HEAD_DIM == 64 ? 48 : 32;
            for (int chunk = 0; chunk < 2; ++chunk) {
              const int rowBase = chunk ? firstRows : 0;
              const int rows = chunk ? 64 - firstRows : firstRows;
              const int probabilityBase = chunk ? (firstRows + 1) * 512 : 0;
              const int first = qstart + (int)vid * 64 + rowBase;
              WaitFlag<HardEvent::MTE3_V>(chunk ? 2 : 0);
              bool full[4], anyMask = false;
              for (int h = 0; h < 4; ++h) {
                full[h] = kn[h] == 128 &&
                          ((rowRule == 0 && ks[h] + 128 <= first + 1) ||
                           (rowRule == 1 && ks[h] + 128 <= rowEnd) ||
                           (rowRule == 2 && ks[h] + 128 <= rowStart));
                if (preMasked) full[h] = true;
                anyMask = anyMask || (h < pages && !full[h]);
              }
#define SARA_CHUNK_ARGS                                                        \
  (__ubuf__ half*)bscores[ss * 32768 + rowBase * 512].GetPhyAddr(),            \
      (__ubuf__ float*)mx[rowBase].GetPhyAddr(),                               \
      (__ubuf__ float*)sums[rowBase].GetPhyAddr(),                             \
      (__ubuf__ float*)alphas[ps * 64 + rowBase].GetPhyAddr(),                 \
      (__ubuf__ bfloat16_t*)ph[probabilityBase].GetPhyAddr(),                    \
      (__ubuf__ bfloat16_t*)ph[probabilityBase].GetPhyAddr(), false, 1.0f,       \
      (__ubuf__ int*)rr[rowBase].GetPhyAddr(),                                 \
      (__ubuf__ int*)st[rowBase].GetPhyAddr(),                                 \
      (__ubuf__ int*)en[rowBase].GetPhyAddr(), uniformRows, rowRule, rowStart, \
      rowEnd, first, full[0], ks[0], kn[0], full[1], ks[1], kn[1], full[2],    \
      ks[2], kn[2], full[3], ks[3], kn[3],                                     \
      (__ubuf__ float*)now[rowBase].GetPhyAddr(), rows
#define SARA_CHUNK_TAIL(N, MASK, STATIC) \
  do { \
    if (chunk == 0) \
      SaraTailSoftmax<N, MASK, half, 512, false, STATIC, true, firstRows + 1>(SARA_CHUNK_ARGS); \
    else \
      SaraTailSoftmax<N, MASK, half, 512, false, STATIC, true, 65 - firstRows>(SARA_CHUNK_ARGS); \
  } while (false)
#define SARA_CHUNK_WIDE(MASK, STATIC) \
  do { \
    if (chunk == 0) \
      SaraWideSoftmax<MASK, STATIC, true, true, firstRows + 1>(SARA_CHUNK_ARGS); \
    else \
      SaraWideSoftmax<MASK, STATIC, true, true, 65 - firstRows>(SARA_CHUNK_ARGS); \
  } while (false)
              const int remaining = smallTiles - tick * pages;
              if (remaining == 1) {
                if (anyMask)
                  SARA_CHUNK_TAIL(1, true, 1);
                else
                  SARA_CHUNK_TAIL(1, false, -1);
              } else if (remaining == 2) {
                if (!anyMask)
                  SARA_CHUNK_TAIL(2, false, -1);
                else if (full[0])
                  SARA_CHUNK_TAIL(2, true, 2);
                else
                  SARA_CHUNK_TAIL(2, true, -1);
              } else if (remaining == 3) {
                if (!anyMask)
                  SARA_CHUNK_TAIL(3, false, -1);
                else if (full[0] && full[1])
                  SARA_CHUNK_TAIL(3, true, 4);
                else
                  SARA_CHUNK_TAIL(3, true, -1);
              } else {
                if (!anyMask)
                  SARA_CHUNK_WIDE(false, -1);
                else if (full[0] && full[1] && full[2])
                  SARA_CHUNK_WIDE(true, 8);
                else
                  SARA_CHUNK_WIDE(true, -1);
              }
#undef SARA_CHUNK_WIDE
#undef SARA_CHUNK_TAIL
#undef SARA_CHUNK_ARGS
              if (chunk == 0) CrossCoreWaitFlag<4, PIPE_V>(2 + ps);
              SetFlag<HardEvent::V_MTE3>(0);
              WaitFlag<HardEvent::V_MTE3>(0);
              const int workPages = smallTiles - tick * pages < pages
                                        ? smallTiles - tick * pages
                                        : pages;
              DataCopy(pr[ps * 65536 + vid * 1024 + rowBase * 16],
                       ph[probabilityBase],
                       DataCopyParams(workPages * 8, rows, 1, 128 - rows));
              SetFlag<HardEvent::MTE3_V>(chunk ? 2 : 0);
            }
            CrossCoreSetFlag<4, PIPE_V>(ss);
            CrossCoreSetFlag<4, PIPE_MTE3>(2 + ps);
          } else {
            WaitFlag<HardEvent::MTE3_V>(0);
            CrossCoreWaitFlag<4, PIPE_V>(2 + ps);
            float vfscale = accurate ? scale : 1.0f;
            if (!uniformRows && anyMask) {
              int bits = 0;
              for (int h = 0; h < pages; ++h)
                if (!full[h]) bits |= (1 << h);
              if (accurate)
                SaraMaskMixedScores(
                    scores, rr, st, en, first, pages, ks, kn, scale, bits);
              else
                SaraMaskMixedBf16Stream(bscores[ss * 32768],
                                        rr,
                                        st,
                                        en,
                                        first,
                                        pages,
                                        ks,
                                        kn,
                                        bits);
              vfscale = 1.0f;
              anyMask = false;
              for (int h = 0; h < pages; ++h) full[h] = true;
            }
            if (accurate) {
              if (residual) {
                if (kn[1] <= 0) {
                  if (full[0])
                    SaraTailSoftmax<1, false, float, 256, true, -1, false, 65>(
                        (__ubuf__ float*)scores.GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                        true,
                        vfscale,
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        uniformRows,
                        rowRule,
                        rowStart,
                        rowEnd,
                        first,
                        full[0],
                        ks[0],
                        kn[0],
                        false,
                        0,
                        0,
                        false,
                        0,
                        0,
                        false,
                        0,
                        0,
                        (__ubuf__ float*)now.GetPhyAddr());
                  else
                    SaraTailSoftmaxMasked<1, float, 256, true, false, 65>(
                        (__ubuf__ float*)scores.GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                        true,
                        vfscale,
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        uniformRows,
                        rowRule,
                        rowStart,
                        rowEnd,
                        first,
                        full[0],
                        ks[0],
                        kn[0],
                        false,
                        0,
                        0,
                        false,
                        0,
                        0,
                        false,
                        0,
                        0,
                        (__ubuf__ float*)now.GetPhyAddr());
                } else {
                  if (full[0] && full[1])
                    SaraStreamSoftmax<false, false, true, 65>(
                        (__ubuf__ float*)scores.GetPhyAddr(),
                        (__ubuf__ float*)now.GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                        true,
                        vfscale,
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        uniformRows,
                        rowRule,
                        rowStart,
                        rowEnd,
                        first,
                        ks[0],
                        kn[0],
                        ks[1],
                        kn[1]);
                  else
                    SaraStreamSoftmax<true, true, true, 65>(
                        (__ubuf__ float*)scores.GetPhyAddr(),
                        (__ubuf__ float*)now.GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                        true,
                        vfscale,
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        uniformRows,
                        rowRule,
                        rowStart,
                        rowEnd,
                        first,
                        ks[0],
                        kn[0],
                        ks[1],
                        kn[1]);
                }

              } else {
                if (kn[1] <= 0) {
                  if (full[0])
                    SaraTailSoftmax<1, false, float, 256, false, -1, false, 65>(
                        (__ubuf__ float*)scores.GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                        true,
                        vfscale,
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        uniformRows,
                        rowRule,
                        rowStart,
                        rowEnd,
                        first,
                        full[0],
                        ks[0],
                        kn[0],
                        false,
                        0,
                        0,
                        false,
                        0,
                        0,
                        false,
                        0,
                        0,
                        (__ubuf__ float*)now.GetPhyAddr());
                  else
                    SaraTailSoftmaxMasked<1, float, 256, false, false, 65>(
                        (__ubuf__ float*)scores.GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                        true,
                        vfscale,
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        uniformRows,
                        rowRule,
                        rowStart,
                        rowEnd,
                        first,
                        full[0],
                        ks[0],
                        kn[0],
                        false,
                        0,
                        0,
                        false,
                        0,
                        0,
                        false,
                        0,
                        0,
                        (__ubuf__ float*)now.GetPhyAddr());
                } else {
                  if (full[0] && full[1])
                    SaraStreamSoftmax<false, false, false, 65>(
                        (__ubuf__ float*)scores.GetPhyAddr(),
                        (__ubuf__ float*)now.GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                        true,
                        vfscale,
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        uniformRows,
                        rowRule,
                        rowStart,
                        rowEnd,
                        first,
                        ks[0],
                        kn[0],
                        ks[1],
                        kn[1]);
                  else
                    SaraStreamSoftmax<true, true, false, 65>(
                        (__ubuf__ float*)scores.GetPhyAddr(),
                        (__ubuf__ float*)now.GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                        true,
                        vfscale,
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        uniformRows,
                        rowRule,
                        rowStart,
                        rowEnd,
                        first,
                        ks[0],
                        kn[0],
                        ks[1],
                        kn[1]);
                }
              }
            } else {
              if (smallTiles - tick * pages < 4) {
                if (smallTiles - tick * pages == 1) {
                  if (anyMask)
                    SaraTailSoftmaxMasked<1, half, 512, false, true, 65>(
                        (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                        false,
                        vfscale,
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        uniformRows,
                        rowRule,
                        rowStart,
                        rowEnd,
                        first,
                        full[0],
                        ks[0],
                        kn[0],
                        full[1],
                        ks[1],
                        kn[1],
                        full[2],
                        ks[2],
                        kn[2],
                        full[3],
                        ks[3],
                        kn[3],
                        (__ubuf__ float*)now.GetPhyAddr());
                  else
                    SaraTailSoftmax<1, false, half, 512, false, -1, true, 65>(
                        (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                        false,
                        vfscale,
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        uniformRows,
                        rowRule,
                        rowStart,
                        rowEnd,
                        first,
                        full[0],
                        ks[0],
                        kn[0],
                        full[1],
                        ks[1],
                        kn[1],
                        full[2],
                        ks[2],
                        kn[2],
                        full[3],
                        ks[3],
                        kn[3],
                        (__ubuf__ float*)now.GetPhyAddr());
                } else if (smallTiles - tick * pages == 2) {
                  if (anyMask)
                    SaraTailSoftmaxMasked<2, half, 512, false, true, 65>(
                        (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                        false,
                        vfscale,
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        uniformRows,
                        rowRule,
                        rowStart,
                        rowEnd,
                        first,
                        full[0],
                        ks[0],
                        kn[0],
                        full[1],
                        ks[1],
                        kn[1],
                        full[2],
                        ks[2],
                        kn[2],
                        full[3],
                        ks[3],
                        kn[3],
                        (__ubuf__ float*)now.GetPhyAddr());
                  else
                    SaraTailSoftmax<2, false, half, 512, false, -1, true, 65>(
                        (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                        false,
                        vfscale,
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        uniformRows,
                        rowRule,
                        rowStart,
                        rowEnd,
                        first,
                        full[0],
                        ks[0],
                        kn[0],
                        full[1],
                        ks[1],
                        kn[1],
                        full[2],
                        ks[2],
                        kn[2],
                        full[3],
                        ks[3],
                        kn[3],
                        (__ubuf__ float*)now.GetPhyAddr());
                } else if (smallTiles - tick * pages == 3) {
                  if (anyMask)
                    SaraTailSoftmaxMasked<3, half, 512, false, true, 65>(
                        (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                        false,
                        vfscale,
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        uniformRows,
                        rowRule,
                        rowStart,
                        rowEnd,
                        first,
                        full[0],
                        ks[0],
                        kn[0],
                        full[1],
                        ks[1],
                        kn[1],
                        full[2],
                        ks[2],
                        kn[2],
                        full[3],
                        ks[3],
                        kn[3],
                        (__ubuf__ float*)now.GetPhyAddr());
                  else
                    SaraTailSoftmax<3, false, half, 512, false, -1, true, 65>(
                        (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                        (__ubuf__ float*)mx.GetPhyAddr(),
                        (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                        false,
                        vfscale,
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        uniformRows,
                        rowRule,
                        rowStart,
                        rowEnd,
                        first,
                        full[0],
                        ks[0],
                        kn[0],
                        full[1],
                        ks[1],
                        kn[1],
                        full[2],
                        ks[2],
                        kn[2],
                        full[3],
                        ks[3],
                        kn[3],
                        (__ubuf__ float*)now.GetPhyAddr());
                }
              } else if (anyMask)
                SaraWideSoftmaxMasked<true, true, 65>(
                    (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                    (__ubuf__ float*)mx.GetPhyAddr(),
                    (__ubuf__ float*)sums.GetPhyAddr(),
                    (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                    false,
                    vfscale,
                    (__ubuf__ int*)rr.GetPhyAddr(),
                    (__ubuf__ int*)st.GetPhyAddr(),
                    (__ubuf__ int*)en.GetPhyAddr(),
                    uniformRows,
                    rowRule,
                    rowStart,
                    rowEnd,
                    first,
                    full[0],
                    ks[0],
                    kn[0],
                    full[1],
                    ks[1],
                    kn[1],
                    full[2],
                    ks[2],
                    kn[2],
                    full[3],
                    ks[3],
                    kn[3],
                    (__ubuf__ float*)now.GetPhyAddr());
              else
                SaraWideSoftmax<false, -1, true, true, 65>(
                    (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                    (__ubuf__ float*)mx.GetPhyAddr(),
                    (__ubuf__ float*)sums.GetPhyAddr(),
                    (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                    false,
                    vfscale,
                    (__ubuf__ int*)rr.GetPhyAddr(),
                    (__ubuf__ int*)st.GetPhyAddr(),
                    (__ubuf__ int*)en.GetPhyAddr(),
                    uniformRows,
                    rowRule,
                    rowStart,
                    rowEnd,
                    first,
                    full[0],
                    ks[0],
                    kn[0],
                    full[1],
                    ks[1],
                    kn[1],
                    full[2],
                    ks[2],
                    kn[2],
                    full[3],
                    ks[3],
                    kn[3],
                    (__ubuf__ float*)now.GetPhyAddr());
            }
            CrossCoreSetFlag<4, PIPE_V>(ss);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(pr[ps * 65536 + vid * 1024],
                     ph,
                     DataCopyParams(((smallTiles - tick * pages) < pages
                                         ? smallTiles - tick * pages
                                         : pages) *
                                        8,
                                    64,
                                    1,
                                    64));
            if (residual)
              DataCopy(pr[ps * 65536 + 32768 + vid * 1024],
                       pl,
                       DataCopyParams(((smallTiles - tick * pages) < pages
                                           ? smallTiles - tick * pages
                                           : pages) *
                                          8,
                                      64,
                                      1,
                                      64));
            CrossCoreSetFlag<4, PIPE_MTE3>(2 + ps);
            SetFlag<HardEvent::MTE3_V>(0);
          }
          SaraUpdateRows((__ubuf__ float*)mx.GetPhyAddr(),
                         (__ubuf__ float*)sums.GetPhyAddr(),
                         (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                         (__ubuf__ float*)now.GetPhyAddr());
          if (privateDiagonal && tick + 1 == tiles) {
            int rows = qend - qstart - (int)vid * 64;
            rows = rows < 0 ? 0 : rows > 64 ? 64 : rows;
            if (rows > 0) {
              SetFlag<HardEvent::V_MTE2>(0);
              WaitFlag<HardEvent::V_MTE2>(0);
              // DMA writes every active row. Vector loads also touch the
              // unused lanes past their last row.
              constexpr int lookAhead = 128 - HEAD_DIM;
              if (rows < 64) {
                Duplicate(privateInputs[rows * HEAD_DIM], (bfloat16_t)0, lookAhead);
                Duplicate(privateInputs[(64 + rows) * HEAD_DIM], (bfloat16_t)0, lookAhead);
              }
              Duplicate(privateInputs[(128 + rows) * HEAD_DIM], (bfloat16_t)0, lookAhead);
              SetFlag<HardEvent::V_MTE2>(1);
              WaitFlag<HardEvent::V_MTE2>(1);
              DataCopyPad(
                  privateInputs,
                  Q[((int64_t)(packed + vid * 64) * 8 + head) * HEAD_DIM],
                  DataCopyExtParams{
                      (uint16_t)rows, 2 * HEAD_DIM, 14 * HEAD_DIM, 0, 0},
                  DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
              DataCopyPad(
                  privateInputs[64 * HEAD_DIM],
                  K[((int64_t)(packed + vid * 64) * num_kv_heads + kvhead) *
                    HEAD_DIM],
                  DataCopyExtParams{(uint16_t)rows,
                                    2 * HEAD_DIM,
                                    (uint32_t)(num_kv_heads - 1) * 2 * HEAD_DIM,
                                    0,
                                    0},
                  DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
              DataCopyPad(
                  privateInputs[128 * HEAD_DIM],
                  V[((int64_t)(packed + vid * 64) * num_kv_heads + kvhead) *
                    HEAD_DIM],
                  DataCopyExtParams{(uint16_t)rows,
                                    2 * HEAD_DIM,
                                    (uint32_t)(num_kv_heads - 1) * 2 * HEAD_DIM,
                                    0,
                                    0},
                  DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
              SetFlag<HardEvent::MTE2_V>(1);
            }
          }
        }
      }
      if (tick >= 1) {
        const int pv = tick - 1, ps = pv % 2;
        int ks[4], kn[4], ki[4];
        for (int h = 0; h < pages; ++h) {
          int i = pv * pages + h;
          ki[h] = i >= gap0 && gap > 0 ? i + gap : i;
          ks[h] = ki[h] * 128;
          kn[h] =
              i < smallTiles ? (kend - ks[h] < 128 ? kend - ks[h] : 128) : 0;
        }
        if ASCEND_IS_AIV {
          if (privateDiagonal && tick == tiles) {
            int rows = qend - qstart - (int)vid * 64;
            rows = rows < 0 ? 0 : rows > 64 ? 64 : rows;
            auto scratch = (__ubuf__ float*)privateInputs[privateScratch].GetPhyAddr();
            if (rows > 0) {
              WaitFlag<HardEvent::MTE2_V>(1);
              SaraPreparePrivateSmallWeights<HEAD_DIM>(
                  (__ubuf__ float*)sums.GetPhyAddr(),
                  (__ubuf__ float*)mx.GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)privateInputs.GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)privateInputs[64 * HEAD_DIM].GetPhyAddr(),
                  scale, rows, scratch);
              PipeBarrier<PIPE_V>();
            }
            CrossCoreWaitFlag<4, PIPE_V>(5);
            if constexpr (HEAD_DIM == 64) WaitFlag<HardEvent::MTE3_V>(0);
            if (rows > 0) {
              SaraFinishPrivateSmallPacked<HEAD_DIM>(
                  (__ubuf__ float*)acc.GetPhyAddr(),
                  (__ubuf__ float*)otmp.GetPhyAddr(),
                  (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)privateInputs[128 * HEAD_DIM].GetPhyAddr(),
                  rows, scratch, (__ubuf__ bfloat16_t*)ph.GetPhyAddr());
            }
          } else {
            CrossCoreWaitFlag<4, PIPE_V>(5);
            if (pv == 0) {
              SaraFirstPv<float, 64 * HEAD_DIM>(
                  (__ubuf__ float*)acc.GetPhyAddr(),
                  (__ubuf__ float*)otmp.GetPhyAddr());
            } else {
              SaraStreamRescaleSmall<HEAD_DIM>(
                  (__ubuf__ float*)acc.GetPhyAddr(),
                  (__ubuf__ float*)otmp.GetPhyAddr(),
                  (__ubuf__ float*)alphas[ps * 64].GetPhyAddr());
            }
          }
          CrossCoreSetFlag<4, PIPE_V>(5);
        }
      }
    }
    if ASCEND_IS_AIV {
      if (!privateDiagonal)
        SaraSmallNormalizeCached<HEAD_DIM>((__ubuf__ float*)acc.GetPhyAddr(),
                                           (__ubuf__ float*)sums.GetPhyAddr());
      if (HEAD_DIM != 64 || !privateDiagonal) {
        WaitFlag<HardEvent::MTE3_V>(0);
        PipeBarrier<PIPE_V>();
        tl::ascend::copy_ub_to_ub<bfloat16_t, float, 64 * HEAD_DIM>(
            ph, acc, 64, HEAD_DIM, HEAD_DIM, 64, HEAD_DIM, HEAD_DIM);
      }
      SetFlag<HardEvent::V_MTE3>(0);
      WaitFlag<HardEvent::V_MTE3>(0);
      int valid = qend - qstart - (int)vid * 64;
      valid = valid < 0 ? 0 : valid > 64 ? 64 : valid;
      tl::ascend::copy_ub_to_gm<bfloat16_t, HEAD_DIM, 64>(
          O[((int64_t)(packed + vid * 64) * 8 + head) * HEAD_DIM],
          ph,
          8 * HEAD_DIM,
          valid,
          HEAD_DIM);
      SetFlag<HardEvent::MTE3_V>(0);
    }
  }
  if ASCEND_IS_AIC {
    WaitFlag<HardEvent::MTE1_MTE2>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(1);
    WaitFlag<HardEvent::MTE1_MTE2>(2);
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);

    SaraStreamBothWaitFix(0);
    SaraStreamBothWaitFix(1);
    SaraStreamBothWaitFix(5);
  }
  if ASCEND_IS_AIV {
    for (int i = 2; i < 4; ++i) CrossCoreWaitFlag<4, PIPE_V>(i);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(2);
  }
  PipeBarrier<PIPE_ALL>();
}

#endif  // SARA_STREAM950_KERNEL_H
