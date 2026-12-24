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

#ifndef SARA_PREFIX_EPOCH_KERNEL_H
#define SARA_PREFIX_EPOCH_KERNEL_H

#include "stream950_kernel.h"

namespace SaraPrefixEpoch {

// Unit flags let Mmad and Fixpipe overlap on disjoint L0C tiles.
// Each QK tile publishes with 3; PV keeps the accumulation with 2 until
// its final page publishes with 3. The matching Fixpipe consumes with 3.
template <typename T1, typename T2, int M, int N>
__aicore__ inline void EpochTailMma(const AscendC::LocalTensor<T1>& a,
                                    const AscendC::LocalTensor<T1>& b,
                                    const AscendC::LocalTensor<T2>& c,
                                    bool init,
                                    int k,
                                    int n,
                                    int rows,
                                    uint8_t unitFlag = 0) {
  AscendC::MmadParams p;
  p.m = rows;
  p.n = n;
  p.k = k;
  p.cmatrixInitVal = init;
  p.cmatrixSource = false;
  p.unitFlag = unitFlag;
  AscendC::Mmad(c, a, b, p);
}

template <typename T, bool SCALED = false>
__aicore__ inline void EpochTailFix(const AscendC::LocalTensor<T>& dst,
                                    const AscendC::LocalTensor<float>& src,
                                    int stride,
                                    int cols,
                                    int rows) {
  AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> p;
  p.nSize = cols;
  p.mSize = rows;
  p.srcStride = rows;
  p.dstStride = stride;
  p.quantPre = AscendC::IsSameType<T, float>::value ? QuantMode_t::NoQuant
               : AscendC::IsSameType<T, half>::value
                   ? (SCALED ? QuantMode_t::QF322F16_PRE : QuantMode_t::F322F16)
                   : QuantMode_t::QF322BF16_PRE;
  p.deqScalar = 0x3db504f3ULL;
  p.reluEn = false;
  p.unitFlag = 3;
  p.dualDstCtl = 0;
  p.subBlockId = false;
  if (rows == 128) {
    if constexpr (AscendC::IsSameType<T, float>::value) {
      p.dualDstCtl = 1;
      AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src, p);
    } else {
      p.mSize = 64;
      AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src, p);
      p.subBlockId = true;
      AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src[1024], p);
    }
  } else {
    AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src, p);
  }
}

// Rule-2's private page contributes one diagonal value per row. Evaluate
// that value directly instead of exponentiating 127 masked values as well.
template <int PITCH = 65,
          typename ScoreType = bfloat16_t,
          bool DIRECT_SELF = false>
CATLASS_DEVICE_SIMD_VF void PrefixDiagonalTail(
    __ubuf__ ScoreType* score,
    __ubuf__ float* mx,
    __ubuf__ float* nextMax,
    __ubuf__ float* stepSum,
    __ubuf__ bfloat16_t* prob,
    float scale,
    int first,
    int start,
    int ks0,
    int kn0,
    int ks1,
    int kn1,
    int rows,
    __ubuf__ float* selfCoeff = nullptr) {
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
  RegTensor<float> x0, x1, diag, oldm, newm, rs, neg;
  RegTensor<ScoreType> input;
  RegTensor<bfloat16_t> b0, b1, packed;
  RegTensor<int> i0, i1;
  MaskReg keep0, keep1, valid;
  Arange(i0, 0);
  Muls(i0, i0, 2, full);
  Adds(i0, i0, ks0, full);
  Adds(i1, i0, 1, full);
  const int bound = start < ks0 + kn0 ? start : ks0 + kn0;
  CompareScalar<int, AscendC::CMPMODE::LT>(keep0, i0, bound, full);
  CompareScalar<int, AscendC::CMPMODE::LT>(keep1, i1, bound, full);
  Duplicate(neg, -CUDART_INF_F, full);
  if constexpr (!DIRECT_SELF) {
    Duplicate((RegTensor<uint16_t>&)packed, (uint16_t)0, full16);
    for (uint16_t pos = 0; pos < (PITCH * 128); pos += 128)
      StoreAlign(prob + (PITCH * 128) + pos, packed, full16);
  }
  UnalignReg maxPack, sumPack, selfPack;
  auto selfOut = selfCoeff;
  auto maxOut = nextMax;
  auto sumOut = stepSum;
  for (uint16_t row = 0; row < rows; ++row) {
    LoadAlign<float, LoadDist::DIST_BRC_B32>(oldm, mx + row);
    LoadAlign(input, score + row * 512);
    Cast<float, ScoreType, up0>(x0, input, full16);
    Cast<float, ScoreType, up1>(x1, input, full16);

    Select(x0, x0, neg, keep0);
    Select(x1, x1, neg, keep1);
    const int col = first + (int)row - ks1;
    LoadAlign<ScoreType, LoadDist::DIST_BRC_B16>(input,
                                                 score + row * 512 + 128 + col);
    Cast<float, ScoreType, up0>(diag, input, full16);

    if (col >= kn1) Copy(diag, neg, full);
    Max(rs, x0, x1, full);
    ReduceMax(rs, rs, full);
    Duplicate<float, HighLowPart::LOWEST>(newm, rs, full);
    Max(newm, newm, diag, full);
    Max(newm, newm, oldm, full);
    FusedExpSub(x0, x0, newm, full);
    FusedExpSub(x1, x1, newm, full);
    FusedExpSub(diag, diag, newm, full);
    Add(rs, x0, x1, full);
    ReduceSum(rs, rs, full);
    Add(rs, rs, diag, full);
    Cast<bfloat16_t, float, down0>(b0, x0, full);
    Cast<bfloat16_t, float, down1>(b1, x1, full);
    Or((RegTensor<uint16_t>&)packed,
       (RegTensor<uint16_t>&)b0,
       (RegTensor<uint16_t>&)b1,
       full16);
    StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
        prob + row * 16, packed, PITCH, full16);
    if constexpr (DIRECT_SELF) {
      StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(
          selfOut, diag, selfPack, 1);
    } else {
      Cast<bfloat16_t, float, down0>(b0, diag, full);
      auto diagOut = prob + (PITCH * 128) + (col / 16) * (PITCH * 16) +
                     row * 16 + col % 16;
      UnalignReg diagPack;
      StoreUnAlign<bfloat16_t, PostLiteral::POST_MODE_UPDATE>(
          diagOut, b0, diagPack, 1);
      StoreUnAlignPost(diagOut, diagPack, 0);
    }
    StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(
        maxOut, newm, maxPack, 1);
    StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(sumOut, rs, sumPack, 1);
  }
  if constexpr (DIRECT_SELF) StoreUnAlignPost(selfOut, selfPack, 0);
  StoreUnAlignPost(maxOut, maxPack, 0);
  StoreUnAlignPost(sumOut, sumPack, 0);
}

template <typename CurrentType = float, typename AccType = float>
CATLASS_DEVICE_SIMD_VF void PrefixRescaleValidRows(
    __ubuf__ AccType* acc,
    __ubuf__ CurrentType* current,
    __ubuf__ float* factors,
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
  RegTensor<half> accPacked, accLo, accHi, accOut;
  auto full = CreateMask<float, MaskPattern::ALL>();
  auto full16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
  RegTensor<bfloat16_t> b;
  RegTensor<float> a0, a1, b0, b1, lo, hi, f;
  for (uint16_t row = 0; row < rows; ++row) {
    LoadAlign<float, LoadDist::DIST_BRC_B32>(f, factors + row);
    if constexpr (AscendC::IsSameType<CurrentType, float>::value) {
      LoadAlign<float, LoadDist::DIST_DINTLV_B32>(b0, b1, current + row * 128);
    } else {
      RegTensor<CurrentType> cp;
      LoadAlign(cp, current + row * 128);
      Cast<float, CurrentType, up0>(b0, cp, full16);
      Cast<float, CurrentType, up1>(b1, cp, full16);
    }
    if constexpr (AscendC::IsSameType<AccType, half>::value) {
      LoadAlign(accPacked, acc + row * 128);
      Cast<float, half, up0>(a0, accPacked, full16);
      Cast<float, half, up1>(a1, accPacked, full16);
    } else {
      LoadAlign<float, LoadDist::DIST_DINTLV_B32>(a0, a1, acc + row * 128);
    }
    FusedMulDstAdd(a0, f, b0, full);
    FusedMulDstAdd(a1, f, b1, full);
    if constexpr (AscendC::IsSameType<AccType, half>::value) {
      Cast<half, float, down0>(accLo, a0, full);
      Cast<half, float, down1>(accHi, a1, full);
      Or((RegTensor<uint16_t>&)accOut,
         (RegTensor<uint16_t>&)accLo,
         (RegTensor<uint16_t>&)accHi,
         full16);
      StoreAlign(acc + row * 128, accOut, full16);
    } else {
      Interleave(lo, hi, a0, a1);
      StoreAlign(acc + row * 128, lo, full);
      StoreAlign(acc + row * 128 + 64, hi, full);
    }
  }
}
template <bool BF16_CURRENT,
          typename CurrentType = bfloat16_t,
          bool FIRST = false,
          typename AccType = float>
CATLASS_DEVICE_SIMD_VF void PrefixFinalizeValidRows(
    __ubuf__ AccType* acc,
    __ubuf__ float* currentFloat,
    __ubuf__ CurrentType* currentBf16,
    __ubuf__ float* factors,
    __ubuf__ float* sums,
    __ubuf__ bfloat16_t* output,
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
  for (uint16_t r = 0; r < rows; r += 2) {
    {
      const uint16_t row = r;
      if constexpr (!FIRST)
        LoadAlign<float, LoadDist::DIST_BRC_B32>(f, factors + row);
      LoadAlign<float, LoadDist::DIST_BRC_B32>(d, sums + row);

      if constexpr (!FIRST) {
        if constexpr (AscendC::IsSameType<AccType, half>::value) {
          LoadAlign(accPacked, acc + row * 128);
          Cast<float, half, up0>(a0, accPacked, full16);
          Cast<float, half, up1>(a1, accPacked, full16);
        } else {
          LoadAlign<float, LoadDist::DIST_DINTLV_B32>(a0, a1, acc + row * 128);
        }
      }
      if constexpr (BF16_CURRENT) {
        LoadAlign(currentPacked, currentBf16 + row * 128);
        Cast<float, CurrentType, up0>(b0, currentPacked, full16);
        Cast<float, CurrentType, up1>(b1, currentPacked, full16);
      } else
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(
            b0, b1, currentFloat + row * 128);
      if constexpr (FIRST) {
        Copy(a0, b0, full);
        Copy(a1, b1, full);
      } else {
        FusedMulDstAdd(a0, f, b0, full);
        FusedMulDstAdd(a1, f, b1, full);
      }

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
      if constexpr (!FIRST)
        LoadAlign<float, LoadDist::DIST_BRC_B32>(f, factors + row);
      LoadAlign<float, LoadDist::DIST_BRC_B32>(d, sums + row);

      if constexpr (!FIRST) {
        if constexpr (AscendC::IsSameType<AccType, half>::value) {
          LoadAlign(accPacked, acc + row * 128);
          Cast<float, half, up0>(a0, accPacked, full16);
          Cast<float, half, up1>(a1, accPacked, full16);
        } else {
          LoadAlign<float, LoadDist::DIST_DINTLV_B32>(a0, a1, acc + row * 128);
        }
      }
      if constexpr (BF16_CURRENT) {
        LoadAlign(currentPacked, currentBf16 + row * 128);
        Cast<float, CurrentType, up0>(b0, currentPacked, full16);
        Cast<float, CurrentType, up1>(b1, currentPacked, full16);
      } else
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(
            b0, b1, currentFloat + row * 128);
      if constexpr (FIRST) {
        Copy(a0, b0, full);
        Copy(a1, b1, full);
      } else {
        FusedMulDstAdd(a0, f, b0, full);
        FusedMulDstAdd(a1, f, b1, full);
      }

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

static_assert(491520 <= 512 * 1024,
              "prefix L1 layout exceeds the 950 capacity");
// A KV epoch owns four logical pages until every query in its task has read
// both K and V. Single S/P/O buffers use explicit producer/consumer tokens.
// Cross flags: S ready/free 0/1, P free/ready 2/3, O ready/free 4/5.
// Byte ranges in L1: Q [0,98304), K [98304,229376),
// V [229376,360448), P [360448,491520).
__aicore__ inline void LoadEpoch(const AscendC::LocalTensor<bfloat16_t>& dst,
                                 const AscendC::GlobalTensor<bfloat16_t>& live,
                                 const AscendC::GlobalTensor<bfloat16_t>& cache,
                                 const AscendC::GlobalTensor<int>& bt,
                                 const int* ks,
                                 const int* kn,
                                 int prefix,
                                 int heads,
                                 int head) {
  using namespace AscendC;
  if ((kn[0] > 0 && kn[0] != 128) || (kn[1] > 0 && kn[1] != 128) ||
      (kn[2] > 0 && kn[2] != 128) || (kn[3] > 0 && kn[3] != 128)) {
    InitConstValue(dst, {1, 4096, 0, 0});
    PipeBarrier<PIPE_MTE2>();
  }
  if (ks[0] >= prefix && ks[1] == ks[0] + 128 && ks[2] == ks[0] + 256 &&
      ks[3] == ks[0] + 384) {
    const int rows = kn[0] + kn[1] + kn[2] + kn[3];
    tl::ascend::copy_gm_to_l1<bfloat16_t, 512, 128>(
        dst,
        live[((int64_t)(ks[0] - prefix) * heads + head) * 128],
        heads * 128,
        rows,
        128,
        false);
  } else
    for (int col = 0; col < 4; ++col)
      if (kn[col] > 0) {
        if (ks[col] < prefix) {
          int physical = bt.GetValue(ks[col] / 128);
          tl::ascend::copy_gm_to_l1<bfloat16_t, 512, 128>(
              dst[col * 2048],
              cache[((int64_t)physical * 128 * heads + head) * 128],
              heads * 128,
              kn[col],
              128,
              false);
        } else
          tl::ascend::copy_gm_to_l1<bfloat16_t, 512, 128>(
              dst[col * 2048],
              live[((int64_t)(ks[col] - prefix) * heads + head) * 128],
              heads * 128,
              kn[col],
              128,
              false);
      }
}
__aicore__ inline void EpochPages(const int* pages,
                                  int count,
                                  int epoch,
                                  int length,
                                  int* ks,
                                  int* kn) {
  for (int col = 0; col < 4; ++col) {
    int i = epoch * 4 + col;
    ks[col] = i < count ? pages[i] * 128 : length;
    kn[col] = length - ks[col];
    kn[col] = kn[col] < 0 ? 0 : kn[col] > 128 ? 128 : kn[col];
  }
}

// Keep the shared KV epoch in L1, but compact each query's visible pages
// into its own score/P columns. Fully hidden pages need no QK, exp or PV.
__aicore__ inline int QueryEpochPages(const int* pages,
                                      int count,
                                      int epoch,
                                      int length,
                                      int mask,
                                      int* ks,
                                      int* kn,
                                      int* source) {
  int n = 0;
  for (int col = 0; col < 4; ++col)
    if (mask & (1 << col)) {
      int k = pages[epoch * 4 + col] * 128;
      ks[n] = k;
      kn[n] = length - k < 128 ? length - k : 128;
      source[n++] = col;
    }
  for (int col = n; col < 4; ++col) {
    ks[col] = length;
    kn[col] = 0;
    source[col] = 0;
  }
  return n;
}

// Estimate only input-dependent useful pages. Largest groups execute first;
// reversing the core order in alternate waves pairs heavy and light groups.
__aicore__ inline int PrefixQueryTiles(int qtiles,
                                       int groups,
                                       int group,
                                       int* tiles) {
  int n = 0, base = qtiles / groups, remainder = qtiles % groups;
  // Balance three-query groups when the last 128-row tile is short.
  if (qtiles == 19 && groups == 7) {
    constexpr int a[7] = {17, 16, 15, 14, 9, 13, 12};
    constexpr int b[7] = {6, 5, 4, 8, 7, 10, 11};
    constexpr int c[5] = {0, 1, 2, 18, 3};
    tiles[n++] = a[group];
    tiles[n++] = b[group];
    if (group < 5) tiles[n++] = c[group];
    return n;
  }
  // Attach the short final tile to one paired task to avoid another wave.
  if (qtiles == 2 * groups + 1) {
    tiles[n++] = group;
    tiles[n++] = qtiles - 2 - group;
    if (group == 0) tiles[n++] = qtiles - 1;
    return n;
  }
  if (base == 2 && remainder > 0 && remainder <= groups / 3) {
    if (group < remainder) {
      tiles[n++] = group * 2;
      tiles[n++] = group * 2 + 1;
      tiles[n++] = qtiles - 1 - group;
    } else {
      int g = group - remainder;
      tiles[n++] = remainder * 2 + g;
      tiles[n++] = qtiles - 1 - remainder - g;
    }
  } else if (base == 2) {
    for (int wave = 0; wave < 3; ++wave) {
      const int rank =
          wave * groups + ((wave & 1) ? groups - 1 - group : group);
      if (rank < qtiles) tiles[n++] = qtiles - 1 - rank;
    }
  } else
    for (int qt = group; qt < qtiles; qt += groups) tiles[n++] = qt;
  return n;
}

__aicore__ inline int PrefixRankGroup(int rank,
                                      int qtiles,
                                      int groups,
                                      int cores,
                                      int tail) {
  if (groups == 7 && tail > 0 && tail <= 24) {
    if (qtiles == 19) {
      constexpr int order[7] = {1, 2, 3, 0, 5, 4, 6};
      return order[rank / 8];
    }
    if (qtiles == 15) {
      // Give the task that crosses the segment boundary a shorter
      // partner in the other wave.
      constexpr int order[7] = {0, 3, 1, 6, 4, 5, 2};
      return order[rank / 8];
    }
  }

  int group = rank / 8;
  if (qtiles == 2 * groups + 1)
    return group == 0                  ? 0
           : group <= (groups - 1) / 2 ? groups / 2 + group
                                       : groups - group;
  const int remainder = qtiles % groups;
  // Spread paired tasks across the partial groups of heads in each wave.
  if (qtiles / groups == 1 && remainder > 0 && groups == cores / 2 &&
      cores % 8 != 0 && tail > 0 && tail <= 24) {
    const int first = cores / 8, second = groups - 1 - first,
              paired = remainder - 1, single = remainder;
    const int singlePosition = single == first    ? paired
                               : single == paired ? first
                                                  : single;
    if (group == second)
      group = singlePosition;
    else if (group == singlePosition)
      group = second;
    if (group == first)
      group = paired;
    else if (group == paired)
      group = first;
    return group;
  }
  if (qtiles / groups == 2 && remainder > 0 && remainder <= groups / 3) {
    if (group >= remainder) group = group == groups - 1 ? remainder : group + 1;
  } else if (qtiles / groups == 2 && remainder > groups / 2 &&
             remainder < groups - 1) {
    const int middle = groups / 2;
    if (group == middle)
      group = remainder;
    else if (group == remainder)
      group = middle;
  }
  return group;
}

template <typename AccType = float>
CATLASS_DEVICE_SIMD_VF void PrefixFirstHalfRows(__ubuf__ AccType* acc,
                                                __ubuf__ half* current,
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
  auto all = CreateMask<float, MaskPattern::ALL>();
  auto all16 = CreateMask<half, MaskPattern::ALL>();
  RegTensor<half> value;
  RegTensor<float> a0, a1, lo, hi;
  for (uint16_t pos = 0; pos < rows * 128; pos += 128) {
    LoadAlign(value, current + pos);
    if constexpr (AscendC::IsSameType<AccType, half>::value) {
      StoreAlign(acc + pos, value, all16);
    } else {
      Cast<float, half, up0>(a0, value, all16);
      Cast<float, half, up1>(a1, value, all16);
      Interleave(lo, hi, a0, a1);
      StoreAlign(acc + pos, lo, all);
      StoreAlign(acc + pos + 64, hi, all);
    }
  }
}
// Add a rule-2 diagonal directly after the prefix PV, using its FP32
// coefficient.
template <typename AccType = half, bool FIRST = false>
CATLASS_DEVICE_SIMD_VF void PrefixFinalizeDirectSelf(
    __ubuf__ AccType* acc,
    __ubuf__ half* current,
    __ubuf__ float* factors,
    __ubuf__ float* sums,
    __ubuf__ float* selfCoeff,
    __ubuf__ bfloat16_t* selfValue,
    __ubuf__ bfloat16_t* output,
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
  RegTensor<float> a0, a1, c0, c1, v0, v1, f, d, p, one;
  RegTensor<half> av, cv;
  RegTensor<bfloat16_t> vv, lo, hi, packed;
  Duplicate(one, 1.0f, full);
  LoadAlign(d, sums);
  Maxs(d, d, 1.0f, full);
  Div(d, one, d, full);
  StoreAlign(sums, d, full);
  LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
  for (uint16_t r = 0; r < rows; ++r) {
    LoadAlign<float, LoadDist::DIST_BRC_B32>(d, sums + r);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(p, selfCoeff + r);
    LoadAlign(cv, current + r * 128);
    Cast<float, half, up0>(c0, cv, full16);
    Cast<float, half, up1>(c1, cv, full16);
    if constexpr (FIRST) {
      Copy(a0, c0, full);
      Copy(a1, c1, full);
    } else {
      if constexpr (AscendC::IsSameType<AccType, half>::value) {
        LoadAlign(av, acc + r * 128);
        Cast<float, half, up0>(a0, av, full16);
        Cast<float, half, up1>(a1, av, full16);
      } else
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(a0, a1, acc + r * 128);
      LoadAlign<float, LoadDist::DIST_BRC_B32>(f, factors + r);
      FusedMulDstAdd(a0, f, c0, full);
      FusedMulDstAdd(a1, f, c1, full);
    }
    LoadAlign(vv, selfValue + r * 128);
    Cast<float, bfloat16_t, up0>(v0, vv, full16);
    Cast<float, bfloat16_t, up1>(v1, vv, full16);
    FusedMulDstAdd(v0, p, a0, full);
    FusedMulDstAdd(v1, p, a1, full);
    Mul(v0, v0, d, full);
    Mul(v1, v1, d, full);
    Cast<bfloat16_t, float, dn0>(lo, v0, full);
    Cast<bfloat16_t, float, dn1>(hi, v1, full);
    Or((RegTensor<uint16_t>&)packed,
       (RegTensor<uint16_t>&)lo,
       (RegTensor<uint16_t>&)hi,
       full16);
    StoreAlign(output + r * 128, packed, full16);
  }
}

template <int32_t HEAD_DIM,
          bool DOUBLE_S = false,
          typename AccType = float,
          typename ScoreType = bfloat16_t,
          bool LARGE_SEGMENTS = false>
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
                                              int64_t batch,
                                              int64_t max_segs,
                                              int64_t max_blocks) {
  using namespace AscendC;
  static_assert(HEAD_DIM == 128, "prefix epoch requires D128");
  static_assert(DOUBLE_S == AscendC::IsSameType<AccType, half>::value,
                "invalid stored accumulator type");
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
  const int prefix = PREF.GetValue(0), length = OFF.GetValue(max_segs);
  const float scale =
      1.0f;  // Scale is fused into the score Fixpipe conversion.
  constexpr int GROUP = 3, MAX_TILES = LARGE_SEGMENTS ? 128 : 64,
                MAX_GROUPS = 64;
  const int qtiles = (total_q + 127) / 128;
  // Increase independent groups when two-query groups would leave a
  // poorly balanced final wave; keep short query ranges paired for KV reuse.
  int groups = qtiles >= (core_num * 2 + 2) / 3 ? core_num / 2 : core_num / 4;
  if (groups < 1) groups = 1;
  if (groups > qtiles) groups = qtiles;
  // The third query uses at most 24 accumulator rows and fits the UB tail.
  const bool shortTail = total_q % 128 > 0 && total_q % 128 <= 24 &&
                         (qtiles & 1) && qtiles >= 7 &&
                         (((qtiles - 1) / 2) * 8) % core_num == 0;
  if (shortTail)
    groups = (qtiles - 1) / 2;
  else if (groups * 2 < qtiles)
    groups = (qtiles + 1) / 2;
  if (qtiles >= 18 && qtiles <= 21) groups = (qtiles + 2) / 3;
  int offsets[32], rules[32];
  if constexpr (!LARGE_SEGMENTS) {
    for (int i = 0; i <= max_segs; ++i) offsets[i] = OFF.GetValue(i);
    for (int i = 0; i < max_segs; ++i) rules[i] = RULE.GetValue(i);
  }
  // A complete cached epoch in this range is visible to every live row.
  const int fullCachedEpochs =
      DOUBLE_S && !LARGE_SEGMENTS && prefix <= offsets[1] &&
              (rules[0] != 2 || prefix == offsets[1])
          ? prefix / 512
          : 0;
  const bool commonFirstEpoch =
      (LARGE_SEGMENTS ? OFF.GetValue(2) : offsets[2]) > 0;
  const int tasks = groups * 8;
  uint32_t cid = GetBlockIdx(), vid = GetSubBlockIdx();
  if ASCEND_IS_AIV {
    cid /= 2;
  }
  auto selfCoeff =
      LocalTensor<float>(TPosition::VECCALC,
                         DOUBLE_S ? (LARGE_SEGMENTS ? 252928 : 252672) : 0,
                         128);
  auto ql = LocalTensor<bfloat16_t>(TPosition::A1, 0, 49152);
  auto kl = LocalTensor<bfloat16_t>(TPosition::A1, 98304, 65536);
  auto vl = LocalTensor<bfloat16_t>(TPosition::A1, 229376, 65536);
  auto pr = LocalTensor<bfloat16_t>(TPosition::A1, 360448, 65536);
  auto a = LocalTensor<bfloat16_t>(TPosition::A2, 0, 32768),
       b = LocalTensor<bfloat16_t>(TPosition::B2, 0, 32768);
  auto c = LocalTensor<float>(TPosition::CO1, 0, 65536);
  auto scores =
      LocalTensor<ScoreType>(TPosition::VECCALC, 0, DOUBLE_S ? 65536 : 32768);
  auto ph = LocalTensor<bfloat16_t>(
      TPosition::VECCALC, DOUBLE_S ? 131072 : 65536, DOUBLE_S ? 33792 : 33280);
  auto accumulators = LocalTensor<AccType>(
      TPosition::VECCALC, DOUBLE_S ? 182272 : 132096, 3 * 8192);
  auto otmp =
      LocalTensor<half>(TPosition::VECCALC, DOUBLE_S ? 231424 : 230400, 8192);
  auto mx =
      LocalTensor<float>(TPosition::VECCALC, DOUBLE_S ? 247808 : 246784, 192);
  auto sums =
      LocalTensor<float>(TPosition::VECCALC, DOUBLE_S ? 248576 : 247552, 192);
  auto alphas =
      LocalTensor<float>(TPosition::VECCALC, DOUBLE_S ? 249344 : 248320, 192);
  auto rr =
      LocalTensor<int>(TPosition::VECCALC, DOUBLE_S ? 250112 : 249088, 192);
  auto st =
      LocalTensor<int>(TPosition::VECCALC, DOUBLE_S ? 250880 : 249856, 192);
  auto en =
      LocalTensor<int>(TPosition::VECCALC, DOUBLE_S ? 251648 : 250624, 192);
  auto mo = LocalTensor<int>(TPosition::VECCALC,
                             DOUBLE_S ? 252416 : 251392,
                             LARGE_SEGMENTS ? 64 : (DOUBLE_S ? 32 : 256)),
       mr = LocalTensor<int>(
           TPosition::VECCALC,
           DOUBLE_S ? (LARGE_SEGMENTS ? 252672 : 252544) : 252416,
           LARGE_SEGMENTS ? 64 : (DOUBLE_S ? 32 : 256));
  if ASCEND_IS_AIC {
    SetFlag<HardEvent::MTE1_MTE2>(0);
    SetFlag<HardEvent::MTE1_MTE2>(1);
    SetFlag<HardEvent::MTE1_MTE2>(2);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);

    SaraStreamBothSetMte1(2);
  }
  if ASCEND_IS_AIV {
    CrossCoreSetFlag<4, PIPE_V>(1);
    if constexpr (DOUBLE_S) CrossCoreSetFlag<4, PIPE_V>(7);
    CrossCoreSetFlag<4, PIPE_V>(5);
    SetFlag<HardEvent::MTE3_V>(0);
    if constexpr (DOUBLE_S) SetFlag<HardEvent::MTE3_V>(1);
    if constexpr (DOUBLE_S) SetFlag<HardEvent::MTE3_V>(2);
  }
  bool queryPrefetched = false;
  bool rowMetadataLoaded = false;
  for (int it = 0; it < (tasks + core_num - 1) / core_num; ++it) {
    const int rank =
        it * core_num +
        ((it & 1)
             ? core_num - 1 -
                   ((int)cid + it * (qtiles / groups == 1 ? 4 : 0)) % core_num
             : ((int)cid + it * (qtiles / groups == 1 ? 4 : 0)) % core_num);
    if (rank >= tasks) break;
    const int head = rank % 8, kvhead = head / kv_group;
    const int group =
        PrefixRankGroup(rank, qtiles, groups, core_num, total_q % 128);
    int queryTiles[GROUP], nq = 0;
    nq = PrefixQueryTiles(qtiles, groups, group, queryTiles);
    // With only two queries, move their accumulators by one tile. Their
    // unused third slot now extends the probability buffer to 66 x 512.
    const bool fullProbability =
        DOUBLE_S && !LARGE_SEGMENTS && prefix >= 1024 && nq <= 2;
    auto acc = accumulators[fullProbability ? 8192 : 0];
    int queryRows[GROUP], qs[GROUP], qe[GROUP], upper[GROUP], rowRule[GROUP],
        rowStart[GROUP], rowEnd[GROUP];
    bool uniform[GROUP];
    bool uniformPrivate[GROUP];
    int limit = 0;
    for (int qi = 0; qi < nq; ++qi) {
      qs[qi] = prefix + queryTiles[qi] * 128;
      qe[qi] = qs[qi] + 128 < length ? qs[qi] + 128 : length;
      const int valid = qe[qi] - qs[qi];
      queryRows[qi] = valid <= 64 ? ((valid + 15) / 16) * 16 : 128;
      // Visible-prefix bounds never decrease along ordered segment offsets.
      // The last valid row therefore supplies this query tile's upper bound.
      int lo = 0, hi = (int)max_segs - 1;
      while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if ((LARGE_SEGMENTS ? OFF.GetValue(mid + 1) : offsets[mid + 1]) <
            qe[qi])
          lo = mid + 1;
        else
          hi = mid;
      }
      upper[qi] =
          (LARGE_SEGMENTS ? RULE.GetValue(lo) : rules[lo]) == 0 ? qe[qi]
          : (LARGE_SEGMENTS ? RULE.GetValue(lo) : rules[lo]) == 1
              ? (LARGE_SEGMENTS ? OFF.GetValue(lo + 1) : offsets[lo + 1])
              : (LARGE_SEGMENTS ? OFF.GetValue(lo) : offsets[lo]);
      uniformPrivate[qi] =
          (LARGE_SEGMENTS ? RULE.GetValue(lo) : rules[lo]) == 2 &&
          qs[qi] >= (LARGE_SEGMENTS ? OFF.GetValue(lo) : offsets[lo]);
      int bound = upper[qi] > qe[qi] ? upper[qi] : qe[qi];
      if (bound > limit) limit = bound;
    }
    if ASCEND_IS_AIC {
      if (!queryPrefetched) {
        WaitFlag<HardEvent::MTE1_MTE2>(2);
        for (int qi = 0; qi < nq; ++qi)
          tl::ascend::copy_gm_to_l1<bfloat16_t, 128, 128>(
              ql[qi * 16384],
              Q[((int64_t)(qs[qi] - prefix) * 8 + head) * 128],
              8 * 128,
              qe[qi] - qs[qi],
              128,
              true);
        SetFlag<HardEvent::MTE2_MTE1>(2);
      }
      WaitFlag<HardEvent::MTE2_MTE1>(2);
      queryPrefetched = false;
    }
    if ASCEND_IS_AIV {
      if constexpr (DOUBLE_S) {
        if (!commonFirstEpoch || fullProbability) WaitFlag<HardEvent::MTE3_V>(1);
      }
      SetMaskNorm();
      SetVectorMask<uint8_t>(0, ~0ULL);
      if (!commonFirstEpoch)
        for (int qi = 0; qi < nq; ++qi) {
          int nr = qe[qi] - qs[qi] - (int)vid * 64;
          nr = nr < 2 ? 2 : nr > 64 ? 64 : nr;
          nr = (nr + 1) & ~1;
          Duplicate(acc[qi * 8192], (AccType)0.0f, nr * 128);
        }
      if (fullCachedEpochs == 0) {
        Duplicate(mx, -1.e30f, nq * 64);
        Duplicate(sums, 0.0f, nq * 64);
      }
      PipeBarrier<PIPE_V>();
      if constexpr (LARGE_SEGMENTS) {
        for (int qi = 0; qi < nq; ++qi) {
          const int first = qs[qi] + vid * 64;
          int lo = 0, hi = (int)max_segs - 1;
          while (lo < hi) {
            const int m = (lo + hi) / 2;
            if (OFF.GetValue(m + 1) <= first)
              lo = m + 1;
            else
              hi = m;
          }
          const int seg = lo;
          rowRule[qi] = RULE.GetValue(seg);
          rowStart[qi] = OFF.GetValue(seg);
          rowEnd[qi] = OFF.GetValue(seg + 1);
          uniform[qi] = first + 63 < rowEnd[qi];
          if (!uniform[qi]) {
            const int last = first + 63 < length ? first + 63 : length - 1;
            lo = seg;
            hi = (int)max_segs - 1;
            while (lo < hi) {
              const int m = (lo + hi) / 2;
              if (OFF.GetValue(m + 1) <= last)
                lo = m + 1;
              else
                hi = m;
            }
            const int count = lo - seg + 1;
            if (count < 64) {
              SetFlag<HardEvent::V_MTE2>(0);
              WaitFlag<HardEvent::V_MTE2>(0);
              DataCopyPad(
                  mo,
                  OFF[seg],
                  DataCopyExtParams{1, (uint32_t)(count + 1) * 4, 0, 0, 0},
                  DataCopyPadExtParams<int>{false, 0, 0, 0});
              DataCopyPad(mr,
                          RULE[seg],
                          DataCopyExtParams{1, (uint32_t)count * 4, 0, 0, 0},
                          DataCopyPadExtParams<int>{false, 0, 0, 0});
              SetFlag<HardEvent::MTE2_V>(0);
              WaitFlag<HardEvent::MTE2_V>(0);
              int steps = 0;
              for (int q = count; q > 0; q >>= 1) ++steps;
              SaraParseRows((__ubuf__ int*)mo.GetPhyAddr(),
                            (__ubuf__ int*)mr.GetPhyAddr(),
                            (__ubuf__ int*)rr[qi * 64].GetPhyAddr(),
                            (__ubuf__ int*)st[qi * 64].GetPhyAddr(),
                            (__ubuf__ int*)en[qi * 64].GetPhyAddr(),
                            first,
                            count,
                            steps);
            } else {
              int sg = seg;
              for (int r = 0; r < 64; ++r) {
                while (sg + 1 < max_segs && OFF.GetValue(sg + 1) <= first + r)
                  ++sg;
                rr[qi * 64 + r].SetValue(0, RULE.GetValue(sg));
                st[qi * 64 + r].SetValue(0, OFF.GetValue(sg));
                en[qi * 64 + r].SetValue(0, OFF.GetValue(sg + 1));
              }
            }
          }
        }
      } else {
        for (int qi = 0; qi < nq; ++qi) {
          int first = qs[qi] + vid * 64, seg = 0;
          while (seg + 1 < max_segs &&
                 (LARGE_SEGMENTS ? OFF.GetValue(seg + 1) : offsets[seg + 1]) <=
                     first)
            ++seg;
          rowRule[qi] = (LARGE_SEGMENTS ? RULE.GetValue(seg) : rules[seg]);
          rowStart[qi] = (LARGE_SEGMENTS ? OFF.GetValue(seg) : offsets[seg]);
          rowEnd[qi] =
              (LARGE_SEGMENTS ? OFF.GetValue(seg + 1) : offsets[seg + 1]);
          uniform[qi] = first + 63 < rowEnd[qi];
          if (!uniform[qi]) {
            if (!rowMetadataLoaded) {
              DataCopyPad(
                  mo,
                  OFF,
                  DataCopyExtParams{1, (uint32_t)(max_segs + 1) * 4, 0, 0, 0},
                  DataCopyPadExtParams<int>{false, 0, 0, 0});
              DataCopyPad(mr,
                          RULE,
                          DataCopyExtParams{1, (uint32_t)max_segs * 4, 0, 0, 0},
                          DataCopyPadExtParams<int>{false, 0, 0, 0});
              SetFlag<HardEvent::MTE2_V>(0);
              WaitFlag<HardEvent::MTE2_V>(0);

              rowMetadataLoaded = true;
            }
            int steps = 0;
            for (int x = max_segs; x > 0; x >>= 1) ++steps;
            SaraParseRows((__ubuf__ int*)mo.GetPhyAddr(),
                          (__ubuf__ int*)mr.GetPhyAddr(),
                          (__ubuf__ int*)rr[qi * 64].GetPhyAddr(),
                          (__ubuf__ int*)st[qi * 64].GetPhyAddr(),
                          (__ubuf__ int*)en[qi * 64].GetPhyAddr(),
                          first,
                          max_segs,
                          steps);
          }
        }
      }
    }
    int pageList[MAX_TILES], pageCount = 0;
    const int fullPages = fullCachedEpochs * 4;
    for (; pageCount < fullPages; ++pageCount) pageList[pageCount] = pageCount;
    for (int page = fullPages; page < (limit + 127) / 128; ++page) {
      bool needed = false;
      for (int qi = 0; qi < nq; ++qi)
        needed = needed || page * 128 < upper[qi] ||
                 (page * 128 < qe[qi] && page * 128 + 128 > qs[qi]);
      if (needed) pageList[pageCount++] = page;
    }
    // Flatten the epochs so the first QK of epoch e+1 overlaps the last PV
    // of epoch e. K and V have separate ownership events and lifetimes.
    const int epochs = (pageCount + 3) / 4;
    int workEpoch[MAX_TILES * GROUP / 4], workQuery[MAX_TILES * GROUP / 4],
        workCount = 0, workMask[MAX_TILES * GROUP / 4], lastWork[GROUP];
    for (int qi = 0; qi < GROUP; ++qi) lastWork[qi] = -1;
    for (int ep = 0; ep < fullCachedEpochs; ++ep) {
      for (int index = 0; index < nq; ++index) {
        const int qi = ep == 0 ? nq - 1 - index : index;
        lastWork[qi] = workCount;
        workMask[workCount] = 15;
        workEpoch[workCount] = ep;
        workQuery[workCount++] = qi;
      }
    }
    for (int ep = fullCachedEpochs; ep < epochs; ++ep) {
      int eks[4], ekn[4];
      EpochPages(pageList, pageCount, ep, length, eks, ekn);
      for (int index = 0; index < nq; ++index) {
        // Stagger the first epoch before continuing in query order.
        const int qi = (ep == 0) ? nq - 1 - index : index;
        int mask = 0;
        for (int col = 0; col < 4; ++col)
          if (ekn[col] > 0 && (eks[col] < upper[qi] ||
                               (eks[col] < qe[qi] && eks[col] + 128 > qs[qi])))
            mask |= 1 << col;
        if (mask) {
          lastWork[qi] = workCount;
          workMask[workCount] = mask;
          workEpoch[workCount] = ep;
          workQuery[workCount++] = qi;
        }
      }
    }
    int startsBySlot[2][4], lengthsBySlot[2][4], sourcesBySlot[2][4];
    bool directPrevious = false;
    for (int w = 0; w < workCount + 1; ++w) {
      const int slot = w & 1;
      int* ks = startsBySlot[slot];
      int* kn = lengthsBySlot[slot];
      int* source = sourcesBySlot[slot];
      const int* pks = startsBySlot[slot ^ 1];
      const int* pkn = lengthsBySlot[slot ^ 1];
      const int* psource = sourcesBySlot[slot ^ 1];
      int workPages = 0;
      bool directCurrent = false;
      bool fullCachedWork = false;
      if (w < workCount) {
        const int qi = workQuery[w];
        const int epoch = workEpoch[w];
        fullCachedWork = epoch < fullCachedEpochs;
        if (fullCachedWork) {
          workPages = 4;
#pragma unroll
          for (int col = 0; col < 4; ++col) {
            ks[col] = epoch * 512 + col * 128;
            kn[col] = 128;
            source[col] = col;
          }
        } else {
          workPages = QueryEpochPages(pageList, pageCount, epoch,
                                      length, workMask[w], ks, kn, source);
        }
        if constexpr (DOUBLE_S) {
          directCurrent = uniformPrivate[qi] && w == lastWork[qi] &&
                          workPages == 2 && ks[0] < upper[qi] &&
                          upper[qi] <= ks[0] + 128 && ks[1] >= upper[qi] &&
                          ks[1] <= qs[qi] && qe[qi] <= ks[1] + 128;
        }
      }
      if ASCEND_IS_AIC {
        if (w < workCount) {
          const int ep = workEpoch[w], qi = workQuery[w];
          if (w == 0) {
            int eks[4], ekn[4];
            EpochPages(pageList, pageCount, ep, length, eks, ekn);
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            LoadEpoch(kl, K, KC, BT, eks, ekn, prefix, num_kv_heads, kvhead);
            SetFlag<HardEvent::MTE2_MTE1>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(1);
            LoadEpoch(vl, V, VC, BT, eks, ekn, prefix, num_kv_heads, kvhead);
            SetFlag<HardEvent::MTE2_MTE1>(1);
          }
          if (w == 0 || workEpoch[w - 1] != ep)
            WaitFlag<HardEvent::MTE2_MTE1>(0);

          SaraStreamBothWaitFix(DOUBLE_S && (w & 1) ? 7 : 1);
          for (int col = 0; col < 4; ++col)
            if (kn[col] > 0) {
              int scoreCols = 128;
              if constexpr (DOUBLE_S) {
                if (uniformPrivate[qi] && ks[col] < upper[qi] &&
                    upper[qi] < ks[col] + kn[col]) {
                  const int n = ((upper[qi] - ks[col] + 15) / 16) * 16;
                  if (n >= 96) scoreCols = n;
                }
              }
              int slot = col & 1;
              WaitFlag<HardEvent::M_MTE1>(slot);
              if (col < 2)
                tl::ascend::copy_l1_to_l0a<bfloat16_t, 128, 128, false>(
                    a[slot * 16384], ql[qi * 16384], queryRows[qi], 128);
              tl::ascend::copy_l1_to_l0b<bfloat16_t, 512, 128, true>(
                  b[slot * 16384], kl[source[col] * 2048], 128, scoreCols);
              SetFlag<HardEvent::MTE1_M>(slot);
              WaitFlag<HardEvent::MTE1_M>(slot);
              EpochTailMma<bfloat16_t, float, 128, 128>(
                  a[slot * 16384],
                  b[slot * 16384],
                  c[col * queryRows[qi] * 128],
                  true,
                  128,
                  scoreCols,
                  queryRows[qi],
                  3);
              SetFlag<HardEvent::M_MTE1>(slot);
              EpochTailFix<ScoreType, true>(
                  scores[(DOUBLE_S ? (w & 1) * 32768 : 0) + col * 128],
                  c[col * queryRows[qi] * 128],
                  512,
                  scoreCols,
                  queryRows[qi]);
            }
          SaraStreamBothSetFix(DOUBLE_S && (w & 1) ? 6 : 0);
          if (w + 1 == workCount || workEpoch[w + 1] != ep) {
            SetFlag<HardEvent::MTE1_MTE2>(0);
            if (ep + 1 < epochs) {
              int nks[4], nkn[4];
              EpochPages(pageList, pageCount, ep + 1, length, nks, nkn);
              WaitFlag<HardEvent::MTE1_MTE2>(0);
              LoadEpoch(kl, K, KC, BT, nks, nkn, prefix, num_kv_heads, kvhead);
              SetFlag<HardEvent::MTE2_MTE1>(0);
            }
          }
        }
        if (w == workCount - 1) {
          SetFlag<HardEvent::MTE1_MTE2>(2);
          const int nextWave = it + 1,
                    nextRank =
                        nextWave * core_num +
                        ((nextWave & 1)
                             ? core_num - 1 -
                                   ((int)cid +
                                    nextWave * (qtiles / groups == 1 ? 4 : 0)) %
                                       core_num
                             : ((int)cid +
                                nextWave * (qtiles / groups == 1 ? 4 : 0)) %
                                   core_num);
          if (nextRank < tasks) {
            int nextTiles[GROUP];
            const int nextGroup = PrefixRankGroup(
                          nextRank, qtiles, groups, core_num, total_q % 128),
                      nextHead = nextRank % 8;
            const int count =
                PrefixQueryTiles(qtiles, groups, nextGroup, nextTiles);
            WaitFlag<HardEvent::MTE1_MTE2>(2);
            for (int qi = 0; qi < count; ++qi) {
              const int begin = prefix + nextTiles[qi] * 128,
                        end = begin + 128 < length ? begin + 128 : length;
              tl::ascend::copy_gm_to_l1<bfloat16_t, 128, 128>(
                  ql[qi * 16384],
                  Q[((int64_t)(begin - prefix) * 8 + nextHead) * 128],
                  8 * 128,
                  end - begin,
                  128,
                  true);
            }
            SetFlag<HardEvent::MTE2_MTE1>(2);
            queryPrefetched = true;
          }
        }
        if (w >= 1) {
          const int qi = workQuery[w - 1];
          const int ep = workEpoch[w - 1];
          if (w == 1 || workEpoch[w - 2] != ep)
            WaitFlag<HardEvent::MTE2_MTE1>(1);
          SaraStreamBothWaitMte1(3);

          if constexpr (DOUBLE_S) {
            for (int col = 0; col < (directPrevious ? 1 : 4); ++col)
              if (pkn[col] > 0) {
                int count = pkn[col];
                if (uniformPrivate[qi] && pks[col] < upper[qi] &&
                    count > upper[qi] - pks[col])
                  count = upper[qi] - pks[col];
                const int pageTake = ((count + 15) / 16) * 16;
                int slot = col & 1;
                WaitFlag<HardEvent::M_MTE1>(slot);
                tl::ascend::copy_l1_to_l0a<bfloat16_t, 128, 512, false>(
                    a[slot * 16384], pr[col * 16384], queryRows[qi], pageTake);
                tl::ascend::copy_l1_to_l0b<bfloat16_t, 512, 128, false>(
                    b[slot * 16384], vl[psource[col] * 2048], pageTake, 128);
                SetFlag<HardEvent::MTE1_M>(slot);
                WaitFlag<HardEvent::MTE1_M>(slot);
                EpochTailMma<bfloat16_t, float, 128, 128>(
                    a[slot * 16384],
                    b[slot * 16384],
                    c[49152],
                    col == 0,
                    pageTake,
                    128,
                    queryRows[qi],
                    (directPrevious || col + 1 == 4 || pkn[col + 1] <= 0) ? 3
                                                                          : 2);
                SetFlag<HardEvent::M_MTE1>(slot);
              }
          } else {
            for (int col = 0; col < (directPrevious ? 1 : 4); ++col)
              if (pkn[col] > 0) {
                int slot = col & 1;
                WaitFlag<HardEvent::M_MTE1>(slot);
                tl::ascend::copy_l1_to_l0a<bfloat16_t, 128, 512, false>(
                    a[slot * 16384], pr[col * 16384], queryRows[qi], 128);
                tl::ascend::copy_l1_to_l0b<bfloat16_t, 512, 128, false>(
                    b[slot * 16384], vl[psource[col] * 2048], 128, 128);
                SetFlag<HardEvent::MTE1_M>(slot);
                WaitFlag<HardEvent::MTE1_M>(slot);
                EpochTailMma<bfloat16_t, float, 128, 128>(
                    a[slot * 16384],
                    b[slot * 16384],
                    c[49152],
                    col == 0,
                    128,
                    128,
                    queryRows[qi],
                    (directPrevious || col + 1 == 4 || pkn[col + 1] <= 0) ? 3
                                                                          : 2);
                SetFlag<HardEvent::M_MTE1>(slot);
              }
          }
          SaraStreamBothSetMte1(2);
          if (w == workCount || workEpoch[w] != ep) {
            SetFlag<HardEvent::MTE1_MTE2>(1);
            if (ep + 1 < epochs) {
              int nks[4], nkn[4];
              EpochPages(pageList, pageCount, ep + 1, length, nks, nkn);
              WaitFlag<HardEvent::MTE1_MTE2>(1);
              LoadEpoch(vl, V, VC, BT, nks, nkn, prefix, num_kv_heads, kvhead);
              SetFlag<HardEvent::MTE2_MTE1>(1);
            }
          }
          SaraStreamBothWaitFix(5);
          EpochTailFix(otmp, c[49152], 128, 128, queryRows[qi]);
          SaraStreamBothSetFix(4);
        }
      }
      if ASCEND_IS_AIV {
        if constexpr (DOUBLE_S) {
          if (w < workCount) {
            const int qi = workQuery[w], ps = w & 1;
            const int logicalFirst = qs[qi] + vid * 64;
            int totalRows = qe[qi] - logicalFirst;
            totalRows = totalRows < 0 ? 0 : totalRows > 64 ? 64 : totalRows;
            totalRows = (totalRows + 1) & ~1;
            CrossCoreWaitFlag<4, PIPE_V>(ps ? 6 : 0);
            // A short Cube tile can have no rows on the second vector lane.
            if (totalRows == 0) CrossCoreWaitFlag<4, PIPE_V>(2);
            bool epochPreMasked = false;
            if constexpr (LARGE_SEGMENTS) {
              if (totalRows > 0 && !uniform[qi]) {
                int bits = 0;
                for (int col = 0; col < workPages; ++col) {
                  const bool full =
                      kn[col] == 128 &&
                      ((rowRule[qi] == 0 &&
                        ks[col] + 128 <= logicalFirst + 1) ||
                       (rowRule[qi] == 1 && ks[col] + 128 <= rowEnd[qi]) ||
                       (rowRule[qi] == 2 && ks[col] + 128 <= rowStart[qi]));
                  if (!full) bits |= 1 << col;
                }
                if (bits) {
                  auto hs = scores.template ReinterpretCast<half>();
                  SaraMaskMixedBf16Stream(hs[ps * 32768],
                                          rr[qi * 64],
                                          st[qi * 64],
                                          en[qi * 64],
                                          logicalFirst,
                                          workPages,
                                          ks,
                                          kn,
                                          bits);
                  epochPreMasked = true;
                }
              }
            }
            const bool initialize = fullCachedWork && workEpoch[w] == 0;
            const int chunks = fullProbability ? 2 : 3;
            for (int chunk = 0; chunk < chunks; ++chunk) {
              const int rowBase = chunk * (fullProbability ? 48 : 24);
              const int first = logicalFirst + rowBase;
              const int chunkRows = fullProbability ? (chunk == 0 ? 48 : 16)
                                                   : (chunk < 2 ? 24 : 16);
              const int probabilityOffset =
                  (chunk & 1) * (fullProbability ? 25088 : 12800);
              const int nr = totalRows - rowBase < chunkRows
                                 ? totalRows - rowBase
                                 : chunkRows;
              if (nr <= 0) continue;
              WaitFlag<HardEvent::MTE3_V>((chunk & 1) ? 2 : 0);
              bool full[4] = {true, true, true, true};
              bool anyMask = false;
              if (!fullCachedWork) {
                for (int col = 0; col < 4; ++col) {
                  full[col] =
                      kn[col] == 128 &&
                      ((rowRule[qi] == 0 && ks[col] + 128 <= first + 1) ||
                       (rowRule[qi] == 1 && ks[col] + 128 <= rowEnd[qi]) ||
                       (rowRule[qi] == 2 && ks[col] + 128 <= rowStart[qi]));
                  if (epochPreMasked) full[col] = true;
                  anyMask = anyMask || (col < workPages && !full[col]);
                }
              }
#define CACHE_DOUBLE_TAIL_P(PITCH, N, MASK, STATIC)                                  \
  SaraTailSoftmax<N, MASK, ScoreType, 512, false, STATIC, true, PITCH, false, true>(        \
      (__ubuf__ ScoreType*)scores[ps * 32768 + rowBase * 512].GetPhyAddr(), \
      (__ubuf__ float*)mx[qi * 64 + rowBase].GetPhyAddr(),                  \
      (__ubuf__ float*)sums[qi * 64 + rowBase].GetPhyAddr(),                \
      (__ubuf__ float*)alphas[ps * 64 + rowBase].GetPhyAddr(),              \
      (__ubuf__ bfloat16_t*)ph[probabilityOffset].GetPhyAddr(),           \
      (__ubuf__ bfloat16_t*)ph[probabilityOffset].GetPhyAddr(),           \
      false,                                                                \
      scale,                                                                \
      (__ubuf__ int*)rr[qi * 64 + rowBase].GetPhyAddr(),                    \
      (__ubuf__ int*)st[qi * 64 + rowBase].GetPhyAddr(),                    \
      (__ubuf__ int*)en[qi * 64 + rowBase].GetPhyAddr(),                    \
      uniform[qi],                                                          \
      rowRule[qi],                                                          \
      rowStart[qi],                                                         \
      rowEnd[qi],                                                           \
      first,                                                                \
      full[0],                                                              \
      ks[0],                                                                \
      kn[0],                                                                \
      full[1],                                                              \
      ks[1],                                                                \
      kn[1],                                                                \
      full[2],                                                              \
      ks[2],                                                                \
      kn[2],                                                                \
      full[3],                                                              \
      ks[3],                                                                \
      kn[3],                                                                \
      (__ubuf__ float*)alphas[128 + rowBase].GetPhyAddr(),                  \
      nr)
#define CACHE_DOUBLE_TAIL(N, MASK, STATIC)                \
  do {                                                   \
    if (fullProbability) {                               \
      if (chunk == 0) {                                  \
        CACHE_DOUBLE_TAIL_P(49, N, MASK, STATIC);          \
      } else {                                           \
        CACHE_DOUBLE_TAIL_P(17, N, MASK, STATIC);          \
      }                                                  \
    } else {                                             \
      CACHE_DOUBLE_TAIL_P(25, N, MASK, STATIC);            \
    }                                                    \
  } while (false)
#define CACHE_DIAGONAL_TAIL(PITCH, DIRECT, START, COEFF)                     \
  PrefixDiagonalTail<PITCH, ScoreType, DIRECT>(                            \
      (__ubuf__ ScoreType*)scores[ps * 32768 + rowBase * 512].GetPhyAddr(),  \
      (__ubuf__ float*)mx[qi * 64 + rowBase].GetPhyAddr(),                   \
      (__ubuf__ float*)alphas[128 + rowBase].GetPhyAddr(),                  \
      (__ubuf__ float*)alphas[ps * 64 + rowBase].GetPhyAddr(),              \
      (__ubuf__ bfloat16_t*)ph[probabilityOffset].GetPhyAddr(),             \
      scale, first, START, ks[0], kn[0], ks[1], kn[1], nr, COEFF)
#define CACHE_DIRECT_TAIL(PITCH)                                           \
  CACHE_DIAGONAL_TAIL(PITCH, true, upper[qi],                               \
      (__ubuf__ float*)selfCoeff[ps * 64 + rowBase].GetPhyAddr())
#define CACHE_INITIAL_EPOCH(PITCH)                                           \
  SaraTailSoftmaxGeneral<4, false, ScoreType, 512, false, -1, true, PITCH,     \
                         false, true, true>(                                      \
      (__ubuf__ ScoreType*)scores[ps * 32768 + rowBase * 512].GetPhyAddr(),    \
      (__ubuf__ float*)mx[qi * 64 + rowBase].GetPhyAddr(),                     \
      (__ubuf__ float*)sums[qi * 64 + rowBase].GetPhyAddr(),                   \
      (__ubuf__ float*)alphas[ps * 64 + rowBase].GetPhyAddr(),                 \
      (__ubuf__ bfloat16_t*)ph[probabilityOffset].GetPhyAddr(),               \
      (__ubuf__ bfloat16_t*)ph[probabilityOffset].GetPhyAddr(),               \
      false, 1.0f, nullptr, nullptr, nullptr, true, 0, 0, 0, 0,               \
      true, 0, 128, true, 0, 128, true, 0, 128, true, 0, 128,                 \
      (__ubuf__ float*)alphas[128 + rowBase].GetPhyAddr(), nr)
              const bool diagonalTail =
                  directCurrent ||
                  (workPages == 2 && uniform[qi] && rowRule[qi] == 2 &&
                   ks[0] < rowStart[qi] && rowStart[qi] <= ks[0] + 128 &&
                   ks[1] >= rowStart[qi] && ks[1] <= first &&
                   first + nr - 1 < ks[1] + 128);
              if (initialize) {
                if (fullProbability) {
                  if (chunk == 0) {
                    CACHE_INITIAL_EPOCH(49);
                  } else {
                    CACHE_INITIAL_EPOCH(17);
                  }
                } else {
                  CACHE_INITIAL_EPOCH(25);
                }
              } else if (diagonalTail) {
                if (directCurrent) {
                  if (fullProbability) {
                    if (chunk == 0) {
                      CACHE_DIRECT_TAIL(49);
                    } else {
                      CACHE_DIRECT_TAIL(17);
                    }
                  } else {
                    CACHE_DIRECT_TAIL(25);
                  }
                } else {
                  if (fullProbability) {
                    if (chunk == 0) {
                      CACHE_DIAGONAL_TAIL(49, false, rowStart[qi], nullptr);
                    } else {
                      CACHE_DIAGONAL_TAIL(17, false, rowStart[qi], nullptr);
                    }
                  } else {
                    CACHE_DIAGONAL_TAIL(25, false, rowStart[qi], nullptr);
                  }
                }
              } else if (workPages == 1) {
                if (anyMask)
                  CACHE_DOUBLE_TAIL(1, true, 1);
                else
                  CACHE_DOUBLE_TAIL(1, false, -1);
              } else if (workPages == 2) {
                if (!anyMask)
                  CACHE_DOUBLE_TAIL(2, false, -1);
                else if (full[0])
                  CACHE_DOUBLE_TAIL(2, true, 2);
                else
                  CACHE_DOUBLE_TAIL(2, true, -1);
              } else if (workPages == 3) {
                if (!anyMask)
                  CACHE_DOUBLE_TAIL(3, false, -1);
                else if (full[0] && full[1])
                  CACHE_DOUBLE_TAIL(3, true, 4);
                else
                  CACHE_DOUBLE_TAIL(3, true, -1);
              } else {
                if (!anyMask)
                  CACHE_DOUBLE_TAIL(4, false, -1);
                else if (full[0] && full[1] && full[2])
                  CACHE_DOUBLE_TAIL(4, true, 8);
                else
                  CACHE_DOUBLE_TAIL(4, true, -1);
              }
#undef CACHE_INITIAL_EPOCH
#undef CACHE_DIRECT_TAIL
#undef CACHE_DIAGONAL_TAIL
#undef CACHE_DOUBLE_TAIL
#undef CACHE_DOUBLE_TAIL_P
              if (chunk == 0) CrossCoreWaitFlag<4, PIPE_V>(2);
              SetFlag<HardEvent::V_MTE3>(0);
              WaitFlag<HardEvent::V_MTE3>(0);
              DataCopy(pr[vid * 1024 + rowBase * 16],
                       ph[probabilityOffset],
                       DataCopyParams((directCurrent ? 1 : workPages) * 8,
                                      nr,
                                      (fullProbability ? (chunk == 0 ? 49 : 17) : 25) - nr,
                                      128 - nr));
              SetFlag<HardEvent::MTE3_V>((chunk & 1) ? 2 : 0);
            }
            CrossCoreSetFlag<4, PIPE_V>(ps ? 7 : 1);
            CrossCoreSetFlag<4, PIPE_MTE3>(3);
            if (totalRows > 0 && !initialize) {
              SaraUpdateRows((__ubuf__ float*)mx[qi * 64].GetPhyAddr(),
                             (__ubuf__ float*)sums[qi * 64].GetPhyAddr(),
                             (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                             (__ubuf__ float*)alphas[128].GetPhyAddr());
            }
          }
        } else {
          if (w < workCount) {
            const int qi = workQuery[w], first = qs[qi] + vid * 64, ps = w & 1;
            int activeRows = qe[qi] - first;
            activeRows = activeRows < 2 ? 2 : activeRows > 64 ? 64 : activeRows;
            activeRows = (activeRows + 1) & ~1;
            CrossCoreWaitFlag<4, PIPE_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
            bool full[4], anyMask = false;
            for (int col = 0; col < 4; ++col) {
              full[col] = kn[col] == 128 &&
                          ((rowRule[qi] == 0 && ks[col] + 128 <= first + 1) ||
                           (rowRule[qi] == 1 && ks[col] + 128 <= rowEnd[qi]) ||
                           (rowRule[qi] == 2 && ks[col] + 128 <= rowStart[qi]));
              anyMask = anyMask || (col < workPages && !full[col]);
            }
#define SARA_EPOCH_SOFTMAX(MASK, STATIC)              \
  SaraWideSoftmaxBf16<MASK, STATIC, false, true, 65>( \
      (__ubuf__ ScoreType*)scores.GetPhyAddr(),       \
      (__ubuf__ float*)mx[qi * 64].GetPhyAddr(),      \
      (__ubuf__ float*)sums[qi * 64].GetPhyAddr(),    \
      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),  \
      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),          \
      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),          \
      false,                                          \
      scale,                                          \
      (__ubuf__ int*)rr[qi * 64].GetPhyAddr(),        \
      (__ubuf__ int*)st[qi * 64].GetPhyAddr(),        \
      (__ubuf__ int*)en[qi * 64].GetPhyAddr(),        \
      uniform[qi],                                    \
      rowRule[qi],                                    \
      rowStart[qi],                                   \
      rowEnd[qi],                                     \
      first,                                          \
      full[0],                                        \
      ks[0],                                          \
      kn[0],                                          \
      full[1],                                        \
      ks[1],                                          \
      kn[1],                                          \
      full[2],                                        \
      ks[2],                                          \
      kn[2],                                          \
      full[3],                                        \
      ks[3],                                          \
      kn[3],                                          \
      (__ubuf__ float*)alphas[128].GetPhyAddr(),      \
      activeRows)
#define SARA_EPOCH_TAIL(N, MASK, STATIC)                             \
  SaraTailSoftmax<N, MASK, ScoreType, 512, false, STATIC, true, 65>( \
      (__ubuf__ ScoreType*)scores.GetPhyAddr(),                      \
      (__ubuf__ float*)mx[qi * 64].GetPhyAddr(),                     \
      (__ubuf__ float*)sums[qi * 64].GetPhyAddr(),                   \
      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),                 \
      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),                         \
      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),                         \
      false,                                                         \
      scale,                                                         \
      (__ubuf__ int*)rr[qi * 64].GetPhyAddr(),                       \
      (__ubuf__ int*)st[qi * 64].GetPhyAddr(),                       \
      (__ubuf__ int*)en[qi * 64].GetPhyAddr(),                       \
      uniform[qi],                                                   \
      rowRule[qi],                                                   \
      rowStart[qi],                                                  \
      rowEnd[qi],                                                    \
      first,                                                         \
      full[0],                                                       \
      ks[0],                                                         \
      kn[0],                                                         \
      full[1],                                                       \
      ks[1],                                                         \
      kn[1],                                                         \
      full[2],                                                       \
      ks[2],                                                         \
      kn[2],                                                         \
      full[3],                                                       \
      ks[3],                                                         \
      kn[3],                                                         \
      (__ubuf__ float*)alphas[128].GetPhyAddr(),                     \
      activeRows)
            const int tailPages = workPages;
            const bool diagonalTail =
                tailPages == 2 && uniform[qi] && rowRule[qi] == 2 &&
                ks[0] < rowStart[qi] && rowStart[qi] <= ks[0] + 128 &&
                ks[1] >= rowStart[qi] && ks[1] <= first &&
                first + 63 < ks[1] + 128;
            if (diagonalTail)
              PrefixDiagonalTail<65, ScoreType>(
                  (__ubuf__ ScoreType*)scores.GetPhyAddr(),
                  (__ubuf__ float*)mx[qi * 64].GetPhyAddr(),
                  (__ubuf__ float*)alphas[128].GetPhyAddr(),
                  (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                  scale,
                  first,
                  rowStart[qi],
                  ks[0],
                  kn[0],
                  ks[1],
                  kn[1],
                  activeRows);
            else if (tailPages == 1) {
              if (anyMask)
                SARA_EPOCH_TAIL(1, true, 1);
              else
                SARA_EPOCH_TAIL(1, false, -1);
            } else if (tailPages == 2) {
              if (anyMask) {
                if (full[0])
                  SARA_EPOCH_TAIL(2, true, 2);
                else
                  SARA_EPOCH_TAIL(2, true, -1);
              } else
                SARA_EPOCH_TAIL(2, false, -1);
            } else if (tailPages == 3) {
              if (anyMask) {
                if (full[0] && full[1])
                  SARA_EPOCH_TAIL(3, true, 4);
                else
                  SARA_EPOCH_TAIL(3, true, -1);
              } else
                SARA_EPOCH_TAIL(3, false, -1);
            } else {
              if (anyMask) {
                if (full[0] && full[1] && full[2])
                  SARA_EPOCH_SOFTMAX(true, 8);
                else
                  SARA_EPOCH_SOFTMAX(true, -1);
              } else
                SARA_EPOCH_SOFTMAX(false, -1);
            }
#undef SARA_EPOCH_TAIL
#undef SARA_EPOCH_SOFTMAX
            CrossCoreSetFlag<4, PIPE_V>(1);
            CrossCoreWaitFlag<4, PIPE_V>(2);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(
                pr[vid * 1024],
                ph,
                DataCopyParams((tailPages < 4 ? tailPages : 4) * 8, 64, 1, 64));
            CrossCoreSetFlag<4, PIPE_MTE3>(3);
            SetFlag<HardEvent::MTE3_V>(0);
            SaraUpdateRows((__ubuf__ float*)mx[qi * 64].GetPhyAddr(),
                           (__ubuf__ float*)sums[qi * 64].GetPhyAddr(),
                           (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                           (__ubuf__ float*)alphas[128].GetPhyAddr());
          }
        }
        if (w >= 1) {
          const int qi = workQuery[w - 1], ps = (w - 1) & 1;
          auto directValue = ph[fullProbability ? 25088 : 12800];
          int directRows = qe[qi] - qs[qi] - (int)vid * 64;
          directRows = directRows < 0 ? 0 : directRows > 64 ? 64 : directRows;
          if (directPrevious && directRows > 0) {
            WaitFlag<HardEvent::MTE3_V>(2);
            SetFlag<HardEvent::V_MTE2>(1);
            WaitFlag<HardEvent::V_MTE2>(1);
            if (directRows > 0) {
              DataCopyPad(
                  directValue,
                  V[((int64_t)(qs[qi] - prefix + vid * 64) * num_kv_heads +
                     kvhead) *
                    128],
                  DataCopyExtParams{(uint16_t)directRows,
                                    256,
                                    (uint32_t)(num_kv_heads - 1) * 256,
                                    0,
                                    0},
                  DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
              SetFlag<HardEvent::MTE2_V>(1);
            }
          }
          CrossCoreWaitFlag<4, PIPE_V>(4);
          if constexpr (DOUBLE_S) {
            if (w == 1 && commonFirstEpoch && !fullProbability) {
              WaitFlag<HardEvent::MTE3_V>(1);
            }
          }
          int outputRows = qe[qi] - qs[qi] - (int)vid * 64;
          outputRows = outputRows < 2 ? 2 : outputRows > 64 ? 64 : outputRows;
          outputRows = (outputRows + 1) & ~1;
          if (DOUBLE_S && directRows == 0) {
            if (w == workCount) SetFlag<HardEvent::MTE3_V>(1);
          } else if (w - 1 == lastWork[qi]) {
            if constexpr (!DOUBLE_S) WaitFlag<HardEvent::MTE3_V>(0);
            if (directPrevious) {
              if (directRows > 0) {
                WaitFlag<HardEvent::MTE2_V>(1);
#define DIRECT_FINAL(FIRST)                              \
  PrefixFinalizeDirectSelf<AccType, FIRST>(              \
      (__ubuf__ AccType*)acc[qi * 8192].GetPhyAddr(),    \
      (__ubuf__ half*)otmp.GetPhyAddr(),                 \
      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),     \
      (__ubuf__ float*)sums[qi * 64].GetPhyAddr(),       \
      (__ubuf__ float*)selfCoeff[ps * 64].GetPhyAddr(),  \
      (__ubuf__ bfloat16_t*)directValue.GetPhyAddr(),    \
      (__ubuf__ bfloat16_t*)acc[qi * 8192].GetPhyAddr(), \
      directRows)
                if (commonFirstEpoch && workEpoch[w - 1] == 0)
                  DIRECT_FINAL(true);
                else
                  DIRECT_FINAL(false);
#undef DIRECT_FINAL
              }
              SetFlag<HardEvent::MTE3_V>(2);
            } else {
              if (commonFirstEpoch && workEpoch[w - 1] == 0) {
                PrefixFinalizeValidRows<true, half, true, AccType>(
                    (__ubuf__ AccType*)acc[qi * 8192].GetPhyAddr(),
                    (__ubuf__ float*)otmp.GetPhyAddr(),
                    (__ubuf__ half*)otmp.GetPhyAddr(),
                    (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                    (__ubuf__ float*)sums[qi * 64].GetPhyAddr(),
                    (DOUBLE_S
                         ? (__ubuf__ bfloat16_t*)acc[qi * 8192].GetPhyAddr()
                         : (__ubuf__ bfloat16_t*)ph.GetPhyAddr()),
                    outputRows);
              } else {
                PrefixFinalizeValidRows<true, half, false, AccType>(
                    (__ubuf__ AccType*)acc[qi * 8192].GetPhyAddr(),
                    (__ubuf__ float*)otmp.GetPhyAddr(),
                    (__ubuf__ half*)otmp.GetPhyAddr(),
                    (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                    (__ubuf__ float*)sums[qi * 64].GetPhyAddr(),
                    (DOUBLE_S
                         ? (__ubuf__ bfloat16_t*)acc[qi * 8192].GetPhyAddr()
                         : (__ubuf__ bfloat16_t*)ph.GetPhyAddr()),
                    outputRows);
              }
            }
            SetFlag<HardEvent::V_MTE3>(DOUBLE_S ? 1 : 0);
            WaitFlag<HardEvent::V_MTE3>(DOUBLE_S ? 1 : 0);
            int valid = qe[qi] - qs[qi] - (int)vid * 64;
            valid = valid < 0 ? 0 : valid > 64 ? 64 : valid;
            if constexpr (DOUBLE_S) {
              auto output = acc.template ReinterpretCast<bfloat16_t>();
              tl::ascend::copy_ub_to_gm<bfloat16_t, 128, 64>(
                  O[((int64_t)(qs[qi] - prefix + vid * 64) * 8 + head) * 128],
                  output[qi * 8192],
                  8 * 128,
                  valid,
                  128);
              if (w == workCount) SetFlag<HardEvent::MTE3_V>(1);
            } else {
              tl::ascend::copy_ub_to_gm<bfloat16_t, 128, 64>(
                  O[((int64_t)(qs[qi] - prefix + vid * 64) * 8 + head) * 128],
                  ph,
                  8 * 128,
                  valid,
                  128);
              SetFlag<HardEvent::MTE3_V>(0);
            }
          } else if (commonFirstEpoch && workEpoch[w - 1] == 0)
            PrefixFirstHalfRows<AccType>(
                (__ubuf__ AccType*)acc[qi * 8192].GetPhyAddr(),
                (__ubuf__ half*)otmp.GetPhyAddr(),
                outputRows);
          else
            PrefixRescaleValidRows<half, AccType>(
                (__ubuf__ AccType*)acc[qi * 8192].GetPhyAddr(),
                (__ubuf__ half*)otmp.GetPhyAddr(),
                (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                outputRows);
          CrossCoreSetFlag<4, PIPE_V>(5);
        }
      }
      directPrevious = directCurrent;
    }
  }
  if ASCEND_IS_AIC {
    WaitFlag<HardEvent::MTE1_MTE2>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(1);
    WaitFlag<HardEvent::MTE1_MTE2>(2);
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);

    SaraStreamBothWaitFix(1);
    if constexpr (DOUBLE_S) SaraStreamBothWaitFix(7);
    SaraStreamBothWaitFix(5);
  }
  if ASCEND_IS_AIV {
    CrossCoreWaitFlag<4, PIPE_V>(2);
    WaitFlag<HardEvent::MTE3_V>(0);
    if constexpr (DOUBLE_S) WaitFlag<HardEvent::MTE3_V>(1);
    if constexpr (DOUBLE_S) WaitFlag<HardEvent::MTE3_V>(2);
  }
  PipeBarrier<PIPE_ALL>();
}
}  // namespace SaraPrefixEpoch

#endif
