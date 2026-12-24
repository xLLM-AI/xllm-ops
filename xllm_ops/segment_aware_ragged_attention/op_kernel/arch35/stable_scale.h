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

#ifndef SARA_STABLE_SCALE_H
#define SARA_STABLE_SCALE_H

#include "kernel_operator.h"

namespace SaraStableScale {
constexpr uint32_t kScaleThreshold = 0x5f800000U;  // FP32 encoding of 2^64.
constexpr int32_t kScanElements = 32768;

__simd_vf__ inline void MaxMagnitude(__ubuf__ uint16_t* source,
                                     __ubuf__ uint16_t* result,
                                     uint32_t count) {
  using namespace AscendC::Reg;
  constexpr uint32_t lanes = 128;
  const uint32_t repeats = (count + lanes - 1) / lanes;
  MaskReg full = CreateMask<uint16_t, MaskPattern::ALL>();
  RegTensor<uint16_t> maximum, signless, values;
  Duplicate(maximum, uint16_t{0});
  Duplicate(signless, uint16_t{0x7fff});
  for (uint32_t repeat = 0; repeat < repeats; ++repeat) {
    MaskReg valid = UpdateMask<uint16_t>(count);
    LoadAlign(values, source + repeat * lanes);
    And(values, values, signless, valid);
    Max(maximum, maximum, values, full);
  }
  Reduce<ReduceType::MAX>(maximum, maximum, full);
  StoreAlign<uint16_t, StoreDist::DIST_FIRST_ELEMENT_B16>(
      result, maximum, full);
}

constexpr uint32_t kMagnitudeLanes = 128;

__simd_vf__ inline void ClearMagnitude(__ubuf__ uint16_t* result) {
  using namespace AscendC::Reg;
  MaskReg full = CreateMask<uint16_t, MaskPattern::ALL>();
  RegTensor<uint16_t> zero;
  Duplicate(zero, uint16_t{0});
  StoreAlign(result, zero, full);
}

// Treat both BF16 halves of each lane identically. Saturating add
// marks either half with a sign bit once its magnitude reaches limit.
__simd_vf__ inline void AccumulateMagnitude(
    __ubuf__ uint16_t* data, __ubuf__ uint16_t* result,
    uint32_t count, uint16_t limit) {
  using namespace AscendC::Reg;
  MaskReg full = CreateMask<uint32_t, MaskPattern::ALL>();
  RegTensor<uint32_t> hazards, first, second, clearSign, biased;
  LoadAlign(hazards, reinterpret_cast<__ubuf__ uint32_t*>(result));
  Duplicate(clearSign, uint32_t{0x7fff7fff});
  const uint32_t bias = 0x8000U - limit;
  Duplicate(biased, bias | (bias << 16));
  const uint32_t pairs = count / 2;
  auto input = reinterpret_cast<__ubuf__ uint32_t*>(data);
  RegTensor<uint32_t> next, nextResult, moreHazards;
  Duplicate(moreHazards, uint32_t{0});
  uint32_t pos = 0;
  for (; pos + 128 <= pairs; pos += 128) {
    LoadAlign(first, input + pos);
    LoadAlign(next, input + pos + 64);
    And(first, first, clearSign, full);
    And(next, next, clearSign, full);
    Add(second, first, biased, full);
    Add(nextResult, next, biased, full);
    Or(hazards, hazards, second, full);
    Or(moreHazards, moreHazards, nextResult, full);
  }
  Or(hazards, hazards, moreHazards, full);
  uint32_t remaining = pairs - pos;
  for (; pos < pairs; pos += 64) {
    MaskReg valid = UpdateMask<uint32_t>(remaining);
    LoadAlign(first, input + pos);
    And(first, first, clearSign, valid);
    Add(second, first, biased, valid);
    Or(hazards, hazards, second, full);
  }
  StoreAlign(reinterpret_cast<__ubuf__ uint32_t*>(result), hazards, full);
}

__simd_vf__ inline void WriteHazard(
    __ubuf__ uint16_t* result) {
  using namespace AscendC::Reg;
  MaskReg full = CreateMask<uint16_t, MaskPattern::ALL>();
  RegTensor<uint16_t> maximum, zero, one;
  LoadAlign(maximum, result);
  Reduce<ReduceType::MAX>(maximum, maximum, full);
  MaskReg hazard;
  CompareScalar<uint16_t, AscendC::CMPMODE::GE>(hazard, maximum, uint16_t{0x8000}, full);
  Duplicate(zero, uint16_t{0});
  Duplicate(one, uint16_t{1});
  Select(maximum, one, zero, hazard);
  StoreAlign<uint16_t, StoreDist::DIST_FIRST_ELEMENT_B16>(result, maximum, full);
}

struct ScoreScan {
  AscendC::LocalTensor<uint16_t> data{AscendC::TPosition::VECCALC, 0, kScanElements * 2};
  AscendC::LocalTensor<uint16_t> peak{
      AscendC::TPosition::VECCALC, kScanElements * 4, kMagnitudeLanes};
  int32_t slot = 0;

  __aicore__ inline void Init() {
    using namespace AscendC;
    ClearMagnitude(reinterpret_cast<__ubuf__ uint16_t*>(peak.GetPhyAddr()));
    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
  }

  __aicore__ inline void Scan(
      const AscendC::GlobalTensor<uint16_t>& input,
      int64_t begin, int64_t end, uint16_t limit) {
    using namespace AscendC;
    for (int64_t i = begin; i < end; i += kScanElements) {
      const int32_t len = end - i < kScanElements ? end - i : kScanElements;
      const auto next = data[slot * kScanElements];
      WaitFlag<HardEvent::V_MTE2>(slot);
      DataCopy(next, input[i], len);
      SetFlag<HardEvent::MTE2_V>(slot);
      WaitFlag<HardEvent::MTE2_V>(slot);
      PipeBarrier<PIPE_V>();
      AccumulateMagnitude(
          reinterpret_cast<__ubuf__ uint16_t*>(next.GetPhyAddr()),
          reinterpret_cast<__ubuf__ uint16_t*>(peak.GetPhyAddr()), len, limit);
      SetFlag<HardEvent::V_MTE2>(slot);
      slot = 1 - slot;
    }
  }

  __aicore__ inline void Finish(GM_ADDR guard, int32_t core, uint16_t limit) {
    using namespace AscendC;
    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    PipeBarrier<PIPE_V>();
    WriteHazard(reinterpret_cast<__ubuf__ uint16_t*>(peak.GetPhyAddr()));
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    GlobalTensor<uint16_t> flags;
    flags.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(guard));
    DataCopyPad(flags[core], peak, DataCopyExtParams{1, 2, 0, 0, 0});
    PipeBarrier<PIPE_MTE3>();
    // Ascend's AIV-only event is consumed exactly once by every lane.
    ffts_cross_core_sync(PIPE_MTE3, GetffstMsg(0, SYNC_AIV_ONLY_ALL));
  }
};

static __aicore__ __attribute__((noinline)) void ScanScoreInputs(
    GM_ADDR query,
    GM_ADDR key,
    GM_ADDR prefixLens,
    GM_ADDR keyCache,
    GM_ADDR blockTable,
    GM_ADDR guard,
    const optiling::SegmentAwareRaggedAttentionTilingData& tiling,
    uint32_t scaleMagnitude,
    int32_t scanRank,
    int32_t earlyLanes,
    int32_t scanLanes) {
  using namespace AscendC;
  if ASCEND_IS_AIV {
    if (scanRank >= scanLanes) {
      ffts_cross_core_sync(PIPE_MTE3, GetffstMsg(0, SYNC_AIV_ONLY_ALL));
      return;
    }
    InitSocState();
    // Bound every partial score, including paths that store it in FP16.
    // With |Q| and |K| below the cutoff, D <= 128 gives |QK| < 2^15
    // before and after scaling. Round |scale| up to a power of two.
    const int32_t scalePower =
        scaleMagnitude <= 0x3f800000U
            ? 0
            : static_cast<int32_t>(scaleMagnitude >> 23) - 127 +
                  ((scaleMagnitude & 0x7fffffU) != 0);
    const uint16_t limit =
        static_cast<uint16_t>((131 - (scalePower + 1) / 2) << 7);
    const int32_t core = scanRank;
    GlobalTensor<uint16_t> queries, keys, cachedKeys;
    queries.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(query));
    keys.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(key));
    cachedKeys.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(keyCache));
    GlobalTensor<int32_t> prefixes, pages;
    prefixes.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(prefixLens));
    pages.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(blockTable));
    const int64_t keyWidth = tiling.numKVHeads * tiling.headDim;
    const int64_t queryElements = int64_t{tiling.totalQ} * 8 * tiling.headDim;
    const int64_t keyElements = tiling.totalQ * keyWidth;
    const int64_t denseElements = queryElements + keyElements;
    int64_t totalElements = denseElements;
    for (uint32_t b = 0; b < tiling.batch; ++b) {
      totalElements += prefixes.GetValue(b) * keyWidth;
    }

    // Partition the logical Q/K stream before looking up physical cache pages.
    // Each AIV reads only the pieces within its aligned interval.
    constexpr int32_t lateWeight = 2;
    const int32_t units = earlyLanes + lateWeight * (scanLanes - earlyLanes);
    const int64_t slice = ((totalElements + units * 32 - 1) / (units * 32)) * 32;
    const int32_t firstUnit = scanRank < earlyLanes
        ? scanRank
        : earlyLanes + lateWeight * (scanRank - earlyLanes);
    const int32_t width = scanRank < earlyLanes ? 1 : lateWeight;
    const int64_t begin = scanRank < scanLanes ? firstUnit * slice : totalElements;
    const int64_t end = totalElements < begin + width * slice
        ? totalElements : begin + width * slice;
    const int64_t queryEnd = (end < queryElements ? end : queryElements);
    const int64_t keyBegin =
        (begin > queryElements ? begin - queryElements : 0);
    const int64_t keyEnd =
        (end < denseElements ? end - queryElements : keyElements);
    ScoreScan scan;
    scan.Init();
    scan.Scan(queries, begin, queryEnd, limit);
    scan.Scan(keys, keyBegin, keyEnd, limit);
    const int64_t pageElements = 128 * keyWidth;
    int64_t requestBegin = denseElements;
    for (uint32_t b = 0; b < tiling.batch && requestBegin < end;
         ++b) {
      const int32_t pagesInBatch = prefixes.GetValue(b) / 128;
      const int64_t firstPage =
          begin > requestBegin ? (begin - requestBegin) / pageElements : 0;
      const int64_t tableBase = int64_t{b} * tiling.maxBlocks;
      for (int64_t p = firstPage; p < pagesInBatch; ++p) {
        const int64_t pageBegin = requestBegin + p * pageElements;
        if (pageBegin >= end) {
          break;
        }
        const int64_t lo = (begin > pageBegin ? begin - pageBegin : 0);
        const int64_t hi =
            (end - pageBegin < pageElements ? end - pageBegin : pageElements);
        const int64_t addr = pages.GetValue(tableBase + p) * pageElements;
        scan.Scan(cachedKeys, addr + lo, addr + hi, limit);
      }
      requestBegin += pagesInBatch * pageElements;
    }
    scan.Finish(guard, core, limit);
  }
}

static __aicore__ __attribute__((noinline)) bool NeedsWideDot(
    GM_ADDR guard, int32_t cores) {
  using namespace AscendC;
  wait_flag_dev(PIPE_MTE2, SYNC_AIV_ONLY_ALL);
  GlobalTensor<uint16_t> flags;
  flags.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(guard));
  const auto data = LocalTensor<uint16_t>(TPosition::VECCALC, 256 * 1024 - 512, 128);
  const auto maximum = LocalTensor<uint16_t>(TPosition::VECCALC, 256 * 1024 - 256, 16);
  DataCopy(data, flags, (cores + 15) / 16 * 16);
  SetFlag<HardEvent::MTE2_V>(0);
  WaitFlag<HardEvent::MTE2_V>(0);
  MaxMagnitude(reinterpret_cast<__ubuf__ uint16_t*>(data.GetPhyAddr()),
               reinterpret_cast<__ubuf__ uint16_t*>(maximum.GetPhyAddr()), cores);
  SetFlag<HardEvent::V_S>(0);
  WaitFlag<HardEvent::V_S>(0);
  return maximum.GetValue(0) != 0;
}
__aicore__ inline float WidenBf16(uint16_t bits) {
  return __builtin_bit_cast(float, static_cast<uint32_t>(bits) << 16);
}

static __aicore__ __attribute__((noinline)) void RunZeroScale(
    GM_ADDR value,
    GM_ADDR qSeqStarts,
    GM_ADDR segmentOffsets,
    GM_ADDR segmentRules,
    GM_ADDR prefixLens,
    GM_ADDR valueCache,
    GM_ADDR blockTable,
    GM_ADDR output,
    const optiling::SegmentAwareRaggedAttentionTilingData& tiling) {
  using namespace AscendC;
  if ASCEND_IS_AIV {
    InitSocState();
    GlobalTensor<uint16_t> liveValues, cachedValues;
    liveValues.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(value));
    cachedValues.SetGlobalBuffer(
        reinterpret_cast<__gm__ uint16_t*>(valueCache));
    GlobalTensor<bfloat16_t> out;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    GlobalTensor<int32_t> starts, offsets, rules, prefix, pages;
    starts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qSeqStarts));
    offsets.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(segmentOffsets));
    rules.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(segmentRules));
    prefix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(prefixLens));
    pages.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(blockTable));

    const int32_t dim = tiling.headDim;
    const int32_t core = GetBlockIdx();
    const int32_t step = tiling.usedCoreNum * 2;
    const auto sum = LocalTensor<float>(TPosition::VECCALC, 0, 128);
    const auto average = LocalTensor<float>(TPosition::VECCALC, 512, 128);
    const auto outputRow =
        LocalTensor<bfloat16_t>(TPosition::VECCALC, 1024, 128);

    // All visible logits are zero. The visible prefix grows monotonically as
    // each core advances through a request. Rule 2 adds only the current V.
    for (uint32_t b = 0; b < tiling.batch; ++b) {
      const int32_t first = starts.GetValue(b);
      const int32_t count = starts.GetValue(b + 1) - first;
      if (core >= count) {
        continue;
      }
      const int32_t cached = prefix.GetValue(b);
      const int64_t offsetBase = static_cast<int64_t>(b) * (tiling.maxSegs + 1);
      const int64_t pageBase = static_cast<int64_t>(b) * tiling.maxBlocks;
      for (uint32_t kvHead = 0; kvHead < tiling.numKVHeads; ++kvHead) {
        for (int32_t d = 0; d < dim; ++d) {
          sum.SetValue(d, 0.0f);
        }
        uint32_t segment = 0;
        int32_t col = 0;
        for (int64_t row = core; row < count; row += step) {
          const int32_t logicalRow = cached + row;
          while (offsets.GetValue(offsetBase + segment + 1) <= logicalRow) {
            ++segment;
          }
          const int32_t rule = rules.GetValue(segment);
          const int32_t prefixEnd =
              rule == 0 ? logicalRow + 1
                        : offsets.GetValue(offsetBase + segment + (rule == 1));
          for (; col < prefixEnd; ++col) {
            const bool fromCache = col < cached;
            const int64_t token =
                fromCache
                    ? 128LL * pages.GetValue(pageBase + col / 128) + col % 128
                    : static_cast<int64_t>(first) + col - cached;
            const int64_t base = (token * tiling.numKVHeads + kvHead) * dim;
            const auto& values = fromCache ? cachedValues : liveValues;
            for (int32_t d = 0; d < dim; ++d) {
              sum.SetValue(
                  d, sum.GetValue(d) + WidenBf16(values.GetValue(base + d)));
            }
          }

          const bool includeSelf = rule == 2;
          const int64_t selfBase =
              ((first + row) * tiling.numKVHeads + kvHead) * dim;
          const float countVisible =
              static_cast<float>(prefixEnd + includeSelf);
          for (int32_t d = 0; d < dim; ++d) {
            const float self =
                includeSelf ? WidenBf16(liveValues.GetValue(selfBase + d))
                            : 0.0f;
            average.SetValue(d, (sum.GetValue(d) + self) / countVisible);
          }
          SetFlag<HardEvent::S_V>(0);
          WaitFlag<HardEvent::S_V>(0);
          Cast(outputRow, average, RoundMode::CAST_RINT, dim);
          SetFlag<HardEvent::V_MTE3>(0);
          WaitFlag<HardEvent::V_MTE3>(0);
          const int64_t queryBase =
              ((first + row) * 8 + kvHead * tiling.kvGroup) * dim;
          for (uint32_t groupHead = 0; groupHead < tiling.kvGroup;
               ++groupHead) {
            DataCopy(out[queryBase + groupHead * dim], outputRow, dim);
          }
          SetFlag<HardEvent::MTE3_S>(0);
          WaitFlag<HardEvent::MTE3_S>(0);
        }
      }
    }
  }
}

// A finite BF16 product is an integer multiple of 2^-266 with magnitude
// below 2^256. Seventeen 32-bit words hold the signed sum of 128 such
// products and the difference between two sums.
struct WideDot {
  static constexpr int kWords = 17;
  uint32_t words[kWords]{};

  __aicore__ inline void AddProduct(uint16_t left, uint16_t right) {
    const uint32_t leftExponent = (left >> 7) & 0xff;
    const uint32_t rightExponent = (right >> 7) & 0xff;
    const uint32_t leftSignificand = (left & 0x7f) + (leftExponent ? 128 : 0);
    const uint32_t rightSignificand =
        (right & 0x7f) + (rightExponent ? 128 : 0);
    const uint32_t shift = (leftExponent ? leftExponent - 1 : 0) +
                           (rightExponent ? rightExponent - 1 : 0);
    uint64_t carry = static_cast<uint64_t>(leftSignificand * rightSignificand)
                     << (shift % 32);
    const bool subtract = ((left ^ right) & 0x8000) != 0;
    for (int i = shift / 32; carry != 0 && i < kWords; ++i) {
      const uint32_t part = static_cast<uint32_t>(carry);
      const uint32_t previous = words[i];
      if (subtract) {
        words[i] = previous - part;
        carry = (carry >> 32) + (previous < part);
      } else {
        words[i] = previous + part;
        carry = (carry >> 32) + (words[i] < previous);
      }
    }
  }

  __aicore__ inline bool GreaterThan(const WideDot& other) const {
    const uint32_t sign = words[kWords - 1] >> 31;
    const uint32_t otherSign = other.words[kWords - 1] >> 31;
    if (sign != otherSign) {
      return sign < otherSign;
    }
    for (int i = kWords - 1; i >= 0; --i) {
      if (words[i] != other.words[i]) {
        return words[i] > other.words[i];
      }
    }
    return false;
  }

  // Subtract in fixed point before rescaling. Converting the two logits to
  // FP32 first would lose small gaps between otherwise large equal terms.
  __aicore__ inline float ScaledGap(const WideDot& smaller,
                                    int scaleExponent,
                                    float scaleSignificand) const {
    uint32_t previous = 0;
    uint32_t high = 0;
    uint32_t next = 0;
    uint64_t borrow = 0;
    int top = -1;
    for (int i = 0; i < kWords; ++i) {
      const uint64_t subtrahend =
          static_cast<uint64_t>(smaller.words[i]) + borrow;
      const uint32_t word = static_cast<uint32_t>(words[i] - subtrahend);
      borrow = words[i] < subtrahend;
      if (word != 0) {
        top = i;
        high = word;
        next = previous;
      }
      previous = word;
    }
    if (top < 0) {
      return 0.0f;
    }
    const int exponent = 32 * top - 266 + scaleExponent;
    if (exponent >= 7) {
      return 128.0f;
    }
    if (exponent < -126) {
      return 0.0f;
    }
    const float powerOfTwo =
        __builtin_bit_cast(float, static_cast<uint32_t>(exponent + 127) << 23);
    const float leadingWords =
        static_cast<float>(high) + static_cast<float>(next) * 0x1p-32f;
    return leadingWords * scaleSignificand * powerOfTwo;
  }
};

// Only nonpositive exponents are evaluated. A discarded term below exp(-80)
// cannot affect a BF16 result at the accuracy required by this operator.
__aicore__ inline float Weight(float exponent,
                               const AscendC::LocalTensor<float>& scalar) {
  using namespace AscendC;
  if (exponent == 0.0f) {
    return 1.0f;
  }
  if (exponent < -80.0f) {
    return 0.0f;
  }
  SetFlag<HardEvent::S_V>(0);
  WaitFlag<HardEvent::S_V>(0);
  Duplicate(scalar, exponent, 1);
  PipeBarrier<PIPE_V>();
  Exp(scalar, scalar, 1);
  SetFlag<HardEvent::V_S>(0);
  WaitFlag<HardEvent::V_S>(0);
  return scalar.GetValue(0);
}

static __aicore__ __attribute__((noinline)) void Run(
    GM_ADDR query,
    GM_ADDR key,
    GM_ADDR value,
    GM_ADDR qSeqStarts,
    GM_ADDR segmentOffsets,
    GM_ADDR segmentRules,
    GM_ADDR prefixLens,
    GM_ADDR keyCache,
    GM_ADDR valueCache,
    GM_ADDR blockTable,
    GM_ADDR output,
    const optiling::SegmentAwareRaggedAttentionTilingData& tiling,
    uint32_t scaleBits,
    int32_t replayWorkers = 0,
    int32_t replayIndex = 0) {
  using namespace AscendC;
  if ASCEND_IS_AIV {
    InitSocState();
    GlobalTensor<uint16_t> q, k, v, kc, vc;
    GlobalTensor<bfloat16_t> out;
    q.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(query));
    k.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(key));
    v.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(value));
    kc.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(keyCache));
    vc.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(valueCache));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    GlobalTensor<int32_t> starts, offsets, rules, prefix, pages;
    starts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qSeqStarts));
    offsets.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(segmentOffsets));
    rules.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(segmentRules));
    prefix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(prefixLens));
    pages.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(blockTable));

    const int32_t dim = tiling.headDim;
    const int32_t step = replayWorkers > 0 ? replayWorkers : tiling.usedCoreNum * 2;
    const int32_t core = replayWorkers > 0 ? replayIndex : GetBlockIdx();
    const uint16_t scoreSign =
        static_cast<uint16_t>((scaleBits >> 16) & 0x8000);
    int scaleExponent = static_cast<int>((scaleBits >> 23) & 0xffU) - 127;
    uint32_t mantissa = scaleBits & 0x7fffffU;
    if (scaleExponent == -127) {
      const int leading = 31 - __builtin_clz(mantissa);
      scaleExponent = leading - 149;
      mantissa = (mantissa << (23 - leading)) & 0x7fffffU;
    }
    const float scaleSignificand =
        __builtin_bit_cast(float, 0x3f800000U | mantissa);
    const auto scalar = LocalTensor<float>(TPosition::VECCALC, 0, 8);
    const auto queryRow = LocalTensor<uint16_t>(TPosition::VECCALC, 32, 128);
    const auto accumulated = LocalTensor<float>(TPosition::VECCALC, 544, 128);
    const auto outputRow =
        LocalTensor<bfloat16_t>(TPosition::VECCALC, 1056, 128);

    for (uint32_t b = 0; b < tiling.batch; ++b) {
      const int32_t first = starts.GetValue(b);
      const int32_t count = starts.GetValue(b + 1) - first;
      const int32_t cached = prefix.GetValue(b);
      const int64_t offsetBase = static_cast<int64_t>(b) * (tiling.maxSegs + 1);
      const int64_t pageBase = static_cast<int64_t>(b) * tiling.maxBlocks;
      uint32_t segment = 0;
      for (int64_t row = core; row < count; row += step) {
        const int32_t logicalRow = cached + row;
        while (offsets.GetValue(offsetBase + segment + 1) <= logicalRow) {
          ++segment;
        }
        const int32_t rule = rules.GetValue(segment);
        const int32_t prefixEnd =
            rule == 0 ? logicalRow + 1
                      : offsets.GetValue(offsetBase + segment + (rule == 1));
        const int32_t visibleCount = prefixEnd + (rule == 2);
        for (int32_t head = 0; head < 8; ++head) {
          const int64_t queryBase = ((first + row) * 8 + head) * dim;
          const int64_t kvHead = head / tiling.kvGroup;
          for (int32_t d = 0; d < dim; ++d) {
            queryRow.SetValue(d, q.GetValue(queryBase + d) ^ scoreSign);
            accumulated.SetValue(d, 0.0f);
          }
          WideDot maximum;
          float denominator = 0.0f;
          for (int32_t j = 0; j < visibleCount; ++j) {
            const int32_t col = j < prefixEnd ? j : logicalRow;
            const bool fromCache = col < cached;
            const int64_t token =
                fromCache
                    ? 128LL * pages.GetValue(pageBase + col / 128) + col % 128
                    : static_cast<int64_t>(first) + col - cached;
            const int64_t kvBase = (token * tiling.numKVHeads + kvHead) * dim;
            const auto& keys = fromCache ? kc : k;
            const auto& values = fromCache ? vc : v;
            WideDot score;
            for (int32_t d = 0; d < dim; ++d) {
              score.AddProduct(queryRow.GetValue(d), keys.GetValue(kvBase + d));
            }
            const bool updateMax = j == 0 || score.GreaterThan(maximum);
            float weight = 0.0f;
            if (j != 0) {
              const float gap =
                  updateMax ? score.ScaledGap(
                                  maximum, scaleExponent, scaleSignificand)
                            : maximum.ScaledGap(
                                  score, scaleExponent, scaleSignificand);
              weight = Weight(-gap, scalar);
            }
            const float oldWeight = updateMax ? weight : 1.0f;
            const float newWeight = updateMax ? 1.0f : weight;
            for (int32_t d = 0; d < dim; ++d) {
              const float element = WidenBf16(values.GetValue(kvBase + d));
              accumulated.SetValue(
                  d, oldWeight * accumulated.GetValue(d) + newWeight * element);
            }
            denominator = oldWeight * denominator + newWeight;
            if (updateMax) {
              maximum = score;
            }
          }
          for (int32_t d = 0; d < dim; ++d) {
            accumulated.SetValue(d, accumulated.GetValue(d) / denominator);
          }
          SetFlag<HardEvent::S_V>(0);
          WaitFlag<HardEvent::S_V>(0);
          Cast(outputRow, accumulated, RoundMode::CAST_RINT, dim);
          SetFlag<HardEvent::V_MTE3>(0);
          WaitFlag<HardEvent::V_MTE3>(0);
          DataCopy(out[queryBase], outputRow, dim);
          SetFlag<HardEvent::MTE3_S>(0);
          WaitFlag<HardEvent::MTE3_S>(0);
        }
      }
    }
  }
}
}  // namespace SaraStableScale

#endif
