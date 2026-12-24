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
constexpr float kScaleThreshold = 0x1p64f;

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
                                    uint32_t scaleBits) const {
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
    const int exponent =
        32 * top - 266 + static_cast<int>(scaleBits >> 23) - 127;
    if (exponent >= 7) {
      return 128.0f;
    }
    if (exponent < -126) {
      return 0.0f;
    }
    const float scaleSignificand =
        __builtin_bit_cast(float, 0x3f800000U | (scaleBits & 0x7fffffU));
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
    float scale) {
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
    const int32_t step = tiling.usedCoreNum * 2;
    const int32_t core = GetBlockIdx();
    const uint32_t scaleBits =
        __builtin_bit_cast(uint32_t, scale) & 0x7fffffffU;
    const uint16_t scoreSign = scale < 0 ? 0x8000 : 0;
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
              const float gap = updateMax ? score.ScaledGap(maximum, scaleBits)
                                          : maximum.ScaledGap(score, scaleBits);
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
