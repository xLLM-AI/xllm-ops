// Copyright (c) 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0

#ifndef XLLM_MC2_ARCH35_VF_GATE_NORM_H
#define XLLM_MC2_ARCH35_VF_GATE_NORM_H

#include "basic_api/kernel_basic_intf.h"

#include "alltoall_gate_matmul_rmsnorm_gate_add_tiling_data.h"

namespace XLLM {
namespace V = AscendC::MicroAPI;
using Bf = bfloat16_t;
using Vec = V::RegTensor<float>;
using HalfVec = V::RegTensor<Bf>;
constexpr uint32_t kPanel = 256;
constexpr uint32_t kLanes = 64;
constexpr uint32_t kHeads = kShard / kHead;
constexpr uint32_t kAllHeads = kWidth / kHead;
constexpr V::CastTrait kUp = {V::RegLayout::ZERO,
                              V::SatMode::UNKNOWN,
                              V::MaskMergeMode::ZEROING,
                              AscendC::RoundMode::UNKNOWN};
constexpr V::CastTrait kDown = {V::RegLayout::ZERO,
                                V::SatMode::NO_SAT,
                                V::MaskMergeMode::ZEROING,
                                AscendC::RoundMode::CAST_RINT};

__simd_callee__ inline void ReadVec(Vec& x,
                                    __ubuf__ Bf* src,
                                    V::MaskReg& mask) {
  HalfVec bf;
  V::DataCopy<Bf, V::LoadDist::DIST_UNPACK_B16>(bf, src);
  V::Cast<float, Bf, kUp>(x, bf, mask);
}

__simd_callee__ inline void RoundBf(Vec& x, V::MaskReg& mask) {
  HalfVec bf;
  V::Cast<Bf, float, kDown>(bf, x, mask);
  V::Cast<float, Bf, kUp>(x, bf, mask);
}

__simd_callee__ inline void Inverse(Vec& inv,
                                    Vec& squares,
                                    float eps,
                                    V::MaskReg& mask) {
  V::MaskReg first = V::CreateMask<float, V::MaskPattern::VL1>();
  Vec sum, one;
  V::Reduce<V::ReduceType::SUM, float, float, V::MaskMergeMode::ZEROING>(
      sum, squares, mask);
  V::Muls(sum, sum, 1.0f / kWidth, first);
  V::Adds(sum, sum, eps, first);
  V::Sqrt(sum, sum, first);
  V::Duplicate<float, float>(one, 1.0f);
  V::Div(sum, one, sum, first);
  V::Duplicate<float, V::HighLowPart::LOWEST, V::MaskMergeMode::ZEROING>(
      inv, sum, mask);
}

// Row layout: y/ffn, residual, gate, scale, shift, h. The last pass can
// overwrite y because both passes that consume it have already completed.
__simd_vf__ inline void NormRow(__ubuf__ Bf* row,
                                __ubuf__ Bf* weights,
                                float eps) {
  V::MaskReg mask = V::CreateMask<float, V::MaskPattern::ALL>();
  Vec squares, inv, x, param, tmp;
  V::Duplicate<float, float>(squares, 0.0f);
  for (uint16_t j = 0; j < kWidth / kLanes; ++j) {
    ReadVec(x, row + j * kLanes, mask);
    V::Mul(tmp, x, x, mask);
    V::Add(squares, squares, tmp, mask);
  }
  Inverse(inv, squares, eps, mask);
  V::Duplicate<float, float>(squares, 0.0f);
  for (uint16_t j = 0; j < kWidth / kLanes; ++j) {
    uint32_t c = j * kLanes;
    ReadVec(x, row + c, mask);
    V::Mul(x, x, inv, mask);
    ReadVec(param, weights + c, mask);
    V::Mul(x, x, param, mask);
    RoundBf(x, mask);
    ReadVec(param, row + 2 * kWidth + c, mask);
    V::Mul(x, x, param, mask);
    RoundBf(x, mask);
    ReadVec(param, row + kWidth + c, mask);
    V::Add(x, x, param, mask);
    HalfVec h;
    V::Cast<Bf, float, kDown>(h, x, mask);
    V::DataCopy<Bf, V::StoreDist::DIST_PACK_B32>(row + 5 * kWidth + c, h, mask);
    // The next RMSNorm uses the rounded residual, not its FP32 accumulator.
    V::Cast<float, Bf, kUp>(x, h, mask);
    V::Mul(tmp, x, x, mask);
    V::Add(squares, squares, tmp, mask);
  }
  Inverse(inv, squares, eps, mask);
  V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
  for (uint16_t j = 0; j < kWidth / kLanes; ++j) {
    uint32_t c = j * kLanes;
    ReadVec(x, row + 5 * kWidth + c, mask);
    V::Mul(x, x, inv, mask);
    ReadVec(param, weights + kWidth + c, mask);
    V::Mul(x, x, param, mask);
    RoundBf(x, mask);
    ReadVec(param, row + 3 * kWidth + c, mask);
    V::Adds(param, param, 1.0f, mask);
    RoundBf(param, mask);
    V::Mul(x, x, param, mask);
    RoundBf(x, mask);
    ReadVec(param, row + 4 * kWidth + c, mask);
    V::Add(x, x, param, mask);
    HalfVec result;
    V::Cast<Bf, float, kDown>(result, x, mask);
    V::DataCopy<Bf, V::StoreDist::DIST_PACK_B32>(row + c, result, mask);
  }
}

__simd_vf__ inline void GateBlock(__ubuf__ Bf* data,
                                  __ubuf__ Bf* gate,
                                  uint16_t rows,
                                  uint32_t headBase) {
  V::MaskReg mask = V::CreateMask<float, V::MaskPattern::ALL>();
  for (uint16_t r = 0; r < rows; ++r) {
    for (uint16_t h = 0; h < kHeads; ++h) {
      HalfVec g;
      Vec factor;
      V::DataCopy<Bf, V::LoadDist::DIST_BRC_B16>(
          g, gate + r * kAllHeads + headBase + h);
      V::Cast<float, Bf, kUp>(factor, g, mask);
      for (uint16_t j = 0; j < kHead / kLanes; ++j) {
        uint32_t c = r * kShard + h * kHead + j * kLanes;
        Vec x;
        HalfVec result;
        ReadVec(x, data + c, mask);
        V::Mul(x, x, factor, mask);
        V::Cast<Bf, float, kDown>(result, x, mask);
        V::DataCopy<Bf, V::StoreDist::DIST_PACK_B32>(data + c, result, mask);
      }
    }
  }
}
// A single 128-element head for arbitrary shard sizes.
__simd_vf__ inline void GateHead(__ubuf__ Bf* data, __ubuf__ Bf* scale) {
  V::MaskReg mask = V::CreateMask<float, V::MaskPattern::ALL>();
  HalfVec g;
  Vec factor;
  V::DataCopy<Bf, V::LoadDist::DIST_BRC_B16>(g, scale);
  V::Cast<float, Bf, kUp>(factor, g, mask);
  for (uint16_t j = 0; j < kHead / kLanes; ++j) {
    Vec x;
    HalfVec result;
    ReadVec(x, data + j * kLanes, mask);
    V::Mul(x, x, factor, mask);
    V::Cast<Bf, float, kDown>(result, x, mask);
    V::DataCopy<Bf, V::StoreDist::DIST_PACK_B32>(data + j * kLanes, result, mask);
  }
}

// Interleave the 16 rows in UB. Skip a 32-byte block between column
// groups to spread stores over banks, then drop it during the GM copy.
__simd_vf__ inline void GateToNZ(__ubuf__ Bf* src, __ubuf__ Bf* dst) {
  V::MaskReg all = V::CreateMask<Bf, V::MaskPattern::ALL>();
  for (uint16_t h = 0; h < kHeads; ++h) {
    auto* out = dst + h * kHead * 17;
    for (uint16_t r = 0; r < 16; ++r) {
      HalfVec x;
      V::DataCopy<Bf>(x, src + r * kShard + h * kHead);
      V::DataCopy<Bf, V::DataCopyMode::DATA_BLOCK_COPY,
                  V::PostLiteral::POST_MODE_UPDATE>(out, x, 17, 1, all);
    }
  }
}
}  // namespace XLLM
#endif
