/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

#include "mega_moe_ec_common.h"

namespace {
namespace ec950 {
constexpr AscendC::Reg::CastTrait kFlowWiden = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
constexpr AscendC::Reg::CastTrait kFlowNarrow = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

// Keep the result in FP32. Only the shared gate rounds it to BF16.
__simd_callee__ inline void sigmoidFp32(AscendC::Reg::RegTensor<float>& x,
                                       AscendC::Reg::MaskReg& mask) {
  using namespace AscendC;
  Reg::RegTensor<float> one;
  Reg::Neg(x, x, mask);
  Reg::Exp(x, x, mask);
  Reg::Adds(x, x, 1.0f, mask);
  Reg::Duplicate(one, 1.0f, mask);
  Reg::Div(x, one, x, mask);
}

// The caller owns the input and output slots. Valid row fragments contain
// whole vectors, even for the short final projection tile.
template <uint32_t Width>
CATLASS_DEVICE void swigluRow(AscendC::LocalTensor<bfloat16_t> gate,
                              AscendC::LocalTensor<bfloat16_t> up,
                              AscendC::LocalTensor<bfloat16_t> out,
                              uint32_t valid = Width) {
  using namespace AscendC;
  constexpr uint32_t lanes = 256U / sizeof(float);
  static_assert(Width % lanes == 0 && Width / lanes <= 65535U);
  if (!valid) return;
  const uint16_t loops = valid / lanes;
  auto g = reinterpret_cast<__ubuf__ bfloat16_t*>(gate.GetPhyAddr());
  auto u = reinterpret_cast<__ubuf__ bfloat16_t*>(up.GetPhyAddr());
  auto dst = reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr());
  uint32_t remaining = valid;
  __VEC_SCOPE__ {
    Reg::RegTensor<bfloat16_t> x, y;
    Reg::RegTensor<float> a, b, d;
    Reg::MaskReg mask;
    for (uint16_t i = 0; i < loops; ++i) {
      mask = Reg::UpdateMask<float>(remaining);
      const uint32_t offset = i * lanes;
      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(
          x, g + offset);
      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(
          y, u + offset);
      Reg::Cast<float, bfloat16_t, kFlowWiden>(a, x, mask);
      Reg::Cast<float, bfloat16_t, kFlowWiden>(b, y, mask);
      Reg::Neg(d, a, mask);
      Reg::Exp(d, d, mask);
      Reg::Adds(d, d, 1.0f, mask);
      Reg::Div(a, a, d, mask);
      Reg::Mul(a, a, b, mask);
      Reg::Cast<bfloat16_t, float, kFlowNarrow>(x, a, mask);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(
          dst + offset, x, mask);
    }
  }
}

// Keep FP32 sums until the last expert. The first product is not added to
// zero and the final product does not go through a separate BF16 buffer.
template <bool First, bool Last>
CATLASS_DEVICE void addExpert(AscendC::LocalTensor<bfloat16_t> row,
                              AscendC::LocalTensor<float> previous,
                              AscendC::LocalTensor<float> current,
                              AscendC::LocalTensor<bfloat16_t> out,
                              float weight) {
  using namespace AscendC;
  constexpr uint32_t lanes = 256U / sizeof(float);
  static_assert(modelDim % lanes == 0);
  constexpr uint16_t loops = modelDim / lanes;
  auto src = reinterpret_cast<__ubuf__ bfloat16_t*>(row.GetPhyAddr());
  auto prev = reinterpret_cast<__ubuf__ float*>(previous.GetPhyAddr());
  auto next = reinterpret_cast<__ubuf__ float*>(current.GetPhyAddr());
  auto dst = reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr());
  uint32_t remaining = modelDim;
  __VEC_SCOPE__ {
    Reg::RegTensor<bfloat16_t> x;
    Reg::RegTensor<float> a, b;
    Reg::MaskReg mask;
    for (uint16_t i = 0; i < loops; ++i) {
      mask = Reg::UpdateMask<float>(remaining);
      const uint32_t offset = i * lanes;
      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(
          x, src + offset);
      Reg::Cast<float, bfloat16_t, kFlowWiden>(a, x, mask);
      Reg::Muls(a, a, weight, mask);
      if constexpr (!First) {
        Reg::LoadAlign(b, prev + offset);
        Reg::Add(a, b, a, mask);
      }
      if constexpr (Last) {
        Reg::Cast<bfloat16_t, float, kFlowNarrow>(x, a, mask);
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(
            dst + offset, x, mask);
      } else {
        Reg::StoreAlign(next + offset, a, mask);
      }
    }
  }
}
}  // namespace ec950
}  // namespace
