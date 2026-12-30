/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

#include "reg_flow.h"

namespace {
namespace ec950 {
// Each 64-lane pass leaves the full FP32 score for normalization and the
// masked score for the unchanged 48-way denominator reduction.
CATLASS_DEVICE void sigmoidMasked(AscendC::LocalTensor<bfloat16_t> raw,
                                  AscendC::LocalTensor<float> selected,
                                  AscendC::LocalTensor<float> scores,
                                  AscendC::LocalTensor<float> masked,
                                  uint32_t n) {
  using namespace AscendC;
  constexpr uint32_t lanes = 256U / sizeof(float);
  const uint16_t loops = (n + lanes - 1) / lanes;
  auto src = reinterpret_cast<__ubuf__ bfloat16_t*>(raw.GetPhyAddr());
  auto sel = reinterpret_cast<__ubuf__ float*>(selected.GetPhyAddr());
  auto dst = reinterpret_cast<__ubuf__ float*>(scores.GetPhyAddr());
  auto prod = reinterpret_cast<__ubuf__ float*>(masked.GetPhyAddr());
  uint32_t remaining = n;
  __VEC_SCOPE__ {
    Reg::RegTensor<bfloat16_t> x;
    Reg::RegTensor<float> a, b;
    Reg::MaskReg mask;
    for (uint16_t i = 0; i < loops; ++i) {
      mask = Reg::UpdateMask<float>(remaining);
      const uint32_t offset = i * lanes;
      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(
          x, src + offset);
      Reg::LoadAlign(b, sel + offset);
      Reg::Cast<float, bfloat16_t, kFlowWiden>(a, x, mask);
      sigmoidFp32(a, mask);
      Reg::StoreAlign(dst + offset, a, mask);
      Reg::Mul(b, a, b, mask);
      Reg::StoreAlign(prod + offset, b, mask);
    }
  }
}

CATLASS_DEVICE void normalizeFactors(AscendC::LocalTensor<float> hits,
                                     AscendC::LocalTensor<float> denom,
                                     AscendC::LocalTensor<float> root,
                                     AscendC::LocalTensor<float> safe,
                                     uint32_t real) {
  using namespace AscendC;
  auto counts = reinterpret_cast<__ubuf__ float*>(hits.GetPhyAddr());
  auto sums = reinterpret_cast<__ubuf__ float*>(denom.GetPhyAddr());
  auto numer = reinterpret_cast<__ubuf__ float*>(root.GetPhyAddr());
  auto divis = reinterpret_cast<__ubuf__ float*>(safe.GetPhyAddr());
  __VEC_SCOPE__ {
    Reg::RegTensor<float> a, b;
    Reg::MaskReg mask = Reg::UpdateMask<float>(real);
    Reg::LoadAlign(a, counts);
    Reg::LoadAlign(b, sums);
    Reg::Sqrt(a, a, mask);
    Reg::Maxs(b, b, 1.0e-9f, mask);
    Reg::StoreAlign(numer, a, mask);
    Reg::StoreAlign(divis, b, mask);
  }
}

// One expert row per vector. The input has 16 guard elements for the last
// physical load. Only the 48 active lanes reach the destination.
CATLASS_DEVICE void normalizeRows(AscendC::LocalTensor<float> scores,
                                  AscendC::LocalTensor<float> root,
                                  AscendC::LocalTensor<float> safe,
                                  AscendC::LocalTensor<float> weights,
                                  uint32_t real) {
  using namespace AscendC;
  constexpr uint32_t experts = ec_dims::kExperts;
  const uint16_t loops = real;
  auto src = reinterpret_cast<__ubuf__ float*>(scores.GetPhyAddr());
  auto numer = reinterpret_cast<__ubuf__ float*>(root.GetPhyAddr());
  auto divis = reinterpret_cast<__ubuf__ float*>(safe.GetPhyAddr());
  auto dst = reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr());
  uint32_t n = experts;
  __VEC_SCOPE__ {
    Reg::RegTensor<bfloat16_t> x;
    Reg::RegTensor<float> a, b, c;
    Reg::MaskReg mask = Reg::UpdateMask<float>(n);
    for (uint16_t r = 0; r < loops; ++r) {
      const uint32_t offset = r * experts;
      Reg::LoadAlign(a, src + offset);
      Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(b, divis + r);
      Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(c, numer + r);
      Reg::Div(a, a, b, mask);
      Reg::Mul(a, a, c, mask);
      Reg::Cast<bfloat16_t, float, kFlowNarrow>(x, a, mask);
      Reg::Cast<float, bfloat16_t, kFlowWiden>(a, x, mask);
      Reg::StoreAlign(dst + offset, a, mask);
    }
  }
}

CATLASS_DEVICE void gateSigmoid(AscendC::LocalTensor<bfloat16_t> logits,
                                AscendC::LocalTensor<float> prob,
                                uint32_t n) {
  using namespace AscendC;
  auto src = reinterpret_cast<__ubuf__ bfloat16_t*>(logits.GetPhyAddr());
  auto dst = reinterpret_cast<__ubuf__ float*>(prob.GetPhyAddr());
  __VEC_SCOPE__ {
    Reg::RegTensor<bfloat16_t> x;
    Reg::RegTensor<float> a;
    Reg::MaskReg mask = Reg::UpdateMask<float>(n);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(x, src);
    Reg::Cast<float, bfloat16_t, kFlowWiden>(a, x, mask);
    sigmoidFp32(a, mask);
    Reg::Cast<bfloat16_t, float, kFlowNarrow>(x, a, mask);
    Reg::Cast<float, bfloat16_t, kFlowWiden>(a, x, mask);
    Reg::StoreAlign(dst, a, mask);
  }
}
}  // namespace ec950
}  // namespace
