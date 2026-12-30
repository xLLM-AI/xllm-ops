/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

#include "reg_flow.h"

namespace {
namespace ec950 {
// The caller has already neutralized padding in both columns. Keep the
// unrounded FP32 sigmoid and sample offset subtraction together before sort.
CATLASS_DEVICE void sortKeys(AscendC::LocalTensor<bfloat16_t> raw,
                             AscendC::LocalTensor<float> bands,
                             AscendC::LocalTensor<float> values,
                             uint32_t tile) {
  using namespace AscendC;
  constexpr uint32_t lanes = 256U / sizeof(float);
  const uint16_t loops = tile / lanes;
  auto src = reinterpret_cast<__ubuf__ bfloat16_t*>(raw.GetPhyAddr());
  auto offset = reinterpret_cast<__ubuf__ float*>(bands.GetPhyAddr());
  auto dst = reinterpret_cast<__ubuf__ float*>(values.GetPhyAddr());
  uint32_t remaining = tile;
  __VEC_SCOPE__ {
    Reg::RegTensor<bfloat16_t> x;
    Reg::RegTensor<float> a, b;
    Reg::MaskReg mask;
    for (uint16_t i = 0; i < loops; ++i) {
      mask = Reg::UpdateMask<float>(remaining);
      const uint32_t j = i * lanes;
      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(x, src + j);
      Reg::LoadAlign(b, offset + j);
      Reg::Cast<float, bfloat16_t, kFlowWiden>(a, x, mask);
      sigmoidFp32(a, mask);
      Reg::Sub(a, a, b, mask);
      Reg::StoreAlign(dst + j, a, mask);
    }
  }
}
}  // namespace ec950
}  // namespace
