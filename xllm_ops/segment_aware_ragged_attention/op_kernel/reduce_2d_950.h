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

#ifndef SEGMENT_ATTENTION_REDUCE_2D_950_H
#define SEGMENT_ATTENTION_REDUCE_2D_950_H

#include "kernel_operator.h"

namespace reduce2d_v2 {
enum class Reduce2DKind : uint8_t { kSum, kMax };

#if defined(__DAV_VEC__) || defined(__DAV_C220_VEC__)
template <Reduce2DKind Kind>
__simd_vf__ inline void ReduceRows950(__ubuf__ float* dst,
                                      __ubuf__ float* src) {
  using namespace AscendC;
  Reg::MaskReg mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  Reg::UnalignReg packed;
  auto* output = dst;
  for (uint16_t row = 0; row < 64; ++row) {
    Reg::RegTensor<float> left, right, combined, reduced;
    Reg::LoadAlign(left, src + row * 128);
    Reg::LoadAlign(right, src + row * 128 + 64);
    if constexpr (Kind == Reduce2DKind::kSum) {
      Reg::Add(combined, left, right, mask);
      Reg::ReduceSum(reduced, combined, mask);
    } else {
      Reg::Max(combined, left, right, mask);
      Reg::ReduceMax(reduced, combined, mask);
    }
    Reg::StoreUnAlign(output, reduced, packed, 1);
  }
  Reg::StoreUnAlignPost(output, packed, 0);
}
#endif

#pragma begin_pipe(V)
template <Reduce2DKind Kind>
__aicore__ inline void Reduce2D(const AscendC::LocalTensor<float>& dst,
                                const AscendC::LocalTensor<float>& src) {
#if defined(__DAV_VEC__) || defined(__DAV_C220_VEC__)
  ReduceRows950<Kind>((__ubuf__ float*)dst.GetPhyAddr(),
                     (__ubuf__ float*)src.GetPhyAddr());
  // Subsequent vector calls expect a full mask.
  AscendC::SetVectorMask<uint8_t>(~uint64_t{0}, ~uint64_t{0});
#endif
}
#pragma end_pipe
}  // namespace reduce2d_v2

#endif
