/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 在 CATLASS 管理的流水上初始化连续下标，不依赖额外的 TPipe。
#pragma once

#include "mega_moe_ec_common.h"

namespace {
// All callers use at least one full block. Seed eight lanes and double
// the initialized prefix with each vector operation (48 is not a power of 2).
CATLASS_DEVICE void RouteIndices(AscendC::LocalTensor<int32_t> dst,
                                 int32_t first,
                                 uint32_t count) {
  using namespace AscendC;
  constexpr uint32_t lanes = 32 / sizeof(int32_t);
  for (uint32_t i = 0; i < lanes; ++i) dst.SetValue(i, first + int32_t(i));
  SetFlag<HardEvent::S_V>(0);
  WaitFlag<HardEvent::S_V>(0);
  for (uint32_t n = lanes; n < count; n *= 2) {
    Adds(dst[n], dst, int32_t(n), count - n < n ? count - n : n);
    PipeBarrier<PIPE_V>();
  }
}
}  // namespace
