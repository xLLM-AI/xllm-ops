// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace xvae_a5 {
constexpr int32_t kHeight = 272;
constexpr int32_t kWidth = 240;
constexpr int32_t kHeadDepth = 62;

// The first valid convolution consumes a two-pixel halo. Its output
// still has one pixel of context for the second convolution.
constexpr bool tail_tile(int64_t c, int64_t h, int64_t w, int64_t border) {
  const int32_t scale = c == 160 ? 1 : 2;
  return (c == 160 || c == 320) && h == kHeight / scale + 2 * border &&
         w == kWidth / scale + 2 * border;
}

constexpr bool supports_conv(int64_t c,
                             int64_t t,
                             int64_t h,
                             int64_t w,
                             bool head) {
  if (head) {
    return t == kHeadDepth &&
           ((c == 640 && h == 70 && w == 62) ||
            (c == 1280 && ((h == 19 && w == 17) || (h == 36 && w == 32))));
  }
  return (t == 10 || t == 3) &&
         (tail_tile(c, h, w, 2) || tail_tile(c, h, w, 1));
}
}  // namespace xvae_a5
