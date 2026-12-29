// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "aclnn_xvae_conv_support.h"

#include "../op_host/xvae_conv_shape.h"

bool aclnnXvaeConvSupportsDense(int64_t channels,
                                int64_t depth,
                                int64_t height,
                                int64_t width,
                                bool head) {
  return xvae_a5::supports_conv(channels, depth, height, width, head);
}
