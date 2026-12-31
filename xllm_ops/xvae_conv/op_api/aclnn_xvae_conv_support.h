// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Check the dispatch contract before packing weights or issuing an ACLNN call.
__attribute__((visibility("default"))) bool aclnnXvaeConvSupportsDense(
    int64_t channels,
    int64_t depth,
    int64_t height,
    int64_t width,
    bool head);

#ifdef __cplusplus
}
#endif
