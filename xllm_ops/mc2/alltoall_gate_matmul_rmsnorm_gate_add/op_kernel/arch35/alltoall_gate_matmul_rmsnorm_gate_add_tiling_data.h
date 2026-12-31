// Copyright (c) 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

struct AlltoallGateMatmulRmsnormGateAddTilingDataA5 {
  // HCCL consumes this prefix directly. Keep the two records contiguous.
  Mc2InitTiling init;
  Mc2CcTiling comm;
  uint64_t commBytes;
  uint32_t rows;
  uint32_t ranks;
  uint32_t shard;
  uint32_t width;
  uint32_t tableRows;
  uint32_t tasks;
  uint32_t bodyRows;
  uint32_t edgeRows;
  float epsilon;
};

namespace XLLM {
constexpr uint32_t kMaxTasks = 63;
constexpr uint32_t kPackedRows = 2048;
constexpr uint32_t kWidth = 6144;
constexpr uint32_t kShard = 768;
constexpr uint32_t kHead = 128;
}  // namespace XLLM
