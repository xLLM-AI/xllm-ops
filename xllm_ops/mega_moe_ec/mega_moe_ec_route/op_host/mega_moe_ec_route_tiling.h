/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 定义路由核的 SHMEM 同步地址、输入发布位置和每个专家的选择容量。

#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MegaMoeEcRouteTilingData)
TILING_DATA_FIELD_DEF(uint64_t, sync);
TILING_DATA_FIELD_DEF(uint64_t, input_offset);
TILING_DATA_FIELD_DEF(uint32_t, workers);
TILING_DATA_FIELD_DEF(uint32_t, ep_size);
TILING_DATA_FIELD_DEF(uint32_t, rows);
TILING_DATA_FIELD_DEF(uint32_t, slot_stride);
TILING_DATA_FIELD_DEF(uint32_t, valid_tokens);
TILING_DATA_FIELD_DEF(uint32_t, capacity);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MegaMoeEcRoute, MegaMoeEcRouteTilingData)
}  // namespace optiling
