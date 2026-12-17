/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 定义专家核所需的窗口偏移、分块行数、路由容量、同步和缩放参数。

#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MegaMoeEcExpertsTilingData)
TILING_DATA_FIELD_DEF(uint64_t, sync);
TILING_DATA_FIELD_DEF(uint64_t, input_offset);
TILING_DATA_FIELD_DEF(uint64_t, packed_offset);
TILING_DATA_FIELD_DEF(uint64_t, act_offset);
TILING_DATA_FIELD_DEF(uint64_t, shared_offset);
TILING_DATA_FIELD_DEF(uint64_t, gate_offset);
TILING_DATA_FIELD_DEF(uint64_t, weight_offset);
TILING_DATA_FIELD_DEF(uint64_t, up_offset);
TILING_DATA_FIELD_DEF(uint32_t, ep_size);
TILING_DATA_FIELD_DEF(uint32_t, local_rows);
TILING_DATA_FIELD_DEF(uint32_t, workers);
TILING_DATA_FIELD_DEF(uint32_t, width);
TILING_DATA_FIELD_DEF(uint32_t, rows);
TILING_DATA_FIELD_DEF(uint32_t, shared_rows);
TILING_DATA_FIELD_DEF(uint32_t, head);
TILING_DATA_FIELD_DEF(uint32_t, overlap);
TILING_DATA_FIELD_DEF(uint32_t, valid_tokens);
TILING_DATA_FIELD_DEF(uint32_t, capacity);
TILING_DATA_FIELD_DEF(uint32_t, first_capacity);
TILING_DATA_FIELD_DEF(float, routed_scale);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MegaMoeEcExperts, MegaMoeEcExpertsTilingData)
}  // namespace optiling
