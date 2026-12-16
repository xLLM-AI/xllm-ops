/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(JoyoMoeExpertsTilingData)
TILING_DATA_FIELD_DEF(uint64_t, sync);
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

REGISTER_TILING_DATA_CLASS(JoyoMoeExperts, JoyoMoeExpertsTilingData)
}  // namespace optiling
