/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MegaMoeEcRouterTilingData)
TILING_DATA_FIELD_DEF(uint32_t, workers);
TILING_DATA_FIELD_DEF(uint32_t, rows);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MegaMoeEcRouter, MegaMoeEcRouterTilingData)
}  // namespace optiling
