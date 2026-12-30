/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Device schedule and byte offsets generated for this stage.
#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(MegaMoeEcPublishTilingData)
TILING_DATA_FIELD_DEF(uint64_t, sync);
TILING_DATA_FIELD_DEF(uint32_t, rows);
TILING_DATA_FIELD_DEF(uint32_t, workers);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MegaMoeEcPublish, MegaMoeEcPublishTilingData)
}  // namespace optiling
