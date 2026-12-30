/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Device schedule and byte offsets generated for this stage.
#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(MegaMoeEcGlobalExpertsTilingData)
TILING_DATA_FIELD_DEF(uint64_t, sync);
TILING_DATA_FIELD_DEF(uint64_t, scratch);
TILING_DATA_FIELD_DEF(uint64_t, ids);
TILING_DATA_FIELD_DEF(uint64_t, counts);
TILING_DATA_FIELD_DEF(uint64_t, packed);
TILING_DATA_FIELD_DEF(uint64_t, up);
TILING_DATA_FIELD_DEF(uint64_t, act);
TILING_DATA_FIELD_DEF(uint64_t, sharedUp);
TILING_DATA_FIELD_DEF(uint32_t, rows);
TILING_DATA_FIELD_DEF(uint32_t, workers);
TILING_DATA_FIELD_DEF(uint32_t, rank);
TILING_DATA_FIELD_DEF(uint32_t, world);
TILING_DATA_FIELD_DEF(uint32_t, ep);
TILING_DATA_FIELD_DEF(uint32_t, tokens);
TILING_DATA_FIELD_DEF(uint32_t, capacity);
TILING_DATA_FIELD_DEF(uint32_t, stride);
TILING_DATA_FIELD_DEF(uint32_t, width);
TILING_DATA_FIELD_DEF(uint32_t, tile);
TILING_DATA_FIELD_DEF(uint32_t, sharedTile);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MegaMoeEcGlobalExperts,
                           MegaMoeEcGlobalExpertsTilingData)
}  // namespace optiling
