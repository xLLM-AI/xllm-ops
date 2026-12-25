/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Device schedule and byte offsets generated for this stage.
#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(MegaMoeEcOverlapTilingData)
TILING_DATA_FIELD_DEF(uint64_t, sync);
TILING_DATA_FIELD_DEF(uint64_t, scratch);
TILING_DATA_FIELD_DEF(uint64_t, ids);
TILING_DATA_FIELD_DEF(uint64_t, counts);
TILING_DATA_FIELD_DEF(uint64_t, packed);
TILING_DATA_FIELD_DEF(uint64_t, up);
TILING_DATA_FIELD_DEF(uint64_t, act);
TILING_DATA_FIELD_DEF(uint64_t, sharedUp);
TILING_DATA_FIELD_DEF(uint64_t, sharedAct);
TILING_DATA_FIELD_DEF(uint64_t, peers);
TILING_DATA_FIELD_DEF(uint64_t, shared);
TILING_DATA_FIELD_DEF(uint64_t, logits);
TILING_DATA_FIELD_DEF(int32_t, team);
TILING_DATA_FIELD_DEF(float, scale);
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
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MegaMoeEcOverlap, MegaMoeEcOverlapTilingData)
}  // namespace optiling
