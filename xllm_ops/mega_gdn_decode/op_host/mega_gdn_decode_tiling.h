/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MegaGdnDecodeTilingData)
TILING_DATA_FIELD_DEF(int64_t, batch_size);
TILING_DATA_FIELD_DEF(int64_t, num_k_heads);
TILING_DATA_FIELD_DEF(int64_t, num_v_heads);
TILING_DATA_FIELD_DEF(int64_t, state_index_width);
TILING_DATA_FIELD_DEF(int64_t, packed_projection);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MegaGdnDecode, MegaGdnDecodeTilingData)
}  // namespace optiling
