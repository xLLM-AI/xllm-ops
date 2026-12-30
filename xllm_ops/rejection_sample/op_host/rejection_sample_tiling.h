/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RejectionSampleTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batch);
TILING_DATA_FIELD_DEF(uint32_t, width);
TILING_DATA_FIELD_DEF(uint32_t, vocab);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(RejectionSample, RejectionSampleTilingData)
}  // namespace optiling
