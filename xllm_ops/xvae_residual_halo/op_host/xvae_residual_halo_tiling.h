// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(XvaeResidualHaloTilingData)
TILING_DATA_FIELD_DEF(uint32_t, c);
TILING_DATA_FIELD_DEF(uint32_t, t);
TILING_DATA_FIELD_DEF(uint32_t, h);
TILING_DATA_FIELD_DEF(uint32_t, w);
TILING_DATA_FIELD_DEF(uint32_t, r);
TILING_DATA_FIELD_DEF(uint32_t, hasPrevious);
TILING_DATA_FIELD_DEF(uint32_t, hasHistory);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(XvaeResidualHalo, XvaeResidualHaloTilingData)
}  // namespace optiling
