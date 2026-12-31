// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(XvaeRmsNormSiluTilingData)
TILING_DATA_FIELD_DEF(uint32_t, channels);
TILING_DATA_FIELD_DEF(uint32_t, positions);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(XvaeRmsNormSilu, XvaeRmsNormSiluTilingData)
}  // namespace optiling
