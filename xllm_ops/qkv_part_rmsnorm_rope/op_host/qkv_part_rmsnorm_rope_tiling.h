/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(QkvPartRmsnormRopeTilingData)
TILING_DATA_FIELD_DEF(int32_t, rows);
TILING_DATA_FIELD_DEF(int32_t, nCols);
TILING_DATA_FIELD_DEF(int32_t, heads);
TILING_DATA_FIELD_DEF(int32_t, part);
TILING_DATA_FIELD_DEF(int32_t, kShift);
TILING_DATA_FIELD_DEF(int32_t, hidden);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(QkvPartRmsnormRope, QkvPartRmsnormRopeTilingData)
}  // namespace optiling
