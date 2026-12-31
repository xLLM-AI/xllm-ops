/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(QkvProjectionRmsnormRopeGateTilingData)
    TILING_DATA_FIELD_DEF(int32_t, rows);
    TILING_DATA_FIELD_DEF(int32_t, kShift);
    TILING_DATA_FIELD_DEF(int32_t, qHeads);
    TILING_DATA_FIELD_DEF(int32_t, kvHeads);
    TILING_DATA_FIELD_DEF(int32_t, columns);
    TILING_DATA_FIELD_DEF(int32_t, weightNz);
    END_TILING_DATA_DEF;
    REGISTER_TILING_DATA_CLASS(QkvProjectionRmsnormRopeGate,
                               QkvProjectionRmsnormRopeGateTilingData)
}  // namespace optiling
