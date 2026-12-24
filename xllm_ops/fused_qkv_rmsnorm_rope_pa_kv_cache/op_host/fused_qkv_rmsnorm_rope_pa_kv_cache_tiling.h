/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(FusedQkvRmsnormRopePaKvCacheTilingData)
    TILING_DATA_FIELD_DEF(int32_t, rows);
    TILING_DATA_FIELD_DEF(int32_t, hiddenSize);
    TILING_DATA_FIELD_DEF(int32_t, qHeads);
    TILING_DATA_FIELD_DEF(int32_t, kvHeads);
    TILING_DATA_FIELD_DEF(int32_t, ropeDim);
    TILING_DATA_FIELD_DEF(int32_t, hasBias);
    TILING_DATA_FIELD_DEF(int32_t, columns);
    TILING_DATA_FIELD_DEF(int32_t, hasCache);
    TILING_DATA_FIELD_DEF(int32_t, slotDtype);
    TILING_DATA_FIELD_DEF(int64_t, totalSlots);
    TILING_DATA_FIELD_DEF(int32_t, cacheRowElements);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(FusedQkvRmsnormRopePaKvCache, FusedQkvRmsnormRopePaKvCacheTilingData)
}  // namespace optiling