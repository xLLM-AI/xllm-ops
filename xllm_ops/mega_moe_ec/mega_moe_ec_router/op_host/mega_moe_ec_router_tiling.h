/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 定义路由投影核接收的本卡 token 行数和参与拷贝的矢量核数量。

#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MegaMoeEcRouterTilingData)
TILING_DATA_FIELD_DEF(uint32_t, workers);
TILING_DATA_FIELD_DEF(uint32_t, rows);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MegaMoeEcRouter, MegaMoeEcRouterTilingData)
}  // namespace optiling
