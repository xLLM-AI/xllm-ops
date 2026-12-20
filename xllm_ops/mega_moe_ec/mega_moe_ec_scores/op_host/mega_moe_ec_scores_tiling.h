/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 定义分数汇聚核的同步地址、矢量核数、每卡分数行数和 EP 规模。

#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MegaMoeEcScoresTilingData)
TILING_DATA_FIELD_DEF(uint64_t, sync);
TILING_DATA_FIELD_DEF(uint32_t, workers);
TILING_DATA_FIELD_DEF(uint32_t, extent);
TILING_DATA_FIELD_DEF(uint32_t, ep_size);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MegaMoeEcScores, MegaMoeEcScoresTilingData)
}  // namespace optiling
