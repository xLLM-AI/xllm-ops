// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(XvaeConvNdTilingData)
TILING_DATA_FIELD_DEF_ARR(uint32_t, 132, descriptor);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(XvaeConvNd, XvaeConvNdTilingData)
}  // namespace optiling
