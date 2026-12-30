/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#ifndef FUSED_MATMUL_ADD_RMS_NORM_BIAS_TILING_H
#define FUSED_MATMUL_ADD_RMS_NORM_BIAS_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(FusedMatmulAddRmsNormBiasTilingData)
TILING_DATA_FIELD_DEF(int32_t, rows);
TILING_DATA_FIELD_DEF(int32_t, hiddenSize);
TILING_DATA_FIELD_DEF(int32_t, columns);
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(int32_t, hasBeta);
TILING_DATA_FIELD_DEF(int32_t, tileN);
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(FusedMatmulAddRmsNormBias,
                           FusedMatmulAddRmsNormBiasTilingData)
}  // namespace optiling

#endif  // FUSED_MATMUL_ADD_RMS_NORM_BIAS_TILING_H
