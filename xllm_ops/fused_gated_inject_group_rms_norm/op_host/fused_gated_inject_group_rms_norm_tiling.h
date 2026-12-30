/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#ifndef XLLM_OPS_FUSED_GATED_INJECT_GROUP_RMS_NORM_TILING_H_
#define XLLM_OPS_FUSED_GATED_INJECT_GROUP_RMS_NORM_TILING_H_

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {

constexpr uint64_t TILING_KEY_SINGLE_PASS_DB = 1;
constexpr uint64_t TILING_KEY_SINGLE_PASS_SB = 2;
constexpr uint64_t TILING_KEY_SPLIT_D = 3;

constexpr uint32_t WEIGHT_MODE_STREAM = 0;
constexpr uint32_t WEIGHT_MODE_PINNED_RAW = 1;
constexpr uint32_t WEIGHT_MODE_PINNED_FP32 = 2;

BEGIN_TILING_DATA_DEF(FusedGatedInjectGroupRmsNormTilingData)
TILING_DATA_FIELD_DEF(int64_t, numTokens);
TILING_DATA_FIELD_DEF(int64_t, numStreams);
TILING_DATA_FIELD_DEF(int64_t, groupSize);
TILING_DATA_FIELD_DEF(int64_t, alignedGroupSize);
TILING_DATA_FIELD_DEF(int64_t, totalGroups);
TILING_DATA_FIELD_DEF(int64_t, baseGroupsPerCore);
TILING_DATA_FIELD_DEF(int64_t, extraGroups);
TILING_DATA_FIELD_DEF(int64_t, ubCols);
TILING_DATA_FIELD_DEF(uint32_t, usedCores);
TILING_DATA_FIELD_DEF(uint32_t, weightMode);
TILING_DATA_FIELD_DEF(uint32_t, addGammaOffset);
TILING_DATA_FIELD_DEF(uint32_t, alignedRow);
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(float, invGroupSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedGatedInjectGroupRmsNorm,
                           FusedGatedInjectGroupRmsNormTilingData)

}  // namespace optiling

#endif  // XLLM_OPS_FUSED_GATED_INJECT_GROUP_RMS_NORM_TILING_H_
