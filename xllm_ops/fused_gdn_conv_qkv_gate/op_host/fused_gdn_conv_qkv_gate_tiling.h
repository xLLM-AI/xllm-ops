/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

/*!
 * \file fused_gdn_conv_qkv_gate_tiling.h
 * \brief Tiling compile info and shared tiling data for FusedGdnConvQkvGate.
 */
#ifndef FUSED_GDN_CONV_QKV_GATE_TILING_H_
#define FUSED_GDN_CONV_QKV_GATE_TILING_H_

#include <cstdint>

#include "../op_kernel/fused_gdn_conv_qkv_gate_tiling_data.h"

namespace optiling {

constexpr int64_t TILE_COLS = 256;
constexpr int64_t ROWS_PER_BLOCK = 32;
constexpr int64_t GATE_ROWS = 64;
constexpr int64_t GATE_TILE_COLS = 32;

constexpr uint32_t DTYPE_KEY_FP16 = 1;
constexpr uint32_t DTYPE_KEY_FP32 = 2;
constexpr uint32_t DTYPE_KEY_BF16 = 3;

struct FusedGdnConvQkvGateCompileInfo {
    int64_t totalCoreNum = 0;
    uint64_t totalUbSize = 0;
};

} // namespace optiling

#endif // FUSED_GDN_CONV_QKV_GATE_TILING_H_
