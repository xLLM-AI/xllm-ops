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
 * \file fused_gdn_conv_qkv_gate_tiling_data.h
 * \brief Plain tiling data struct shared by host tiling and device kernel.
 */
#ifndef FUSED_GDN_CONV_QKV_GATE_TILING_DATA_H_
#define FUSED_GDN_CONV_QKV_GATE_TILING_DATA_H_

#include <cstdint>

struct FusedGdnConvQkvGateTilingData {
    int64_t numTokens = 0;      // T
    int64_t numSeqs = 0;        // B
    int64_t keyDim = 0;
    int64_t valueDim = 0;
    int64_t convDim = 0;        // C = 2 * keyDim + valueDim
    int64_t kernelSize = 0;     // K in [1, 8]
    int64_t cacheHist = 0;      // H >= K - 1
    int64_t cacheStride = 0;    // stride >= cacheColOffset + convDim
    int64_t numCacheSlots = 0;  // S
    int64_t cacheColOffset = 0; // off
    int64_t numValueHeads = 0;  // Hv
    int64_t tileCols = 0;       // channel tile width Tc (= 256)
    int64_t rowsPerBlock = 0;   // R (= 32)
    int64_t gateRows = 0;       // G (= 64)
    int64_t gateTileCols = 0;   // head tile width (= 32)
    int64_t numColTilesQ = 0;
    int64_t numColTilesK = 0;
    int64_t numColTilesV = 0;
    int64_t numColTiles = 0;
    int64_t blockDim = 0;
    int32_t computeGate = 1;
    int32_t tilingKey = 0;
    int32_t reserved0 = 0;
    int32_t reserved1 = 0;
};

#endif // FUSED_GDN_CONV_QKV_GATE_TILING_DATA_H_
