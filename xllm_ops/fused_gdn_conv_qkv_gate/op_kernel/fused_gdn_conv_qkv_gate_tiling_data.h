/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_gdn_conv_qkv_gate_tiling_data.h
 * \brief Shared tiling data structure for FusedGdnConvQkvGate (host + kernel).
 */
#ifndef FUSED_GDN_CONV_QKV_GATE_TILING_DATA_H_
#define FUSED_GDN_CONV_QKV_GATE_TILING_DATA_H_

#include <cstdint>

// Tiling keys used by FusedGdnConvQkvGate kernel entry.
constexpr uint64_t FUSED_GDN_CONV_QKV_GATE_TILING_KEY_FP16 = 10;
constexpr uint64_t FUSED_GDN_CONV_QKV_GATE_TILING_KEY_FP32 = 20;
constexpr uint64_t FUSED_GDN_CONV_QKV_GATE_TILING_KEY_BF16 = 30;

struct FusedGdnConvQkvGateTilingData {
    int64_t numTokens;
    int64_t numSeqs;
    int64_t keyDim;
    int64_t valueDim;
    int64_t convDim;
    int64_t kernelSize;
    int64_t hist;
    int64_t cacheHist;
    int64_t cacheStride;
    int64_t cacheColOffset;
    int64_t numCacheSlots;
    int64_t numValueHeads;
    int64_t computeGate;
    int64_t channelWidth;
    int64_t tokenBlock;
    int64_t numTilesQ;
    int64_t numTilesK;
    int64_t numTilesV;
    int64_t numChannelTiles;
    int64_t blockDim;
};

#endif // FUSED_GDN_CONV_QKV_GATE_TILING_DATA_H_
