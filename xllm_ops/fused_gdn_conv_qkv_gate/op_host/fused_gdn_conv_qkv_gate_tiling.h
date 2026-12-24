/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#ifndef XLLM_OPS_FUSED_GDN_CONV_QKV_GATE_TILING_H_
#define XLLM_OPS_FUSED_GDN_CONV_QKV_GATE_TILING_H_

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedGdnConvQkvGateTilingData)
TILING_DATA_FIELD_DEF(int64_t, numTokens);
TILING_DATA_FIELD_DEF(int64_t, convDim);
TILING_DATA_FIELD_DEF(int64_t, keyDim);
TILING_DATA_FIELD_DEF(int64_t, valueDim);
TILING_DATA_FIELD_DEF(int64_t, kernelSize);
TILING_DATA_FIELD_DEF(int64_t, numCacheSlots);
TILING_DATA_FIELD_DEF(int64_t, cacheHist);
TILING_DATA_FIELD_DEF(int64_t, cacheStride);
TILING_DATA_FIELD_DEF(int64_t, cacheColOffset);
TILING_DATA_FIELD_DEF(int64_t, numSeqs);
TILING_DATA_FIELD_DEF(int64_t, numValueHeads);
TILING_DATA_FIELD_DEF(int64_t, colTile);
TILING_DATA_FIELD_DEF(int64_t, qColTiles);
TILING_DATA_FIELD_DEF(int64_t, kColTiles);
TILING_DATA_FIELD_DEF(int64_t, vColTiles);
TILING_DATA_FIELD_DEF(int64_t, totalColTiles);
TILING_DATA_FIELD_DEF(int64_t, rowSplits);
TILING_DATA_FIELD_DEF(int64_t, totalTasks);
TILING_DATA_FIELD_DEF(int64_t, baseTasksPerCore);
TILING_DATA_FIELD_DEF(int64_t, extraTasks);
TILING_DATA_FIELD_DEF(int64_t, ringCap);
TILING_DATA_FIELD_DEF(uint32_t, usedCores);
TILING_DATA_FIELD_DEF(uint32_t, computeGate);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedGdnConvQkvGate, FusedGdnConvQkvGateTilingData)

}  // namespace optiling

#endif  // XLLM_OPS_FUSED_GDN_CONV_QKV_GATE_TILING_H_
