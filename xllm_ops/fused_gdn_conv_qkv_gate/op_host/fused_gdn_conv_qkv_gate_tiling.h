/* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once
#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedGdnConvQkvGateTilingData)
TILING_DATA_FIELD_DEF(uint32_t, numTokens);
TILING_DATA_FIELD_DEF(uint32_t, numSeqs);
TILING_DATA_FIELD_DEF(uint32_t, convDim);
TILING_DATA_FIELD_DEF(uint32_t, keyDim);
TILING_DATA_FIELD_DEF(uint32_t, valueDim);
TILING_DATA_FIELD_DEF(uint32_t, numValueHeads);
TILING_DATA_FIELD_DEF(uint32_t, kernelSize);
TILING_DATA_FIELD_DEF(uint32_t, hist);
TILING_DATA_FIELD_DEF(uint32_t, cacheHist);
TILING_DATA_FIELD_DEF(uint32_t, cacheStride);
TILING_DATA_FIELD_DEF(uint32_t, cacheColOffset);
TILING_DATA_FIELD_DEF(uint32_t, numCacheSlots);
TILING_DATA_FIELD_DEF(uint32_t, computeGate);
TILING_DATA_FIELD_DEF(uint32_t, channelTile);
TILING_DATA_FIELD_DEF(uint32_t, tokenChunk);
TILING_DATA_FIELD_DEF(uint32_t, qTiles);
TILING_DATA_FIELD_DEF(uint32_t, kTiles);
TILING_DATA_FIELD_DEF(uint32_t, vTiles);
TILING_DATA_FIELD_DEF(uint32_t, totalChanTiles);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
TILING_DATA_FIELD_DEF(uint32_t, maxTileWidth);
TILING_DATA_FIELD_DEF(uint32_t, maxTileVec);
TILING_DATA_FIELD_DEF(uint32_t, rawRowBytes);
TILING_DATA_FIELD_DEF(uint32_t, floatRowBytes);
TILING_DATA_FIELD_DEF(uint32_t, gateChunkRows);
TILING_DATA_FIELD_DEF(uint32_t, poolBytes);
TILING_DATA_FIELD_DEF(uint32_t, offWRaw);
TILING_DATA_FIELD_DEF(uint32_t, offWF);
TILING_DATA_FIELD_DEF(uint32_t, offInRaw);
TILING_DATA_FIELD_DEF(uint32_t, offInF);
TILING_DATA_FIELD_DEF(uint32_t, offOutF);
TILING_DATA_FIELD_DEF(uint32_t, offOutRaw);
TILING_DATA_FIELD_DEF(uint32_t, offTmp0);
TILING_DATA_FIELD_DEF(uint32_t, offTmp1);
TILING_DATA_FIELD_DEF(uint32_t, offTmp2);
TILING_DATA_FIELD_DEF(uint32_t, offCacheRaw);
TILING_DATA_FIELD_DEF(uint32_t, offZeroRaw);
TILING_DATA_FIELD_DEF(uint32_t, offGateARaw);
TILING_DATA_FIELD_DEF(uint32_t, offGateBRaw);
TILING_DATA_FIELD_DEF(uint32_t, offGateAF);
TILING_DATA_FIELD_DEF(uint32_t, offGateBF);
TILING_DATA_FIELD_DEF(uint32_t, offGateDtPat);
TILING_DATA_FIELD_DEF(uint32_t, offGateAlogPat);
TILING_DATA_FIELD_DEF(uint32_t, offGateTmp0);
TILING_DATA_FIELD_DEF(uint32_t, offGateTmp1);
TILING_DATA_FIELD_DEF(uint32_t, offGateAlogHead);
TILING_DATA_FIELD_DEF(uint32_t, offGateDtBiasHead);
TILING_DATA_FIELD_DEF(uint32_t, offGateExpAlogHead);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedGdnConvQkvGate, FusedGdnConvQkvGateTilingData)
} // namespace optiling
