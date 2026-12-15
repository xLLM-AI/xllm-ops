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

#include "fused_gdn_conv_qkv_gate.h"

extern "C" __global__ __aicore__ void fused_gdn_conv_qkv_gate(
    GM_ADDR qkv, GM_ADDR conv_weight, GM_ADDR conv_cache, GM_ADDR cu_seqlens,
    GM_ADDR conv_read_indices, GM_ADDR conv_write_indices, GM_ADDR initial_state,
    GM_ADDR a, GM_ADDR b, GM_ADDR a_log, GM_ADDR dt_bias,
    GM_ADDR q_out, GM_ADDR k_out, GM_ADDR v_out, GM_ADDR g_out, GM_ADDR beta_out,
    GM_ADDR conv_cache_out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    if (tilingData.numTokens == 0 || tilingData.numSeqs == 0) {
        return;
    }
    FusedGdnConvQkvGateNs::GdnConvParams params{};
    params.numTokens = tilingData.numTokens;
    params.numSeqs = tilingData.numSeqs;
    params.convDim = tilingData.convDim;
    params.keyDim = tilingData.keyDim;
    params.valueDim = tilingData.valueDim;
    params.numValueHeads = tilingData.numValueHeads;
    params.kernelSize = tilingData.kernelSize;
    params.hist = tilingData.hist;
    params.cacheHist = tilingData.cacheHist;
    params.cacheStride = tilingData.cacheStride;
    params.cacheColOffset = tilingData.cacheColOffset;
    params.numCacheSlots = tilingData.numCacheSlots;
    params.computeGate = tilingData.computeGate;
    params.channelTile = tilingData.channelTile;
    params.tokenChunk = tilingData.tokenChunk;
    params.qTiles = tilingData.qTiles;
    params.kTiles = tilingData.kTiles;
    params.vTiles = tilingData.vTiles;
    params.totalChanTiles = tilingData.totalChanTiles;
    params.blockDim = tilingData.blockDim;
    params.maxTileWidth = tilingData.maxTileWidth;
    params.maxTileVec = tilingData.maxTileVec;
    params.rawRowBytes = tilingData.rawRowBytes;
    params.floatRowBytes = tilingData.floatRowBytes;
    params.gateChunkRows = tilingData.gateChunkRows;
    params.poolBytes = tilingData.poolBytes;
    params.offWRaw = tilingData.offWRaw;
    params.offWF = tilingData.offWF;
    params.offInRaw = tilingData.offInRaw;
    params.offInF = tilingData.offInF;
    params.offOutF = tilingData.offOutF;
    params.offOutRaw = tilingData.offOutRaw;
    params.offTmp0 = tilingData.offTmp0;
    params.offTmp1 = tilingData.offTmp1;
    params.offTmp2 = tilingData.offTmp2;
    params.offCacheRaw = tilingData.offCacheRaw;
    params.offZeroRaw = tilingData.offZeroRaw;
    params.offGateARaw = tilingData.offGateARaw;
    params.offGateBRaw = tilingData.offGateBRaw;
    params.offGateAF = tilingData.offGateAF;
    params.offGateBF = tilingData.offGateBF;
    params.offGateDtPat = tilingData.offGateDtPat;
    params.offGateAlogPat = tilingData.offGateAlogPat;
    params.offGateTmp0 = tilingData.offGateTmp0;
    params.offGateTmp1 = tilingData.offGateTmp1;
    params.offGateAlogHead = tilingData.offGateAlogHead;
    params.offGateDtBiasHead = tilingData.offGateDtBiasHead;
    params.offGateExpAlogHead = tilingData.offGateExpAlogHead;

    AscendC::TPipe pipe;
    FusedGdnConvQkvGateNs::FusedGdnConvQkvGateKernel<DTYPE_QKV> op;
    op.Init(&pipe, qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
            initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out, conv_cache_out, params);
    op.Process();
}
