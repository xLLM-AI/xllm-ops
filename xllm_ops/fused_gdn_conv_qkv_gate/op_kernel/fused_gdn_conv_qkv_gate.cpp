/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#include "fused_gdn_conv_qkv_gate.h"

extern "C" __global__ __aicore__ void fused_gdn_conv_qkv_gate(
    GM_ADDR qkv,
    GM_ADDR convWeight,
    GM_ADDR convCache,
    GM_ADDR cuSeqlens,
    GM_ADDR convReadIndices,
    GM_ADDR convWriteIndices,
    GM_ADDR initialState,
    GM_ADDR a,
    GM_ADDR b,
    GM_ADDR aLog,
    GM_ADDR dtBias,
    GM_ADDR qOut,
    GM_ADDR kOut,
    GM_ADDR vOut,
    GM_ADDR gOut,
    GM_ADDR betaOut,
    GM_ADDR convCacheOut,
    GM_ADDR workspace,
    GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(tilingData, tiling);
  if (tilingData.numTokens == 0 || tilingData.totalTasks == 0) {
    return;
  }

  AscendC::TPipe pipe;
  xllm_ops::KernelFusedGdnConvQkvGate<DTYPE_QKV> op(&pipe);
  op.Init(qkv, convWeight, convCache, cuSeqlens, convReadIndices,
          convWriteIndices, initialState, a, b, aLog, dtBias, qOut, kOut, vOut,
          gOut, betaOut, convCacheOut, tilingData.numTokens, tilingData.convDim,
          tilingData.keyDim, tilingData.valueDim, tilingData.kernelSize,
          tilingData.numCacheSlots, tilingData.cacheHist, tilingData.cacheStride,
          tilingData.cacheColOffset, tilingData.numSeqs,
          tilingData.numValueHeads, tilingData.colTile, tilingData.qColTiles,
          tilingData.kColTiles, tilingData.vColTiles, tilingData.totalColTiles,
          tilingData.rowSplits, tilingData.baseTasksPerCore,
          tilingData.extraTasks, tilingData.ringCap, tilingData.usedCores,
          tilingData.computeGate);
  op.Process();
}
