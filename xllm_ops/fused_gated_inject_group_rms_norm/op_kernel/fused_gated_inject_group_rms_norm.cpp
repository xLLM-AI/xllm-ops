/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#include "fused_gated_inject_group_rms_norm.h"

#define TILING_KEY_SINGLE_PASS_DB 1
#define TILING_KEY_SINGLE_PASS_SB 2
#define TILING_KEY_SPLIT_D 3

extern "C" __global__ __aicore__ void fused_gated_inject_group_rms_norm(
    GM_ADDR residual,
    GM_ADDR output,
    GM_ADDR gate,
    GM_ADDR weight,
    GM_ADDR normed,
    GM_ADDR residualOut,
    GM_ADDR workspace,
    GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(tilingData, tiling);
  if (tilingData.totalGroups == 0) {
    return;
  }

  AscendC::TPipe pipe;
  if (TILING_KEY_IS(TILING_KEY_SINGLE_PASS_DB)) {
    xllm_ops::KernelFusedGatedInjectGroupRmsNormSinglePass<DTYPE_RESIDUAL, 2>
        op(&pipe);
    op.Init(residual, output, gate, weight, normed, residualOut,
            tilingData.numTokens, tilingData.numStreams, tilingData.groupSize,
            tilingData.alignedGroupSize, tilingData.totalGroups,
            tilingData.baseGroupsPerCore, tilingData.extraGroups,
            tilingData.usedCores, tilingData.weightMode,
            tilingData.addGammaOffset, tilingData.alignedRow,
            tilingData.epsilon, tilingData.invGroupSize);
    op.Process();
  } else if (TILING_KEY_IS(TILING_KEY_SINGLE_PASS_SB)) {
    xllm_ops::KernelFusedGatedInjectGroupRmsNormSinglePass<DTYPE_RESIDUAL, 1>
        op(&pipe);
    op.Init(residual, output, gate, weight, normed, residualOut,
            tilingData.numTokens, tilingData.numStreams, tilingData.groupSize,
            tilingData.alignedGroupSize, tilingData.totalGroups,
            tilingData.baseGroupsPerCore, tilingData.extraGroups,
            tilingData.usedCores, tilingData.weightMode,
            tilingData.addGammaOffset, tilingData.alignedRow,
            tilingData.epsilon, tilingData.invGroupSize);
    op.Process();
  } else if (TILING_KEY_IS(TILING_KEY_SPLIT_D)) {
    xllm_ops::KernelFusedGatedInjectGroupRmsNormSplitD<DTYPE_RESIDUAL> op(
        &pipe);
    op.Init(residual, output, gate, weight, normed, residualOut,
            tilingData.numTokens, tilingData.numStreams, tilingData.groupSize,
            tilingData.totalGroups, tilingData.baseGroupsPerCore,
            tilingData.extraGroups, tilingData.ubCols, tilingData.usedCores,
            tilingData.addGammaOffset, tilingData.epsilon,
            tilingData.invGroupSize);
    op.Process();
  }
}
