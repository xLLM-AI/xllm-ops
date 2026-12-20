/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY
 * KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
 * NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the
 * License.
 */

/*!
 * \file fused_gated_inject_group_rms_norm.cpp
 * \brief Kernel entry of FusedGatedInjectGroupRmsNorm. TilingKey =
 *        dtypeKey * 10 + modeKey with fp16=1, fp32=2, bf16=3 and
 *        ROW_FULL=0, SPLIT_D=1 (10/11/20/21/30/31).
 */
#include "fused_gated_inject_group_rms_norm.h"

#include "fused_gated_inject_group_rms_norm_row.h"
#include "fused_gated_inject_group_rms_norm_split_d.h"

using namespace AscendC;

#define FGIGR_LAUNCH_ROW(dtype)                                           \
  do {                                                                    \
    Fgigr::KernelFusedGatedInjectGroupRmsNormRow<dtype> op(&pipe);        \
    op.Init(residual, output, gate, weight, normed, residualOut, params); \
    op.Process();                                                         \
  } while (0)

#define FGIGR_LAUNCH_SPLIT_D(dtype)                                       \
  do {                                                                    \
    Fgigr::KernelFusedGatedInjectGroupRmsNormSplitD<dtype> op(&pipe);     \
    op.Init(residual, output, gate, weight, normed, residualOut, params); \
    op.Process();                                                         \
  } while (0)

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
  (void)workspace;
  GET_TILING_DATA(tilingData, tiling);
  if (tilingData.num_tokens == 0) {
    return;
  }

  Fgigr::TilingView params;
  params.numTokens = tilingData.num_tokens;
  params.numStreams = tilingData.num_streams;
  params.groupSize = tilingData.group_size;
  params.width = tilingData.width;
  params.tokensPerCore = tilingData.tokens_per_core;
  params.unitsPerCore = tilingData.units_per_core;
  params.mode = tilingData.mode;
  params.weightResident = tilingData.weight_resident;
  params.coreNum = tilingData.core_num;
  params.chunkSize = tilingData.chunk_size;
  params.epsilon = tilingData.epsilon;
  params.addGammaOffset = tilingData.add_gamma_offset;
  params.streamChunk = tilingData.stream_chunk;
  params.doubleBuffer = tilingData.double_buffer;
  params.rowPrefetch = tilingData.row_prefetch;

  TPipe pipe;
  if (TILING_KEY_IS(10)) {
    FGIGR_LAUNCH_ROW(half);
  } else if (TILING_KEY_IS(20)) {
    FGIGR_LAUNCH_ROW(float);
  } else if (TILING_KEY_IS(30)) {
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
    FGIGR_LAUNCH_ROW(bfloat16_t);
#endif
  } else if (TILING_KEY_IS(11)) {
    FGIGR_LAUNCH_SPLIT_D(half);
  } else if (TILING_KEY_IS(21)) {
    FGIGR_LAUNCH_SPLIT_D(float);
  } else if (TILING_KEY_IS(31)) {
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
    FGIGR_LAUNCH_SPLIT_D(bfloat16_t);
#endif
  }
}
