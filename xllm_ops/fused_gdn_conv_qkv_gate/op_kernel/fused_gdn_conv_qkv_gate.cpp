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
 * \file fused_gdn_conv_qkv_gate.cpp
 * \brief Kernel entry for FusedGdnConvQkvGate (Ascend 910_93 / arch32).
 */
#include "fused_gdn_conv_qkv_gate.h"

using namespace fused_gdn_conv_qkv_gate_ns;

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
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(FusedGdnConvQkvGateTilingData);
    GET_TILING_DATA_WITH_STRUCT(FusedGdnConvQkvGateTilingData, tilingData, tiling);
    (void)workspace;

    if (TILING_KEY_IS(1)) {
        FusedGdnConvQkvGateKernel<half> op;
        op.Init(qkv, convWeight, convCache, cuSeqlens, convReadIndices, convWriteIndices, initialState, a, b, aLog,
                dtBias, qOut, kOut, vOut, gOut, betaOut, convCacheOut, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        FusedGdnConvQkvGateKernel<float> op;
        op.Init(qkv, convWeight, convCache, cuSeqlens, convReadIndices, convWriteIndices, initialState, a, b, aLog,
                dtBias, qOut, kOut, vOut, gOut, betaOut, convCacheOut, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(3)) {
        FusedGdnConvQkvGateKernel<bfloat16_t> op;
        op.Init(qkv, convWeight, convCache, cuSeqlens, convReadIndices, convWriteIndices, initialState, a, b, aLog,
                dtBias, qOut, kOut, vOut, gOut, betaOut, convCacheOut, tilingData);
        op.Process();
    }
}
