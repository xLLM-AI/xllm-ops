/**
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_gdn_conv_qkv_gate.cpp
 * \brief kernel 入口：按 tilingKey = K*1000 + dtypeKey*100 + path*10 + computeGate 分发。
 *        dtypeKey: 1 FP16 / 2 FP32 / 3 BF16；path: 0 GENERAL / 1 LATENCY；gate: 0/1；K ∈ [1,8]。
 *        v0.1.1 首编校正：展开全部 8*3*2*2 = 96 个 TILING_KEY_IS 字面量键（含 compute_gate=0 自造用例键）；
 *        每键直接构造 6 个模板类之一的实例（K 为运行期变量，不进模板）。
 */
#include "fused_gdn_conv_qkv_gate_kernel.h"
#include "fused_gdn_conv_qkv_gate_latency.h"
#include "fused_gdn_conv_qkv_gate_general.h"

using namespace FusedGdnConvQkvGateKernel;

extern "C" __global__ __aicore__ void fused_gdn_conv_qkv_gate(
    GM_ADDR qkv, GM_ADDR conv_weight, GM_ADDR conv_cache, GM_ADDR cu_seqlens,
    GM_ADDR conv_read_indices, GM_ADDR conv_write_indices, GM_ADDR initial_state,
    GM_ADDR a, GM_ADDR b, GM_ADDR a_log, GM_ADDR dt_bias,
    GM_ADDR q_out, GM_ADDR k_out, GM_ADDR v_out, GM_ADDR g_out, GM_ADDR beta_out,
    GM_ADDR conv_cache_out, GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if (TILING_KEY_IS(1100)) {  // K=1 half path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(1101)) {  // K=1 half path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(1110)) {  // K=1 half path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(1111)) {  // K=1 half path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(1200)) {  // K=1 float path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(1201)) {  // K=1 float path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(1210)) {  // K=1 float path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(1211)) {  // K=1 float path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(1300)) {  // K=1 bfloat16_t path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(1301)) {  // K=1 bfloat16_t path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(1310)) {  // K=1 bfloat16_t path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(1311)) {  // K=1 bfloat16_t path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(2100)) {  // K=2 half path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(2101)) {  // K=2 half path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(2110)) {  // K=2 half path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(2111)) {  // K=2 half path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(2200)) {  // K=2 float path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(2201)) {  // K=2 float path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(2210)) {  // K=2 float path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(2211)) {  // K=2 float path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(2300)) {  // K=2 bfloat16_t path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(2301)) {  // K=2 bfloat16_t path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(2310)) {  // K=2 bfloat16_t path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(2311)) {  // K=2 bfloat16_t path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(3100)) {  // K=3 half path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(3101)) {  // K=3 half path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(3110)) {  // K=3 half path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(3111)) {  // K=3 half path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(3200)) {  // K=3 float path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(3201)) {  // K=3 float path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(3210)) {  // K=3 float path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(3211)) {  // K=3 float path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(3300)) {  // K=3 bfloat16_t path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(3301)) {  // K=3 bfloat16_t path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(3310)) {  // K=3 bfloat16_t path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(3311)) {  // K=3 bfloat16_t path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(4100)) {  // K=4 half path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(4101)) {  // K=4 half path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(4110)) {  // K=4 half path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(4111)) {  // K=4 half path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(4200)) {  // K=4 float path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(4201)) {  // K=4 float path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(4210)) {  // K=4 float path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(4211)) {  // K=4 float path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(4300)) {  // K=4 bfloat16_t path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(4301)) {  // K=4 bfloat16_t path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(4310)) {  // K=4 bfloat16_t path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(4311)) {  // K=4 bfloat16_t path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(5100)) {  // K=5 half path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(5101)) {  // K=5 half path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(5110)) {  // K=5 half path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(5111)) {  // K=5 half path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(5200)) {  // K=5 float path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(5201)) {  // K=5 float path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(5210)) {  // K=5 float path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(5211)) {  // K=5 float path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(5300)) {  // K=5 bfloat16_t path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(5301)) {  // K=5 bfloat16_t path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(5310)) {  // K=5 bfloat16_t path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(5311)) {  // K=5 bfloat16_t path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(6100)) {  // K=6 half path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(6101)) {  // K=6 half path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(6110)) {  // K=6 half path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(6111)) {  // K=6 half path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(6200)) {  // K=6 float path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(6201)) {  // K=6 float path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(6210)) {  // K=6 float path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(6211)) {  // K=6 float path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(6300)) {  // K=6 bfloat16_t path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(6301)) {  // K=6 bfloat16_t path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(6310)) {  // K=6 bfloat16_t path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(6311)) {  // K=6 bfloat16_t path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(7100)) {  // K=7 half path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(7101)) {  // K=7 half path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(7110)) {  // K=7 half path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(7111)) {  // K=7 half path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(7200)) {  // K=7 float path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(7201)) {  // K=7 float path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(7210)) {  // K=7 float path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(7211)) {  // K=7 float path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(7300)) {  // K=7 bfloat16_t path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(7301)) {  // K=7 bfloat16_t path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(7310)) {  // K=7 bfloat16_t path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(7311)) {  // K=7 bfloat16_t path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(8100)) {  // K=8 half path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(8101)) {  // K=8 half path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(8110)) {  // K=8 half path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(8111)) {  // K=8 half path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<half> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(8200)) {  // K=8 float path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(8201)) {  // K=8 float path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(8210)) {  // K=8 float path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(8211)) {  // K=8 float path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<float> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(8300)) {  // K=8 bfloat16_t path=GENERAL gate=0
        KernelFusedGdnConvQkvGateGeneral<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(8301)) {  // K=8 bfloat16_t path=GENERAL gate=1
        KernelFusedGdnConvQkvGateGeneral<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(8310)) {  // K=8 bfloat16_t path=LATENCY gate=0
        KernelFusedGdnConvQkvGateLatency<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
    else if (TILING_KEY_IS(8311)) {  // K=8 bfloat16_t path=LATENCY gate=1
        KernelFusedGdnConvQkvGateLatency<bfloat16_t> op(&pipe);
        op.Init(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out,
                conv_cache_out, workspace, tiling);
        op.Process();
    }
}
