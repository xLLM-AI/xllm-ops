/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "fused_gdn_conv_qkv_gate_kernel.h"

#include "kernel_operator.h"



extern "C" __global__ __aicore__ void fused_gdn_conv_qkv_gate(GM_ADDR qkv, GM_ADDR conv_weight, GM_ADDR conv_cache,
    GM_ADDR cu_seqlens, GM_ADDR conv_read_indices, GM_ADDR conv_write_indices, GM_ADDR initial_state, GM_ADDR a,
    GM_ADDR b, GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR q_out, GM_ADDR k_out, GM_ADDR v_out, GM_ADDR g_out,
    GM_ADDR beta_out, GM_ADDR conv_cache_out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(FgdTilingData);
    NsFusedGdnConvQkvGate::RunFusedGdnConvQkvGate<DTYPE_QKV>(qkv, conv_weight, conv_cache, cu_seqlens,
        conv_read_indices, conv_write_indices, initial_state, a, b, a_log, dt_bias, q_out, k_out, v_out, g_out,
        beta_out, conv_cache_out, workspace, (const __gm__ uint16_t *)(tiling));
}
