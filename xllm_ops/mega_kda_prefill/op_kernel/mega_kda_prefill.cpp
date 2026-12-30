/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#include "kernel_operator.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#include "kda_prefill_pipeline_a5.h"
#else
// Parse CANN definitions before PTO exports its compatibility names.
#include "kda_prefill_chunk_h.h"
#include "kda_prefill_chunk_o.h"
#include "kda_prefill_frontend.h"
#include "kda_prefill_inverse_fp32.h"
#include "kda_prefill_kkt_rows.h"
#include "kda_prefill_opt_a2a3.h"
#include "kda_prefill_wy.h"
#include "lib/matmul_intf.h"
#endif

using MegaKdaPrefillTilingData = kda_prefill::TilingData;

extern "C" __global__ __aicore__ void mega_kda_prefill(
    GM_ADDR qkv,
    GM_ADDR gate,
    GM_ADDR beta,
    GM_ADDR a_log,
    GM_ADDR gate_bias,
    GM_ADDR conv_weight,
    GM_ADDR conv_bias,
    GM_ADDR conv_state_in,
    GM_ADDR ssm_state_in,
    GM_ADDR cu_seqlens,
    GM_ADDR conv_read_indices,
    GM_ADDR conv_write_indices,
    GM_ADDR ssm_read_indices,
    GM_ADDR ssm_write_indices,
    GM_ADDR output,
    GM_ADDR conv_state_out,
    GM_ADDR ssm_state_out,
    GM_ADDR workspace,
    GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  REGISTER_TILING_DEFAULT(MegaKdaPrefillTilingData);
  GET_TILING_DATA_WITH_STRUCT(MegaKdaPrefillTilingData, t, tiling);
#ifdef __CCE_AICORE__
#if __CCE_AICORE__ == 310
  if constexpr (TILING_KEY_IS(1)) {
#else
  if constexpr (TILING_KEY_IS(2)) {
#endif
    using namespace kda_prefill;
    Args a{reinterpret_cast<__gm__ bfloat16_t*>(qkv),
           reinterpret_cast<__gm__ bfloat16_t*>(gate),
           reinterpret_cast<__gm__ float*>(beta),
           reinterpret_cast<__gm__ float*>(a_log),
           reinterpret_cast<__gm__ float*>(gate_bias),
           reinterpret_cast<__gm__ bfloat16_t*>(conv_weight),
           reinterpret_cast<__gm__ bfloat16_t*>(conv_bias),
           reinterpret_cast<__gm__ bfloat16_t*>(conv_state_in),
           reinterpret_cast<__gm__ float*>(ssm_state_in),
           reinterpret_cast<__gm__ int32_t*>(cu_seqlens),
           reinterpret_cast<__gm__ int32_t*>(conv_read_indices),
           reinterpret_cast<__gm__ int32_t*>(conv_write_indices),
           reinterpret_cast<__gm__ int32_t*>(ssm_read_indices),
           reinterpret_cast<__gm__ int32_t*>(ssm_write_indices),
           reinterpret_cast<__gm__ bfloat16_t*>(output),
           reinterpret_cast<__gm__ bfloat16_t*>(conv_state_out),
           reinterpret_cast<__gm__ float*>(ssm_state_out)};
#if __CCE_AICORE__ == 310
    run_pipeline_a5(a, t, workspace);
#else
    kda_prefill_opt::run_pipeline_a2a3(a, t, workspace);
#endif
  }
#endif
}
