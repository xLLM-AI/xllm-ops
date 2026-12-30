/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "kernel_operator.h"

// A5/950 (arch35) uses the RegBase implementation; A2/A3 (arch22) uses the
// classic AscendC vector API implementation.
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#include "ecr_routing_normalize_compact_arch35_impl.h"
#else
#include "ecr_routing_normalize_compact_arch22_impl.h"
#endif

extern "C" __global__ __aicore__ void ecr_routing_normalize_compact(
    GM_ADDR prob,
    GM_ADDR tau_val,
    GM_ADDR tau_idx,
    GM_ADDR sums,
    GM_ADDR cnts,
    GM_ADDR ids,
    GM_ADDR weights,
    GM_ADDR workspace,
    GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(t, tiling);
  (void)workspace;
  ecr_routing_normalize_compact_impl::OutputCompact(
      prob, tau_val, tau_idx, sums, cnts, ids, weights, t);
}
