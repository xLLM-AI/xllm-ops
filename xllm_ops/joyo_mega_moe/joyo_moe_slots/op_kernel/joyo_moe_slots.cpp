/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "joyo_moe_metadata.h"

// The caller fences publication and reuse of the SHMEM window on the stream.
// Each rank owns the leading token positions of its independently padded slice.
#ifdef JOYO_DIRECT_LAUNCH
extern "C" __global__ __aicore__ void joyo_moe_slots(GM_ADDR base,
                                                     GM_ADDR result,
                                                     uint64_t sync,
                                                     uint32_t workers,
                                                     uint32_t slotStride,
                                                     uint32_t epSize) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  if constexpr (g_coreType == AscendC::AIV) {
    gatherRouterMetadata<true>(base, result, sync, workers, slotStride, epSize);
  }
}
#else
extern "C" __global__ __aicore__ void joyo_moe_slots(GM_ADDR base,
                                                     GM_ADDR result,
                                                     GM_ADDR workspace,
                                                     GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  (void)workspace;
  if constexpr (g_coreType == AscendC::AIV) {
    GET_TILING_DATA(t, tiling);
    gatherRouterMetadata<true>(
        base, result, t.sync, t.workers, t.extent, t.ep_size);
  }
}
#endif
