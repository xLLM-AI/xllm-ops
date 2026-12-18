/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 在 AIV 上从各卡读取本卡 token 对应的槽位，按全局专家顺序排成表。

#include "mega_moe_ec_metadata.h"

// The caller fences publication and reuse of the SHMEM window on the stream.
// Each rank owns the leading token positions of its independently padded slice.
extern "C" __global__ __aicore__ void mega_moe_ec_slots(GM_ADDR base,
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
