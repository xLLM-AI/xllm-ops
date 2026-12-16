/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "joyo_moe_experts_pipeline.h"

#if defined(JOYO_DIRECT_LAUNCH)
extern "C" __global__ __aicore__ void joyo_moe_experts(StripeArgs p) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  RunExperts(p);
}
#else
// The symmetric window is owned by the caller's active SHMEM group. The
// router already published its local token shard beyond the expert banks.
extern "C" __global__ __aicore__ void joyo_moe_experts(GM_ADDR sym_window,
                                                       GM_ADDR x,
                                                       GM_ADDR ids,
                                                       GM_ADDR w1,
                                                       GM_ADDR w2,
                                                       GM_ADDR sw1,
                                                       GM_ADDR sw2,
                                                       GM_ADDR gate,
                                                       GM_ADDR slots,
                                                       GM_ADDR scales,
                                                       GM_ADDR bias,
                                                       GM_ADDR out,
                                                       GM_ADDR workspace,
                                                       GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  GET_TILING_DATA(t, tiling);
  (void)workspace;
  (void)bias;
  // All AIC and AIV workers must take the same branch before the first fence.
  Catccos::Arch::ShmemComm group{Catccos::Arch::ShmemComm::Params(sym_window)};
  if (static_cast<uint32_t>(group.GetRankSize()) != t.ep_size ||
      static_cast<uint32_t>(group.GetRankIdx()) >= t.ep_size)
    return;
  const StripeArgs p{sym_window,
                     x,
                     ids,
                     w1,
                     w2,
                     sw1,
                     sw2,
                     gate,
                     slots,
                     scales,
                     sym_window + t.input_offset,
                     sym_window + t.packed_offset,
                     sym_window + t.up_offset,
                     sym_window + t.act_offset,
                     sym_window + t.shared_offset,
                     sym_window + t.gate_offset,
                     out,
                     sym_window + t.weight_offset,
                     t.sync,
                     t.workers,
                     t.width,
                     t.rows,
                     t.shared_rows,
                     t.head,
                     t.overlap,
                     UpSlotBytes(t.rows, t.shared_rows, t.width),
                     ActSlotBytes(t.rows, t.shared_rows, t.width),
                     t.valid_tokens,
                     t.capacity,
                     t.first_capacity,
                     t.local_rows,
                     joyo::kExperts / t.ep_size,
                     t.routed_scale};
  RunExperts(p);
}
#endif
