/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Combine routed results and merge the gated shared branch.
#include "mega_moe_ec_finalize.h"

extern "C" __global__ __aicore__ void mega_moe_ec_finalize(GM_ADDR sharedAct,
                                                           GM_ADDR scores,
                                                           GM_ADDR positions,
                                                           GM_ADDR window,
                                                           GM_ADDR sw2,
                                                           GM_ADDR gate,
                                                           GM_ADDR out,
                                                           GM_ADDR workspace,
                                                           GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  GET_TILING_DATA(t, tiling);
  EcArgs p{};
  if (TILING_KEY_IS(0)) {
    p.nz = 0;
  } else if (TILING_KEY_IS(1)) {
    p.nz = 1;
  } else {
    return;
  }
  p.sharedAct = sharedAct;
  p.scores = scores;
  p.positions = positions;
  p.window = window;
  p.sw2 = sw2;
  p.gate = gate;
  p.out = out;
  p.sync = t.sync;
  p.rows = t.rows;
  p.workers = t.workers;
  p.rank = t.rank;
  p.world = t.world;
  p.ep = t.ep;
  p.tokens = t.tokens;
  p.capacity = t.capacity;
  p.stride = t.stride;
  p.width = t.width;
  p.team = t.team;
  p.scale = t.scale;
  GM_ADDR base = AscendC::GetUserWorkspace(workspace);
  p.slots = base + t.slots;
  p.scales = base + t.scales;
  p.peers = base + t.peers;
  p.shared = base + t.shared;
  p.logits = base + t.logits;
  if (p.nz)
    ec3Finalize<true>(p);
  else
    ec3Finalize<false>(p);
}
