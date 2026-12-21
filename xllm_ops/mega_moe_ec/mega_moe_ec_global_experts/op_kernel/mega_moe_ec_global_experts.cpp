/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Select global tokens and run the local expert pipeline.
#include "mega_moe_ec_global_experts.h"
#include "mega_moe_ec_global_route.h"

extern "C" __global__ __aicore__ void mega_moe_ec_global_experts(
    GM_ADDR x,
    GM_ADDR scores,
    GM_ADDR published,
    GM_ADDR offsets,
    GM_ADDR columns,
    GM_ADDR w1,
    GM_ADDR w2,
    GM_ADDR sw1,
    GM_ADDR positions,
    GM_ADDR window,
    GM_ADDR sharedAct,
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
  p.x = x;
  p.scores = scores;
  p.published = published;
  p.offsets = offsets;
  p.columns = columns;
  p.w1 = w1;
  p.w2 = w2;
  p.sw1 = sw1;
  p.positions = positions;
  p.window = window;
  p.sharedAct = sharedAct;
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
  p.tile = t.tile;
  p.sharedTile = t.sharedTile;
  GM_ADDR base = AscendC::GetUserWorkspace(workspace);
  p.scratch = base + t.scratch;
  p.ids = base + t.ids;
  p.counts = base + t.counts;
  p.packed = base + t.packed;
  p.up = base + t.up;
  p.act = base + t.act;
  p.sharedUp = base + t.sharedUp;
  ec3Route(p);
  if (p.nz)
    ec3ExpertBody<true>(p);
  else
    ec3ExpertBody<false>(p);
}
