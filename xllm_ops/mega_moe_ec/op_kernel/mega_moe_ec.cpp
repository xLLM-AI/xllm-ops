/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// One team owns all experts. The first four outputs are symmetric window views.
#include "mega_moe_ec_common.h"
#if CATLASS_ARCH == 3510
#include "arch35/gemm.h"
#else
#include "mega_moe_ec_project.h"
#endif
#include "mega_moe_ec_columns.h"
#include "expert_io.h"
#include "expert_schedule.h"

extern "C" __global__ __aicore__ void mega_moe_ec(
    GM_ADDR x, GM_ADDR router, GM_ADDR offsets, GM_ADDR columns, GM_ADDR w1,
    GM_ADDR w2, GM_ADDR sw1, GM_ADDR sw2, GM_ADDR gate, GM_ADDR peerTable,
    GM_ADDR scores, GM_ADDR published, GM_ADDR positions, GM_ADDR window,
    GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  GET_TILING_DATA(t, tiling);
  if (!TILING_KEY_IS(1)) return;
  EcArgs p{};
  p.peerTable = peerTable;
  p.x = x;
  p.router = router;
  p.offsets = offsets;
  p.columns = columns;
  p.w1 = w1;
  p.w2 = w2;
  p.sw1 = sw1;
  p.sw2 = sw2;
  p.gate = gate;
  p.scores = scores;
  p.published = published;
  p.positions = positions;
  p.window = window;
  p.out = out;
  p.rows = t.rows;
  p.workers = t.workers;
  p.rank = t.rank;
  p.ep = t.ep;
  p.tokens = t.tokens;
  p.capacity = t.capacity;
  p.stride = t.stride;
  p.width = t.width;
  p.tile = t.tile;
  GM_ADDR base = AscendC::GetUserWorkspace(workspace);
  p.scratch = base;
  p.ids = base + t.ids;
  p.packed = base + t.packed;
  p.up = base + t.up;
  p.act = base + t.act;
  p.sharedUp = base + t.sharedUp;
  p.sharedAct = base + t.sharedAct;
  p.peers = base + t.peers;
  p.shared = base + t.shared;
  p.logits = base + t.logits;
  p.scale = t.scale;
#if CATLASS_ARCH != 3510
  AscendC::SetSyncBaseAddr(t.sync);
#endif
  ProjectRouterAndPublishTokens(p.x, p.router, p.scores, p.published,
                                p.workers, p.rows);
  AscendC::SyncAll<false>();
  routeAndComputeExperts(p);
  combineExpertOutputs(p);
}
