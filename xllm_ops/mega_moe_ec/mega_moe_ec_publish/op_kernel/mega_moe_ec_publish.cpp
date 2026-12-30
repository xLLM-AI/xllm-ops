/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Project scores, pack columns and publish local tokens.
#include "mega_moe_ec_project.h"
#include "mega_moe_ec_pack.h"

extern "C" __global__ __aicore__ void mega_moe_ec_publish(GM_ADDR x,
                                                          GM_ADDR router,
                                                          GM_ADDR scores,
                                                          GM_ADDR published,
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
  p.router = router;
  p.scores = scores;
  p.published = published;
  p.sync = t.sync;
  p.rows = t.rows;
  p.workers = t.workers;
  (void)workspace;
  AscendC::SetSyncBaseAddr(p.sync);
  if (p.nz)
    ProjectRouterAndPublishTokens<true>(
        p.x, p.router, p.scores, p.published, p.workers, p.rows);
  else
    ProjectRouterAndPublishTokens<false>(
        p.x, p.router, p.scores, p.published, p.workers, p.rows);
  AscendC::SyncAll<false>();
  if constexpr (g_coreType == AscendC::AIV) ec3PackColumns(p);
}
