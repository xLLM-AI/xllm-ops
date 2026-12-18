/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 用 AIC 计算本卡 token 对所有专家的路由分数，同时用 AIV 发布输入供各卡读取。

#include "mega_moe_ec_project.h"

extern "C" __global__ __aicore__ void mega_moe_ec_router(GM_ADDR x,
                                                         GM_ADDR weight,
                                                         GM_ADDR scores,
                                                         GM_ADDR published,
                                                         GM_ADDR workspace,
                                                         GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  GET_TILING_DATA(t, tiling);
  (void)workspace;
  if (TILING_KEY_IS(0)) {
    ProjectRouterAndPublishTokens<false>(
        x, weight, scores, published, t.workers, t.rows);
  } else if (TILING_KEY_IS(1)) {
    ProjectRouterAndPublishTokens<true>(
        x, weight, scores, published, t.workers, t.rows);
  }
}
