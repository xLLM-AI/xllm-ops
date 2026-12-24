// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "kernel_operator.h"
using namespace AscendC;
using BF = bfloat16_t;
extern "C" __global__ __aicore__ void xvae_residual_add(GM_ADDR a,
                                                        GM_ADDR b,
                                                        GM_ADDR y,
                                                        GM_ADDR workspace,
                                                        GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(data, tiling);
  const int n = data.n;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  constexpr int tile = 12288;
  pipe.InitBuffer(buf, tile * 12);
  GlobalTensor<BF> x, s, d;
  x.SetGlobalBuffer((__gm__ BF*)a);
  s.SetGlobalBuffer((__gm__ BF*)b);
  d.SetGlobalBuffer((__gm__ BF*)y);
  auto p = buf.Get<BF>();
  auto q = p[tile];
  auto f = buf.Get<float>()[tile];
  auto g = f[tile];
  for (int64_t j = GetBlockIdx() * tile; j < n; j += GetBlockNum() * tile) {
    const int len = n - j > tile ? tile : n - j;
    DataCopy(p, x[j], len);
    DataCopy(q, s[j], len);
    PipeBarrier<PIPE_ALL>();
    Cast(f, p, RoundMode::CAST_NONE, len);
    Cast(g, q, RoundMode::CAST_NONE, len);
    PipeBarrier<PIPE_V>();
    Add(f, f, g, len);
    PipeBarrier<PIPE_V>();
    Cast(p, f, RoundMode::CAST_RINT, len);
    PipeBarrier<PIPE_ALL>();
    DataCopy(d[j], p, len);
    PipeBarrier<PIPE_ALL>();
  }
}
