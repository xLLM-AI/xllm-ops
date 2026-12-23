// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "kernel_operator.h"
using namespace AscendC;
using BF = bfloat16_t;
extern "C" __global__ __aicore__ void xvae_repeat_rows(GM_ADDR x,
                                                       GM_ADDR offs,
                                                       GM_ADDR y,
                                                       GM_ADDR workspace,
                                                       GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(data, tiling);
  const int c = data.c, t = data.t, h = data.h, w = data.w;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, 64 * 1024);
  GlobalTensor<uint16_t> s, d;
  GlobalTensor<uint32_t> index;
  s.SetGlobalBuffer((__gm__ uint16_t*)x);
  d.SetGlobalBuffer((__gm__ uint16_t*)y);
  index.SetGlobalBuffer((__gm__ uint32_t*)offs);
  auto in = buf.Get<uint16_t>();
  auto out = in[2048];
  auto ix = buf.Get<uint32_t>()[5120];
  const int len = w * 16;
  DataCopy(ix, index, 4 * len);
  PipeBarrier<PIPE_ALL>();
  for (int i = GetBlockIdx(); i < t * (c / 16) * h; i += GetBlockNum()) {
    DataCopy(in, s[i * len], len);
    PipeBarrier<PIPE_ALL>();
    Gather(out, in, ix, 0, 4 * len);
    PipeBarrier<PIPE_ALL>();
    DataCopy(d[i * len * 4], out, len * 4);
    PipeBarrier<PIPE_ALL>();
  }
}
