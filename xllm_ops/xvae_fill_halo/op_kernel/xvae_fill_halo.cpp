// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "kernel_operator.h"
using namespace AscendC;
using BF = bfloat16_t;
extern "C" __global__ __aicore__ void xvae_fill_halo(GM_ADDR padded,
                                                     GM_ADDR l,
                                                     GM_ADDR a,
                                                     GM_ADDR u,
                                                     GM_ADDR b,
                                                     GM_ADDR out,
                                                     GM_ADDR workspace,
                                                     GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(data, tiling);
  const int c = data.c, t = data.t, h = data.h, w = data.w;
  const int r = data.r;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  // Two vertical and two horizontal BF16 strips, up to 272x240 with r=2.
  pipe.InitBuffer(buf, 66 * 1024);
  GlobalTensor<BF> y, left, right, top, bottom;
  y.SetGlobalBuffer((__gm__ BF*)out);
  left.SetGlobalBuffer((__gm__ BF*)l);
  right.SetGlobalBuffer((__gm__ BF*)a);
  top.SetGlobalBuffer((__gm__ BF*)u);
  bottom.SetGlobalBuffer((__gm__ BF*)b);
  const int pw = w + 2 * r, ph = h + 2 * r, cw = h * r * 16, rw = pw * r * 16;
  auto ll = buf.Get<BF>();
  auto rr = ll[cw], tt = rr[cw], bb = tt[rw];
  for (int i = GetBlockIdx(); i < t * (c / 16); i += GetBlockNum()) {
    DataCopy(ll, left[i * cw], cw);
    DataCopy(rr, right[i * cw], cw);
    DataCopy(tt, top[i * rw], rw);
    DataCopy(bb, bottom[i * rw], rw);
    PipeBarrier<PIPE_ALL>();
    int base = (i + 2 * (c / 16)) * ph * pw * 16;
    DataCopyParams arg{(uint16_t)h, (uint16_t)r, 0, (uint16_t)(pw - r)};
    DataCopy(y[base], tt, rw);
    DataCopy(y[base + rw], ll, arg);
    DataCopy(y[base + rw + (w + r) * 16], rr, arg);
    DataCopy(y[base + (ph - r) * pw * 16], bb, rw);
    PipeBarrier<PIPE_ALL>();
  }
}
