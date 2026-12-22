// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "kernel_operator.h"
using namespace AscendC;
using BF = bfloat16_t;
extern "C" __global__ __aicore__ void xvae_phase_add(GM_ADDR x,
                                                     GM_ADDR y,
                                                     GM_ADDR offs,
                                                     GM_ADDR z,
                                                     GM_ADDR workspace,
                                                     GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(data, tiling);
  const int c = data.c, t = data.t, h = data.h, w = data.w;
  const int r = data.r;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, 156 * 1024);
  GlobalTensor<BF> from, conv, dst;
  GlobalTensor<uint32_t> index;
  from.SetGlobalBuffer((__gm__ BF*)x);
  conv.SetGlobalBuffer((__gm__ BF*)y);
  dst.SetGlobalBuffer((__gm__ BF*)z);
  index.SetGlobalBuffer((__gm__ uint32_t*)offs);
  auto a = buf.Get<BF>();
  auto b = a[7680];
  auto tmp = b[7680];
  auto f = buf.Get<float>()[3 * 3840];
  auto g = f[7680];
  auto ix = buf.Get<uint32_t>()[3 * 3840 + 15360];
  const int group = c / (4 * r * 16);
  const int planes = c / 32;
  const int width = 2 * w;
  const int len = 4 * w * 16;
  const int times = (t - 1) * r + 1;
  for (int sub = 0; sub < 2 * r; sub++) {
    DataCopy(ix, index[sub * len], len);
    PipeBarrier<PIPE_ALL>();
    for (int i = GetBlockIdx(); i < times * group * h; i += GetBlockNum()) {
      const int row = i % h;
      const int ch = (i / h) % group;
      const int d = i / (h * group);
      const int dt = (d + r - 1) / r;
      const int phase = (d + r - 1) % r;
      const int origin =
          ((dt * c / 16 + phase * 4 * group + ch) * h + row) * w * 16;
      const int lane = d * planes + ch * 2 * r + sub;
      const int base =
          ((lane * (2 * h + 2) + 2 * row + 1) * (width + 2) + 1) * 16;
      const int target = (lane * h + row) * len;
      if (group * h * w - w > 65535) {
        for (int k = 0; k < 4; ++k) {
          DataCopy(
              a[k * w * 16], from[origin + k * group * h * w * 16], w * 16);
        }
      } else {
        DataCopy(
            a,
            from[origin],
            DataCopyParams{4, (uint16_t)w, (uint16_t)(group * h * w - w), 0});
      }
      DataCopy(b, conv[base], DataCopyParams{2, (uint16_t)width, 2, 0});
      PipeBarrier<PIPE_ALL>();
      Gather(tmp.ReinterpretCast<uint16_t>(),
             a.ReinterpretCast<uint16_t>(),
             ix,
             0,
             len);
      Cast(f, b, RoundMode::CAST_NONE, len);
      PipeBarrier<PIPE_V>();
      Cast(g, tmp, RoundMode::CAST_NONE, len);
      PipeBarrier<PIPE_V>();
      Add(f, f, g, len);
      PipeBarrier<PIPE_V>();
      Cast(tmp, f, RoundMode::CAST_RINT, len);
      PipeBarrier<PIPE_ALL>();
      DataCopy(dst[target], tmp, len);
      PipeBarrier<PIPE_ALL>();
    }
  }
}
