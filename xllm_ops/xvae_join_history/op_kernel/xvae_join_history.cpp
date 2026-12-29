// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "kernel_operator.h"
using namespace AscendC;
using BF = bfloat16_t;
extern "C" __global__ __aicore__ void xvae_join_history(GM_ADDR x,
                                                        GM_ADDR lo,
                                                        GM_ADDR hi,
                                                        GM_ADDR past,
                                                        GM_ADDR y,
                                                        GM_ADDR workspace,
                                                        GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(data, tiling);
  // Width halos already contain corners. History owns two dense time planes.
  const int c = data.channels, t = data.frames, hw = data.plane,
            edge = data.edge;
  TPipe pipe;
  TBuf<TPosition::VECCALC> scratch;
  constexpr int N = 32768;
  pipe.InitBuffer(scratch, N * 4);
  auto tmp = scratch.Get<uint16_t>();
  GlobalTensor<uint16_t> src, top, bottom, prev, dst;
  src.SetGlobalBuffer((__gm__ uint16_t*)x);
  top.SetGlobalBuffer((__gm__ uint16_t*)lo);
  bottom.SetGlobalBuffer((__gm__ uint16_t*)hi);
  prev.SetGlobalBuffer((__gm__ uint16_t*)past);
  dst.SetGlobalBuffer((__gm__ uint16_t*)y);
  const int plane = hw + 2 * edge;
  const int tiles = (plane + N - 1) / N;
  for (int task = GetBlockIdx(); task < c * (t + 2) * tiles;
       task += GetBlockNum()) {
    const int dest = task / tiles, d = dest % (t + 2), ch = dest / (t + 2);
    const int start = (task % tiles) * N,
              n = (plane - start < N ? plane - start : N);
    const int s = dest * plane + start;
    const DataCopyPadExtParams<uint16_t> nopad{false, 0, 0, 0};
    const DataCopyExtParams par{1, static_cast<uint32_t>(n * 2), 0, 0, 0};
    if (d < 2) {
      DataCopyPad(tmp, prev[ch * 2 * plane + d * plane + start], par, nopad);
      PipeBarrier<PIPE_ALL>();
      DataCopyPad(dst[s], tmp, par);
    } else {
      const int f = ch * t + d - 2;
      const int left = start == 0 ? edge : 0;
      const int right = start + n == plane ? edge : 0;
      const DataCopyExtParams body{
          1, static_cast<uint32_t>((n - left - right) * 2), 0, 0, 0};
      const DataCopyExtParams sides{
          1, static_cast<uint32_t>(edge * 2), 0, 0, 0};
      DataCopyPad(tmp, src[f * hw + start + left - edge], body, nopad);
      if (left) DataCopyPad(tmp[N], top[f * edge], sides, nopad);
      if (right) DataCopyPad(tmp[N + 1024], bottom[f * edge], sides, nopad);
      PipeBarrier<PIPE_ALL>();
      DataCopyPad(dst[s + left], tmp, body);
      if (left) DataCopyPad(dst[s], tmp[N], sides);
      if (right) DataCopyPad(dst[s + n - right], tmp[N + 1024], sides);
    }
    PipeBarrier<PIPE_ALL>();
  }
}
