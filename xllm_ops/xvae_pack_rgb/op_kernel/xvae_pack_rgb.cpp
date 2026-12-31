// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "kernel_operator.h"
using namespace AscendC;
using BF = bfloat16_t;
template <int W>
__aicore__ inline void packed_rgb(GM_ADDR x,
                                  GM_ADDR y,
                                  GM_ADDR idx,
                                  int rows,
                                  int width) {
  const int stride = W ? W : width;

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, 80 * 1024);
  GlobalTensor<BF> src;
  GlobalTensor<uint8_t> dst;
  GlobalTensor<uint32_t> table;
  src.SetGlobalBuffer((__gm__ BF*)x);
  dst.SetGlobalBuffer((__gm__ uint8_t*)y);
  table.SetGlobalBuffer((__gm__ uint32_t*)idx);
  const int L = stride * 12;
  auto in = buf.Get<BF>();
  auto order = in[stride * 16];
  auto ix = buf.Get<uint32_t>()[4096];
  auto f = buf.Get<float>()[8192];
  auto rounded = f[L];
  auto p = buf.Get<half>()[28672];
  auto z = buf.Get<uint8_t>()[65536];
  DataCopy(ix, table, L);
  PipeBarrier<PIPE_ALL>();
  for (int i = GetBlockIdx(); i < rows; i += GetBlockNum()) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    // Read one row from each NCDHW plane into the common gather buffer.
    DataCopyPad(
        in,
        src[i * stride],
        DataCopyExtParams{
            12, uint32_t(stride * 2), uint32_t((rows - 1) * stride * 2), 0, 0},
        DataCopyPadExtParams<BF>{false, 0, 0, 0});
#else
    DataCopy(in, src[i * stride * 16], stride * 16);
#endif
    PipeBarrier<PIPE_ALL>();
    Gather(order.ReinterpretCast<uint16_t>(),
           in.ReinterpretCast<uint16_t>(),
           ix,
           0,
           L);
    PipeBarrier<PIPE_V>();
    Cast(f, order, RoundMode::CAST_NONE, L);
    Muls(f, f, 0.5f, L);
    Adds(f, f, 0.5f, L);
    Maxs(f, f, 0.f, L);
    Mins(f, f, 1.f, L);
    Muls(f, f, 255.f, L);
    PipeBarrier<PIPE_V>();
    Cast(rounded, f, RoundMode::CAST_TRUNC, L);
    PipeBarrier<PIPE_V>();
    Cast(p, rounded, RoundMode::CAST_NONE, L);
    PipeBarrier<PIPE_V>();
    Cast(z, p, RoundMode::CAST_TRUNC, L);
    PipeBarrier<PIPE_ALL>();
    DataCopy(dst[i * L], z, L);
    PipeBarrier<PIPE_ALL>();
  }
}

extern "C" __global__ __aicore__ void xvae_pack_rgb(GM_ADDR x,
                                                    GM_ADDR indices,
                                                    GM_ADDR rgb,
                                                    GM_ADDR workspace,
                                                    GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(data, tiling);
  if (data.width == 240) {
    packed_rgb<240>(x, rgb, indices, data.rows, 240);
  } else if (data.width == 120) {
    packed_rgb<120>(x, rgb, indices, data.rows, 120);
  } else {
    packed_rgb<0>(x, rgb, indices, data.rows, data.width);
  }
}
