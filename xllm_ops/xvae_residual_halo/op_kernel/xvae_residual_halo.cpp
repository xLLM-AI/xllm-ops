// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "kernel_operator.h"
using namespace AscendC;
using BF = bfloat16_t;
template <int C, int N>
class ResidualHalo {
  static constexpr int M = C * N;
  TBuf<TPosition::VECCALC> bytes;
  GlobalTensor<BF> src, dst, skip, sum;
  GlobalTensor<float> g;

 public:
  __aicore__ inline void run(TPipe& pipe,
                             GM_ADDR history,
                             GM_ADDR x,
                             GM_ADDR y,
                             GM_ADDR prev,
                             GM_ADDR saved,
                             GM_ADDR gamma,
                             GM_ADDR lr,
                             GM_ADDR tb,
                             int t,
                             int h,
                             int w,
                             int r) {
    pipe.InitBuffer(bytes, 8 * M + 4 * (8 * C + N * 3) + 64);
    src.SetGlobalBuffer((__gm__ BF*)x);
    dst.SetGlobalBuffer((__gm__ BF*)y);
    skip.SetGlobalBuffer((__gm__ BF*)prev);
    sum.SetGlobalBuffer((__gm__ BF*)saved);
    g.SetGlobalBuffer((__gm__ float*)gamma);
    GlobalTensor<BF> edges, rows;
    edges.SetGlobalBuffer((__gm__ BF*)lr);
    rows.SetGlobalBuffer((__gm__ BF*)tb);
    const int hw = h * w, ph = h + 2 * r, pw = w + 2 * r;
    const int np = w / 2;
    auto a = bytes.Get<BF>();
    auto b = a[M];
    auto f = bytes.Get<float>()[M];
    auto acc = f[M];
    auto rs = acc[N];
    auto mul = rs[N];
    auto gg = mul[N];
    // The first two output planes are the previous chunk's causal context.
    // Reuse the normalization buffer before loading weights.
    GlobalTensor<BF> prior;
    if (history != nullptr) prior.SetGlobalBuffer((__gm__ BF*)history);
    const int count = 2 * C * ph * pw;
    for (int i = GetBlockIdx() * M; i < count; i += GetBlockNum() * M) {
      const int size = count - i < M ? count - i : M;
      if (history != nullptr) {
        DataCopy(a, prior[i], size);
      } else {
        Duplicate(
            a.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), size);
      }
      PipeBarrier<PIPE_ALL>();
      DataCopy(dst[i], a, size);
      PipeBarrier<PIPE_ALL>();
    }
    DataCopy(gg, g, C * 8);
    PipeBarrier<PIPE_ALL>();
    uint64_t inp[16], out[16];
#pragma unroll 16
    for (int j = 0; j < 16; j++) {
      inp[j] = a.GetPhyAddr() + j * 32;
      out[j] = b.GetPhyAddr() + j * (M / 8);
    }
    const int nt = h * 2;
    for (int i = GetBlockIdx(); i < t * nt; i += GetBlockNum()) {
      const int d = i / nt, p = (i % nt) * np, row = (i % nt) / 2, side = i % 2;
      const int pos = d * C * hw + p * 16;
      DataCopyParams args{(uint16_t)(C / 16),
                          (uint16_t)np,
                          (uint16_t)(hw - np),
                          (uint16_t)(N - np)};
      DataCopy(a, src[pos], args);
      PipeBarrier<PIPE_ALL>();
      if (prev != nullptr) {
        DataCopy(b, skip[pos], args);
        PipeBarrier<PIPE_ALL>();
        for (int j = 0; j < M; j += M / 2) {
          auto u = f;
          auto v = f[M / 2];
          Cast(u, a[j], RoundMode::CAST_NONE, M / 2);
          Cast(v, b[j], RoundMode::CAST_NONE, M / 2);
          PipeBarrier<PIPE_V>();
          Add(u, u, v, M / 2);
          PipeBarrier<PIPE_V>();
          Cast(a[j], u, RoundMode::CAST_RINT, M / 2);
          PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyParams save{(uint16_t)(C / 16),
                            (uint16_t)np,
                            (uint16_t)(N - np),
                            (uint16_t)(hw - np)};
        DataCopy(sum[pos], a, save);
        PipeBarrier<PIPE_ALL>();
      }
      TransDataTo5HD<uint16_t>(
          out, inp, TransDataTo5HDParams(false, false, M / 256, 1, 16));
      PipeBarrier<PIPE_V>();
      Cast(f, b, RoundMode::CAST_NONE, M);
      Duplicate(acc, 0.f, N);
      PipeBarrier<PIPE_V>();
      for (int k = 0; k < C / 16; k++) {
#pragma unroll 16
        for (int j = 0; j < 16; j++) {
          auto row = f[k * N + j * M / 16];
          MulAddDst(acc, row, row, N);
        }
      }
      Muls(acc, acc, 1.0f / C, N);
      Adds(acc, acc, 1.e-12f, N);
      Rsqrt(rs, acc, N);

      PipeBarrier<PIPE_V>();
      for (int k = 0; k < C; k += 160) {
        for (int j = 0; j < N; j += 64) {
          auto row = f[k * N + j];
          Mul(row,
              row,
              rs[j],
              N < 64 ? 32 : 64,
              160,
              BinaryRepeatParams(1, 1, 1, N / 8, N / 8, 0));
        }
      }
      PipeBarrier<PIPE_V>();
      for (int k = 0; k < C; k += 160) {
        for (int j = 0; j < N; j += 64) {
          auto row = f[k * N + j];
          Mul(row,
              row,
              gg[k * 8],
              N < 64 ? 32 : 64,
              160,
              BinaryRepeatParams(1, 1, 0, N / 8, N / 8, 1));
        }
      }
      PipeBarrier<PIPE_V>();
      Cast(b, f, RoundMode::CAST_RINT, M);
      {
        PipeBarrier<PIPE_V>();
        Cast(f, b, RoundMode::CAST_NONE, M);
        for (int j = 0; j < M; j += 1024) {
          auto z = f[j];
          auto tmp = bytes.Get<float>();
          Muls(tmp, z, -1.f, 1024);
          Exp(tmp, tmp, 1024);
          Adds(tmp, tmp, 1.f, 1024);
          Div(z, z, tmp, 1024);
        }
        PipeBarrier<PIPE_V>();
        Cast(b, f, RoundMode::CAST_RINT, M);
      }
      PipeBarrier<PIPE_V>();
      TransDataTo5HD<uint16_t>(
          inp, out, TransDataTo5HDParams(false, false, M / 256, 16, 1));
      PipeBarrier<PIPE_ALL>();

      // Each tile owns half a spatial row and all channels. Leave history and
      // the outer rim free.
      const int base =
          (d + 2) * C * ph * pw + ((row + r) * pw + r + side * np) * 16;
      if (ph * pw - np > 65535) {
        for (int k = 0; k < C / 16; ++k) {
          DataCopy(dst[base + k * ph * pw * 16], a[k * N * 16], np * 16);
        }
      } else {
        DataCopy(dst[base],
                 a,
                 DataCopyParams{C / 16,
                                (uint16_t)np,
                                (uint16_t)(N - np),
                                (uint16_t)(ph * pw - np)});
      }
      int edgePos = (side * t + d) * C * h * r + row * r * 16;
      DataCopy(
          edges[edgePos],
          a[side * (np - r) * 16],
          DataCopyParams{
              C / 16, (uint16_t)r, (uint16_t)(N - r), (uint16_t)(h * r - r)});
      if (row < r || row >= h - r) {
        int bottom = (row >= h - r ? 1 : 0);
        int rowPos = (bottom * t + d) * C * w * r +
                     ((row - bottom * (h - r)) * w + side * np) * 16;
        DataCopy(rows[rowPos],
                 a,
                 DataCopyParams{C / 16,
                                (uint16_t)np,
                                (uint16_t)(N - np),
                                (uint16_t)(w * r - np)});
      }
      PipeBarrier<PIPE_ALL>();
    }
  }
};
extern "C" __global__ __aicore__ void xvae_residual_halo(GM_ADDR x,
                                                         GM_ADDR gamma,
                                                         GM_ADDR prev,
                                                         GM_ADDR history,
                                                         GM_ADDR y,
                                                         GM_ADDR saved,
                                                         GM_ADDR lr,
                                                         GM_ADDR tb,
                                                         GM_ADDR workspace,
                                                         GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(data, tiling);
  const int c = data.c, t = data.t, h = data.h, w = data.w;
  const int r = data.r;
  if (!data.hasPrevious) prev = nullptr;
  if (!data.hasHistory) history = nullptr;

  TPipe pipe;
  if (c == 160)
    ResidualHalo<160, 128>().run(
        pipe, history, x, y, prev, saved, gamma, lr, tb, t, h, w, r);
  else if (c == 640)
    ResidualHalo<640, 32>().run(
        pipe, history, x, y, prev, saved, gamma, lr, tb, t, h, w, r);
  else
    ResidualHalo<320, 64>().run(
        pipe, history, x, y, prev, saved, gamma, lr, tb, t, h, w, r);
}
