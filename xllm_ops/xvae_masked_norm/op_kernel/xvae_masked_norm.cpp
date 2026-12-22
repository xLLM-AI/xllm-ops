// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "kernel_operator.h"
using namespace AscendC;
using BF = bfloat16_t;
template <int C, int N>
class NormBlock {
  static constexpr int M = C * N;
  TBuf<TPosition::VECCALC> bytes;
  GlobalTensor<BF> src, dst;
  GlobalTensor<float> mask, g;

 public:
  __aicore__ inline void run(TPipe& pipe,
                             GM_ADDR history,
                             GM_ADDR x,
                             GM_ADDR y,
                             GM_ADDR gamma,
                             GM_ADDR m,
                             int t,
                             int hw,
                             int activation,
                             int offset) {
    pipe.InitBuffer(bytes, 8 * M + 4 * (8 * C + N * 3) + 64);
    src.SetGlobalBuffer((__gm__ BF*)x);
    dst.SetGlobalBuffer((__gm__ BF*)y);
    g.SetGlobalBuffer((__gm__ float*)gamma);
    mask.SetGlobalBuffer((__gm__ float*)m);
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
    const int count = 2 * C * hw;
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
    const int nt = (hw + N - 1) / N;
    for (int i = GetBlockIdx(); i < t * nt; i += GetBlockNum()) {
      const int d = i / nt, p = (i % nt) * N;
      const int np = (hw - p < N ? hw - p : N);
      const int pos = d * C * hw + p * 16;
      DataCopyParams args{(uint16_t)(C / 16),
                          (uint16_t)np,
                          (uint16_t)(hw - np),
                          (uint16_t)(N - np)};
      // DataCopyParams uses 16-bit strides in units of 32 bytes.
      if (hw - np > 65535) {
        for (int k = 0; k < C / 16; ++k) {
          DataCopy(a[k * N * 16], src[pos + k * hw * 16], np * 16);
        }
      } else {
        DataCopy(a, src[pos], args);
      }
      if (m != nullptr) {
        DataCopyExtParams para{1, (uint32_t)(np * 4), 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        DataCopyPad(mul, mask[p], para, pad);
      }
      PipeBarrier<PIPE_ALL>();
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
      if (m != nullptr) Mul(rs, rs, mul, N);
      PipeBarrier<PIPE_V>();
      for (int k = 0; k < C; k += 160) {
        for (int j = 0; j < N; j += 64) {
          auto row = f[k * N + j];
          Mul(row,
              row,
              rs[j],
              64,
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
              64,
              160,
              BinaryRepeatParams(1, 1, 0, N / 8, N / 8, 1));
        }
      }
      PipeBarrier<PIPE_V>();
      Cast(b, f, RoundMode::CAST_RINT, M);
      if (activation) {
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
      DataCopyParams rev{(uint16_t)(C / 16),
                         (uint16_t)np,
                         (uint16_t)(N - np),
                         (uint16_t)(hw - np)};
      if (hw - np > 65535) {
        for (int k = 0; k < C / 16; ++k) {
          DataCopy(
              dst[pos + offset * C * hw + k * hw * 16], a[k * N * 16], np * 16);
        }
      } else {
        DataCopy(dst[pos + offset * C * hw], a, rev);
      }
      PipeBarrier<PIPE_ALL>();
    }
  }
};
extern "C" __global__ __aicore__ void xvae_masked_norm(GM_ADDR x,
                                                       GM_ADDR gamma,
                                                       GM_ADDR m,
                                                       GM_ADDR history,
                                                       GM_ADDR y,
                                                       GM_ADDR workspace,
                                                       GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(data, tiling);
  const int c = data.c, t = data.t, h = data.h, w = data.w;
  const int hw = h * w, act = 1, offset = 2;
  if (!data.hasPrevious) m = nullptr;
  if (!data.hasHistory) history = nullptr;

  TPipe pipe;
  if (c == 160)
    NormBlock<160, 128>().run(
        pipe, history, x, y, gamma, m, t, hw, act, offset);
  else
    NormBlock<320, 64>().run(pipe, history, x, y, gamma, m, t, hw, act, offset);
}
