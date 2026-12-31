// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "kernel_operator.h"
using namespace AscendC;
using BF = bfloat16_t;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
inline constexpr MicroAPI::CastTrait up = {MicroAPI::RegLayout::ZERO,
                                           MicroAPI::SatMode::UNKNOWN,
                                           MicroAPI::MaskMergeMode::ZEROING,
                                           RoundMode::CAST_RINT};
inline constexpr MicroAPI::CastTrait down = {MicroAPI::RegLayout::ZERO,
                                             MicroAPI::SatMode::NO_SAT,
                                             MicroAPI::MaskMergeMode::ZEROING,
                                             RoundMode::CAST_RINT};
#endif
// BF16 channel RMSNorm (same serial reduction as RmsNormChannels SMALL_C)
// and SiLU on the rounded BF16 result, without a full GM intermediate.
template <int Channels, int Positions>
__aicore__ inline void Activate(GM_ADDR x, GM_ADDR gamma, GM_ADDR y, int n) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  constexpr int chunk = 2048;
  constexpr int size = Channels * Positions;
  constexpr int base = size / 2;
  pipe.InitBuffer(buf,
                  size * 2 + (2 * chunk + 2 * Positions + 2 * Channels) * 4);
  auto data = buf.Get<BF>();
  auto z = buf.Get<float>()[base];
  auto aux = z[chunk];
  auto acc = aux[chunk];
  auto inv = acc[Positions];
  auto g = inv[Positions];
  auto gammaLocal = data[2 * (base + 2 * chunk + 2 * Positions + Channels)];
  GlobalTensor<BF> in, weights, out;
  in.SetGlobalBuffer((__gm__ BF*)x);
  weights.SetGlobalBuffer((__gm__ BF*)gamma);
  out.SetGlobalBuffer((__gm__ BF*)y);
  DataCopy(gammaLocal, weights, Channels);
  PipeBarrier<PIPE_ALL>();
  Cast(g, gammaLocal, RoundMode::CAST_NONE, Channels);
  SetFlag<HardEvent::V_S>(EVENT_ID7);
  WaitFlag<HardEvent::V_S>(EVENT_ID7);
  for (int start = GetBlockIdx() * Positions; start < n;
       start += GetBlockNum() * Positions) {
    const int len = (n - start < Positions) ? n - start : Positions;
    const int stride = (len + 15) / 16 * 16;
    const DataCopyExtParams read{Channels,
                                 static_cast<uint32_t>(2 * len),
                                 static_cast<uint32_t>(2 * (n - len)),
                                 0,
                                 0};
    const DataCopyPadExtParams<BF> pad{false, 0, 0, 0};
    DataCopyPad(data, in[start], read, pad);
    PipeBarrier<PIPE_ALL>();
    Duplicate(acc, 0.0f, len);
    for (int i = 0; i < Channels; i++) {
      Cast(z, data[i * stride], RoundMode::CAST_NONE, len);
      MulAddDst(acc, z, z, len);
    }
    Muls(acc, acc, 1.f / Channels, len);
    Adds(acc, acc, 1.e-12f, len);
    Rsqrt<float, DEFAULT_RSQRT_CONFIG>(inv, acc, len);
    if ((stride % 64) == 0) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
      __local_mem__ BF* rows = (__local_mem__ BF*)data.GetPhyAddr();
      __local_mem__ float* scales = (__local_mem__ float*)g.GetPhyAddr();
      __local_mem__ float* reciprocal = (__local_mem__ float*)inv.GetPhyAddr();
      uint16_t groups = stride / 64;
      PipeBarrier<PIPE_V>();
      __VEC_SCOPE__ {
        MicroAPI::RegTensor<BF> raw, rounded, dst;
        MicroAPI::RegTensor<float> input, value, normal, scale, inverse, den,
            ex, silu;
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        for (uint16_t i = 0; i < static_cast<uint16_t>(Channels); i++) {
          MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(
              scale, scales + i);
          for (uint16_t j = 0; j < groups; j++) {
            MicroAPI::DataCopy<float>(inverse, reciprocal + j * 64);
            MicroAPI::DataCopy<BF, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                raw, rows + i * stride + j * 64);
            MicroAPI::Cast<float, BF, up>(input, raw, mask);
            MicroAPI::Mul(normal, input, inverse, mask);
            MicroAPI::Mul(value, normal, scale, mask);
            MicroAPI::Cast<BF, float, down>(rounded, value, mask);
            MicroAPI::Cast<float, BF, up>(input, rounded, mask);
            MicroAPI::Muls(value, input, -1.0f, mask);
            MicroAPI::Exp(ex, value, mask);
            MicroAPI::Adds(den, ex, 1.0f, mask);
            MicroAPI::Div(silu, input, den, mask);
            MicroAPI::Cast<BF, float, down>(dst, silu, mask);
            MicroAPI::DataCopy<BF, MicroAPI::StoreDist::DIST_PACK_B32>(
                rows + i * stride + j * 64, dst, mask);
          }
        }
      }
#endif
    } else {
      for (int i = 0; i < Channels; i++) {
        const float factor = g.GetValue(i);
        Cast(z, data[i * stride], RoundMode::CAST_NONE, len);
        Mul(z, z, inv, len);
        Muls(z, z, factor, len);
        Cast(data[i * stride], z, RoundMode::CAST_RINT, len);
      }
      PipeBarrier<PIPE_V>();
      for (int k = 0; k < Channels * stride; k += chunk) {
        const int count =
            (Channels * stride - k < chunk) ? Channels * stride - k : chunk;
        Cast(z, data[k], RoundMode::CAST_NONE, count);
        Muls(aux, z, -1.f, count);
        Exp(aux, aux, count);
        Adds(aux, aux, 1.f, count);
        Div(aux, z, aux, count);
        Cast(data[k], aux, RoundMode::CAST_RINT, count);
      }
    }
    PipeBarrier<PIPE_ALL>();
    const DataCopyExtParams write{Channels,
                                  static_cast<uint32_t>(2 * len),
                                  0,
                                  static_cast<uint32_t>(2 * (n - len)),
                                  0};
    DataCopyPad(out[start], data, write);
    PipeBarrier<PIPE_ALL>();
  }
}
extern "C" __global__ __aicore__ void xvae_rms_norm_silu(GM_ADDR x,
                                                         GM_ADDR gamma,
                                                         GM_ADDR y,
                                                         GM_ADDR workspace,
                                                         GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(data, tiling);
  if (data.channels == 160) {
    Activate<160, 512>(x, gamma, y, data.positions);
  } else {
    Activate<320, 256>(x, gamma, y, data.positions);
  }
}
