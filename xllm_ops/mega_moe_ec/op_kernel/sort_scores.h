/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once
#if CATLASS_ARCH == 3510
#include "arch35/sort_vf.h"
#endif

namespace {
CATLASS_DEVICE uint32_t overlapSortWidth(const EcArgs& p) {
  const uint32_t elements = p.ep * ec3Pitch(p.rows);
  const uint32_t local = ec_dims::kExperts / p.ep;
  uint32_t width = 2048;
  while (width > 256 && local * ((elements + width - 1) / width) < p.workers)
    width /= 2;
  return width;
}

CATLASS_DEVICE void overlapSortColumns(const EcArgs& p, uint32_t padded,
                                       uint32_t tile, uint32_t end) {
  using namespace AscendC;
  constexpr uint32_t bytes = 2048 * sizeof(float);
  const uint32_t pitch = ec3Pitch(p.rows);
  const uint32_t local = ec_dims::kExperts / p.ep;
  const uint32_t first = p.rank * local;
  const uint32_t tiles = padded / tile;
  GlobalTensor<bfloat16_t> src;
  GlobalTensor<float> offsets, dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ec3Columns(p)));
  offsets.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.offsets));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.scratch));
  LocalTensor<float> pairs(TPosition::VECOUT, 0, 2 * tile);
  LocalTensor<float> tmp(TPosition::VECCALC, 2 * bytes, 4 * tile);
  LocalTensor<int32_t> index(TPosition::VECCALC, 6 * bytes, tile);
  LocalTensor<float> values(TPosition::VECCALC, 7 * bytes, tile);
  LocalTensor<float> bands(TPosition::VECIN, 8 * bytes, tile);
  LocalTensor<bfloat16_t> raw(TPosition::VECIN, 9 * bytes, tile);
  for (uint32_t t = GetBlockIdx(); t < end; t += p.workers) {
    const uint32_t e = first + t / tiles;
    const uint32_t begin = t % tiles * tile;
    Duplicate(bands, 1.0e30f, tile);
    Duplicate(raw.ReinterpretCast<half>(), half(0), tile);
    Duplicate(index, int32_t(0), tile);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t j = 0; j < tile;) {
      const uint32_t peer = (begin + j) / pitch;
      const uint32_t row = (begin + j) % pitch;
      const uint32_t global = peer * p.rows + row;
      if (peer >= p.ep || global >= p.tokens) break;
      const uint32_t len = RouteMin(pitch - row, tile - j);
      const uint32_t n =
          RouteMin(RouteMin(p.rows - row, len), p.tokens - global);
      const uint64_t source = e * pitch + row;
      WindowGet{p.peerTable}.read(raw[j], src[source], peer, len);
      DataCopyExtParams read{1, n * 4, 0, 0, 0};
      DataCopyPadExtParams<float> pad{
          true, 0, static_cast<uint8_t>((8 - n % 8) % 8), 1.0e30f};
      DataCopyPad(bands[j], offsets[global], read, pad);
      RouteIndices(index[j], static_cast<int32_t>(global), len);
      PipeBarrier<PIPE_ALL>();
      // Don't sort arbitrary SP padding (including NaN) as a real key.
      if (n != len) {
        const uint32_t aligned = ec3Pitch(n);
        if (aligned < len) {
          Duplicate(raw.ReinterpretCast<half>()[j + aligned], half(0),
                    len - aligned);
        }
        for (uint32_t k = n; k < aligned; ++k)
          raw.ReinterpretCast<half>().SetValue(j + k, half(0));
        PipeBarrier<PIPE_ALL>();
      }
      j += len;
    }
#if CATLASS_ARCH == 3510
    ec950::sortKeys(raw, bands, values, tile);
#else
    Cast(values, raw, RoundMode::CAST_NONE, tile);
    PipeBarrier<PIPE_V>();
    Muls(values, values, -1.0f, tile);
    PipeBarrier<PIPE_V>();
    Exp(values, values, tile);
    PipeBarrier<PIPE_V>();
    Adds(values, values, 1.0f, tile);
    Duplicate(tmp, 1.0f, tile);
    PipeBarrier<PIPE_V>();
    Div(values, tmp, values, tile);
    PipeBarrier<PIPE_V>();
    Sub(values, values, bands, tile);
#endif
    PipeBarrier<PIPE_V>();
    Sort<float, true>(pairs, values, index.ReinterpretCast<uint32_t>(), tmp,
                      tile / 32);
    PipeBarrier<PIPE_ALL>();
    DataCopy(dst[t * tile * 2], pairs, tile * 2);
    PipeBarrier<PIPE_ALL>();
  }
}

}  // namespace
