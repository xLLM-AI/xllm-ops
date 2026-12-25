/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

namespace {
CATLASS_DEVICE uint32_t overlapSortWidth(const EcArgs& p) {
  const uint32_t elements = p.world * ec3Pitch(p.rows);
  const uint32_t local = ::mega_moe_ec::kExperts / p.ep;
  uint32_t width = 2048;
  while (width > 256 && local * ((elements + width - 1) / width) < p.workers)
    width /= 2;
  return width;
}

// Only the shared path changes width. The routed path remains 4096.
CATLASS_DEVICE void overlapSharedAct(GM_ADDR input, GM_ADDR output,
                                     uint32_t rows, uint32_t width,
                                     uint32_t workers) {
  using namespace AscendC;
  constexpr uint32_t tileWidth = 2048, bytes = tileWidth * 2;
  GlobalTensor<bfloat16_t> src, dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
  LocalTensor<bfloat16_t> inputs(TPosition::VECIN, 0, 4 * tileWidth);
  LocalTensor<bfloat16_t> outputs(TPosition::VECOUT, 4 * bytes, 2 * tileWidth);
  LocalTensor<float> gate(TPosition::VECCALC, 6 * bytes, tileWidth);
  LocalTensor<float> up(TPosition::VECCALC, 8 * bytes, tileWidth);
  LocalTensor<float> denom(TPosition::VECCALC, 10 * bytes, tileWidth);
  const uint32_t cols = width / tileWidth;
  for (uint32_t j = 0; j < 2; ++j) {
    SetFlag<HardEvent::V_MTE2>(j);
    SetFlag<HardEvent::MTE3_V>(j);
  }
  uint32_t j = 0;
  for (uint32_t i = GetBlockIdx(); i < rows * cols; i += workers) {
    auto a = inputs[j * 2 * tileWidth];
    auto b = inputs[(j * 2 + 1) * tileWidth];
    auto out = outputs[j * tileWidth];
    const uint64_t offset =
        uint64_t(i / cols) * width * 2 + i % cols * tileWidth;
    WaitFlag<HardEvent::V_MTE2>(j);
    DataCopy(a, src[offset], tileWidth);
    DataCopy(b, src[offset + width], tileWidth);
    SetFlag<HardEvent::MTE2_V>(j);
    WaitFlag<HardEvent::MTE2_V>(j);
    Cast(gate, a, RoundMode::CAST_NONE, tileWidth);
    Cast(up, b, RoundMode::CAST_NONE, tileWidth);
    SetFlag<HardEvent::V_MTE2>(j);
    PipeBarrier<PIPE_V>();
    Muls(denom, gate, -1.0f, tileWidth);
    PipeBarrier<PIPE_V>();
    Exp(denom, denom, tileWidth);
    PipeBarrier<PIPE_V>();
    Adds(denom, denom, 1.0f, tileWidth);
    PipeBarrier<PIPE_V>();
    Div(gate, gate, denom, tileWidth);
    PipeBarrier<PIPE_V>();
    Mul(gate, gate, up, tileWidth);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE3_V>(j);
    Cast(out, gate, RoundMode::CAST_RINT, tileWidth);
    SetFlag<HardEvent::V_MTE3>(j);
    WaitFlag<HardEvent::V_MTE3>(j);
    DataCopy(dst[uint64_t(i) * tileWidth], out, tileWidth);
    SetFlag<HardEvent::MTE3_V>(j);
    PipeBarrier<PIPE_V>();
    j ^= 1;
  }
  for (uint32_t slot = 0; slot < 2; ++slot) {
    WaitFlag<HardEvent::V_MTE2>(slot);
    WaitFlag<HardEvent::MTE3_V>(slot);
  }
  PipeBarrier<PIPE_ALL>();
}

CATLASS_DEVICE void overlapSortColumns(const EcArgs& p, uint32_t padded,
                                       uint32_t start, uint32_t end,
                                       bool prefetch) {
  using namespace AscendC;
  // Space at the largest supported T keeps index, bands and raw above
  // the 48 KiB activation region even for T=256.
  const uint32_t tile = overlapSortWidth(p);
  constexpr uint32_t bytes = 2048 * sizeof(float);
  const uint32_t pitch = ec3Pitch(p.rows);
  const uint32_t local = ::mega_moe_ec::kExperts / p.ep;
  const uint32_t first = (p.rank % p.ep) * local;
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
  // Live prefetch starts at 6*bytes (96 KiB or 48 KiB), exactly
  // where the shared SwiGLU scratch ends. Sort reuses the low UB
  // only after the activation stores have drained.
  for (uint32_t t = start + GetBlockIdx(); t < end; t += p.workers) {
    if (prefetch || t >= p.workers) {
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
        if (peer >= p.world || global >= p.tokens) break;
        const uint32_t len = RouteMin(pitch - row, tile - j);
        const uint32_t n =
            RouteMin(RouteMin(p.rows - row, len), p.tokens - global);
        auto line =
            tla::MakeLayout(tla::MakeShape(1u, len), tla::MakeStride(len, 1u));
        auto ub = tla::MakeTensor(raw[j], line, Arch::PositionUB{});
        uint64_t source = e * pitch + row;
        auto gm = tla::MakeTensor(src[source], line, Arch::PositionGM{});
        Catccos::Comm::Tile::TileRemoteCopyShmemToLocalUb<
            Arch::AtlasA2, decltype(ub), decltype(gm)>
            get;
        get(ub, gm, peer, 0);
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
    }
    if (prefetch) break;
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
    PipeBarrier<PIPE_V>();
    Sort<float, true>(pairs, values, index.ReinterpretCast<uint32_t>(), tmp,
                      tile / 32);
    PipeBarrier<PIPE_ALL>();
    DataCopy(dst[t * tile * 2], pairs, tile * 2);
    PipeBarrier<PIPE_ALL>();
  }
}

}  // namespace
