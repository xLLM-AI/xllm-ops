/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Pack score columns for remote reads without changing BF16 values.
#pragma once
#include "mega_moe_ec_columns.h"
namespace {
// A single AIV stages 512 rows x 16 experts, gathering 16 consecutive column
// segments from the same UB block. All copies preserve the BF16 bit pattern.
CATLASS_DEVICE void ec3PackColumns(const EcArgs& p) {
  using namespace AscendC;
  constexpr uint32_t block = 16, rows = 512, experts = ::mega_moe_ec::kExperts;
  constexpr uint32_t bytes = block * rows * sizeof(half);
  const uint32_t pitch = ec3Pitch(p.rows);
  const uint32_t tiles = (p.rows + rows - 1) / rows;
  GlobalTensor<half> src, dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p.scores));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ec3Columns(p)));
  LocalTensor<half> in(TPosition::VECIN, 0, block * rows);
  LocalTensor<half> out(TPosition::VECOUT, bytes, block * rows);
  LocalTensor<int32_t> index(TPosition::VECCALC, 2 * bytes, rows);
  RouteIndices(index, int32_t(0), rows);
  PipeBarrier<PIPE_V>();
  Muls(index, index, int32_t(32), rows);
  PipeBarrier<PIPE_ALL>();
  for (uint32_t t = GetBlockIdx(); t < tiles * (experts / block);
       t += p.workers) {
    const uint32_t group = t / tiles * block, start = t % tiles * rows;
    const uint32_t count = RouteMin(rows, p.rows - start);
    const uint32_t extent = RouteMin(rows, pitch - start);
    DataCopyParams read{
        static_cast<uint16_t>(count), 1, experts / block - 1, 0};
    DataCopy(in, src[start * experts + group], read);
    if (count != extent) Duplicate(out, half(0), block * rows);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t col = 0; col < block; ++col) {
      Gather(out[col * rows],
             in,
             index.ReinterpretCast<uint32_t>(),
             col * uint32_t(sizeof(half)),
             count);
    }
    PipeBarrier<PIPE_ALL>();
    DataCopyParams write{block,
                         static_cast<uint16_t>(extent / block),
                         static_cast<uint16_t>((rows - extent) / block),
                         static_cast<uint16_t>((pitch - extent) / block)};
    DataCopy(dst[group * pitch + start], out, write);
    PipeBarrier<PIPE_ALL>();
  }
}

}  // namespace
