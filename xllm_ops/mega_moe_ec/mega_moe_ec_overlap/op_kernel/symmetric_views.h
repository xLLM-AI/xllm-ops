/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once
#include "aggregate_rows.h"

namespace {
CATLASS_DEVICE void overlapPack(const EcArgs& p) {
  using namespace AscendC;
  constexpr uint32_t block = 16, experts = ::mega_moe_ec::kExperts;
  uint32_t rows = 256;
  while (rows > 16 &&
         (experts / block) * ((p.rows + rows - 1) / rows) < p.workers)
    rows /= 2;
  const uint32_t bytes = block * rows * sizeof(half);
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
    DataCopyParams read{static_cast<uint16_t>(count), 1, experts / block - 1,
                        0};
    DataCopy(in, src[start * experts + group], read);
    if (count != extent) Duplicate(out, half(0), block * rows);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t col = 0; col < block; ++col) {
      Gather(out[col * rows], in, index.ReinterpretCast<uint32_t>(),
             col * uint32_t(sizeof(half)), count);
    }
    PipeBarrier<PIPE_ALL>();
    DataCopyParams write{block, static_cast<uint16_t>(extent / block),
                         static_cast<uint16_t>((rows - extent) / block),
                         static_cast<uint16_t>((pitch - extent) / block)};
    DataCopy(dst[group * pitch + start], out, write);
    PipeBarrier<PIPE_ALL>();
  }
}

// Move int32 slots as raw pairs of 16-bit words, slicing only this owner
// from each expert rank. The team rank determines columns; the absolute
// rank determines the MTE remote address.
CATLASS_DEVICE void overlapGatherHostSlots(const EcArgs& p) {
  using namespace AscendC;
  constexpr uint32_t maxTile = 8192;
  const uint32_t hostBase = ec3HostBase(p), owner = p.rank - hostBase;
  const uint32_t words = 2 * p.stride;
  // Split each owner into nearly equal contiguous chunks, keeping
  // 16-word transfer alignment. Size the ring for this rank's work.
  const uint32_t tiles = (words + maxTile - 1) / maxTile;
  const uint32_t tile = ((words + tiles - 1) / tiles + 15) & ~15u;
  const uint32_t units = tiles * ::mega_moe_ec::kExperts;
  const uint32_t depth = units > p.workers ? 2 : 1;
  GlobalTensor<bfloat16_t> src, dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.positions));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.peers));
  LocalTensor<bfloat16_t> buf(TPosition::VECIN, 0, depth * tile);
  layout::RowMajor line(1, tile);
  Ec3Get get;
  for (uint32_t j = 0; j < depth; ++j) SetFlag<HardEvent::MTE3_MTE2>(j);
  uint32_t slot = 0;
  for (uint32_t i = GetBlockIdx(); i < units; i += p.workers) {
    const uint32_t peer = (owner + i % p.ep) % p.ep;
    const uint32_t chunk = i / p.ep;
    const uint32_t e = chunk / tiles;
    const uint32_t start = (chunk % tiles) * tile;
    const uint32_t left = words - start;
    const uint32_t source = (e * p.ep + owner) * words + start;
    const uint32_t target =
        (peer * (::mega_moe_ec::kExperts / p.ep) + e) * words + start;
    WaitFlag<HardEvent::MTE3_MTE2>(slot);
    get(dst[target], line, src[source], line,
        MatrixCoord(1, left < tile ? left : tile), buf[slot * tile], slot,
        hostBase + peer);
    SetFlag<HardEvent::MTE3_MTE2>(slot);
    slot = (slot + 1) % depth;
  }
  for (uint32_t i = 0; i < depth; ++i) WaitFlag<HardEvent::MTE3_MTE2>(i);
  PipeBarrier<PIPE_ALL>();
}
}  // namespace
