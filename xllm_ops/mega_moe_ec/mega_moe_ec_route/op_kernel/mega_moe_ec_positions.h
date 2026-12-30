/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 按专家和 token 所属卡划分槽位表，每个分片在 UB 中独占构造后一次写回。

#pragma once

#include "mega_moe_ec_indices.h"

namespace {
CATLASS_DEVICE void BuildPositions(GM_ADDR ids,
                                   GM_ADDR window,
                                   uint32_t ep,
                                   uint32_t rows,
                                   uint32_t stride,
                                   uint32_t capacity,
                                   uint32_t workers) {
  using namespace AscendC;
  constexpr uint32_t tile = 16384;
  constexpr uint32_t batch = 8192;
  constexpr uint32_t repeat = 256 / sizeof(float);
  constexpr uint32_t maskBytes = batch / 8;
  constexpr uint32_t maskBase = (tile + 3 * batch) * sizeof(int32_t);
  static_assert(maskBase + 2 * maskBytes <= 192 * 1024);
  GlobalTensor<int32_t> input, table;
  input.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ids));
  table.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(window));
  LocalTensor<int32_t> output(TPosition::VECOUT, 0, tile);
  LocalTensor<int32_t> relative(
      TPosition::VECIN, tile * sizeof(int32_t), batch);
  LocalTensor<int32_t> index(
      TPosition::VECCALC, (tile + batch) * sizeof(int32_t), batch);
  LocalTensor<int32_t> picked(
      TPosition::VECCALC, (tile + 2 * batch) * sizeof(int32_t), batch);
  auto keys = picked.ReinterpretCast<float>();
  LocalTensor<uint8_t> lower(TPosition::VECCALC, maskBase, maskBytes);
  LocalTensor<uint8_t> upper(
      TPosition::VECCALC, maskBase + maskBytes, maskBytes);

  RouteIndices(index, int32_t(0), batch);
  PipeBarrier<PIPE_V>();

  const uint32_t tiles = (stride + tile - 1) / tile;
  for (uint32_t task = GetBlockIdx(); task < ::mega_moe_ec::kExperts * tiles;
       task += workers) {
    const uint32_t slice = task / tiles;
    const uint32_t start = task % tiles * tile;
    const uint32_t expert = slice / ep;
    const uint32_t first = (slice % ep) * rows + start;
    const uint32_t valid = rows - start < tile ? rows - start : tile;
    const uint32_t extent = stride - start < tile ? stride - start : tile;
    Duplicate(output, int32_t(0), extent);
    for (uint32_t pos = 0; pos < capacity; pos += batch) {
      const uint32_t count = capacity - pos < batch ? capacity - pos : batch;
      const uint32_t base = expert * capacity + pos;
      const uint32_t aligned = (count + repeat - 1) / repeat * repeat;
      DataCopyExtParams copy{1, count * uint32_t(sizeof(int32_t)), 0, 0, 0};
      DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
      DataCopyPad(relative, input[base], copy, pad);
      SetFlag<HardEvent::MTE2_V>(0);
      WaitFlag<HardEvent::MTE2_V>(0);
      // Subtract before casting so global IDs above 2^24 remain distinct
      // at both boundaries. Compares needs complete 256-byte repeats.
      Adds(relative, relative, -static_cast<int32_t>(first), count);
      if (aligned != count) Duplicate(keys[aligned - repeat], -1.0f, repeat);
      PipeBarrier<PIPE_V>();
      Cast(keys, relative, RoundMode::CAST_ROUND, count);
      PipeBarrier<PIPE_V>();
      Compares(lower, keys, 0.0f, CMPMODE::GE, aligned);
      Compares(upper,
               keys,
               static_cast<float>(static_cast<int32_t>(valid)),
               CMPMODE::LT,
               aligned);
      PipeBarrier<PIPE_V>();
      And(lower.ReinterpretCast<uint16_t>(),
          lower.ReinterpretCast<uint16_t>(),
          upper.ReinterpretCast<uint16_t>(),
          aligned / 16);
      PipeBarrier<PIPE_V>();
      // Only selected positions require scalar work. Gather the original
      // indices, so the address is independent of the order of the hits.
      uint64_t hits = 0;
      GatherMask(picked,
                 index,
                 lower.ReinterpretCast<uint32_t>(),
                 true,
                 count,
                 {1, 1, 8, 8},
                 hits);
      SetFlag<HardEvent::V_S>(0);
      WaitFlag<HardEvent::V_S>(0);
      for (uint32_t j = 0; j < hits; ++j) {
        const uint32_t i = picked.GetValue(j);
        output.SetValue(relative.GetValue(i), base + i + 1);
      }
      SetFlag<HardEvent::S_MTE2>(0);
      WaitFlag<HardEvent::S_MTE2>(0);
    }
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopy(table[slice * stride + start], output, extent);
    SetFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(0);
  }
  PipeBarrier<PIPE_ALL>();
}
}  // namespace
