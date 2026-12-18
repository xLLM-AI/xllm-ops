/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 只排序本卡拥有的专家。用原始 token 顺序稳定归并，保持重复分数处的选择边界。
#pragma once

#include "mega_moe_ec_indices.h"
#include "mega_moe_ec_route_workspace.h"

namespace {

CATLASS_DEVICE uint32_t RouteAligned(uint32_t tokens) {
  constexpr uint32_t tile = ::mega_moe_ec::kRouteTile;
  return (tokens + tile - 1) / tile * tile;
}

CATLASS_DEVICE uint32_t RouteMin(uint32_t a, uint32_t b) {
  return a < b ? a : b;
}

// The router emits [token,48]. Stage only the 32-byte block containing
// this expert. Reuse the staging area for the sort after extracting logits.
CATLASS_DEVICE void SortRouteTiles(GM_ADDR scores,
                                   GM_ADDR offsets,
                                   GM_ADDR bank,
                                   uint32_t first,
                                   uint32_t local,
                                   uint32_t tokens,
                                   uint32_t padded,
                                   uint32_t workers) {
  using namespace AscendC;
  constexpr uint32_t tile = ::mega_moe_ec::kRouteTile;
  constexpr uint32_t experts = ::mega_moe_ec::kExperts;
  constexpr uint32_t chunk = tile / 2;
  constexpr uint32_t bytes = tile * sizeof(float);
  GlobalTensor<half> src;
  GlobalTensor<float> bias, dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(scores));
  bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(offsets));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bank));
  LocalTensor<half> block(TPosition::VECIN, 0, chunk * 16);
  LocalTensor<float> pairs(TPosition::VECOUT, 0, 2 * tile);
  LocalTensor<float> tmp(TPosition::VECCALC, 2 * bytes, 4 * tile);
  LocalTensor<int32_t> indices(TPosition::VECCALC, 6 * bytes, tile);
  LocalTensor<float> values(TPosition::VECCALC, 7 * bytes, tile);
  LocalTensor<float> bands(TPosition::VECIN, 8 * bytes, tile);
  LocalTensor<half> packed(TPosition::VECCALC, 9 * bytes, tile);
  const uint32_t tiles = padded / tile;
  for (uint32_t i = GetBlockIdx(); i < local * tiles; i += workers) {
    const uint32_t expert = first + i / tiles;
    const uint32_t begin = i % tiles * tile;
    const uint32_t n = RouteMin(tile, tokens - begin);
    RouteIndices(indices, int32_t(0), chunk);
    PipeBarrier<PIPE_V>();
    Muls(indices, indices, int32_t(32), chunk);
    PipeBarrier<PIPE_V>();
    Adds(indices, indices, int32_t(2 * (expert % 16)), chunk);
    if (n < tile) {
      Duplicate(packed, half(0), tile);
      Duplicate(bands, 1.0e30f, tile);
    }
    PipeBarrier<PIPE_ALL>();
    DataCopyExtParams readBias{1, n * 4, 0, 0, 0};
    DataCopyPadExtParams<float> pad{
        true, 0, static_cast<uint8_t>((8 - n % 8) % 8), 1.0e30f};
    DataCopyPad(bands, bias[begin], readBias, pad);
    for (uint32_t j = 0; j < n; j += chunk) {
      const uint32_t count = RouteMin(chunk, n - j);
      DataCopyParams lines{
          static_cast<uint16_t>(count), 1, experts / 16 - 1, 0};
      DataCopy(block, src[(begin + j) * experts + expert / 16 * 16], lines);
      PipeBarrier<PIPE_ALL>();
      Gather(packed[j], block, indices.ReinterpretCast<uint32_t>(), 0, count);
      PipeBarrier<PIPE_ALL>();
    }
    Cast(values,
         packed.ReinterpretCast<bfloat16_t>(),
         RoundMode::CAST_NONE,
         tile);
    RouteIndices(indices, static_cast<int32_t>(begin), tile);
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
    Sort<float, true>(
        pairs, values, indices.ReinterpretCast<uint32_t>(), tmp, tile / 32);
    PipeBarrier<PIPE_ALL>();
    DataCopy(dst[i * tile * 2], pairs, tile * 2);
    PipeBarrier<PIPE_ALL>();
  }
}

// A hardware merge suspends as soon as one input runs out. Advance each
// stream by its own consumption, compacting the remaining streams in input
// order. Unaligned stream heads and tails require exact byte transfers.
CATLASS_DEVICE void MergeRouteRuns(GM_ADDR bank,
                                   GM_ADDR scratch,
                                   uint32_t local,
                                   uint32_t padded,
                                   uint32_t width,
                                   uint32_t workers) {
  using namespace AscendC;
  constexpr uint32_t page = 2048;
  GlobalTensor<float> src, dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bank));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch));
  LocalTensor<float> in(TPosition::VECIN, 0, 8 * page);
  LocalTensor<float> out(TPosition::VECOUT, 32 * page, 8 * page);
  const uint32_t groups = (padded + 4 * width - 1) / (4 * width);
  for (uint32_t task = GetBlockIdx(); task < local * groups; task += workers) {
    const uint32_t start = task % groups * 4 * width;
    const uint32_t end = RouteMin(padded, start + 4 * width);
    const uint32_t base = task / groups * padded;
    uint32_t heads[4], limits[4];
    for (uint32_t j = 0; j < 4; ++j) {
      heads[j] = RouteMin(end, start + j * width);
      limits[j] = RouteMin(end, start + (j + 1) * width);
    }
    uint32_t pos = start;
    while (pos < end) {
      uint16_t sizes[4] = {}, consumed[4] = {};
      uint32_t lanes[4] = {}, active = 0;
      for (uint32_t j = 0; j < 4; ++j) {
        if (heads[j] == limits[j]) continue;
        const uint32_t count = RouteMin(page, limits[j] - heads[j]);
        sizes[active] = static_cast<uint16_t>(count);
        lanes[active] = j;
        DataCopyExtParams params{1, count * 8, 0, 0, 0};
        DataCopyPad(in[active * page * 2],
                    src[(base + heads[j]) * 2],
                    params,
                    DataCopyPadExtParams<float>{});
        ++active;
      }
      PipeBarrier<PIPE_ALL>();
      if (active > 1) {
        MrgSortSrcList<float> list(
            in, in[page * 2], in[page * 4], in[page * 6]);
        MrgSort4Info info(
            sizes, true, static_cast<uint16_t>((1U << active) - 1), 1);
        MrgSort<float>(out, list, info);
        GetMrgSortResult(consumed[0], consumed[1], consumed[2], consumed[3]);
      } else {
        consumed[0] = sizes[0];
      }
      uint32_t count = 0;
      for (uint32_t j = 0; j < active; ++j) {
        heads[lanes[j]] += consumed[j];
        count += consumed[j];
      }
      PipeBarrier<PIPE_ALL>();
      DataCopyExtParams write{1, count * 8, 0, 0, 0};
      DataCopyPad(dst[(base + pos) * 2], active > 1 ? out : in, write);
      PipeBarrier<PIPE_ALL>();
      pos += count;
    }
  }
}

// kept_columns consists of a prefix of each sample in the sorted array.
// Copy consecutive runs, never reading the padding or the next expert.
CATLASS_DEVICE void SelectRouteIds(GM_ADDR bank,
                                   GM_ADDR columns,
                                   GM_ADDR ids,
                                   uint32_t local,
                                   uint32_t padded,
                                   uint32_t tokens,
                                   uint32_t capacity,
                                   uint32_t workers) {
  using namespace AscendC;
  constexpr uint32_t block = 1024;
  constexpr uint32_t bytes = block * 4;
  GlobalTensor<int32_t> pairs, dst;
  GlobalTensor<int64_t> keep;
  pairs.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bank));
  keep.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(columns));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ids));
  LocalTensor<int64_t> cols(TPosition::VECIN, 0, block);
  LocalTensor<int32_t> input(TPosition::VECIN, 2 * bytes, 2 * block);
  LocalTensor<int32_t> result(TPosition::VECOUT, 4 * bytes, block);
  LocalTensor<int32_t> index(TPosition::VECCALC, 5 * bytes, block);
  RouteIndices(index, int32_t(0), block);
  PipeBarrier<PIPE_V>();
  Muls(index, index, int32_t(8), block);
  PipeBarrier<PIPE_V>();
  Adds(index, index, int32_t(4), block);
  PipeBarrier<PIPE_ALL>();
  const uint32_t tiles = (capacity + block - 1) / block;
  for (uint32_t task = GetBlockIdx(); task < local * tiles; task += workers) {
    const uint32_t expert = task / tiles;
    const uint32_t start = task % tiles * block;
    const uint32_t count = RouteMin(block, capacity - start);
    DataCopyExtParams readCols{1, count * 8, 0, 0, 0};
    DataCopyPad(cols, keep[start], readCols, DataCopyPadExtParams<int64_t>{});
    PipeBarrier<PIPE_ALL>();
    uint32_t j = 0;
    while (j < count) {
      const int64_t col = cols.GetValue(j);
      uint32_t run = 1;
      if (col >= 0 && col < tokens) {
        while (j + run < count && col + run < tokens &&
               cols.GetValue(j + run) == col + run) {
          ++run;
        }
        DataCopyExtParams read{1, run * 8, 0, 0, 0};
        DataCopyPad(input,
                    pairs[(expert * padded + uint32_t(col)) * 2],
                    read,
                    DataCopyPadExtParams<int32_t>{});
        PipeBarrier<PIPE_ALL>();
        Gather(result, input, index.ReinterpretCast<uint32_t>(), 0, run);
      } else {
        Duplicate(result, int32_t(0), run);
      }
      PipeBarrier<PIPE_ALL>();
      DataCopyExtParams write{1, run * 4, 0, 0, 0};
      DataCopyPad(dst[expert * capacity + start + j], result, write);
      PipeBarrier<PIPE_ALL>();
      j += run;
    }
  }
}
}  // namespace
