/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

namespace {
// kept_columns consists of a prefix of each sample in the sorted array.
// Copy consecutive runs, never reading the padding or the next expert.
CATLASS_DEVICE void overlapSelectRouteIds(GM_ADDR bank, GM_ADDR columns,
                                          GM_ADDR ids, uint32_t local,
                                          uint32_t padded, uint32_t tokens,
                                          uint32_t capacity, uint32_t workers) {
  using namespace AscendC;
  uint32_t block = 1024;
  while (block > 32 && local * ((capacity + block - 1) / block) < workers)
    block /= 2;
  const uint32_t bytes = block * 4;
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
    // Round interior boundaries down to a 32-byte GM block. A cross-
    // expert block belongs to one worker, including any short tail.
    const uint32_t next = task + 1;
    uint32_t cursor = (task / tiles * capacity + task % tiles * block) & ~7u;
    const uint32_t end =
        next == local * tiles
            ? local * capacity
            : (next / tiles * capacity + next % tiles * block) & ~7u;
    while (cursor < end) {
      const uint32_t expert = cursor / capacity;
      const uint32_t start = cursor % capacity;
      const uint32_t count =
          RouteMin(RouteMin(block, capacity - start), end - cursor);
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
          DataCopyPad(input, pairs[(expert * padded + uint32_t(col)) * 2], read,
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
      cursor += count;
    }
  }
}
}  // namespace
