/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

namespace {
// Optional, finite FP32 keys only. Keep all original sort and merge
// groups. This variant incurs scalar GM reads to split large groups.
// Signed zeros compare equal. Ties prefer the original lower input lane,
// as required by the MrgSort contract and the ordered active-lane list.
CATLASS_DEVICE uint32_t overlapOrderedKey(uint32_t bits) {
  if ((bits & 0x7fffffffu) == 0) bits = 0;
  return (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
}

// Remove exactly k items from a stable four-way merge. For r nonempty
// lanes choose q=max(1,floor(k/r)). Among their q-th records (or last
// record if shorter), consume through the highest ranked probe. At most
// q-1 records from any other lane can precede this probe. Thus the prefix
// removed belongs to the first k, including the q==1 case. Continue on
// the remaining suffixes. This never imposes a secondary sort on IDs.
CATLASS_DEVICE void overlapMergePrefix(AscendC::GlobalTensor<uint32_t>& bits,
                                       uint32_t base, uint32_t* heads,
                                       const uint32_t* limits, uint32_t k) {
  while (k != 0) {
    uint32_t active = 0;
    for (uint32_t j = 0; j < 4; ++j) active += heads[j] < limits[j] ? 1u : 0u;
    uint32_t q = k < active ? 1u : k / active;
    uint32_t best = 0, take = 0, winner = 0;
    for (uint32_t j = 0; j < 4; ++j) {
      if (heads[j] == limits[j]) continue;
      const uint32_t n = RouteMin(q, limits[j] - heads[j]);
      const uint32_t key =
          overlapOrderedKey(bits.GetValue((base + heads[j] + n - 1) * 2));
      if (take == 0 || key > best) {
        best = key;
        winner = j;
        take = n;
      }
    }
    heads[winner] += take;
    k -= take;
  }
}

CATLASS_DEVICE void overlapMergeRouteRuns(GM_ADDR bank, GM_ADDR scratch,
                                          uint32_t local, uint32_t padded,
                                          uint32_t width, uint32_t workers) {
  using namespace AscendC;
  constexpr uint32_t page = 2048;
  GlobalTensor<float> src, dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bank));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch));
  LocalTensor<float> in(TPosition::VECIN, 0, 8 * page);
  LocalTensor<float> out(TPosition::VECOUT, 32 * page, 8 * page);
  // Assign power-of-two output pages to independent workers. The
  // Both minimum spans guarantee 32-byte aligned ownership.
  constexpr uint32_t minSpan = 512;
  uint32_t span = width * 4;
  while (span > minSpan && local * ((padded + span - 1) / span) < workers)
    span >>= 1;
  const uint32_t perExpert = (padded + span - 1) / span;
  GlobalTensor<uint32_t> bits;
  bits.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(bank));
  // Bank addresses alternate across levels. A scalar load may otherwise
  // observe a key cached before the next-to-last vector write.
  ec3InvalidateGm();
  for (uint32_t task = GetBlockIdx(); task < local * perExpert;
       task += workers) {
    const uint32_t first = task % perExpert * span;
    const uint32_t start = first / (4 * width) * (4 * width);
    const uint32_t end = RouteMin(padded, start + 4 * width);
    const uint32_t base = task / perExpert * padded;
    const uint32_t stop = RouteMin(end, first + span);
    uint32_t heads[4], limits[4];
    for (uint32_t j = 0; j < 4; ++j) {
      heads[j] = RouteMin(end, start + j * width);
      limits[j] = RouteMin(end, start + (j + 1) * width);
    }
    if (first != start)
      overlapMergePrefix(bits, base, heads, limits, first - start);
    uint32_t pos = first;
    while (pos < stop) {
      uint16_t sizes[4] = {}, consumed[4] = {};
      uint32_t lanes[4] = {}, active = 0;
      for (uint32_t j = 0; j < 4; ++j) {
        if (heads[j] == limits[j]) continue;
        const uint32_t count =
            RouteMin(RouteMin(page, stop - pos), limits[j] - heads[j]);
        sizes[active] = static_cast<uint16_t>(count);
        lanes[active] = j;
        DataCopyExtParams params{1, count * 8, 0, 0, 0};
        DataCopyPad(in[active * page * 2], src[(base + heads[j]) * 2], params,
                    DataCopyPadExtParams<float>{});
        ++active;
      }
      PipeBarrier<PIPE_ALL>();
      if (active > 1) {
        MrgSortSrcList<float> list(in, in[page * 2], in[page * 4],
                                   in[page * 6]);
        MrgSort4Info info(sizes, true,
                          static_cast<uint16_t>((1U << active) - 1), 1);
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
      // A final hardware merge may produce records past our boundary.
      // Write only this worker's interval; the next worker finds its own
      // heads independently from the unmodified input bank.
      count = RouteMin(count, stop - pos);
      DataCopyExtParams write{1, count * 8, 0, 0, 0};
      DataCopyPad(dst[(base + pos) * 2], active > 1 ? out : in, write);
      PipeBarrier<PIPE_ALL>();
      pos += count;
    }
  }
}

}  // namespace
