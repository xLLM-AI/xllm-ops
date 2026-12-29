/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once
#include <type_traits>

namespace {
// CATLASS MmadAtlasA2Preload<true,true> starts the K loop at the
// physical core ID. Keep the baseline swizzle and core for every tile,
// even if the current stripe cuts the old GEMM into several pieces.
// x and y point at row begin of this slice. For routed GEMMs, each
// baseline window of p.tile rows restarted its swizzle independently.
template <bool Wide>
CATLASS_DEVICE void overlapProjectSlice(TileResource& res, GM_ADDR x, GM_ADDR w,
                                        GM_ADDR y, uint32_t begin,
                                        uint32_t rows, uint32_t total,
                                        uint32_t window, uint32_t n,
                                        uint32_t k, bool splitFirst = false) {
  using Order =
      std::conditional_t<Wide, Gemm::Block::GemmIdentityBlockSwizzle<8, 1>,
                         Gemm::Block::GemmIdentityBlockSwizzle<5, 0>>;
  constexpr uint32_t tm = Wide ? 128 : 256, tn = Wide ? 256 : 128;
  using Compute = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Preload<true, true>,
                                        GemmShape<tm, tn, 256>,
                                        GemmShape<tm, tn, 64>, Row, Weight, Row>;
  struct Tile {
    GemmCoord shape;
    int64_t a, b, c;
  };
  AscendC::GlobalTensor<bfloat16_t> a, b, c;
  a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
  b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w));
  c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y));
  auto la = layout::RowMajor(rows, k);
  auto lb = weightLayout(k, n);
  auto lc = layout::RowMajor(rows, n);
  Compute block(res);
  Tile queued{GemmCoord(0, 0, 0), 0, 0, 0};
  bool first = true, pending = false;
  const uint32_t end = begin + rows;
  for (uint32_t base = begin / window * window; base < end; base += window) {
    const uint32_t m = RouteMin(window, total - base);
    Order order(GemmCoord(m, n, k), MakeCoord(tm, tn));
    uint32_t firstTask = AscendC::GetBlockIdx(), limit = order.GetCoreLoops();
    // EP48 splits only the first window, exactly at a complete swizzle group.
    // Skip whole groups without changing which core owns a surviving tile.
    const uint32_t stride = AscendC::GetBlockNum();
    if (splitFirst && base == 0 && rows < m) {
      const uint32_t cut = ((begin ? begin : rows) / tm) * (n / tn);
      if (begin)
        firstTask += (cut + stride - 1 - firstTask) / stride * stride;
      else
        limit = cut;
    }
    for (uint32_t task = firstTask; task < limit; task += stride) {
      auto coord = order.GetBlockCoord(task);
      const uint32_t row = base + uint32_t(coord.m()) * tm;
      if (row >= end || row + tm <= begin) continue;
      const uint32_t left = row < begin ? begin : row;
      const uint32_t right = RouteMin(end, RouteMin(row + tm, base + m));
      const uint32_t col = uint32_t(coord.n()) * tn;
      Tile next{
          GemmCoord(right - left, RouteMin(tn, n - col), k),
          int64_t(left - begin) * k, lb.GetOffset(MatrixCoord(0, col)),
          int64_t(left - begin) * n + col};
      if (pending) {
        block(a[queued.a], la, b[queued.b], lb, c[queued.c], lc, a[next.a],
              b[next.b], queued.shape, next.shape, first, true);
        first = false;
      }
      queued = next;
      pending = true;
    }
  }
  if (pending)
    block(a[queued.a], la, b[queued.b], lb, c[queued.c], lc, a[queued.a],
          b[queued.b], queued.shape, queued.shape, first, false);
  AscendC::PipeBarrier<PIPE_ALL>();
}
}  // namespace
