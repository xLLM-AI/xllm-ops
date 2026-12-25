/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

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
                                        uint32_t k) {
  using Projection =
      std::conditional_t<Wide, WideProjection<true>, TallProjection<true>>;
  using Order =
      std::conditional_t<Wide, Gemm::Block::GemmIdentityBlockSwizzle<8, 1>,
                         Gemm::Block::GemmIdentityBlockSwizzle<5, 0>>;
  constexpr uint32_t tm = Wide ? 128 : 256, tn = Wide ? 256 : 128;
  if (begin % window == 0 && rows == RouteMin(window, total - begin)) {
    projectRows<Projection>(res, x, w, y, rows, n, k);
    return;
  }
  AscendC::GlobalTensor<bfloat16_t> a, b, c;
  a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
  b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w));
  c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y));
  auto la = layout::RowMajor(rows, k);
  auto lb = weightLayout<true>(k, n);
  auto lc = layout::RowMajor(rows, n);
  typename Projection::Compute block(res);
  typename Projection::Tile queued{GemmCoord(0, 0, 0), 0, 0, 0};
  bool first = true, pending = false;
  const uint32_t end = begin + rows;
  for (uint32_t base = begin / window * window; base < end; base += window) {
    const uint32_t m = RouteMin(window, total - base);
    Order order(GemmCoord(m, n, k), MakeCoord(tm, tn));
    const uint32_t limit = order.GetCoreLoops();
    for (uint32_t task = AscendC::GetBlockIdx(); task < limit;
         task += AscendC::GetBlockNum()) {
      auto coord = order.GetBlockCoord(task);
      const uint32_t row = base + uint32_t(coord.m()) * tm;
      if (row >= end || row + tm <= begin) continue;
      const uint32_t left = row < begin ? begin : row;
      const uint32_t right = RouteMin(end, RouteMin(row + tm, base + m));
      const uint32_t col = uint32_t(coord.n()) * tn;
      typename Projection::Tile next{
          GemmCoord(right - left, RouteMin(tn, n - col), k),
          int64_t(left - begin) * k, lb.GetOffset(MatrixCoord(0, col)),
          int64_t(left - begin) * n + col};
      if (pending)
        block(a[queued.a], la, b[queued.b], lb, c[queued.c], lc, a[next.a],
              b[next.b], queued.shape, next.shape, first, true);
      if (pending) first = false;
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
