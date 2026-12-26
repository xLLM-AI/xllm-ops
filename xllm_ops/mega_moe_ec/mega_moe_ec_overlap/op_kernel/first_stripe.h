/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once
namespace {
CATLASS_DEVICE bool firstStripeEnabled(const EcArgs& p) {
  return p.ep == ::mega_moe_ec::kExperts && p.world == p.ep;
}

CATLASS_DEVICE uint32_t firstStripeRows(uint32_t width) {
  // Each segment starts at a whole group of five 256-row tiles.
  return width >= 3840 ? 2560 : width >= 2560 ? 1280 : width;
}

CATLASS_DEVICE uint32_t firstStripeCount(uint32_t m, uint32_t head,
                                         uint32_t window) {
  return (m + window - 1) / window + (head < RouteMin(m, window) ? 1u : 0u);
}

CATLASS_DEVICE ExpertStripe splitStripeAt(uint32_t m, uint32_t head,
                                          uint32_t window, uint32_t index) {
  const uint32_t width = RouteMin(m, window);
  if (index == 0) {
    return {0, 0, head};
  }
  if (head < width) {
    if (index == 1) {
      return {0, head, width - head};
    }
    --index;
  }
  const uint32_t start = index * window;
  if (start >= m) {
    return {0, 0, 0};
  }
  return {0, start, RouteMin(window, m - start)};
}

CATLASS_DEVICE void firstStripeProject(const EcArgs& p, TileResource& res,
                                       GM_ADDR x, GM_ADDR w, GM_ADDR y,
                                       uint32_t begin, uint32_t rows,
                                       uint32_t total, uint32_t window,
                                       uint32_t n, uint32_t k) {
  const uint32_t width = RouteMin(total, window);
  if (!firstStripeEnabled(p) || begin >= window || rows == width) {
    overlapProjectSlice<false>(res, x, w, y, begin, rows, total, window, n, k);
    return;
  }
  // Keep the original full-window swizzle, including its direction in
  // odd groups. Only the GM row origins are relative to this segment.
  using Projection = TallProjection<true>;
  using Order = Gemm::Block::GemmIdentityBlockSwizzle<5, 0>;
  Order order(GemmCoord(width, n, k), MakeCoord(256u, 128u));
  const uint32_t cut = ((begin ? begin : rows) / 256) * (n / 128);
  const uint32_t low = begin ? cut : 0;
  const uint32_t high = begin ? order.GetCoreLoops() : cut;
  const uint32_t stride = AscendC::GetBlockNum();
  uint32_t first = low / stride * stride + AscendC::GetBlockIdx();
  if (first < low) {
    first += stride;
  }
  if (first >= high) {
    return;
  }

  AscendC::GlobalTensor<bfloat16_t> a, b, c;
  a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
  b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w));
  c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y));
  auto la = layout::RowMajor(rows, k);
  auto lb = weightLayout<true>(k, n);
  auto lc = layout::RowMajor(rows, n);
  Projection::Compute block(res);
  Projection::Tile current{GemmCoord(0, 0, 0), 0, 0, 0};
  for (uint32_t task = first; task < high; task += stride) {
    const auto coord = order.GetBlockCoord(task);
    const uint32_t row = uint32_t(coord.m()) * 256 - begin;
    const uint32_t col = uint32_t(coord.n()) * 128;
    Projection::Tile next{order.GetActualBlockShape(coord), int64_t(row) * k,
                          lb.GetOffset(MatrixCoord(0, col)),
                          int64_t(row) * n + col};
    if (task != first) {
      block(a[current.a], la, b[current.b], lb, c[current.c], lc, a[next.a],
            b[next.b], current.shape, next.shape, task == first + stride, true);
    }
    current = next;
  }
  block(a[current.a], la, b[current.b], lb, c[current.c], lc, a[current.a],
        b[current.b], current.shape, current.shape, first + stride >= high,
        false);
  AscendC::PipeBarrier<PIPE_ALL>();
}
}  // namespace
