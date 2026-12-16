/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "joyo_moe_common.h"

namespace {

using RouterBase = Gemm::Tile::TileCopy<Arch::AtlasA2, Row, Weight, Row, void>;
// This rank's first M tile need not start on a global K-order boundary.
// The caller sets the global stripe separately for every intersecting span.
template <class Copy, int32_t KStride = 1>
struct LoadTileRouterChunk {
  Copy copy;
  uint32_t count = 0, stripeIndex = 0;

  template <class DstLayout, class SrcLayout>
  CATLASS_DEVICE void operator()(AscendC::LocalTensor<bfloat16_t> dst,
                                 AscendC::GlobalTensor<bfloat16_t> const& src,
                                 DstLayout const& dl,
                                 SrcLayout const& sl) {
    const uint32_t chunk = (count++ % 24) / 2;
    uint32_t actual = chunk;
    if (stripeIndex < 22) {
      actual = (stripeIndex & 1) ? (stripeIndex / 2 + 11 - chunk) % 12
                                 : (stripeIndex / 2 + chunk) % 12;
    }
    const int32_t delta = (int32_t(actual) - int32_t(chunk)) * 512 * KStride;
    AscendC::GlobalTensor<bfloat16_t> ordered;
    ordered.SetGlobalBuffer(src.GetPhyAddr(0) + delta);
    copy(dst, ordered, dl, sl);
  }
};

struct TileRouterCopies : RouterBase {
  using CopyGmToL1A = LoadTileRouterChunk<RouterBase::CopyGmToL1A>;
  using CopyGmToL1B =
      LoadTileRouterChunk<RouterBase::CopyGmToL1B, weightKStride>;
};

// Local router projection uses the global 10496-row stripe number. The first
// and last tiles on a rank can be partial. Never cross a stripe in one tile.
using TileRouterBlock = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>,
                                               GemmShape<128, 64, 256>,
                                               GemmShape<128, 64, 64>,
                                               Row,
                                               Weight,
                                               Row,
                                               void,
                                               TileRouterCopies>;
struct TileRouter : TileRouterBlock {
  CATLASS_DEVICE TileRouter(Arch::Resource<Arch::AtlasA2>& res)
      : TileRouterBlock(res) {}
  CATLASS_DEVICE void stripe(uint32_t n) {
    copyGmToL1A.stripeIndex = n;
    copyGmToL1B.stripeIndex = n;
  }
};

// The router and metadata stages share a stream. X is published past the
// expert bank, so the following exchanges cannot overwrite it.
CATLASS_DEVICE void ProjectRouterAndPublishTokens(GM_ADDR x,
                                                  GM_ADDR weight,
                                                  GM_ADDR scores,
                                                  GM_ADDR published,
                                                  uint32_t rank,
                                                  uint32_t workers) {
  using namespace AscendC;
  constexpr uint32_t rows = 15620, k = 6144, n = 48;
  if constexpr (g_coreType == AscendC::AIC) {
    GlobalTensor<bfloat16_t> a, b, c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scores));
    Arch::Resource<Arch::AtlasA2> resource;
    TileRouter block(resource);
    const uint32_t base = rank * rows;
    uint32_t task = GetBlockIdx();
    for (uint32_t begin = 0; begin < rows;) {
      uint32_t stripe = (base + begin) / 10496;
      uint32_t stop = (stripe + 1) * 10496 - base;
      if (stop > rows || stripe >= 22) stop = rows;
      block.stripe(stripe);
      uint32_t tiles = (stop - begin + 127) / 128;
      for (; task < tiles; task += GetBlockNum()) {
        uint32_t row = begin + task * 128;
        uint32_t m = stop - row < 128 ? stop - row : 128;
        block(a[row * k],
              layout::RowMajor(rows, k),
              b,
              weightLayout(k, n),
              c[row * n],
              layout::RowMajor(rows, n),
              GemmCoord(m, n, k));
      }
      task -= tiles;
      begin = stop;
    }
  } else {
    copyRowsWithPitch<6144>(x, published, rows, k, k, workers);
  }
  AscendC::PipeBarrier<PIPE_ALL>();
}

}  // namespace

#ifdef JOYO_DIRECT_LAUNCH
extern "C" __global__ __aicore__ void joyo_project_router_and_publish_tokens(
    GM_ADDR x,
    GM_ADDR weight,
    GM_ADDR scores,
    GM_ADDR published,
    uint32_t rank,
    uint32_t workers) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  ProjectRouterAndPublishTokens(x, weight, scores, published, rank, workers);
}
#else
extern "C" __global__ __aicore__ void joyo_moe_router(GM_ADDR x,
                                                      GM_ADDR weight,
                                                      GM_ADDR scores,
                                                      GM_ADDR published,
                                                      GM_ADDR workspace,
                                                      GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  GET_TILING_DATA(t, tiling);
  (void)workspace;
  ProjectRouterAndPublishTokens(
      x, weight, scores, published, t.rank, t.workers);
}
#endif
