/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "joyo_moe_common.h"

namespace {

// Two consecutive L1 loads form one K chunk. Each stripe pair rotates
// the chunk order in opposite directions before the natural-order tail.
constexpr uint32_t kRouterTileRows = 128;
constexpr uint32_t kRouterTileK = 256;
constexpr uint32_t kRouterChunkK = 2 * kRouterTileK;
constexpr uint32_t kRouterChunks = ::joyo::kHidden / kRouterChunkK;
constexpr uint32_t kRotatedStripes = 2 * (kRouterChunks - 1);
static_assert(::joyo::kHidden % kRouterChunkK == 0 && kRouterChunks > 0);

using RouterBase = Gemm::Tile::TileCopy<Arch::AtlasA2, Row, Weight, Row, void>;
template <class Copy, int32_t KStride = 1>
struct LoadTileRouterChunk {
  Copy copy;
  uint32_t count = 0, stripeIndex = 0;

  template <class DstLayout, class SrcLayout>
  CATLASS_DEVICE void operator()(AscendC::LocalTensor<bfloat16_t> dst,
                                 AscendC::GlobalTensor<bfloat16_t> const& src,
                                 DstLayout const& dl,
                                 SrcLayout const& sl) {
    const uint32_t chunk = (count++ % (2 * kRouterChunks)) / 2;
    uint32_t actual = chunk;
    if (stripeIndex < kRotatedStripes) {
      const uint32_t offset =
          (stripeIndex & 1) ? kRouterChunks - 1 - chunk : chunk;
      actual = (stripeIndex / 2 + offset) % kRouterChunks;
    }
    const int32_t delta =
        (int32_t(actual) - int32_t(chunk)) * int32_t(kRouterChunkK) * KStride;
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

using TileRouterBlock =
    Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>,
                           GemmShape<kRouterTileRows, 64, kRouterTileK>,
                           GemmShape<kRouterTileRows, 64, 64>,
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
                                                  uint32_t workers,
                                                  uint32_t rows) {
  using namespace AscendC;
  constexpr uint32_t k = ::joyo::kHidden, n = ::joyo::kExperts;
  if (rows == 0 || rows > ::joyo::kMaxRows || workers == 0) return;
  if constexpr (g_coreType == AscendC::AIC) {
    GlobalTensor<bfloat16_t> a, b, c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scores));
    Arch::Resource<Arch::AtlasA2> resource;
    TileRouter block(resource);
    // Match the per-rank BF16 projection in xLLM. K accumulation order
    // matters when two tokens tie at the expert-choice cutoff. The last
    // pair of stripes uses natural K order, including the partial tile.
    const uint32_t tiles = (rows + kRouterTileRows - 1) / kRouterTileRows;
    const uint32_t cores = GetBlockNum();
    if (cores == 0) return;
    const uint32_t tilesPerStripe = (tiles + cores - 1) / cores;
    const uint32_t stripes = (tiles + tilesPerStripe - 1) / tilesPerStripe;
    for (uint32_t task = GetBlockIdx(); task < tiles; task += cores) {
      uint32_t stripe = task / tilesPerStripe;
      block.stripe(stripe + 2 < stripes ? stripe : kRotatedStripes);
      uint32_t row = task * kRouterTileRows;
      uint32_t m = rows - row < kRouterTileRows ? rows - row : kRouterTileRows;
      block(a[row * k],
            layout::RowMajor(rows, k),
            b,
            weightLayout(k, n),
            c[row * n],
            layout::RowMajor(rows, n),
            GemmCoord(m, n, k));
    }
  } else {
    copyRowsWithPitch<k>(x, published, rows, k, k, workers);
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
    uint32_t workers,
    uint32_t rows) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  ProjectRouterAndPublishTokens(x, weight, scores, published, workers, rows);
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
      x, weight, scores, published, t.workers, t.rows);
}
#endif
