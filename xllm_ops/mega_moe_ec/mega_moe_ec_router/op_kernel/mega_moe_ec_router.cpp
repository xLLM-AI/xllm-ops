/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 用 AIC 计算本卡 token 对所有专家的路由分数，同时用 AIV 发布输入供各卡读取。

#include "mega_moe_ec_common.h"

namespace {

// Two consecutive L1 loads form one K chunk. Each stripe pair rotates
// the chunk order in opposite directions before the natural-order tail.
constexpr uint32_t kRouterTileRows = 128;
constexpr uint32_t kRouterTileK = 256;
constexpr uint32_t kRouterChunkK = 2 * kRouterTileK;
constexpr uint32_t kRouterChunks = ::mega_moe_ec::kHidden / kRouterChunkK;
constexpr uint32_t kRotatedStripes = 2 * (kRouterChunks - 1);
static_assert(::mega_moe_ec::kHidden % kRouterChunkK == 0 && kRouterChunks > 0);

template <bool Nz>
using RouterBase =
    Gemm::Tile::TileCopy<Arch::AtlasA2, Row, Weight<Nz>, Row, void>;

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

template <bool Nz>
struct TileRouterCopies : RouterBase<Nz> {
  using CopyGmToL1A = LoadTileRouterChunk<typename RouterBase<Nz>::CopyGmToL1A>;
  using CopyGmToL1B = LoadTileRouterChunk<typename RouterBase<Nz>::CopyGmToL1B,
                                          Nz ? ::mega_moe_ec::kBlock : 1>;
};

template <bool Nz>
using TileRouterBlock =
    Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>,
                           GemmShape<kRouterTileRows, 64, kRouterTileK>,
                           GemmShape<kRouterTileRows, 64, 64>,
                           Row,
                           Weight<Nz>,
                           Row,
                           void,
                           TileRouterCopies<Nz>>;

template <bool Nz>
struct TileRouter : TileRouterBlock<Nz> {
  CATLASS_DEVICE TileRouter(Arch::Resource<Arch::AtlasA2>& res)
      : TileRouterBlock<Nz>(res) {}
  CATLASS_DEVICE void stripe(uint32_t n) {
    this->copyGmToL1A.stripeIndex = n;
    this->copyGmToL1B.stripeIndex = n;
  }
};

// The router and metadata stages share a stream. X is published past the
// expert bank, so the following exchanges cannot overwrite it.
template <bool Nz>
CATLASS_DEVICE void ProjectRouterAndPublishTokens(GM_ADDR x,
                                                  GM_ADDR weight,
                                                  GM_ADDR scores,
                                                  GM_ADDR published,
                                                  uint32_t workers,
                                                  uint32_t rows) {
  using namespace AscendC;
  constexpr uint32_t k = ::mega_moe_ec::kHidden, n = ::mega_moe_ec::kExperts;
  if (rows == 0 || rows > ::mega_moe_ec::kMaxRows || workers == 0) return;
  if constexpr (g_coreType == AscendC::AIC) {
    GlobalTensor<bfloat16_t> a, b, c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scores));
    Arch::Resource<Arch::AtlasA2> resource;
    TileRouter<Nz> block(resource);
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
            weightLayout<Nz>(k, n),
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

extern "C" __global__ __aicore__ void mega_moe_ec_router(GM_ADDR x,
                                                         GM_ADDR weight,
                                                         GM_ADDR scores,
                                                         GM_ADDR published,
                                                         GM_ADDR workspace,
                                                         GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  GET_TILING_DATA(t, tiling);
  (void)workspace;
  if (TILING_KEY_IS(0)) {
    ProjectRouterAndPublishTokens<false>(
        x, weight, scores, published, t.workers, t.rows);
  } else if (TILING_KEY_IS(1)) {
    ProjectRouterAndPublishTokens<true>(
        x, weight, scores, published, t.workers, t.rows);
  }
}
