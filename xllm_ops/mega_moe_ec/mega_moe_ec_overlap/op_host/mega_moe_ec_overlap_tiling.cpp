/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Validate the request before entering any collective and size local scratch.
#include "mega_moe_ec_overlap_tiling.h"
#include "../../common/mega_moe_ec_world_tiling.h"
namespace optiling {
namespace {
using namespace ec_world;
ge::graphStatus TilingFunc(gert::TilingContext* c) {
  if (!c || !c->GetPlatformInfo() || !c->GetAttrs()) return ge::GRAPH_FAILED;
  const auto* syncPtr = c->GetAttrs()->GetAttrPointer<int64_t>(0);
  if (!syncPtr) return ge::GRAPH_FAILED;
  const int64_t sync = *syncPtr;
  const auto* weight_nzPtr = c->GetAttrs()->GetAttrPointer<int64_t>(1);
  if (!weight_nzPtr) return ge::GRAPH_FAILED;
  const int64_t weight_nz = *weight_nzPtr;
  const auto* rankPtr = c->GetAttrs()->GetAttrPointer<int64_t>(2);
  if (!rankPtr) return ge::GRAPH_FAILED;
  const int64_t rank = *rankPtr;
  const auto* team = c->GetAttrs()->GetAttrPointer<int64_t>(3);
  const auto* scalePtr = c->GetAttrs()->GetAttrPointer<float>(4);
  if (!team || *team < 0 || *team > INT32_MAX || !scalePtr || weight_nz != 1)
    return ge::GRAPH_FAILED;
  constexpr int64_t edp = 1;
  const int64_t rows = Dim(c, 0, 0);
  if (sync <= 0 || rows <= 0 || rows > kMaxRows) return ge::GRAPH_FAILED;
  const int64_t pitch = (rows + kBlock - 1) / kBlock * kBlock;
  const int64_t local = Dim(c, 4, 0), tokens = Dim(c, 2, 1),
                capacity = Dim(c, 3, 0), width = Dim(c, 6, 0) / 2;
  const float scale = *scalePtr;
  if (local <= 0 || kExperts % local || tokens <= 0 || tokens > INT32_MAX ||
      capacity <= 0 || capacity > tokens || width <= 0 ||
      width > kMaxSharedWidth)
    return ge::GRAPH_FAILED;
  const int64_t ep = kExperts / local, world = ep * edp;
  WorldLayout plan{};
  if ((ep != 16 && ep != 48) || rank < 0 || rank >= world ||
      !PlanWorld(
          {uint32_t(ep), kExperts, kHidden, kIntermediate, uint32_t(width),
           uint32_t(tokens), uint32_t(capacity), uint32_t(capacity), scale},
          edp, plan) ||
      plan.rows != rows)
    return ge::GRAPH_FAILED;
  const int64_t stride = plan.stride;
  const uint32_t tile = plan.tile;
  if (!Matches(c->GetInputShape(0), c->GetInputDesc(0), ge::DT_BF16,
               {rows, kHidden}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetInputShape(1), c->GetInputDesc(1), ge::DT_BF16,
               {kExperts, kHidden}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetInputShape(2), c->GetInputDesc(2), ge::DT_FLOAT,
               {1, tokens}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetInputShape(3), c->GetInputDesc(3), ge::DT_INT64,
               {capacity}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetInputShape(4), c->GetInputDesc(4), ge::DT_BF16,
               {local, 2 * kIntermediate, kHidden}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetInputShape(5), c->GetInputDesc(5), ge::DT_BF16,
               {local, kHidden, kIntermediate}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetInputShape(6), c->GetInputDesc(6), ge::DT_BF16,
               {2 * width, kHidden}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetInputShape(7), c->GetInputDesc(7), ge::DT_BF16,
               {kHidden, width}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetInputShape(8), c->GetInputDesc(8), ge::DT_BF16,
               {kGateWidth, kHidden}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetOutputShape(0), c->GetOutputDesc(0), ge::DT_BF16,
               {rows + pitch, kExperts}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetOutputShape(1), c->GetOutputDesc(1), ge::DT_BF16,
               {rows, kHidden}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetOutputShape(2), c->GetOutputDesc(2), ge::DT_INT32,
               {local, ep * stride}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetOutputShape(3), c->GetOutputDesc(3), ge::DT_BF16,
               {local * capacity, kHidden}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetOutputShape(4), c->GetOutputDesc(4), ge::DT_BF16,
               {rows, kHidden}))
    return ge::GRAPH_FAILED;
  MegaMoeEcOverlapTilingData data;
  uint64_t bytes = 0;
  data.set_sync(sync);
  data.set_rows(rows);
  data.set_rank(rank);
  data.set_world(world);
  data.set_ep(ep);
  data.set_tokens(tokens);
  data.set_capacity(capacity);
  data.set_stride(stride);
  data.set_width(width);
  data.set_tile(tile);
  data.set_scratch(bytes);
  bytes += (16ULL * local *
                ((world * pitch + kRouteTile - 1) / kRouteTile * kRouteTile) +
            511) /
           512 * 512;
  data.set_ids(bytes);
  bytes += (4ULL * local * capacity + 511) / 512 * 512;
  data.set_counts(bytes);
  bytes += (32ULL * local + 511) / 512 * 512;
  data.set_packed(bytes);
  bytes += (2ULL * tile * kRowBytes + 511) / 512 * 512;
  data.set_up(bytes);
  bytes += (8ULL * tile * kIntermediate + 511) / 512 * 512;
  data.set_act(bytes);
  bytes += (4ULL * tile * kIntermediate + 511) / 512 * 512;
  data.set_sharedUp(bytes);
  bytes += (4ULL * rows * width + 511) / 512 * 512;
  data.set_team(*team);
  data.set_scale(scale);
  data.set_sharedAct(bytes);
  bytes += (2ULL * rows * width + 511) / 512 * 512;
  data.set_peers(bytes);
  bytes += (4ULL * kExperts * stride + 511) / 512 * 512;
  data.set_shared(bytes);
  bytes += (rows * kRowBytes + 511) / 512 * 512;
  data.set_logits(bytes);
  bytes += (2ULL * rows * kGateWidth + 511) / 512 * 512;
  return Finish(c, data, bytes, weight_nz);
}
}  // namespace
IMPL_OP_OPTILING(MegaMoeEcOverlap).Tiling(TilingFunc);
}  // namespace optiling
