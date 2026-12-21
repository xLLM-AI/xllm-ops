/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Validate the request before entering any collective and size local scratch.
#include "mega_moe_ec_finalize_tiling.h"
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
  const auto* edpPtr = c->GetAttrs()->GetAttrPointer<int64_t>(3);
  if (!edpPtr) return ge::GRAPH_FAILED;
  const int64_t edp = *edpPtr;
  const auto* teamPtr = c->GetAttrs()->GetAttrPointer<int64_t>(4);
  if (!teamPtr) return ge::GRAPH_FAILED;
  const int64_t team = *teamPtr;
  const auto* tokensPtr = c->GetAttrs()->GetAttrPointer<int64_t>(5);
  if (!tokensPtr) return ge::GRAPH_FAILED;
  const int64_t tokens = *tokensPtr;
  const auto* scalePtr = c->GetAttrs()->GetAttrPointer<float>(6);
  if (!scalePtr) return ge::GRAPH_FAILED;
  const float scale = *scalePtr;
  const int64_t rows = Dim(c, 0, 0);
  if (sync <= 0 || (weight_nz != 0 && weight_nz != 1) || rows <= 0 ||
      rows > kMaxRows)
    return ge::GRAPH_FAILED;
  const int64_t pitch = (rows + kBlock - 1) / kBlock * kBlock;
  const int64_t local = Dim(c, 2, 0), width = Dim(c, 0, 1);
  if (local <= 0 || team < 0 || team > INT32_MAX) return ge::GRAPH_FAILED;
  const int64_t capacity = Dim(c, 3, 0) / local;
  if (local <= 0 || kExperts % local || edp < 1 || edp > 3 || tokens <= 0 ||
      tokens > INT32_MAX || capacity <= 0 || capacity > tokens || width <= 0 ||
      width > kMaxSharedWidth)
    return ge::GRAPH_FAILED;
  const int64_t ep = kExperts / local, world = ep * edp;
  WorldLayout plan{};
  if (rank < 0 || rank >= world ||
      !PlanWorld({uint32_t(ep),
                  kExperts,
                  kHidden,
                  kIntermediate,
                  uint32_t(width),
                  uint32_t(tokens),
                  uint32_t(capacity),
                  uint32_t(capacity),
                  scale},
                 edp,
                 plan) ||
      plan.rows != rows)
    return ge::GRAPH_FAILED;
  const int64_t stride = plan.stride;
  if (!Matches(
          c->GetInputShape(0), c->GetInputDesc(0), ge::DT_BF16, {rows, width}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetInputShape(1),
               c->GetInputDesc(1),
               ge::DT_BF16,
               {rows + pitch, kExperts}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetInputShape(2),
               c->GetInputDesc(2),
               ge::DT_INT32,
               {local, ep * stride}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetInputShape(3),
               c->GetInputDesc(3),
               ge::DT_BF16,
               {local * capacity, kHidden}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetInputShape(4),
               c->GetInputDesc(4),
               ge::DT_BF16,
               {kHidden, width}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetInputShape(5),
               c->GetInputDesc(5),
               ge::DT_BF16,
               {kGateWidth, kHidden}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetOutputShape(0),
               c->GetOutputDesc(0),
               ge::DT_BF16,
               {rows, kHidden}))
    return ge::GRAPH_FAILED;
  MegaMoeEcFinalizeTilingData data;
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
  data.set_team(team);
  data.set_scale(scale);
  data.set_slots(bytes);
  bytes += (4ULL * rows * kExperts + 511) / 512 * 512;
  data.set_scales(bytes);
  bytes += (4ULL * rows * kExperts + 511) / 512 * 512;
  data.set_peers(bytes);
  bytes += (4ULL * kExperts * stride + 511) / 512 * 512;
  data.set_shared(bytes);
  bytes += (rows * kRowBytes + 511) / 512 * 512;
  data.set_logits(bytes);
  bytes += (2ULL * rows * kGateWidth + 511) / 512 * 512;
  return Finish(c, data, bytes, weight_nz);
}
}  // namespace
IMPL_OP_OPTILING(MegaMoeEcFinalize).Tiling(TilingFunc);
}  // namespace optiling
