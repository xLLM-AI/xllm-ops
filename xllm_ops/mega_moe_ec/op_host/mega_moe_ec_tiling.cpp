/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Validate the request before entering any collective and size local scratch.
#include "mega_moe_ec_tiling.h"
#include "platform/soc_spec.h"
#include "../common/mega_moe_ec_world_tiling.h"
namespace optiling {
namespace {
using namespace ec_world;
ge::graphStatus TilingFunc(gert::TilingContext* c) {
  if (!c || !c->GetPlatformInfo() || !c->GetAttrs()) return ge::GRAPH_FAILED;
  const auto* attrs = c->GetAttrs();
  const auto* sync = attrs->GetAttrPointer<int64_t>(0);
  const auto* nz = attrs->GetAttrPointer<int64_t>(1);
  const auto* rank = attrs->GetAttrPointer<int64_t>(2);
  const auto* scale = attrs->GetAttrPointer<float>(3);
  if (!sync || !nz || *nz != 1 || !rank || !scale)
    return ge::GRAPH_FAILED;
  const int64_t rows = Dim(c, 0, 0);
  if (rows <= 0 || rows > kMaxRows) return ge::GRAPH_FAILED;
  const int64_t local = Dim(c, 4, 0), tokens = Dim(c, 2, 1),
                capacity = Dim(c, 3, 0), width = Dim(c, 6, 0) / 2;
  if (local <= 0 || kExperts % local || tokens <= 0 || tokens > INT32_MAX ||
      capacity <= 0 || capacity > tokens || width <= 0 ||
      width > kMaxSharedWidth)
    return ge::GRAPH_FAILED;
  const int64_t ep = kExperts / local;
  WorldLayout plan{};
  if (*rank < 0 || *rank >= ep ||
      !PlanWorld(
          {uint32_t(ep), kExperts, kHidden, kIntermediate, uint32_t(width),
           uint32_t(tokens), uint32_t(capacity), *scale},
          plan) ||
      plan.rows != rows)
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetInputShape(9), c->GetInputDesc(9), ge::DT_INT64,
               {ep + 2})) return ge::GRAPH_FAILED;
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
               {rows + plan.pitch, kExperts}))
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
  platform_ascendc::PlatformAscendC platform(c->GetPlatformInfo());
  const bool is950 =
      platform.GetCurNpuArch() == NpuArch::DAV_3510;
  if (is950) {
    if (ep != 8 || platform.GetCoreNumAic() < 4) return ge::GRAPH_FAILED;
  } else if (*sync <= 0 || ep == 8 || platform.GetCoreNumAic() != 24) {
    return ge::GRAPH_FAILED;
  }
  MegaMoeEcTilingData data;
  uint64_t bytes = 0;
  data.set_sync(*sync);
  data.set_rows(rows);
  data.set_rank(*rank);
  data.set_ep(ep);
  data.set_tokens(tokens);
  data.set_capacity(capacity);
  data.set_stride(stride);
  data.set_width(width);
  data.set_tile(tile);
  data.set_scale(*scale);
  auto reserve = [&bytes](uint64_t size) {
    const uint64_t offset = bytes;
    bytes += (size + 511) / 512 * 512;
    return offset;
  };
  // Route sorting uses two alternating banks at the workspace base.
  const uint64_t runs = (ep * plan.pitch + kRouteTile - 1) / kRouteTile;
  reserve(16 * local * runs * kRouteTile);
  data.set_ids(reserve(4ULL * local * capacity));
  data.set_packed(reserve(2ULL * tile * kRowBytes));
  data.set_up(reserve(8ULL * tile * kIntermediate));
  data.set_act(reserve(4ULL * tile * kIntermediate));
  data.set_sharedUp(reserve(4ULL * rows * width));
  data.set_sharedAct(reserve(2ULL * rows * width));
  data.set_peers(reserve(4ULL * kExperts * stride));
  data.set_shared(reserve(rows * kRowBytes));
  data.set_logits(reserve(2ULL * rows * kGateWidth));
  return Finish(c, data, bytes, *nz);
}
}  // namespace
IMPL_OP_OPTILING(MegaMoeEc).Tiling(TilingFunc);
}  // namespace optiling
