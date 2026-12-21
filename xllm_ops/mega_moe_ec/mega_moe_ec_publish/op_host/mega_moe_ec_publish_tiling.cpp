/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Validate the request before entering any collective and size local scratch.
#include "mega_moe_ec_publish_tiling.h"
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
  const int64_t rows = Dim(c, 0, 0);
  if (sync <= 0 || (weight_nz != 0 && weight_nz != 1) || rows <= 0 ||
      rows > kMaxRows)
    return ge::GRAPH_FAILED;
  const int64_t pitch = (rows + kBlock - 1) / kBlock * kBlock;
  if (!Matches(c->GetInputShape(0),
               c->GetInputDesc(0),
               ge::DT_BF16,
               {rows, kHidden}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetInputShape(1),
               c->GetInputDesc(1),
               ge::DT_BF16,
               {kExperts, kHidden}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetOutputShape(0),
               c->GetOutputDesc(0),
               ge::DT_BF16,
               {rows + pitch, kExperts}))
    return ge::GRAPH_FAILED;
  if (!Matches(c->GetOutputShape(1),
               c->GetOutputDesc(1),
               ge::DT_BF16,
               {rows, kHidden}))
    return ge::GRAPH_FAILED;
  MegaMoeEcPublishTilingData data;
  uint64_t bytes = 0;
  data.set_sync(sync);
  data.set_rows(rows);
  return Finish(c, data, bytes, weight_nz);
}
}  // namespace
IMPL_OP_OPTILING(MegaMoeEcPublish).Tiling(TilingFunc);
}  // namespace optiling
