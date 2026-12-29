// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "xvae_join_history_tiling.h"

#include "register/op_def_registry.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* ctx) {
  for (size_t i = 0; i < 4; ++i) {
    if (!ctx->GetInputShape(i)) return ge::GRAPH_FAILED;
  }
  if (!ctx->GetOutputShape(0)) return ge::GRAPH_FAILED;
  const auto& x = ctx->GetInputShape(0)->GetStorageShape();
  const auto& y = ctx->GetOutputShape(0)->GetStorageShape();
  if (x.GetDimNum() != 5 || x.GetDim(0) != 1) return ge::GRAPH_FAILED;
  const int64_t c = x.GetDim(1), t = x.GetDim(2), h = x.GetDim(3),
                w = x.GetDim(4);
  const auto& past = ctx->GetInputShape(3)->GetStorageShape();
  if ((c != 160 && c != 320) || t < 1 || t > 32 || past.GetDimNum() != 5)
    return ge::GRAPH_FAILED;
  const int64_t scale = c / 160;
  const int64_t halo = h == 272 / scale ? 2 : 0;
  if (h != 272 / scale + 2 - halo || w != 240 / scale + 2 + halo ||
      past != gert::Shape({1, c, 2, h + 2 * halo, w}) ||
      y != gert::Shape({1, c, t + 2, h + 2 * halo, w}))
    return ge::GRAPH_FAILED;
  for (int i : {1, 2}) {
    const auto& edge = ctx->GetInputShape(i)->GetStorageShape();
    if (halo && edge.GetShapeSize() != c * t * halo * w)
      return ge::GRAPH_FAILED;
  }
  XvaeJoinHistoryTilingData data;
  data.set_channels(c);
  data.set_frames(t);
  data.set_plane(h * w);
  data.set_edge(halo * w);
  ctx->SetBlockDim(64);
  ctx->SetTilingKey(0);
  auto* buffer = ctx->GetRawTilingData();
  auto* workspace = ctx->GetWorkspaceSizes(1);
  if (!buffer || buffer->GetCapacity() < data.GetDataSize() || !workspace)
    return ge::GRAPH_FAILED;
  data.SaveToBuffer(buffer->GetData(), buffer->GetCapacity());
  buffer->SetDataSize(data.GetDataSize());
  workspace[0] = 0;
  return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(XvaeJoinHistory).Tiling(TilingFunc);
}  // namespace optiling
