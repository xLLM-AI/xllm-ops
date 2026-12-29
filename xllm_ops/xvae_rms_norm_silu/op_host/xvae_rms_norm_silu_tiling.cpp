// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "xvae_rms_norm_silu_tiling.h"

#include "register/op_def_registry.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* ctx) {
  for (size_t i = 0; i < 2; ++i) {
    if (!ctx->GetInputShape(i)) return ge::GRAPH_FAILED;
  }
  if (!ctx->GetOutputShape(0)) return ge::GRAPH_FAILED;
  const auto& x = ctx->GetInputShape(0)->GetStorageShape();
  const auto& y = ctx->GetOutputShape(0)->GetStorageShape();
  if (x.GetDimNum() != 5 || x.GetDim(0) != 1) return ge::GRAPH_FAILED;
  const int64_t c = x.GetDim(1), t = x.GetDim(2), h = x.GetDim(3),
                w = x.GetDim(4);
  if ((c != 160 && c != 320) || t < 1 || t > 32 || h < 1 || h > 276 || w < 1 ||
      w > 244 || t * h * w * c > 1073741824 ||
      ctx->GetInputShape(1)->GetStorageShape() != gert::Shape({c}) || y != x)
    return ge::GRAPH_FAILED;
  XvaeRmsNormSiluTilingData data;
  data.set_channels(c);
  data.set_positions(t * h * w);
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
IMPL_OP_OPTILING(XvaeRmsNormSilu).Tiling(TilingFunc);
}  // namespace optiling
