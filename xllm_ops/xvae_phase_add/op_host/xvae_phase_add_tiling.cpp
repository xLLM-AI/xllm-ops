// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "xvae_phase_add_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* ctx) {
  const auto* input = ctx->GetInputShape(0);
  if (input == nullptr || ctx->GetPlatformInfo() == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto& x = input->GetStorageShape();
  XvaePhaseAddTilingData data;

  if (x.GetDimNum() != 5 || x.GetDim(4) != 16) {
    return ge::GRAPH_FAILED;
  }
  const int64_t t = x.GetDim(0), c = x.GetDim(1) * 16, h = x.GetDim(2),
                w = x.GetDim(3);

  const auto* value = ctx->GetAttrs()->GetAttrPointer<int64_t>(0);
  if (!value || (*value != 1 && *value != 2)) {
    return ge::GRAPH_FAILED;
  }
  const int64_t r = *value;

  const int64_t frames = (t - 1) * r + 1;
  if (t < 1 || t > 26 ||
      !((r == 1 && c == 320) || (r == 2 && (c == 640 || c == 1280))) || h < 1 ||
      h > 136 || w < 1 || w > 120 ||
      ctx->GetInputShape(1)->GetStorageShape() !=
          gert::Shape({frames, c / 32, 2 * h + 2, 2 * w + 2, 16}) ||
      ctx->GetInputShape(2)->GetStorageShape().GetShapeSize() != 128 * r * w ||
      ctx->GetOutputShape(0)->GetStorageShape() !=
          gert::Shape({frames, c / 32, 2 * h, 2 * w, 16})) {
    return ge::GRAPH_FAILED;
  }
  data.set_t(t);
  data.set_c(c);
  data.set_h(h);
  data.set_w(w);
  data.set_r(r);
  platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
  ctx->SetBlockDim(platform.GetCoreNumAiv());
  ctx->SetTilingKey(0);
  auto* buffer = ctx->GetRawTilingData();
  auto* workspace = ctx->GetWorkspaceSizes(1);
  if (!buffer || buffer->GetCapacity() < data.GetDataSize() || !workspace) {
    return ge::GRAPH_FAILED;
  }
  data.SaveToBuffer(buffer->GetData(), buffer->GetCapacity());
  buffer->SetDataSize(data.GetDataSize());
  workspace[0] = 0;
  return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(XvaePhaseAdd).Tiling(TilingFunc);
}  // namespace optiling
