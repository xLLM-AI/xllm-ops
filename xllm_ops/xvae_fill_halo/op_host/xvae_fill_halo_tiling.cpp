// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "xvae_fill_halo_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* ctx) {
  const auto* input = ctx->GetInputShape(0);
  if (input == nullptr || ctx->GetPlatformInfo() == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto& x = input->GetStorageShape();
  XvaeFillHaloTilingData data;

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

  const int64_t frames = t - 2, height = h - 2 * r, width = w - 2 * r;
  if (t <= 2 || t > 26 || (c != 160 && c != 320 && c != 640) || height < r ||
      height > 272 || width < r || width > 240 ||
      ctx->GetInputShape(1)->GetStorageShape() !=
          gert::Shape({frames, c / 16, height, r, 16}) ||
      ctx->GetInputShape(2)->GetStorageShape() !=
          ctx->GetInputShape(1)->GetStorageShape() ||
      ctx->GetInputShape(3)->GetStorageShape() !=
          gert::Shape({frames, c / 16, r, w, 16}) ||
      ctx->GetInputShape(4)->GetStorageShape() !=
          ctx->GetInputShape(3)->GetStorageShape() ||
      ctx->GetOutputShape(0)->GetStorageShape() != x) {
    return ge::GRAPH_FAILED;
  }
  data.set_t(frames);
  data.set_c(c);
  data.set_h(height);
  data.set_w(width);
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
IMPL_OP_OPTILING(XvaeFillHalo).Tiling(TilingFunc);
}  // namespace optiling
