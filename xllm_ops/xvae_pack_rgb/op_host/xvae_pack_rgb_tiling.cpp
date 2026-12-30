// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "xvae_pack_rgb_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* ctx) {
  const auto* input = ctx->GetInputShape(0);
  if (input == nullptr || ctx->GetPlatformInfo() == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto& x = input->GetStorageShape();
  XvaePackRgbTilingData data;

  if (x.GetDimNum() != 5 || x.GetDim(1) != 1 || x.GetDim(4) != 16) {
    return ge::GRAPH_FAILED;
  }
  const int64_t height = x.GetDim(2), width = x.GetDim(3), frames = x.GetDim(0);
  if (frames < 1 || frames > 24 || height < 24 || height > 272 || height % 8 ||
      width < 48 || width > 240 || width % 8 ||
      ctx->GetInputShape(1)->GetStorageShape().GetShapeSize() != 12 * width ||
      ctx->GetOutputShape(0)->GetStorageShape().GetShapeSize() !=
          frames * height * width * 12) {
    return ge::GRAPH_FAILED;
  }
  data.set_rows(frames * height);
  data.set_width(width);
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
IMPL_OP_OPTILING(XvaePackRgb).Tiling(TilingFunc);
}  // namespace optiling
