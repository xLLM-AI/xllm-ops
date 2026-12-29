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

  if (x.GetDimNum() != 5 || !ctx->GetInputShape(1) || !ctx->GetOutputShape(0))
    return ge::GRAPH_FAILED;
  platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
  const bool dense =
      platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950;
  const int64_t frames = x.GetDim(dense ? 2 : 0);
  const int64_t height = x.GetDim(dense ? 3 : 2);
  const int64_t width = x.GetDim(dense ? 4 : 3);
  const auto& rgb = ctx->GetOutputShape(0)->GetStorageShape();
  if (dense) {
    if (x.GetDim(0) != 1 || x.GetDim(1) != 12 || frames < 1 || frames > 48 ||
        height != 272 || width != 240 ||
        rgb != gert::Shape({frames, 2 * height, 2 * width, 3}))
      return ge::GRAPH_FAILED;
  } else if (x.GetDim(1) != 1 || x.GetDim(4) != 16 || frames < 1 ||
             frames > 24 || height < 24 || height > 272 || height % 8 ||
             width < 48 || width > 240 || width % 8 ||
             rgb.GetShapeSize() != frames * height * width * 12) {
    return ge::GRAPH_FAILED;
  }
  if (ctx->GetInputShape(1)->GetStorageShape().GetShapeSize() != 12 * width)
    return ge::GRAPH_FAILED;
  data.set_rows(frames * height);
  data.set_width(width);
  ctx->SetBlockDim(dense ? 64 : platform.GetCoreNumAiv());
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
