// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "xvae_repeat_rows_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* ctx) {
  const auto* input = ctx->GetInputShape(0);
  if (input == nullptr || ctx->GetPlatformInfo() == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto& x = input->GetStorageShape();
  XvaeRepeatRowsTilingData data;

  if (x.GetDimNum() != 5 || x.GetDim(4) != 16) {
    return ge::GRAPH_FAILED;
  }
  const int64_t t = x.GetDim(0), c = x.GetDim(1) * 16, h = x.GetDim(2),
                w = x.GetDim(3);

  if (t < 1 || t > 49 || (c != 320 && c != 640 && c != 1280) || h < 3 ||
      h > 138 || w < 3 || w > 122 ||
      ctx->GetInputShape(1)->GetStorageShape().GetShapeSize() != 64 * w ||
      ctx->GetOutputShape(0)->GetStorageShape().GetShapeSize() !=
          4 * x.GetShapeSize()) {
    return ge::GRAPH_FAILED;
  }
  data.set_t(t);
  data.set_c(c);
  data.set_h(h);
  data.set_w(w);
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
IMPL_OP_OPTILING(XvaeRepeatRows).Tiling(TilingFunc);
}  // namespace optiling
