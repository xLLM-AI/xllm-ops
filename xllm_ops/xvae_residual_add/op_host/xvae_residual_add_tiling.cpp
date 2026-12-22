// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "xvae_residual_add_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* ctx) {
  const auto* input = ctx->GetInputShape(0);
  if (input == nullptr || ctx->GetPlatformInfo() == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto& x = input->GetStorageShape();
  XvaeResidualAddTilingData data;

  const int64_t n = x.GetShapeSize();
  if (n <= 0 || n > INT32_MAX || n % 16 != 0 ||
      ctx->GetInputShape(1)->GetStorageShape() != x ||
      ctx->GetOutputShape(0)->GetStorageShape() != x) {
    return ge::GRAPH_FAILED;
  }
  data.set_n(n);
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
IMPL_OP_OPTILING(XvaeResidualAdd).Tiling(TilingFunc);
}  // namespace optiling
