// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "xvae_residual_halo_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* ctx) {
  const auto* input = ctx->GetInputShape(0);
  if (input == nullptr || ctx->GetPlatformInfo() == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto& x = input->GetStorageShape();
  XvaeResidualHaloTilingData data;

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

  if (t < 1 || t > 24 || h < 2 || w < 2 ||
      ctx->GetInputShape(1)->GetStorageShape().GetShapeSize() != 8 * c) {
    return ge::GRAPH_FAILED;
  }
  const auto* previous = ctx->GetOptionalInputShape(2);
  const auto* history = ctx->GetOptionalInputShape(3);

  const auto ph = h + 2 * r, pw = w + 2 * r;
  if (!((c == 640 && r == 1) || c == 320 || c == 160) || h * c > 43520 ||
      w * c > 38400 || w % 2 || w < 2 * r || h < 2 * r ||
      (previous && previous->GetStorageShape() != x) ||
      ctx->GetOutputShape(1)->GetStorageShape() != x ||
      ctx->GetOutputShape(2)->GetStorageShape() !=
          gert::Shape({2, t, c / 16, h, r, 16}) ||
      ctx->GetOutputShape(3)->GetStorageShape() !=
          gert::Shape({2, t, c / 16, r, w, 16})) {
    return ge::GRAPH_FAILED;
  }
  data.set_r(r);

  if (history &&
      history->GetStorageShape() != gert::Shape({2, c / 16, ph, pw, 16})) {
    return ge::GRAPH_FAILED;
  }
  if (ctx->GetOutputShape(0)->GetStorageShape() !=
      gert::Shape({t + 2, c / 16, ph, pw, 16})) {
    return ge::GRAPH_FAILED;
  }
  data.set_hasPrevious(previous != nullptr);
  data.set_hasHistory(history != nullptr);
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
IMPL_OP_OPTILING(XvaeResidualHalo).Tiling(TilingFunc);
}  // namespace optiling
