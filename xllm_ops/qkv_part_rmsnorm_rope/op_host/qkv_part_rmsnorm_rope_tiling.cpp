/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#include "qkv_part_rmsnorm_rope_tiling.h"

#include "qkv_part_rmsnorm_rope_contract.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
using namespace qkvpart;

ge::graphStatus Tiling(gert::TilingContext* context) {
  const auto* x = context->GetInputShape(0);
  const auto* weight = context->GetInputShape(1);
  const auto* gamma = context->GetInputShape(2);
  const auto* rope = context->GetInputShape(3);
  const auto* attrs = context->GetAttrs();
  const auto* partPtr =
      attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(0);
  if (x == nullptr || weight == nullptr || gamma == nullptr ||
      rope == nullptr || partPtr == nullptr ||
      context->GetPlatformInfo() == nullptr ||
      !CheckShapes(x->GetStorageShape(),
                   weight->GetStorageShape(),
                   gamma->GetStorageShape(),
                   rope->GetStorageShape(),
                   *partPtr,
                   false)) {
    return ge::GRAPH_FAILED;
  }
  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  if (platform.GetCoreNumAic() < kBlocks ||
      platform.GetCoreNumAiv() < 2 * kBlocks) {
    return ge::GRAPH_FAILED;
  }
  auto* workspace = context->GetWorkspaceSizes(1);
  auto* raw = context->GetRawTilingData();
  if (workspace == nullptr || raw == nullptr || raw->GetData() == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto nCols = static_cast<int32_t>(weight->GetStorageShape().GetDim(0));
  const auto part = static_cast<int32_t>(*partPtr);
  QkvPartRmsnormRopeTilingData data;
  data.set_rows(static_cast<int32_t>(x->GetStorageShape().GetDim(1)));
  data.set_nCols(nCols);
  data.set_heads(part == kPartGate ? nCols : nCols / kHeadDim);
  data.set_part(part);
  data.set_kShift(0);
  data.set_hidden(static_cast<int32_t>(x->GetStorageShape().GetDim(2)));
  if (data.GetDataSize() > raw->GetCapacity()) {
    return ge::GRAPH_FAILED;
  }
  data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
  raw->SetDataSize(data.GetDataSize());
  workspace[0] = platform.GetLibApiWorkSpaceSize() + kUserWorkspaceBytes;
  context->SetBlockDim(kBlocks);
  context->SetTilingKey(0);
  return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(QkvPartRmsnormRope).Tiling(Tiling);
}  // namespace optiling
