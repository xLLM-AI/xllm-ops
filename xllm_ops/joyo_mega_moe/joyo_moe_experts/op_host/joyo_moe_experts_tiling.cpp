/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "joyo_moe_experts_tiling.h"

#include "joyo_moe_experts_contract.h"
#include "log/ops_log.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

using namespace ops::joyo_moe_experts;

ge::graphStatus TilingFunc(gert::TilingContext* context) {
  if (context == nullptr || context->GetPlatformInfo() == nullptr) {
    return ge::GRAPH_FAILED;
  }

  const gert::Shape* inputs[kNumInputs];
  for (size_t i = 0; i < kNumInputs; ++i) {
    const auto* desc = context->GetInputDesc(i);
    const auto* shape = context->GetInputShape(i);
    if (desc == nullptr || shape == nullptr ||
        desc->GetDataType() != kTypes[i] ||
        desc->GetStorageFormat() != ge::FORMAT_ND ||
        shape->GetOriginShape() != shape->GetStorageShape()) {
      OPS_LOG_E("JoyoMoeExperts", "invalid type or layout for input %zu", i);
      return ge::GRAPH_FAILED;
    }
    inputs[i] = &shape->GetStorageShape();
  }
  const auto* desc = context->GetOutputDesc(0);
  const auto* shape = context->GetOutputShape(0);
  if (!CheckShapes(inputs, false) || desc == nullptr || shape == nullptr ||
      desc->GetDataType() != ge::DT_BF16 ||
      desc->GetStorageFormat() != ge::FORMAT_ND ||
      !Matches(shape->GetOriginShape(), true, kRows, kHidden) ||
      !Matches(shape->GetStorageShape(), true, kRows, kHidden)) {
    OPS_LOG_E("JoyoMoeExperts", "unsupported EP16 input or output geometry");
    return ge::GRAPH_FAILED;
  }

  const auto* attrs = context->GetAttrs();
  const auto* sync =
      attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(0);
  if (sync == nullptr || *sync <= 0) {
    OPS_LOG_E("JoyoMoeExperts", "a valid SHMEM FFTS configuration is required");
    return ge::GRAPH_FAILED;
  }

  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  const uint32_t cores = platform.GetCoreNumAic();
  if (cores == 0 || platform.GetCoreNumAiv() < cores * 2) {
    return ge::GRAPH_FAILED;
  }
  const uint32_t width = static_cast<uint32_t>(inputs[kSharedW2]->GetDim(1));
  // The EP16 schedules fit both ping-pong slots inside the symmetric window.
  // All ranks must use the same width and therefore the same barrier count.
  JoyoMoeExpertsTilingData data;
  data.set_sync(static_cast<uint64_t>(*sync));
  data.set_workers(cores * 2);
  data.set_width(width);
  data.set_rows(width == 8192 ? 5376 : 7936);
  data.set_shared_rows(width == 8192 ? 5376 : 4096);
  data.set_head(width == 8192 ? 1536 : 768);
  auto* raw = context->GetRawTilingData();
  auto* workspace = context->GetWorkspaceSizes(1);
  if (raw == nullptr || raw->GetData() == nullptr ||
      raw->GetCapacity() < data.GetDataSize() || workspace == nullptr) {
    return ge::GRAPH_FAILED;
  }
  data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
  raw->SetDataSize(data.GetDataSize());
  // The caller provides all scratch buffers through the symmetric window.
  workspace[0] = 0;
  context->SetBlockDim(cores);
  context->SetTilingKey(0);
  // SyncAll<false>() needs simultaneous scheduling of all AIC/AIV pairs.
  return context->SetScheduleMode(1);
}

}  // namespace

IMPL_OP_OPTILING(JoyoMoeExperts).Tiling(TilingFunc);
}  // namespace optiling
