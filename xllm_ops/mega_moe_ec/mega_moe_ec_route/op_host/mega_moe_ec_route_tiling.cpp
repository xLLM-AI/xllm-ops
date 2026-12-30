/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 校验路由张量及对称窗口，配置混合核调度、工作区和 ND/NZ 投影分支。

#include "mega_moe_ec_route_tiling.h"

#include "../../common/mega_moe_ec_route_workspace.h"
#include "log/ops_log.h"
#include "mega_moe_ec_route_contract.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
using namespace ops::mega_moe_ec_route;
constexpr const char* kOpName = "MegaMoeEcRoute";

ge::graphStatus TilingFunc(gert::TilingContext* context) {
  if (context == nullptr || context->GetPlatformInfo() == nullptr ||
      context->GetAttrs() == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const gert::Shape* inputs[kNumInputs];
  for (size_t i = 0; i < kNumInputs; ++i) {
    const auto* desc = context->GetInputDesc(i);
    const auto* shape = context->GetInputShape(i);
    if (desc == nullptr || shape == nullptr ||
        desc->GetDataType() != kInputs[i] ||
        desc->GetStorageFormat() != ge::FORMAT_ND ||
        shape->GetOriginShape() != shape->GetStorageShape()) {
      OPS_LOG_E(kOpName, "invalid type or layout for input %zu", i);
      return ge::GRAPH_FAILED;
    }
    inputs[i] = &shape->GetStorageShape();
  }
  const auto* attrs = context->GetAttrs();
  Geometry g{};
  if (!Resolve(inputs, attrs, false, g)) {
    OPS_LOG_E(kOpName, "invalid routing dimensions or EP size");
    return ge::GRAPH_FAILED;
  }
  for (size_t i = 0; i < kNumOutputs; ++i) {
    const auto* desc = context->GetOutputDesc(i);
    const auto* shape = context->GetOutputShape(i);
    if (desc == nullptr || shape == nullptr ||
        desc->GetDataType() != kOutputs[i] ||
        desc->GetStorageFormat() != ge::FORMAT_ND ||
        !Matches(
            shape->GetOriginShape(), g.OutputRows(i), g.OutputCols(i), true) ||
        !Matches(
            shape->GetStorageShape(), g.OutputRows(i), g.OutputCols(i), true)) {
      OPS_LOG_E(kOpName, "invalid output %zu", i);
      return ge::GRAPH_FAILED;
    }
  }
  const auto* sync = attrs->GetAttrPointer<int64_t>(0);
  const auto* weightNz = attrs->GetAttrPointer<int64_t>(2);
  if (sync == nullptr || *sync <= 0 || weightNz == nullptr ||
      (*weightNz != 0 && *weightNz != 1)) {
    OPS_LOG_E(kOpName, "invalid SHMEM FFTS configuration or weight_nz");
    return ge::GRAPH_FAILED;
  }

  // Route only needs the window prefix through the published token shard.
  // Its offset is independent of shared width, FC1 splits and routed scale.
  const auto capacity = static_cast<uint32_t>(g.capacity);
  const ec::Request request{static_cast<uint32_t>(g.ep),
                            ec::kExperts,
                            ec::kHidden,
                            ec::kIntermediate,
                            ec::kNarrowSharedWidth,
                            static_cast<uint32_t>(g.tokens),
                            capacity,
                            capacity,
                            1.0f};
  ec::Schedule plan{};
  if (!ec::SelectSchedule(request, plan) ||
      static_cast<uint64_t>(inputs[0]->GetDim(0)) <
          plan.input + plan.layout.rows * ec::kRowBytes) {
    OPS_LOG_E(kOpName, "unsupported schedule or insufficient SHMEM window");
    return ge::GRAPH_FAILED;
  }

  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  const uint32_t cores = platform.GetCoreNumAic();
  const uint32_t systemBytes = platform.GetLibApiWorkSpaceSize();
  if (cores == 0 || cores > platform.GetCoreNumAiv() / 2 ||
      systemBytes == UINT32_MAX) {
    return ge::GRAPH_FAILED;
  }

  MegaMoeEcRouteTilingData data;
  data.set_sync(static_cast<uint64_t>(*sync));
  data.set_input_offset(plan.input);
  data.set_workers(cores * 2);
  data.set_ep_size(request.epSize);
  data.set_rows(plan.layout.rows);
  data.set_slot_stride(plan.layout.slotStride);
  data.set_valid_tokens(request.validTokens);
  data.set_capacity(capacity);
  auto* raw = context->GetRawTilingData();
  auto* workspace = context->GetWorkspaceSizes(1);
  if (raw == nullptr || raw->GetData() == nullptr ||
      raw->GetCapacity() < data.GetDataSize() || workspace == nullptr) {
    return ge::GRAPH_FAILED;
  }
  data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
  raw->SetDataSize(data.GetDataSize());
  workspace[0] = systemBytes + ec::RouteWorkspaceBytes(request.epSize,
                                                       plan.layout.rows,
                                                       request.validTokens,
                                                       plan.layout.slotStride);
  context->SetBlockDim(cores);
  context->SetTilingKey(static_cast<uint64_t>(*weightNz));
  // SyncAll<false>() requires simultaneous scheduling of all AIC/AIV pairs.
  return context->SetScheduleMode(1);
}
}  // namespace

IMPL_OP_OPTILING(MegaMoeEcRoute).Tiling(TilingFunc);
}  // namespace optiling
