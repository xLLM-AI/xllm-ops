/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 根据请求选择专家分块，检查对称窗口容量并配置 AIC 和 AIV 协同调度。

#include "mega_moe_ec_experts_tiling.h"

#include "log/ops_log.h"
#include "mega_moe_ec_experts_contract.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

using namespace ops::mega_moe_ec_experts;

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
      OPS_LOG_E("MegaMoeEcExperts", "invalid type or layout for input %zu", i);
      return ge::GRAPH_FAILED;
    }
    inputs[i] = &shape->GetStorageShape();
  }
  const auto* desc = context->GetOutputDesc(0);
  const auto* shape = context->GetOutputShape(0);
  if (!CheckShapes(inputs, false) || desc == nullptr || shape == nullptr ||
      desc->GetDataType() != ge::DT_BF16 ||
      desc->GetStorageFormat() != ge::FORMAT_ND ||
      !Matches(shape->GetOriginShape(), true, inputs[1]->GetDim(0), kHidden) ||
      !Matches(shape->GetStorageShape(), true, inputs[1]->GetDim(0), kHidden)) {
    OPS_LOG_E("MegaMoeEcExperts", "unsupported input or output geometry");
    return ge::GRAPH_FAILED;
  }

  const auto* attrs = context->GetAttrs();
  if (attrs == nullptr) return ge::GRAPH_FAILED;
  const auto* sync = attrs->GetAttrPointer<int64_t>(0);
  if (sync == nullptr || *sync <= 0) {
    OPS_LOG_E("MegaMoeEcExperts",
              "a valid SHMEM FFTS configuration is required");
    return ge::GRAPH_FAILED;
  }

  const auto* firstCapacity = attrs->GetAttrPointer<int64_t>(1);
  const auto* routedScale = attrs->GetAttrPointer<float>(2);
  if (firstCapacity == nullptr || *firstCapacity <= 0 ||
      *firstCapacity > inputs[kIds]->GetDim(1) || routedScale == nullptr) {
    OPS_LOG_E("MegaMoeEcExperts",
              "invalid first_capacity or missing routed_scale");
    return ge::GRAPH_FAILED;
  }

  // CheckShapes bounds the signed dimensions before these casts. All ranks
  // must agree on the request so they reach the same number of barriers.
  const ::mega_moe_ec::Request request{
      ::mega_moe_ec::kExperts / static_cast<uint32_t>(inputs[kIds]->GetDim(0)),
      ::mega_moe_ec::kExperts,
      ::mega_moe_ec::kHidden,
      ::mega_moe_ec::kIntermediate,
      static_cast<uint32_t>(inputs[kSharedW2]->GetDim(1)),
      static_cast<uint32_t>(inputs[kBias]->GetDim(1)),
      static_cast<uint32_t>(*firstCapacity),
      static_cast<uint32_t>(inputs[kIds]->GetDim(1)),
      *routedScale};
  ::mega_moe_ec::Schedule plan{};
  if (!::mega_moe_ec::SelectSchedule(request, plan) ||
      uint64_t(inputs[kWindow]->GetDim(0)) < plan.layout.windowBytes) {
    OPS_LOG_E("MegaMoeEcExperts",
              "unsupported expert schedule, scale or window size");
    return ge::GRAPH_FAILED;
  }

  const auto* weightNz = attrs->GetAttrPointer<int64_t>(3);
  if (weightNz == nullptr || (*weightNz != 0 && *weightNz != 1)) {
    OPS_LOG_E("MegaMoeEcExperts", "weight_nz must be 0 or 1");
    return ge::GRAPH_FAILED;
  }
  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  const uint32_t cores = platform.GetCoreNumAic();
  if (cores == 0 || platform.GetCoreNumAiv() < cores * 2) {
    return ge::GRAPH_FAILED;
  }
  MegaMoeEcExpertsTilingData data;
  data.set_sync(static_cast<uint64_t>(*sync));
  data.set_workers(cores * 2);
  data.set_ep_size(request.epSize);
  data.set_local_rows(plan.layout.rows);
  data.set_input_offset(plan.input);
  data.set_packed_offset(plan.packed);
  data.set_act_offset(plan.act);
  data.set_shared_offset(plan.shared);
  data.set_gate_offset(plan.gate);
  data.set_weight_offset(plan.weight);
  data.set_up_offset(plan.up);
  data.set_width(request.width);
  data.set_rows(plan.rows);
  data.set_shared_rows(plan.sharedRows);
  data.set_head(plan.head);
  data.set_overlap(plan.overlap);
  data.set_valid_tokens(request.validTokens);
  data.set_capacity(request.capacity);
  data.set_first_capacity(request.firstCapacity);
  data.set_routed_scale(request.routedScale);
  auto* raw = context->GetRawTilingData();
  auto* workspace = context->GetWorkspaceSizes(1);
  if (raw == nullptr || raw->GetData() == nullptr ||
      raw->GetCapacity() < data.GetDataSize() || workspace == nullptr) {
    return ge::GRAPH_FAILED;
  }
  data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
  raw->SetDataSize(data.GetDataSize());
  // The caller provides all scratch buffers through the symmetric window.
  // The OPP wrapper needs system workspace even when all user scratch
  // lives in the symmetric window.
  workspace[0] = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
  context->SetBlockDim(cores);
  context->SetTilingKey(static_cast<uint64_t>(*weightNz));
  // SyncAll<false>() needs simultaneous scheduling of all AIC/AIV pairs.
  return context->SetScheduleMode(1);
}

}  // namespace

IMPL_OP_OPTILING(MegaMoeEcExperts).Tiling(TilingFunc);
}  // namespace optiling
