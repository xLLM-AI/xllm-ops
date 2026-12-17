/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 校验路由矩阵和核数，按权重格式选择 ND 或 NZ 分支并下发行数。

#include "mega_moe_ec_router_tiling.h"

#include "log/ops_log.h"
#include "mega_moe_ec_router_contract.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr const char* kOpName = "MegaMoeEcRouter";

bool CheckTensor(gert::TilingContext* context,
                 bool output,
                 size_t index,
                 int64_t rows,
                 int64_t cols) {
  const auto* desc =
      output ? context->GetOutputDesc(index) : context->GetInputDesc(index);
  const auto* shape =
      output ? context->GetOutputShape(index) : context->GetInputShape(index);
  return desc != nullptr && desc->GetDataType() == ge::DT_BF16 &&
         desc->GetStorageFormat() == ge::FORMAT_ND && shape != nullptr &&
         ops::mega_moe_ec_router::Matches(
             shape->GetStorageShape(), rows, cols, output) &&
         ops::mega_moe_ec_router::Matches(
             shape->GetOriginShape(), rows, cols, output);
}

ge::graphStatus TilingFunc(gert::TilingContext* context) {
  if (context == nullptr || context->GetPlatformInfo() == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto* attrs = context->GetAttrs();
  if (attrs == nullptr) return ge::GRAPH_FAILED;
  const auto* x = context->GetInputShape(0);
  if (x == nullptr) return ge::GRAPH_FAILED;
  const int64_t rows = ops::mega_moe_ec_router::InputRows(x->GetStorageShape());
  if (rows <= 0 ||
      !CheckTensor(context, false, 0, rows, ::mega_moe_ec::kHidden) ||
      !CheckTensor(
          context, false, 1, ::mega_moe_ec::kExperts, ::mega_moe_ec::kHidden) ||
      !CheckTensor(context, true, 0, rows, ::mega_moe_ec::kExperts) ||
      !CheckTensor(context, true, 1, rows, ::mega_moe_ec::kHidden)) {
    OPS_LOG_E(kOpName, "invalid BF16 ND router tensor shapes");
    return ge::GRAPH_FAILED;
  }

  const auto* weightNz = attrs->GetAttrPointer<int64_t>(0);
  if (weightNz == nullptr || (*weightNz != 0 && *weightNz != 1)) {
    OPS_LOG_E("MegaMoeEcRouter", "weight_nz must be 0 or 1");
    return ge::GRAPH_FAILED;
  }
  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  const uint32_t cores = platform.GetCoreNumAic();
  if (cores == 0 || platform.GetCoreNumAiv() < 2 * cores) {
    OPS_LOG_E(kOpName, "router requires two vector cores per cube core");
    return ge::GRAPH_FAILED;
  }
  MegaMoeEcRouterTilingData data;
  data.set_workers(2 * cores);
  data.set_rows(static_cast<uint32_t>(rows));
  auto* raw = context->GetRawTilingData();
  size_t* workspace = context->GetWorkspaceSizes(1);
  if (raw == nullptr || raw->GetData() == nullptr ||
      raw->GetCapacity() < data.GetDataSize() || workspace == nullptr) {
    return ge::GRAPH_FAILED;
  }
  data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
  raw->SetDataSize(data.GetDataSize());
  context->SetBlockDim(cores);
  context->SetTilingKey(static_cast<uint64_t>(*weightNz));
  // The OPP wrapper needs system workspace even when all user scratch
  // lives in the symmetric window.
  workspace[0] = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
  return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_OPTILING(MegaMoeEcRouter).Tiling(TilingFunc);
}  // namespace optiling
