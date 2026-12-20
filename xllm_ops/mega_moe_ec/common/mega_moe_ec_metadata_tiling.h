/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 为分数和槽位通信核校验同步地址和张量布局，分配矢量核并上报工作区大小。

#pragma once

#include "log/ops_log.h"
#include "mega_moe_ec_metadata_contract.h"
#include "tiling/platform/platform_ascendc.h"

namespace ops::mega_moe_ec_metadata {

template <class TilingData>
ge::graphStatus Tile(gert::TilingContext* context, const Contract& contract) {
  if (context == nullptr || context->GetPlatformInfo() == nullptr ||
      context->GetAttrs() == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto* sync = context->GetAttrs()->GetAttrPointer<int64_t>(0);
  if (sync == nullptr || *sync <= 0) {
    OPS_LOG_E(contract.name, "a valid SHMEM FFTS configuration is required");
    return ge::GRAPH_FAILED;
  }
  const auto* input = context->GetInputShape(0);
  const auto* output = context->GetOutputShape(0);
  const auto* inDesc = context->GetInputDesc(0);
  const auto* outDesc = context->GetOutputDesc(0);
  Geometry geometry{};
  if (input == nullptr || output == nullptr || inDesc == nullptr ||
      outDesc == nullptr || inDesc->GetDataType() != contract.dtype ||
      outDesc->GetDataType() != contract.dtype ||
      inDesc->GetStorageFormat() != ge::FORMAT_ND ||
      outDesc->GetStorageFormat() != ge::FORMAT_ND ||
      input->GetOriginShape() != input->GetStorageShape() ||
      !contract.Resolve(
          input->GetStorageShape(), context->GetAttrs(), false, geometry) ||
      !geometry.MatchesOutput(output->GetStorageShape()) ||
      !geometry.MatchesOutput(output->GetOriginShape())) {
    OPS_LOG_E(contract.name,
              "invalid metadata shape, EP size or tensor layout");
    return ge::GRAPH_FAILED;
  }

  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  const uint32_t cores = platform.GetCoreNumAic();
  if (cores == 0 || platform.GetCoreNumAiv() < 2 * cores) {
    OPS_LOG_E(contract.name,
              "metadata exchange needs two vector cores per cube core");
    return ge::GRAPH_FAILED;
  }

  TilingData data;
  data.set_sync(static_cast<uint64_t>(*sync));
  data.set_workers(2 * cores);
  data.set_extent(static_cast<uint32_t>(geometry.extent));
  data.set_ep_size(static_cast<uint32_t>(geometry.epSize));
  auto* raw = context->GetRawTilingData();
  auto* workspace = context->GetWorkspaceSizes(1);
  if (raw == nullptr || raw->GetData() == nullptr ||
      raw->GetCapacity() < data.GetDataSize() || workspace == nullptr) {
    return ge::GRAPH_FAILED;
  }
  data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
  raw->SetDataSize(data.GetDataSize());
  context->SetBlockDim(cores);
  context->SetTilingKey(0);
  // The OPP wrapper needs system workspace even when all user scratch
  // lives in the symmetric window.
  workspace[0] = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
  return ge::GRAPH_SUCCESS;
}

}  // namespace ops::mega_moe_ec_metadata
