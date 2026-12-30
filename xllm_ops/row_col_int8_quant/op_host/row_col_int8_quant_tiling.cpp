/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm-ops/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "row_col_int8_quant_tiling.h"

#include <algorithm>
#include <cstdint>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

ge::graphStatus tile(gert::TilingContext* context) {
  const auto* input = context->GetInputShape(0);
  const auto* desc = context->GetInputDesc(0);
  auto* info = context->GetPlatformInfo();
  auto* raw = context->GetRawTilingData();
  auto* workspace = context->GetWorkspaceSizes(1);
  if (!input || !desc || desc->GetDataType() != ge::DT_FLOAT16 || !info ||
      !raw || !raw->GetData() || !workspace) {
    return ge::GRAPH_FAILED;
  }
  const auto& shape = input->GetStorageShape();
  if (shape.GetDimNum() != 2) {
    return ge::GRAPH_FAILED;
  }
  const int64_t rows = shape.GetDim(0);
  const int64_t cols = shape.GetDim(1);
  if (rows < 1 || rows > 4096 || cols < 2 || cols > 4096 || cols % 2 != 0) {
    return ge::GRAPH_FAILED;
  }

  platform_ascendc::PlatformAscendC platform(info);
  const uint32_t cores = platform.GetCoreNumAiv();
  RowColInt8QuantTilingData tiling;
  if (cores == 0 || raw->GetCapacity() < tiling.GetDataSize()) {
    return ge::GRAPH_FAILED;
  }
  tiling.set_rows(static_cast<uint32_t>(rows));
  tiling.set_cols(static_cast<uint32_t>(cols));
  tiling.SaveToBuffer(raw->GetData(), raw->GetCapacity());
  raw->SetDataSize(tiling.GetDataSize());

  // Every 64 x 256 tile emits one FP32 maximum per row and column.
  const uint32_t tiles =
      static_cast<uint32_t>(((rows + 63) / 64) * ((cols + 255) / 256));
  context->SetBlockDim(std::min({48u, cores, tiles}));
  workspace[0] =
      platform.GetLibApiWorkSpaceSize() + tiles * (64 + 256) * sizeof(float);
  return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_OPTILING(RowColInt8Quant).Tiling(tile);
}  // namespace optiling
