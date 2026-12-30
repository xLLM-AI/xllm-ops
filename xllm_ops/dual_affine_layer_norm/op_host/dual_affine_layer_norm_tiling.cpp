/* Copyright 2026 The xLLM Authors.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *     http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "dual_affine_layer_norm_tiling.h"

#include <algorithm>
#include <cmath>

#include "op_common/log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
ge::graphStatus tiling(gert::TilingContext* context) {
  const gert::StorageShape* storage = context->GetInputShape(0);
  if (storage == nullptr) {
    OP_LOGE(context->GetNodeName(), "DualAffineLayerNorm: missing storage");
    return ge::GRAPH_FAILED;
  }
  const gert::Shape& x = storage->GetStorageShape();
  const auto* attrs = context->GetAttrs();
  if (attrs == nullptr) {
    OP_LOGE(context->GetNodeName(), "DualAffineLayerNorm: missing attrs");
    return ge::GRAPH_FAILED;
  }
  const float* epsilon = attrs->GetAttrPointer<float>(0);
  if (epsilon == nullptr) {
    OP_LOGE(context->GetNodeName(), "DualAffineLayerNorm: missing epsilon");
    return ge::GRAPH_FAILED;
  }
  const ge::DataType dtype = context->GetInputDesc(0)->GetDataType();
  if (x.GetDimNum() != 2 || x.GetDim(0) < 1 || x.GetDim(0) > 4096 ||
      x.GetDim(1) < 1 || x.GetDim(1) > 8192 || !std::isfinite(*epsilon) ||
      *epsilon < 1e-7f || *epsilon > 1e-2f ||
      (dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16)) {
    OP_LOGE(context->GetNodeName(),
            "DualAffineLayerNorm: invalid x or epsilon");
    return ge::GRAPH_FAILED;
  }
  for (size_t i = 1; i < 5; ++i) {
    const gert::StorageShape* p = context->GetInputShape(i);
    if (p == nullptr) {
      OP_LOGE(context->GetNodeName(), "DualAffineLayerNorm: missing p");
      return ge::GRAPH_FAILED;
    }
    if (p->GetStorageShape().GetDimNum() != 1 ||
        p->GetStorageShape().GetDim(0) != x.GetDim(1) ||
        context->GetInputDesc(i)->GetDataType() != dtype) {
      OP_LOGE(context->GetNodeName(),
              "DualAffineLayerNorm: invalid affine input");
      return ge::GRAPH_FAILED;
    }
  }
  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  auto* data = context->GetTilingData<DualAffineLayerNormTilingData>();
  data->rows = static_cast<uint32_t>(x.GetDim(0));
  data->cols = static_cast<uint32_t>(x.GetDim(1));
  data->aligned_cols = ((data->cols + 15) / 16) * 16;
  data->cores = std::min(data->rows, platform.GetCoreNumAiv());
  data->epsilon = *epsilon;
  context->SetBlockDim(data->cores);
  context->GetWorkspaceSizes(1)[0] = 0;
  return ge::GRAPH_SUCCESS;
}
}  // namespace
IMPL_OP_OPTILING(DualAffineLayerNorm).Tiling(tiling);
}  // namespace optiling
