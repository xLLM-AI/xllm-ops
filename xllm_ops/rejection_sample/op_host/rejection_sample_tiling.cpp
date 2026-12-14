/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "rejection_sample_tiling.h"

#include <algorithm>
#include <limits>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
bool matches(const gert::StorageShape* shape, const gert::Shape& expected) {
  return shape != nullptr && shape->GetStorageShape() == expected;
}

ge::graphStatus tile(gert::TilingContext* context) {
  const auto* target = context->GetRequiredInputShape(0);
  if (target == nullptr || target->GetStorageShape().GetDimNum() != 3) {
    return ge::GRAPH_FAILED;
  }
  const auto& shape = target->GetStorageShape();
  const int64_t batch = shape.GetDim(0);
  const int64_t width = shape.GetDim(1);
  const int64_t vocab = shape.GetDim(2);
  // Limit the variable-sized histogram and token row kept in unified buffer.
  if (batch <= 0 || batch > std::numeric_limits<int32_t>::max() || width < 2 ||
      width > 128 || vocab <= 0 || vocab > (1 << 20) ||
      !matches(context->GetRequiredInputShape(1), {batch, width - 1}) ||
      !matches(context->GetOutputShape(0), {batch, width})) {
    return ge::GRAPH_FAILED;
  }
  const auto* draft = context->GetOptionalInputShape(2);
  const auto* uniforms = context->GetOptionalInputShape(3);
  const auto* mask = context->GetOptionalInputShape(4);
  if ((draft && (!matches(draft, {batch, width - 1, vocab}) ||
                 context->GetOptionalInputDesc(2)->GetDataType() !=
                     context->GetRequiredInputDesc(0)->GetDataType())) ||
      (uniforms && !matches(uniforms, {batch, width})) ||
      (mask && (!uniforms || !matches(mask, {batch})))) {
    return ge::GRAPH_FAILED;
  }
  const uint32_t cores =
      platform_ascendc::PlatformAscendC(context->GetPlatformInfo())
          .GetCoreNumAiv();
  if (cores == 0) {
    return ge::GRAPH_FAILED;
  }
  RejectionSampleTilingData data;
  data.set_batch(static_cast<uint32_t>(batch));
  data.set_width(static_cast<uint32_t>(width));
  data.set_vocab(static_cast<uint32_t>(vocab));
  context->SetBlockDim(std::min(cores, static_cast<uint32_t>(batch)));
  auto* raw = context->GetRawTilingData();
  if (raw == nullptr || raw->GetCapacity() < data.GetDataSize()) {
    return ge::GRAPH_FAILED;
  }
  data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
  raw->SetDataSize(data.GetDataSize());
  return ge::GRAPH_SUCCESS;
}
}  // namespace
IMPL_OP_OPTILING(RejectionSample).Tiling(tile);
}  // namespace optiling
