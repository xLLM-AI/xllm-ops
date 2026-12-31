/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#include "qkv_projection_rmsnorm_rope_gate_tiling.h"

#include <algorithm>

#include "qkv_projection_rmsnorm_rope_gate_contract.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
using namespace qkvrg;

ge::graphStatus Tiling(gert::TilingContext* context)
{
    const auto* x = context->GetInputShape(0);
    const auto* weight = context->GetInputShape(1);
    const auto* qGamma = context->GetInputShape(2);
    const auto* kGamma = context->GetInputShape(3);
    const auto* rope = context->GetInputShape(4);
    if (weight == nullptr) {
      return ge::GRAPH_FAILED;
    }
    // The weight is row-major or fractal NZ (as the built-in matmul takes it).
    // In both, its origin shape is the logical [columns, hidden]: an NZ weight
    // is handed over with that shape and its padded storage shape [hidden / 16,
    // ceil(columns / 16), 16, 16] on the side, as torch_npu hands it to the
    // built-in matmul. A caller that announces the storage shape alone is
    // understood as well, as long as the column count is a multiple of 16.
    const auto* weightDesc = context->GetInputDesc(1);
    const auto weightFormat =
        weightDesc == nullptr ? ge::FORMAT_RESERVED
                              : static_cast<ge::Format>(ge::GetPrimaryFormat(
                                    weightDesc->GetStorageFormat()));
    gert::Shape weightShape = weight->GetOriginShape();
    if (weightFormat == ge::FORMAT_FRACTAL_NZ && weightShape.GetDimNum() == 4) {
      weightShape =
          gert::Shape{weightShape.GetDim(1) * 16, weightShape.GetDim(0) * 16};
    }
    HeadGeometry heads{};
    if (x == nullptr || qGamma == nullptr || kGamma == nullptr ||
        rope == nullptr ||
        (weightFormat != ge::FORMAT_ND &&
         weightFormat != ge::FORMAT_FRACTAL_NZ) ||
        !CheckShapes(x->GetStorageShape(),
                     weightShape,
                     qGamma->GetStorageShape(),
                     kGamma->GetStorageShape(),
                     rope->GetStorageShape(),
                     false,
                     heads)) {
      return ge::GRAPH_FAILED;
    }

    const auto* attrs = context->GetAttrs();
    const auto* shift = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(0);
    const int64_t kShift = shift == nullptr ? 1 : *shift;
    if (kShift < 0 || kShift > 2 || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const bool isA5 =
        platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950;
    if (weightFormat == ge::FORMAT_FRACTAL_NZ &&
        (!isA5 || !FitsNzStride(weightShape.GetDim(0)))) {
      return ge::GRAPH_FAILED;
    }
    const uint32_t blocks =
        isA5 ? std::min<uint32_t>(platform.GetCoreNumAic(), kMaxA5Blocks)
             : kBlocks;
    if (blocks == 0 || platform.GetCoreNumAic() < blocks ||
        platform.GetCoreNumAiv() < 2 * blocks) {
      return ge::GRAPH_FAILED;
    }

    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (workspace == nullptr || raw == nullptr || raw->GetData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    QkvProjectionRmsnormRopeGateTilingData data;
    data.set_rows(static_cast<int32_t>(x->GetStorageShape().GetDim(1)));
    const auto columns = static_cast<int32_t>(weightShape.GetDim(0));
    data.set_weightNz(weightFormat == ge::FORMAT_FRACTAL_NZ ? 1 : 0);
    data.set_kShift(columns == kReferenceColumns ? static_cast<int32_t>(kShift) : 0);
    data.set_qHeads(heads.qHeads);
    data.set_kvHeads(heads.kvHeads);
    // A missing gate output requests only full Q/K/V heads. Both Cube and
    // Vector derive their task counts from this same projection width.
    const bool withGate = context->GetOutputShape(3) != nullptr;
    if (!isA5 && !withGate) {
        return ge::GRAPH_FAILED;
    }
    data.set_columns(withGate ? columns : columns - heads.qHeads);
    if (data.GetDataSize() > raw->GetCapacity()) {
        return ge::GRAPH_FAILED;
    }
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    workspace[0] =
        platform.GetLibApiWorkSpaceSize() + blocks * WorkspacePerBlock(isA5);
    context->SetBlockDim(blocks);
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(QkvProjectionRmsnormRopeGate).Tiling(Tiling);
}  // namespace optiling
