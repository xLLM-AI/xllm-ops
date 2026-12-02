/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "qkv_projection_rmsnorm_rope_gate_contract.h"
#include "qkv_projection_rmsnorm_rope_gate_tiling.h"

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
    HeadGeometry heads{};
    if (x == nullptr || weight == nullptr || qGamma == nullptr || kGamma == nullptr || rope == nullptr
        || !CheckShapes(x->GetStorageShape(), weight->GetStorageShape(), qGamma->GetStorageShape(),
                        kGamma->GetStorageShape(), rope->GetStorageShape(), false, heads)) {
        return ge::GRAPH_FAILED;
    }

    const auto* attrs = context->GetAttrs();
    const auto* shift = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(0);
    const int64_t kShift = shift == nullptr ? 1 : *shift;
    if (kShift < 0 || kShift > 2 || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    if (platform.GetCoreNumAic() < kBlocks || platform.GetCoreNumAiv() < 2 * kBlocks) {
        return ge::GRAPH_FAILED;
    }

    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (workspace == nullptr || raw == nullptr || raw->GetData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    QkvProjectionRmsnormRopeGateTilingData data;
    data.set_rows(static_cast<int32_t>(x->GetStorageShape().GetDim(1)));
    const auto columns = static_cast<int32_t>(weight->GetStorageShape().GetDim(0));
    data.set_kShift(columns == kReferenceColumns ? static_cast<int32_t>(kShift) : 0);
    data.set_qHeads(heads.qHeads);
    data.set_kvHeads(heads.kvHeads);
    data.set_columns(columns);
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

IMPL_OP_OPTILING(QkvProjectionRmsnormRopeGate).Tiling(Tiling);
}  // namespace optiling
