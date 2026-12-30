/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 从本卡专家数反推 EP 规模，推导每个全局专家在本卡的 FP32 槽位切片长度。

#include "../../common/mega_moe_ec_metadata_contract.h"

namespace ge {
namespace {

ge::graphStatus InferShape(gert::InferShapeContext* context) {
  return ops::mega_moe_ec_metadata::kSlots.InferShape(context);
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
  return ops::mega_moe_ec_metadata::kSlots.InferDataType(context);
}

}  // namespace

IMPL_OP_INFERSHAPE(MegaMoeEcSlots)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ge
