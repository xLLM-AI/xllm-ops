/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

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
