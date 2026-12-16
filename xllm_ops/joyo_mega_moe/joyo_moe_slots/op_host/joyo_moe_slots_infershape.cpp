/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "../../common/joyo_moe_metadata_contract.h"

namespace ge {
namespace {

ge::graphStatus InferShape(gert::InferShapeContext* context) {
  return ops::joyo_metadata::kSlots.InferShape(context);
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
  return ops::joyo_metadata::kSlots.InferDataType(context);
}

}  // namespace

IMPL_OP_INFERSHAPE(JoyoMoeSlots)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ge
