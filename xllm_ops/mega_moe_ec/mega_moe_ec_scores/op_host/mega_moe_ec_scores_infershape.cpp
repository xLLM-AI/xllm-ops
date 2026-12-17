/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 根据 EP 规模推导汇聚后的 BF16 分数矩阵，行数按卡数扩展，专家列数不变。

#include "../../common/mega_moe_ec_metadata_contract.h"

namespace ge {
namespace {

ge::graphStatus InferShape(gert::InferShapeContext* context) {
  return ops::mega_moe_ec_metadata::kScores.InferShape(context);
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
  return ops::mega_moe_ec_metadata::kScores.InferDataType(context);
}

}  // namespace

IMPL_OP_INFERSHAPE(MegaMoeEcScores)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ge
