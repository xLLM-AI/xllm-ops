/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Infer logical outputs from the SP shard and expert weight shards.
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "../../common/mega_moe_ec_world.h"
namespace ge {
namespace {
using namespace ::mega_moe_ec;
graphStatus InferShape(gert::InferShapeContext* c) {
  if (!c || !c->GetInputShape(0) || c->GetInputShape(0)->GetDimNum() != 2)
    return GRAPH_FAILED;
  const int64_t rows = c->GetInputShape(0)->GetDim(0);
  if (rows > kMaxRows) return GRAPH_FAILED;
  auto* y0 = c->GetOutputShape(0);
  if (!y0) return GRAPH_FAILED;
  y0->SetDimNum(2);
  y0->SetDim(0, rows);
  y0->SetDim(1, kHidden);
  return GRAPH_SUCCESS;
}
graphStatus InferDataType(gert::InferDataTypeContext* c) {
  if (!c) return GRAPH_FAILED;
  c->SetOutputDataType(0, ge::DT_BF16);
  return GRAPH_SUCCESS;
}
}  // namespace
IMPL_OP_INFERSHAPE(MegaMoeEcFinalize)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ge
