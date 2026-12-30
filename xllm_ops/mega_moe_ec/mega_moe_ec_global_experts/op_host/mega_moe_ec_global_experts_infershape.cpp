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
  if (!c->GetInputShape(4) || !c->GetInputShape(5) || !c->GetInputShape(7) ||
      c->GetInputShape(4)->GetDimNum() != 1 ||
      c->GetInputShape(5)->GetDimNum() != 3 ||
      c->GetInputShape(7)->GetDimNum() != 2)
    return GRAPH_FAILED;
  const int64_t local = c->GetInputShape(5)->GetDim(0);
  const int64_t capacity = c->GetInputShape(4)->GetDim(0);
  const int64_t w = c->GetInputShape(7)->GetDim(0);
  const int64_t width = w < 0 ? -1 : w / 2;
  if (local == 0 || (local > 0 && kExperts % local) || capacity > INT32_MAX)
    return GRAPH_FAILED;
  const int64_t ep = local < 0 ? -1 : kExperts / local,
                stride = (rows + kSlotAlignment - 1) / kSlotAlignment *
                         kSlotAlignment;
  auto* y0 = c->GetOutputShape(0);
  if (!y0) return GRAPH_FAILED;
  y0->SetDimNum(2);
  y0->SetDim(0, local);
  y0->SetDim(1, (rows < 0 || ep < 0) ? -1 : ep * stride);
  auto* y1 = c->GetOutputShape(1);
  if (!y1) return GRAPH_FAILED;
  y1->SetDimNum(2);
  y1->SetDim(0, (local < 0 || capacity < 0) ? -1 : local * capacity);
  y1->SetDim(1, kHidden);
  auto* y2 = c->GetOutputShape(2);
  if (!y2) return GRAPH_FAILED;
  y2->SetDimNum(2);
  y2->SetDim(0, rows);
  y2->SetDim(1, width);
  return GRAPH_SUCCESS;
}
graphStatus InferDataType(gert::InferDataTypeContext* c) {
  if (!c) return GRAPH_FAILED;
  c->SetOutputDataType(0, ge::DT_INT32);
  c->SetOutputDataType(1, ge::DT_BF16);
  c->SetOutputDataType(2, ge::DT_BF16);
  return GRAPH_SUCCESS;
}
}  // namespace
IMPL_OP_INFERSHAPE(MegaMoeEcGlobalExperts)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ge
