/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Infer logical outputs from the SP shard and expert weight shards.
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "../../common/mega_moe_ec_window.h"
namespace ge {
namespace {
using namespace ::mega_moe_ec;
graphStatus InferShape(gert::InferShapeContext* c) {
  if (!c || !c->GetInputShape(0) || c->GetInputShape(0)->GetDimNum() != 2)
    return GRAPH_FAILED;
  const int64_t rows = c->GetInputShape(0)->GetDim(0);
  if (rows > kMaxRows) return GRAPH_FAILED;
  if (!c->GetInputShape(3) || !c->GetInputShape(4) || !c->GetInputShape(6) ||
      c->GetInputShape(3)->GetDimNum() != 1 ||
      c->GetInputShape(4)->GetDimNum() != 3 ||
      c->GetInputShape(6)->GetDimNum() != 2)
    return GRAPH_FAILED;
  const int64_t local = c->GetInputShape(4)->GetDim(0);
  const int64_t capacity = c->GetInputShape(3)->GetDim(0);
  if (local == 0 || (local > 0 && kExperts % local) || capacity > INT32_MAX)
    return GRAPH_FAILED;
  const int64_t ep = local < 0 ? -1 : kExperts / local,
                stride = (rows + kSlotAlignment - 1) / kSlotAlignment *
                         kSlotAlignment;
  const int64_t pitch = (rows + kBlock - 1) / kBlock * kBlock;
  const int64_t dims[][2] = {
      {rows < 0 ? -1 : rows + pitch, kExperts},
      {rows, kHidden},
      {local, rows < 0 || ep < 0 ? -1 : ep * stride},
      {local < 0 || capacity < 0 ? -1 : local * capacity, kHidden},
      {rows, kHidden}};
  for (size_t i = 0; i < 5; ++i) {
    auto* output = c->GetOutputShape(i);
    if (!output) return GRAPH_FAILED;
    output->SetDimNum(2);
    output->SetDim(0, dims[i][0]);
    output->SetDim(1, dims[i][1]);
  }
  return GRAPH_SUCCESS;
}
graphStatus InferDataType(gert::InferDataTypeContext* c) {
  if (!c) return GRAPH_FAILED;
  for (size_t i = 0; i < 5; ++i)
    c->SetOutputDataType(i, i == 2 ? ge::DT_INT32 : ge::DT_BF16);
  return GRAPH_SUCCESS;
}
}  // namespace
IMPL_OP_INFERSHAPE(MegaMoeEcOverlap)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ge
