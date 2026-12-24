/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#include "../op_kernel/mega_sfa_dcp_tiling_data.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {

ge::graphStatus InferShapeMegaSfaDcp(gert::InferShapeContext* context) {
  const auto* ql_nope = context->GetRequiredInputShape(
      static_cast<uint32_t>(mega_sfa_dcp_tiling::Input::QL_NOPE));
  auto* merged = context->GetOutputShape(0);
  if (!ql_nope || !merged || ql_nope->GetDimNum() != 3) {
    return ge::GRAPH_FAILED;
  }
  *merged = *ql_nope;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeMegaSfaDcp(gert::InferDataTypeContext* context) {
  if (context->SetOutputDataType(0, ge::DT_BF16) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_INFERSHAPE(MegaSfaDcp)
    .InferShape(InferShapeMegaSfaDcp)
    .InferDataType(InferDataTypeMegaSfaDcp);

}  // namespace ops
