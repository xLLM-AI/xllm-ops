/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm-ops/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <cstdint>

#include "register/op_def_registry.h"
#include "row_col_int8_quant_tiling.h"

namespace ge {
namespace {

ge::graphStatus infer_shape(gert::InferShapeContext* context) {
  const auto* x = context->GetInputShape(0);
  auto* q_row = context->GetOutputShape(0);
  auto* q_col = context->GetOutputShape(1);
  auto* row_max = context->GetOutputShape(2);
  auto* col_max = context->GetOutputShape(3);
  if (!x || !q_row || !q_col || !row_max || !col_max || x->GetDimNum() != 2) {
    return ge::GRAPH_FAILED;
  }
  const int64_t rows = x->GetDim(0);
  const int64_t cols = x->GetDim(1);
  // Propagate unknown dimensions until tiling sees the concrete matrix.
  if ((rows != -1 && (rows < 1 || rows > 4096)) ||
      (cols != -1 && (cols < 2 || cols > 4096 || cols % 2 != 0))) {
    return ge::GRAPH_FAILED;
  }
  *q_row = *x;
  *q_col = *x;
  row_max->SetDimNum(1);
  row_max->SetDim(0, rows);
  col_max->SetDimNum(1);
  col_max->SetDim(0, cols);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus infer_data_type(gert::InferDataTypeContext* context) {
  if (context->GetInputDataType(0) != ge::DT_FLOAT16) {
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(0, ge::DT_INT8);
  context->SetOutputDataType(1, ge::DT_INT8);
  context->SetOutputDataType(2, ge::DT_FLOAT);
  context->SetOutputDataType(3, ge::DT_FLOAT);
  return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_INFERSHAPE(RowColInt8Quant)
    .InferShape(infer_shape)
    .InferDataType(infer_data_type);
}  // namespace ge
