/* Copyright 2026 The xLLM Authors.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *     http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

namespace ge {
namespace {
ge::graphStatus infer_shape(gert::InferShapeContext* context) {
  const gert::Shape* x = context->GetInputShape(0);
  if (x == nullptr) {
    OP_LOGE(context->GetNodeName(), "DualAffineLayerNorm: missing x");
    return ge::GRAPH_FAILED;
  }
  for (size_t i = 0; i < 2; ++i) {
    gert::Shape* y = context->GetOutputShape(i);
    if (y == nullptr) {
      OP_LOGE(context->GetNodeName(), "DualAffineLayerNorm: missing y");
      return ge::GRAPH_FAILED;
    }
    *y = *x;
  }
  return GRAPH_SUCCESS;
}
ge::graphStatus infer_dtype(gert::InferDataTypeContext* context) {
  context->SetOutputDataType(0, context->GetInputDataType(0));
  context->SetOutputDataType(1, context->GetInputDataType(0));
  return GRAPH_SUCCESS;
}
}  // namespace
IMPL_OP_INFERSHAPE(DualAffineLayerNorm)
    .InferShape(infer_shape)
    .InferDataType(infer_dtype);
}  // namespace ge
