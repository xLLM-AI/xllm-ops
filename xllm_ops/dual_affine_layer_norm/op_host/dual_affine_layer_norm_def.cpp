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

#include "register/op_def_registry.h"

namespace ops {
class DualAffineLayerNorm final : public OpDef {
 public:
  explicit DualAffineLayerNorm(const char* name) : OpDef(name) {
    for (const char* input : {"x", "gamma1", "beta1", "gamma2", "beta2"}) {
      Input(input)
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_BF16})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    }
    for (const char* output : {"y1", "y2"}) {
      Output(output)
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_BF16})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    }
    Attr("epsilon").AttrType(OPTIONAL).Float(1e-5f);
    AICore().AddConfig("ascend910_93");
  }
};
OP_ADD(DualAffineLayerNorm);
}  // namespace ops
