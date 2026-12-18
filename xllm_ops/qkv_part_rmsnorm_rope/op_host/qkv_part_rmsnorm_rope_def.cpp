/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#include "register/op_def_registry.h"

namespace ops {
class QkvPartRmsnormRope : public OpDef {
 public:
  explicit QkvPartRmsnormRope(const char* name) : OpDef(name) {
    for (auto input : {"x", "weight", "gamma"}) {
      this->Input(input)
          .ParamType(REQUIRED)
          .DataType({ge::DT_BF16})
          .Format({ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND})
          .AutoContiguous();
    }
    this->Input("rope")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .AutoContiguous();
    this->Output("y")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Attr("part").AttrType(REQUIRED).Int();

    OpAICoreConfig config;
    config.DynamicCompileStaticFlag(true)
        .DynamicShapeSupportFlag(true)
        .ExtendCfgInfo("opFile.value", "qkv_part_rmsnorm_rope");
    this->AICore().AddConfig("ascend910b", config);
    this->AICore().AddConfig("ascend910_93", config);
    this->AICore().AddConfig("ascend950", config);
  }
};
OP_ADD(QkvPartRmsnormRope);
}  // namespace ops
