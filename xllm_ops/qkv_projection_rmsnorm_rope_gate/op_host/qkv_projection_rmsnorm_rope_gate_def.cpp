/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#include "register/op_def_registry.h"

namespace ops {
class QkvProjectionRmsnormRopeGate : public OpDef {
public:
    explicit QkvProjectionRmsnormRopeGate(const char* name) : OpDef(name)
    {
        // The packed weight contains Q, interleaved K/V heads and gate columns.
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        // The weight as the built-in matmul takes it: in its row-major storage,
        // or in the fractal NZ storage that torch_npu's npu_format_cast
        // produces once, when the model is loaded. The tiling reads which of
        // the two arrived.
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ})
            .AutoContiguous();
        for (auto input : {"q_gamma", "k_gamma"}) {
          this->Input(input)
              .ParamType(REQUIRED)
              .DataType({ge::DT_BF16, ge::DT_BF16})
              .Format({ge::FORMAT_ND, ge::FORMAT_ND})
              .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
              .AutoContiguous();
        }
        this->Input("rope")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        for (auto output : {"q", "k", "v"}) {
          this->Output(output)
              .ParamType(REQUIRED)
              .DataType({ge::DT_BF16, ge::DT_BF16})
              .Format({ge::FORMAT_ND, ge::FORMAT_ND})
              .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        }
        this->Output("gate")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("k_shift").AttrType(OPTIONAL).Int(1);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opFile.value", "qkv_projection_rmsnorm_rope_gate");
        this->AICore().AddConfig("ascend910_93", config);
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(QkvProjectionRmsnormRopeGate);
}  // namespace ops
