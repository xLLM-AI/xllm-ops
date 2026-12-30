/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#include "register/op_def_registry.h"

namespace ops {
class FusedMatmulAddRmsNormBias : public OpDef {
public:
    explicit FusedMatmulAddRmsNormBias(const char* name) : OpDef(name)
    {
        // Inputs: x [rows,hidden] or [batch,seq,hidden] BF16,
        // weight [columns,hidden] BF16, residual matching x leading dims
        // + [columns] BF16, gamma [columns] BF16, beta [columns] BF16 (optional).
        for (auto input : {"x", "weight", "residual", "gamma"}) {
            this->Input(input)
                .ParamType(REQUIRED)
                .DataType({ge::DT_BF16})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND})
                .AutoContiguous();
        }
        this->Input("beta")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        // Outputs: y [rows,columns] BF16, rstd [rows,1] FP32,
        // x_out [rows,columns] BF16.
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("rstd")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("x_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opFile.value", "fused_matmul_add_rms_norm_bias");
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(FusedMatmulAddRmsNormBias);
}  // namespace ops
