/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#include <vector>

#include "register/op_def_registry.h"

namespace ops {

class FusedGatedInjectGroupRmsNorm : public OpDef {
 public:
  explicit FusedGatedInjectGroupRmsNorm(const char* name) : OpDef(name) {
    const std::vector<ge::DataType> types = {
        ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT};
    const std::vector<ge::Format> formats(types.size(), ge::FORMAT_ND);

    this->Input("residual")
        .ParamType(REQUIRED)
        .DataType(types)
        .Format(formats)
        .UnknownShapeFormat(formats)
        .AutoContiguous();
    this->Input("output")
        .ParamType(REQUIRED)
        .DataType(types)
        .Format(formats)
        .UnknownShapeFormat(formats)
        .AutoContiguous();
    this->Input("gate")
        .ParamType(REQUIRED)
        .DataType(types)
        .Format(formats)
        .UnknownShapeFormat(formats)
        .AutoContiguous();
    this->Input("weight")
        .ParamType(REQUIRED)
        .DataType(types)
        .Format(formats)
        .UnknownShapeFormat(formats)
        .AutoContiguous();

    this->Output("normed")
        .ParamType(REQUIRED)
        .DataType(types)
        .Format(formats)
        .UnknownShapeFormat(formats)
        .AutoContiguous();
    this->Output("residual_out")
        .ParamType(REQUIRED)
        .DataType(types)
        .Format(formats)
        .UnknownShapeFormat(formats)
        .AutoContiguous();

    this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6f);
    this->Attr("add_gamma_offset").AttrType(OPTIONAL).Bool(true);

    OpAICoreConfig config;
    config.DynamicCompileStaticFlag(true)
        .DynamicFormatFlag(false)
        .DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true)
        .NeedCheckSupportFlag(false);
    this->AICore().AddConfig("ascend910b", config);
    this->AICore().AddConfig("ascend910_93", config);
    this->AICore().AddConfig("ascend950", config);
  }
};

OP_ADD(FusedGatedInjectGroupRmsNorm);

}  // namespace ops
