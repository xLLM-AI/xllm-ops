/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#include <vector>

#include "register/op_def_registry.h"

namespace ops {

class FusedGdnConvQkvGate : public OpDef {
 public:
  explicit FusedGdnConvQkvGate(const char* name) : OpDef(name) {
    const std::vector<ge::DataType> floatTypes = {
        ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT};
    const std::vector<ge::Format> fmts(floatTypes.size(), ge::FORMAT_ND);
    const std::vector<ge::DataType> intTypes(floatTypes.size(), ge::DT_INT32);
    const std::vector<ge::DataType> boolTypes(floatTypes.size(), ge::DT_BOOL);
    const std::vector<ge::DataType> fp32Types(floatTypes.size(), ge::DT_FLOAT);

    this->Input("qkv")
        .ParamType(REQUIRED)
        .DataType(floatTypes)
        .Format(fmts)
        .UnknownShapeFormat(fmts)
        .AutoContiguous();
    this->Input("conv_weight")
        .ParamType(REQUIRED)
        .DataType(floatTypes)
        .Format(fmts)
        .UnknownShapeFormat(fmts)
        .AutoContiguous();
    this->Input("conv_cache")
        .ParamType(REQUIRED)
        .DataType(floatTypes)
        .Format(fmts)
        .UnknownShapeFormat(fmts)
        .AutoContiguous();
    this->Input("cu_seqlens")
        .ParamType(REQUIRED)
        .DataType(intTypes)
        .Format(fmts)
        .UnknownShapeFormat(fmts)
        .AutoContiguous();
    this->Input("conv_read_indices")
        .ParamType(REQUIRED)
        .DataType(intTypes)
        .Format(fmts)
        .UnknownShapeFormat(fmts)
        .AutoContiguous();
    this->Input("conv_write_indices")
        .ParamType(REQUIRED)
        .DataType(intTypes)
        .Format(fmts)
        .UnknownShapeFormat(fmts)
        .AutoContiguous();
    this->Input("initial_state")
        .ParamType(REQUIRED)
        .DataType(boolTypes)
        .Format(fmts)
        .UnknownShapeFormat(fmts)
        .AutoContiguous();
    this->Input("a")
        .ParamType(REQUIRED)
        .DataType(floatTypes)
        .Format(fmts)
        .UnknownShapeFormat(fmts)
        .AutoContiguous();
    this->Input("b")
        .ParamType(REQUIRED)
        .DataType(floatTypes)
        .Format(fmts)
        .UnknownShapeFormat(fmts)
        .AutoContiguous();
    this->Input("a_log")
        .ParamType(REQUIRED)
        .DataType(fp32Types)
        .Format(fmts)
        .UnknownShapeFormat(fmts)
        .AutoContiguous();
    this->Input("dt_bias")
        .ParamType(REQUIRED)
        .DataType(fp32Types)
        .Format(fmts)
        .UnknownShapeFormat(fmts)
        .AutoContiguous();

    this->Output("q_out")
        .ParamType(REQUIRED)
        .DataType(floatTypes)
        .Format(fmts)
        .UnknownShapeFormat(fmts)
        .AutoContiguous();
    this->Output("k_out")
        .ParamType(REQUIRED)
        .DataType(floatTypes)
        .Format(fmts)
        .UnknownShapeFormat(fmts)
        .AutoContiguous();
    this->Output("v_out")
        .ParamType(REQUIRED)
        .DataType(floatTypes)
        .Format(fmts)
        .UnknownShapeFormat(fmts)
        .AutoContiguous();
    this->Output("g_out")
        .ParamType(REQUIRED)
        .DataType(floatTypes)
        .Format(fmts)
        .UnknownShapeFormat(fmts)
        .AutoContiguous();
    this->Output("beta_out")
        .ParamType(REQUIRED)
        .DataType(floatTypes)
        .Format(fmts)
        .UnknownShapeFormat(fmts)
        .AutoContiguous();
    this->Output("conv_cache_out")
        .ParamType(REQUIRED)
        .DataType(floatTypes)
        .Format(fmts)
        .UnknownShapeFormat(fmts)
        .AutoContiguous();

    this->Attr("key_dim").AttrType(REQUIRED).Int();
    this->Attr("value_dim").AttrType(REQUIRED).Int();
    this->Attr("compute_gate").AttrType(OPTIONAL).Bool(true);
    this->Attr("cache_col_offset").AttrType(OPTIONAL).Int(0);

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

OP_ADD(FusedGdnConvQkvGate);

}  // namespace ops
