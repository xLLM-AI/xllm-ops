/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "register/op_def_registry.h"

namespace ops {

class FusedGdnConvQkvGate : public OpDef {
public:
    explicit FusedGdnConvQkvGate(const char *name) : OpDef(name)
    {
        // Each list has one entry per compile instantiation (element i pairs
        // across tensors): instantiation 0 = bf16, 1 = fp16, 2 = fp32. The
        // index/flag tensors repeat their single dtype; a_log/dt_bias are
        // always fp32.
        const std::vector<ge::DataType> floatTypes = {ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT};
        const std::vector<ge::DataType> int32Types = {ge::DT_INT32, ge::DT_INT32, ge::DT_INT32};
        const std::vector<ge::DataType> boolTypes = {ge::DT_BOOL, ge::DT_BOOL, ge::DT_BOOL};
        const std::vector<ge::DataType> fp32Types = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
        const std::vector<ge::Format> ndFormats = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

        this->Input("qkv").ParamType(REQUIRED).DataType(floatTypes).FormatList(ndFormats).AutoContiguous();
        this->Input("conv_weight").ParamType(REQUIRED).DataType(floatTypes).FormatList(ndFormats).AutoContiguous();
        this->Input("conv_cache").ParamType(REQUIRED).DataType(floatTypes).FormatList(ndFormats).AutoContiguous();
        this->Input("cu_seqlens").ParamType(REQUIRED).DataType(int32Types).FormatList(ndFormats).AutoContiguous();
        this->Input("conv_read_indices")
            .ParamType(REQUIRED)
            .DataType(int32Types)
            .FormatList(ndFormats)
            .AutoContiguous();
        this->Input("conv_write_indices")
            .ParamType(REQUIRED)
            .DataType(int32Types)
            .FormatList(ndFormats)
            .AutoContiguous();
        this->Input("initial_state").ParamType(REQUIRED).DataType(boolTypes).FormatList(ndFormats).AutoContiguous();
        this->Input("a").ParamType(REQUIRED).DataType(floatTypes).FormatList(ndFormats).AutoContiguous();
        this->Input("b").ParamType(REQUIRED).DataType(floatTypes).FormatList(ndFormats).AutoContiguous();
        this->Input("a_log").ParamType(REQUIRED).DataType(fp32Types).FormatList(ndFormats).AutoContiguous();
        this->Input("dt_bias").ParamType(REQUIRED).DataType(fp32Types).FormatList(ndFormats).AutoContiguous();

        this->Output("q_out").ParamType(REQUIRED).DataType(floatTypes).FormatList(ndFormats).AutoContiguous();
        this->Output("k_out").ParamType(REQUIRED).DataType(floatTypes).FormatList(ndFormats).AutoContiguous();
        this->Output("v_out").ParamType(REQUIRED).DataType(floatTypes).FormatList(ndFormats).AutoContiguous();
        this->Output("g_out").ParamType(REQUIRED).DataType(floatTypes).FormatList(ndFormats).AutoContiguous();
        this->Output("beta_out").ParamType(REQUIRED).DataType(floatTypes).FormatList(ndFormats).AutoContiguous();
        this->Output("conv_cache_out").ParamType(REQUIRED).DataType(floatTypes).FormatList(ndFormats).AutoContiguous();

        this->Attr("key_dim").AttrType(REQUIRED).Int();
        this->Attr("value_dim").AttrType(REQUIRED).Int();
        this->Attr("compute_gate").AttrType(OPTIONAL).Bool(true);
        this->Attr("cache_col_offset").AttrType(OPTIONAL).Int(0);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("coreType.value", "AiCore");

        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(FusedGdnConvQkvGate);

}  // namespace ops
