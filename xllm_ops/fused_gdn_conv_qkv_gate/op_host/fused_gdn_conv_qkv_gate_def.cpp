#include "register/op_def_registry.h"

#include <vector>

namespace ops {

class FusedGdnConvQkvGate : public OpDef {
public:
    explicit FusedGdnConvQkvGate(const char* name) : OpDef(name)
    {
        const std::vector<ge::DataType> xTypes = {ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT};
        const std::vector<ge::DataType> idxTypes = {ge::DT_INT32, ge::DT_INT32, ge::DT_INT32};
        const std::vector<ge::DataType> boolTypes = {ge::DT_BOOL, ge::DT_BOOL, ge::DT_BOOL};
        const std::vector<ge::DataType> fp32Types = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
        const std::vector<ge::Format> ndFormats = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

        this->Input("qkv").ParamType(REQUIRED).DataType(xTypes).FormatList(ndFormats).AutoContiguous();
        this->Input("conv_weight").ParamType(REQUIRED).DataType(xTypes).FormatList(ndFormats).AutoContiguous();
        this->Input("conv_cache").ParamType(REQUIRED).DataType(xTypes).FormatList(ndFormats).AutoContiguous();
        this->Input("cu_seqlens").ParamType(REQUIRED).DataType(idxTypes).FormatList(ndFormats).AutoContiguous();
        this->Input("conv_read_indices").ParamType(REQUIRED).DataType(idxTypes).FormatList(ndFormats).AutoContiguous();
        this->Input("conv_write_indices").ParamType(REQUIRED).DataType(idxTypes).FormatList(ndFormats).AutoContiguous();
        this->Input("initial_state").ParamType(REQUIRED).DataType(boolTypes).FormatList(ndFormats).AutoContiguous();
        this->Input("a").ParamType(REQUIRED).DataType(xTypes).FormatList(ndFormats).AutoContiguous();
        this->Input("b").ParamType(REQUIRED).DataType(xTypes).FormatList(ndFormats).AutoContiguous();
        this->Input("a_log").ParamType(REQUIRED).DataType(fp32Types).FormatList(ndFormats).AutoContiguous();
        this->Input("dt_bias").ParamType(REQUIRED).DataType(fp32Types).FormatList(ndFormats).AutoContiguous();

        this->Attr("key_dim").AttrType(REQUIRED).Int();
        this->Attr("value_dim").AttrType(REQUIRED).Int();
        this->Attr("compute_gate").AttrType(OPTIONAL).Bool(true);
        this->Attr("cache_col_offset").AttrType(OPTIONAL).Int(0);

        this->Output("q_out").ParamType(REQUIRED).DataType(xTypes).FormatList(ndFormats).AutoContiguous();
        this->Output("k_out").ParamType(REQUIRED).DataType(xTypes).FormatList(ndFormats).AutoContiguous();
        this->Output("v_out").ParamType(REQUIRED).DataType(xTypes).FormatList(ndFormats).AutoContiguous();
        this->Output("g_out").ParamType(REQUIRED).DataType(xTypes).FormatList(ndFormats).AutoContiguous();
        this->Output("beta_out").ParamType(REQUIRED).DataType(xTypes).FormatList(ndFormats).AutoContiguous();
        this->Output("conv_cache_out").ParamType(REQUIRED).DataType(xTypes).FormatList(ndFormats).AutoContiguous();

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(false)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false)
            .ExtendCfgInfo("coreType.value", "AiCore");
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
    }
};
OP_ADD(FusedGdnConvQkvGate);

}  // namespace ops
