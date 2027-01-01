/*!
 * \file alltoall_gate_matmul_rmsnorm_gate_add_def.cpp
 * \brief 算子信息库定义
 *
 * xllm-ops 扩展：AlltoallGateMatmul（带 gate）+ 后注意力归一化的融合算子。
 * 输入 / 属性的前 16 个位置与 AlltoallGateMatmul 完全一致（下标常量见
 * matmul_allto_all_util_tiling.h），归一化收尾需要的输入、输出、属性一律追加在末尾
 * （下标常量见 op_tiling/alltoall_gate_matmul_rmsnorm_gate_add_tiling_base.h）。
 * 只支持 A3（ascend910_93）、非量化、bf16（模型使用的数据类型）。
 */
#include <register/op_def_registry.h>

namespace ops {
class AlltoallGateMatmulRmsnormGateAdd : public OpDef {
public:
    explicit AlltoallGateMatmulRmsnormGateAdd(const char *name) : OpDef(name)
    {
        this->Input("x1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("x2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .IgnoreContiguous();
        // 以下 7 个可选输入沿用 AlltoallGateMatmul 的位置；本算子不做量化、不加 bias，调用时不传。
        this->Input("bias")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("x1_scale")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("x2_scale")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("comm_scale")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("x1_offset")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("x2_offset")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        // 通信 gate（注意力输出 gate）：[ceil(M / world), world * heads_per_rank]，沿 head_dim 重复。
        this->Input("gate")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        // ---- 归一化收尾的输入（追加在下标 9..15）----
        // residual [rows, N]：注意力块的输入 x（残差支路）。
        this->Input("residual")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        // norm_weight [N]：后注意力 RMSNorm 的权重。
        this->Input("norm_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        // gate_table [S, N]：按 ids 逐行索引的 gate（模型的 gate_msa）。
        this->Input("gate_table")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        // next_weight [N]：第二个 RMSNorm 的权重（模型的 norm2）。
        this->Input("next_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        // scale [S, N] / shift [S, N]：第二个 RMSNorm 之后的调制参数（模型的 scale_mlp / shift_mlp）。
        this->Input("scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("shift")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        // ids [rows] int64：每一行在 gate_table / scale / shift 里取哪一行。
        this->Input("ids")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT64})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND});
        this->Output("all2all_out")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND});
        // h = residual + rmsnorm(y) * gate_table[ids]（残差支路的输出，bf16 / fp16）
        this->Output("h")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND});
        // ffn_in = (rmsnorm(h) * (1 + scale[ids])).to(dtype) + shift[ids]（MoE 块的输入）
        this->Output("ffn_in")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND});

        // ---- 属性：下标 0..15 与 AlltoallGateMatmul 相同 ----
        this->Attr("group").AttrType(REQUIRED).String();
        this->Attr("world_size").AttrType(REQUIRED).Int();
        this->Attr("all2all_axes").AttrType(OPTIONAL).ListInt({-2, -1});
        this->Attr("y_dtype").AttrType(OPTIONAL).Int(static_cast<int64_t>(ge::DT_UNDEFINED));
        this->Attr("x1_quant_mode").AttrType(OPTIONAL).Int(0);
        this->Attr("x2_quant_mode").AttrType(OPTIONAL).Int(0);
        this->Attr("comm_quant_mode").AttrType(OPTIONAL).Int(0);
        this->Attr("x1_quant_dtype").AttrType(OPTIONAL).Int(static_cast<int64_t>(ge::DT_UNDEFINED));
        this->Attr("comm_quant_dtype").AttrType(OPTIONAL).Int(static_cast<int64_t>(ge::DT_UNDEFINED));
        this->Attr("transpose_x1").AttrType(OPTIONAL).Bool(false);
        this->Attr("transpose_x2").AttrType(OPTIONAL).Bool(false);
        this->Attr("group_size").AttrType(OPTIONAL).Int(0);
        this->Attr("comm_mode").AttrType(OPTIONAL).String("ai_cpu");
        this->Attr("alltoall_out_flag").AttrType(OPTIONAL).Bool(true);
        this->Attr("heads_per_rank").AttrType(OPTIONAL).Int(0); // 本 rank 负责的 head 数 H_local（rankK = H_local * head_dim）
        this->Attr("head_dim").AttrType(OPTIONAL).Int(0);       // 每个 head 的维度 D，gate 系数沿 D 重复
        // 归一化收尾的 epsilon：inv = rsqrt(mean(square) + epsilon)
        this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6f);

        // ascend910_93 AI处理器定义OpAICoreConfig变量，定制化配置参数
        OpAICoreConfig aicoreConfig_910_93;
        aicoreConfig_910_93.Input("x1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicoreConfig_910_93.Input("x2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicoreConfig_910_93.Input("bias")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicoreConfig_910_93.Input("x1_scale")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicoreConfig_910_93.Input("x2_scale")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicoreConfig_910_93.Input("comm_scale")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicoreConfig_910_93.Input("x1_offset")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicoreConfig_910_93.Input("x2_offset")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicoreConfig_910_93.Input("gate")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicoreConfig_910_93.Input("residual")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicoreConfig_910_93.Input("norm_weight")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicoreConfig_910_93.Input("gate_table")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicoreConfig_910_93.Input("next_weight")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicoreConfig_910_93.Input("scale")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicoreConfig_910_93.Input("shift")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicoreConfig_910_93.Input("ids")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT64})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicoreConfig_910_93.Output("y")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND});
        aicoreConfig_910_93.Output("all2all_out")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND});
        aicoreConfig_910_93.Output("h")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND});
        aicoreConfig_910_93.Output("ffn_in")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND});

        aicoreConfig_910_93.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("jitCompile.flag", "static_false") // 动态shape，复用二进制，后续图支持后修改
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("multiKernelSupportDynamicGraph.value", "multi_kernel")
            .ExtendCfgInfo("opFile.value", "alltoall_gate_matmul_rmsnorm_gate_add");
        this->AICore().AddConfig("ascend910_93", aicoreConfig_910_93);
        this->AICore().AddConfig("ascend950", aicoreConfig_910_93);
        this->MC2().HcclGroup("group");
    }
};

OP_ADD(AlltoallGateMatmulRmsnormGateAdd);

} // namespace ops
