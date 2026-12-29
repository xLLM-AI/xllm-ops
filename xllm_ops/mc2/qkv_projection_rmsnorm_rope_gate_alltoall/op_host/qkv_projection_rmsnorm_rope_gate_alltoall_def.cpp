/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#include "register/op_def_registry.h"

namespace ops {
// QKV projection + RMSNorm + RoPE + gate whose Q/K/V outputs are already laid out as after the
// Ulysses head-scatter all-to-all: each head is written straight to the rank that owns it.
class QkvProjectionRmsnormRopeGateAlltoall : public OpDef {
public:
    explicit QkvProjectionRmsnormRopeGateAlltoall(const char* name) : OpDef(name)
    {
        // Same inputs as QkvProjectionRmsnormRopeGate, in the same order: x, weight, q_gamma, k_gamma,
        // rope. Every input and output lists its data type twice, once per format the weight takes:
        // the entries at the same position make up one signature of the operator, so the lists of
        // all of them have the same length.
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        // The weight as the built-in matmul takes it: in its row-major storage, or in the fractal
        // NZ storage that torch_npu's npu_format_cast produces once, when the model is loaded.
        // The tiling reads which of the two arrived.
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
        // q: [rows * world_size, q_heads / world_size, 128]; k and v likewise with the KV heads.
        for (auto output : {"q", "k", "v", "gate"}) {
            this->Output(output)
                .ParamType(REQUIRED)
                .DataType({ge::DT_BF16, ge::DT_BF16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        }
        this->Attr("group").AttrType(REQUIRED).String();
        this->Attr("world_size").AttrType(REQUIRED).Int();
        this->Attr("k_shift").AttrType(OPTIONAL).Int(1);
        // Labels this call on every rank (1..2^31-1, the same value on all of them and different
        // from call to call): the window memory is recycled between processes and between calls,
        // so the handshake tokens must differ from those left behind.
        this->Attr("call_tag").AttrType(REQUIRED).Int();

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("opFile.value", "qkv_projection_rmsnorm_rope_gate_alltoall");
        this->AICore().AddConfig("ascend910_93", config);
        this->AICore().AddConfig("ascend950", config);
        // The kernel reads the HCCL shared-memory windows of this group from GetHcclContext.
        this->MC2().HcclGroup("group");
    }
};
OP_ADD(QkvProjectionRmsnormRopeGateAlltoall);
}  // namespace ops
