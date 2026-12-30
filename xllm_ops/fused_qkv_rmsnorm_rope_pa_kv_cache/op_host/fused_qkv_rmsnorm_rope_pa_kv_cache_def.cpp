/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#include "register/op_def_registry.h"

namespace ops {
class FusedQkvRmsnormRopePaKvCache : public OpDef {
public:
    explicit FusedQkvRmsnormRopePaKvCache(const char* name) : OpDef(name)
    {
        // Inputs: x [batch,seq,hidden] BF16, weight [total_hidden,hidden] BF16,
        // q_gamma [128] BF16, k_gamma [128] BF16,
        // cos_sin_cache [max_pos,rope_dim*2] FP32,
        // positions [batch*seq] or [batch,seq] INT64,
        // q_bias [q_hidden] BF16 (optional), k_bias [kv_hidden] BF16 (optional).
        for (auto input : {"x", "weight", "q_gamma", "k_gamma"}) {
            this->Input(input)
                .ParamType(REQUIRED)
                .DataType({ge::DT_BF16, ge::DT_BF16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
                .AutoContiguous();
        }
        this->Input("cos_sin_cache")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("positions")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        for (auto input : {"q_bias", "k_bias"}) {
            this->Input(input)
                .ParamType(OPTIONAL)
                .DataType({ge::DT_BF16, ge::DT_BF16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
                .AutoContiguous();
        }
        // Optional paged KV cache scatter: slot_mapping [rows] INT32/INT64,
        // key_cache/value_cache [num_blocks, block_size, kv_heads, 128] BF16.
        this->Input("slot_mapping")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        for (auto input : {"key_cache", "value_cache"}) {
            this->Input(input)
                .ParamType(OPTIONAL)
                .DataType({ge::DT_BF16, ge::DT_BF16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
                .AutoContiguous();
        }
        // Outputs: q [rows,q_hidden] BF16, k [rows,kv_hidden] BF16, v [rows,kv_hidden] BF16,
        // optional in-place cache outputs key_cache_out/value_cache_out.
        for (auto output : {"q", "k", "v"}) {
            this->Output(output)
                .ParamType(REQUIRED)
                .DataType({ge::DT_BF16, ge::DT_BF16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        }
        for (auto output : {"key_cache_out", "value_cache_out"}) {
            this->Output(output)
                .ParamType(OPTIONAL)
                .DataType({ge::DT_BF16, ge::DT_BF16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        }
        this->Attr("q_heads").AttrType(REQUIRED).Int();
        this->Attr("kv_heads").AttrType(REQUIRED).Int();
        this->Attr("rope_dim").AttrType(REQUIRED).Int();
        this->Attr("has_bias").AttrType(OPTIONAL).Int(0);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opFile.value", "fused_qkv_rmsnorm_rope_pa_kv_cache");
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(FusedQkvRmsnormRopePaKvCache);
}  // namespace ops