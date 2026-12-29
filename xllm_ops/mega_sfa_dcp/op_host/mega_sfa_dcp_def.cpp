/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#include "register/op_def_registry.h"

namespace ops {
class MegaSfaDcp : public OpDef {
 public:
  explicit MegaSfaDcp(const char* name) : OpDef(name) {
    this->Input("context")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT32})
        .Format({ge::FORMAT_ND});
    this->Input("ql_nope")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND});
    this->Input("q_pe")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND});
    this->Input("topk_indices")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT32})
        .Format({ge::FORMAT_ND});
    this->Input("kv")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND});
    this->Input("key_rope")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND});
    this->Input("block_table")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT32})
        .Format({ge::FORMAT_ND});
    this->Input("actual_seq_q")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT32})
        .Format({ge::FORMAT_ND});
    this->Input("actual_seq_kv")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT32})
        .Format({ge::FORMAT_ND});
    this->Output("merged")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND});

    this->Attr("scale").AttrType(REQUIRED).Float();
    this->Attr("dcp_rank").AttrType(REQUIRED).Int();
    this->Attr("dcp_size").AttrType(OPTIONAL).Int(4);
    this->Attr("splits").AttrType(OPTIONAL).Int(0);

    OpAICoreConfig config;
    config.DynamicCompileStaticFlag(true)
        .DynamicFormatFlag(true)
        .DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true)
        .NeedCheckSupportFlag(false)
        .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
        .ExtendCfgInfo("prebuildPattern.value", "Opaque")
        .ExtendCfgInfo("jitCompile.flag", "static_false");
    this->AICore().AddConfig("ascend910_93", config);
  }
};
OP_ADD(MegaSfaDcp);
}  // namespace ops
