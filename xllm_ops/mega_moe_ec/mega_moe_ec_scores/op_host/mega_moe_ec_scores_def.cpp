/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "register/op_def_registry.h"

namespace ops {

class MegaMoeEcScores : public OpDef {
 public:
  explicit MegaMoeEcScores(const char* name) : OpDef(name) {
    // Keep the original symmetric address. A contiguous copy is not a SHMEM
    // window.
    this->Input("local_scores")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("scores")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Attr("sync").AttrType(REQUIRED).Int();
    this->Attr("ep_size").AttrType(REQUIRED).Int();

    OpAICoreConfig config;
    config.DynamicCompileStaticFlag(true)
        .DynamicShapeSupportFlag(true)
        .ExtendCfgInfo("coreType.value", "AiCore")
        .ExtendCfgInfo("opFile.value", "mega_moe_ec_scores");
    this->AICore().AddConfig("ascend910_93", config);
  }
};

OP_ADD(MegaMoeEcScores);
}  // namespace ops
