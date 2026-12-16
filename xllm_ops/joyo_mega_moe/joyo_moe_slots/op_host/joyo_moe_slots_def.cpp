/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "register/op_def_registry.h"

namespace ops {

class JoyoMoeSlots : public OpDef {
 public:
  explicit JoyoMoeSlots(const char* name) : OpDef(name) {
    // Keep the original symmetric address. A contiguous copy is not a SHMEM
    // window.
    this->Input("local_slots")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("slots")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Attr("sync").AttrType(REQUIRED).Int();

    OpAICoreConfig config;
    config.DynamicCompileStaticFlag(true)
        .DynamicShapeSupportFlag(true)
        .ExtendCfgInfo("coreType.value", "AiCore")
        .ExtendCfgInfo("opFile.value", "joyo_moe_slots");
    this->AICore().AddConfig("ascend910_93", config);
  }
};

OP_ADD(JoyoMoeSlots);
}  // namespace ops
