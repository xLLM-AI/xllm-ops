/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 注册 FP32 槽位交换算子，声明对称窗口中的本地专家槽位表和同步地址。

#include "register/op_def_registry.h"

namespace ops {

class MegaMoeEcSlots : public OpDef {
 public:
  explicit MegaMoeEcSlots(const char* name) : OpDef(name) {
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
        .ExtendCfgInfo("opFile.value", "mega_moe_ec_slots");
    this->AICore().AddConfig("ascend910_93", config);
  }
};

OP_ADD(MegaMoeEcSlots);
}  // namespace ops
