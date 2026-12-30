/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// SHMEM descriptors must retain the original symmetric addresses.
#include "register/op_def_registry.h"
namespace ops {
class MegaMoeEcFinalize : public OpDef {
 public:
  explicit MegaMoeEcFinalize(const char* name) : OpDef(name) {
    this->Input("shared_act")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("scores")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("positions")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT32})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("window")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("sw2")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("gate")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("out")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Attr("sync").AttrType(REQUIRED).Int();
    this->Attr("weight_nz").AttrType(REQUIRED).Int();
    this->Attr("rank").AttrType(REQUIRED).Int();
    this->Attr("edp").AttrType(REQUIRED).Int();
    this->Attr("team").AttrType(REQUIRED).Int();
    this->Attr("tokens").AttrType(REQUIRED).Int();
    this->Attr("scale").AttrType(REQUIRED).Float();

    OpAICoreConfig config;
    config.DynamicCompileStaticFlag(true)
        .DynamicShapeSupportFlag(true)
        .ExtendCfgInfo("coreType.value", "AiCore")
        .ExtendCfgInfo("opFile.value", "mega_moe_ec_finalize");
    this->AICore().AddConfig("ascend910_93", config);
  }
};
OP_ADD(MegaMoeEcFinalize);
}  // namespace ops
