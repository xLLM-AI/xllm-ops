/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// HCCL descriptors must retain the original symmetric addresses.
#include "register/op_def_registry.h"
namespace ops {
class MegaMoeEc : public OpDef {
 public:
  explicit MegaMoeEc(const char* name) : OpDef(name) {
    auto tensor = [](auto& port, ge::DataType dtype = ge::DT_BF16) {
      port.ParamType(REQUIRED)
          .DataType({dtype})
          .Format({ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND});
    };
    tensor(Input("x"));
    tensor(Input("router"));
    tensor(Input("offsets"), ge::DT_FLOAT);
    tensor(Input("columns"), ge::DT_INT64);
    tensor(Input("w1"));
    tensor(Input("w2"));
    tensor(Input("sw1"));
    tensor(Input("sw2"));
    tensor(Input("gate"));
    tensor(Input("peer_table"), ge::DT_INT64);
    tensor(Output("scores"));
    tensor(Output("published"));
    tensor(Output("positions"), ge::DT_INT32);
    tensor(Output("window"));
    tensor(Output("out"));
    this->Attr("sync").AttrType(REQUIRED).Int();
    this->Attr("weight_nz").AttrType(REQUIRED).Int();
    this->Attr("rank").AttrType(REQUIRED).Int();
    this->Attr("scale").AttrType(REQUIRED).Float();

    OpAICoreConfig config;
    config.DynamicCompileStaticFlag(true)
        .DynamicShapeSupportFlag(true)
        .ExtendCfgInfo("coreType.value", "AiCore")
        .ExtendCfgInfo("opFile.value", "mega_moe_ec");
    this->AICore().AddConfig("ascend910_93", config);
    this->AICore().AddConfig("ascend950", config);
  }
};
OP_ADD(MegaMoeEc);
}  // namespace ops
