/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

/*!
 * \file grouped_matmul_weight_nz_qwen_def.cpp
 * \brief bf16 + NZ + 无量化的 grouped matmul，参数表对齐 GroupedMatmulWeightNz。
 */
#include "register/op_def_registry.h"

namespace ops {
class GroupedMatmulWeightNzQwen : public OpDef {
 public:
  explicit GroupedMatmulWeightNzQwen(const char* name) : OpDef(name) {
    this->Input("x")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND});
    this->Input("weight")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_FRACTAL_NZ});
    // aclnn 层的 bias/scale/量化/per_token_scale 全部要求为 null，GE 侧只保留
    // 这三个真实输入；可选槽位不再声明，避免 null 输入被压实后索引错位。
    this->Input("group_list")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT64})
        .Format({ge::FORMAT_ND});
    this->Output("y")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND});

    this->Attr("split_item").Int();
    this->Attr("group_type").Int();
    this->Attr("group_list_type").Int();
    this->Attr("act_type").Int();

    OpAICoreConfig aicore_config;
    aicore_config.DynamicCompileStaticFlag(true)
        .DynamicFormatFlag(true)
        .DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true)
        .NeedCheckSupportFlag(false)
        .PrecisionReduceFlag(true);

    this->AICore().AddConfig("ascend910b", aicore_config);
    this->AICore().AddConfig("ascend910_93", aicore_config);
  }
};

OP_ADD(GroupedMatmulWeightNzQwen);
}  // namespace ops
