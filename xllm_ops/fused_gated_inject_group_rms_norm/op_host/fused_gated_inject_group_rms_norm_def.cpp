/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include "register/op_def_registry.h"

namespace ops {
class FusedGatedInjectGroupRmsNorm : public OpDef {
public:
    explicit FusedGatedInjectGroupRmsNorm(const char* name) : OpDef(name)
    {
        const std::vector<ge::DataType> types = {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT};
        const std::vector<ge::Format> formats(types.size(), ge::FORMAT_ND);
        for (const char* inputName : {"residual", "output", "gate", "weight"}) {
            this->Input(inputName)
                .ParamType(REQUIRED)
                .DataType(types)
                .Format(formats)
                .UnknownShapeFormat(formats)
                .AutoContiguous();
        }
        for (const char* outputName : {"normed", "residual_out"}) {
            this->Output(outputName)
                .ParamType(REQUIRED)
                .DataType(types)
                .Format(formats)
                .UnknownShapeFormat(formats)
                .AutoContiguous();
        }
        this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6f);
        this->Attr("add_gamma_offset").AttrType(OPTIONAL).Bool(true);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false);
        this->AICore().AddConfig("ascend910_93", config);
        this->AICore().AddConfig("ascend910b", config);
    }
};

OP_ADD(FusedGatedInjectGroupRmsNorm);
} // namespace ops
