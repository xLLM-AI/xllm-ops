/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_gdn_conv_qkv_gate_def.cpp
 * \brief OpDef for FusedGdnConvQkvGate.
 */
#include "register/op_def_registry.h"

#include <vector>

namespace ops {
class FusedGdnConvQkvGate : public OpDef {
public:
    explicit FusedGdnConvQkvGate(const char* name) : OpDef(name)
    {
        // dtype combination order: FP16 / FP32 / BF16 (same as add_gamma_add_rms_norm).
        const std::vector<ge::DataType> mainTypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16};
        const std::vector<ge::DataType> int32Types = {ge::DT_INT32, ge::DT_INT32, ge::DT_INT32};
        const std::vector<ge::DataType> boolTypes = {ge::DT_BOOL, ge::DT_BOOL, ge::DT_BOOL};
        const std::vector<ge::DataType> fp32Types = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
        const std::vector<ge::Format> ndFormats = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

        // inputs
        this->Input("qkv")
            .ParamType(REQUIRED)
            .DataType(mainTypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Input("conv_weight")
            .ParamType(REQUIRED)
            .DataType(mainTypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Input("conv_cache")
            .ParamType(REQUIRED)
            .DataType(mainTypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Input("cu_seqlens")
            .ParamType(REQUIRED)
            .DataType(int32Types)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Input("conv_read_indices")
            .ParamType(REQUIRED)
            .DataType(int32Types)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Input("conv_write_indices")
            .ParamType(REQUIRED)
            .DataType(int32Types)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Input("initial_state")
            .ParamType(REQUIRED)
            .DataType(boolTypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Input("a")
            .ParamType(REQUIRED)
            .DataType(mainTypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Input("b")
            .ParamType(REQUIRED)
            .DataType(mainTypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Input("a_log")
            .ParamType(REQUIRED)
            .DataType(fp32Types)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Input("dt_bias")
            .ParamType(REQUIRED)
            .DataType(fp32Types)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();

        // attrs (snake_case, order must match op.json)
        this->Attr("key_dim").AttrType(REQUIRED).Int(0);
        this->Attr("value_dim").AttrType(REQUIRED).Int(0);
        this->Attr("compute_gate").AttrType(OPTIONAL).Bool(true);
        this->Attr("cache_col_offset").AttrType(OPTIONAL).Int(0);

        // outputs
        this->Output("q_out")
            .ParamType(REQUIRED)
            .DataType(mainTypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Output("k_out")
            .ParamType(REQUIRED)
            .DataType(mainTypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Output("v_out")
            .ParamType(REQUIRED)
            .DataType(mainTypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Output("g_out")
            .ParamType(REQUIRED)
            .DataType(mainTypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Output("beta_out")
            .ParamType(REQUIRED)
            .DataType(mainTypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Output("conv_cache_out")
            .ParamType(REQUIRED)
            .DataType(mainTypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();

        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
    }
};
OP_ADD(FusedGdnConvQkvGate);
} // namespace ops
