/* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <vector>
#include "register/op_def_registry.h"

namespace ops {
class FusedGdnConvQkvGate : public OpDef {
public:
    explicit FusedGdnConvQkvGate(const char* name) : OpDef(name)
    {
        const std::vector<ge::DataType> ioTypes = {ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT};
        const std::vector<ge::Format> formats(ioTypes.size(), ge::FORMAT_ND);

        this->Input("qkv")
            .ParamType(REQUIRED)
            .DataType(ioTypes)
            .Format(formats)
            .UnknownShapeFormat(formats)
            .AutoContiguous();
        this->Input("conv_weight")
            .ParamType(REQUIRED)
            .DataType(ioTypes)
            .Format(formats)
            .UnknownShapeFormat(formats)
            .AutoContiguous();
        this->Input("conv_cache")
            .ParamType(REQUIRED)
            .DataType(ioTypes)
            .Format(formats)
            .UnknownShapeFormat(formats)
            .AutoContiguous();
        this->Input("cu_seqlens")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("conv_read_indices")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("conv_write_indices")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("initial_state")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_BOOL})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("a")
            .ParamType(REQUIRED)
            .DataType(ioTypes)
            .Format(formats)
            .UnknownShapeFormat(formats)
            .AutoContiguous();
        this->Input("b")
            .ParamType(REQUIRED)
            .DataType(ioTypes)
            .Format(formats)
            .UnknownShapeFormat(formats)
            .AutoContiguous();
        this->Input("a_log")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("dt_bias")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();

        this->Output("q_out")
            .ParamType(REQUIRED)
            .DataType(ioTypes)
            .Format(formats)
            .UnknownShapeFormat(formats);
        this->Output("k_out")
            .ParamType(REQUIRED)
            .DataType(ioTypes)
            .Format(formats)
            .UnknownShapeFormat(formats);
        this->Output("v_out")
            .ParamType(REQUIRED)
            .DataType(ioTypes)
            .Format(formats)
            .UnknownShapeFormat(formats);
        this->Output("g_out")
            .ParamType(REQUIRED)
            .DataType(ioTypes)
            .Format(formats)
            .UnknownShapeFormat(formats);
        this->Output("beta_out")
            .ParamType(REQUIRED)
            .DataType(ioTypes)
            .Format(formats)
            .UnknownShapeFormat(formats);
        this->Output("conv_cache_out")
            .ParamType(REQUIRED)
            .DataType(ioTypes)
            .Format(formats)
            .UnknownShapeFormat(formats);

        this->Attr("key_dim").AttrType(REQUIRED).Int(0);
        this->Attr("value_dim").AttrType(REQUIRED).Int(0);
        this->Attr("compute_gate").AttrType(OPTIONAL).Bool(true);
        this->Attr("cache_col_offset").AttrType(OPTIONAL).Int(0);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("coreType.value", "AiCore");
        this->AICore().AddConfig("ascend910_93", config);
    }
};
OP_ADD(FusedGdnConvQkvGate);
} // namespace ops
