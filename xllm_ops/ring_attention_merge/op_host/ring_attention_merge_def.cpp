/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#include <vector>
#include "register/op_def_registry.h"

namespace ops {
class RingAttentionMerge : public OpDef {
public:
    explicit RingAttentionMerge(const char* name) : OpDef(name)
    {
        // partial_out: [blocks, heads, padded_rows, cols] bf16, one attention output per K/V block,
        //              each normalised by its own exp-sum.
        // row_max / row_sum: [blocks, heads, padded_rows] fp32, the softmax statistics of the blocks.
        const std::vector<ge::DataType> outTypes = {ge::DT_BF16};
        const std::vector<ge::DataType> statTypes = {ge::DT_FLOAT};
        const std::vector<ge::Format> formats = {ge::FORMAT_ND};
        this->Input("partial_out").ParamType(REQUIRED).DataType(outTypes).Format(formats)
            .UnknownShapeFormat(formats).AutoContiguous();
        for (const char* input : {"row_max", "row_sum"}) {
            this->Input(input).ParamType(REQUIRED).DataType(statTypes).Format(formats)
                .UnknownShapeFormat(formats).AutoContiguous();
        }
        // out: [heads, padded_rows, cols] bf16, the merged attention output.
        this->Output("out").ParamType(REQUIRED).DataType(outTypes).Format(formats)
            .UnknownShapeFormat(formats).AutoContiguous();
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicFormatFlag(false)
            .DynamicRankSupportFlag(false).DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false);
        this->AICore().AddConfig("ascend910b", config);
        this->AICore().AddConfig("ascend910_93", config);
    }
};
OP_ADD(RingAttentionMerge);
} // namespace ops
