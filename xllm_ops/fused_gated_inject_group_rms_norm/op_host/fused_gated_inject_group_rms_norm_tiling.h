/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once
#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(FusedGatedInjectGroupRmsNormTilingData)
TILING_DATA_FIELD_DEF(uint64_t, num_tokens);
TILING_DATA_FIELD_DEF(uint64_t, num_streams);
TILING_DATA_FIELD_DEF(uint64_t, group_size);
TILING_DATA_FIELD_DEF(uint64_t, width);
TILING_DATA_FIELD_DEF(uint64_t, tokens_per_core);   // ROW 模式：每个 core 负责的 token 数
TILING_DATA_FIELD_DEF(uint64_t, units_per_core);    // SPLIT_D 模式：每个 core 负责的 (token,stream) 组数
TILING_DATA_FIELD_DEF(uint32_t, mode);              // 0=ROW_FULL, 1=SPLIT_D
TILING_DATA_FIELD_DEF(uint32_t, weight_resident);   // 0/1，ROW 模式是否将整条 weight 常驻 UB
TILING_DATA_FIELD_DEF(uint32_t, core_num);
TILING_DATA_FIELD_DEF(uint32_t, chunk_size);        // SPLIT_D 每段元素数
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(uint32_t, add_gamma_offset);  // 0/1
TILING_DATA_FIELD_DEF(uint32_t, stream_chunk);  // ROW 模式每轮处理的 stream 数
TILING_DATA_FIELD_DEF(uint32_t, double_buffer);  // ROW 模式输入/输出队列是否双缓冲
TILING_DATA_FIELD_DEF(uint32_t, row_prefetch);   // ROW 模式是否跨 token 预取 gate/output 行
END_TILING_DATA_DEF;

struct FusedGatedInjectGroupRmsNormCompileInfo {
    uint32_t totalCoreNum = 0;
    uint64_t totalUbSize = 0;
    platform_ascendc::SocVersion socVersion = platform_ascendc::SocVersion::ASCEND910B;
};

REGISTER_TILING_DATA_CLASS(FusedGatedInjectGroupRmsNorm, FusedGatedInjectGroupRmsNormTilingData)
} // namespace optiling
