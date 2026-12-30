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
 * \file grouped_matmul_weight_nz_qwen_tiling.h
 * \brief Tiling data for GroupedMatmulWeightNzQwen.
 *
 * 一个算子带两套 kernel：qwen kernel（默认，覆盖 bf16/NZ/无量化 的已验证形状）
 * 和基线 kernel（未覆盖形状回落）。两套 kernel 按 TILING_KEY 分别编译成独立
 * binary（opc --tiling_key=0,1），互不携带对方的代码；两套共用同一份 tiling
 * 数据，所以这里同时放了基线的 GMMBaseParams/GMMArray 和 qwen kernel 的
 * GMMQwenExtParams。
 */
#ifndef OP_IMPL_GROUPED_MATMUL_WEIGHT_NZ_QWEN_H
#define OP_IMPL_GROUPED_MATMUL_WEIGHT_NZ_QWEN_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {

// 字段与顺序必须和基线 kernel 读取的一致（grouped_matmul_kernel.h / utils.h）
BEGIN_TILING_DATA_DEF(GMMBaseParams)
TILING_DATA_FIELD_DEF(uint32_t, groupNum);
TILING_DATA_FIELD_DEF(uint32_t, coreNum);
TILING_DATA_FIELD_DEF(uint32_t, activeType);
TILING_DATA_FIELD_DEF(uint32_t, ubBaseK);
TILING_DATA_FIELD_DEF(uint32_t, ubBaseN);
TILING_DATA_FIELD_DEF(uint32_t, ubCalSize);
TILING_DATA_FIELD_DEF(uint32_t, ubRestBytes);
TILING_DATA_FIELD_DEF(uint32_t, singleWeight);
TILING_DATA_FIELD_DEF(uint32_t, singleX);
TILING_DATA_FIELD_DEF(uint32_t, singleY);
TILING_DATA_FIELD_DEF(int32_t, groupType);
TILING_DATA_FIELD_DEF(uint32_t, singleN);
TILING_DATA_FIELD_DEF(uint32_t, quantParam);
TILING_DATA_FIELD_DEF(uint32_t, groupListType);
TILING_DATA_FIELD_DEF(uint32_t, m);
TILING_DATA_FIELD_DEF(uint32_t, hasBias);
TILING_DATA_FIELD_DEF(uint64_t, workspaceSize);
TILING_DATA_FIELD_DEF(uint64_t, totalInGroup);
TILING_DATA_FIELD_DEF(uint64_t, k);
TILING_DATA_FIELD_DEF(uint64_t, n);
TILING_DATA_FIELD_DEF(uint64_t, vBaseM);
TILING_DATA_FIELD_DEF(uint64_t, parallNum);
TILING_DATA_FIELD_DEF(uint64_t, quantGroupNum);
TILING_DATA_FIELD_DEF(uint64_t, isPreTiling);
TILING_DATA_FIELD_DEF(uint32_t, withOffset);
TILING_DATA_FIELD_DEF(uint32_t, isOutputDisableL2Cache);
TILING_DATA_FIELD_DEF(uint64_t, isA4W4Optimize);
TILING_DATA_FIELD_DEF(int64_t, isSingleTensor);
TILING_DATA_FIELD_DEF(uint64_t, isA8W4MSDPreNZ);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(GMMBaseParamsOp, GMMBaseParams)

BEGIN_TILING_DATA_DEF(GMMArray)
TILING_DATA_FIELD_DEF_ARR(int32_t, 128, mList);  // 128: MAX_TENSOR_CONT
TILING_DATA_FIELD_DEF_ARR(int32_t, 128, kList);
TILING_DATA_FIELD_DEF_ARR(int32_t, 128, nList);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(GMMArrayOp, GMMArray)

// qwen kernel 自己的参数
BEGIN_TILING_DATA_DEF(GMMQwenExtParams)
TILING_DATA_FIELD_DEF(uint32_t, groupNum);
TILING_DATA_FIELD_DEF(uint32_t, coreNum);
TILING_DATA_FIELD_DEF(uint32_t, K);
TILING_DATA_FIELD_DEF(uint32_t, N);
TILING_DATA_FIELD_DEF(uint32_t, M);
TILING_DATA_FIELD_DEF(uint32_t, baseM);
TILING_DATA_FIELD_DEF(uint32_t, blockN);
TILING_DATA_FIELD_DEF(uint32_t, groupListType);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(GMMQwenExtParamsOp, GMMQwenExtParams)

BEGIN_TILING_DATA_DEF(GMMTilingData)
TILING_DATA_FIELD_DEF_STRUCT(GMMBaseParams, gmmBaseParams);
TILING_DATA_FIELD_DEF_STRUCT(GMMArray, gmmArray);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mmTilingData);
TILING_DATA_FIELD_DEF_STRUCT(GMMQwenExtParams, qwenParams);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(GroupedMatmulWeightNzQwen, GMMTilingData)

struct GMMQwenCompileInfo {
  uint64_t ubSize_ = 0;
  uint32_t aicNum_ = 0;
};
}  // namespace optiling

namespace GroupedMatmulWeightNzQwenTiling {
constexpr uint32_t X_INDEX = 0;
constexpr uint32_t WEIGHT_INDEX = 1;
constexpr uint32_t GROUPLIST_INDEX = 2;

constexpr uint32_t ATTR_SPLIT_ITEM = 0;
constexpr uint32_t ATTR_GROUP_TYPE = 1;
constexpr uint32_t ATTR_GROUP_LIST_TYPE = 2;
constexpr uint32_t ATTR_ACT_TYPE = 3;

constexpr int64_t SPLIT_ITEM_NON_CONTIGUOUS = 2;
constexpr int64_t GROUP_TYPE_SPLIT_M = 0;
constexpr int64_t GROUP_LIST_TYPE_CUMSUM = 0;
constexpr int64_t GROUP_LIST_TYPE_COUNT = 1;

constexpr uint32_t BATCH_MODE_SCHEDULE = 1;
// 每个 key 单独编译一份 kernel（opc --tiling_key=0,1）：0 只含基线代码，
// 1 只含 qwen 代码，避免两套代码同时驻留在同一份 binary 里
constexpr uint32_t TILING_KEY_BASELINE = 0;
constexpr uint32_t TILING_KEY_QWEN = 1;

constexpr uint32_t DIM_0 = 0;
constexpr uint32_t DIM_1 = 1;
constexpr uint32_t DIM_2 = 2;
constexpr uint32_t DIM_3 = 3;
constexpr uint32_t DIM_4 = 4;
constexpr int64_t SYS_WORKSPACE_SIZE = 16 * 1024 * 1024;
constexpr int64_t FP32_DTYPE_SIZE = 4;
constexpr int64_t BF16_DTYPE_SIZE = 2;
constexpr int64_t NZ_WEIGHT_DIM_LIMIT = 5;
constexpr int64_t ND_WEIGHT_DIM_LIMIT = 3;
constexpr int64_t GROUP_LIST_CUMSUM_DIM_LIMIT = 1;
constexpr int64_t NZ_ALIGN_ELE = 16;
constexpr int64_t BASEM = 128;
constexpr int64_t BASEN = 256;
constexpr int64_t BLOCKN_MIN = 128;
constexpr int64_t N_LIMIT = 10240L;
constexpr int64_t K_LIMIT = 65536L;
constexpr int64_t DOUBLE_BUFFER = 2;
constexpr int64_t L1_PARTA_SIZE = 256L * 1024L;
// 单专家行数超过 5*baseM 时基线的对角分块更稳，qwen kernel 只做简单映射，
// 因此总 M 超过这个阈值直接回落基线 kernel
constexpr int64_t QWEN_MAX_TOTAL_M = 5 * BASEM;
constexpr int64_t GMM_ARRAY_LEN = 128;
}  // namespace GroupedMatmulWeightNzQwenTiling

#endif  // OP_IMPL_GROUPED_MATMUL_WEIGHT_NZ_QWEN_H
