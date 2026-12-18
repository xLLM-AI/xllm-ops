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
 * \file grouped_matmul_weight_nz_qwen.cpp
 * \brief GroupedMatmulWeightNzQwen 入口：qwen kernel + 基线 kernel 回落。
 */

#include "grouped_matmul_weight_nz_qwen.h"

// 基线 kernel 是 dtype 无关的模板代码，靠这几个宏拿到实际类型
#ifndef DTYPE_X
#define DTYPE_X bfloat16_t
#endif
#ifndef DTYPE_WEIGHT
#define DTYPE_WEIGHT bfloat16_t
#endif
#ifndef DTYPE_BIAS
#define DTYPE_BIAS bfloat16_t
#endif
#ifndef DTYPE_SCALE
#define DTYPE_SCALE bfloat16_t
#endif
#ifndef DTYPE_Y
#define DTYPE_Y bfloat16_t
#endif

#include "baseline/grouped_matmul_utils.h"

// 本算子只有 bf16/NZ/无量化，明确关掉基线的量化分支，避免 weight 被当成
// 需要从 workspace 读取的反量化结果
#undef GMM_ANTI_QUANT
#undef GMM_ANTI_QUANT_A8W4_MSD
#undef GMM_ANTI_QUANT_A16W8_MSD
#undef GMM_QUANT_INT8
#undef GMM_QUANT_BF16
#undef GMM_QUANT_FLOAT16

#include "baseline/grouped_matmul_kernel.h"

using namespace AscendC;
using namespace matmul;

extern "C" __global__ __aicore__ void grouped_matmul_weight_nz_qwen(
    GM_ADDR x,
    GM_ADDR weight,
    GM_ADDR groupList,
    GM_ADDR y,
    GM_ADDR workspace,
    GM_ADDR tiling) {
  TPipe tPipe;
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
  GET_TILING_DATA_MEMBER(GMMTilingData, mmTilingData, mmTilingData_, tiling);

  // 两个 key 必须都在源码里显式出现：opc 靠扫描 TILING_KEY_IS 收集支持的 key 列表，
  // 未出现的 key 会被直接拒编。每条分支各自编成一份 binary，TILING_KEY_VAR 在编译期
  // 是常量，另一条分支不会进入该 binary。
  if (TILING_KEY_IS(0)) {
    // 未覆盖的形状（例如 N 不是 16 的倍数、总 M 超过 5*baseM）走基线 kernel
    AscendCUtils::SetOverflow(1);
    GM_ADDR user1 = GetUserWorkspace(workspace);
    GET_TILING_DATA_MEMBER(GMMTilingData, gmmBaseParams, gmmBaseParams_, tiling);
    GET_TILING_DATA_MEMBER_ADDR(GMMTilingData, gmmArray, gmmArrayAddr_, tiling);
    using xType =
        MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
    using weightType =
        MatmulType<AscendC::TPosition::GM, CubeFormat::NZ, bfloat16_t, false>;
    using yType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t>;
    using biasType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t>;
    using matmulType = GROUPED_MATMUL::MMImplType<xType, weightType, yType,
                                                  biasType,
                                                  GROUPED_MATMUL::matmulCFGUnitFlag>;
    matmulType::MT mm;
    mm.SetSubBlockIdx(0);
    mm.Init(&mmTilingData_, &tPipe);
    GROUPED_MATMUL::GMMCompute<matmulType, false> computeOp(mm);
    computeOp.Init(x, weight, nullptr, nullptr, nullptr,
                   nullptr, nullptr, groupList, nullptr, y, user1,
                   &gmmBaseParams_, &mmTilingData_, &tPipe);
    GROUPED_MATMUL::GMMProcess<decltype(computeOp)> op(computeOp);
    op.Init(&gmmBaseParams_, &mmTilingData_, gmmArrayAddr_, groupList, tiling);
    op.Process();
    return;
  }

  if (TILING_KEY_IS(1)) {
    GET_TILING_DATA_MEMBER(GMMTilingData, qwenParams, qwenParams_, tiling);
    using xType =
        MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
    using weightType =
        MatmulType<AscendC::TPosition::GM, CubeFormat::NZ, bfloat16_t, false>;
    using yType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t>;
    using matmulType =
        GROUPED_MATMUL_WEIGHT_NZ_QWEN::MMImplType<xType, weightType, yType>;
    matmulType::MT mm;
    mm.SetSubBlockIdx(0);
    mm.Init(&mmTilingData_, &tPipe);
    GROUPED_MATMUL_WEIGHT_NZ_QWEN::GMMQwenCompute<matmulType> computeOp(mm);
    computeOp.Init(x, weight, groupList, y, &qwenParams_, &mmTilingData_,
                   &tPipe);
    computeOp.Process();
    return;
  }
}
