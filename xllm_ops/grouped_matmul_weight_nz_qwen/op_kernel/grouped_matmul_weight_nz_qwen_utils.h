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
 * \file grouped_matmul_weight_nz_qwen_utils.h
 * \brief qwen kernel 的类型与常量。
 */
#ifndef GROUPED_MATMUL_WEIGHT_NZ_QWEN_UTILS_H
#define GROUPED_MATMUL_WEIGHT_NZ_QWEN_UTILS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"

namespace GROUPED_MATMUL_WEIGHT_NZ_QWEN {
using namespace AscendC;

constexpr int64_t ALIGN_16_ELE = 16;  // nz format last two dim size

// 与 moe_grouped_matmul 用同一份 config: doNorm=false + doMultiDataLoad=true + enUnitFlag。
constexpr MatmulConfig GMM_QWEN_MM_CFG{false, false, true, 0, 0, 0, false, false,
                                       false, false, false, 0, 0, 0, 0, 0,
                                       0, 0, true};

template <class AT_, class BT_, class CT_>
struct MMImplType {
  using AT = AT_;
  using BT = BT_;
  using CT = CT_;
  // bias is unused but required by the template signature
  using BiasT = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>;
  using MT = matmul::MatmulImpl<AT, BT, CT, BiasT, GMM_QWEN_MM_CFG>;
};

struct MNConfig {
  int64_t m = 0;
  int64_t k = 0;
  int64_t n = 0;          // N，输出总宽
  int64_t blockN = 256;   // 一个 task 的列宽
  int64_t baseM = 0;
  int64_t mIdx = 0;
  int64_t nIdx = 0;
  int64_t blockDimM = 0;
  int64_t blockDimN = 0;
  int64_t singleM = 0;
  int64_t wBaseOffset = 0;
  int64_t xBaseOffset = 0;
  int64_t rowBase = 0;    // 行偏移，用于定位 y 的行号
  int64_t colOffset = 0;  // 当前列块的列偏移
  int64_t curM = 0;
  int64_t curN = 0;
};

template <uint32_t base, typename T = uint32_t>
__aicore__ inline auto AlignUp(T a) -> T {
  if (unlikely(base == 0)) {
    return a;
  }
  return (a + base - 1) / base * base;
}

template <typename T>
__aicore__ inline auto Ceil(T a, T base) -> T {
  if (base == 0) {
    return a;
  }
  return (a + base - 1) / base;
}

}  // namespace GROUPED_MATMUL_WEIGHT_NZ_QWEN

#endif  // GROUPED_MATMUL_WEIGHT_NZ_QWEN_UTILS_H
