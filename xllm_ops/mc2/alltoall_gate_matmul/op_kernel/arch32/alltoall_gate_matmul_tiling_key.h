/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file alltoall_gate_matmul_tiling_key.h
 * \brief
 */

#ifndef OP_KERNEL_ALLTOALL_GATE_MATMUL_TILING_KEY_H
#define OP_KERNEL_ALLTOALL_GATE_MATMUL_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"
#include "./alltoall_gate_matmul_tiling.h"
#include "./alltoall_gate_matmul_tiling_data.h"

#define TILINGKEY_TPL_FP16 0
#define TILINGKEY_TPL_BF16 1
#define TILINGKEY_TPL_FP32 2
#define TILINGKEY_TPL_NOQUANT 0
#define TILINGKEY_TPL_A16W8 1
#define TILINGKEY_TPL_A4W4 2
#define TILINGKEY_TPL_A16W4 3

// 对A2A3版本用模板参数区分
#define SOC_ASCEND910B 0
#define SOC_ASCEND910_93 1

// 模板参数
// xllm-ops 扩展：末尾追加 ALLTO_ALL_MM_HAS_GATE（bit8）。键值按声明顺序从低位向高位编码，所以追加在最后
// 不会改变原有 tiling key：gate 不存在时仍为原键值（选到未修改的内核），gate 存在时键值 = 原值 + 256。
ASCENDC_TPL_ARGS_DECL(AlltoallGateMatmul, // 算子OpType
                      ASCENDC_TPL_BOOL_DECL(ALLTO_ALL_MM_HAS_BIAS, 0, 1),
                      ASCENDC_TPL_BOOL_DECL(ALLTO_ALL_MM_TRANSPOSE_X2, 0, 1),
                      ASCENDC_TPL_UINT_DECL(ALLTO_ALL_MM_QUANT_TYPE, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST,
                                            TILINGKEY_TPL_NOQUANT, TILINGKEY_TPL_A16W8, TILINGKEY_TPL_A4W4,
                                            TILINGKEY_TPL_A16W4),
                      ASCENDC_TPL_UINT_DECL(ALLTO_ALL_MM_QUANT_BIAS_DTYPE, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST,
                                            TILINGKEY_TPL_FP16, TILINGKEY_TPL_BF16, TILINGKEY_TPL_FP32),
                      ASCENDC_TPL_UINT_DECL(ALLTO_ALL_MM_SOC_VERSION, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST,
                                            SOC_ASCEND910B, SOC_ASCEND910_93),
                      ASCENDC_TPL_BOOL_DECL(ALLTO_ALL_MM_HAS_GATE, 0, 1));

// 模板参数组合
// 用于调用GET_TPL_TILING_KEY获取TilingKey时，接口内部校验TilingKey是否合法
ASCENDC_TPL_SEL(
    // A2的模板参数校验
    ASCENDC_TPL_ARGS_SEL(
        // 无quant，不需要指定bias类别
        ASCENDC_TPL_BOOL_SEL(ALLTO_ALL_MM_HAS_BIAS, 0, 1), ASCENDC_TPL_BOOL_SEL(ALLTO_ALL_MM_TRANSPOSE_X2, 0, 1),
        ASCENDC_TPL_UINT_SEL(ALLTO_ALL_MM_QUANT_TYPE, ASCENDC_TPL_UI_LIST, TILINGKEY_TPL_NOQUANT),
        ASCENDC_TPL_UINT_SEL(ALLTO_ALL_MM_QUANT_BIAS_DTYPE, ASCENDC_TPL_UI_LIST, 0),
        ASCENDC_TPL_UINT_SEL(ALLTO_ALL_MM_SOC_VERSION, ASCENDC_TPL_UI_LIST, SOC_ASCEND910B),
        // xllm-ops: A2 不支持 gate，HAS_GATE 固定为 0（键值与原版相同）
        ASCENDC_TPL_BOOL_SEL(ALLTO_ALL_MM_HAS_GATE, 0),
        ASCENDC_TPL_TILING_STRUCT_SEL(AlltoallGateMatmulTilingData)),
    ASCENDC_TPL_ARGS_SEL(
        // 动态量化，需要指定bias类别
        ASCENDC_TPL_BOOL_SEL(ALLTO_ALL_MM_HAS_BIAS, 0, 1), ASCENDC_TPL_BOOL_SEL(ALLTO_ALL_MM_TRANSPOSE_X2, 0, 1),
        ASCENDC_TPL_UINT_SEL(ALLTO_ALL_MM_QUANT_TYPE, ASCENDC_TPL_UI_LIST, TILINGKEY_TPL_A16W8, TILINGKEY_TPL_A16W4),
        ASCENDC_TPL_UINT_SEL(ALLTO_ALL_MM_QUANT_BIAS_DTYPE, ASCENDC_TPL_UI_LIST, TILINGKEY_TPL_FP16, TILINGKEY_TPL_BF16,
                             TILINGKEY_TPL_FP32),
        ASCENDC_TPL_UINT_SEL(ALLTO_ALL_MM_SOC_VERSION, ASCENDC_TPL_UI_LIST, SOC_ASCEND910B),
        // xllm-ops: A2 不支持 gate，HAS_GATE 固定为 0（键值与原版相同）
        ASCENDC_TPL_BOOL_SEL(ALLTO_ALL_MM_HAS_GATE, 0),
        ASCENDC_TPL_TILING_STRUCT_SEL(AlltoallGateMatmulTilingData)),
    ASCENDC_TPL_ARGS_SEL(
        // 静态量化，需要指定bias类别
        ASCENDC_TPL_BOOL_SEL(ALLTO_ALL_MM_HAS_BIAS, 0, 1), ASCENDC_TPL_BOOL_SEL(ALLTO_ALL_MM_TRANSPOSE_X2, 0, 1),
        ASCENDC_TPL_UINT_SEL(ALLTO_ALL_MM_QUANT_TYPE, ASCENDC_TPL_UI_LIST, TILINGKEY_TPL_A4W4),
        ASCENDC_TPL_UINT_SEL(ALLTO_ALL_MM_QUANT_BIAS_DTYPE, ASCENDC_TPL_UI_LIST, TILINGKEY_TPL_FP16, TILINGKEY_TPL_BF16,
                             TILINGKEY_TPL_FP32),
        ASCENDC_TPL_UINT_SEL(ALLTO_ALL_MM_SOC_VERSION, ASCENDC_TPL_UI_LIST, SOC_ASCEND910B),
        // xllm-ops: A2 不支持 gate，HAS_GATE 固定为 0（键值与原版相同）
        ASCENDC_TPL_BOOL_SEL(ALLTO_ALL_MM_HAS_GATE, 0),
        ASCENDC_TPL_TILING_STRUCT_SEL(AlltoallGateMatmulTilingData)),
    // A3的模板参数校验
    // xllm-ops: A3 允许 HAS_GATE = 0（原行为）或 1（转置阶段乘 gate），两种情况共用同一个 tiling 结构体
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(ALLTO_ALL_MM_HAS_BIAS, 0, 1),
                         ASCENDC_TPL_BOOL_SEL(ALLTO_ALL_MM_TRANSPOSE_X2, 0, 1),
                         ASCENDC_TPL_UINT_SEL(ALLTO_ALL_MM_QUANT_TYPE, ASCENDC_TPL_UI_LIST, TILINGKEY_TPL_NOQUANT),
                         ASCENDC_TPL_UINT_SEL(ALLTO_ALL_MM_QUANT_BIAS_DTYPE, ASCENDC_TPL_UI_LIST, TILINGKEY_TPL_FP16,
                                              TILINGKEY_TPL_FP32),
                         ASCENDC_TPL_UINT_SEL(ALLTO_ALL_MM_SOC_VERSION, ASCENDC_TPL_UI_LIST, SOC_ASCEND910_93),
                         ASCENDC_TPL_BOOL_SEL(ALLTO_ALL_MM_HAS_GATE, 0, 1),
                         ASCENDC_TPL_TILING_STRUCT_SEL(AlltoallGateMatmulTilingDataA3)));
#endif // OP_KERNEL_ALLTOALL_GATE_MATMUL_TILING_KEY_H
