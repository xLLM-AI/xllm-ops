/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file alltoall_gate_matmul_tiling_data.h
 * \brief 定义tiling_data
 */
#ifndef ALLTOALL_GATE_MATMUL_TILING_DATA_H
#define ALLTOALL_GATE_MATMUL_TILING_DATA_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"
#include "common/op_kernel/mc2_tiling_struct.h"
#include "3rd/mat_mul_v3/op_kernel/mat_mul_v3_tiling_data.h"

struct AlltoallGateMatmulTilingInfoA3 {
    uint32_t rankDim;      // 卡数:kernel能通过hccl接口获取到就直接删除
    uint32_t tileM;        // 头块大小
    uint32_t tileCnt;      // 头块数量
    uint32_t tailM;        // 尾块大小
    uint32_t tailCnt;      // 尾块数量
    uint32_t biasLen;      // bias地址大小
    uint32_t rankM;        // M轴大小,此处的rankM是X1的M
    uint32_t rankN;        // N轴大小，此处的rankN是X2的N（非转置）
    uint32_t rankK;        // K轴大小,此处的rankK是X1的K
    uint32_t aicCoreNum;   // 核数
    uint64_t commLen;      // 通信地址大小
    uint64_t permuteLen;   // 重排空间大小
    uint64_t hcclDataType; // hccl通信枚举值
    // xllm-ops 扩展（gate 功能）：仅在可选输入 gate 存在时有效，否则为 0。
    // gate 形状为 [ceil(rankM / rankDim), rankDim * headsPerRank]（rankM 是 x1 的 M），每个系数沿 headDim 重复（repeat_interleave）。
    uint32_t headsPerRank; // 本 rank 负责的 head 数 H_local；rankK = headsPerRank * headDim
    uint32_t headDim;      // 每个 head 的维度 D
    // xllm-ops routeB（HcclShmem 窗口直写通信，env XLLM_A2AMM_WINCOMM=1 开启）：
    uint8_t useWindowComm; // 1 = kernel 侧 WindowCommunicator 直写远端窗口；0 = MC2/AICPU 协议
    uint8_t winDbgFlags;   // 调试位（XLLM_WINCOMM_DBG）：bit0 跳过发送，bit1 跳过 staging，bit3 标记/转储，
                           // bit4-5 搬运缓冲总量 128K/32K/8K/160K，bit6 跳过屏障，bit7 整体旁路
    uint8_t winAivPlan;    // 1 = L0 aiv 计划（无 AICPU server 任务，配对 MTE server 类型），kernel 跳过 MC2 生命周期
};

struct AlltoallGateMatmulTilingDataA3 {
    Mc2InitTiling mc2InitTiling; // 初始化通信任务配置
    Mc2CcTiling mc2CcTiling;     // 具体每个通信任务的参数配置
    AlltoallGateMatmulTilingInfoA3 alltoallGateMatmulTilingInfo;
    Mc2MatmulV3TilingData mc2MmV3TileTilingData; // 通算切分头块matmul tiling数据
    Mc2MatmulV3TilingData mc2MmV3TailTilingData; // 通算切分尾块matmul tiling数据
};

#endif // ALLTOALL_GATE_MATMUL_TILING_DATA_H
