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
 * \file alltoall_gate_matmul_rmsnorm_gate_add_tiling_data.h
 * \brief 定义tiling_data
 */
#ifndef ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_TILING_DATA_H
#define ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_TILING_DATA_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"
#include "common/op_kernel/mc2_tiling_struct.h"
#include "3rd/mat_mul_v3/op_kernel/mat_mul_v3_tiling_data.h"

// 分级任务（taskLayout != 0）的上限：任务数、不同行数（尺寸类，每个类一份 matmul tiling）的个数
constexpr uint32_t A2AMM_GRADED_MAX_TASKS = 8;
constexpr uint32_t A2AMM_GRADED_MAX_CLASSES = 5;

struct AlltoallGateMatmulRmsnormGateAddTilingInfoA3 {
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
    // xllm-ops routeB（HcclShmem 窗口直写通信，本算子默认开启，env XLLM_A2AMM_WINCOMM=0 关闭）：
    uint8_t useWindowComm; // 1 = kernel 侧 WindowCommunicator 直写远端窗口；0 = MC2/AICPU 协议
    uint8_t winDbgFlags;   // 调试位（XLLM_WINCOMM_DBG）：bit0 跳过发送，bit1 跳过 staging，bit3 标记/转储，
                           // bit4-5 搬运缓冲总量 128K/32K/8K/160K，bit6 跳过屏障，bit7 整体旁路
    uint8_t winAivPlan;    // 1 = L0 aiv 计划（无 AICPU server 任务，配对 MTE server 类型），kernel 跳过 MC2 生命周期
    // xllm-ops 扩展（归一化收尾阶段）
    float epsilon;         // inv = rsqrt(mean(square) + epsilon)
    uint32_t normRows;     // y / h / ffn_in 的行数 = ceil(rankM / rankDim)
    uint32_t tableRows;    // gate_table / scale / shift 的行数
    // 分阶段调试位（XLLM_A2AMM_STAGEDBG，仅调试）：bit0 跳过转置，bit1 跳过矩阵乘，bit2 跳过归一化收尾
    //（被跳过的阶段照常置同步标志，输出无效；跳过矩阵乘后收尾读到的是未写入的 y，收尾的耗时会失真），
    // bit3 关闭"转置直读窗口"（回到暂存拷贝），bit4 时间线周期标记（周期计数不反映等待时间，只能看顺序），
    // bit5 向量核纯标量空转（每个任务 stageDbgAux × 1000 次乘加），
    // bit6 转置直读窗口的同时仍做一遍"窗口 -> commOut"的暂存拷贝（纯搬运），
    // bit7 向量核做小占用面积的搬运（每个任务每个块把一个 chunk 拷 stageDbgAux 次），bit11 让它每次迭代拷不同的 chunk，
    // bit8 / bit9 / bit10 分别给暂存拷贝、收尾的六块数据、发送时读的 x1 加"不进 L2 缓存"的提示。
    // bit5–bit11 是一组对照实验位，用来区分向量侧的标量、缓存内的搬运和访存对 Cube 核矩阵乘的影响（标量和
    // 缓存内的搬运能与矩阵乘重叠，流过 HBM 的搬运会拖慢矩阵乘的装载）。
    uint32_t stageDbgFlags;
    uint32_t stageDbgAux;  // 调试位的附加参数（XLLM_A2AMM_STAGEAUX）
    // 分级任务（XLLM_A2AMM_TASKS 给出前几个任务的行数，最后一个任务取剩余行；仅窗口直写路径。默认使用分级
    // 任务表，XLLM_A2AMM_TASKS=0 回到等分）。
    // taskLayout != 0 时整次调用是一条流水，第 i 个任务处理 taskFirstRow[i] 起的 taskRows[i] 行，行数相同的任务
    // 属于同一个尺寸类 taskClass[i]；每个尺寸类的 matmul tiling 由主机按该类的行数计算，依次放在 TilingData 的
    // mc2MmV3TileTilingData、mc2MmV3TailTilingData、mc2MmV3GradedTilingData[] 里（classNum <= A2AMM_GRADED_MAX_CLASSES）。
    // 第一个任务可以很小（流水开头露在外面的通信 + 转置随之变小），后面的任务逐渐加大，最后一个任务也可以很小
    // （末尾露在外面的收尾随之变小）。taskLayout == 0 时保持"头块组 + 尾块组"两条流水，这些字段无效。
    uint8_t taskLayout;
    uint32_t taskNum;
    uint32_t classNum;
    uint32_t taskRows[A2AMM_GRADED_MAX_TASKS];
    uint32_t taskFirstRow[A2AMM_GRADED_MAX_TASKS];
    uint32_t taskClass[A2AMM_GRADED_MAX_TASKS];
};

struct AlltoallGateMatmulRmsnormGateAddTilingDataA3 {
    Mc2InitTiling mc2InitTiling; // 初始化通信任务配置
    Mc2CcTiling mc2CcTiling;     // 具体每个通信任务的参数配置
    AlltoallGateMatmulRmsnormGateAddTilingInfoA3 alltoallGateMatmulTilingInfo;
    Mc2MatmulV3TilingData mc2MmV3TileTilingData; // 通算切分头块matmul tiling数据
    Mc2MatmulV3TilingData mc2MmV3TailTilingData; // 通算切分尾块matmul tiling数据
    Mc2MatmulV3TilingData mc2MmV3GradedTilingData[A2AMM_GRADED_MAX_CLASSES - 2]; // 分级任务第 3–5 个尺寸类的matmul tiling
};

#endif // ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_TILING_DATA_H
