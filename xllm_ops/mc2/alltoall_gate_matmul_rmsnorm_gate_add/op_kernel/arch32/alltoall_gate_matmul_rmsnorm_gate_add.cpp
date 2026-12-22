/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 *
 * This program is free software: you can use, redistribute, and/or modify it under the terms of the
 * CANN Open Software License Agreement Version 2.0 ("License"). You should have received a copy of the
 * License with this software. If not, see the LICENSE file in the root of this software repository.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR
 * PURPOSE. See the License for the specific language governing permissions and limitations under the
 * License.
 */

/*!
 * \file alltoall_gate_matmul_rmsnorm_gate_add.cpp
 * \brief xllm-ops 扩展：AlltoallGateMatmulRmsnormGateAdd 的内核入口（A3 / ascend910_93，非量化，带 gate）。
 *
 * 由 alltoall_gate_matmul/op_kernel/arch32/alltoall_gate_matmul.cpp 派生：去掉 A2 与量化分支，
 * 流水换成带归一化收尾阶段的版本。通信器、转置（带 gate）两个阶段直接复用 AlltoallGateMatmul 的实现。
 * 内核参数顺序 = 算子定义里输入、可选输入、输出的顺序，最后是 workspace 与 tiling。
 */
#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "lib/matmul_intf.h"
#include "alltoall_gate_matmul_rmsnorm_gate_add_tiling_key.h"
#include "../alltoall_gate_matmul_rmsnorm_gate_add_kernel_base.h" // A3非量化与A5共用流水
// xllm-ops：矩阵乘沿用 MC2 基础算子的 MM_CFG_NO_PRELOAD 配置（DEFINE_MC2_MATMUL_FOR_MATMUL_COMPUTATION_A3_FP）。
// 2026-12-21 试过其它 MatmulConfig，都不要再用：GetMDLConfig 的 M/N 方向预加载（doMTE2Preload = 1/2，
// 即 mat_mul_v3_common.h 里的 MM_CFG_PRELOAD_NK/MK，名字与实际方向相反）要求 A 或 B 沿 K 整体放进 L1，
// 本算子的形状不满足，输出全部算错（y 的 1488 个分片全错）；K 方向预加载（doMTE2Preload = 3）数值正确但更慢
// （3.41 对 3.25 ms）；unit flag 与 L1/UB 复用开关对数值和时间都没有影响。
#include "../alltoall_gate_matmul_rmsnorm_gate_add_pipeline.h"
#include "mc2_vec_transpose_gate.h" // AlltoallGateMatmul 的带 gate 转置阶段，mc2/common/op_kernel
#include "window_communicator.h" // xllm-ops routeB：窗口直写通信器，mc2/common/op_kernel

using namespace AscendC;
using namespace Mc2Kernel;

#ifndef ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_A3_IMPL
#define ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_A3_IMPL_WITH(tilingData, pipe) \
    do { \
        /* CommunicationType 由外层按通信路径声明（窗口直写或 MC2/AICPU） */ \
        CommunicationType commImplName(&tilingData); \
        using TransposeType = MC2KernelTemplate::MC2VecTransposeGate<DTYPE_X1>; \
        TransposeType transposeImplName(&pipe); \
        DEFINE_MC2_MATMUL_CONTEXT_FOR_MATMUL_COMPUTATION_A3_FP(ComputationContextType); \
        DEFINE_MC2_MATMUL_FOR_MATMUL_COMPUTATION_A3_FP(false, ALLTO_ALL_MM_TRANSPOSE_X2, ComputationType); \
        ComputationType matmulImplName(&pipe); \
        /* xllm-ops 扩展：归一化收尾阶段，只在向量核上运行 */ \
        using EpilogueType = MC2KernelTemplate::Mc2RmsnormGateAddEpilogue<DTYPE_X1>; \
        EpilogueType epilogueImplName(&pipe); \
        using SchedulerContextType = AlltoallGateMatmulRmsnormGateAddPipelineContext< \
            ComputationContextType, MC2KernelTemplate::Mc2NormEpilogueContext>; \
        using SchedulerType = AlltoallGateMatmulRmsnormGateAddPipeLine< \
            CommunicationType, TransposeType, ComputationType, EpilogueType, SchedulerContextType>; \
        SchedulerType SchedulerImpl(&commImplName, &transposeImplName, &matmulImplName, &epilogueImplName); \
        AlltoallGateMatmulRmsnormGateAddKernelBase<SchedulerType, SchedulerContextType, AlltoallGateMatmulRmsnormGateAddTilingDataA3> op(&SchedulerImpl); \
        op.Init(x1, x2, gate, residual, norm_weight, gate_table, next_weight, scale, shift, ids, y, h, ffn_in, \
                workspaceGM, &tilingData, &pipe); \
        /* MC2TransposeGateContext 继承自 MC2TransposeContext，流水通过基类指针使用它；gate 专用字段在此填充 */ \
        auto* gateCtx = transposeImplName.GetContextPtr(); \
        gateCtx->gateAddr = gate; \
        gateCtx->headsPerRank = tilingData.alltoallGateMatmulTilingInfo.headsPerRank; \
        gateCtx->headDim = tilingData.alltoallGateMatmulTilingInfo.headDim; \
        gateCtx->commAddr = workspaceGM; \
        op.Process(); \
    } while (0)

// xllm-ops routeB：HcclShmem 窗口直写通信分派（tiling 字段 useWindowComm，host 侧由 XLLM_A2AMM_WINCOMM 填写）。
// 通信器类型是流水线的模板参数：窗口直写分支实例化 WindowCommunicator，否则保持 MC2/AICPU 原路径。
#define ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_A3_IMPL(tilingData, pipe) \
    do { \
        if (tilingData.alltoallGateMatmulTilingInfo.useWindowComm != 0) { \
            using CommunicationType = MC2KernelTemplate::WindowCommunicator< \
                MC2KernelTemplate::MC2AlltoAllContext, AlltoallGateMatmulRmsnormGateAddTilingDataA3>; \
            ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_A3_IMPL_WITH(tilingData, pipe); \
        } else { \
            DEFINE_MC2_HCCL_FOR_COMMUNICATION(false, HcclServerType::HCCL_SERVER_TYPE_AICPU, \
                                              MC2KernelTemplate::MC2AlltoAllContext, AlltoallGateMatmulRmsnormGateAddTilingDataA3, \
                                              MC2KernelTemplate::MC2AlltoAllPrimitives, 0, 1, CommunicationType); \
            ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_A3_IMPL_WITH(tilingData, pipe); \
        } \
    } while (0)
#endif

// 模板参数的顺序和名称与 alltoall_gate_matmul_rmsnorm_gate_add_tiling_key.h 的声明一致（构建工具按名称对应，
// 不能省略或改名）；本算子不支持 bias 与量化，HAS_BIAS / QUANT_TYPE / QUANT_BIAS_DTYPE / HAS_GATE 恒为
// 0 / 0 / FP16 或 FP32 / 1。
template <bool ALLTO_ALL_MM_HAS_BIAS, bool ALLTO_ALL_MM_TRANSPOSE_X2, int ALLTO_ALL_MM_QUANT_TYPE,
          int ALLTO_ALL_MM_QUANT_BIAS_DTYPE, int ALLTO_ALL_MM_SOC_VERSION, bool ALLTO_ALL_MM_HAS_GATE>
__global__ __aicore__ void alltoall_gate_matmul_rmsnorm_gate_add(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale,
                                            GM_ADDR x2_scale, GM_ADDR comm_scale, GM_ADDR x1_offset, GM_ADDR x2_offset,
                                            GM_ADDR gate, GM_ADDR residual, GM_ADDR norm_weight, GM_ADDR gate_table,
                                            GM_ADDR next_weight, GM_ADDR scale, GM_ADDR shift, GM_ADDR ids,
                                            GM_ADDR y, GM_ADDR all2all_out, GM_ADDR h, GM_ADDR ffn_in,
                                            GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    // 使用自定义 tiling 结构体（ASCENDC_TPL_TILING_STRUCT_SEL）时，opc 要求源码里登记一个默认结构体
    //（原算子在 A2 头文件里登记的是 AlltoallGateMatmulTilingData；本算子只有 A3 一种结构体）
    REGISTER_TILING_DEFAULT(AlltoallGateMatmulRmsnormGateAddTilingDataA3);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2); // A2、A3的kernel task都采用1:2模式

    TPipe pipe;
    // A3结构体注册由tilingkey的编译宏ASCENDC_TPL_TILING_STRUCT_SEL实现
    GET_TILING_DATA_WITH_STRUCT(AlltoallGateMatmulRmsnormGateAddTilingDataA3, tilingData, tilingGM);
    (void)bias;
    (void)x1_scale;
    (void)x2_scale;
    (void)comm_scale;
    (void)x1_offset;
    (void)x2_offset;
    (void)all2all_out;

    if constexpr (ALLTO_ALL_MM_SOC_VERSION == SOC_ASCEND910_93) {
        using DtypeBias = DTYPE_X1; // 不支持 bias；矩阵乘接口仍需要一个类型
        ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_A3_IMPL(tilingData, pipe);
    }
}
