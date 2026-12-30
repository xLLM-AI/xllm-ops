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
 * \file alltoall_gate_matmul_rmsnorm_gate_add_tiling_base.h
 * \brief
 */
#ifndef ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_TILING_BASE_H
#define ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_TILING_BASE_H

#include "mc2/matmul_allto_all/op_host/op_tiling/common/allto_all_formulaic_tiling.h"
#include "mc2/common/op_host/alltoall_gate_matmul_ext.h" // also includes matmul_allto_all_util_tiling.h of ops-transformer
#include "op_host/op_tiling/mc2_tiling_utils.h"
#include "op_host/op_tiling/mc2_tiling_struct.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "tiling/tiling_api.h"
#include "../../op_kernel/arch32/alltoall_gate_matmul_rmsnorm_gate_add_tiling_data.h"

namespace MC2Tiling {
// xllm-ops 扩展：归一化收尾的输入、输出、属性下标。前 16 个输入、2 个输出、16 个属性与 AlltoallGateMatmul 相同
// （下标常量在 matmul_allto_all_util_tiling.h），这里一律追加在末尾。
constexpr size_t INPUT_RESIDUAL_INDEX = 9;
constexpr size_t INPUT_NORM_WEIGHT_INDEX = 10;
constexpr size_t INPUT_GATE_TABLE_INDEX = 11;
constexpr size_t INPUT_NEXT_WEIGHT_INDEX = 12;
constexpr size_t INPUT_SCALE_INDEX = 13;
constexpr size_t INPUT_SHIFT_INDEX = 14;
constexpr size_t INPUT_IDS_INDEX = 15;
constexpr size_t OUTPUT_H_INDEX = 2;
constexpr size_t OUTPUT_FFN_IN_INDEX = 3;
constexpr size_t ATTR_EPSILON_INDEX = 16;
// 收尾阶段的内核上限：一个任务的整行 fp32 权重两份各占 N * 4B 的 UB
constexpr uint64_t NORM_EPILOGUE_MAX_N = 8192;
// 列块按 64 个 fp32 一段求部分和，N 必须是 64 的倍数
constexpr uint64_t NORM_EPILOGUE_N_ALIGN = 64;

class AlltoallGateMatmulRmsnormGateAddTilingBase : public Ops::Transformer::OpTiling::TilingBaseClass {
public:
    explicit AlltoallGateMatmulRmsnormGateAddTilingBase(gert::TilingContext* context)
        : TilingBaseClass(context)
    {}
    ~AlltoallGateMatmulRmsnormGateAddTilingBase() override = default;

    void Reset(gert::TilingContext* context) override
    {
        TilingBaseClass::Reset(context);
    }

protected:
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetWorkspaceSize() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus CheckInput()
    {
        return ge::GRAPH_SUCCESS;
    }
    virtual CutResult GetCutResOfCommAndCompute();
    ge::graphStatus TileCommAndCompute();
    void SetUserWorkSpace();
    // 分级任务表（XLLM_A2AMM_TASKS）：把前几个任务的行数填进 taskRows_，最后一个任务取剩余行；行数相同的任务归为
    // 同一个尺寸类（classRows_ / classNum_，每个类一份 matmul tiling）。开关没有设置或不合法时 taskLayout_ 保持 0
    void ParseGradedTasks(uint64_t totalRows);
    ge::graphStatus CheckAlltoAllOutShape(const gert::TilingContext* context, const char* opName);
    ge::graphStatus CheckAlltoAllOut(const gert::TilingContext* context, const char* opName);
    ge::graphStatus CheckMatrixMulShapes(const gert::TilingContext* context, const char* opName);
    ge::graphStatus SetAlltoallGateMatmulRmsnormGateAddShapeInfo(const gert::TilingContext* context, TilingContextInfo& contextInfo);
    ge::graphStatus CheckKcQuantTensorDataType(const gert::TilingContext* context, const char* opName);
    ge::graphStatus CheckKcQuantShapeInfo(const gert::TilingContext* context, const char* opName,
                                          const OpAttrIndexSchema& indexSchema);

    NpuArch npuArch_;
    const char* opName_{nullptr};
    uint32_t libApiWorkSpaceSize_{0};
    uint32_t cvRatio_{1};
    uint8_t hcclServerType_{0};
    TilingContextInfo contextInfo_;
    TilingInferredInfo inferredInfo_;
    // 分级任务表（TileCommAndCompute 里由 XLLM_A2AMM_TASKS 填写；taskLayout_ == 0 表示沿用等分任务）
    uint8_t taskLayout_{0};
    uint32_t taskNum_{0};
    uint32_t taskRows_[A2AMM_GRADED_MAX_TASKS]{};
    uint32_t taskClass_[A2AMM_GRADED_MAX_TASKS]{};
    uint32_t classNum_{0};
    uint32_t classRows_[A2AMM_GRADED_MAX_CLASSES]{};
#if MC2_DFX_ENABLE
    Utils::DfxWorkspaceLayoutInfo workspaceLayout_{};
#endif

private:
    // 功能后移，基类的GetShapeAttrsInfo在isCapable之前，当前将校验和参数获取放到子类的DoOptiling中
    ge::graphStatus GetShapeAttrsInfo() override;
    // 在框架中没有实际使用
    ge::graphStatus DoLibApiTiling() override;
};
} // namespace MC2Tiling
#endif
