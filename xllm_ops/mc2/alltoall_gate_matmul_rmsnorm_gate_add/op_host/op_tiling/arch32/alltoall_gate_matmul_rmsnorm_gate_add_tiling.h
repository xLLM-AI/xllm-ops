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
 * \file alltoall_gate_matmul_rmsnorm_gate_add_tiling.h
 * \brief
 */

#ifndef ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_TILING_A3_H
#define ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_TILING_A3_H

#include <string>

#include "../alltoall_gate_matmul_rmsnorm_gate_add_tiling_base.h"
#include "mc2/3rd/mat_mul_v3/op_host/op_tiling/matmul_v3_base_tiling.h"
#include "mc2/alltoall_gate_matmul_rmsnorm_gate_add/op_kernel/arch32/alltoall_gate_matmul_rmsnorm_gate_add_tiling_data.h"
#include "mc2/alltoall_gate_matmul_rmsnorm_gate_add/op_kernel/arch32/alltoall_gate_matmul_rmsnorm_gate_add_tiling_key.h"
#include "mc2/common/op_host/alltoall_gate_matmul_ext.h"
#include "mc2_matmul_tiling_cfg.h"
#include "op_host/op_tiling/new_mc2_tiling_utils.h"
#include "securec.h"

namespace MC2Tiling {

using namespace optiling;
using namespace mc2_matmul_v3_advanced;

class AlltoallGateMatmulRmsnormGateAddTilingA3 : public AlltoallGateMatmulRmsnormGateAddTilingBase {
    friend class AlltoallGateMatmulRmsnormGateAddMmHelper;

public:
    explicit AlltoallGateMatmulRmsnormGateAddTilingA3(gert::TilingContext* context);
    ~AlltoallGateMatmulRmsnormGateAddTilingA3() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;

    ge::graphStatus CheckA3NonQuantTensorDataType(const gert::TilingContext* context, const char* opName);
    ge::graphStatus CheckOpInputInfo();
    ge::graphStatus InitTilingContextParameters();
    ge::graphStatus DoMMTiling();

    ge::graphStatus SetHcclTiling();
    void SetTilingInfo(AlltoallGateMatmulRmsnormGateAddTilingInfoA3& tilingInfo) const;
    // xllm-ops 扩展（gate 功能）
    ge::graphStatus CheckGateInfo();
    // xllm-ops 扩展：归一化收尾的输入、输出与 epsilon
    ge::graphStatus CheckNormInputs();

private:
    void PrintAlltoallGateMatmulRmsnormGateAddTilingData(AlltoallGateMatmulRmsnormGateAddTilingDataA3& alltoallGateMatmulTilingDataA3);
    void PrintAlltoallGateMatmulRmsnormGateAddTilingInfo(const std::string& opName, AlltoallGateMatmulRmsnormGateAddTilingInfoA3& tilingInfo);

    AlltoallGateMatmulRmsnormGateAddTilingDataA3 localTilingData_;
    std::string socVersionStr_;
    // xllm-ops 扩展（gate 功能）：可选输入 gate 存在时为 true，由 CheckGateInfo 设置
    bool hasGate_ = false;
};

class AlltoallGateMatmulRmsnormGateAddMmHelper : public mc2_matmul_v3::Mc2MatmulV3BaseTiling {
public:
    AlltoallGateMatmulRmsnormGateAddMmHelper(AlltoallGateMatmulRmsnormGateAddTilingA3& alltoAllMatmulTilingA3, Mc2MatmulV3TilingData& data);

    ge::graphStatus GetShapeAttrsInfo() override;

private:
    AlltoallGateMatmulRmsnormGateAddTilingA3& tilingProcesser_;
};

} // namespace MC2Tiling
#endif
