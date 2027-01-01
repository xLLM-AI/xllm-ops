/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "alltoall_gate_matmul_rmsnorm_gate_add_base.h"

#include "acl/acl.h"
#include "aclnnInner_alltoall_gate_matmul_rmsnorm_gate_add.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/transdata.h"
#include "common/op_api/mc2_aclnn_util.h"
#include "common/utils/hccl_util.h"
#include "common/utils/op_mc2.h"
#include "common/utils/op_mc2_def.h"
#include "mc2/common/utils/mc2_comm_utils.h"
#include "mc2/matmul_allto_all/op_api/matmul_allto_all_util.h"
#include "opdev/common_types.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "securec.h"
#include "platform/soc_spec.h"

namespace {

using namespace op;
using namespace l0op;
using namespace matmul_allto_all_check;

// 检查必要输入是否为空，必须非空
static bool CheckNotNull(const aclTensor* x1, const aclTensor* x2, const aclTensor* output)
{
    if (x1 == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "Input x1 should not be null.");
        return false;
    }
    if (x2 == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "Input x2 should not be null.");
        return false;
    }
    if (output == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "Output should not be null.");
        return false;
    }
    return true;
}

// 检查是否有空tensor
// 非量化场景支持x1的m轴为0，即token提示词为空
static bool CheckNotEmptyTensor(const aclTensor* x1, const aclTensor* x2, bool transposeX2)
{
    auto kVal1 = x1->GetViewShape().GetDim(1);
    auto kVal2 = transposeX2 ? x2->GetViewShape().GetDim(1) : x2->GetViewShape().GetDim(0);
    auto nVal = transposeX2 ? x2->GetViewShape().GetDim(0) : x2->GetViewShape().GetDim(1);
    OP_API_CHECK((kVal1 == ZERO), {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "X1 is empty tensor with zero dimK, which is unsupported.");
        return false;
    });
    OP_API_CHECK((kVal2 == ZERO), {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "X2 is empty tensor with zero dimK, which is unsupported.");
        return false;
    });
    OP_API_CHECK((nVal == ZERO), {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "X2 is empty tensor with zero dimN, which is unsupported.");
        return false;
    });
    return true;
}

// 根据API定义，列出allto_all_matmul非量化输入X所能支持的所有dtype
static const std::initializer_list<op::DataType> X_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT16,
                                                                         op::DataType::DT_BF16};
// 根据API定义，列出allto_all_matmul非量化输出Output所能支持的所有dtype
static const std::initializer_list<op::DataType> OUTPUT_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT16,
                                                                              op::DataType::DT_BF16};

// 校验所有输入的参数类型是否正确
static bool CheckAllDtypesValid(const aclTensor* x1, const aclTensor* x2, const aclTensor* biasOptional,
                                const aclTensor* output, const aclTensor* alltoAllOutOptional)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x1, X_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x2, X_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(output, OUTPUT_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SAME(x1, x2, return false);
    OP_CHECK_DTYPE_NOT_SAME(x1, output, return false);
    if (biasOptional != nullptr) {
        if (biasOptional->GetDataType() != op::DataType::DT_FLOAT && biasOptional->GetDataType() != x1->GetDataType()) {
            OP_LOGE_WITH_INVALID_INPUT_DTYPE("aclnnAlltoallGateMatmulRmsnormGateAddWithGate", "bias",
                                             op::ToString(biasOptional->GetDataType()).GetString(),
                                             "x1Dtype or float32");
            return false;
        }
    }
    if (alltoAllOutOptional != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(alltoAllOutOptional, X_DTYPE_SUPPORT_LIST, return false);
        OP_CHECK_DTYPE_NOT_SAME(x1, alltoAllOutOptional, return false);
    }
    return true;
}

// 检查所有要用到的输入format是否为ND，不支持私有格式，如果内部不为ND格式，会打印warning日志，并将format转换为ND格式
static bool CheckFormat(const aclTensor* x1, const aclTensor* x2, const aclTensor* biasOptional,
                        const aclTensor* output, const aclTensor* alltoAllOutOptional)
{
    // 输入格式不支持私有格式
    if (IsPrivateFormat(x1->GetStorageFormat())) {
        OP_LOGE_WITH_INVALID_INPUT_FORMAT("aclnnAlltoallGateMatmulRmsnormGateAddWithGate", "x1", op::ToString(x1->GetStorageFormat()).GetString(),
                                          "ND");
        return false;
    }
    if (IsPrivateFormat(x2->GetStorageFormat())) {
        OP_LOGE_WITH_INVALID_INPUT_FORMAT("aclnnAlltoallGateMatmulRmsnormGateAddWithGate", "x2", op::ToString(x2->GetStorageFormat()).GetString(),
                                          "ND");
        return false;
    }
    if (biasOptional != nullptr) {
        if (IsPrivateFormat(biasOptional->GetStorageFormat())) {
            OP_LOGE_WITH_INVALID_INPUT_FORMAT("aclnnAlltoallGateMatmulRmsnormGateAddWithGate", "bias",
                                              op::ToString(biasOptional->GetStorageFormat()).GetString(), "ND");
            return false;
        }
    }
    if (IsPrivateFormat(output->GetStorageFormat())) {
        OP_LOGE_WITH_INVALID_INPUT_FORMAT("aclnnAlltoallGateMatmulRmsnormGateAddWithGate", "output",
                                          op::ToString(output->GetStorageFormat()).GetString(), "ND");
        return false;
    }
    if (alltoAllOutOptional != nullptr) {
        if (IsPrivateFormat(alltoAllOutOptional->GetStorageFormat())) {
            OP_LOGE_WITH_INVALID_INPUT_FORMAT("aclnnAlltoallGateMatmulRmsnormGateAddWithGate", "alltoAllOut",
                                              op::ToString(alltoAllOutOptional->GetStorageFormat()).GetString(), "ND");
            return false;
        }
    }
    return true;
}

// 兼容性处理，非ND格式转换为ND格式
static bool ReFormatNotND(const aclTensor* x1, const aclTensor* x2, const aclTensor* biasOptional,
                          const aclTensor* output, const aclTensor* alltoAllOutOptional)
{
    // 内部只处理ND格式，这里做reformat操作
    if (x1->GetStorageFormat() != op::Format::FORMAT_ND) {
        OP_LOGW("x1 origin format is %s.", op::ToString(x1->GetStorageFormat()).GetString());
        x1 = l0op::ReFormat(x1, op::Format::FORMAT_ND);
        CHECK_RET(x1 != nullptr, false);
    }
    if (x2->GetStorageFormat() != op::Format::FORMAT_ND) {
        OP_LOGW("x2 origin format is %s.", op::ToString(x2->GetStorageFormat()).GetString());
        x2 = l0op::ReFormat(x2, op::Format::FORMAT_ND);
        CHECK_RET(x2 != nullptr, false);
    }
    if (biasOptional != nullptr) {
        if (biasOptional->GetStorageFormat() != op::Format::FORMAT_ND) {
            OP_LOGW("bias origin format is %s.", op::ToString(biasOptional->GetStorageFormat()).GetString());
            biasOptional = l0op::ReFormat(biasOptional, op::Format::FORMAT_ND);
            CHECK_RET(biasOptional != nullptr, false);
        }
    }
    if (output->GetStorageFormat() != op::Format::FORMAT_ND) {
        OP_LOGW("output origin format is %s.", op::ToString(output->GetStorageFormat()).GetString());
        output = l0op::ReFormat(output, op::Format::FORMAT_ND);
        CHECK_RET(output != nullptr, false);
    }
    if (alltoAllOutOptional != nullptr) {
        if (alltoAllOutOptional->GetStorageFormat() != op::Format::FORMAT_ND) {
            OP_LOGW("alltoallout origin format is %s.",
                    op::ToString(alltoAllOutOptional->GetStorageFormat()).GetString());
            alltoAllOutOptional = l0op::ReFormat(alltoAllOutOptional, op::Format::FORMAT_ND);
            CHECK_RET(alltoAllOutOptional != nullptr, false);
        }
    }
    return true;
}

static aclnnStatus CheckAndHandleParams(const aclTensor* x1, const aclTensor* x2, const aclTensor* biasOptional,
                                        const aclIntArray* alltoAllAxesOptional, const char* group,
                                        const char* commMode, bool transposeX1, bool transposeX2,
                                        const aclTensor* output, const aclTensor* alltoAllOutOptional)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(x1, x2, output), ACLNN_ERR_PARAM_NULLPTR);
    // 2. 检查空tensor
    CHECK_RET(CheckNotEmptyTensor(x1, x2, transposeX2), ACLNN_ERR_PARAM_INVALID);
    // 3. 检查shape
    CHECK_RET(CheckShapeAAMM("alltoall_gate_matmul_rmsnorm_gate_add", x1, x2, biasOptional, transposeX2, output, alltoAllOutOptional),
              ACLNN_ERR_PARAM_INVALID);
    // 4. 检查输入的数据类型是否在API支持的数据类型范围之内，需要根据api定义校验
    CHECK_RET(CheckAllDtypesValid(x1, x2, biasOptional, output, alltoAllOutOptional), ACLNN_ERR_PARAM_INVALID);
    // 5. 检查输入的数据格式是否为ND
    CHECK_RET(CheckFormat(x1, x2, biasOptional, output, alltoAllOutOptional), ACLNN_ERR_PARAM_INVALID);
    // 6. 兼容性处理非ND格式
    CHECK_RET(ReFormatNotND(x1, x2, biasOptional, output, alltoAllOutOptional), ACLNN_ERR_PARAM_INVALID);
    // 7. 检查alltoallAxes是否为空或者[-2,-1]
    CHECK_RET(CheckAlltoAllAxes("alltoall_gate_matmul_rmsnorm_gate_add", alltoAllAxesOptional, false), ACLNN_ERR_PARAM_INVALID);
    // 8. 检查transposeX1是否合法, 目前不能为true
    CHECK_RET(CheckTransposeX1("alltoall_gate_matmul_rmsnorm_gate_add", transposeX1), ACLNN_ERR_PARAM_INVALID);
    // 9. 检查group长度是否小于等于128
    CHECK_RET(CheckGroupLength("alltoall_gate_matmul_rmsnorm_gate_add", group), ACLNN_ERR_PARAM_INVALID);
    // 检查commMode非空指针
    if (commMode == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "commMode should not be nullptr.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    // 如果所有检查都通过，且reformat也通过，输出参数检查成功
    OP_LOGD("aclnnAlltoallGateMatmulRmsnormGateAdd checkParams success");
    return ACLNN_SUCCESS;
}

static aclnnStatus DealWithEmptyTensor(uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_LOGD("AlltoAllMatmul, dealing with empty tensor.");
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    *workspaceSize = 0;
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

// xllm-ops 通信路径开关。本算子默认走 HcclShmem 窗口直写（L0 传 "aiv" 计划 + MTE server 类型，kernel 自管窗口
// 通信、无 AICPU server 任务）：16 rank、每 rank 2606 行时整算子 1.28 ms，MC2/AICPU 协议是 1.69 ms，而且分级任务、
// 转置直读窗口只在窗口直写路径上生效。窗口直写是直接写对端设备的地址，要求通信组内的 rank 在同一台机器上，
// 跨机器的通信组要设 XLLM_A2AMM_WINCOMM=0 走 MC2/AICPU 协议。XLLM_A2AMM_AIVPLAN=0 仅供调试：单独退回 AICPU
// server 类型。
bool XllmWindowCommEnabled()
{
    const char* winCommEnv = getenv("XLLM_A2AMM_WINCOMM");
    const char* aivPlanEnv = getenv("XLLM_A2AMM_AIVPLAN");
    const bool off = (winCommEnv != nullptr && winCommEnv[0] == '0');
    const bool planOff = (aivPlanEnv != nullptr && aivPlanEnv[0] == '0');
    return !off && !planOff;
}

static const char* GetCommMode() {
  if (GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510) {
    const char* mode = getenv("XLLM_A2AMM_A5_COMM");
    if (mode != nullptr && mode[0] != '\0') {
      return mode;
    }
  }
  return "ai_cpu";
}
} // namespace

extern "C" void __attribute__((weak)) NnopbaseSetHcclServerType(void* executor, NnopbaseHcclServerType sType);

extern "C" void NnopbaseSetUserHandle(void* executor, void* handle);

extern "C" void* NnopbaseGetUserHandle(void* executor);

// xllm-ops 扩展：L2 接口调用 L0（opbuild 生成的 aclnnInner 接口）前，把本算子不支持的可选输入与属性补上默认值。
// 入参顺序由 opbuild 按原型生成：全部输入（含可选）-> 全部属性 -> 全部输出 -> workspaceSize/executor。
extern "C" aclnnStatus InnerAlltoallGateMatmulRmsnormGateAddGetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gate, const aclTensor* residual,
    const aclTensor* normWeight, const aclTensor* gateTable, const aclTensor* nextWeight, const aclTensor* scale,
    const aclTensor* shift, const aclTensor* ids, const aclIntArray* alltoAllAxesOptional, const char* group,
    bool transposeX2, int64_t headsPerRank, int64_t headDim, float epsilon, const aclTensor* y, const aclTensor* h,
    const aclTensor* ffnIn, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    // ACL和GE的datatype枚举值对undefined定义不同，inner接口进入到算子内部，需要使用GE枚举值，因此此处使用的枚举值为28
    const int64_t GE_UNDEFINED = 28;
    // 根据算子原型定义默认值（本算子不支持的可选输入与量化属性）
    aclTensor* biasOptional = nullptr;
    aclTensor* x1ScaleOptional = nullptr;
    aclTensor* x2ScaleOptional = nullptr;
    aclTensor* commScaleOptional = nullptr;
    aclTensor* x1OffsetOptional = nullptr;
    aclTensor* x2OffsetOptional = nullptr;
    aclTensor* all2AllOutOptional = nullptr;
    char* str_group = const_cast<char*>(group);
    int64_t worldSize = -1;
    int64_t yDtype = GE_UNDEFINED;
    int64_t x1QuantMode = 0;
    int64_t x2QuantMode = 0;
    int64_t commQuantMode = 0;
    int64_t x1QuantDtype = GE_UNDEFINED;
    int64_t commQuantDtype = GE_UNDEFINED;
    int64_t groupSize = 0;
    const char* commMode = GetCommMode();
    char* str_commMode = const_cast<char*>(commMode);
    bool all2AllOutFlag = false;
    // xllm-ops routeB：窗口直写通信向 L0 传 "aiv" 计划（无 AICPU server
    // 任务配对）。
    if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_93 &&
        XllmWindowCommEnabled()) {
      str_commMode = const_cast<char*>("aiv");
    }
    OP_LOGD("AlltoallGateMatmulRmsnormGateAdd commmode is . %s", str_commMode);

    uint8_t commModeEnum = 0;
    aclnnStatus checkCommModeRet = CheckAndHandleCommMode(
        "alltoall_gate_matmul_rmsnorm_gate_add", group, commMode, commModeEnum);
    CHECK_RET(checkCommModeRet == ACLNN_SUCCESS, checkCommModeRet);

    // 输入 x1, x2, bias, x1_scale, x2_scale, comm_scale, x1_offset, x2_offset, gate, residual, norm_weight, gate_table,
    // next_weight, scale, shift, ids；属性 0..16；输出 y, all2all_out, h, ffn_in
    aclnnStatus ret = aclnnInnerAlltoallGateMatmulRmsnormGateAddGetWorkspaceSize(
        x1, x2, biasOptional, x1ScaleOptional, x2ScaleOptional, commScaleOptional, x1OffsetOptional, x2OffsetOptional,
        gate, residual, normWeight, gateTable, nextWeight, scale, shift, ids,
        str_group, worldSize, alltoAllAxesOptional, yDtype, x1QuantMode, x2QuantMode, commQuantMode, x1QuantDtype,
        commQuantDtype, false, transposeX2, groupSize, str_commMode, all2AllOutFlag, headsPerRank, headDim, epsilon,
        y, all2AllOutOptional, h, ffnIn, workspaceSize, executor);
    OP_LOGD("AlltoallGateMatmulRmsnormGateAdd, aclnnInnerGetWorkspaceSize ret %d.", ret);

    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER,
                "This is an error in launch aicore, aclnnAlltoallGateMatmulRmsnormGateAddGetWorkspaceSize interface call failed.");
    }

    if (ret == ACLNN_SUCCESS && executor != nullptr && *executor != nullptr) {
        void* args = reinterpret_cast<void*>(static_cast<uint8_t>(commModeEnum));
        NnopbaseSetUserHandle(*executor, args);
    }

    return ret;
}

namespace {

// xllm-ops 扩展：通信 gate 在 aclnn 层的可校验项（与形状有关的约束由 tiling 再查一遍）。
static bool CheckGateParams(const aclTensor* x1, const aclTensor* gate, int64_t headsPerRank, int64_t headDim)
{
    const char* opName = "aclnnAlltoallGateMatmulRmsnormGateAdd";
    if (headsPerRank <= 0 || headDim <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s: heads_per_rank and head_dim must be positive.", opName);
        return false;
    }
    const int64_t k1 = x1->GetViewShape().GetDim(1);
    if (headsPerRank * headDim != k1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "%s: heads_per_rank * head_dim (%ld * %ld) must equal to the second dim of x1 (%ld).", opName,
                headsPerRank, headDim, k1);
        return false;
    }
    if (gate->GetDataType() != x1->GetDataType()) {
        OP_LOGE_WITH_INVALID_INPUT_DTYPE(opName, "gate", op::ToString(gate->GetDataType()).GetString(), "same as x1");
        return false;
    }
    if (IsPrivateFormat(gate->GetStorageFormat())) {
        OP_LOGE_WITH_INVALID_INPUT_FORMAT(opName, "gate", op::ToString(gate->GetStorageFormat()).GetString(), "ND");
        return false;
    }
    const int64_t dimNum = static_cast<int64_t>(gate->GetViewShape().GetDimNum());
    if (dimNum != 2) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s: the dim num of gate must be 2, but got %ld.", opName, dimNum);
        return false;
    }
    const int64_t gateCols = gate->GetViewShape().GetDim(1);
    if (gateCols <= 0 || gateCols % headsPerRank != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "%s: the second dim of gate (%ld) must be a positive multiple of heads_per_rank (%ld).", opName,
                gateCols, headsPerRank);
        return false;
    }
    return true;
}

// 归一化收尾的张量：dtype 与 x1 相同（ids 为 int64）、ND、非私有格式，形状之间相互一致。
static bool CheckNormParams(const aclTensor* x1, const aclTensor* y, const aclTensor* residual,
                            const aclTensor* normWeight, const aclTensor* gateTable, const aclTensor* nextWeight,
                            const aclTensor* scale, const aclTensor* shift, const aclTensor* ids, const aclTensor* h,
                            const aclTensor* ffnIn, float epsilon)
{
    const char* opName = "aclnnAlltoallGateMatmulRmsnormGateAdd";
    const aclTensor* sameDtype[] = {y, residual, normWeight, gateTable, nextWeight, scale, shift, h, ffnIn};
    const char* names[] = {"y", "residual", "norm_weight", "gate_table", "next_weight", "scale", "shift", "h", "ffn_in"};
    const size_t sameCount = sizeof(sameDtype) / sizeof(sameDtype[0]);
    for (size_t i = 0; i < sameCount; ++i) {
        if (sameDtype[i]->GetDataType() != x1->GetDataType()) {
            OP_LOGE_WITH_INVALID_INPUT_DTYPE(opName, names[i], op::ToString(sameDtype[i]->GetDataType()).GetString(),
                                             "same as x1");
            return false;
        }
        if (IsPrivateFormat(sameDtype[i]->GetStorageFormat())) {
            OP_LOGE_WITH_INVALID_INPUT_FORMAT(opName, names[i],
                                              op::ToString(sameDtype[i]->GetStorageFormat()).GetString(), "ND");
            return false;
        }
    }
    if (ids->GetDataType() != op::DataType::DT_INT64) {
        OP_LOGE_WITH_INVALID_INPUT_DTYPE(opName, "ids", op::ToString(ids->GetDataType()).GetString(), "int64");
        return false;
    }
    if (!(epsilon >= 0.0f)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s: epsilon must be non-negative, but got %f.", opName, epsilon);
        return false;
    }
    const int64_t rows = y->GetViewShape().GetDim(0);
    const int64_t n = y->GetViewShape().GetDim(1);
    if (rows <= 0 || n <= 0 || n > 8192 || n % 64 != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "%s: y must be [rows, N] with 0 < N <= 8192 and N a multiple of 64, but got [%ld, %ld].", opName, rows,
                n);
        return false;
    }
    if (residual->GetViewShape().GetDimNum() != 2 || residual->GetViewShape().GetDim(0) != rows ||
        residual->GetViewShape().GetDim(1) != n) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s: residual must have the same shape as y.", opName);
        return false;
    }
    if (h->GetViewShape().GetDimNum() != 2 || h->GetViewShape().GetDim(0) != rows ||
        h->GetViewShape().GetDim(1) != n || ffnIn->GetViewShape().GetDimNum() != 2 ||
        ffnIn->GetViewShape().GetDim(0) != rows || ffnIn->GetViewShape().GetDim(1) != n) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s: h and ffn_in must have the same shape as y.", opName);
        return false;
    }
    if (normWeight->GetViewShape().GetDimNum() != 1 || normWeight->GetViewShape().GetDim(0) != n ||
        nextWeight->GetViewShape().GetDimNum() != 1 || nextWeight->GetViewShape().GetDim(0) != n) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s: norm_weight and next_weight must be [N].", opName);
        return false;
    }
    const aclTensor* tables[] = {gateTable, scale, shift};
    const char* tableNames[] = {"gate_table", "scale", "shift"};
    const size_t tableCount = sizeof(tables) / sizeof(tables[0]);
    for (size_t i = 0; i < tableCount; ++i) {
        if (tables[i]->GetViewShape().GetDimNum() != 2 || tables[i]->GetViewShape().GetDim(1) != n ||
            tables[i]->GetViewShape().GetDim(0) <= 0) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s: %s must be [S, N] with S > 0.", opName, tableNames[i]);
            return false;
        }
    }
    if (ids->GetViewShape().GetDimNum() != 1 || ids->GetViewShape().GetDim(0) != rows) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s: ids must be [rows].", opName);
        return false;
    }
    return true;
}
} // namespace

// xllm-ops 扩展的两段式接口（唯一入口）：
//   y      = (alltoall(x1) 转置后逐列乘 gate) @ x2
//   h      = residual + rmsnorm(y) * gate_table[ids]
//   ffn_in = rmsnorm(h) * (1 + scale[ids]) + shift[ids]
// 仅 Ascend910_93；不支持 bias 与量化；comm_mode 为 ai_cpu（XLLM_A2AMM_WINCOMM=1 时内核改走窗口直写）。
extern "C" aclnnStatus aclnnAlltoallGateMatmulRmsnormGateAddGetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gate, const aclTensor* residual,
    const aclTensor* normWeight, const aclTensor* gateTable, const aclTensor* nextWeight, const aclTensor* scale,
    const aclTensor* shift, const aclTensor* ids, const aclIntArray* alltoAllAxesOptional, const char* group,
    bool transposeX2, int64_t headsPerRank, int64_t headDim, float epsilon, const aclTensor* y, const aclTensor* h,
    const aclTensor* ffnIn, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_LOGD("aclnnAlltoallGateMatmulRmsnormGateAddGetWorkspaceSize start");
    // 1. 本算子特有的张量先校验，给出明确的报错
    CHECK_RET(CheckGateParams(x1, gate, headsPerRank, headDim), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckNormParams(x1, y, residual, normWeight, gateTable, nextWeight, scale, shift, ids, h, ffnIn, epsilon),
              ACLNN_ERR_PARAM_INVALID);
    // 2. x1 / x2 / y 沿用 AlltoallGateMatmul 的全部规则
    aclnnStatus checkX2Ret = CheckX2Valid("alltoall_gate_matmul_rmsnorm_gate_add", x2);
    CHECK_RET(checkX2Ret == ACLNN_SUCCESS, checkX2Ret);
    // Both architectures require a contiguous weight.
    OP_API_CHECK(!MC2Aclnn::IsTensorContiguous(x2), {
      OP_LOGE(ACLNN_ERR_PARAM_INVALID,
              "The x2 must be contiguous, but it is non-contiguous.");
      return ACLNN_ERR_PARAM_INVALID;
    });
    aclnnStatus retParam = CheckAndHandleParams(x1,
                                                x2,
                                                nullptr,
                                                alltoAllAxesOptional,
                                                group,
                                                GetCommMode(),
                                                false,
                                                transposeX2,
                                                y,
                                                nullptr);
    CHECK_RET(retParam == ACLNN_SUCCESS, retParam);

    return InnerAlltoallGateMatmulRmsnormGateAddGetWorkspaceSize(
        x1, x2, gate, residual, normWeight, gateTable, nextWeight, scale, shift, ids, alltoAllAxesOptional, group,
        transposeX2, headsPerRank, headDim, epsilon, y, h, ffnIn, workspaceSize, executor);
}

extern "C" aclnnStatus aclnnAlltoallGateMatmulRmsnormGateAdd(void* workspace, uint64_t workspaceSize,
                                                             aclOpExecutor* executor, aclrtStream stream)
{
    if (NnopbaseSetHcclServerType) {
        if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_93) {
            // xllm-ops routeB：窗口直写通信不启动 AICPU MC2 server 任务，改注册 MTE server 类型
            // （kernel 经 GetHcclContext 取窗口，dispatch_ffn_combine 同款语义）；否则保持 AICPU。
            NnopbaseSetHcclServerType(executor, XllmWindowCommEnabled()
                ? NnopbaseHcclServerType::NNOPBASE_HCCL_SERVER_TYPE_MTE
                : NnopbaseHcclServerType::NNOPBASE_HCCL_SERVER_TYPE_AICPU);
        } else if (GetCurrentPlatformInfo().GetCurNpuArch() ==
                   NpuArch::DAV_3510) {
          const auto mode =
              reinterpret_cast<uintptr_t>(NnopbaseGetUserHandle(executor));
          NnopbaseSetHcclServerType(
              executor,
              mode == Mc2Comm::COMM_MODE_CCU
                  ? NnopbaseHcclServerType::NNOPBASE_HCCL_SERVER_TYPE_CCU
                  : NnopbaseHcclServerType::NNOPBASE_HCCL_SERVER_TYPE_AICPU);
        } else {
          OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                  "aclnnAlltoallGateMatmulRmsnormGateAdd requires A3 or A5.");
          return ACLNN_ERR_PARAM_INVALID;
        }
    }
    aclnnStatus ret = aclnnInnerAlltoallGateMatmulRmsnormGateAdd(workspace, workspaceSize, executor, stream);
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER, "This is an error in launch aicore, aclnnInnerAlltoallGateMatmulRmsnormGateAdd interface call failed.");
        return ACLNN_ERR_INNER;
    }
    return ACLNN_SUCCESS;
}
