/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "alltoall_gate_matmul_base.h"

#include "acl/acl.h"
#include "aclnnInner_alltoall_gate_matmul.h"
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
            OP_LOGE_WITH_INVALID_INPUT_DTYPE("aclnnAlltoallGateMatmulWithGate", "bias",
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
        OP_LOGE_WITH_INVALID_INPUT_FORMAT("aclnnAlltoallGateMatmulWithGate", "x1", op::ToString(x1->GetStorageFormat()).GetString(),
                                          "ND");
        return false;
    }
    if (IsPrivateFormat(x2->GetStorageFormat())) {
        OP_LOGE_WITH_INVALID_INPUT_FORMAT("aclnnAlltoallGateMatmulWithGate", "x2", op::ToString(x2->GetStorageFormat()).GetString(),
                                          "ND");
        return false;
    }
    if (biasOptional != nullptr) {
        if (IsPrivateFormat(biasOptional->GetStorageFormat())) {
            OP_LOGE_WITH_INVALID_INPUT_FORMAT("aclnnAlltoallGateMatmulWithGate", "bias",
                                              op::ToString(biasOptional->GetStorageFormat()).GetString(), "ND");
            return false;
        }
    }
    if (IsPrivateFormat(output->GetStorageFormat())) {
        OP_LOGE_WITH_INVALID_INPUT_FORMAT("aclnnAlltoallGateMatmulWithGate", "output",
                                          op::ToString(output->GetStorageFormat()).GetString(), "ND");
        return false;
    }
    if (alltoAllOutOptional != nullptr) {
        if (IsPrivateFormat(alltoAllOutOptional->GetStorageFormat())) {
            OP_LOGE_WITH_INVALID_INPUT_FORMAT("aclnnAlltoallGateMatmulWithGate", "alltoAllOut",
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
    CHECK_RET(CheckShapeAAMM("alltoall_gate_matmul", x1, x2, biasOptional, transposeX2, output, alltoAllOutOptional),
              ACLNN_ERR_PARAM_INVALID);
    // 4. 检查输入的数据类型是否在API支持的数据类型范围之内，需要根据api定义校验
    CHECK_RET(CheckAllDtypesValid(x1, x2, biasOptional, output, alltoAllOutOptional), ACLNN_ERR_PARAM_INVALID);
    // 5. 检查输入的数据格式是否为ND
    CHECK_RET(CheckFormat(x1, x2, biasOptional, output, alltoAllOutOptional), ACLNN_ERR_PARAM_INVALID);
    // 6. 兼容性处理非ND格式
    CHECK_RET(ReFormatNotND(x1, x2, biasOptional, output, alltoAllOutOptional), ACLNN_ERR_PARAM_INVALID);
    // 7. 检查alltoallAxes是否为空或者[-2,-1]
    CHECK_RET(CheckAlltoAllAxes("alltoall_gate_matmul", alltoAllAxesOptional, false), ACLNN_ERR_PARAM_INVALID);
    // 8. 检查transposeX1是否合法, 目前不能为true
    CHECK_RET(CheckTransposeX1("alltoall_gate_matmul", transposeX1), ACLNN_ERR_PARAM_INVALID);
    // 9. 检查group长度是否小于等于128
    CHECK_RET(CheckGroupLength("alltoall_gate_matmul", group), ACLNN_ERR_PARAM_INVALID);
    // 检查commMode非空指针
    if (commMode == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "commMode should not be nullptr.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    // 如果所有检查都通过，且reformat也通过，输出参数检查成功
    OP_LOGD("aclnnAlltoallGateMatmul checkParams success");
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

// xllm-ops routeB 开关：XLLM_A2AMM_WINCOMM=1 启用 HcclShmem 窗口直写通信（L0 传 "aiv" 计划 + MTE server
// 类型，kernel 自管窗口通信、无 AICPU server 任务）。XLLM_A2AMM_AIVPLAN=0 仅供调试：单独退回 AICPU server 类型。
bool XllmWindowCommEnabled()
{
    const char* winCommEnv = getenv("XLLM_A2AMM_WINCOMM");
    const char* aivPlanEnv = getenv("XLLM_A2AMM_AIVPLAN");
    const bool on = (winCommEnv != nullptr && winCommEnv[0] != '0' && winCommEnv[0] != '\0');
    const bool planOff = (aivPlanEnv != nullptr && aivPlanEnv[0] == '0');
    return on && !planOff;
}
} // namespace

extern "C" void __attribute__((weak)) NnopbaseSetHcclServerType(void* executor, NnopbaseHcclServerType sType);

extern "C" void NnopbaseSetUserHandle(void* executor, void* handle);

extern "C" void* NnopbaseGetUserHandle(void* executor);

// 非量化L2接口调用L0时需要设置较多默认值，通过InnerAlltoallGateMatmulGetWorkspaceSize完成默认值传参和调用L0层接口
// xllm-ops 扩展（gate 功能）：gateOptional / headsPerRank / headDim 由 aclnnAlltoallGateMatmulGetWorkspaceSize 传入，
// 原接口 aclnnAlltoallGateMatmulBaseGetWorkspaceSize 传 nullptr / 0 / 0，行为与修改前一致。
extern "C" aclnnStatus InnerAlltoallGateMatmulGetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* biasOptional, const aclIntArray* alltoAllAxesOptional,
    const char* group, bool transposeX1, bool transposeX2, const char* commMode, const aclTensor* output,
    const aclTensor* alltoAllOutOptional, uint64_t* workspaceSize, aclOpExecutor** executor,
    const aclTensor* gateOptional, int64_t headsPerRank, int64_t headDim)
{
    // ACL和GE的datatype枚举值对undefined定义不同，inner接口进入到算子内部，需要使用GE枚举值，因此此处使用的枚举值为28
    const int64_t GE_UNDEFINED = 28;
    // 根据算子原型定义默认值
    aclTensor* x1ScaleOptional = nullptr;
    aclTensor* x2ScaleOptional = nullptr;
    aclTensor* commScaleOptional = nullptr;
    aclTensor* x1OffsetOptional = nullptr;
    aclTensor* x2OffsetOptional = nullptr;
    const aclTensor* out = output;
    const aclTensor* all2AllOutOptional = alltoAllOutOptional;
    char* str_group = const_cast<char*>(group);
    int64_t worldSize = -1;
    int64_t yDtype = GE_UNDEFINED;
    int64_t x1QuantMode = 0;
    int64_t x2QuantMode = 0;
    int64_t commQuantMode = 0;
    int64_t x1QuantDtype = GE_UNDEFINED;
    int64_t commQuantDtype = GE_UNDEFINED;
    int64_t groupSize = 0;
    char* str_commMode = const_cast<char*>(commMode);
    // xllm-ops routeB：窗口直写通信向 L0 传 "aiv" 计划（910B 范式，无 AICPU server 任务配对）。
    // CheckAndHandleCommMode 校验的是原始 commMode 入参，不受此覆盖影响。
    if (XllmWindowCommEnabled()) {
        str_commMode = const_cast<char*>("aiv");
    }
    OP_LOGD("AlltoAllMatmul commmode is . %s", str_commMode);
    bool all2AllOutFlag = IsAll2AllOut("alltoall_gate_matmul", alltoAllOutOptional);

    uint8_t commModeEnum = 0;
    aclnnStatus checkCommModeRet = CheckAndHandleCommMode("alltoall_gate_matmul", group, commMode, commModeEnum);
    CHECK_RET(checkCommModeRet == ACLNN_SUCCESS, checkCommModeRet);

    // 入参顺序由 opbuild 按原型生成：全部输入（含可选）-> 全部属性 -> 全部输出 -> workspaceSize/executor。
    // gate 是原型的最后一个输入（index 8），heads_per_rank / head_dim 是最后两个属性（index 14 / 15）。
    aclnnStatus ret = aclnnInnerAlltoallGateMatmulGetWorkspaceSize(
        x1, x2, biasOptional, x1ScaleOptional, x2ScaleOptional, commScaleOptional, x1OffsetOptional, x2OffsetOptional,
        gateOptional, str_group, worldSize, alltoAllAxesOptional, yDtype, x1QuantMode, x2QuantMode, commQuantMode,
        x1QuantDtype, commQuantDtype, transposeX1, transposeX2, groupSize, str_commMode, all2AllOutFlag,
        headsPerRank, headDim, out, all2AllOutOptional, workspaceSize, executor);
    OP_LOGD("AlltoAllMatmul, aclnnInnerGetWorkspaceSize ret %d.", ret);

    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER,
                "This is an error in launch aicore, aclnnAlltoallGateMatmulBaseGetWorkspaceSize interface call failed.");
    }

    if (ret == ACLNN_SUCCESS && executor != nullptr && *executor != nullptr) {
        void* args = reinterpret_cast<void*>(static_cast<uint8_t>(commModeEnum));
        NnopbaseSetUserHandle(*executor, args);
    }

    return ret;
}

// 两段式接口
extern "C" aclnnStatus aclnnAlltoallGateMatmulBaseGetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* biasOptional, const aclIntArray* alltoAllAxesOptional,
    const char* group, const char* commMode, bool transposeX1, bool transposeX2, const aclTensor* output,
    const aclTensor* alltoAllOutOptional, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    // 处理非连续Tensor，目前只有支持转置的x2涉及该处理
    aclnnStatus checkX2Ret = CheckX2Valid("alltoall_gate_matmul", x2);
    CHECK_RET(checkX2Ret == ACLNN_SUCCESS, checkX2Ret); // 先检查x2是否合法，避免非法操作
    auto transX2 = x2;                                  // 复制一个x2
    if (GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510 ||
        GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_9201) { // 只有当非连续时，才会涉及到转连续等情况
        bool notContiguous =
            IsTransposeLastTwoDims(x2); // notContiguous标识x2是否是非连续的，通常在pytorch经过.t()会导致x2非连续
        if (notContiguous && transposeX2) { // 当非连续和转置同时生效时，判断为错误用法，直接报错
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x2 not contiguous, and set x2 transpose, it is error!");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (notContiguous) {
            transposeX2 = !transposeX2;
            // 把非连续x2转成连续
            transX2 = TransX2Tensor(x2);
            CHECK_RET(transX2 != nullptr, ACLNN_ERR_INNER_NULLPTR);
            OP_LOGD("X2 is a non-contiguous tensor. The original dim0 is %ld, and dim1 is %ld. "
                    "After processing, transX2 dim0 is %ld, and dim1 is %ld.",
                    x2->GetViewShape().GetDim(0), x2->GetViewShape().GetDim(1), transX2->GetViewShape().GetDim(0),
                    transX2->GetViewShape().GetDim(1));
        }
    } else {
        // 对于 A2 和 A3，非连续则报错
        OP_API_CHECK(!MC2Aclnn::IsTensorContiguous(x2), {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The x2 must be contiguous, but it is non-contiguous.");
            return ACLNN_ERR_PARAM_INVALID;
        });
    }
    aclnnStatus retParam = CheckAndHandleParams(x1, transX2, biasOptional, alltoAllAxesOptional, group, commMode,
                                                transposeX1, transposeX2, output, alltoAllOutOptional);
    CHECK_RET(retParam == ACLNN_SUCCESS, retParam);
    // 处理空tensor，目前非量化alltoallmatmul只支持x1第一维度bs为0，空tensor作异常处理
    if (x1->GetViewShape().GetDim(0) == 0 && (GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510 ||
                                              GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_9201)) {
        return DealWithEmptyTensor(workspaceSize, executor);
    }

    aclnnStatus ret = InnerAlltoallGateMatmulGetWorkspaceSize(x1, transX2, biasOptional, alltoAllAxesOptional, group,
                                                          transposeX1, transposeX2, commMode, output,
                                                          alltoAllOutOptional, workspaceSize, executor, nullptr, 0, 0);
    return ret;
}

namespace {
// xllm-ops 扩展（gate 功能）：gate 在 aclnn 层的可校验项。world_size 此处未知（-1，由 tiling 从通信域获取），
// 所以列数只校验能被 headsPerRank 整除，完整的形状校验在 tiling 的 CheckGateInfo 中完成。
static bool CheckGateParams(const aclTensor* x1, const aclTensor* gateOptional, int64_t headsPerRank, int64_t headDim)
{
    const char* opName = "aclnnAlltoallGateMatmulWithGate";
    if (gateOptional == nullptr) {
        if (headsPerRank != 0 || headDim != 0) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s: heads_per_rank and head_dim must be 0 when gate is not provided.",
                    opName);
            return false;
        }
        return true;
    }
    if (headsPerRank <= 0 || headDim <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s: heads_per_rank and head_dim must be positive when gate is provided.",
                opName);
        return false;
    }
    const int64_t k1 = x1->GetViewShape().GetDim(1);
    if (headsPerRank * headDim != k1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "%s: heads_per_rank * head_dim (%ld * %ld) must equal to the second dim of x1 (%ld).", opName,
                headsPerRank, headDim, k1);
        return false;
    }
    if (gateOptional->GetDataType() != x1->GetDataType()) {
        OP_LOGE_WITH_INVALID_INPUT_DTYPE(opName, "gate", op::ToString(gateOptional->GetDataType()).GetString(),
                                         "same as x1");
        return false;
    }
    if (IsPrivateFormat(gateOptional->GetStorageFormat())) {
        OP_LOGE_WITH_INVALID_INPUT_FORMAT(opName, "gate", op::ToString(gateOptional->GetStorageFormat()).GetString(),
                                          "ND");
        return false;
    }
    const int64_t dimNum = static_cast<int64_t>(gateOptional->GetViewShape().GetDimNum());
    if (dimNum != 2) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s: the dim num of gate must be 2, but got %ld.", opName, dimNum);
        return false;
    }
    const int64_t gateCols = gateOptional->GetViewShape().GetDim(1);
    if (gateCols <= 0 || gateCols % headsPerRank != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "%s: the second dim of gate (%ld) must be a positive multiple of heads_per_rank (%ld).", opName,
                gateCols, headsPerRank);
        return false;
    }
    return true;
}
} // namespace

// xllm-ops 扩展（gate 功能）的两段式接口。gateOptional 为空时等价于 aclnnAlltoallGateMatmul。
// 通信模式固定为 ai_cpu：gate 只在 A3（Ascend910_93）的转置阶段实现，A3 的 MC2 通信走 Hccl<AICPU>。
extern "C" aclnnStatus aclnnAlltoallGateMatmulWithGateGetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* biasOptional, const aclTensor* gateOptional,
    const aclIntArray* alltoAllAxesOptional, const char* group, bool transposeX2, int64_t headsPerRank,
    int64_t headDim, const aclTensor* output, const aclTensor* alltoAllOutOptional, uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    OP_LOGD("aclnnAlltoallGateMatmulWithGateGetWorkspaceSize start");
    // gate 自身的校验放在最前面，给出带 gate 字样的明确报错
    CHECK_RET(CheckGateParams(x1, gateOptional, headsPerRank, headDim), ACLNN_ERR_PARAM_INVALID);
    // gate 为空时与原接口完全一致；不为空时先按原接口的全部规则校验一遍 x1/x2/bias/输出
    if (gateOptional == nullptr) {
        return aclnnAlltoallGateMatmulBaseGetWorkspaceSize(x1, x2, biasOptional, alltoAllAxesOptional, group, "ai_cpu",
                                                       false, transposeX2, output, alltoAllOutOptional, workspaceSize,
                                                       executor);
    }

    aclnnStatus checkX2Ret = CheckX2Valid("alltoall_gate_matmul", x2);
    CHECK_RET(checkX2Ret == ACLNN_SUCCESS, checkX2Ret);
    // gate 只支持 A3，A3 上 x2 必须连续
    OP_API_CHECK(!MC2Aclnn::IsTensorContiguous(x2), {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The x2 must be contiguous, but it is non-contiguous.");
        return ACLNN_ERR_PARAM_INVALID;
    });
    aclnnStatus retParam = CheckAndHandleParams(x1, x2, biasOptional, alltoAllAxesOptional, group, "ai_cpu", false,
                                                transposeX2, output, alltoAllOutOptional);
    CHECK_RET(retParam == ACLNN_SUCCESS, retParam);

    aclnnStatus ret = InnerAlltoallGateMatmulGetWorkspaceSize(
        x1, x2, biasOptional, alltoAllAxesOptional, group, false, transposeX2, "ai_cpu", output, alltoAllOutOptional,
        workspaceSize, executor, gateOptional, headsPerRank, headDim);
    return ret;
}

extern "C" aclnnStatus aclnnAlltoallGateMatmulWithGate(void* workspace, uint64_t workspaceSize,
                                                      aclOpExecutor* executor, aclrtStream stream)
{
    OP_LOGD("aclnnAlltoallGateMatmulWithGate start");
    // executor 的结构与 aclnnAlltoallGateMatmul 相同（同一个 inner 算子），HCCL server 类型的设置逻辑也相同
    return aclnnAlltoallGateMatmulBase(workspace, workspaceSize, executor, stream);
}

extern "C" aclnnStatus aclnnAlltoallGateMatmulBase(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                               aclrtStream stream)
{
    if (NnopbaseSetHcclServerType) {
        if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910B) {
            NnopbaseSetHcclServerType(executor, NnopbaseHcclServerType::NNOPBASE_HCCL_SERVER_TYPE_MTE);
        } else if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_93) {
            // xllm-ops routeB：窗口直写通信不启动 AICPU MC2 server 任务，改注册 MTE server 类型
            // （kernel 经 GetHcclContext 取窗口，dispatch_ffn_combine 同款语义）；否则保持 AICPU。
            NnopbaseSetHcclServerType(executor, XllmWindowCommEnabled()
                ? NnopbaseHcclServerType::NNOPBASE_HCCL_SERVER_TYPE_MTE
                : NnopbaseHcclServerType::NNOPBASE_HCCL_SERVER_TYPE_AICPU);
        } else if ((GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510) ||
                   (GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_9201)) {
            CHECK_RET(executor != nullptr, ACLNN_ERR_PARAM_NULLPTR);
            void* arg = NnopbaseGetUserHandle(executor);
            uintptr_t handleVal = reinterpret_cast<uintptr_t>(arg);
            uint8_t commMode = static_cast<uint8_t>(handleVal);
            if (commMode == Mc2Comm::COMM_MODE_CCU) {
                OP_LOGD("aclnnAlltoallGateMatmul: ENV_MC2_COMM_MODE_AICPU not set, use CCU mode");
                NnopbaseSetHcclServerType(executor, NnopbaseHcclServerType::NNOPBASE_HCCL_SERVER_TYPE_CCU);
            } else {
                OP_LOGD("aclnnAlltoallGateMatmul: ENV_MC2_COMM_MODE_AICPU set, use AICPU mode");
                NnopbaseSetHcclServerType(executor, NnopbaseHcclServerType::NNOPBASE_HCCL_SERVER_TYPE_AICPU);
            }
        }
    }
    aclnnStatus ret = aclnnInnerAlltoallGateMatmul(workspace, workspaceSize, executor, stream);
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER, "This is an error in launch aicore, aclnnInnerAlltoallGateMatmul interface call failed.");
        return ACLNN_ERR_INNER;
    }
    return ACLNN_SUCCESS;
}
