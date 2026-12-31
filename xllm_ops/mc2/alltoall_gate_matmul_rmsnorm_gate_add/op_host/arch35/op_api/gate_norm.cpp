// Copyright (c) 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0

#include "../../op_api/aclnn_alltoall_gate_matmul_rmsnorm_gate_add.h"

#include <cstdlib>
#include <cstring>
#include "../group_size.h"

#include "aclnnInner_alltoall_gate_matmul_rmsnorm_gate_add.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/format_utils.h"

extern "C" void NnopbaseSetHcclServerType(void* executor, int type);

namespace {
constexpr int kServerAiCpu = 0;
constexpr int kServerCcu = 2;
}  // namespace

extern "C" aclnnStatus aclnnAlltoallGateMatmulRmsnormGateAddGetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gate,
    const aclTensor* residual, const aclTensor* normWeight,
    const aclTensor* gateTable, const aclTensor* nextWeight,
    const aclTensor* scale, const aclTensor* shift, const aclTensor* ids,
    const aclIntArray* axes, const char* group, bool transposeX2,
    int64_t headsPerRank, int64_t headDim, float epsilon, const aclTensor* y,
    const aclTensor* h, const aclTensor* ffnIn, uint64_t* workspaceSize,
    aclOpExecutor** executor) {
  if (!group || !workspaceSize || !executor || !ids) {
    return ACLNN_ERR_PARAM_NULLPTR;
  }
  for (const auto* tensor : {x1, x2, gate, residual, normWeight, gateTable,
                             nextWeight, scale, shift, y, h, ffnIn}) {
    if (!tensor) {
      return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (tensor->GetDataType() != op::DataType::DT_BF16 ||
        op::IsPrivateFormat(tensor->GetStorageFormat())) {
      return ACLNN_ERR_PARAM_INVALID;
    }
  }
  if (ids->GetDataType() != op::DataType::DT_INT64 ||
      x2->GetViewShape().GetDimNum() != 2 ||
      x2->GetViewStrides()[1] != 1 ||
      x2->GetViewStrides()[0] != x2->GetViewShape().GetDim(1) ||
      (axes && (axes->Size() != 2 || (*axes)[0] != -2 || (*axes)[1] != -1))) {
    return ACLNN_ERR_PARAM_INVALID;
  }
  const char* mode = std::getenv("XLLM_A2AMM_A5_COMM");
  if (!mode || !*mode) {
    mode = "ai_cpu";
  }
  const bool ccu = std::strcmp(mode, "ccu") == 0;
  uint32_t ranks = 0;
  if ((!ccu && std::strcmp(mode, "ai_cpu") != 0) ||
      !XLLM::GroupSize(group, ranks) || ranks < 2) {
    return ACLNN_ERR_PARAM_INVALID;
  }
  constexpr int64_t undefined = 28;  // ge::DT_UNDEFINED in the inner API
  auto status = aclnnInnerAlltoallGateMatmulRmsnormGateAddGetWorkspaceSize(
      x1, x2, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, gate,
      residual, normWeight, gateTable, nextWeight, scale, shift, ids,
      const_cast<char*>(group), ranks, axes, undefined, 0, 0, 0, undefined,
      undefined, false, transposeX2, 0, const_cast<char*>(mode), false,
      headsPerRank, headDim, epsilon, y, nullptr, h, ffnIn, workspaceSize,
      executor);
  if (status == ACLNN_SUCCESS && *executor) {
    NnopbaseSetHcclServerType(*executor, ccu ? kServerCcu : kServerAiCpu);
  }
  return status;
}

extern "C" aclnnStatus aclnnAlltoallGateMatmulRmsnormGateAdd(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
    aclrtStream stream) {
  return aclnnInnerAlltoallGateMatmulRmsnormGateAdd(workspace, workspaceSize,
                                                   executor, stream);
}
