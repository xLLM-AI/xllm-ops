/*!
 * \file alltoall_gate_matmul_rmsnorm_gate_add_base.h
 * \brief xllm-ops 扩展：AlltoallGateMatmulRmsnormGateAdd 的两段式 aclnn 接口（唯一入口）。
 */
#ifndef OP_API_INC_ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_BASE
#define OP_API_INC_ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_BASE

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

// y      = (alltoall(x1) 转置后逐列乘 gate) @ x2                       [rows, N]，rows = ceil(x1.M / world_size)
// h      = residual + rmsnorm(y) * gate_table[ids]                      与 y 同形状
// ffn_in = rmsnorm(h) * (1 + scale[ids]) + shift[ids]                   与 y 同形状
// gate 形状 [ceil(x1.M / world_size), world_size * headsPerRank]，dtype 与 x1 相同；每个系数沿 head_dim 连续重复，
// headsPerRank * headDim 必须等于 x1 的第二维。
// residual [rows, N]；norm_weight / next_weight [N]；gate_table / scale / shift [S, N]；ids [rows] int64。
// 仅 Ascend910_93 支持；不支持 bias 与量化；x2 必须连续。
__attribute__((visibility("default"))) aclnnStatus aclnnAlltoallGateMatmulRmsnormGateAddGetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gate, const aclTensor* residual,
    const aclTensor* normWeight, const aclTensor* gateTable, const aclTensor* nextWeight, const aclTensor* scale,
    const aclTensor* shift, const aclTensor* ids, const aclIntArray* alltoAllAxesOptional, const char* group,
    bool transposeX2, int64_t headsPerRank, int64_t headDim, float epsilon, const aclTensor* y, const aclTensor* h,
    const aclTensor* ffnIn, uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default"))) aclnnStatus aclnnAlltoallGateMatmulRmsnormGateAdd(void* workspace,
    uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_BASE
