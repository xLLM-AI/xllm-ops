/*!
 * \file aclnn_alltoall_gate_matmul_rmsnorm_gate_add.h
 * \brief xllm-ops 扩展：AlltoallGateMatmulRmsnormGateAdd 的对外 aclnn 声明（实现在 alltoall_gate_matmul_rmsnorm_gate_add_base.cpp）。
 */
#ifndef OP_API_INC_ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_
#define OP_API_INC_ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * 算子功能：all2all + gate + matmul，再接后注意力 RMSNorm（h）与第二个 RMSNorm 的调制（ffn_in）
 * @brief 第一段接口，根据具体的计算流程，计算workspace大小。
 * @param [in] x1: 左矩阵输入张量，[M, headsPerRank * headDim]。
 * @param [in] x2: 右矩阵输入张量，[K, N]（transposeX2 为 true 时为 [N, K]）。
 * @param [in] gate: 通信 gate，[ceil(M / world_size), world_size * headsPerRank]。
 * @param [in] residual: 残差支路，[rows, N]。
 * @param [in] normWeight: 第一个 RMSNorm 的权重，[N]。
 * @param [in] gateTable: 按 ids 索引的 gate，[S, N]。
 * @param [in] nextWeight: 第二个 RMSNorm 的权重，[N]。
 * @param [in] scale: 第二个 RMSNorm 之后的缩放，[S, N]。
 * @param [in] shift: 第二个 RMSNorm 之后的平移，[S, N]。
 * @param [in] ids: 每一行在 gateTable / scale / shift 里取的行号，[rows] int64。
 * @param [in] alltoAllAxesOptional: all2all 做数据交换的方向，可为空或 [-2, -1]。
 * @param [in] group: 通信域标识。
 * @param [in] transposeX2: 是否对 x2 转置。
 * @param [in] headsPerRank: 本 rank 负责的 head 数。
 * @param [in] headDim: 每个 head 的维度。
 * @param [in] epsilon: RMSNorm 的 epsilon。
 * @param [out] y: 矩阵乘结果，[rows, N]。
 * @param [out] h: residual + rmsnorm(y) * gateTable[ids]，[rows, N]。
 * @param [out] ffnIn: rmsnorm(h) * (1 + scale[ids]) + shift[ids]，[rows, N]。
 * @param [out] workspaceSize: 用于存储计算所需的workspace大小。
 * @param [out] executor: 执行器指针，用于后续的计算执行。
 *
 * @return aclnnStatus: 执行状态，返回0表示成功，其他值表示错误。
 */
__attribute__((visibility("default"))) aclnnStatus aclnnAlltoallGateMatmulRmsnormGateAddGetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gate, const aclTensor* residual,
    const aclTensor* normWeight, const aclTensor* gateTable, const aclTensor* nextWeight, const aclTensor* scale,
    const aclTensor* shift, const aclTensor* ids, const aclIntArray* alltoAllAxesOptional, const char* group,
    bool transposeX2, int64_t headsPerRank, int64_t headDim, float epsilon, const aclTensor* y, const aclTensor* h,
    const aclTensor* ffnIn, uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief 第二段接口，用于执行计算。
 * @param [in] workspace: 在Device侧申请的workspace内存地址。
 * @param [in] workspaceSize: 在Device侧申请的workspace大小，由第一段接口获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: 指定执行任务的Stream。
 * @return aclnnStatus: 返回状态码
 */
__attribute__((visibility("default"))) aclnnStatus aclnnAlltoallGateMatmulRmsnormGateAdd(void* workspace,
    uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_ALLTOALL_GATE_MATMUL_RMSNORM_GATE_ADD_
