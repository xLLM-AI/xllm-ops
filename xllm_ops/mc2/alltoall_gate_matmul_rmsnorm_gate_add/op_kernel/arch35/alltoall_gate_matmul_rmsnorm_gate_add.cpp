// Copyright (c) 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0

#include "alltoall_gate_matmul_rmsnorm_gate_add_tiling_key.h"
#include "graded_pipeline.h"

using namespace AscendC;

template <bool X2TRANSPOSE, bool USE_CCU>
__global__ __aicore__ void alltoall_gate_matmul_rmsnorm_gate_add(
    GM_ADDR x1,
    GM_ADDR x2,
    GM_ADDR bias,
    GM_ADDR x1_scale,
    GM_ADDR x2_scale,
    GM_ADDR comm_scale,
    GM_ADDR x1_offset,
    GM_ADDR x2_offset,
    GM_ADDR gate,
    GM_ADDR residual,
    GM_ADDR norm_weight,
    GM_ADDR gate_table,
    GM_ADDR next_weight,
    GM_ADDR scale,
    GM_ADDR shift,
    GM_ADDR ids,
    GM_ADDR y,
    GM_ADDR all2all_out,
    GM_ADDR h,
    GM_ADDR ffn_in,
    GM_ADDR workspaceGM,
    GM_ADDR tilingGM) {
  REGISTER_TILING_DEFAULT(AlltoallGateMatmulRmsnormGateAddTilingDataA5);
  GET_TILING_DATA_WITH_STRUCT(
      AlltoallGateMatmulRmsnormGateAddTilingDataA5, data, tilingGM);
  if ASCEND_IS_AIC {
    XLLM::Project<X2TRANSPOSE>(data, workspaceGM + data.commBytes, x2, y);
  }
  if ASCEND_IS_AIV {
    TPipe pipe;
    MC2KernelTemplate::Mc2RmsnormGateAddEpilogue<DTYPE_X1> norm(&pipe);
    auto* ep = norm.GetContextPtr();
    ep->yAddr = y;
    ep->residualAddr = residual;
    ep->normWeightAddr = norm_weight;
    ep->gateTableAddr = gate_table;
    ep->nextWeightAddr = next_weight;
    ep->scaleAddr = scale;
    ep->shiftAddr = shift;
    ep->idsAddr = ids;
    ep->hAddr = h;
    ep->ffnInAddr = ffn_in;
    ep->rows = data.rows;
    ep->n = data.width;
    ep->tableRows = data.tableRows;
    ep->epsilon = data.epsilon;
    constexpr auto server = USE_CCU ? HcclServerType::HCCL_SERVER_TYPE_CCU
                                    : HcclServerType::HCCL_SERVER_TYPE_AICPU;
    XLLM::RunPipeline<server>(data, pipe, x1, gate, workspaceGM, norm);
  }
}
