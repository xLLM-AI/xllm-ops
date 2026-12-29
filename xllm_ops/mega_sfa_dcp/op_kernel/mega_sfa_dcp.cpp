/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#include "kernel_operator.h"
#include "mega_sfa_dcp_pto_kernel.h"
#include "mega_sfa_dcp_tiling_data.h"

static_assert(mega_sfa_dcp_tiling::kTotalWorkspaceBytes ==
                  mega_sfa_dcp_pto::kTotalWorkspaceBytes,
              "Host tiling workspace size must match PTO device kernel");

namespace mega_sfa_dcp_opp {
namespace {

// Matches DcpKfcContext (packed in int32[4] `context` tensor) and CANN 9.0/9.1
// Ascend 910_93 V2 HCCL OpResParam layout (same navigation as
// xllm_ops/mc2/common/op_kernel/window_communicator.h).
struct DcpKfcContext {
  uint32_t rank_id;
  uint32_t rank_size_per_server;
  uint64_t kfc_context_addr;
};

struct KfcRankRelationV2 {
  uint32_t remote_usr_rank_id;
  uint32_t remote_world_rank;
  uint64_t windows_in;
  uint64_t windows_out;
  uint64_t windows_exp;
};

struct KfcRemoteResPtrV2 {
  uint64_t next_host_ptr;
  uint64_t next_device_ptr;
};

struct KfcOpResParamV2 {
  uint64_t workspace;
  uint64_t workspace_size;
  uint32_t rank_id;
  uint32_t rank_num;
  uint64_t win_size;
  uint64_t local_windows_in;
  uint64_t local_windows_out;
  char hcom_id[128];
  uint64_t win_exp_size;
  uint64_t local_windows_exp;
  uint32_t r_win_start;
};

AICORE inline uint64_t AlignUp512(uint64_t v) { return (v + 511ULL) & ~511ULL; }

AICORE inline bool BuildParamsFromKfc(
    GM_ADDR context_gm,
    const MegaSfaDcpTilingData& td,
    mega_sfa_dcp_pto::MegaDcpParams& params) {
  const auto* kfc_ctx =
      reinterpret_cast<__gm__ const DcpKfcContext*>(context_gm);
  const uint64_t op_res_addr = kfc_ctx->kfc_context_addr;
  if (op_res_addr == 0ULL) {
    return false;
  }
  const auto* win_ctx =
      reinterpret_cast<__gm__ const KfcOpResParamV2*>(op_res_addr);
  const uint64_t win_size = win_ctx->win_size;
  if (win_ctx->rank_id != td.dcp_rank || win_ctx->rank_num != td.dcp_size ||
      win_size <= mega_sfa_dcp_pto::kKfcTailBytes) {
    return false;
  }

  const auto* remote_res = reinterpret_cast<__gm__ const KfcRemoteResPtrV2*>(
      op_res_addr + static_cast<uint64_t>(win_ctx->r_win_start));
  for (uint32_t r = 0u; r < mega_sfa_dcp_pto::kMaxDcpSize; ++r) {
    params.peer_win[r] = 0ULL;
  }
  for (uint32_t r = 0u; r < td.dcp_size; ++r) {
    if (r == td.dcp_rank) {
      params.peer_win[r] = win_ctx->local_windows_in;
    } else {
      const uint64_t rel_addr = remote_res[r].next_device_ptr;
      if (rel_addr == 0ULL) {
        return false;
      }
      const auto* rel =
          reinterpret_cast<__gm__ const KfcRankRelationV2*>(rel_addr);
      params.peer_win[r] = rel->windows_in;
    }
    if (params.peer_win[r] == 0ULL) {
      return false;
    }
  }

  const uint64_t usable_bytes = win_size - mega_sfa_dcp_pto::kKfcTailBytes;
  const uint64_t half_win = (usable_bytes / 2ULL) & ~511ULL;
  const uint32_t h_total = td.dcp_size * td.h_local;
  const uint32_t lse_stride = (td.h_local + 7u) & ~7u;
  const uint64_t o_bytes = AlignUp512(
      static_cast<uint64_t>(td.dcp_size) * td.rows * td.h_local *
      mega_sfa_dcp_pto::kDimNope * 2ULL);
  const uint64_t lse_bytes = AlignUp512(
      static_cast<uint64_t>(td.dcp_size) * td.rows * lse_stride * 4ULL);
  const uint64_t q_bytes = AlignUp512(
      static_cast<uint64_t>(td.rows) * h_total * mega_sfa_dcp_pto::kDimTotal *
      2ULL);
  if (o_bytes + lse_bytes + q_bytes > half_win) {
    return false;
  }

  params.win_size = win_size;
  params.half_win = half_win;
  params.usable_bytes = usable_bytes;
  params.o_region_bytes = o_bytes;
  params.lse_region_bytes = lse_bytes;
  params.rows = td.rows;
  params.blocks_per_row = td.blocks_per_row;
  params.dcp_size = td.dcp_size;
  params.dcp_shift = (td.dcp_size == 2u) ? 1u
                     : (td.dcp_size == 4u) ? 2u
                     : (td.dcp_size == 8u) ? 3u
                                           : 4u;
  params.dcp_rank = td.dcp_rank;
  params.h_local = td.h_local;
  params.h_total = h_total;
  params.lse_stride = lse_stride;
  params.splits = td.splits;
  params.scale = td.scale;
  return true;
}

}  // namespace
}  // namespace mega_sfa_dcp_opp

extern "C" __global__ __aicore__ void mega_sfa_dcp(GM_ADDR context,
                                                   GM_ADDR ql_nope,
                                                   GM_ADDR q_pe,
                                                   GM_ADDR topk_indices,
                                                   GM_ADDR kv,
                                                   GM_ADDR key_rope,
                                                   GM_ADDR block_table,
                                                   GM_ADDR actual_seq_q,
                                                   GM_ADDR actual_seq_kv,
                                                   GM_ADDR merged,
                                                   GM_ADDR workspace,
                                                   GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  REGISTER_TILING_DEFAULT(MegaSfaDcpTilingData);
  GET_TILING_DATA_WITH_STRUCT(MegaSfaDcpTilingData, td, tiling);
  (void)actual_seq_q;

  mega_sfa_dcp_pto::MegaDcpParams params{};
  if (!mega_sfa_dcp_opp::BuildParamsFromKfc(context, td, params)) {
    return;
  }

  GM_ADDR user_ws = AscendC::GetUserWorkspace(workspace);
  mega_sfa_dcp_pto::run_mega_sfa_dcp_device(
      reinterpret_cast<__gm__ bfloat16_t*>(ql_nope),
      reinterpret_cast<__gm__ bfloat16_t*>(q_pe),
      reinterpret_cast<__gm__ int32_t*>(topk_indices),
      reinterpret_cast<__gm__ bfloat16_t*>(kv),
      reinterpret_cast<__gm__ bfloat16_t*>(key_rope),
      reinterpret_cast<__gm__ int32_t*>(block_table),
      reinterpret_cast<__gm__ int32_t*>(actual_seq_kv),
      reinterpret_cast<__gm__ bfloat16_t*>(merged),
      reinterpret_cast<__gm__ uint8_t*>(user_ws),
      params);
}

// CANN's generated wrapper for MIX_AIC_1_2 kernels invokes
// matmul::clearWorkspace after including this source. Keep this include after
// PTO code so CANN's DYNAMIC enum does not collide with pto::DYNAMIC.
#include "lib/matmul_intf.h"
