/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 通过一次 MIX 下发完成投影、跨卡分数收集、分样本选取、槽位交换与路由权重计算。

#include "mega_moe_ec_metadata.h"
#include "mega_moe_ec_owner.h"
#include "mega_moe_ec_positions.h"
#include "mega_moe_ec_project.h"
#include "mega_moe_ec_route_workspace.h"
#include "mega_moe_ec_select.h"

extern "C" __global__ __aicore__ void mega_moe_ec_route(GM_ADDR window,
                                                        GM_ADDR x,
                                                        GM_ADDR weight,
                                                        GM_ADDR offsets,
                                                        GM_ADDR columns,
                                                        GM_ADDR ids,
                                                        GM_ADDR slots,
                                                        GM_ADDR scales,
                                                        GM_ADDR workspace,
                                                        GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  GET_TILING_DATA(t, tiling);
  using namespace AscendC;
  constexpr uint32_t experts = ::mega_moe_ec::kExperts;
  const uint32_t rows = t.rows, ep = t.ep_size, workers = t.workers;
  const uint32_t tokens = t.valid_tokens, stride = t.slot_stride;
  const uint32_t local = experts / ep;
  const uint32_t padded = RouteAligned(tokens);
  GM_ADDR scores = GetUserWorkspace(workspace);
  GM_ADDR bank = scores + uint64_t(ep) * rows * experts * sizeof(bfloat16_t);
  GM_ADDR scratch = bank + uint64_t(local) * padded * 8;
  GM_ADDR peers = scratch + uint64_t(local) * padded * 8;
  GM_ADDR published = window + t.input_offset;

  SetSyncBaseAddr(t.sync);
  if (TILING_KEY_IS(0)) {
    ProjectRouterAndPublishTokens<false>(
        x, weight, window, published, workers, rows);
  } else if (TILING_KEY_IS(1)) {
    ProjectRouterAndPublishTokens<true>(
        x, weight, window, published, workers, rows);
  }
  SyncAll<false>();

  // All ranks finish reading scores before any rank reuses the window.
  uint32_t rank = 0;
  if constexpr (g_coreType == AscendC::AIV) {
    Catccos::Arch::ShmemComm comm{Catccos::Arch::ShmemComm::Params(window)};
    rank = comm.GetRankIdx();
    comm.CrossRankSync();
    gatherRouterMetadata<false>(window, scores, t.sync, workers, rows, ep);
    comm.CrossRankSync();
    SortRouteTiles(
        scores, offsets, bank, rank * local, local, tokens, padded, workers);
  }
  SyncAll<false>();
  // Include the cube cores at every level, even when a vector core is idle.
  for (uint32_t width = ::mega_moe_ec::kRouteTile; width < padded; width *= 4) {
    if constexpr (g_coreType == AscendC::AIV) {
      MergeRouteRuns(bank, scratch, local, padded, width, workers);
    }
    SyncAll<false>();
    GM_ADDR next = bank;
    bank = scratch;
    scratch = next;
  }

  if constexpr (g_coreType == AscendC::AIV) {
    SelectRouteIds(
        bank, columns, ids, local, padded, tokens, t.capacity, workers);
  }
  SyncAll<false>();
  if constexpr (g_coreType == AscendC::AIV) {
    BuildPositions(ids, window, ep, rows, stride, t.capacity, workers);
    Catccos::Arch::ShmemComm comm{Catccos::Arch::ShmemComm::Params(window)};
    comm.CrossRankSync();
    // Slots are exact int32 addresses. The transport copies two BF16 words
    // per slot without converting them. No FP32 address round-trip is needed.
    gatherRouterMetadata<true>(window, peers, t.sync, workers, stride, ep);
    comm.CrossRankSync();
    const uint32_t begin = rank * rows;
    const uint32_t valid =
        begin >= tokens ? 0 : (tokens - begin < rows ? tokens - begin : rows);
    FinishOwners(scores + uint64_t(begin) * experts * sizeof(bfloat16_t),
                 peers,
                 slots,
                 scales,
                 rows,
                 stride,
                 valid,
                 workers);
  }
}
