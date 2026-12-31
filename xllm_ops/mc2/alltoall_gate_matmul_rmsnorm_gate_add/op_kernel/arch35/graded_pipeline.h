// Copyright (c) 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../mc2_rmsnorm_gate_add_epilogue.h"
#include "basic_api/kernel_basic_intf.h"
#include "lib/hccl/hccl.h"
#include "catlass_matmul.h"
#include "regbase_gate_norm.h"

namespace XLLM {
using namespace AscendC;
using Data = AlltoallGateMatmulRmsnormGateAddTilingDataA5;
using Norm = MC2KernelTemplate::Mc2RmsnormGateAddEpilogue<Bf>;

struct Tile {
  uint32_t first;
  uint32_t rows;
  bool packed;
};

// Both core types must agree on the exact row offsets and Gate layout.
__aicore__ inline Tile GetTileRows(const Data& d, uint32_t i) {
  if (d.edgeRows) {
    if (i == 0) {
      return {0, d.edgeRows, false};
    }
    const auto first = d.edgeRows + (i - 1) * d.bodyRows;
    const bool body = i + 1 < d.tasks;
    return {first, body ? d.bodyRows : d.edgeRows, body};
  }
  const auto first = i * d.bodyRows;
  return {first, i + 1 == d.tasks ? d.rows - first : d.bodyRows, false};
}

template <bool TransposeB>
__aicore__ inline void Project(const Data& d, GM_ADDR gated, GM_ADDR weight,
                              GM_ADDR y) {
  CatlassMatmul<TransposeB> projection(gated, weight, y, d.shard * d.ranks, d.width);
  for (uint32_t i = 0; i < d.tasks; ++i) {
    const auto tile = GetTileRows(d, i);
    CrossCoreWaitFlag(9);
    projection.Process(tile.first, tile.rows, tile.packed);
    CrossCoreSetFlag<2, PIPE_FIX>(10);
  }
}

__aicore__ inline void FinishNorm(TPipe& pipe, Norm& norm, const Data& d,
                                 Tile tile) {
  CrossCoreWaitFlag<2>(10);
  SyncAll<true>();
  if (d.edgeRows) {
    RunNorm(pipe, *norm.GetContextPtr(), tile.first, tile.rows);
  } else {
    norm.Process(tile.first, tile.rows);
  }
}

template <HcclServerType Server>
__aicore__ inline void RunPipeline(Data& d, TPipe& pipe, GM_ADDR x,
                                   GM_ADDR gate, GM_ADDR recv, Norm& norm) {
  Hccl<Server> hccl;
  HcclHandle handles[kMaxTasks];
  const bool leader = GetBlockIdx() == 0;
  if (leader) {
    hccl.InitV2(GetHcclContext<0>(), &d.init);
    hccl.SetCcTilingV2(offsetof(Data, comm));
    const uint64_t stride = static_cast<uint64_t>(d.rows) * d.shard;
    for (uint32_t i = 0; i < d.tasks; ++i) {
      const auto tile = GetTileRows(d, i);
      const uint64_t offset = static_cast<uint64_t>(tile.first) * d.shard * sizeof(Bf);
      handles[i] = hccl.template AlltoAll<false>(
          x + offset, recv + offset, static_cast<uint64_t>(tile.rows) * d.shard,
          AscendC::HcclDataType::HCCL_DATA_TYPE_BFP16, stride, 1);
    }
    for (uint32_t i = 0; i < d.tasks; ++i) {
      hccl.Commit(handles[i]);
    }
  }

  for (uint32_t i = 0; i < d.tasks; ++i) {
    const auto tile = GetTileRows(d, i);
    if (leader) {
      hccl.Wait(handles[i]);
    }
    SyncAll<true>();
    if (d.edgeRows) {
      RunGate(pipe, recv, recv + d.commBytes, gate, d.rows, tile.first,
              tile.rows, tile.packed);
    } else {
      GateByHead(pipe, d, recv, recv + d.commBytes, gate, tile.first, tile.rows);
    }
    // Every Cube may consume rows produced by any Vector.
    CrossCoreSetFlag<0, PIPE_MTE3>(8);
    CrossCoreWaitFlag(8);
    CrossCoreSetFlag<2, PIPE_MTE3>(9);
    if (i > 0) {
      FinishNorm(pipe, norm, d, GetTileRows(d, i - 1));
    }
  }
  FinishNorm(pipe, norm, d, GetTileRows(d, d.tasks - 1));
  if (leader) {
    hccl.Finalize();
  }
}
}  // namespace XLLM
