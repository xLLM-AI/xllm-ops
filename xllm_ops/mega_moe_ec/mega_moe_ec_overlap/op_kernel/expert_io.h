/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

#include "mega_moe_ec_world_args.h"
#include "window_mte.h"
#include "projection.h"
#include "mega_moe_ec_positions.h"

namespace {

CATLASS_DEVICE void ec3InvalidateGm() {
  // GM reads via GetValue() use the scalar DCache. The producer may be
  // another core using DMA, even for a tensor this very kernel read before.
  AscendC::GlobalTensor<int32_t> unused;
  AscendC::DataCacheCleanAndInvalid<int32_t,
                                    AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                    AscendC::DcciDst::CACHELINE_OUT>(unused);
}

CATLASS_DEVICE void ec3Dispatch(const EcArgs& p,
                                const ExpertStripe& a,
                                GM_ADDR packed, uint32_t workers) {
  using namespace AscendC;
  constexpr uint32_t depth = 4;
  GlobalTensor<bfloat16_t> src, dst;
  GlobalTensor<int32_t> ids;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.published));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packed));
  ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.ids));
  LocalTensor<bfloat16_t> buf(TPosition::VECIN, 0, depth * modelDim);
  WindowGet get{p.peerTable};
  for (uint32_t i = 0; i < depth; ++i) SetFlag<HardEvent::MTE3_MTE2>(i);
  // Keep one MTE read outstanding during overlap.
  constexpr uint32_t slot = 0;
  for (uint32_t i = GetBlockIdx(); i < a.count; i += workers) {
    const uint32_t token = ids.GetValue(a.offset + i);
    if (token >= p.ep * p.rows) continue;
    const uint32_t worldPeer = token / p.rows;
    WaitFlag<HardEvent::MTE3_MTE2>(slot);
    get.copy(dst[i * modelDim], src[(token % p.rows) * modelDim], modelDim,
             buf, slot, worldPeer);
    SetFlag<HardEvent::MTE3_MTE2>(slot);
  }
  for (uint32_t i = 0; i < depth; ++i) WaitFlag<HardEvent::MTE3_MTE2>(i);
  PipeBarrier<PIPE_ALL>();
}

}
