/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Gather and compute only selected rows owned by this EP team.
#pragma once
#include "mega_moe_ec_team.h"
namespace {
CATLASS_DEVICE void ec3Dispatch(const EcArgs& p,
                                const ExpertStripe& a,
                                GM_ADDR packed) {
  using namespace AscendC;
  constexpr uint32_t depth = 4;
  GlobalTensor<bfloat16_t> src, dst;
  GlobalTensor<int32_t> ids;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.published));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packed));
  ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.ids));
  LocalTensor<bfloat16_t> buf(TPosition::VECIN, 0, depth * modelDim);
  layout::RowMajor row(1, modelDim);
  const uint32_t hostBase = ec3HostBase(p);
  Ec3Get get;
  for (uint32_t i = 0; i < depth; ++i) SetFlag<HardEvent::MTE3_MTE2>(i);
  uint32_t slot = 0;
  for (uint32_t i = GetBlockIdx(); i < a.count; i += p.workers) {
    const uint32_t token = ids.GetValue(a.offset + i);
    if (token >= p.ep * p.rows) continue;
    const uint32_t worldPeer = hostBase + token / p.rows;
    WaitFlag<HardEvent::MTE3_MTE2>(slot);
    get(dst[i * modelDim],
        row,
        src[(token % p.rows) * modelDim],
        row,
        MatrixCoord(1, modelDim),
        buf[slot * modelDim],
        slot,
        worldPeer);
    SetFlag<HardEvent::MTE3_MTE2>(slot);
    slot = (slot + 1) % depth;
  }
  for (uint32_t i = 0; i < depth; ++i) WaitFlag<HardEvent::MTE3_MTE2>(i);
  PipeBarrier<PIPE_ALL>();
}

template <bool Nz>
CATLASS_DEVICE void ec3SharedFc1(const EcArgs& p) {
  if constexpr (g_coreType == AscendC::AIC) {
    TileResource res;
    projectRows<WideProjection<Nz>>(
        res, p.x, p.sw1, p.sharedUp, p.rows, 2 * p.width, modelDim);
  }
}

// All cores on one PE consume the same immutable vector of M values. Each
// slot bank reserves capacity rows, but inactive rows create no GEMM task.
// No inter-PE collective may depend on this rank-local number of stripes.
template <bool Nz>
CATLASS_DEVICE void ec3RunStripes(const EcArgs& p, TileResource* res) {
  constexpr uint32_t experts = ::mega_moe_ec::kExperts;
  constexpr uint32_t mid = ::mega_moe_ec::kIntermediate;
  const uint32_t local = experts / p.ep;
  AscendC::GlobalTensor<int32_t> counts;
  counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.counts));
  ec3InvalidateGm();
  uint32_t m[experts];
  uint32_t tasks = 0;
  for (uint32_t e = 0; e < local; ++e) {
    const uint32_t valid = counts.GetValue(e * 8);
    m[e] = valid <= p.capacity ? valid : 0u;
    tasks += (m[e] + p.tile - 1) / p.tile;
  }
  const uint32_t sharedTasks = (p.rows + p.sharedTile - 1) / p.sharedTile;
  const uint32_t end = tasks + 3 > sharedTasks ? tasks + 3 : sharedTasks;
  const uint64_t packedBytes = uint64_t(p.tile) * kExpertRowBytes;
  const uint64_t actBytes = uint64_t(p.tile) * mid * sizeof(bfloat16_t);
  const uint64_t upBytes = actBytes * 2;
  uint32_t expert = 0, begin = 0;
  ExpertStripe fc1{}, act{}, fc2{};
  for (uint32_t t = 0; t < end; ++t) {
    const uint32_t now = t & 1, prev = now ^ 1;
    ExpertStripe gather{};
    if (t < tasks) {
      while (expert < local && begin == m[expert]) {
        ++expert;
        begin = 0;
      }
      const uint32_t left = m[expert] - begin;
      gather = {
          expert, expert * p.capacity + begin, left < p.tile ? left : p.tile};
      begin += gather.count;
    }
    if constexpr (g_coreType == AscendC::AIV) {
      if (gather.count) ec3Dispatch(p, gather, p.packed + now * packedBytes);
      if (act.count) {
        swigluTiles(p.up + now * upBytes,
                    p.act + now * actBytes,
                    act.count,
                    mid,
                    p.workers);
      }
      // The full shared projection is ready on entry. S1/S2 activation
      // overlaps routed FC1, and drains even if no expert has a local hit.
      if (t < sharedTasks) {
        const uint32_t start = t * p.sharedTile;
        const uint32_t left = p.rows - start;
        const uint64_t offset = uint64_t(start) * p.width * sizeof(bfloat16_t);
        swigluTiles(p.sharedUp + 2 * offset,
                    p.sharedAct + offset,
                    left < p.sharedTile ? left : p.sharedTile,
                    p.width,
                    p.workers);
      }
    } else {
      if (fc1.count) {
        projectRows<TallProjection<Nz>>(
            *res,
            p.packed + prev * packedBytes,
            p.w1 + uint64_t(fc1.expert) * w2Bytes * 2,
            p.up + prev * upBytes,
            fc1.count,
            kRoutedFc1Width,
            modelDim);
      }
      if (fc2.count) {
        projectRows<TallProjection<Nz>>(
            *res,
            p.act + prev * actBytes,
            p.w2 + uint64_t(fc2.expert) * w2Bytes,
            p.window + uint64_t(fc2.offset) * kExpertRowBytes,
            fc2.count,
            modelDim,
            mid);
      }
    }
    AscendC::SyncAll<false>();
    fc2 = act;
    act = fc1;
    fc1 = gather;
  }
}

template <bool Nz>
CATLASS_DEVICE void ec3ExpertBody(const EcArgs& p) {
  // Publish compact IDs and M on this device before any scalar consumer
  // chooses a trip count, and drain shared FC1 before activation.
  AscendC::SyncAll<false>();
  if constexpr (g_coreType == AscendC::AIC) {
    TileResource res;
    ec3RunStripes<Nz>(p, &res);
  } else {
    ec3RunStripes<Nz>(p, nullptr);
  }
}

}  // namespace
