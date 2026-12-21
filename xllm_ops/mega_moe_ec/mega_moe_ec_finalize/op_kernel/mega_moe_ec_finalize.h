/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Combine the local team outputs in parallel with shared FC2.
#pragma once
#include "mega_moe_ec_team.h"
namespace {
// Move int32 slots as raw pairs of 16-bit words, slicing only this owner
// from each expert rank. The team rank determines columns; the absolute
// rank determines the MTE remote address.
CATLASS_DEVICE void ec3GatherHostSlots(const EcArgs& p) {
  using namespace AscendC;
  constexpr uint32_t tile = 8192, depth = 4;
  const uint32_t hostBase = ec3HostBase(p), owner = p.rank - hostBase;
  const uint32_t words = 2 * p.stride;
  const uint32_t tiles = (words + tile - 1) / tile;
  const uint32_t units = tiles * ::mega_moe_ec::kExperts;
  GlobalTensor<bfloat16_t> src, dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.positions));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.peers));
  LocalTensor<bfloat16_t> buf(TPosition::VECIN, 0, depth * tile);
  layout::RowMajor line(1, tile);
  Ec3Get get;
  for (uint32_t j = 0; j < depth; ++j) SetFlag<HardEvent::MTE3_MTE2>(j);
  uint32_t slot = 0;
  for (uint32_t i = GetBlockIdx(); i < units; i += p.workers) {
    const uint32_t peer = (owner + i % p.ep) % p.ep;
    const uint32_t chunk = i / p.ep;
    const uint32_t e = chunk / tiles;
    const uint32_t start = (chunk % tiles) * tile;
    const uint32_t left = words - start;
    const uint32_t source = (e * p.ep + owner) * words + start;
    const uint32_t target =
        (peer * (::mega_moe_ec::kExperts / p.ep) + e) * words + start;
    WaitFlag<HardEvent::MTE3_MTE2>(slot);
    get(dst[target],
        line,
        src[source],
        line,
        MatrixCoord(1, left < tile ? left : tile),
        buf[slot * tile],
        slot,
        hostBase + peer);
    SetFlag<HardEvent::MTE3_MTE2>(slot);
    slot = (slot + 1) % depth;
  }
  for (uint32_t i = 0; i < depth; ++i) WaitFlag<HardEvent::MTE3_MTE2>(i);
  PipeBarrier<PIPE_ALL>();
}

// The input ring and the FP32 accumulator are private to one vector core.
// The ring is released by V only after Cast has consumed its BF16 row.
CATLASS_DEVICE void ec3Combine(const EcArgs& p) {
  using namespace AscendC;
  SetSyncBaseAddr(p.sync);
  const uint32_t local = ::mega_moe_ec::kExperts / p.ep;
  const uint32_t hostBase = ec3HostBase(p);
  constexpr uint32_t experts = ::mega_moe_ec::kExperts;
  constexpr uint32_t d = modelDim, depth = 4, bytes = kExpertRowBytes;
  const uint32_t maxPosition = local * p.capacity;
  GlobalTensor<int32_t> slots;
  GlobalTensor<float> weights;
  GlobalTensor<bfloat16_t> src, dst;
  slots.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.slots));
  weights.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.scales));
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.window));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.out));
  LocalTensor<bfloat16_t> ring(TPosition::VECIN, 0, d * depth);
  LocalTensor<float> temp(TPosition::VECCALC, bytes * depth, d);
  LocalTensor<float> sum(TPosition::VECCALC, bytes * (depth + 2), d);
  LocalTensor<bfloat16_t> out(TPosition::VECOUT, bytes * (depth + 4), d);
  auto line = tla::MakeLayout(tla::MakeShape(1u, d), tla::MakeStride(d, 1u));
  auto gm = tla::MakeTensor(src, line, Arch::PositionGM{});
  auto ub = tla::MakeTensor(ring, line, Arch::PositionUB{});
  Catccos::Comm::Tile::
      TileRemoteCopyShmemToLocalUb<Arch::AtlasA2, decltype(ub), decltype(gm)>
          get;
  for (uint32_t j = 0; j < depth; ++j) {
    SetFlag<HardEvent::V_MTE2>(j);
  }
  SetFlag<HardEvent::MTE3_V>(0);
  for (uint32_t row = GetBlockIdx(); row < p.rows; row += p.workers) {
    uint32_t count = 0, done = 0;
    float pending[depth];
    // Drain the ring after the final expert, never truncating heavily routed
    // tokens.
    for (uint32_t e = 0; e < experts || done < count; ++e) {
      if (e < experts) {
        const uint32_t pos = slots.GetValue(row * experts + e);
        if (!pos || pos > maxPosition) {
          continue;
        }
        const uint32_t j = count % depth;
        WaitFlag<HardEvent::V_MTE2>(j);
        auto target = tla::MakeTensor(ring[j * d], line, Arch::PositionUB{});
        auto ptr = reinterpret_cast<__gm__ bfloat16_t*>(p.window) +
                   uint64_t(pos - 1) * d;
        GlobalTensor<bfloat16_t> sourceRow;
        sourceRow.SetGlobalBuffer(ptr);
        auto origin = tla::MakeTensor(sourceRow, line, Arch::PositionGM{});
        get(target, origin, hostBase + e / local, j);
        SetFlag<HardEvent::MTE2_V>(j);
        pending[j] = weights.GetValue(row * experts + e);
        ++count;
        if (count - done < depth) {
          continue;
        }
      }
      const uint32_t j = done % depth;
      WaitFlag<HardEvent::MTE2_V>(j);
      Cast(temp, ring[j * d], RoundMode::CAST_NONE, d);
      SetFlag<HardEvent::V_MTE2>(j);
      PipeBarrier<PIPE_V>();
      if (!done) {
        Muls(sum, temp, pending[j], d);
      } else {
        Muls(temp, temp, pending[j], d);
        PipeBarrier<PIPE_V>();
        Add(sum, sum, temp, d);
      }
      PipeBarrier<PIPE_V>();
      ++done;
    }
    if (!count) {
      Duplicate(sum, 0.0f, d);
      PipeBarrier<PIPE_V>();
    }
    WaitFlag<HardEvent::MTE3_V>(0);
    Cast(out, sum, RoundMode::CAST_RINT, d);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(dst[row * d], out, d);
    SetFlag<HardEvent::MTE3_V>(0);
    PipeBarrier<PIPE_V>();
  }
  WaitFlag<HardEvent::MTE3_V>(0);
  for (uint32_t j = 0; j < depth; ++j) {
    WaitFlag<HardEvent::V_MTE2>(j);
  }
  PipeBarrier<PIPE_ALL>();
}

// All team members enter exactly twice regardless of their routed load.
// The initial barrier follows K2 on the same stream. The final one follows
// all MTE read completions so the next layer may reuse the result banks.
template <bool Nz>
CATLASS_DEVICE void ec3Finalize(const EcArgs& p) {
  using namespace AscendC;
  SetSyncBaseAddr(p.sync);
  if constexpr (g_coreType == AscendC::AIV) {
    aclshmemx_sync_vec(p.team);
    ec3GatherHostSlots(p);
    SyncAll<true>();  // AIV only: slot slices ready for transpose.
    const uint64_t begin = uint64_t(p.rank) * p.rows;
    const uint32_t valid =
        begin >= p.tokens
            ? 0
            : (p.tokens - begin < p.rows ? p.tokens - begin : p.rows);
    FinishOwners(p.scores,
                 p.peers,
                 p.slots,
                 p.scales,
                 p.rows,
                 p.stride,
                 valid,
                 p.workers);
    SyncAll<true>();  // AIV only: readers traverse in a different order.
    ec3InvalidateGm();
    ec3Combine(p);
  } else {
    TileResource res;
    projectRows<TallProjection<Nz>>(
        res, p.sharedAct, p.sw2, p.shared, p.rows, modelDim, p.width);
  }
  SyncAll<false>();
  if constexpr (g_coreType == AscendC::AIV) {
    aclshmemx_sync_vec(p.team);
  } else {
    TileResource res;
    projectGate<Nz>(res, p.shared, p.gate, p.logits, p.rows);
  }
  SyncAll<false>();
  if constexpr (g_coreType == AscendC::AIV) {
    mergeExpertOutputs(p.out, p.shared, p.logits, p.rows, p.workers, p.scale);
  }
}

}  // namespace
