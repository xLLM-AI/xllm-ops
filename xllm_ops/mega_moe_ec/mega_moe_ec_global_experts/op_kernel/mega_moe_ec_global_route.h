/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// K2: world score exchange and selection on AIV, full shared FC1 on AIC.
#pragma once

#include "mega_moe_ec_world_args.h"
#include "mega_moe_ec_metadata.h"
#include "mega_moe_ec_positions.h"
#include "mega_moe_ec_select.h"

#include "mega_moe_ec_columns.h"
#include "catccos/comm/tile/tile_remote_copy_shmem_to_local_ub.hpp"
namespace {
// K2. Padded source segments always start and end on BF16 blocks. Padding
// is excluded by the band key, and each item's payload is its *unpadded*
// global token ID, even when a sort tile straddles two or more source PEs.
CATLASS_DEVICE void ec3SortColumns(const EcArgs& p,
                                   GM_ADDR bank,
                                   uint32_t padded) {
  using namespace AscendC;
  constexpr uint32_t tile = ::mega_moe_ec::kRouteTile,
                     bytes = tile * sizeof(float);
  const uint32_t pitch = ec3Pitch(p.rows);
  const uint32_t local = ::mega_moe_ec::kExperts / p.ep;
  const uint32_t first = (p.rank % p.ep) * local;
  const uint32_t tiles = padded / tile;
  GlobalTensor<bfloat16_t> src;
  GlobalTensor<float> offsets, dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ec3Columns(p)));
  offsets.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.offsets));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bank));
  LocalTensor<float> pairs(TPosition::VECOUT, 0, 2 * tile);
  LocalTensor<float> tmp(TPosition::VECCALC, 2 * bytes, 4 * tile);
  LocalTensor<int32_t> index(TPosition::VECCALC, 6 * bytes, tile);
  LocalTensor<float> values(TPosition::VECCALC, 7 * bytes, tile);
  LocalTensor<float> bands(TPosition::VECIN, 8 * bytes, tile);
  LocalTensor<bfloat16_t> raw(TPosition::VECIN, 9 * bytes, tile);
  Catccos::Arch::ShmemComm comm{Catccos::Arch::ShmemComm::Params(p.scores)};
  comm.CrossRankSync();
  for (uint32_t t = GetBlockIdx(); t < local * tiles; t += p.workers) {
    const uint32_t e = first + t / tiles;
    const uint32_t begin = t % tiles * tile;
    Duplicate(bands, 1.0e30f, tile);
    Duplicate(raw.ReinterpretCast<half>(), half(0), tile);
    Duplicate(index, int32_t(0), tile);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t j = 0; j < tile;) {
      const uint32_t peer = (begin + j) / pitch;
      const uint32_t row = (begin + j) % pitch;
      const uint32_t global = peer * p.rows + row;
      if (peer >= p.world || global >= p.tokens) break;
      const uint32_t len = RouteMin(pitch - row, tile - j);
      const uint32_t n =
          RouteMin(RouteMin(p.rows - row, len), p.tokens - global);
      auto line =
          tla::MakeLayout(tla::MakeShape(1u, len), tla::MakeStride(len, 1u));
      auto ub = tla::MakeTensor(raw[j], line, Arch::PositionUB{});
      auto gm = tla::MakeTensor(src[e * pitch + row], line, Arch::PositionGM{});
      Catccos::Comm::Tile::TileRemoteCopyShmemToLocalUb<Arch::AtlasA2,
                                                        decltype(ub),
                                                        decltype(gm)>
          get;
      get(ub, gm, peer, 0);
      DataCopyExtParams read{1, n * 4, 0, 0, 0};
      DataCopyPadExtParams<float> pad{
          true, 0, static_cast<uint8_t>((8 - n % 8) % 8), 1.0e30f};
      DataCopyPad(bands[j], offsets[global], read, pad);
      RouteIndices(index[j], static_cast<int32_t>(global), len);
      PipeBarrier<PIPE_ALL>();
      // Don't sort arbitrary SP padding (including NaN) as a real key.
      if (n != len) {
        const uint32_t aligned = ec3Pitch(n);
        if (aligned < len) {
          Duplicate(
              raw.ReinterpretCast<half>()[j + aligned], half(0), len - aligned);
        }
        for (uint32_t k = n; k < aligned; ++k)
          raw.ReinterpretCast<half>().SetValue(j + k, half(0));
        PipeBarrier<PIPE_ALL>();
      }
      j += len;
    }
    Cast(values, raw, RoundMode::CAST_NONE, tile);
    PipeBarrier<PIPE_V>();
    Muls(values, values, -1.0f, tile);
    PipeBarrier<PIPE_V>();
    Exp(values, values, tile);
    PipeBarrier<PIPE_V>();
    Adds(values, values, 1.0f, tile);
    Duplicate(tmp, 1.0f, tile);
    PipeBarrier<PIPE_V>();
    Div(values, tmp, values, tile);
    PipeBarrier<PIPE_V>();
    Sub(values, values, bands, tile);
    PipeBarrier<PIPE_V>();
    Sort<float, true>(
        pairs, values, index.ReinterpretCast<uint32_t>(), tmp, tile / 32);
    PipeBarrier<PIPE_ALL>();
    DataCopy(dst[t * tile * 2], pairs, tile * 2);
    PipeBarrier<PIPE_ALL>();
  }
  comm.CrossRankSync();
}

// One writer per expert. Concatenate the host-owned hits in selection order
// across sample boundaries. BuildPositions then indexes this exact order.
CATLASS_DEVICE void ec3CompactIds(const EcArgs& p, GM_ADDR selected) {
  using namespace AscendC;
  constexpr uint32_t batch = 8192;
  constexpr uint32_t bytes = batch * sizeof(int32_t);
  constexpr uint32_t maskBytes = batch / 8;
  static_assert(4 * bytes + 2 * maskBytes <= 192 * 1024);
  const uint32_t hostRows = p.ep * p.rows;
  const uint32_t base = p.rank / p.ep * hostRows;
  const uint32_t local = ::mega_moe_ec::kExperts / p.ep;
  GlobalTensor<int32_t> src, ids, counts;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(selected));
  ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.ids));
  counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.counts));
  LocalTensor<int32_t> rel(TPosition::VECIN, 0, batch);
  LocalTensor<int32_t> out(TPosition::VECOUT, bytes, batch);
  LocalTensor<int32_t> diff(TPosition::VECCALC, 2 * bytes, batch);
  LocalTensor<float> keys(TPosition::VECCALC, 3 * bytes, batch);
  LocalTensor<uint8_t> lo(TPosition::VECCALC, 4 * bytes, maskBytes);
  LocalTensor<uint8_t> hi(TPosition::VECCALC, 4 * bytes + maskBytes, maskBytes);
  for (uint32_t e = GetBlockIdx(); e < local; e += p.workers) {
    const uint32_t dstBase = e * p.capacity;
    uint32_t written = 0;
    for (uint32_t pos = 0; pos < p.capacity; pos += batch) {
      const uint32_t n = RouteMin(batch, p.capacity - pos);
      const uint32_t aligned = (n + 63) / 64 * 64;
      DataCopyExtParams read{1, n * 4, 0, 0, 0};
      DataCopyPad(
          rel, src[dstBase + pos], read, DataCopyPadExtParams<int32_t>{});
      PipeBarrier<PIPE_ALL>();
      // Compare integer differences to zero after casting. Casting global
      // IDs first could round a token onto the wrong side of a host boundary.
      Adds(rel, rel, -static_cast<int32_t>(base), n);
      if (aligned != n) Duplicate(keys[aligned - 64], -1.0f, 64);
      PipeBarrier<PIPE_V>();
      Adds(diff, rel, -static_cast<int32_t>(hostRows), n);
      Cast(keys, rel, RoundMode::CAST_ROUND, n);
      PipeBarrier<PIPE_V>();
      Compares(lo, keys, 0.0f, CMPMODE::GE, aligned);
      PipeBarrier<PIPE_V>();
      Cast(keys, diff, RoundMode::CAST_ROUND, n);
      PipeBarrier<PIPE_V>();
      Compares(hi, keys, 0.0f, CMPMODE::LT, aligned);
      PipeBarrier<PIPE_V>();
      And(lo.ReinterpretCast<uint16_t>(),
          lo.ReinterpretCast<uint16_t>(),
          hi.ReinterpretCast<uint16_t>(),
          aligned / 16);
      PipeBarrier<PIPE_V>();
      uint64_t hits = 0;
      GatherMask(out,
                 rel,
                 lo.ReinterpretCast<uint32_t>(),
                 true,
                 n,
                 {1, 1, 8, 0},
                 hits);
      PipeBarrier<PIPE_ALL>();
      const uint32_t m = static_cast<uint32_t>(hits);
      if (m != 0) {
        DataCopyExtParams save{1, m * 4, 0, 0, 0};
        DataCopyPad(ids[dstBase + written], out, save);
        PipeBarrier<PIPE_ALL>();
        written += m;
      }
    }
    // The sentinel points one past this host's shard, including SP padding.
    // Overwrite the whole unused suffix even when a previous layer hit more.
    if (written < p.capacity) {
      Duplicate(out, static_cast<int32_t>(hostRows), batch);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t pos = written; pos < p.capacity; pos += batch) {
        const uint32_t n = RouteMin(batch, p.capacity - pos);
        DataCopyExtParams save{1, n * 4, 0, 0, 0};
        DataCopyPad(ids[dstBase + pos], out, save);
      }
      PipeBarrier<PIPE_ALL>();
    }
    // A single aligned MTE write per expert avoids scalar-cache sharing.
    Duplicate(out, static_cast<int32_t>(written), 8);
    PipeBarrier<PIPE_ALL>();
    DataCopy(counts[e * 8], out, 8);
    PipeBarrier<PIPE_ALL>();
  }
}

CATLASS_DEVICE void ec3Route(const EcArgs& p) {
  using namespace AscendC;
  constexpr uint32_t experts = ::mega_moe_ec::kExperts;
  const uint32_t local = experts / p.ep;
  const uint32_t padded = RouteAligned(p.world * ec3Pitch(p.rows));
  GM_ADDR bank = p.scratch;
  GM_ADDR other = bank + uint64_t(local) * padded * 8;
  SetSyncBaseAddr(p.sync);
  if constexpr (g_coreType == AscendC::AIV) {
    ec3SortColumns(p, bank, padded);
  } else {
    if (p.nz)
      ec3SharedFc1<true>(p);
    else
      ec3SharedFc1<false>(p);
  }
  // Every core, including workers with no rows, participates in every fence.
  SyncAll<false>();
  for (uint32_t width = ::mega_moe_ec::kRouteTile; width < padded; width *= 4) {
    if constexpr (g_coreType == AscendC::AIV)
      MergeRouteRuns(bank, other, local, padded, width, p.workers);
    SyncAll<false>();
    GM_ADDR next = bank;
    bank = other;
    other = next;
  }
  // Reuse the idle merge bank for [local, capacity] int32 global IDs.
  if constexpr (g_coreType == AscendC::AIV)
    SelectRouteIds(
        bank, p.columns, other, local, padded, p.tokens, p.capacity, p.workers);
  SyncAll<false>();
  if constexpr (g_coreType == AscendC::AIV) ec3CompactIds(p, other);
  SyncAll<false>();
  if constexpr (g_coreType == AscendC::AIV)
    BuildPositions(
        p.ids, p.positions, p.ep, p.rows, p.stride, p.capacity, p.workers);
  SyncAll<false>();
}
}  // namespace
