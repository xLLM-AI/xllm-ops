/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

#include "joyo_moe_common.h"

namespace {
// Scores are gathered as complete shards. Slot rows are sliced by token owner.
template <bool OwnerOnly>
CATLASS_DEVICE void gatherRouterMetadata(GM_ADDR base,
                                         GM_ADDR result,
                                         uint64_t sync,
                                         uint32_t workers,
                                         uint32_t extent,
                                         uint32_t epSize) {
  constexpr uint32_t tile = 8192;
  constexpr uint32_t wordsPerSlot = sizeof(float) / sizeof(bfloat16_t);
  static_assert(::joyo::kExperts * sizeof(bfloat16_t) % 32 == 0);
  // At most one score shard per expert. This also bounds the narrower
  // per-owner slot slices, which transfer FP32 as pairs of BF16 words.
  static_assert(uint64_t(::joyo::kMaxRows) * ::joyo::kExperts *
                    ::joyo::kExperts <=
                0xffffffffULL);
  if (extent == 0 || extent > ::joyo::kMaxRows || workers == 0 || epSize == 0 ||
      ::joyo::kExperts % epSize != 0)
    return;
  if constexpr (OwnerOnly) {
    if (extent % ::joyo::kSlotAlignment != 0) return;
  }
  AscendC::SetSyncBaseAddr(sync);
  Catccos::Arch::ShmemComm comm{Catccos::Arch::ShmemComm::Params(base)};
  const uint32_t rank = comm.GetRankIdx(), peers = comm.GetRankSize();
  if (peers != epSize || rank >= peers) return;
  using Transfer =
      Catccos::Comm::Tile::TileRemoteCopy<Arch::AtlasA2,
                                          true,
                                          Row,
                                          Row,
                                          void,
                                          Catccos::detail::CopyDirect::Get,
                                          Catccos::detail::CopyTransport::Mte>;
  Transfer get;
  AscendC::GlobalTensor<bfloat16_t> src, dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(result));
  AscendC::LocalTensor<bfloat16_t> scratch(
      AscendC::TPosition::VECIN, 0, tile * 4);
  for (uint32_t j = 0; j < 4; ++j) {
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(j);
  }
  uint32_t slot = 0;
  const uint32_t local = ::joyo::kExperts / peers;
  const uint32_t words = extent * (OwnerOnly ? wordsPerSlot : ::joyo::kExperts);
  const uint32_t tiles = (words + tile - 1) / tile;
  const uint32_t chunks = OwnerOnly ? local * tiles : tiles;
  for (uint32_t i = AscendC::GetBlockIdx(); i < chunks * peers; i += workers) {
    const uint32_t peer = (rank + i % peers) % peers;
    const uint32_t row = i / peers;
    const uint32_t start = (OwnerOnly ? row % tiles : row) * tile;
    const uint32_t n = words - start < tile ? words - start : tile;
    uint32_t source, target;
    if constexpr (OwnerOnly) {
      // [local expert, token owner, padded token] -> [global expert, padded
      // token].
      const uint32_t expert = row / tiles;
      source = (expert * peers + rank) * words + start;
      target = (peer * local + expert) * words + start;
    } else {
      source = start;
      target = peer * words + start;
    }
    layout::RowMajor line(1, n);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(slot);
    get(dst[target],
        line,
        src[source],
        line,
        MatrixCoord(1, n),
        scratch[slot * tile],
        slot,
        peer);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(slot);
    slot = (slot + 1) % 4;
  }
  for (uint32_t j = 0; j < 4; ++j) {
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(j);
  }
  // No rank may recycle its symmetric window while another is reading it.
  AscendC::PipeBarrier<PIPE_ALL>();
}
}  // namespace
