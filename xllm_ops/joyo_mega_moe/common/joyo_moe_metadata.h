/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

#include "joyo_moe_common.h"

namespace {
// Scores are gathered as complete shards. Slot rows are sliced by token owner.
template <bool OwnerOnly>
CATLASS_DEVICE void gatherRouterMetadata(GM_ADDR base,
                                         GM_ADDR result,
                                         uint64_t sync,
                                         uint32_t stride) {
  constexpr uint32_t tile = 8192, shard = ::joyo::kRows * ::joyo::kExperts;
  AscendC::SetSyncBaseAddr(sync);
  Catccos::Arch::ShmemComm comm{Catccos::Arch::ShmemComm::Params(base)};
  const uint32_t rank = comm.GetRankIdx(), peers = comm.GetRankSize();
  if (peers != ::joyo::kEpSize || rank >= peers) return;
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
  // Transfer FP32 slots as pairs of BF16 words. Round each owner's start
  // down so the padding precedes odd shards and follows even shards.
  constexpr uint32_t wordsPerSlot = sizeof(float) / sizeof(bfloat16_t);
  constexpr uint32_t alignment = ::joyo::kSlotAlignment;
  constexpr uint32_t alignedWords = ::joyo::kSlotStride * wordsPerSlot;
  static_assert(::joyo::kPaddedTokens % alignment == 0);
  static_assert(::joyo::kRows % alignment + ::joyo::kRows ==
                ::joyo::kSlotStride);
  constexpr uint32_t perExpert = (alignedWords + tile - 1) / tile;
  constexpr uint32_t chunks =
      OwnerOnly ? ::joyo::kLocalExperts * perExpert : (shard + tile - 1) / tile;
  for (uint32_t i = AscendC::GetBlockIdx(); i < chunks * peers; i += stride) {
    const uint32_t peer = (rank + i % peers) % peers;
    const uint32_t row = i / peers;
    uint32_t source, target, n;
    if constexpr (OwnerOnly) {
      const uint32_t expert = row / perExpert, start = (row % perExpert) * tile;
      n = alignedWords - start < tile ? alignedWords - start : tile;
      const uint32_t ownerStart =
          (rank * ::joyo::kRows / alignment) * alignment;
      source =
          (expert * ::joyo::kPaddedTokens + ownerStart) * wordsPerSlot + start;
      target = (peer * ::joyo::kLocalExperts + expert) * alignedWords + start;
    } else {
      const uint32_t start = row * tile;
      n = shard - start < tile ? shard - start : tile;
      source = start;
      target = peer * shard + start;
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
