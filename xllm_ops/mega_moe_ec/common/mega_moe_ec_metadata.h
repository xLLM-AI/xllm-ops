/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 通过 CATCCOS 分块读取各卡的完整路由分数或仅属于本卡的槽位切片。

#pragma once

// clang-format off
#include "mega_moe_ec_common.h"
#include "catccos/catccos.hpp"
#include "catccos/arch/shmem_comm.hpp"
#include "catccos/comm/tile/tile_remote_copy.hpp"
// clang-format on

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
  static_assert(::mega_moe_ec::kExperts * sizeof(bfloat16_t) % 32 == 0);
  // At most one score shard per expert. This also bounds the narrower
  // per-owner slot slices, which transfer FP32 as pairs of BF16 words.
  static_assert(uint64_t(::mega_moe_ec::kMaxRows) * ::mega_moe_ec::kExperts *
                    ::mega_moe_ec::kExperts <=
                0xffffffffULL);
  if (extent == 0 || extent > ::mega_moe_ec::kMaxRows || workers == 0 ||
      epSize == 0 || ::mega_moe_ec::kExperts % epSize != 0)
    return;
  if constexpr (OwnerOnly) {
    if (extent % ::mega_moe_ec::kSlotAlignment != 0) return;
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
  const uint32_t local = ::mega_moe_ec::kExperts / peers;
  const uint32_t words =
      extent * (OwnerOnly ? wordsPerSlot : ::mega_moe_ec::kExperts);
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
