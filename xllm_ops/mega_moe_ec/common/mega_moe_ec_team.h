/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Device bodies for K2 (shared FC1 + compact expert computation) and K3
// (host-team slot exchange, combine, shared FC2, gate and merge).
#pragma once

#include "mega_moe_ec_world_args.h"
#include "mega_moe_ec_experts_pipeline.h"
#include "mega_moe_ec_owner.h"

namespace {

// Remote-copy templates take WORLD indices. In our contiguous split_2d
// layout the local team occupies [hostBase, hostBase + ep).
CATLASS_DEVICE uint32_t ec3HostBase(const EcArgs& p) {
  return p.rank - p.rank % p.ep;
}

CATLASS_DEVICE void ec3InvalidateGm() {
  // GM reads via GetValue() use the scalar DCache. The producer may be
  // another core using DMA, even for a tensor this very kernel read before.
  AscendC::GlobalTensor<int32_t> unused;
  AscendC::DataCacheCleanAndInvalid<int32_t,
                                    AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                    AscendC::DcciDst::CACHELINE_OUT>(unused);
}

using Ec3Get =
    Catccos::Comm::Tile::TileRemoteCopy<Arch::AtlasA2,
                                        true,
                                        Row,
                                        Row,
                                        void,
                                        Catccos::detail::CopyDirect::Get,
                                        Catccos::detail::CopyTransport::Mte>;

}  // namespace
