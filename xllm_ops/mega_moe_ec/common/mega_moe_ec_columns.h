/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Publish [48, pitch] once and pull only this
// replica's expert columns directly into the UB tile used for stable sorting.
#pragma once

#include "mega_moe_ec_world_args.h"
#include "mega_moe_ec_select.h"
#include "catccos/arch/shmem_comm.hpp"

namespace {
CATLASS_DEVICE uint32_t ec3Pitch(uint32_t rows) {
  return (rows + 15) / 16 * 16;
}

// K1 owns the ND projection in the first R*48 BF16 words, also consumed
// directly by K3 for local normalization. K2 reads only the packed suffix.
CATLASS_DEVICE GM_ADDR ec3Columns(const EcArgs& p) {
  return p.scores +
         uint64_t(p.rows) * ::mega_moe_ec::kExperts * sizeof(bfloat16_t);
}

}  // namespace
