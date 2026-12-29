/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Publish [48, pitch] once and pull only this
// rank's expert columns directly into the UB tile used for stable sorting.
#pragma once

#include "mega_moe_ec_world_args.h"

namespace {
CATLASS_DEVICE uint32_t RouteMin(uint32_t a, uint32_t b) {
  return a < b ? a : b;
}

CATLASS_DEVICE uint32_t ec3Pitch(uint32_t rows) {
  return (rows + 15) / 16 * 16;
}

// The ND scores remain live for normalization. Sort reads the packed suffix.
CATLASS_DEVICE GM_ADDR ec3Columns(const EcArgs& p) {
  return p.scores +
         uint64_t(p.rows) * ::mega_moe_ec::kExperts * sizeof(bfloat16_t);
}

}  // namespace
