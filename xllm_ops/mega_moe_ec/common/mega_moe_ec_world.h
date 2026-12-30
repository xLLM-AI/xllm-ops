/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Shared by xLLM and ACLNN. Only inter-rank tensors use the symmetric heap.
#pragma once
#include "mega_moe_ec_profile.h"

namespace mega_moe_ec {
struct WorldLayout {
  uint32_t rows, pitch, stride, tile, sharedTile;
  uint64_t published, positions, bank, windowBytes;
};

inline bool PlanWorld(const Request& r, uint32_t edp, WorldLayout& p) {
  if (!SupportsModel(r) || edp < 1 || edp > 3 || !r.validTokens ||
      r.validTokens > INT32_MAX || !r.capacity || r.capacity > r.validTokens ||
      !__builtin_isfinite(r.routedScale))
    return false;
  const uint32_t world = r.epSize * edp;
  const uint64_t local = kExperts / r.epSize;
  const uint32_t rows = (r.validTokens + world - 1) / world;
  if (rows > UINT32_MAX / (2 * r.width) || local * r.capacity > (1U << 24))
    return false;
  p.rows = rows;
  p.pitch = (rows + kBlock - 1) / kBlock * kBlock;
  p.stride = (rows + kSlotAlignment - 1) / kSlotAlignment * kSlotAlignment;
  const bool narrow = r.width == kNarrowSharedWidth;
  p.tile = narrow ? 5376 : 7936;
  p.sharedTile = narrow ? 5376 : 4096;
  if (p.tile > r.capacity) p.tile = r.capacity;
  if (p.sharedTile > rows) p.sharedTile = rows;
  p.published = AlignScratch(2ULL * (rows + p.pitch) * kExperts);
  p.positions = p.published + AlignScratch(rows * kRowBytes);
  p.bank = p.positions + AlignScratch(4ULL * kExperts * p.stride);
  p.windowBytes = p.bank + AlignScratch(local * r.capacity * kRowBytes);
  return true;
}
}  // namespace mega_moe_ec
