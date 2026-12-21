/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Kernel-local views of symmetric, ACLNN workspace and model tensors.
#pragma once
#include "mega_moe_ec_common.h"
struct EcArgs {
  using P = GM_ADDR;
  P x, router, offsets, columns, w1, w2, sw1, sw2, gate;
  P scores, published, positions,
      window;  // symmetric local scores, X, reverse slots, routed output
  P scratch, ids, counts, slots, scales,
      peers;  // route scratch, [L,C], [L,8], [R,48] twice, [48,stride]
  P packed, up, act, sharedUp, sharedAct, shared, logits, out;  // local GM
  uint64_t sync;
  uint32_t rank, world, ep, rows, tokens, capacity;
  uint32_t stride, workers, width, tile, sharedTile, nz;
  int32_t team;
  float scale;
};
