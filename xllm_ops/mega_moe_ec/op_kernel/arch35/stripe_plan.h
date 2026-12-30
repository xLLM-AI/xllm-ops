/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

#include "mega_moe_ec_common.h"

namespace {
namespace ec950 {
// Balance FC2 waves without changing the number of pipeline beats or slots.
CATLASS_DEVICE uint32_t alignedStripeHead(const EcArgs& p, uint32_t head,
                                         uint32_t perExpert) {
  constexpr uint32_t block = 256;
  constexpr uint32_t group = 4 * block;
  constexpr uint32_t tasks = 4 * (modelDim / block);
  if (p.ep != 8 || perExpert < 2 || !p.workers || p.workers % 2 ||
      p.capacity <= p.tile || head % block || p.tile % block) {
    return head;
  }
  const uint32_t cores = p.workers / 2;
  if (tasks % cores) return head;

  const uint32_t groups = (head + group / 2) / group;
  const uint32_t limit = p.tile / group;
  const uint32_t proposed = (groups < limit ? groups : limit) * group;
  if (!proposed) return head;
  const uint64_t last = proposed + uint64_t(perExpert - 2) * p.tile;
  if (last >= p.capacity) return head;
  const uint32_t tail = p.capacity - last;
  return tail >= group && tail <= p.tile ? proposed : head;
}
}  // namespace ec950
}  // namespace
