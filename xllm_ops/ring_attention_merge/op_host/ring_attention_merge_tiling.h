/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#ifndef RING_ATTENTION_MERGE_TILING_H
#define RING_ATTENTION_MERGE_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
// Limits of the kernel (ring_attention_merge_oneshot.h keeps the same numbers).
constexpr uint32_t RING_ATTENTION_MERGE_MAX_BLOCKS = 16;
constexpr uint32_t RING_ATTENTION_MERGE_MIN_COLS = 64;   // one vector repeat of fp32 lanes
constexpr uint32_t RING_ATTENTION_MERGE_MAX_COLS = 512;
// Unified buffer the kernel allocates: 3 bf16 tiles, 2 fp32 tiles, 2 output tiles, the weight and
// statistics vectors; the kernel fails to start when a core has less.
constexpr uint32_t RING_ATTENTION_MERGE_UB_BYTES = 171264;

BEGIN_TILING_DATA_DEF(RingAttentionMergeTilingData)
TILING_DATA_FIELD_DEF(uint32_t, rows);    // heads * padded_rows of one partial
TILING_DATA_FIELD_DEF(uint32_t, cols);    // head_dim, columns of one row
TILING_DATA_FIELD_DEF(uint32_t, blocks);  // partials merged (K/V blocks)
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(RingAttentionMerge, RingAttentionMergeTilingData)
} // namespace optiling
#endif // RING_ATTENTION_MERGE_TILING_H
