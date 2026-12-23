/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#ifndef __FUSED_GDN_CONV_QKV_GATE_TILING_DATA_H__
#define __FUSED_GDN_CONV_QKV_GATE_TILING_DATA_H__

#include <cstdint>

// Plain serialization struct shared by host tiling and the device kernel.
// The framework copies exactly sizeof(FgdTilingData) bytes of
// the host tiling blob to the kernel argument buffer, so both sides must keep
// identical field order (all int64_t, no padding).
struct FgdTilingData {
    int64_t num_tokens;          // rows of qkv / a / b
    int64_t num_seqs;            // number of sequences
    int64_t conv_dim;            // 2 * key_dim + value_dim
    int64_t key_dim;
    int64_t value_dim;
    int64_t num_value_heads;     // a.shape[1] == b.shape[1]
    int64_t kernel_size;         // conv_weight.shape[0], 1..8
    int64_t cache_hist;          // conv_cache.shape[1]
    int64_t cache_stride;        // conv_cache.shape[2]
    int64_t cache_col_offset;
    int64_t num_cache_slots;     // conv_cache.shape[0]
    int64_t chan_block;          // channels per conv work item
    int64_t blocks_per_seq;      // ceil(conv_dim / chan_block)
    int64_t seg_len;             // tokens per conv work item
    int64_t gate_rows_per_block;
    int64_t compute_gate;
    int64_t sys_ws_size;         // system (lib API) workspace bytes
    int64_t needs_prefix_sync;   // 1 when cache-prefix snapshotting (and the cross-core barrier) is required
};

#endif  // __FUSED_GDN_CONV_QKV_GATE_TILING_DATA_H__
