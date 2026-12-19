#ifndef FUSED_GDN_CONV_QKV_GATE_TILING_DATA_H_
#define FUSED_GDN_CONV_QKV_GATE_TILING_DATA_H_

struct FusedGdnConvQkvGateTilingData {
    int64_t num_tokens;
    int64_t num_seqs;
    int64_t conv_dim;
    int64_t key_dim;
    int64_t value_dim;
    int64_t num_v_heads;
    int64_t kernel_size;
    int64_t cache_hist;
    int64_t cache_stride;
    int64_t cache_col_offset;
    int64_t num_cache_slots;
    int64_t dtype_key;
    int64_t token_tile;
    int64_t gate_tile_tokens;
    int64_t gate_tile_elems;
    int64_t compute_gate;
    int64_t block_dim;
    int64_t pwf_max;
};

#endif  // FUSED_GDN_CONV_QKV_GATE_TILING_DATA_H_
