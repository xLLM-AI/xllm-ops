#ifndef FUSED_GDN_CONV_QKV_GATE_TILING_H_
#define FUSED_GDN_CONV_QKV_GATE_TILING_H_

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedGdnConvQkvGateTilingData)
TILING_DATA_FIELD_DEF(int64_t, num_tokens);
TILING_DATA_FIELD_DEF(int64_t, num_seqs);
TILING_DATA_FIELD_DEF(int64_t, conv_dim);
TILING_DATA_FIELD_DEF(int64_t, key_dim);
TILING_DATA_FIELD_DEF(int64_t, value_dim);
TILING_DATA_FIELD_DEF(int64_t, num_v_heads);
TILING_DATA_FIELD_DEF(int64_t, kernel_size);
TILING_DATA_FIELD_DEF(int64_t, cache_hist);
TILING_DATA_FIELD_DEF(int64_t, cache_stride);
TILING_DATA_FIELD_DEF(int64_t, cache_col_offset);
TILING_DATA_FIELD_DEF(int64_t, num_cache_slots);
TILING_DATA_FIELD_DEF(int64_t, dtype_key);
TILING_DATA_FIELD_DEF(int64_t, token_tile);
TILING_DATA_FIELD_DEF(int64_t, gate_tile_tokens);
TILING_DATA_FIELD_DEF(int64_t, gate_tile_elems);
TILING_DATA_FIELD_DEF(int64_t, compute_gate);
TILING_DATA_FIELD_DEF(int64_t, block_dim);
TILING_DATA_FIELD_DEF(int64_t, pwf_max);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedGdnConvQkvGate, FusedGdnConvQkvGateTilingData)

}  // namespace optiling

#endif  // FUSED_GDN_CONV_QKV_GATE_TILING_H_
