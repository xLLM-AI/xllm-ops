/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#ifndef MEGA_GDN_INPROJ_ND_DECODE_TILING_H_
#define MEGA_GDN_INPROJ_ND_DECODE_TILING_H_

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(MegaGdnInprojNdDecodeTilingData)
TILING_DATA_FIELD_DEF(int64_t, batch_size);
TILING_DATA_FIELD_DEF(int64_t, hidden_size);
TILING_DATA_FIELD_DEF(int64_t, num_k_heads);
TILING_DATA_FIELD_DEF(int64_t, num_v_heads);
TILING_DATA_FIELD_DEF(int64_t, n_total);
TILING_DATA_FIELD_DEF(int64_t, aic_core_num);
TILING_DATA_FIELD_DEF(int64_t, aiv_active_cores);
TILING_DATA_FIELD_DEF(int64_t, ws_z_offset);
TILING_DATA_FIELD_DEF(int64_t, ws_ba_offset);
TILING_DATA_FIELD_DEF(int64_t, ba_stride);
TILING_DATA_FIELD_DEF(int64_t, num_cache_slots);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MegaGdnInprojNdDecode, MegaGdnInprojNdDecodeTilingData)

}  // namespace optiling

#endif  // MEGA_GDN_INPROJ_ND_DECODE_TILING_H_
