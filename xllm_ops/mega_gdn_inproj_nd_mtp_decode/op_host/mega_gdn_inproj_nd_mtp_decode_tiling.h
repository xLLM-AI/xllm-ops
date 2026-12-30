/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MegaGdnInprojNdMtpDecodeTilingData)
TILING_DATA_FIELD_DEF(int64_t, batch_size);
TILING_DATA_FIELD_DEF(int64_t, sequence_length);
TILING_DATA_FIELD_DEF(int64_t, hidden_size);
TILING_DATA_FIELD_DEF(int64_t, num_k_heads);
TILING_DATA_FIELD_DEF(int64_t, num_v_heads);
TILING_DATA_FIELD_DEF(int64_t, state_index_width);
TILING_DATA_FIELD_DEF(int64_t, aic_core_num);
TILING_DATA_FIELD_DEF(int64_t, aiv_active_cores);
TILING_DATA_FIELD_DEF(int64_t, ws_z_offset);
TILING_DATA_FIELD_DEF(int64_t, ws_ba_offset);
TILING_DATA_FIELD_DEF(int64_t, ws_conv_out_offset);
TILING_DATA_FIELD_DEF(int64_t, ba_stride);
TILING_DATA_FIELD_DEF(int64_t, conv_cache_slots);
TILING_DATA_FIELD_DEF(int64_t, ssm_cache_slots);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MegaGdnInprojNdMtpDecode, MegaGdnInprojNdMtpDecodeTilingData)
}  // namespace optiling
