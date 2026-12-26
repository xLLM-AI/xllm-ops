/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(QkvProjectionRmsnormRopeGateAlltoallTilingData)
    // Communication task description of the all-to-all, as in every mc2 operator: the layouts of
    // Mc2InitTiling and Mc2CcTiling, which HCCL reads when it hands the operator the group's window
    // context. The kernel only uses that window.
    TILING_DATA_FIELD_DEF_ARR(uint8_t, 64, mc2InitTiling);
    TILING_DATA_FIELD_DEF_ARR(uint8_t, 512, mc2CcTiling);
    TILING_DATA_FIELD_DEF(int32_t, rows);
    TILING_DATA_FIELD_DEF(int32_t, kShift);
    TILING_DATA_FIELD_DEF(int32_t, qHeads);
    TILING_DATA_FIELD_DEF(int32_t, kvHeads);
    TILING_DATA_FIELD_DEF(int32_t, columns);
    TILING_DATA_FIELD_DEF(int32_t, worldSize);
    // Label of this call, passed identically by every rank and different for every call: the
    // per-process session number in its low 16 bits, the number of earlier calls above them.
    TILING_DATA_FIELD_DEF(int32_t, call_tag);
    // Diagnostics only (XLLM_QKV_A2A_DBG): bit 0 stores the HCCL context and the wait statistics in
    // the first 64 gate rows (which are then not written), bit 6 bounds the token waits, bit 8 keeps
    // phase markers of the Vector blocks in the gate head.
    TILING_DATA_FIELD_DEF(int32_t, dbgFlags);
    // 1 when the weight arrived in the fractal NZ storage (see the operator definition), 0 when
    // it is row-major: the Cube then takes the matching way of loading it.
    TILING_DATA_FIELD_DEF(int32_t, weightNz);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(QkvProjectionRmsnormRopeGateAlltoall, QkvProjectionRmsnormRopeGateAlltoallTilingData)
}  // namespace optiling
