/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#ifndef __FUSED_GDN_CONV_QKV_GATE_HOST_TILING_H__
#define __FUSED_GDN_CONV_QKV_GATE_HOST_TILING_H__

#include "../op_kernel/fused_gdn_conv_qkv_gate_tiling_data.h"

// Host tiling reuses the shared plain POD (op_kernel/fused_gdn_conv_qkv_gate_
// tiling_data.h). CANN 9.1 derives the tiling blob capacity from the kernel
// binary's registered struct size (REGISTER_TILING_DEFAULT), and the host
// fills it via TilingContext::GetTilingData<FgdTilingData>().

#endif  // __FUSED_GDN_CONV_QKV_GATE_HOST_TILING_H__
