/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_util.h
 * \brief
 */

#ifndef CONV_UTIL_H
#define CONV_UTIL_H

#include "kernel_common.h"
#include "../inc/macro.h"

namespace conv {
using namespace AscendC;

enum class ConvFormat : std::uint8_t {
    ND = 0,
    NCHW,
    NHWC,
    HWCN,
    NC1HWC0,
    FRACTAL_Z,
    FRACTAL_Z_C04,
    NDC1HWC0,
    FRACTAL_Z_3D,
    NCDHW,
    NDHWC,
    DHWCN
};

enum class ConvCoutFallback : uint8_t { COUT, ORG_CO };

template <ConvFormat FMT, ConvCoutFallback FB = ConvCoutFallback::COUT, typename CONV_TILING>
__aicore__ __forceinline__ uint64_t ConvGetEffectiveCout(const CONV_TILING* tiling)
{
    if constexpr (FMT == ConvFormat::NCHW || FMT == ConvFormat::NHWC) {
        if (tiling->strideWriteDstStride != 0) {
            return tiling->total_shape_cout;
        }
    }
    if constexpr (FB == ConvCoutFallback::ORG_CO) {
        return tiling->orgCo;
    }
    return tiling->cout;
}

// 新加bitmode
#pragma pack(push, 1) // 确保无填充，严格按位排列
typedef struct {
    uint64_t strideW : 6;             // bits 0-5
    uint64_t strideH : 6;             // bits 6-11
    uint64_t kernelW : 8;             // bits 12-19
    uint64_t kernelH : 8;             // bits 20-27
    uint64_t dilationW : 8;           // bits 28-35
    uint64_t dilationH : 8;           // bits 36-43
    uint64_t kernelW_highest_bit : 1; // bit 44
    uint64_t kernelH_highest_bit : 1; // bit 45
    uint64_t reserve1 : 2;            // bits 46-47
    uint64_t channelSize : 16;        // bits 48-64
} BitFieldXtData;
#pragma pack(pop)

#pragma pack(push, 1) // 确保无填充，严格按位排列
typedef struct {
    uint64_t currentKL0 : 16;  // bits 0-15
    uint64_t mExtension_ : 16; // bits 16-31
    uint64_t posK : 16;        // bits 32-47
    uint64_t mStartPt_ : 16;   // bits 48-63
} BitFieldXmData;
#pragma pack(pop)

union UnionDataXt {
    uint64_t n;
    BitFieldXtData bf;
    __aicore__ inline UnionDataXt() : n(0) {}
};

union UnionDataXm {
    uint64_t n;
    BitFieldXmData bf;
    __aicore__ inline UnionDataXm() : n(0) {}
};

const static uint64_t L0A_SIZE = 65536;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
const static uint64_t L0B_SIZE = 16384;
const static uint64_t L0B_HALF_SIZE = 8192;
const static uint64_t FB_SIZE = 2048;
const static uint64_t DST_MEM_BLOCK_PRE_RELU_UINT = 64;
const static uint64_t DST_MEM_BLOCK_PRE_QUANT_UINT = 128;
#else
const static uint64_t L0B_SIZE = 65536;
const static uint64_t L0B_HALF_SIZE = 32768;
#endif
const static uint64_t L0C_SIZE = 262144;
const static uint64_t L0A_HALF_SIZE = 32768;
const static uint64_t L0C_HALF_SIZE = 131072;
const static uint64_t C0_SIZE = 32;
const static uint64_t BT_SIZE = 64;
const static uint64_t PAD_IDX_T = 2;
const static uint64_t PAD_IDX_B = 3;
const static uint64_t PAD_IDX_L = 0;
const static uint64_t PAD_IDX_R = 1;
const static uint64_t MAX_PAD_R = 255;
const static uint64_t MIN_HI_WI = 1;
const static uint64_t W_TAIL_NUM = 2;
const static uint64_t AL1_DB_IDX = 0x08;
const static uint64_t AL1_DB_OFFSET = 3;
const static uint64_t PADDING_ALIGN_SIZE = 32;
const static uint32_t BLOCK_L0_N = 16;
const static uint32_t BLOCK_L0_M = 16;
const static uint32_t BT_BLOCK_SIZE = 32;
const static uint32_t L0_SYBC_DB_CLOSE = 0x0;
const static uint32_t L0_SYNC_DB_OPEN = 0x1;
const static uint32_t UB_MAX_REPEAT_TIMES = 255;
const static uint32_t UB_CALC_ONE_REPEAT = 64;
const static uint32_t COUNT_ONE_BLK_B32 = 8;
const static uint8_t C04_CIN_SIZE = 4;
const static uint8_t ROUND_MODE_RINT = 1;
const static uint8_t ROUND_MODE_ROUND = 2;
const static uint8_t ROUND_MODE_HYBRID = 3;
const static uint8_t DOUBLE_BUF = 2;
const static uint8_t BIT_OFFSET_8 = 8;
const static uint8_t ADDR_ALIGN_SIZE = 32;
const static uint8_t DTYPE_SIZE_B8 = 1;

// Vec DeQuant
const static uint32_t DTYPE_SIZE_B32 = 4;
const static uint8_t CV_SYNC_ID_MTE3_FIXP = 0;
const static uint8_t CV_SYNC_ID_FIXP_V = 1;

// Opt Group
const static uint16_t REG_SIZE = 256;
const static uint16_t CO0_LOOP_TIMES = 512 / REG_SIZE;
const static uint16_t B8_CO0_LOOP_TIMES = 4;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
const static uint8_t VEC_NUM = 1;
const static uint8_t VEC_ID_MAX = 2;
const static uint8_t VEC_ID_BUFFER_OFFSET = 2;

#else
const static uint8_t VEC_NUM = 2;
const static uint8_t VEC_ID_MAX = 16;
const static uint8_t VEC_ID_BUFFER_OFFSET = 0;
#endif
const static uint8_t SINGLE_VEC_CORE = 1;
const static uint8_t DOUBLE_VEC_CORE = 2;
const static uint8_t CV_SYNC_ID_MTE3_MTE1 = 0;
const static uint8_t CV_SYNC_ID_MTE1_MTE3 = 1;
const static uint8_t CV_SYUC_ID_V_ROTATE = 2;
const static uint8_t NDDMA_DIMS_BASE = 1;
const static uint8_t NDDMA_DIMS_NO_TRANS = 2;
const static uint8_t NDDMA_DIMS = 3;
const static uint8_t NDDMA_DIMS_LOAD_FMAP = 3;
const static uint8_t NDDMA_HWC_DIMS = 4;
const static uint8_t NDDMA_LOOP0_INDEX = 0;
const static uint8_t NDDMA_LOOP1_INDEX = 1;
const static uint8_t NDDMA_LOOP2_INDEX = 2;
const static uint8_t NDDMA_LOOP3_INDEX = 3;
const static uint8_t CV_ENHANCE_MODE = 4;
const static uint32_t VSELR_KERNEL_SIZE = 3;
const static uint32_t VSCATTER_OFFSET = 17;
const static uint32_t VSELR_COUT_OPT_SIZE = 511;
const static uint16_t VSELR_CI0_DIV_NUM = 2;

// weight5HD
constexpr static uint16_t WEIGHT_5HD_SYNC_MODE = 2;
constexpr static uint16_t WEIGHT_5HD_SYNC_ID_BASE = 9;
constexpr static uint16_t WEIGHT_5HD_BARRIER_ID = 8;
constexpr static uint16_t WEIGHT_5HD_EVENT_ID_NUM = 2;
constexpr static uint64_t WEIGHT_5HD_ADDR_HALF_LIST_SIZE = 8;
constexpr static uint64_t WEIGHT_5HD_ADDR_LIST_SIZE = 16;
constexpr static uint16_t WEIGHT_5HD_DST_REP_STRIDE_8 = 8;
constexpr static uint16_t WEIGHT_5HD_DST_REP_STRIDE_16 = 16;
constexpr static uint16_t WEIGHT_5HD_DST_REP_STRIDE_32 = 32;
constexpr static uint16_t WEIGHT_5HD_REPEAT_MAX = 255;

// Load3d parameters offset
const static uint8_t MSTEP_OFFSET = 16;
const static uint8_t POSM_OFFSET = 48;
const static uint8_t POSK_OFFSET = 32;
const static uint8_t STRIDEH_OFFSET = 6;
const static uint8_t KERNELW_OFFSET = 12;
const static uint8_t KERNELH_OFFSET = 20;
const static uint8_t KERNELW_HIGHEST_BIT_OFFSET = 36;
const static uint8_t KERNELH_HIGHEST_BIT_OFFSET = 37;
const static uint8_t DILATIONW_OFFSET = 28;
const static uint8_t DILATIONH_OFFSET = 36;
const static uint8_t CIN_OFFSET = 48;

// Load2dv2 parameters offset
const static uint8_t DST_STRIDE_OFFSET = 16;
const static uint8_t K_START_OFFSET = 16;
const static uint8_t M_STEP_OFFSET = 32;
const static uint8_t K_STEP_OFFSET = 40;

// parameters mask value
const static uint64_t MASK_16 = 0xffff;
const static uint64_t MASK_8 = 0xff;
const static uint64_t MASK_6 = 0x3f;
const static uint64_t NINTH_BIT_MASK = 0x100;

// Dn2NzParam's max nValue
const static uint16_t N_VALUE_MAX = 65535;

constexpr uint64_t ND2NZ_SRC_DVALUE_MAX = 65535;

const static uint64_t DEQ_SCALAR_ONE = 1065353216;
static constexpr IsResetLoad3dConfig CONV_LOAD3DV2_DEFAULT_CONFIG = {false, false};

// fixed point - fixed shift value len
const static uint8_t FIX_SHIFT_VAL_LEN_A16W16 = 58;

constexpr FixpipeConfig CFG_COLUMN_MAJOR_FIXED_POINT = {CO2Layout::COLUMN_MAJOR, false,
#if defined(__DAV_35_FAMILY__)
                                                        true
#endif
};
constexpr FixpipeConfig CFG_ROW_MAJOR_FIXED_POINT = {CO2Layout::ROW_MAJOR, false,
#if defined(__DAV_35_FAMILY__)
                                                     true
#endif
};
constexpr FixpipeConfig CFG_ROW_MAJOR_UB = {CO2Layout::ROW_MAJOR, true};

#if defined(__DAV_35_FAMILY__) || (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162))
#define ASCEND_IS_AIC_CONV constexpr(true)
#define ASCEND_IS_AIV_CONV constexpr(true)
#else
#define ASCEND_IS_AIC_CONV ASCEND_IS_AIC
#define ASCEND_IS_AIV_CONV ASCEND_IS_AIV
#endif

// unit flag mode
constexpr uint8_t UNIT_FLAG_DISABLE = 0;
constexpr uint8_t UNIT_FLAG_RESERVED = 1;
// Enable MAD to be writable or fixpipe readable,
// and write/read can still be done after completion.
constexpr uint8_t UNIT_FLAG_ENABLE_ONLY = 2;
// Enable MAD to be writable or fixpipe readable,
// and flip the read-write status after writing/reading ends.
constexpr uint8_t UNIT_FLAG_ENABLE_WITH_FLIP = 3;

static __aicore__ inline uint64_t AlignB(uint64_t a, uint64_t b) { return ((a + b - 1) / b) * b; }

static __aicore__ inline uint64_t CeilDiv(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

struct ASWTBlockIndex {
    uint64_t mBlock;
    uint32_t nBlock;
};

// Decode a packed ASWT task into logical M/N blocks; the caller may flatten batch into M.
// Block counts and windowSize must be positive, and taskIdx must be below mBlocks * nBlocks.
static __aicore__ inline ASWTBlockIndex CalcASWTBlockIndex(uint64_t taskIdx, uint64_t mBlocks, uint32_t nBlocks,
                                                           uint32_t windowSize)
{
    // Bound the initial window even when the caller has not clamped it on the host.
    windowSize = mBlocks < windowSize ? static_cast<uint32_t>(mBlocks) : windowSize;
    uint64_t fullWindowTasks = static_cast<uint64_t>(windowSize) * nBlocks;
    uint64_t windowIdx = taskIdx / fullWindowTasks;
    uint64_t windowMStart = windowIdx * windowSize;
    uint64_t remainM = mBlocks - windowMStart;
    // Keep full-window strides when locating the window; only its local M extent shrinks at the tail.
    uint32_t curWindowM = remainM < windowSize ? static_cast<uint32_t>(remainM) : windowSize;
    uint64_t taskInWindow = taskIdx - windowIdx * fullWindowTasks;
    uint32_t nOrder = static_cast<uint32_t>(taskInWindow / curWindowM);
    uint32_t mOrder = static_cast<uint32_t>(taskInWindow % curWindowM);
    // M varies first inside a window, and adjacent windows traverse N in opposite directions.
    uint32_t nBlock = (windowIdx & 1) == 0 ? nOrder : nBlocks - 1 - nOrder;
    return {windowMStart + mOrder, nBlock};
}

enum class QuantModeType : std::uint8_t { NO_QUANT = 0, SCALAR_QUANT, VECTOR_QUANT };

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
struct MappingMode {
    QuantMode_t quantMode;
    pre_quant_t preQuantMode;
};

const MappingMode mappingTable[] = {
    {QuantMode_t::VREQ8, pre_quant_t::REQS8_Vector},
    {QuantMode_t::REQ8, pre_quant_t::REQS8_Scalar},
    {QuantMode_t::VDEQF16, pre_quant_t::DEQF16_Vector},
    {QuantMode_t::DEQF16, pre_quant_t::DEQF16_Scalar},
};

__aicore__ inline pre_quant_t MapQuantModeToPreQuant(QuantMode_t quantMode)
{
    for (const auto& entry : mappingTable) {
        if (entry.quantMode == quantMode) {
            return entry.preQuantMode;
        }
    }
    return pre_quant_t::No_Quant;
}
#endif

} // namespace conv

#endif // CONV_UTIL_H
