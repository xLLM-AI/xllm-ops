/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "kernel_operator.h"

namespace LaserInput {
#ifdef __DAV_C220_VEC__
// Each AIV owns disjoint [64,128] tiles. Input and output slots alternate
// independently of the FP32 scaling buffer, which is used only by PIPE_V.
template <bool IsValue>
__aicore__ inline void Prepare(__gm__ uint8_t* input, __gm__ uint8_t* output,
                               int32_t batch, int32_t heads, int32_t rows, int32_t padded,
                               float scale = 1.0f / 256.0f)
{
    using namespace AscendC;
    constexpr int32_t tile = 64;
    constexpr int32_t width = 128;
    constexpr int32_t size = tile * width;
    constexpr int32_t bytes = size * 2;
    GlobalTensor<bfloat16_t> src;
    GlobalTensor<uint16_t> dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output));
    LocalTensor<float> fp32(TPosition::VECCALC, 4 * bytes, size);
    LocalTensor<half> fp16(TPosition::VECCALC, 6 * bytes, size);
    const int32_t tiles = padded / tile;
    const int64_t count = static_cast<int64_t>(batch) * heads * tiles;
    const int32_t step = get_block_num() * 2;
    int32_t slot = 0;
    for (int64_t i = get_block_idx() * 2 + get_subblockid(); i < count; i += step) {
        const int64_t bh = i / tiles;
        const int32_t row = (i % tiles) * tile;
        const int32_t valid = rows <= row ? 0 : (rows - row < tile ? rows - row : tile);
        LocalTensor<bfloat16_t> in(TPosition::VECCALC, slot * bytes, size);
        LocalTensor<uint16_t> out(TPosition::VECCALC, (2 + slot) * bytes, size);
        const auto event = slot == 0 ? EVENT_ID0 : EVENT_ID1;
        if (i >= 2 * step) {
            wait_flag(PIPE_V, PIPE_MTE2, event);
        }
        if (valid > 0) {
            const int64_t first = ((bh / heads * rows + row) * heads + bh % heads) * width;
            if (heads == 1) {
                DataCopy(in, src[first], valid * width);
            } else if (heads - 1 <= UINT16_MAX / 8) {
                DataCopy(in, src[first], DataCopyParams{static_cast<uint16_t>(valid), 8,
                                                       static_cast<uint16_t>((heads - 1) * 8), 0});
            } else {
                // DataCopyParams expresses the source gap in uint16_t blocks.
                for (int32_t r = 0; r < valid; ++r) {
                    DataCopy(in[r * width], src[first + static_cast<int64_t>(r) * heads * width], width);
                }
            }
            set_flag(PIPE_MTE2, PIPE_V, event);
            wait_flag(PIPE_MTE2, PIPE_V, event);
        }
        if (i >= 2 * step) {
            wait_flag(PIPE_MTE3, PIPE_V, event);
        }
        if (valid > 0) {
            const int32_t elements = valid * width;
            Cast(fp32, in, RoundMode::CAST_NONE, elements);
            pipe_barrier(PIPE_V);
            Muls(fp32, fp32, scale, elements);
            pipe_barrier(PIPE_V);
            if constexpr (IsValue) {
                Cast(fp16, fp32, RoundMode::CAST_RINT, elements);
            } else {
                Cast(out.ReinterpretCast<bfloat16_t>(), fp32, RoundMode::CAST_RINT, elements);
            }
        }
        if (valid < tile) {
            auto data = IsValue ? fp16 : out.ReinterpretCast<half>();
            Duplicate(data[valid * width], static_cast<half>(0), (tile - valid) * width);
        }
        if constexpr (IsValue) {
            // [S/16, 16, D/16, 16] -> [S/16, D/16, 16, 16].
            pipe_barrier(PIPE_V);
            for (int32_t start = 0; start < size; start += 16 * width) {
                Copy(out.ReinterpretCast<half>()[start], fp16[start], width, 16,
                     CopyRepeatParams{16, 1, 1, 8});
            }
        }
        if (i + 2 * step < count) {
            set_flag(PIPE_V, PIPE_MTE2, event);
        }
        set_flag(PIPE_V, PIPE_MTE3, event);
        wait_flag(PIPE_V, PIPE_MTE3, event);
        DataCopy(dst[i * size], out, size);
        if (i + 2 * step < count) {
            set_flag(PIPE_MTE3, PIPE_V, event);
        }
        slot ^= 1;
    }
    pipe_barrier(PIPE_ALL);
}
#endif
}  // namespace LaserInput
