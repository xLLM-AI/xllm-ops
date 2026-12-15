/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once
#if __CCE_AICORE__ == 310
#include "kda_prefill_frontend_a5.h"
#include "kda_prefill_short_a5.h"
#include "kda_prefill_chunk_h_a5.h"
#include "kda_prefill_kkt_inv_a5.h"
#include "kda_prefill_wy_a5.h"
#include "lib/matmul_intf.h"

namespace kda_prefill {
AICORE KDA_ARCH_INLINE void run_pipeline_a5(
    const Args& a, const TilingData& t, GM_ADDR workspace) {
    // Every core validates the same immutable metadata before any publication or barrier.
    if (!ValidMetadata(a, t)) return;
    if (t.batch == 1 && t.tokens > 0 && t.tokens <= 4 && t.heads == 8) {
        RunShortA5(a, t);
        return;
    }
    auto* ws = AscendC::GetUserWorkspace(workspace);
    const Workspace w(t, kA5ChunkSize, true);
#define KDA_F32(name) reinterpret_cast<__gm__ float*>(ws + w.name)
#define KDA_BF16(name) reinterpret_cast<__gm__ bfloat16_t*>(ws + w.name)
#define KDA_FP16(name) reinterpret_cast<__gm__ half*>(ws + w.name)

    const int64_t win_step = a5_stream_window_tokens(t.heads);
    const bool streaming = (t.batch == 1 && t.tokens > win_step);
    // Skip StateIO<false> completely when all active sequences start from zero state!
    bool any_init_state = false;
    bool any_write_state = false;
    for (int64_t b = 0; b < t.batch; ++b) {
        if (a.cu[b] == a.cu[b + 1]) continue;
        if (a.ssm_read[b] >= 0) any_init_state = true;
        if (a.ssm_write[b] >= 0) any_write_state = true;
    }
    if (any_init_state) {
        StateIO<false>(a, t, ws, w);
        pipe_barrier(PIPE_ALL);
    }

    const int64_t total_windows = streaming
        ? (t.tokens + win_step - 1) / win_step
        : 1;
    for (int64_t win_idx = 0; win_idx < total_windows; ++win_idx) {
        const int64_t win_start = streaming ? win_idx * win_step : 0;
        const int64_t win_len = streaming
            ? ((t.tokens - win_start < win_step)
                   ? (t.tokens - win_start)
                   : win_step)
            : t.tokens;
        __gm__ int32_t* win_cu = streaming ? nullptr : a.cu;
        __gm__ float* cur_init = (win_idx & 1) ? KDA_F32(final) : KDA_F32(initial);
        __gm__ float* cur_final = (win_idx & 1) ? KDA_F32(initial) : KDA_F32(final);
        __gm__ int32_t* win_ssm_read = (win_idx == 0) ? a.ssm_read : nullptr;
        __gm__ float* stage4_final = (win_idx + 1 < total_windows || any_write_state)
            ? cur_final : nullptr;

        // Stage 1: High-parallelism C=64 Prepare (4-way sliding window Conv+SiLU+Norm + 4-way Gate)
        PrepareWindowA5(a, t, ws, w, win_start, win_len, streaming);
        Rendezvous();

        // Stage 2: Fused C=64 TF32 Cube KKT+Aqk + Vec Inverse64x64 + coalesced A2 + balanced FP16 Aqk
        mega_kda_prefill_kkt_inv_a5::Run(
            KDA_BF16(q), KDA_BF16(k), KDA_F32(g),
            KDA_F32(beta), KDA_F32(inverse), KDA_FP16(aqk), KDA_F32(h_ws),
            win_cu, t.batch, win_len, t.heads);
        Rendezvous();

        // Stage 3: Async double-buffered Native FP16 Cube WY + 2-way interleaved K_eff/Q_eff/K_rest
        mega_kda_prefill_wy_kda::wy_kda_kernel<128, 64>(
            KDA_BF16(q), KDA_BF16(k), KDA_BF16(value), KDA_F32(g),
            KDA_F32(inverse), KDA_F32(h_ws),
            KDA_F32(u), KDA_FP16(w), KDA_FP16(k_rest), KDA_FP16(q_eff),
            win_cu, t.batch, win_len, win_len, t.heads, t.ffts_addr);
        Rendezvous();

        // Stage 4: Fused Native FP16 Cube C=64 ChunkH + ChunkO (2-way VF + async DMA + zero-state fast path)
        mega_kda_prefill_chunk_h_kda::chunk_h_kda_dispatch_a5(
            KDA_FP16(k_rest), KDA_FP16(w), KDA_F32(u), KDA_F32(g),
            KDA_FP16(q_eff), KDA_FP16(aqk),
            a.output + win_start * t.heads * kHeadDim,
            KDA_F32(h_ws),
            win_cu, t.batch, win_len, win_len, t.heads, t.ffts_addr,
            cur_init, stage4_final, win_ssm_read);
        Rendezvous();
    }

    if (any_write_state) {
        __gm__ float* final_src = (total_windows & 1) ? KDA_F32(final) : KDA_F32(initial);
        StateIOFinalA5(a, t, final_src);
        Rendezvous();
    }
#undef KDA_F32
#undef KDA_BF16
#undef KDA_FP16
}
}  // namespace kda_prefill
#endif  // __CCE_AICORE__ == 310
