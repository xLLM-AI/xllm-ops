/**
 * CrossAttention arch35 tiling-constant cache helpers (scheme s1: F1
 * register-cached tiling constants; F3 lives in cross_attention_fusion_kernel.h
 * as a pure BuildKV tail-beat trim).
 *
 * Header-only; included by cross_attention_fusion_kernel.h inside namespace Xllm.
 * No CMake change (not a separate translation unit).
 *
 * History: F3 originally paired the trim with an explicit AIV UB->L1 (MTE3)
 * zero-fill of rows [ceil16(tailRows), 128) of the tail slot plus mode-4
 * cross-core flags 6/22 and AIC tail waits. On-device A/B probes showed the
 * fill -- not the trim -- corrupted results: the MTE3 copy issued at ParseTask
 * time can land after same-slot MTE2 loads of later beats (%4/%2 ring reuse)
 * and zero their valid rows, and no reorder point on the AIV side is ordered
 * against the AIC-side prefetch stream. Trim-only passes 18/18 TTK: stale tail
 * rows are value-safe because softmax masks S columns beyond kvLen to exact
 * zeros (see BuildKV comment in the kernel header). Fill, flags, and waits were
 * removed; probe logs are under implementation/work.
 */
#ifndef CROSS_ATTENTION_TAILFILL_H
#define CROSS_ATTENTION_TAILFILL_H

#include "cross_attention_common.h"

// ---- F1: block-table window (per task, loaded once instead of one __gm__
// scalar GetValue per beat in KVElemBase) ----
constexpr uint32_t CA_BT_WIN = 8; // cached block-table rows per task (kvLoops cap)

// F1: hot-path tiling constants cached out of GM. Loaded once per launch in
// Init; replaces the per-access tiling_ __gm__ reads in KVElemBase / BuildKV /
// Process. Field set is exactly what the edited AIC path touches.
struct CaTilingConst {
    uint32_t totalTaskNum;
    uint32_t usedCoreNum;
    uint32_t kSeg;
    uint32_t maxBlocks;
    uint32_t blockSize;
    uint32_t kvHeads;
    uint32_t headDim;
    uint32_t kvTile;

    __aicore__ inline void Load(const __gm__ CrossAttentionTilingData* t)
    {
        totalTaskNum = t->totalTaskNum;
        usedCoreNum = t->usedCoreNum;
        kSeg = t->kSeg;
        maxBlocks = t->maxNumBlocksPerBatch;
        blockSize = t->blockSize;
        kvHeads = t->kvHeads;
        headDim = t->headDim;
        kvTile = t->kvTile;
    }
};

#endif // CROSS_ATTENTION_TAILFILL_H
