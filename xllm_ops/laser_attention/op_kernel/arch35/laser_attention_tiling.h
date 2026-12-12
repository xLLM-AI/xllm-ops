/**
 * LaserAttention Ascend950 (arch35) tiling struct, shared by host and device.
 * Plain POD: no __aicore__ / __gm__ qualifiers, no bool / enum / bitfield / long.
 * A5 uses its own tiling key (3510) so the A2/A3 LaserAttentionTilingData
 * layout stays untouched.
 */
#ifndef LASER_ATTENTION_ARCH35_TILING_H
#define LASER_ATTENTION_ARCH35_TILING_H

#include <cstdint>
#include <cstddef>

#define LA_TILING_VERSION 2u

// dtype encoding carried in tiling; enum is not allowed here
#define LA_DTYPE_BF16 0u
#define LA_DTYPE_FP16 1u
// attention_out encodings
#define LA_OUT_FP32 0u
#define LA_OUT_BF16 1u

namespace ops {
namespace laser_attention {
namespace arch35 {

struct LaserAttentionArch35TilingData {
    // Shape and scaling (BNSD layout). GQA: headNum q heads map to kvHeads
    // = headNum / headGroupSize kv heads (q head n -> kv head n / g).
    uint32_t batch;
    uint32_t headNum;        // q heads
    uint32_t kvHeads;        // kv/v heads (== headNum / headGroupSize)
    uint32_t headGroupSize;  // g (1 for MHA)
    uint32_t headDim;        // fixed 128
    uint32_t qSeqlen;        // must be a multiple of 128 on A5
    uint32_t kSeqlen;        // GM rows; A3-truncation semantics in visibleCols
    float scaleValue;
    // Task space: one task = one (batch, q-head, 128-row q tile)
    uint32_t qTileNum;       // qSeqlen / 128
    uint32_t kvTile;         // 128 (fixed)
    uint32_t kvLoops;        // ceil(visibleCols / 128)
    uint32_t taskNum;        // batch * headNum * qTileNum
    uint32_t usedCoreNum;    // min(taskNum, AIC cores)
    uint32_t visibleCols;    // softmax-visible kv columns (pre_tokens tail-mask)
    uint32_t dtype;          // QK dtype: LA_DTYPE_*
    uint32_t vDtype;         // V / P dtype: LA_DTYPE_*
    uint32_t outDtype;       // LA_OUT_*
    uint32_t tilingVersion;
    uint32_t reserved0;
    uint32_t reserved1;
    uint64_t userWsBytes;    // per-core CV staging is static; kept for ABI
};

static_assert(sizeof(LaserAttentionArch35TilingData) == 88, "arch35 tiling ABI size");
static_assert(offsetof(LaserAttentionArch35TilingData, scaleValue) == 28, "arch35 tiling ABI scale");
static_assert(offsetof(LaserAttentionArch35TilingData, visibleCols) == 52, "arch35 tiling ABI visible");
static_assert(offsetof(LaserAttentionArch35TilingData, userWsBytes) == 80, "arch35 tiling ABI ws");

}  // namespace arch35
}  // namespace laser_attention
}  // namespace ops

#endif  // LASER_ATTENTION_ARCH35_TILING_H
