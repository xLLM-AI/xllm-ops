/**
 * LaserAttention Ascend950 native CV entry. All workspace offsets are
 * relative to the user region; the kernel classes live in the
 * ops::laser_attention::arch35 namespace.
 *
 * Template args come from the build-time dtype macros:
 *   DTYPE_QUERY / DTYPE_VALUE  -> QK dtype and V/P dtype (mixed: bf16/fp16)
 *   DTYPE_ATTENTION_OUT        -> float (uniform) or bfloat16_t (mixed)
 */
#ifndef LASER_ATTENTION_ARCH35_FUSION_HELPER_H
#define LASER_ATTENTION_ARCH35_FUSION_HELPER_H

#include "laser_attention_fusion_kernel.h"

namespace ops {
namespace laser_attention {
namespace arch35 {

template <class TQK, class TV>
__aicore__ inline void CallLaserAttentionArch35Aic(GM_ADDR query, GM_ADDR key, GM_ADDR value,
                                                   const __gm__ LaserAttentionArch35TilingData* tilingDataPtr)
{
    LaAic<TQK, TV> op;
    op.Init(tilingDataPtr, query, key, value);
    op.Process();
}

template <class TV, class TOUT>
__aicore__ inline void CallLaserAttentionArch35Aiv(GM_ADDR attnOut, GM_ADDR lse,
                                                   const __gm__ LaserAttentionArch35TilingData* tilingDataPtr)
{
    LaAiv<TV, TOUT> op;
    op.Init(tilingDataPtr, attnOut, lse);
    op.Process();
}

}  // namespace arch35
}  // namespace laser_attention
}  // namespace ops

#endif  // LASER_ATTENTION_ARCH35_FUSION_HELPER_H
