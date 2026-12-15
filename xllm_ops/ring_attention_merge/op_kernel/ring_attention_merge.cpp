/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#include "kernel_operator.h"
#include "ring_attention_merge_oneshot.h"

namespace {
using RingAttentionMergeImpl::RingMergeOneShot;
constexpr uint32_t kUbBytes = RingAttentionMergeImpl::kUbBytes;
}  // namespace

extern "C" __global__ __aicore__ void ring_attention_merge(
    GM_ADDR partial_out, GM_ADDR row_max, GM_ADDR row_sum, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    if (tilingData.rows == 0 || tilingData.cols == 0 || tilingData.blocks == 0) {
        return;
    }
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, kUbBytes);
    RingMergeOneShot op(
        {partial_out, row_max, row_sum, out, static_cast<int32_t>(tilingData.rows),
         static_cast<int32_t>(tilingData.cols), static_cast<int32_t>(tilingData.blocks)},
        ub.Get<uint8_t>());
    op.Run();
}
