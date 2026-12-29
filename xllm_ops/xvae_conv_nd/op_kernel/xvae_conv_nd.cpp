// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "conv3d_v2_tiling_data.h"
#include "kernel_operator.h"
using Tile = Ops::NN::Conv3dV2::Conv3DV2TilingDataV2;
static_assert(sizeof(Tile) == 528);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#include "arch35/conv3d_v2.h"
using X = ConvType<TPosition::GM, ConvFormat::NCDHW, bfloat16_t>;
using W = ConvType<TPosition::GM, ConvFormat::FRACTAL_Z_3D, bfloat16_t>;
using B = ConvType<TPosition::GM, ConvFormat::ND, bfloat16_t>;
using Scale = ConvType<TPosition::GM, ConvFormat::ND, uint64_t>;
#endif
extern "C" __global__ __aicore__ void xvae_conv_nd(GM_ADDR x,
                                                   GM_ADDR w,
                                                   GM_ADDR b,
                                                   GM_ADDR y,
                                                   GM_ADDR workspace,
                                                   GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
  if ASCEND_IS_AIC {
    GET_TILING_DATA_WITH_STRUCT(Tile, p, tiling);
    const unsigned id = GetBlockIdx();
    // Head partitions depth and output channels. Tail also partitions space.
    const unsigned t = (id / (p.nDim * p.hoDim)) * p.singleCoreDo;
    const unsigned co = (id / p.hoDim % p.nDim) * p.singleCoreCo;
    const unsigned m = (id % p.hoDim) * p.singleCoreHo;
    const unsigned hw = p.hout * p.wout;
    if (t >= p.orgDo || co >= p.cout || m >= hw) return;
    const unsigned depth =
        p.orgDo - t < p.singleCoreDo ? p.orgDo - t : p.singleCoreDo;
    const unsigned count = hw - m < p.singleCoreHo ? hw - m : p.singleCoreHo;
    GlobalTensor<bfloat16_t> src, wt, bias, out;
    src.SetGlobalBuffer((__gm__ bfloat16_t*)x + t * p.hin * p.win);
    wt.SetGlobalBuffer((__gm__ bfloat16_t*)w + co * 16);
    bias.SetGlobalBuffer((__gm__ bfloat16_t*)b + co);
    out.SetGlobalBuffer((__gm__ bfloat16_t*)y + (co * p.orgDo + t) * hw + m);
    Conv3d<X, W, X, B, Scale, Conv3DV2Param<2, 2, 3, 3, 1, 0, 0>> op;
    op.Init(&p);
    op.SetSingleOutputShape(p.singleCoreCo, depth, count, 1);
    op.SetFmapStartPosition(t, m, 0);
    op.SetWeight(wt);
    op.SetBias(bias);
    op.SetFmap(src);
    op.IterateAll(out);
    op.End();
  }
#endif
}
