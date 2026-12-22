// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "adv_api/kernel_tiling.h"
#include "kernel_operator.h"
using Tile = AscendC::tiling::TConv3DApiTiling;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
#include "adv_api/conv/conv3d/conv3d_api.h"
using namespace AscendC;
struct XvaeConfig : Conv3dApi::Conv3dParam {
  static constexpr int8_t l0pingpong = 3;
  static constexpr int8_t bl1bypass = 0;
  static constexpr int8_t groupConvType = 0;
};
// Bind only our config. This CANN API checks int8 fields against INT8_MAX.
namespace ConvApi {
template <>
constexpr int8_t _get_l0pingpong_value<XvaeConfig>(int8_t) {
  return XvaeConfig::l0pingpong;
}
template <>
constexpr int8_t _get_bl1bypass_value<XvaeConfig>(int8_t) {
  return XvaeConfig::bl1bypass;
}
}  // namespace ConvApi
using BF = bfloat16_t;
using DFormat = ConvCommonApi::ConvFormat;
using X = ConvApi::ConvType<TPosition::GM, DFormat::NDC1HWC0, BF>;
using W = ConvApi::ConvType<TPosition::GM, DFormat::FRACTAL_Z_3D, BF>;
using Bias = ConvApi::ConvType<TPosition::GM, DFormat::ND, float>;
#endif
static_assert(sizeof(Tile) == 312);
extern "C" __global__ __aicore__ void xvae_conv(GM_ADDR input,
                                                GM_ADDR weight,
                                                GM_ADDR bias,
                                                GM_ADDR output,
                                                GM_ADDR workspace,
                                                GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
  GET_TILING_DATA_WITH_STRUCT(Tile, tile, tiling);

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
  if ASCEND_IS_AIC {
    TPipe pipe;
    Conv3dApi::Conv3D<X, W, X, Bias, XvaeConfig> op;
    static_assert(decltype(op)::l0pingpong == XvaeConfig::l0pingpong);
    static_assert(decltype(op)::bl1bypass == XvaeConfig::bl1bypass);
    GlobalTensor<BF> x, w, y;
    GlobalTensor<float> b;
    uint64_t index = GetBlockIdx();
    x.SetGlobalBuffer((__gm__ BF*)input +
                      index * tile.orgCi * tile.orgHi * tile.orgWi);
    w.SetGlobalBuffer((__gm__ BF*)weight);
    b.SetGlobalBuffer((__gm__ float*)bias);
    y.SetGlobalBuffer((__gm__ BF*)output +
                      index * tile.orgCo * tile.orgHo * tile.orgWo);
    // Conv3D::Init reads the current pipe via GetTPipePtr(). Keep the
    // binding explicit on A3 when the tiling comes from the ACLNN kernel.
    if (GetTPipePtr() != &pipe) return;
    op.Init(&tile);
    op.SetInput(x);
    op.SetWeight(w);
    op.SetBias(b);
    op.SetSingleOutputShape(tile.orgCo, 1, tile.orgHo * tile.orgWo);
    op.SetInputStartPosition(0, 0);
    op.IterateAll(y);
    op.End();
  }
#endif
}
