// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#include "xvae_conv_arch35.h"
#else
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
struct ConvTiling {
  Tile tile;
  uint64_t stripes;
};
#endif
extern "C" __global__ __aicore__ void xvae_conv(GM_ADDR input,
                                                GM_ADDR weight,
                                                GM_ADDR bias,
                                                GM_ADDR output,
                                                GM_ADDR workspace,
                                                GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
  if (TILING_KEY_IS(3510)) {
    ConvArch35(input, weight, bias, output, tiling);
  }
#else
  GET_TILING_DATA_WITH_STRUCT(ConvTiling, data, tiling);

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
  if ASCEND_IS_AIC {
    TPipe pipe;
    Conv3dApi::Conv3D<X, W, X, Bias, XvaeConfig> op;
    static_assert(decltype(op)::l0pingpong == XvaeConfig::l0pingpong);
    static_assert(decltype(op)::bl1bypass == XvaeConfig::bl1bypass);
    GlobalTensor<BF> x, w, y;
    GlobalTensor<float> b;
    auto& tile = data.tile;
    const uint32_t stripes = data.stripes;
    const uint32_t frame = GetBlockIdx() / stripes;
    const uint32_t stripe = GetBlockIdx() % stripes;
    // Split the linear output-M range on 16-row fractal boundaries so that
    // short batches balance across cores even when orgWo is not a multiple
    // of the L0 tile width.
    const uint32_t totalM = tile.orgHoxWo;
    const uint32_t totalFrac = (totalM + 15) / 16;
    const uint32_t baseFrac = totalFrac / stripes;
    const uint32_t extraFrac = totalFrac % stripes;
    const uint32_t fracStart =
        stripe * baseFrac + (stripe < extraFrac ? stripe : extraFrac);
    const uint32_t fracLen = baseFrac + (stripe < extraFrac ? 1 : 0);
    const uint32_t begin = fracStart * 16 < totalM ? fracStart * 16 : totalM;
    const uint32_t end = (fracStart + fracLen) * 16 < totalM
                             ? (fracStart + fracLen) * 16
                             : totalM;
    // NDC1HWC0 keeps the full plane stride. M-blocks may start mid-row, so
    // the input base is rounded down to the containing input row.
    x.SetGlobalBuffer((__gm__ BF*)input + frame * tile.orgCi * tile.orgHixWi +
                      (begin / tile.orgWo) * tile.orgWi * 16);
    w.SetGlobalBuffer((__gm__ BF*)weight);
    b.SetGlobalBuffer((__gm__ float*)bias);
    y.SetGlobalBuffer((__gm__ BF*)output + frame * tile.orgCo * tile.orgHoxWo +
                      begin * 16);
    // Conv3D::Init reads the current pipe via GetTPipePtr(). Keep the
    // binding explicit on A3 when the tiling comes from the ACLNN kernel.
    if (GetTPipePtr() != &pipe) return;
    op.Init(&tile);
    op.SetInput(x);
    op.SetWeight(w);
    op.SetBias(b);
    op.SetSingleOutputShape(tile.orgCo, 1, end - begin);
    op.SetInputStartPosition(0, begin);
    op.IterateAll(y);
    op.End();
  }
#endif
#endif
}
