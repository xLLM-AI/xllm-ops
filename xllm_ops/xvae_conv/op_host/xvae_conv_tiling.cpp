// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "xvae_conv_tiling.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "adv_api/conv/conv3d/conv3d_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#if __has_include("conv3d_v2_tiling_data.h")
#include "xvae_conv_tiling_arch35.h"
#endif

namespace optiling {
template <class Data>
static ge::graphStatus SaveTiling(gert::TilingContext* ctx, Data& data) {
  auto* buffer = ctx->GetRawTilingData();
  auto* workspace = ctx->GetWorkspaceSizes(1);
  if (!buffer || buffer->GetCapacity() < data.GetDataSize() || !workspace) {
    return ge::GRAPH_FAILED;
  }
  data.SaveToBuffer(buffer->GetData(), buffer->GetCapacity());
  buffer->SetDataSize(data.GetDataSize());
  workspace[0] = 0;
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext* ctx) {
  if (!ctx->GetInputShape(0) || !ctx->GetInputShape(1) ||
      !ctx->GetInputShape(2) || !ctx->GetOutputShape(0) ||
      !ctx->GetPlatformInfo())
    return ge::GRAPH_FAILED;
  const auto& x = ctx->GetInputShape(0)->GetStorageShape();
  if (x.GetDimNum() != 5) return ge::GRAPH_FAILED;
  platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
  if (platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950) {
#if __has_include("conv3d_v2_tiling_data.h")
    const auto& y = ctx->GetOutputShape(0)->GetStorageShape();
    if (x.GetDim(0) != 1) return ge::GRAPH_FAILED;
    const int64_t c = x.GetDim(1), t = x.GetDim(2), h = x.GetDim(3),
                  w = x.GetDim(4);
    if (!xvae_a5::supports_conv(c, t, h, w, t == xvae_a5::kHeadDepth) ||
        ctx->GetInputShape(1)->GetStorageShape() !=
            gert::Shape({3, c / 16, 3, 3, c / 16, 16, 16}) ||
        ctx->GetInputShape(2)->GetStorageShape() != gert::Shape({c}) ||
        y != gert::Shape({1, c, t - 2, h - 2, w - 2}))
      return ge::GRAPH_FAILED;
    XvaeConvArch35TilingData data;
    const auto tile = xvae_a5::make_tile(c, t, h, w);
    uint32_t raw[132];
    std::memcpy(raw, &tile, sizeof(tile));
    data.set_descriptor(raw);
    ctx->SetBlockDim(tile.doDim * tile.nDim * tile.hoDim);

    ctx->SetTilingKey(3510);
    return SaveTiling(ctx, data);
#else
    return ge::GRAPH_FAILED;
#endif
  }
  XvaeConvTilingData data;
  if (x.GetDim(4) != 16) {
    return ge::GRAPH_FAILED;
  }
  const int64_t c = x.GetDim(1) * 16, h = x.GetDim(2), w = x.GetDim(3);

  const int64_t frames = x.GetDim(0) - 2;
  if ((frames != 24 && frames != 8 && frames != 1) || (c != 160 && c != 320) ||
      h < 3 || w < 3 || h > 276 || w > 244 ||
      ctx->GetInputShape(1)->GetStorageShape().GetShapeSize() != c * c * 27 ||
      ctx->GetInputShape(2)->GetStorageShape().GetShapeSize() != c ||
      ctx->GetOutputShape(0)->GetStorageShape() !=
          gert::Shape({frames, c / 16, h - 2, w - 2, 16})) {
    return ge::GRAPH_FAILED;
  }
  using namespace ConvCommonApi;
  Conv3dTilingApi::Conv3dTiling op(platform);
  op.SetOrgWeightShape(c, 3, 3, 3);
  op.SetOrgInputShape(c, 3, h, w);
  op.SetSingleWeightShape(c, 3, 3, 3);
  op.SetSingleOutputShape(c, 1, (h - 2) * (w - 2));
  op.SetGroups(1);
  op.SetInputType(TPosition::GM, ConvFormat::NDC1HWC0, ConvDtype::BF16);
  op.SetWeightType(TPosition::GM, ConvFormat::FRACTAL_Z_3D, ConvDtype::BF16);
  op.SetBiasType(TPosition::GM, ConvFormat::ND, ConvDtype::FLOAT32);
  op.SetOutputType(TPosition::GM, ConvFormat::NDC1HWC0, ConvDtype::BF16);
  op.SetPadding(0, 0, 0, 0, 0, 0);
  op.SetStride(1, 1, 1);
  op.SetDilation(1, 1, 1);
  AscendC::tiling::TConv3DApiTiling t{};
  int rc = op.GetTiling(t);
  if (rc) {
    return ge::GRAPH_FAILED;
  }
  t.orgCi = t.orgCo = t.singleCoreCo = c;
  t.orgDi = t.kernelD = t.kernelH = t.kernelW = 3;
  t.orgDo = t.singleCoreDo = t.groups = 1;
  t.strideH = t.strideW = t.strideD = 1;
  t.dilationH = t.dilationW = t.dilationD = 1;
  t.orgHi = h;
  t.orgWi = w;
  t.orgHo = h - 2;
  t.orgWo = w - 2;
  t.singleCoreM = t.orgHoxWo = t.orgHo * t.orgWo;
  t.orgHixWi = h * w;
  t.kernelHxkernelW = 9;
  t.cin1xOriHixOriWixk0 = h * w * c;
  t.oriHixOriWixk0 = h * w * 16;
  t.oriWixk0 = w * 16;

  t.cinOpt = t.coutOpt = c;
  t.groupOpt = t.singleCoreGroupOpt = 1;
  const uint64_t alignK = static_cast<uint64_t>(c) * 27;
  const uint64_t wo = static_cast<uint64_t>(w) - 2;
  const uint64_t singleCoreM = static_cast<uint64_t>(h - 2) * wo;
  // Keep one full plane per core for 24 frames. Share shorter batches
  // across the same 24 A3 cube cores by splitting the linear output-M range
  // on 16-row fractal boundaries.
  uint64_t stripes = std::min<uint64_t>(24 / frames, h - 2);
  const uint64_t totalFrac = (singleCoreM + 15) / 16;
  stripes = std::min<uint64_t>(stripes, totalFrac);
  if (stripes == 0) stripes = 1;
  const uint64_t maxCoreM = ((totalFrac + stripes - 1) / stripes) * 16;

  // 160x160 L0 tile with a 96-wide K slice by default. Pick the largest L1
  // K blocking (kAL1 in 144-element channel/kernel groups, kBL1 in
  // 16-channel blocks) that fits next to the other buffers in the 512KB L1.
  // A 480-wide weight ring reduces MTE2 reload pressure the most on A3;
  // fall back to 288 when the activation buffer needs the space.
  constexpr uint32_t kN0 = 160;
  uint32_t kM0 = 160;
  uint32_t kK0 = 96;
  uint32_t kAL1 = 0;
  uint32_t kBL1 = 480;
  bool tuned = false;
  // Single-frame batches have one M block per core, so a finer K0 slice
  // overlaps MTE1/MAC better when two N blocks stream weights. A 192-row
  // tile also removes one weight reload when M exceeds three base tiles.
  if (frames == 1 && c == 320) {
    kK0 = 80;
    kAL1 = 720;
    tuned = true;
  } else if (frames == 1 && c < 320 && maxCoreM > 3 * 160) {
    kM0 = 192;
    kK0 = 80;
    kAL1 = 720;
    tuned = true;
  }
  auto l1Fits = [&](uint64_t kal1, uint64_t kbl1) {
    const uint64_t hoAL1Max = std::min<uint64_t>(kM0, singleCoreM) / wo + 2;
    const uint64_t hiAL1Max =
        std::min<uint64_t>(hoAL1Max - 1 + 3, static_cast<uint64_t>(h));
    const uint64_t al1 = (kal1 / 144) * 16 * hiAL1Max * w * 2;
    const uint64_t bl1 = static_cast<uint64_t>(kN0) * kbl1 * 2;
    const uint64_t aligned = 2 * (((al1 + 31) / 32) * 32) +
                             2 * (((bl1 + 31) / 32) * 32) + 4096;
    return aligned <= 512000;
  };
  if (!tuned || !l1Fits(kAL1, kBL1)) {
    kM0 = 160;
    kK0 = 96;
    const std::pair<uint32_t, uint32_t> candidates[] = {
        {864, 480}, {576, 480}, {864, 288}, {576, 288}, {288, 288}};
    for (const auto& cand : candidates) {
      if (l1Fits(cand.first, cand.second)) {
        kAL1 = cand.first;
        kBL1 = cand.second;
        break;
      }
    }
  }
  t.mL0 = t.mAL1 = kM0;
  t.nL0 = t.nBL1 = kN0;
  t.kL0 = kK0;
  t.kAL1 = kAL1;
  t.kBL1 = kBL1;
  t.pBufferFlag = 27;
  t.bl1BypassFlag = 0;
  t.kAL1Tail = alignK % t.kAL1 ? alignK % t.kAL1 : t.kAL1;
  t.kBL1Tail = alignK % t.kBL1 ? alignK % t.kBL1 : t.kBL1;
  t.kBL1DivK0 = t.kBL1 / 16;
  t.kBL1TailDivK0 = t.kBL1Tail / 16;
  t.cin1InAL1 = t.kAL1 / 144;
  t.cin1InAL1Tail = t.kAL1Tail / 144;
  t.mAL1DivmL0 = t.mAL1 / t.mL0;
  t.nBL1DivnL0 = t.nBL1 / t.nL0;
  t.nL0xk0 = kN0 * 16;
  t.kL0xorgCoAlignN0 = static_cast<uint64_t>(kK0) * c;

  uint32_t raw[78];
  static_assert(sizeof(raw) == sizeof(t));
  std::memcpy(raw, &t, sizeof(t));
  data.set_descriptor(raw);

  data.set_stripes(stripes);
  ctx->SetBlockDim(frames * stripes);
  ctx->SetTilingKey(0);
  return SaveTiling(ctx, data);
}
IMPL_OP_OPTILING(XvaeConv).Tiling(TilingFunc);
}  // namespace optiling
