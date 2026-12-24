// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "xvae_conv_tiling.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "adv_api/conv/conv3d/conv3d_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* ctx) {
  const auto* input = ctx->GetInputShape(0);
  if (input == nullptr || ctx->GetPlatformInfo() == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto& x = input->GetStorageShape();
  XvaeConvTilingData data;

  if (x.GetDimNum() != 5 || x.GetDim(4) != 16) {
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
  platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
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
  // 160x160 L0 tile with a 96-wide K slice. Pick the largest L1 K blocking
  // (kAL1 in 144-element channel/kernel groups, kBL1 in 16-channel blocks)
  // that fits next to the other buffers in the 512KB L1. A 480-wide weight
  // ring reduces MTE2 reload pressure the most on A3; fall back to 288 when
  // the activation buffer needs the space.
  constexpr uint32_t kM0 = 160;
  constexpr uint32_t kN0 = 160;
  constexpr uint32_t kK0 = 96;
  t.mL0 = t.mAL1 = kM0;
  t.nL0 = t.nBL1 = kN0;
  t.kL0 = kK0;
  t.pBufferFlag = 27;
  t.bl1BypassFlag = 0;
  const uint64_t alignK = static_cast<uint64_t>(c) * 27;
  const uint64_t wo = static_cast<uint64_t>(w) - 2;
  const uint64_t singleCoreM = static_cast<uint64_t>(h - 2) * wo;
  const uint64_t hoAL1Max = std::min<uint64_t>(kM0, singleCoreM) / wo + 2;
  const uint64_t hiAL1Max = std::min<uint64_t>(hoAL1Max - 1 + 3, h);
  auto l1Fits = [&](uint64_t kal1, uint64_t kbl1) {
    const uint64_t al1 = (kal1 / 144) * 16 * hiAL1Max * w * 2;
    const uint64_t bl1 = static_cast<uint64_t>(kN0) * kbl1 * 2;
    const uint64_t aligned = 2 * (((al1 + 31) / 32) * 32) +
                             2 * (((bl1 + 31) / 32) * 32) + 4096;
    return aligned <= 512000;
  };
  const std::pair<uint32_t, uint32_t> candidates[] = {
      {864, 480}, {576, 480}, {864, 288}, {576, 288}, {288, 288}};
  for (const auto& cand : candidates) {
    if (l1Fits(cand.first, cand.second)) {
      t.kAL1 = cand.first;
      t.kBL1 = cand.second;
      break;
    }
  }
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

  // Keep one full plane per core for 24 frames. Share shorter batches
  // across the same 24 A3 cube cores by splitting output rows.
  const auto stripes = std::min(24 / frames, h - 2);
  data.set_stripes(stripes);
  ctx->SetBlockDim(frames * stripes);
  ctx->SetTilingKey(0);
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
IMPL_OP_OPTILING(XvaeConv).Tiling(TilingFunc);
}  // namespace optiling
