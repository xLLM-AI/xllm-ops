// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include <stdexcept>
#include <vector>

#include "adv_api/conv/conv3d/conv3d_tiling.h"
namespace {
using Tile = AscendC::tiling::TConv3DApiTiling;
Tile build_tile(int c, int h, int w) {
  using namespace ConvCommonApi;
  auto p =
      platform_ascendc::PlatformAscendCManager::GetInstance("Ascend910_9382");
  if (!p) throw std::runtime_error("Missing A3 platform data");

  Conv3dTilingApi::Conv3dTiling op(*p);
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
  if (rc) throw std::runtime_error("Conv3D tiling failed");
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
  // 160x160 L0 tile, two 16-channel blocks resident in L1.
  t.mL0 = t.nL0 = t.mAL1 = t.nBL1 = 160;
  t.kL0 = 96;
  t.kAL1 = t.kAL1Tail = t.kBL1 = t.kBL1Tail = 288;
  t.kBL1DivK0 = t.kBL1TailDivK0 = 18;
  t.nBL1DivnL0 = t.mAL1DivmL0 = 1;
  t.cin1InAL1 = t.cin1InAL1Tail = 2;
  t.nL0xk0 = 160 * 16;
  t.kL0xorgCoAlignN0 = 96 * c;
  t.pBufferFlag = 27;
  t.bl1BypassFlag = 0;
  return t;
}
}  // namespace

// RunOpApi may read the descriptor after the Python call has returned.
const void* xvae_tile(int c, int h, int w) {
  static const std::vector<Tile> tiles = [] {
    std::vector<Tile> result;
    result.reserve(16);
    // Local tiles after the first spatial upsample, before convolution padding.
    for (int rows : {17, 12, 11})
      for (int width : {15, 30}) {
        if (width == 30 && rows != 17) continue;
        for (int ch : {320, 160})
          for (int pad : {2, 4})
            result.emplace_back(build_tile(
                ch, rows * (1280 / ch) + pad, width * (1280 / ch) + pad));
      }
    return result;
  }();
  for (const auto& tile : tiles) {
    if (tile.orgCi == c && tile.orgHi == h && tile.orgWi == w) return &tile;
  }
  throw std::invalid_argument("Unsupported packed convolution geometry");
}
