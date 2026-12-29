// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "xvae_conv_nd_tiling.h"

#include <algorithm>
#include <cstring>

#include "conv3d_v2_tiling_data.h"
#include "register/op_def_registry.h"
#include "xvae_conv_nd_shape.h"
namespace {
using Tile = Ops::NN::Conv3dV2::Conv3DV2TilingDataV2;
static_assert(sizeof(Tile) == 528);
// 950PR, valid 3x3x3, stride and dilation 1, no padding, activation NCDHW.
Tile make_tile(unsigned c, unsigned d, unsigned h, unsigned w) {
  Tile p{};
  const unsigned m = 256, n = 160, k = 48, a = 32;
  p.batch = p.batchDim = p.singleCoreBatch = 1;
  p.orgDo = p.dout = d - 2;  // codespell:ignore dout
  // Head uses only depth and channel partitions. No partial spatial blocks.
  p.doDim = d == xvae_a5::kHeadDepth ? 32 / (c / n) : p.orgDo;
  p.singleCoreDo = (p.orgDo + p.doDim - 1) / p.doDim;
  p.orgHo = p.hout = h - 2;
  p.orgWo = p.wout = w - 2;
  p.orgDi = p.din = d;
  p.orgHi = p.hin = h;
  p.orgWi = p.win = w;
  p.orgHixWi = h * w;
  p.orgCi = p.orgCo = p.singleCoreCi = p.cin = p.cout = c;
  p.singleCoreCo = n;
  p.groups = p.groupDim = 1;
  p.nDim = c / n;
  p.hoDim = 32 / (p.nDim * std::min(8u, p.doDim));
  const auto pixels = p.hout * p.wout;
  const auto span = d == xvae_a5::kHeadDepth ? (pixels + 15) / 16 * 16 : pixels;
  p.singleCoreHo = (span + p.hoDim - 1) / p.hoDim;
  p.kernelD = p.kernelH = p.kernelW = p.kd = p.kh = p.kw = 3;
  p.strideH = p.strideW = p.strideD = 1;
  p.dilationH = p.dilationW = p.dilationD = 1;
  p.kernelHxkernelW = 9;
  p.kernelHxkernelWxkernelD = 27;
  p.unionDataXt = 0x1010303041ULL;  // Load3D, 3x3, unit stride/dilation
  p.hoL0 = p.hoL1 = p.mStep = m;
  p.nL0 = p.nBL1 = n;
  p.kL0 = k;
  p.kAL1 = p.kBL1 = a * 9;
  p.fmapKStride = m / 16;
  p.weightKStride = p.nL1DivBlockSize = p.nStep = n / 16;
  p.kStep = k / 16;
  p.cinOffsetBlockInGM = h * w * a;
  p.coutOffsetBlock = c * 9;
  p.cinBInCore = p.cinBTailInCore = p.cinAInCore = p.cinATailInCore = a;
  const unsigned rows = d == xvae_a5::kHeadDepth
                            ? std::min<unsigned>(h, m / p.wout + 4)
                            : (m + p.wout - 2) / p.wout + 3;
  p.aL1SpaceSize = rows * w * a * 2;
  p.multiNBL1 = p.hasBias = p.biasFullLoadFlag = p.fixpParamsFullLoadFlag = 1;
  p.pBufferFlag = 27;
  return p;
}

}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* ctx) {
  for (size_t i = 0; i < 3; ++i) {
    if (!ctx->GetInputShape(i)) return ge::GRAPH_FAILED;
  }
  if (!ctx->GetOutputShape(0)) return ge::GRAPH_FAILED;
  const auto& x = ctx->GetInputShape(0)->GetStorageShape();
  const auto& y = ctx->GetOutputShape(0)->GetStorageShape();
  if (x.GetDimNum() != 5 || x.GetDim(0) != 1) return ge::GRAPH_FAILED;
  const int64_t c = x.GetDim(1), t = x.GetDim(2), h = x.GetDim(3),
                w = x.GetDim(4);
  if (!xvae_a5::supports_conv(c, t, h, w, t == xvae_a5::kHeadDepth) ||
      ctx->GetInputShape(1)->GetStorageShape() !=
          gert::Shape({3, c / 16, 3, 3, c / 16, 16, 16}) ||
      ctx->GetInputShape(2)->GetStorageShape() != gert::Shape({c}) ||
      y != gert::Shape({1, c, t - 2, h - 2, w - 2}))
    return ge::GRAPH_FAILED;
  XvaeConvNdTilingData data;
  const auto tile = make_tile(c, t, h, w);
  uint32_t raw[132];
  std::memcpy(raw, &tile, sizeof(tile));
  data.set_descriptor(raw);
  ctx->SetBlockDim(tile.doDim * tile.nDim * tile.hoDim);
  ctx->SetTilingKey(0);
  auto* buffer = ctx->GetRawTilingData();
  auto* workspace = ctx->GetWorkspaceSizes(1);
  if (!buffer || buffer->GetCapacity() < data.GetDataSize() || !workspace)
    return ge::GRAPH_FAILED;
  data.SaveToBuffer(buffer->GetData(), buffer->GetCapacity());
  buffer->SetDataSize(data.GetDataSize());
  workspace[0] = 0;
  return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(XvaeConvNd).Tiling(TilingFunc);
}  // namespace optiling
