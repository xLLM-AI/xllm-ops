/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

#include "../mega_moe_ec_indices.h"
#include "norm_vf.h"
#include "reg_flow.h"

namespace {
namespace ec950 {
// Both products round to BF16 before addition, matching the model's two
// independent scaling operations. Do not fuse the final add with either mul.
CATLASS_DEVICE void mergeRow(AscendC::LocalTensor<bfloat16_t> left,
                             AscendC::LocalTensor<bfloat16_t> right,
                             AscendC::LocalTensor<bfloat16_t> out,
                             float routedScale, float gate) {
  using namespace AscendC;
  constexpr uint32_t lanes = 256U / sizeof(float);
  static_assert(modelDim % lanes == 0 && modelDim / lanes <= 65535U);
  auto l = reinterpret_cast<__ubuf__ bfloat16_t*>(left.GetPhyAddr());
  auto r = reinterpret_cast<__ubuf__ bfloat16_t*>(right.GetPhyAddr());
  auto dst = reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr());
  uint32_t remaining = modelDim;
  __VEC_SCOPE__ {
    Reg::RegTensor<bfloat16_t> x, y;
    Reg::RegTensor<float> a, b;
    Reg::MaskReg mask;
    for (uint16_t i = 0; i < static_cast<uint16_t>(modelDim / lanes); ++i) {
      mask = Reg::UpdateMask<float>(remaining);
      const uint32_t offset = i * lanes;
      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(
          x, l + offset);
      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(
          y, r + offset);
      Reg::Cast<float, bfloat16_t, kFlowWiden>(a, x, mask);
      Reg::Cast<float, bfloat16_t, kFlowWiden>(b, y, mask);
      Reg::Muls(a, a, routedScale, mask);
      Reg::Muls(b, b, gate, mask);
      Reg::Cast<bfloat16_t, float, kFlowNarrow>(x, a, mask);
      Reg::Cast<bfloat16_t, float, kFlowNarrow>(y, b, mask);
      Reg::Cast<float, bfloat16_t, kFlowWiden>(a, x, mask);
      Reg::Cast<float, bfloat16_t, kFlowWiden>(b, y, mask);
      Reg::Add(a, a, b, mask);
      Reg::Cast<bfloat16_t, float, kFlowNarrow>(x, a, mask);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(
          dst + offset, x, mask);
    }
  }
}

CATLASS_DEVICE void mergeOutputs(GM_ADDR routed, GM_ADDR shared,
                                 GM_ADDR gates, uint32_t rows,
                                 uint32_t workers, float routedScale,
                                 uint32_t batch) {
  using namespace AscendC;
  constexpr uint32_t d = modelDim, bytes = kExpertRowBytes;
  GlobalTensor<bfloat16_t> r, s;
  r.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(routed));
  s.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared));
  LocalTensor<bfloat16_t> input(TPosition::VECIN, 0, 4 * d);
  LocalTensor<bfloat16_t> output(TPosition::VECOUT, 4 * bytes, 2 * d);
  for (uint32_t j = 0; j < 2; ++j) {
    SetFlag<HardEvent::V_MTE2>(j);
    SetFlag<HardEvent::MTE3_V>(j);
  }
  constexpr uint32_t start = 6 * bytes;
  constexpr uint32_t width = ec_dims::kGateWidth;
  constexpr uint32_t maxBatch = 32, lane = maxBatch * width;
  constexpr uint32_t compact = start + 2 * lane;
  static_assert(compact + 128 + 8 * maxBatch <= 108 * 1024);
  GlobalTensor<bfloat16_t> logits;
  logits.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gates));
  LocalTensor<bfloat16_t> raw(TPosition::VECIN, start, lane);
  LocalTensor<bfloat16_t> col(TPosition::VECCALC, compact, 64);
  LocalTensor<float> prob(TPosition::VECCALC, compact + 128, maxBatch);
  LocalTensor<int32_t> offsets(TPosition::VECCALC, compact + 128 + 4 * maxBatch,
                                maxBatch);
  RouteIndices(offsets, int32_t(0), batch);
  PipeBarrier<PIPE_V>();
  Muls(offsets, offsets, int32_t(width * sizeof(bfloat16_t)), batch);
  uint32_t j = 0;
  for (uint32_t i = 0;; ++i) {
    uint32_t row = (GetBlockIdx() + i / batch * workers) * batch + i % batch;
    if (row >= rows) break;
    if (i % batch == 0) {
      // Only column zero of each padded gate logit is consumed.
      const uint32_t n = RouteMin(rows - row, batch);
      PipeBarrier<PIPE_ALL>();
      DataCopy(raw, logits[row * width], n * width);
      SetFlag<HardEvent::MTE2_V>(0);
      WaitFlag<HardEvent::MTE2_V>(0);
      Gather(col, raw, offsets.ReinterpretCast<uint32_t>(), 0, n);
      PipeBarrier<PIPE_V>();
      gateSigmoid(col, prob, n);
      SetFlag<HardEvent::V_S>(0);
      WaitFlag<HardEvent::V_S>(0);
    }
    const float gate = prob.GetValue(i % batch);
    auto left = input[2 * j * d];
    auto right = input[(2 * j + 1) * d];
    auto out = output[j * d];
    WaitFlag<HardEvent::V_MTE2>(j);
    DataCopy(left, r[row * d], d);
    DataCopy(right, s[row * d], d);
    SetFlag<HardEvent::MTE2_V>(j);
    WaitFlag<HardEvent::MTE2_V>(j);
    WaitFlag<HardEvent::MTE3_V>(j);
    mergeRow(left, right, out, routedScale, gate);
    SetFlag<HardEvent::V_MTE2>(j);
    SetFlag<HardEvent::V_MTE3>(j);
    WaitFlag<HardEvent::V_MTE3>(j);
    DataCopy(r[row * d], out, d);
    SetFlag<HardEvent::MTE3_V>(j);
    PipeBarrier<PIPE_V>();
    j ^= 1;
  }
  for (uint32_t n = 0; n < 2; ++n) {
    WaitFlag<HardEvent::V_MTE2>(n);
    WaitFlag<HardEvent::MTE3_V>(n);
  }
  PipeBarrier<PIPE_ALL>();
}

}  // namespace ec950
}  // namespace
