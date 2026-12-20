/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 在 token 所有者侧转置跨卡槽位，按行计算选中专家的归一化分母与命中数。

#pragma once

#include "mega_moe_ec_indices.h"

namespace {

CATLASS_DEVICE void FinishOwners(GM_ADDR localScores,
                                 GM_ADDR peerSlots,
                                 GM_ADDR slots,
                                 GM_ADDR scales,
                                 uint32_t rows,
                                 uint32_t stride,
                                 uint32_t valid,
                                 uint32_t workers) {
  using namespace AscendC;
  constexpr uint32_t experts = ::mega_moe_ec::kExperts;
  constexpr uint32_t tile = 128;
  constexpr uint32_t block = 32 / sizeof(float);
  constexpr uint32_t blocks = experts / block;
  constexpr uint32_t pitch = tile + block;
  constexpr uint32_t elems = experts * tile;
  constexpr uint32_t bytes = elems * sizeof(float);
  constexpr uint32_t line = tile * sizeof(float);
  constexpr uint32_t sums = 6 * bytes + elems * sizeof(bfloat16_t);
  constexpr uint32_t source = sums + (2 + 2 * block) * line;
  static_assert(source + pitch * experts * sizeof(int32_t) <= 192 * 1024);
  static_assert(experts == 48 && block == 8);

  const uint32_t first = GetBlockIdx() * tile;
  if (first >= rows) return;
  GlobalTensor<bfloat16_t> scores;
  GlobalTensor<int32_t> peers, slotOut;
  GlobalTensor<float> scaleOut;
  scores.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(localScores));
  peers.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(peerSlots));
  slotOut.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots));
  scaleOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales));

  LocalTensor<int32_t> offset(TPosition::VECCALC, 0, elems);
  LocalTensor<int32_t> owned(TPosition::VECOUT, bytes, elems);
  LocalTensor<float> prob(TPosition::VECOUT, 2 * bytes, elems);
  LocalTensor<float> selected(TPosition::VECCALC, 3 * bytes, elems);
  LocalTensor<float> ones(TPosition::VECCALC, 4 * bytes, elems);
  LocalTensor<float> masked(TPosition::VECCALC, 5 * bytes, elems);
  LocalTensor<bfloat16_t> raw(TPosition::VECIN, 6 * bytes, elems);
  LocalTensor<float> hits(TPosition::VECCALC, sums, tile);
  LocalTensor<float> denom(TPosition::VECCALC, sums + line, tile);
  LocalTensor<float> counts(TPosition::VECCALC, sums + 2 * line, tile * block);
  LocalTensor<float> divs(
      TPosition::VECCALC, sums + (2 + block) * line, tile * block);
  LocalTensor<int32_t> src(TPosition::VECIN, source, pitch * experts);

  // A padding block between expert rows avoids a power-of-two UB pitch.
  // A single byte-offset map transposes every [48, tile] slot slice.
  Duplicate(ones, 1.0f, elems);
  RouteIndices(offset, int32_t(0), experts);
  PipeBarrier<PIPE_V>();
  Muls(offset, offset, int32_t(pitch * sizeof(int32_t)), experts);
  for (uint32_t n = 1; n < tile; n *= 2) {
    PipeBarrier<PIPE_V>();
    Adds(
        offset[n * experts], offset, int32_t(n * sizeof(int32_t)), n * experts);
  }

  for (uint32_t begin = first; begin < rows; begin += workers * tile) {
    const uint32_t batch = rows - begin < tile ? rows - begin : tile;
    const uint32_t real =
        begin >= valid ? 0 : (valid - begin < batch ? valid - begin : batch);
    const uint32_t n = real * experts;
    if (real != 0) {
      const uint32_t aligned = (real + block - 1) / block * block;
      DataCopyExtParams copy{experts,
                             aligned * 4,
                             (stride - aligned) * 4,
                             (pitch - aligned) / block,
                             0};
      DataCopyPad(src,
                  peers[begin],
                  copy,
                  DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
      DataCopy(raw, scores[begin * experts], n);
      PipeBarrier<PIPE_ALL>();
      Gather(owned, src, offset.ReinterpretCast<uint32_t>(), 0, n);
      Cast(prob, raw, RoundMode::CAST_NONE, n);
      PipeBarrier<PIPE_V>();
      Muls(prob, prob, -1.0f, n);
      Cast(selected, owned, RoundMode::CAST_NONE, n);
      PipeBarrier<PIPE_V>();
      Exp(prob, prob, n);
      Mins(selected, selected, 1.0f, n);
      PipeBarrier<PIPE_V>();
      Adds(prob, prob, 1.0f, n);
      WholeReduceSum(hits, selected, experts, real, 1, 1, blocks);
      PipeBarrier<PIPE_V>();
      Div(prob, ones, prob, n);
      Sqrt(hits, hits, real);
      PipeBarrier<PIPE_V>();
      Mul(masked, prob, selected, n);
      PipeBarrier<PIPE_V>();
      WholeReduceSum(denom, masked, experts, real, 1, 1, blocks);
      PipeBarrier<PIPE_V>();
      Maxs(denom, denom, 1.0e-9f, real);
      PipeBarrier<PIPE_V>();

      // Broadcast one block per token and reuse it across all six blocks.
      // Only the denominator is masked. Match the framework's FP32
      // division followed by multiplication and a BF16 round trip.
      Brcb(divs, denom, aligned / block, {1, 8});
      Brcb(counts, hits, aligned / block, {1, 8});
      PipeBarrier<PIPE_V>();
      const BinaryRepeatParams broadcast{1, 1, 0, blocks, blocks, 1};
      Div(prob, prob, divs, experts, real, broadcast);
      PipeBarrier<PIPE_V>();
      Mul(prob, prob, counts, experts, real, broadcast);
      PipeBarrier<PIPE_V>();
      Cast(raw, prob, RoundMode::CAST_RINT, n);
      PipeBarrier<PIPE_V>();
      Cast(prob, raw, RoundMode::CAST_NONE, n);
    }
    if (real < batch) {
      Duplicate(owned[n], int32_t(0), (batch - real) * experts);
      Duplicate(prob[n], 0.0f, (batch - real) * experts);
    }
    PipeBarrier<PIPE_ALL>();
    DataCopy(slotOut[begin * experts], owned, batch * experts);
    DataCopy(scaleOut[begin * experts], prob, batch * experts);
    PipeBarrier<PIPE_ALL>();
  }
}

}  // namespace
