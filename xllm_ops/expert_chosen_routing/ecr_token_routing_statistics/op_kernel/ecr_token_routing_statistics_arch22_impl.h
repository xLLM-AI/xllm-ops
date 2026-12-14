/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

#include "kernel_operator.h"

namespace {

constexpr uint32_t kVlF32 = 64;
constexpr uint32_t kMaxExperts = 64;
constexpr uint32_t kMaxBatch = 32;
constexpr uint32_t kTokenTile = 4096;
constexpr uint32_t kMaskBytes = kTokenTile / 8;

// Each dependency is issued and consumed locally; no event remains outstanding.
template <AscendC::HardEvent Event>
__aicore__ inline void SyncEvent() {
  AscendC::SetFlag<Event>(EVENT_ID0);
  AscendC::WaitFlag<Event>(EVENT_ID0);
}

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) {
  return a < b ? a : b;
}

__aicore__ inline uint32_t CeilDiv(uint32_t a, uint32_t b) {
  return b == 0 ? 0 : (a + b - 1) / b;
}

template <typename T>
__aicore__ inline void CopyIntoUb(const AscendC::LocalTensor<T>& dst,
                                  const AscendC::GlobalTensor<T>& src,
                                  uint32_t off,
                                  uint32_t count) {
  AscendC::DataCopyExtParams params;
  params.blockCount = 1;
  params.blockLen = count * sizeof(T);
  params.srcStride = 0;
  params.dstStride = 0;
  params.rsv = 0;
  AscendC::DataCopyPadExtParams<T> pad;
  pad.isPad = false;
  pad.leftPadding = 0;
  pad.rightPadding = 0;
  pad.paddingValue = 0;
  AscendC::DataCopyPad(dst, src[off], params, pad);
}

template <typename T>
__aicore__ inline void CopyOutOfUb(const AscendC::GlobalTensor<T>& dst,
                                   const AscendC::LocalTensor<T>& src,
                                   uint32_t count) {
  AscendC::DataCopyExtParams params;
  params.blockCount = 1;
  params.blockLen = count * sizeof(T);
  params.srcStride = 0;
  params.dstStride = 0;
  params.rsv = 0;
  AscendC::DataCopyPad(dst, src, params);
}

// Per-token selection: p > tau, or p == tau with a sample-local index (ramp)
// not past tau_idx.  Accumulated into sum/cnt, one 4096-lane tile at a time.
template <typename Tiling>
__aicore__ inline void StatisticsImpl(GM_ADDR prob,
                                      GM_ADDR tau_val,
                                      GM_ADDR tau_idx,
                                      GM_ADDR sums,
                                      GM_ADDR cnts,
                                      const Tiling& t) {
  const uint32_t s = t.s;
  const uint32_t experts = t.e;
  const uint32_t batch = t.b;
  const uint32_t total_tasks = t.total_tasks;
  const uint32_t core_num = AscendC::GetBlockNum();
  const uint32_t block_idx = AscendC::GetBlockIdx();
  const uint32_t tau_count = experts * batch;

  AscendC::GlobalTensor<float> prob_gt;
  prob_gt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(prob));
  AscendC::GlobalTensor<float> tau_val_gt;
  tau_val_gt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tau_val));
  AscendC::GlobalTensor<int32_t> tau_idx_gt;
  tau_idx_gt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tau_idx));
  AscendC::GlobalTensor<float> sums_gt;
  sums_gt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sums));
  AscendC::GlobalTensor<float> cnts_gt;
  cnts_gt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cnts));

  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> tv_buf;
  AscendC::TBuf<AscendC::TPosition::VECCALC> ti_buf;
  AscendC::TBuf<AscendC::TPosition::VECCALC> ramp_buf;
  AscendC::TBuf<AscendC::TPosition::VECCALC> p_buf;
  AscendC::TBuf<AscendC::TPosition::VECCALC> sum_buf;
  AscendC::TBuf<AscendC::TPosition::VECCALC> cnt_buf;
  AscendC::TBuf<AscendC::TPosition::VECCALC> mask_buf;
  AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_buf;
  pipe.InitBuffer(tv_buf, kMaxExperts * kMaxBatch * sizeof(float));
  pipe.InitBuffer(ti_buf, kMaxExperts * kMaxBatch * sizeof(int32_t));
  pipe.InitBuffer(ramp_buf, kTokenTile * sizeof(float));
  pipe.InitBuffer(p_buf, kTokenTile * sizeof(float));
  pipe.InitBuffer(sum_buf, kTokenTile * sizeof(float));
  pipe.InitBuffer(cnt_buf, kTokenTile * sizeof(float));
  pipe.InitBuffer(mask_buf, 3 * kMaskBytes);
  pipe.InitBuffer(tmp_buf, 5 * kTokenTile * sizeof(float));
  AscendC::LocalTensor<float> ub_tau_val = tv_buf.Get<float>();
  AscendC::LocalTensor<int32_t> ub_tau_idx = ti_buf.Get<int32_t>();
  AscendC::LocalTensor<float> ub_ramp = ramp_buf.Get<float>();
  AscendC::LocalTensor<float> ub_p = p_buf.Get<float>();
  AscendC::LocalTensor<float> ub_sum = sum_buf.Get<float>();
  AscendC::LocalTensor<float> ub_cnt = cnt_buf.Get<float>();
  AscendC::LocalTensor<uint8_t> ub_mask = mask_buf.Get<uint8_t>();
  AscendC::LocalTensor<uint8_t> ub_mask_eq = ub_mask[kMaskBytes];
  AscendC::LocalTensor<uint8_t> ub_mask_le = ub_mask[2 * kMaskBytes];
  // keep lives in ub_eq, weighted prob in ub_le; both are dead after one expert.
  AscendC::LocalTensor<float> ub_gt = tmp_buf.Get<float>();
  AscendC::LocalTensor<float> ub_eq = ub_gt[kTokenTile];
  AscendC::LocalTensor<float> ub_le = ub_gt[2 * kTokenTile];
  AscendC::LocalTensor<float> ub_one = ub_gt[3 * kTokenTile];
  AscendC::LocalTensor<float> ub_zero = ub_gt[4 * kTokenTile];

  CopyIntoUb(ub_tau_val, tau_val_gt, 0, tau_count);
  CopyIntoUb(ub_tau_idx, tau_idx_gt, 0, tau_count);
  SyncEvent<AscendC::HardEvent::MTE2_S>();
  for (uint32_t i = 0; i < kTokenTile; ++i) {
    ub_ramp.SetValue(i, static_cast<float>(static_cast<int32_t>(i)));
  }
  // Lanes past the copied range are masked out below; zero the scratch so the
  // multiply never sees stale/undefined bytes.
  AscendC::Duplicate(ub_p, 0.0f, static_cast<int32_t>(kTokenTile));
  SyncEvent<AscendC::HardEvent::S_V>();
  AscendC::Duplicate(ub_one, 1.0f, static_cast<int32_t>(kTokenTile));
  AscendC::Duplicate(ub_zero, 0.0f, static_cast<int32_t>(kTokenTile));
  AscendC::PipeBarrier<PIPE_V>();

  for (uint32_t task = block_idx; task < total_tasks; task += core_num) {
    uint32_t sample = 0;
    bool found = false;
    for (uint32_t b = 0; b < batch; ++b) {
      const uint32_t tiles = CeilDiv(t.seq_len[b], kTokenTile);
      if (task >= t.task_base[b] && task < t.task_base[b] + tiles) {
        sample = b;
        found = true;
        break;
      }
    }
    if (!found) {
      continue;
    }

    const uint32_t len = t.seq_len[sample];
    const uint32_t base = t.seq_base[sample];
    const uint32_t tile_local = (task - t.task_base[sample]) * kTokenTile;
    if (tile_local >= len) {
      continue;
    }
    const uint32_t count = MinU32(kTokenTile, len - tile_local);
    const uint32_t tok_start = base + tile_local;

    AscendC::Duplicate(ub_sum, 0.0f, static_cast<int32_t>(count));
    AscendC::Duplicate(ub_cnt, 0.0f, static_cast<int32_t>(count));

    for (uint32_t e = 0; e < experts; ++e) {
      const uint32_t tau_pos = e * batch + sample;
      const float threshold = ub_tau_val.GetValue(tau_pos);
      const int32_t threshold_idx = ub_tau_idx.GetValue(tau_pos);
      const float idx_limit =
          static_cast<float>(threshold_idx - static_cast<int32_t>(tile_local));

      AscendC::GlobalTensor<float> row_gt =
          prob_gt[static_cast<uint64_t>(e) * s + tok_start];
      CopyIntoUb(ub_p, row_gt, 0, count);
      SyncEvent<AscendC::HardEvent::MTE2_V>();

      AscendC::Compares(ub_mask, ub_p, threshold, AscendC::CMPMODE::GT,
                        static_cast<int32_t>(kTokenTile));
      AscendC::Compares(ub_mask_eq, ub_p, threshold, AscendC::CMPMODE::EQ,
                        static_cast<int32_t>(kTokenTile));
      AscendC::Compares(ub_mask_le, ub_ramp, idx_limit, AscendC::CMPMODE::LE,
                        static_cast<int32_t>(kTokenTile));
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Select(ub_gt, ub_mask, ub_one, ub_zero,
                      AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
                      static_cast<int32_t>(kTokenTile));
      AscendC::Select(ub_eq, ub_mask_eq, ub_one, ub_zero,
                      AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
                      static_cast<int32_t>(kTokenTile));
      AscendC::Select(ub_le, ub_mask_le, ub_one, ub_zero,
                      AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
                      static_cast<int32_t>(kTokenTile));
      AscendC::PipeBarrier<PIPE_V>();
      // keep = (p > tau) + (p == tau) * (ramp <= idx_limit)
      AscendC::Mul(ub_eq, ub_eq, ub_le, static_cast<int32_t>(kTokenTile));
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Add(ub_eq, ub_eq, ub_gt, static_cast<int32_t>(kTokenTile));
      AscendC::PipeBarrier<PIPE_V>();
      if (count < kTokenTile) {
        // Tail tile: drop lanes past `count` so neither sum nor cnt picks up
        // lanes the DMA did not fill.
        AscendC::Compares(ub_mask, ub_ramp,
                          static_cast<float>(static_cast<int32_t>(count)) -
                              0.5f,
                          AscendC::CMPMODE::LT,
                          static_cast<int32_t>(kTokenTile));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(ub_eq, ub_mask, ub_eq, ub_zero,
                        AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
                        static_cast<int32_t>(kTokenTile));
        AscendC::PipeBarrier<PIPE_V>();
      }
      AscendC::Mul(ub_le, ub_p, ub_eq, static_cast<int32_t>(kTokenTile));
      AscendC::Add(ub_sum, ub_sum, ub_le, static_cast<int32_t>(kTokenTile));
      AscendC::Add(ub_cnt, ub_cnt, ub_eq, static_cast<int32_t>(kTokenTile));
      AscendC::PipeBarrier<PIPE_V>();
      // Protect ub_p from the next DMA overwrite, including the next task.
      SyncEvent<AscendC::HardEvent::V_MTE2>();
    }
    SyncEvent<AscendC::HardEvent::V_MTE3>();

    CopyOutOfUb(sums_gt[tok_start], ub_sum, count);
    CopyOutOfUb(cnts_gt[tok_start], ub_cnt, count);
    // Output DMA must finish before the next task zeroes sum/cnt.
    SyncEvent<AscendC::HardEvent::MTE3_V>();
  }
}

}  // namespace

extern "C" __global__ __aicore__ void ecr_token_routing_statistics(
    GM_ADDR prob,
    GM_ADDR tau_val,
    GM_ADDR tau_idx,
    GM_ADDR sums,
    GM_ADDR cnts,
    GM_ADDR workspace,
    GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(t, tiling);
  (void)workspace;
  StatisticsImpl(prob, tau_val, tau_idx, sums, cnts, t);
}
