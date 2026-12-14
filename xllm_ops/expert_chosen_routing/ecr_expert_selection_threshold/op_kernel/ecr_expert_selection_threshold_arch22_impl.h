/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

#include "kernel_operator.h"

namespace {

constexpr uint32_t kVlF32 = 64;
constexpr uint32_t kCountChunk = 4096;
constexpr uint32_t kMaskBytes = kCountChunk / 8;
constexpr uint32_t kProbUbElems = 8192;
constexpr uint32_t kEqSegmentElems = 4096;
constexpr uint32_t kProbLoBits = 0x00000000u;
constexpr uint32_t kProbHiBits = 0x3F800000u;
constexpr uint32_t kBisectValueIters = 31;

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

__aicore__ inline float BitsToFloat(uint32_t bits) {
  union {
    uint32_t u;
    float f;
  } cvt;
  cvt.u = bits;
  return cvt.f;
}

__aicore__ inline void CopyRowIntoUb(const AscendC::LocalTensor<float>& dst,
                                     const AscendC::GlobalTensor<float>& src,
                                     uint32_t off,
                                     uint32_t count) {
  AscendC::DataCopyExtParams params;
  params.blockCount = 1;
  params.blockLen = count * sizeof(float);
  params.srcStride = 0;
  params.dstStride = 0;
  params.rsv = 0;
  AscendC::DataCopyPadExtParams<float> pad;
  pad.isPad = false;
  pad.leftPadding = 0;
  pad.rightPadding = 0;
  pad.paddingValue = 0.0f;
  AscendC::DataCopyPad(dst, src[off], params, pad);
}

// Count the resident UB elements satisfying `Mode` against a scalar.
// One compare/select/add per chunk; per-element loops were dominated by
// PipeBarrier traffic on this target.  Lanes past `count` are selected away
// (not multiplied), so stale NaN bits left in the tail can never reach the sum.
template <AscendC::CMPMODE Mode>
__aicore__ inline void AccumCmp(AscendC::LocalTensor<float> src,
                                const AscendC::LocalTensor<uint8_t>& mask,
                                const AscendC::LocalTensor<float>& acc,
                                const AscendC::LocalTensor<float>& one,
                                const AscendC::LocalTensor<float>& zero,
                                const AscendC::LocalTensor<float>& tmp,
                                const AscendC::LocalTensor<float>& tmp2,
                                const AscendC::LocalTensor<float>& ramp,
                                float thr,
                                uint32_t count) {
  for (uint32_t off = 0; off < count; off += kCountChunk) {
    const uint32_t n = MinU32(kCountChunk, count - off);
    AscendC::Compares(mask, src[off], thr, Mode,
                      static_cast<int32_t>(kCountChunk));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Select(tmp, mask, one, zero,
                    AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
                    static_cast<int32_t>(kCountChunk));
    AscendC::PipeBarrier<PIPE_V>();
    if (n < kCountChunk) {
      AscendC::Compares(mask, ramp,
                        static_cast<float>(static_cast<int32_t>(n)) - 0.5f,
                        AscendC::CMPMODE::LT, static_cast<int32_t>(kCountChunk));
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Select(tmp2, mask, tmp, zero,
                      AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
                      static_cast<int32_t>(kCountChunk));
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Add(acc, acc, tmp2, static_cast<int32_t>(kCountChunk));
    } else {
      AscendC::Add(acc, acc, tmp, static_cast<int32_t>(kCountChunk));
    }
    AscendC::PipeBarrier<PIPE_V>();
  }
}

__aicore__ inline float ReduceAcc(const AscendC::LocalTensor<float>& acc) {
  for (uint32_t w = kCountChunk; w > kVlF32; w >>= 1) {
    AscendC::Add(acc, acc, acc[w >> 1], static_cast<int32_t>(w >> 1));
    AscendC::PipeBarrier<PIPE_V>();
  }
  SyncEvent<AscendC::HardEvent::V_S>();
  float total = 0.0f;
  for (uint32_t i = 0; i < kVlF32; ++i) {
    total += acc.GetValue(i);
  }
  return total;
}

template <AscendC::CMPMODE Mode>
__aicore__ inline uint32_t CountCmp(
    const AscendC::GlobalTensor<float>& row_gt,
    const AscendC::LocalTensor<float>& ub_prob,
    const AscendC::LocalTensor<uint8_t>& ub_mask,
    const AscendC::LocalTensor<float>& ub_acc,
    const AscendC::LocalTensor<float>& ub_one,
    const AscendC::LocalTensor<float>& ub_zero,
    const AscendC::LocalTensor<float>& ub_tmp,
    const AscendC::LocalTensor<float>& ub_tmp2,
    const AscendC::LocalTensor<float>& ub_ramp,
    float thr,
    uint32_t eff_len,
    bool resident) {
  uint32_t total = 0;
  AscendC::Duplicate(ub_acc, 0.0f, static_cast<int32_t>(kCountChunk));
  AscendC::PipeBarrier<PIPE_V>();
  for (uint32_t off = 0; off < eff_len; off += kProbUbElems) {
    const uint32_t cnt = MinU32(kProbUbElems, eff_len - off);
    uint32_t ub_off = off;
    if (!resident) {
      CopyRowIntoUb(ub_prob, row_gt, off, cnt);
      SyncEvent<AscendC::HardEvent::MTE2_V>();
      ub_off = 0;
    }
    AccumCmp<Mode>(ub_prob[ub_off], ub_mask, ub_acc, ub_one, ub_zero, ub_tmp,
                   ub_tmp2, ub_ramp, thr, cnt);
    if (!resident) {
      SyncEvent<AscendC::HardEvent::V_MTE2>();
    }
  }
  total = static_cast<uint32_t>(static_cast<int32_t>(ReduceAcc(ub_acc)));
  return total;
}

// Locate the `need`-th (1-based) element equal to tau in ascending index
// order.  Counts per segment vectorially, then scans the hit segment.
__aicore__ inline int32_t FindEqIndex(
    const AscendC::GlobalTensor<float>& row_gt,
    const AscendC::LocalTensor<float>& ub_prob,
    const AscendC::LocalTensor<uint8_t>& ub_mask,
    const AscendC::LocalTensor<float>& ub_acc,
    const AscendC::LocalTensor<float>& ub_one,
    const AscendC::LocalTensor<float>& ub_zero,
    const AscendC::LocalTensor<float>& ub_tmp,
    const AscendC::LocalTensor<float>& ub_tmp2,
    const AscendC::LocalTensor<float>& ub_ramp,
    float tau_val,
    uint32_t len,
    uint32_t need,
    bool resident) {
  uint32_t acc = 0;
  for (uint32_t seg = 0; seg < len; seg += kEqSegmentElems) {
    const uint32_t cnt = MinU32(kEqSegmentElems, len - seg);
    if (!resident) {
      CopyRowIntoUb(ub_prob, row_gt, seg, cnt);
      SyncEvent<AscendC::HardEvent::MTE2_V>();
    }
    AscendC::LocalTensor<float> base = ub_prob;
    if (resident) {
      base = ub_prob[seg];
    }
    AscendC::Duplicate(ub_acc, 0.0f, static_cast<int32_t>(kCountChunk));
    AscendC::PipeBarrier<PIPE_V>();
    AccumCmp<AscendC::CMPMODE::EQ>(base, ub_mask, ub_acc, ub_one, ub_zero,
                                   ub_tmp, ub_tmp2, ub_ramp, tau_val, cnt);
    const uint32_t eq_cnt = static_cast<uint32_t>(
        static_cast<int32_t>(ReduceAcc(ub_acc)));
    if (acc + eq_cnt >= need) {
      uint32_t seen = 0;
      for (uint32_t i = 0; i < cnt; ++i) {
        if (base.GetValue(i) == tau_val) {
          ++seen;
          if (seen == need - acc) {
            return static_cast<int32_t>(seg + i);
          }
        }
      }
      return static_cast<int32_t>(len - 1);
    }
    acc += eq_cnt;
    if (!resident) {
      SyncEvent<AscendC::HardEvent::V_MTE2>();
    }
  }
  return static_cast<int32_t>(len - 1);
}

template <typename Tiling>
__aicore__ inline void ThresholdImpl(GM_ADDR prob,
                                     GM_ADDR tau_val,
                                     GM_ADDR tau_idx,
                                     GM_ADDR n_gt,
                                     const Tiling& t) {
  const uint32_t s = t.s;
  const uint32_t e_count = t.e;
  const uint32_t b = t.b;
  const uint32_t total_tasks = e_count * b;
  const uint32_t core_num = AscendC::GetBlockNum();
  const uint32_t block_idx = AscendC::GetBlockIdx();

  AscendC::GlobalTensor<float> prob_gt;
  prob_gt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(prob));
  AscendC::GlobalTensor<float> tau_val_gt;
  tau_val_gt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tau_val));
  AscendC::GlobalTensor<int32_t> tau_idx_gt;
  tau_idx_gt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tau_idx));
  AscendC::GlobalTensor<int32_t> n_gt_gt;
  n_gt_gt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(n_gt));

  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> prob_buf;
  AscendC::TBuf<AscendC::TPosition::VECCALC> mask_buf;
  AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_buf;
  AscendC::TBuf<AscendC::TPosition::VECCALC> out_buf;
  pipe.InitBuffer(prob_buf, kProbUbElems * sizeof(float));
  pipe.InitBuffer(mask_buf, kMaskBytes);
  pipe.InitBuffer(tmp_buf, 6 * kCountChunk * sizeof(float));
  pipe.InitBuffer(out_buf, 32);
  AscendC::LocalTensor<float> ub_prob = prob_buf.Get<float>();
  AscendC::LocalTensor<uint8_t> ub_mask = mask_buf.Get<uint8_t>();
  AscendC::LocalTensor<float> ub_one = tmp_buf.Get<float>();
  AscendC::LocalTensor<float> ub_zero = ub_one[kCountChunk];
  AscendC::LocalTensor<float> ub_acc = ub_one[2 * kCountChunk];
  AscendC::LocalTensor<float> ub_tmp = ub_one[3 * kCountChunk];
  AscendC::LocalTensor<float> ub_tmp2 = ub_one[4 * kCountChunk];
  AscendC::LocalTensor<float> ub_ramp = ub_one[5 * kCountChunk];
  AscendC::LocalTensor<float> ub_out_f = out_buf.Get<float>();
  AscendC::LocalTensor<int32_t> ub_out_i = out_buf.Get<int32_t>();

  AscendC::Duplicate(ub_one, 1.0f, static_cast<int32_t>(kCountChunk));
  AscendC::Duplicate(ub_zero, 0.0f, static_cast<int32_t>(kCountChunk));
  for (uint32_t r = 0; r < kCountChunk; ++r) {
    ub_ramp.SetValue(r, static_cast<float>(static_cast<int32_t>(r)));
  }
  SyncEvent<AscendC::HardEvent::S_V>();

  for (uint32_t task = block_idx; task < total_tasks; task += core_num) {
    const uint32_t e = task / b;
    const uint32_t i = task % b;
    const uint32_t len = t.seq_len[i];
    const uint32_t base = t.seq_base[i];
    const uint32_t k = t.seq_k[i];
    float row_tau_val = 2.0f;
    int32_t row_tau_idx = -1;
    int32_t row_n_gt = 0;

    if (len > 0 && k > 0) {
      AscendC::GlobalTensor<float> row_gt =
          prob_gt[static_cast<uint64_t>(e) * s + base];
      const bool resident = (len <= kProbUbElems);
      if (resident) {
        CopyRowIntoUb(ub_prob, row_gt, 0, len);
        SyncEvent<AscendC::HardEvent::MTE2_V>();
      }

      const uint32_t positive_count = CountCmp<AscendC::CMPMODE::GT>(
          row_gt, ub_prob, ub_mask, ub_acc, ub_one, ub_zero, ub_tmp, ub_tmp2,
          ub_ramp, 0.0f, len, resident);
      if (positive_count < k) {
        row_tau_val = 0.0f;
        row_n_gt = static_cast<int32_t>(positive_count);
      } else {
        // Phase A: non-negative fp32 bit order matches value order.
        uint32_t lo = kProbLoBits;
        uint32_t hi = kProbHiBits;
        uint32_t cnt_hi = 0;
        for (uint32_t it = 0; it < kBisectValueIters; ++it) {
          if (hi - lo <= 1) {
            break;
          }
          const uint32_t mid = lo + ((hi - lo) >> 1);
          const uint32_t c = CountCmp<AscendC::CMPMODE::GT>(
              row_gt, ub_prob, ub_mask, ub_acc, ub_one, ub_zero, ub_tmp,
              ub_tmp2, ub_ramp, BitsToFloat(mid), len, resident);
          if (c >= k) {
            lo = mid;
          } else {
            hi = mid;
            cnt_hi = c;
          }
        }
        row_tau_val = BitsToFloat(hi);
        row_n_gt = static_cast<int32_t>(cnt_hi);
      }

      // Phase B: index of the need-th equal element in ascending order.
      if (static_cast<uint32_t>(row_n_gt) < k) {
        const uint32_t need = k - static_cast<uint32_t>(row_n_gt);
        row_tau_idx = FindEqIndex(row_gt, ub_prob, ub_mask, ub_acc, ub_one,
                                  ub_zero, ub_tmp, ub_tmp2, ub_ramp,
                                  row_tau_val, len, need, resident);
      }
    }

    const uint64_t out_off = static_cast<uint64_t>(e) * b + i;
    AscendC::DataCopyExtParams w1;
    w1.blockCount = 1;
    w1.blockLen = sizeof(float);
    w1.srcStride = 0;
    w1.dstStride = 0;
    w1.rsv = 0;
    // The next task may reload ub_prob after a resident read.
    SyncEvent<AscendC::HardEvent::V_MTE2>();
    // Float/int output tensors alias one buffer: publish each scalar store and
    // wait for its DMA read before the next scalar store reuses it.
    ub_out_f.SetValue(0, row_tau_val);
    SyncEvent<AscendC::HardEvent::S_MTE3>();
    AscendC::DataCopyPad(tau_val_gt[out_off], ub_out_f, w1);
    SyncEvent<AscendC::HardEvent::MTE3_S>();
    ub_out_i.SetValue(0, row_tau_idx);
    SyncEvent<AscendC::HardEvent::S_MTE3>();
    AscendC::DataCopyPad(tau_idx_gt[out_off], ub_out_i, w1);
    SyncEvent<AscendC::HardEvent::MTE3_S>();
    ub_out_i.SetValue(0, row_n_gt);
    SyncEvent<AscendC::HardEvent::S_MTE3>();
    AscendC::DataCopyPad(n_gt_gt[out_off], ub_out_i, w1);
    SyncEvent<AscendC::HardEvent::MTE3_S>();
  }
}

}  // namespace

extern "C" __global__ __aicore__ void ecr_expert_selection_threshold(
    GM_ADDR prob,
    GM_ADDR tau_val,
    GM_ADDR tau_idx,
    GM_ADDR n_gt,
    GM_ADDR workspace,
    GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(t, tiling);
  (void)workspace;
  ThresholdImpl(prob, tau_val, tau_idx, n_gt, t);
}
