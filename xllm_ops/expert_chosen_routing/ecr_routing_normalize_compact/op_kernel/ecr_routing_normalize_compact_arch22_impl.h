/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

#include "kernel_operator.h"

namespace {

constexpr uint32_t kVlF32 = 64;
constexpr uint32_t kChunk = 2048;
constexpr uint32_t kMaskBytes = kChunk / 8;
constexpr uint32_t kWords = kChunk / kVlF32;

template <AscendC::HardEvent Event>
__aicore__ inline void SyncEvent() {
  AscendC::SetFlag<Event>(EVENT_ID0);
  AscendC::WaitFlag<Event>(EVENT_ID0);
}

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) {
  return a < b ? a : b;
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

template <typename Tiling>
__aicore__ inline void OutputCompact(GM_ADDR prob_gm,
                                     GM_ADDR tau_val_gm,
                                     GM_ADDR tau_idx_gm,
                                     GM_ADDR sums_gm,
                                     GM_ADDR cnts_gm,
                                     GM_ADDR ids_gm,
                                     GM_ADDR weights_gm,
                                     const Tiling& t) {
  AscendC::GlobalTensor<float> prob_gt;
  prob_gt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(prob_gm));
  AscendC::GlobalTensor<float> tau_val_gt;
  tau_val_gt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tau_val_gm));
  AscendC::GlobalTensor<int32_t> tau_idx_gt;
  tau_idx_gt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tau_idx_gm));
  AscendC::GlobalTensor<float> sums_gt;
  sums_gt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sums_gm));
  AscendC::GlobalTensor<float> cnts_gt;
  cnts_gt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cnts_gm));
  AscendC::GlobalTensor<int32_t> ids_gt;
  ids_gt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ids_gm));
  AscendC::GlobalTensor<float> weights_gt;
  weights_gt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weights_gm));

  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> tile_buf;
  AscendC::TBuf<AscendC::TPosition::VECCALC> const_buf;
  AscendC::TBuf<AscendC::TPosition::VECCALC> out_buf;
  AscendC::TBuf<AscendC::TPosition::VECCALC> mask_buf;
  // p / s / c inputs, w = p/max(s,eps)*sqrt(c), keep predicate, eq scratch, ramp
  pipe.InitBuffer(tile_buf, 7 * kChunk * sizeof(float));
  pipe.InitBuffer(const_buf, 2 * kChunk * sizeof(float));
  pipe.InitBuffer(out_buf, kChunk * sizeof(float) + kChunk * sizeof(int32_t));
  pipe.InitBuffer(mask_buf, 3 * kMaskBytes);
  AscendC::LocalTensor<float> ub_p = tile_buf.Get<float>();
  AscendC::LocalTensor<float> ub_s = ub_p[kChunk];
  AscendC::LocalTensor<float> ub_c = ub_p[2 * kChunk];
  AscendC::LocalTensor<float> ub_w = ub_p[3 * kChunk];
  AscendC::LocalTensor<float> ub_keep = ub_p[4 * kChunk];
  AscendC::LocalTensor<float> ub_eq = ub_p[5 * kChunk];
  AscendC::LocalTensor<float> ub_ramp = ub_p[6 * kChunk];
  AscendC::LocalTensor<float> ub_one = const_buf.Get<float>();
  AscendC::LocalTensor<float> ub_zero = ub_one[kChunk];
  AscendC::LocalTensor<float> ub_wsel = out_buf.Get<float>();
  AscendC::LocalTensor<int32_t> ub_id = ub_wsel[kChunk].ReinterpretCast<int32_t>();
  AscendC::LocalTensor<uint8_t> ub_mask_k = mask_buf.Get<uint8_t>();
  AscendC::LocalTensor<uint8_t> ub_mask_eq = ub_mask_k[kMaskBytes];
  AscendC::LocalTensor<uint8_t> ub_mask_le = ub_mask_k[2 * kMaskBytes];
  AscendC::LocalTensor<uint64_t> ub_mwords = ub_mask_k.template ReinterpretCast<uint64_t>();

  for (uint32_t i = 0; i < kChunk; ++i) {
    ub_ramp.SetValue(i, static_cast<float>(static_cast<int32_t>(i)));
  }
  SyncEvent<AscendC::HardEvent::S_V>();
  AscendC::Duplicate(ub_one, 1.0f, static_cast<int32_t>(kChunk));
  AscendC::Duplicate(ub_zero, 0.0f, static_cast<int32_t>(kChunk));
  AscendC::PipeBarrier<PIPE_V>();

  const uint32_t total_tasks = t.e * t.b;
  const uint32_t core_num = AscendC::GetBlockNum();
  // Tasks own disjoint output slices; same-core work reuses UB sequentially.
  for (uint32_t task = AscendC::GetBlockIdx(); task < total_tasks;
       task += core_num) {
    const uint32_t expert = task / t.b;
    const uint32_t sample = task % t.b;
    const uint32_t length = t.seq_len[sample];
    const uint32_t selected_limit = t.seq_k[sample];
    if (length == 0 || selected_limit == 0) {
      continue;
    }
    const uint32_t base = t.seq_base[sample];
    const uint64_t prob_offset = static_cast<uint64_t>(expert) * t.s + base;
    const uint64_t output_offset =
        static_cast<uint64_t>(expert) * t.capacity_c + t.c_offset[sample];
    const float tau_value = tau_val_gt.GetValue(task);
    const int32_t tau_index = tau_idx_gt.GetValue(task);

    // Define every unused slot first.
    for (uint32_t pos = 0; pos < selected_limit; pos += kChunk) {
      const uint32_t n = MinU32(kChunk, selected_limit - pos);
      AscendC::Duplicate(ub_id, static_cast<int32_t>(-1),
                         static_cast<int32_t>(n));
      AscendC::Duplicate(ub_wsel, 0.0f, static_cast<int32_t>(n));
      SyncEvent<AscendC::HardEvent::V_MTE3>();
      CopyOutOfUb(ids_gt[output_offset + pos], ub_id, n);
      CopyOutOfUb(weights_gt[output_offset + pos], ub_wsel, n);
      SyncEvent<AscendC::HardEvent::MTE3_V>();
    }

    uint32_t written = 0;
    for (uint32_t tok = 0; tok < length && written < selected_limit;
         tok += kChunk) {
      const uint32_t n = MinU32(kChunk, length - tok);
      CopyIntoUb(ub_p, prob_gt, static_cast<uint32_t>(prob_offset) + tok, n);
      CopyIntoUb(ub_s, sums_gt, base + tok, n);
      CopyIntoUb(ub_c, cnts_gt, base + tok, n);
      SyncEvent<AscendC::HardEvent::MTE2_V>();

      AscendC::Maxs(ub_w, ub_s, t.eps, static_cast<int32_t>(kChunk));
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Div(ub_w, ub_p, ub_w, static_cast<int32_t>(kChunk));
      AscendC::Sqrt(ub_s, ub_c, static_cast<int32_t>(kChunk));
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Mul(ub_w, ub_w, ub_s, static_cast<int32_t>(kChunk));

      AscendC::Compares(ub_mask_k, ub_p, tau_value, AscendC::CMPMODE::GT,
                        static_cast<int32_t>(kChunk));
      AscendC::Compares(ub_mask_eq, ub_p, tau_value, AscendC::CMPMODE::EQ,
                        static_cast<int32_t>(kChunk));
      const float idx_limit =
          static_cast<float>(tau_index - static_cast<int32_t>(tok));
      AscendC::Compares(ub_mask_le, ub_ramp, idx_limit, AscendC::CMPMODE::LE,
                        static_cast<int32_t>(kChunk));
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Select(ub_keep, ub_mask_k, ub_one, ub_zero,
                      AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
                      static_cast<int32_t>(kChunk));
      AscendC::Select(ub_eq, ub_mask_eq, ub_one, ub_zero,
                      AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
                      static_cast<int32_t>(kChunk));
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Select(ub_eq, ub_mask_le, ub_eq, ub_zero,
                      AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
                      static_cast<int32_t>(kChunk));
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Add(ub_keep, ub_keep, ub_eq, static_cast<int32_t>(kChunk));
      if (n < kChunk) {
        // Tail tile: lanes past `n` were not filled by the DMA.
        AscendC::Compares(ub_mask_k, ub_ramp,
                          static_cast<float>(static_cast<int32_t>(n)) - 0.5f,
                          AscendC::CMPMODE::LT,
                          static_cast<int32_t>(kChunk));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(ub_keep, ub_mask_k, ub_keep, ub_zero,
                        AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
                        static_cast<int32_t>(kChunk));
        AscendC::PipeBarrier<PIPE_V>();
      }
      // Predicate -> packed bitmask; the scalar pass then visits only set bits.
      AscendC::Compares(ub_mask_k, ub_keep, 0.5f, AscendC::CMPMODE::GT,
                        static_cast<int32_t>(kChunk));
      SyncEvent<AscendC::HardEvent::V_S>();

      uint32_t sel = 0;
      const uint32_t room = selected_limit - written;
      for (uint32_t wi = 0; wi < kWords && sel < room; ++wi) {
        uint64_t word = ub_mwords.GetValue(wi);
        while (word != 0 && sel < room) {
          const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(word));
          word &= word - 1;
          const uint32_t i = wi * kVlF32 + bit;
          ub_wsel.SetValue(sel, ub_w.GetValue(i));
          ub_id.SetValue(sel, static_cast<int32_t>(base + tok + i));
          ++sel;
        }
      }

      if (sel > 0) {
        SyncEvent<AscendC::HardEvent::S_V>();
        SyncEvent<AscendC::HardEvent::V_MTE3>();
        CopyOutOfUb(ids_gt[output_offset + written], ub_id, sel);
        CopyOutOfUb(weights_gt[output_offset + written], ub_wsel, sel);
        SyncEvent<AscendC::HardEvent::MTE3_V>();
        written += sel;
      }
      // Reusing the input buffers for the next chunk requires the scalar
      // reads above to complete before the next DMA write.
      SyncEvent<AscendC::HardEvent::S_MTE2>();
    }
  }
}

}  // namespace

extern "C" __global__ __aicore__ void ecr_routing_normalize_compact(
    GM_ADDR prob,
    GM_ADDR tau_val,
    GM_ADDR tau_idx,
    GM_ADDR sums,
    GM_ADDR cnts,
    GM_ADDR ids,
    GM_ADDR weights,
    GM_ADDR workspace,
    GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(t, tiling);
  (void)workspace;
  OutputCompact(prob, tau_val, tau_idx, sums, cnts, ids, weights, t);
}
