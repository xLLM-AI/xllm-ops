/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

#ifndef SARA_PREFIX_STREAM_KERNEL_H
#define SARA_PREFIX_STREAM_KERNEL_H

#include "stream_softmax.h"

template <typename T, bool UNIT>
__aicore__ inline void SaraPrefixUnitFixToUb(
    const AscendC::LocalTensor<T>& dst,
    const AscendC::LocalTensor<float>& src,
    int stride,
    int cols) {
  AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> p;
  p.nSize = cols;
  p.mSize = 128;
  p.srcStride = 128;
  p.dstStride = stride;
  p.quantPre = AscendC::IsSameType<T, float>::value  ? QuantMode_t::NoQuant
               : AscendC::IsSameType<T, half>::value ? QuantMode_t::F322F16
                                                     : QuantMode_t::F322BF16;
  p.reluEn = false;
  p.unitFlag = UNIT ? 3 : 0;
  p.dualDstCtl = 0;
  p.subBlockId = false;
  if constexpr (AscendC::IsSameType<T, float>::value) {
    p.dualDstCtl = 1;
    AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src, p);
  } else {
    p.mSize = 64;
    AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src, p);
    p.subBlockId = true;
    AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src[1024], p);
  }
}

template <typename T, bool UNIT>
__aicore__ inline void SaraScaledPrefixScoreFixToUb(
    const AscendC::LocalTensor<T>& dst,
    const AscendC::LocalTensor<float>& src,
    int stride,
    int cols) {
  AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> p;
  p.nSize = cols;
  p.mSize = 128;
  p.srcStride = 128;
  p.dstStride = stride;
  p.quantPre = QuantMode_t::QF322F16_PRE;
  p.deqScalar = 0x3db504f3ULL;
  p.reluEn = false;
  p.unitFlag = UNIT ? 3 : 0;
  p.dualDstCtl = 0;
  p.subBlockId = false;
  if constexpr (AscendC::IsSameType<T, float>::value) {
    p.dualDstCtl = 1;
    AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src, p);
  } else {
    p.mSize = 64;
    AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src, p);
    p.subBlockId = true;
    AscendC::Fixpipe<T, float, SARA_FIX_UB_CFG>(dst, src[1024], p);
  }
}

// Shared prefix/short-sequence schedule. The conservative prefix fallback
// keeps diagonal predicates unconditional; ordinary short queries guard them.
template <int32_t HEAD_DIM, bool GUARD_DIAGONAL>
__aicore__ inline void SegmentAttentionPrefixStream(
    GM_ADDR Q_handle,
    GM_ADDR K_handle,
    GM_ADDR V_handle,
    GM_ADDR Output_handle,
    GM_ADDR q_seq_starts_handle,
    GM_ADDR segment_offsets_handle,
    GM_ADDR segment_rules_handle,
    GM_ADDR workspace_1_handle,
    GM_ADDR workspace_2_handle,
    GM_ADDR workspace_3_handle,
    GM_ADDR workspace_s_fp32_handle,
    GM_ADDR key_cache_handle,
    GM_ADDR value_cache_handle,
    GM_ADDR block_table_handle,
    GM_ADDR prefix_lens_handle,
    GM_ADDR sm_scale_handle,
    int64_t num_kv_heads,
    int64_t kv_group,
    int32_t core_num,
    int32_t num_stages,
    int32_t cross_interval,
    int64_t total_q,
    int64_t batch,
    int64_t max_segs,
    int64_t max_blocks) {
  using namespace AscendC;
  static_assert(HEAD_DIM == 128, "stream path currently uses D=128");
  InitSocState();
  if ASCEND_IS_AIC {
    AscendC::SetMMRowMajor();
  }
  GlobalTensor<bfloat16_t> Q, K, V, O, KC, VC;
  GlobalTensor<int> QS, OFF, RULE, PREF, BT;
  GlobalTensor<float> SCALE;
  Q.SetGlobalBuffer((__gm__ bfloat16_t*)Q_handle);
  K.SetGlobalBuffer((__gm__ bfloat16_t*)K_handle);
  V.SetGlobalBuffer((__gm__ bfloat16_t*)V_handle);
  O.SetGlobalBuffer((__gm__ bfloat16_t*)Output_handle);
  KC.SetGlobalBuffer((__gm__ bfloat16_t*)key_cache_handle);
  VC.SetGlobalBuffer((__gm__ bfloat16_t*)value_cache_handle);
  QS.SetGlobalBuffer((__gm__ int*)q_seq_starts_handle);
  OFF.SetGlobalBuffer((__gm__ int*)segment_offsets_handle);
  RULE.SetGlobalBuffer((__gm__ int*)segment_rules_handle);
  PREF.SetGlobalBuffer((__gm__ int*)prefix_lens_handle);
  BT.SetGlobalBuffer((__gm__ int*)block_table_handle);
  SCALE.SetGlobalBuffer((__gm__ float*)sm_scale_handle);
  const float scale = SCALE.GetValue(0);
  auto ql = LocalTensor<bfloat16_t>(TPosition::A1, 0, 16384);
  auto kl = LocalTensor<bfloat16_t>(TPosition::A1, 32768, 65536);
  auto vl = LocalTensor<bfloat16_t>(TPosition::A1, 163840, 65536);
  auto pr = LocalTensor<bfloat16_t>(TPosition::A1, 294912, 65536);
  auto a = LocalTensor<bfloat16_t>(TPosition::A2, 0, 32768);
  auto b = LocalTensor<bfloat16_t>(TPosition::B2, 0, 32768);
  auto c = LocalTensor<float>(TPosition::CO1, 0, 65536);
  auto scores = LocalTensor<float>(TPosition::VECCALC, 0, 32768);
  auto bscores = LocalTensor<half>(TPosition::VECCALC, 0, 65536);
  auto mx = LocalTensor<float>(TPosition::VECCALC, 245760, 64);
  auto sums = LocalTensor<float>(TPosition::VECCALC, 246016, 64);
  auto now = LocalTensor<float>(TPosition::VECCALC, 246272, 64);
  auto alphas = LocalTensor<float>(TPosition::VECCALC, 246528, 2 * 64);
  auto rr = LocalTensor<int>(TPosition::VECCALC, 247040, 64);
  auto st = LocalTensor<int>(TPosition::VECCALC, 247296, 64);
  auto en = LocalTensor<int>(TPosition::VECCALC, 247552, 64);
  auto metaOff = LocalTensor<int>(TPosition::VECCALC, 248064, 256);
  auto metaRule = LocalTensor<int>(TPosition::VECCALC, 249088, 256);
  uint32_t cid = GetBlockIdx(), vid = GetSubBlockIdx();
  if ASCEND_IS_AIV {
    cid /= 2;
  }
  int total_tiles = 0;
  for (int rq = 0; rq < batch; ++rq)
    total_tiles += (QS.GetValue(rq + 1) - QS.GetValue(rq) + 127) / 128;
  const int tasks = total_tiles * 8;
  if ASCEND_IS_AIC {
    SetFlag<HardEvent::MTE1_MTE2>(0);
    SetFlag<HardEvent::MTE1_MTE2>(1);
    SetFlag<HardEvent::MTE1_MTE2>(2);
    SetFlag<HardEvent::MTE1_MTE2>(4);
    SetFlag<HardEvent::MTE1_MTE2>(5);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);

    for (int i = 2; i < 4; ++i) SaraStreamBothSetMte1(i);
  }
  if ASCEND_IS_AIV {
    CrossCoreSetFlag<4, PIPE_V>(0);
    CrossCoreSetFlag<4, PIPE_V>(1);
    CrossCoreSetFlag<4, PIPE_V>(5);
    SetFlag<HardEvent::MTE3_V>(0);
  }
  bool queryPrefetched = false;
  for (int it = 0; it < (tasks + core_num - 1) / core_num; ++it) {
    const int rank =
        it * core_num + ((it & 1) ? core_num - 1 - (int)cid : (int)cid);
    if (rank >= tasks) break;
    const int task = tasks - 1 - rank;
    int tile = task / 8, request = 0;
    for (int rq = 0; rq < batch; ++rq) {
      int nt = (QS.GetValue(rq + 1) - QS.GetValue(rq) + 127) / 128;
      if (tile < nt) {
        request = rq;
        break;
      }
      tile -= nt;
    }
    const int prefix = PREF.GetValue(request);
    const int qstart = prefix + tile * 128;
    const int packed = QS.GetValue(request) + tile * 128;
    const int base = request * (max_segs + 1);
    const int length = OFF.GetValue(base + max_segs);
    const int qend = qstart + 128 < length ? qstart + 128 : length;
    const auto interaction = GetSegmentInteraction(OFF, RULE, base, max_segs);
    const bool overlap = qstart < interaction.end && interaction.begin < qend;
    const int originalKend =
        overlap && qend < interaction.end ? interaction.end : qend;
    const int gapPrefix =
        SegmentGapPrefix(OFF, RULE, request, max_segs, qstart, qend);
    const int gap0 = (gapPrefix + 127) / 128, gap1 = qstart / 128;
    const int gap = gapPrefix <= qstart && gap0 < gap1 ? gap1 - gap0 : 0;
    const int head = task % 8, kvhead = head / kv_group;
    const bool accurate =
        (prefix > 0 && qstart < 512) || scale != 0.0883883461356163f;
    const bool wideFp32 = false;
    const bool scoreFp32 = accurate || wideFp32;
    const bool privateDiagonal =
        !accurate && !wideFp32 && qstart >= interaction.end &&
        gapPrefix <= qstart && gapPrefix >= interaction.end;
    const int kend = privateDiagonal ? gapPrefix : originalKend;
    const int smallTiles = privateDiagonal ? (gapPrefix + 127) / 128
                                           : (originalKend + 127) / 128 - gap;
    const int pages = accurate ? 2 : 4;
    const int tiles = (smallTiles + pages - 1) / pages;
    auto otmp = LocalTensor<float>(TPosition::VECCALC, 65536, 8192);
    auto obtmp = LocalTensor<half>(TPosition::VECCALC, 229376, 8192);
    auto acc = LocalTensor<float>(TPosition::VECCALC, 196608, 8192);
    auto ph = LocalTensor<bfloat16_t>(TPosition::VECCALC, 131072, 32768);
    auto privateTmp = LocalTensor<bfloat16_t>(TPosition::VECCALC, 0, 24576);
    auto pl = LocalTensor<bfloat16_t>(TPosition::VECCALC, 163840, 16384);
    if ASCEND_IS_AIC {
      SaraStreamBothWaitFix(5);
      if (!queryPrefetched) {
        WaitFlag<HardEvent::MTE1_MTE2>(2);
        tl::ascend::copy_gm_to_l1<bfloat16_t, 128, 128>(
            ql,
            Q[((int64_t)packed * 8 + head) * 128],
            8 * 128,
            qend - qstart,
            128,
            true);
        SetFlag<HardEvent::MTE2_MTE1>(2);
      }
      WaitFlag<HardEvent::MTE2_MTE1>(2);
      queryPrefetched = false;
    }
    int rowRule = 0, rowStart = 0, rowEnd = 0;
    bool uniformRows = false;
    if ASCEND_IS_AIV {
      const int first = qstart + vid * 64;
      int lo = 0, hi = max_segs - 1;
      while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (OFF.GetValue(base + mid + 1) <= first)
          lo = mid + 1;
        else
          hi = mid;
      }
      int seg = lo;
      rowRule = RULE.GetValue(seg);
      rowStart = OFF.GetValue(base + seg);
      rowEnd = OFF.GetValue(base + seg + 1);
      uniformRows = first + 63 < rowEnd;
      if (!uniformRows) {
        const int last = first + 63 < length ? first + 63 : length - 1;
        int l = seg, h = max_segs - 1;
        while (l < h) {
          int m = (l + h) / 2;
          if (OFF.GetValue(base + m + 1) <= last)
            l = m + 1;
          else
            h = m;
        }
        const int count = l - seg + 1;
        if (count < 256) {
          DataCopyPad(metaOff,
                      OFF[base + seg],
                      DataCopyExtParams{1, (uint32_t)(count + 1) * 4, 0, 0, 0},
                      DataCopyPadExtParams<int>{false, 0, 0, 0});
          DataCopyPad(metaRule,
                      RULE[seg],
                      DataCopyExtParams{1, (uint32_t)count * 4, 0, 0, 0},
                      DataCopyPadExtParams<int>{false, 0, 0, 0});
          SetFlag<HardEvent::MTE2_V>(0);
          WaitFlag<HardEvent::MTE2_V>(0);
          int steps = 0;
          for (int x = count; x > 0; x >>= 1) ++steps;
          SaraParseRows((__ubuf__ int*)metaOff.GetPhyAddr(),
                        (__ubuf__ int*)metaRule.GetPhyAddr(),
                        (__ubuf__ int*)rr.GetPhyAddr(),
                        (__ubuf__ int*)st.GetPhyAddr(),
                        (__ubuf__ int*)en.GetPhyAddr(),
                        first,
                        count,
                        steps);
        } else
          for (int r = 0; r < 64; ++r) {
            while (seg + 1 < max_segs &&
                   OFF.GetValue(base + seg + 1) <= first + r)
              ++seg;
            rr.SetValue(r, RULE.GetValue(seg));
            st.SetValue(r, OFF.GetValue(base + seg));
            en.SetValue(r, OFF.GetValue(base + seg + 1));
          }
      }
      SetMaskNorm();
      SetVectorMask<uint8_t>(0, ~0ULL);
      Duplicate(acc, 0.0f, 8192);
      Duplicate(mx, -1.0e30f, 64);
      Duplicate(sums, 0.0f, 64);
      PipeBarrier<PIPE_V>();
    }
    // QK produces S, then AIC computes the previous P/V while AIV
    // computes current softmax. PV tail stays outside the QK condition.
    for (int tick = 0; tick < tiles + 1; ++tick) {
      if (tick < tiles) {
        int ks[4], kn[4], ki[4];
        for (int h = 0; h < pages; ++h) {
          int i = tick * pages + h;
          ki[h] = i >= gap0 && gap > 0 ? i + gap : i;
          ks[h] = ki[h] * 128;
          kn[h] =
              i < smallTiles ? (kend - ks[h] < 128 ? kend - ks[h] : 128) : 0;
        }
        const int ss = scoreFp32 ? 0 : tick % 2, ps = tick % 2;
        if ASCEND_IS_AIC {
          for (int part = 0; part < pages / 2; ++part) {
            WaitFlag<HardEvent::MTE1_MTE2>(part);
            SaraLoadKVHalf(kl[part * 32768],
                           K,
                           KC,
                           BT,
                           request,
                           max_blocks,
                           prefix,
                           packed,
                           qstart,
                           num_kv_heads,
                           kvhead,
                           kend,
                           smallTiles,
                           gap0,
                           gap,
                           tick,
                           pages,
                           part);
            SetFlag<HardEvent::MTE2_MTE1>(part);
          }

          for (int col = 0; col < pages; ++col) {
            const int slot = col & 1, part = col / 2;
            if (slot == 0) WaitFlag<HardEvent::MTE2_MTE1>(part);
            if (kn[col] > 0) {
              WaitFlag<HardEvent::M_MTE1>(slot);
              if (col < 2)
                tl::ascend::copy_l1_to_l0a<bfloat16_t, 128, 128, false>(
                    a[slot * 16384], ql, 128, 128);
              tl::ascend::copy_l1_to_l0b<bfloat16_t, 256, 128, true>(
                  b[slot * 16384], kl[part * 32768 + slot * 2048], 128, 128);
              SetFlag<HardEvent::MTE1_M>(slot);
              WaitFlag<HardEvent::MTE1_M>(slot);
              tl::ascend::mma<bfloat16_t, float, 128, 128>(a[slot * 16384],
                                                           b[slot * 16384],
                                                           c[col * 16384],
                                                           true,
                                                           128,
                                                           128,
                                                           3);
              SetFlag<HardEvent::M_MTE1>(slot);
            }
            if (slot == 1) SetFlag<HardEvent::MTE1_MTE2>(part);
            if (slot == 1 && tick >= 1) {
              WaitFlag<HardEvent::MTE1_MTE2>(part + 4);
              SaraLoadKVHalf(vl[part * 32768],
                             V,
                             VC,
                             BT,
                             request,
                             max_blocks,
                             prefix,
                             packed,
                             qstart,
                             num_kv_heads,
                             kvhead,
                             kend,
                             smallTiles,
                             gap0,
                             gap,
                             tick - 1,
                             pages,
                             part);
              SetFlag<HardEvent::MTE2_MTE1>(part + 4);
            }
          }

          SaraStreamBothWaitFix(ss);
          if (scoreFp32)
            SaraPrefixUnitFixToUb<float, true>(
                scores,
                c,
                wideFp32 ? 512 : 256,
                ((smallTiles - tick * pages) < pages ? smallTiles - tick * pages
                                                     : pages) *
                    128);
          else
            SaraScaledPrefixScoreFixToUb<half, true>(
                bscores[ss * 32768],
                c,
                512,
                ((smallTiles - tick * pages) < pages ? smallTiles - tick * pages
                                                     : pages) *
                    128);
          SaraStreamBothSetFix(ss);
        }
      }
      if (tick >= 1) {
        const int pv = tick - 1, ps = pv % 2;
        int ks[4], kn[4], ki[4];
        for (int h = 0; h < pages; ++h) {
          int i = pv * pages + h;
          ki[h] = i >= gap0 && gap > 0 ? i + gap : i;
          ks[h] = ki[h] * 128;
          kn[h] =
              i < smallTiles ? (kend - ks[h] < 128 ? kend - ks[h] : 128) : 0;
        }
        if ASCEND_IS_AIC {
          if (tick == tiles)
            for (int part = 0; part < pages / 2; ++part) {
              WaitFlag<HardEvent::MTE1_MTE2>(part + 4);
              SaraLoadKVHalf(vl[part * 32768],
                             V,
                             VC,
                             BT,
                             request,
                             max_blocks,
                             prefix,
                             packed,
                             qstart,
                             num_kv_heads,
                             kvhead,
                             kend,
                             smallTiles,
                             gap0,
                             gap,
                             pv,
                             pages,
                             part);
              SetFlag<HardEvent::MTE2_MTE1>(part + 4);
            }
          if (tick == tiles) {
            SetFlag<HardEvent::MTE1_MTE2>(2);
            const int nextWave = it + 1;
            const int nextRank =
                nextWave * core_num +
                ((nextWave & 1) ? core_num - 1 - (int)cid : (int)cid);
            if (batch == 1 && nextRank < tasks) {
              const int nextTask = tasks - 1 - nextRank,
                        nextTile = nextTask / 8, nextHead = nextTask % 8;
              const int nextStart = prefix + nextTile * 128;
              const int nextEnd =
                  nextStart + 128 < length ? nextStart + 128 : length;
              const int nextPacked = QS.GetValue(0) + nextTile * 128;
              WaitFlag<HardEvent::MTE1_MTE2>(2);
              tl::ascend::copy_gm_to_l1<bfloat16_t, 128, 128>(
                  ql,
                  Q[((int64_t)nextPacked * 8 + nextHead) * 128],
                  8 * 128,
                  nextEnd - nextStart,
                  128,
                  true);
              SetFlag<HardEvent::MTE2_MTE1>(2);
              queryPrefetched = true;
            }
          }
          SaraStreamBothWaitMte1(2);

          for (int col = 0; col < pages; ++col) {
            const int slot = col & 1, part = col / 2;
            if (slot == 0) WaitFlag<HardEvent::MTE2_MTE1>(part + 4);
            if (kn[col] > 0)
              for (int low = 0; low < (accurate ? 2 : 1); ++low) {
                WaitFlag<HardEvent::M_MTE1>(slot);
                tl::ascend::copy_l1_to_l0a<bfloat16_t, 128, 512, false>(
                    a[slot * 16384], pr[low * 32768 + col * 16384], 128, 128);
                if (low == 0)
                  tl::ascend::copy_l1_to_l0b<bfloat16_t, 256, 128, false>(
                      b[slot * 16384],
                      vl[part * 32768 + slot * 2048],
                      128,
                      128);
                SetFlag<HardEvent::MTE1_M>(slot);
                WaitFlag<HardEvent::MTE1_M>(slot);
                tl::ascend::mma<bfloat16_t, float, 128, 128>(
                    a[slot * 16384],
                    b[slot * 16384],
                    c[49152],
                    col == 0 && low == 0,
                    128,
                    128,
                    ((col + 1 == pages || kn[col + 1] <= 0) &&
                     low + 1 == (accurate ? 2 : 1))
                        ? 3
                        : 2);
                SetFlag<HardEvent::M_MTE1>(slot);
              }
            if (slot == 1) SetFlag<HardEvent::MTE1_MTE2>(part + 4);
          }
          SaraStreamBothSetMte1(2);

          if (pv > 0) SaraStreamBothWaitFix(5);
          if (accurate)
            SaraPrefixUnitFixToUb<float, true>(otmp, c[49152], 128, 128);
          else
            SaraPrefixUnitFixToUb<half, true>(obtmp, c[49152], 128, 128);
          SaraStreamBothSetFix(5);
        }
      }
      if (tick < tiles) {
        int ks[4], kn[4], ki[4];
        for (int h = 0; h < pages; ++h) {
          int i = tick * pages + h;
          ki[h] = i >= gap0 && gap > 0 ? i + gap : i;
          ks[h] = ki[h] * 128;
          kn[h] =
              i < smallTiles ? (kend - ks[h] < 128 ? kend - ks[h] : 128) : 0;
        }
        const int ss = scoreFp32 ? 0 : tick % 2, ps = tick % 2;
        if ASCEND_IS_AIV {
          CrossCoreWaitFlag<4, PIPE_V>(ss);
          const int first = qstart + vid * 64;
          bool full[4];
          bool anyMask = false;
          for (int h = 0; h < pages; ++h) {
            full[h] =
                kn[h] == 128 && ((rowRule == 0 && ks[h] + 128 <= first + 1) ||
                                 (rowRule == 1 && ks[h] + 128 <= rowEnd) ||
                                 (rowRule == 2 && ks[h] + 128 <= rowStart));
            anyMask = anyMask || !full[h];
          }
          WaitFlag<HardEvent::MTE3_V>(0);
          if (accurate) {
            if (kn[1] <= 0) {
              if (full[0])
                SaraTailSoftmax<1, false, float, 256, true>(
                    (__ubuf__ float*)scores.GetPhyAddr(),
                    (__ubuf__ float*)mx.GetPhyAddr(),
                    (__ubuf__ float*)sums.GetPhyAddr(),
                    (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                    true,
                    scale,
                    (__ubuf__ int*)rr.GetPhyAddr(),
                    (__ubuf__ int*)st.GetPhyAddr(),
                    (__ubuf__ int*)en.GetPhyAddr(),
                    uniformRows,
                    rowRule,
                    rowStart,
                    rowEnd,
                    first,
                    full[0],
                    ks[0],
                    kn[0],
                    false,
                    0,
                    0,
                    false,
                    0,
                    0,
                    false,
                    0,
                    0,
                    (__ubuf__ float*)now.GetPhyAddr());
              else
                SaraTailSoftmaxMasked<1, float, 256, true>(
                    (__ubuf__ float*)scores.GetPhyAddr(),
                    (__ubuf__ float*)mx.GetPhyAddr(),
                    (__ubuf__ float*)sums.GetPhyAddr(),
                    (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                    true,
                    scale,
                    (__ubuf__ int*)rr.GetPhyAddr(),
                    (__ubuf__ int*)st.GetPhyAddr(),
                    (__ubuf__ int*)en.GetPhyAddr(),
                    uniformRows,
                    rowRule,
                    rowStart,
                    rowEnd,
                    first,
                    full[0],
                    ks[0],
                    kn[0],
                    false,
                    0,
                    0,
                    false,
                    0,
                    0,
                    false,
                    0,
                    0,
                    (__ubuf__ float*)now.GetPhyAddr());
            } else {
              if (full[0] && full[1])
                SaraStreamSoftmax<false, false, GUARD_DIAGONAL>(
                    (__ubuf__ float*)scores.GetPhyAddr(),
                    (__ubuf__ float*)now.GetPhyAddr(),
                    (__ubuf__ float*)mx.GetPhyAddr(),
                    (__ubuf__ float*)sums.GetPhyAddr(),
                    (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                    true,
                    scale,
                    (__ubuf__ int*)rr.GetPhyAddr(),
                    (__ubuf__ int*)st.GetPhyAddr(),
                    (__ubuf__ int*)en.GetPhyAddr(),
                    uniformRows,
                    rowRule,
                    rowStart,
                    rowEnd,
                    first,
                    ks[0],
                    kn[0],
                    ks[1],
                    kn[1]);
              else if (full[0])
                SaraStreamSoftmax<false, true, GUARD_DIAGONAL>(
                    (__ubuf__ float*)scores.GetPhyAddr(),
                    (__ubuf__ float*)now.GetPhyAddr(),
                    (__ubuf__ float*)mx.GetPhyAddr(),
                    (__ubuf__ float*)sums.GetPhyAddr(),
                    (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                    true,
                    scale,
                    (__ubuf__ int*)rr.GetPhyAddr(),
                    (__ubuf__ int*)st.GetPhyAddr(),
                    (__ubuf__ int*)en.GetPhyAddr(),
                    uniformRows,
                    rowRule,
                    rowStart,
                    rowEnd,
                    first,
                    ks[0],
                    kn[0],
                    ks[1],
                    kn[1]);
              else if (full[1])
                SaraStreamSoftmax<true, false, GUARD_DIAGONAL>(
                    (__ubuf__ float*)scores.GetPhyAddr(),
                    (__ubuf__ float*)now.GetPhyAddr(),
                    (__ubuf__ float*)mx.GetPhyAddr(),
                    (__ubuf__ float*)sums.GetPhyAddr(),
                    (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                    true,
                    scale,
                    (__ubuf__ int*)rr.GetPhyAddr(),
                    (__ubuf__ int*)st.GetPhyAddr(),
                    (__ubuf__ int*)en.GetPhyAddr(),
                    uniformRows,
                    rowRule,
                    rowStart,
                    rowEnd,
                    first,
                    ks[0],
                    kn[0],
                    ks[1],
                    kn[1]);
              else
                SaraStreamSoftmax<true, true, GUARD_DIAGONAL>(
                    (__ubuf__ float*)scores.GetPhyAddr(),
                    (__ubuf__ float*)now.GetPhyAddr(),
                    (__ubuf__ float*)mx.GetPhyAddr(),
                    (__ubuf__ float*)sums.GetPhyAddr(),
                    (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                    true,
                    scale,
                    (__ubuf__ int*)rr.GetPhyAddr(),
                    (__ubuf__ int*)st.GetPhyAddr(),
                    (__ubuf__ int*)en.GetPhyAddr(),
                    uniformRows,
                    rowRule,
                    rowStart,
                    rowEnd,
                    first,
                    ks[0],
                    kn[0],
                    ks[1],
                    kn[1]);
            }
          } else if (wideFp32) {
            if (smallTiles - tick * pages < 4) {
              if (smallTiles - tick * pages == 1) {
                if (anyMask)
                  SaraTailSoftmaxMasked<1>(
                      (__ubuf__ float*)scores.GetPhyAddr(),
                      (__ubuf__ float*)mx.GetPhyAddr(),
                      (__ubuf__ float*)sums.GetPhyAddr(),
                      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                      false,
                      scale,
                      (__ubuf__ int*)rr.GetPhyAddr(),
                      (__ubuf__ int*)st.GetPhyAddr(),
                      (__ubuf__ int*)en.GetPhyAddr(),
                      uniformRows,
                      rowRule,
                      rowStart,
                      rowEnd,
                      first,
                      full[0],
                      ks[0],
                      kn[0],
                      full[1],
                      ks[1],
                      kn[1],
                      full[2],
                      ks[2],
                      kn[2],
                      full[3],
                      ks[3],
                      kn[3],
                      (__ubuf__ float*)now.GetPhyAddr());
                else
                  SaraTailSoftmax<1, false>(
                      (__ubuf__ float*)scores.GetPhyAddr(),
                      (__ubuf__ float*)mx.GetPhyAddr(),
                      (__ubuf__ float*)sums.GetPhyAddr(),
                      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                      false,
                      scale,
                      (__ubuf__ int*)rr.GetPhyAddr(),
                      (__ubuf__ int*)st.GetPhyAddr(),
                      (__ubuf__ int*)en.GetPhyAddr(),
                      uniformRows,
                      rowRule,
                      rowStart,
                      rowEnd,
                      first,
                      full[0],
                      ks[0],
                      kn[0],
                      full[1],
                      ks[1],
                      kn[1],
                      full[2],
                      ks[2],
                      kn[2],
                      full[3],
                      ks[3],
                      kn[3],
                      (__ubuf__ float*)now.GetPhyAddr());
              } else if (smallTiles - tick * pages == 2) {
                if (anyMask)
                  SaraTailSoftmaxMasked<2>(
                      (__ubuf__ float*)scores.GetPhyAddr(),
                      (__ubuf__ float*)mx.GetPhyAddr(),
                      (__ubuf__ float*)sums.GetPhyAddr(),
                      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                      false,
                      scale,
                      (__ubuf__ int*)rr.GetPhyAddr(),
                      (__ubuf__ int*)st.GetPhyAddr(),
                      (__ubuf__ int*)en.GetPhyAddr(),
                      uniformRows,
                      rowRule,
                      rowStart,
                      rowEnd,
                      first,
                      full[0],
                      ks[0],
                      kn[0],
                      full[1],
                      ks[1],
                      kn[1],
                      full[2],
                      ks[2],
                      kn[2],
                      full[3],
                      ks[3],
                      kn[3],
                      (__ubuf__ float*)now.GetPhyAddr());
                else
                  SaraTailSoftmax<2, false>(
                      (__ubuf__ float*)scores.GetPhyAddr(),
                      (__ubuf__ float*)mx.GetPhyAddr(),
                      (__ubuf__ float*)sums.GetPhyAddr(),
                      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                      false,
                      scale,
                      (__ubuf__ int*)rr.GetPhyAddr(),
                      (__ubuf__ int*)st.GetPhyAddr(),
                      (__ubuf__ int*)en.GetPhyAddr(),
                      uniformRows,
                      rowRule,
                      rowStart,
                      rowEnd,
                      first,
                      full[0],
                      ks[0],
                      kn[0],
                      full[1],
                      ks[1],
                      kn[1],
                      full[2],
                      ks[2],
                      kn[2],
                      full[3],
                      ks[3],
                      kn[3],
                      (__ubuf__ float*)now.GetPhyAddr());
              } else if (smallTiles - tick * pages == 3) {
                if (anyMask)
                  SaraTailSoftmaxMasked<3>(
                      (__ubuf__ float*)scores.GetPhyAddr(),
                      (__ubuf__ float*)mx.GetPhyAddr(),
                      (__ubuf__ float*)sums.GetPhyAddr(),
                      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                      false,
                      scale,
                      (__ubuf__ int*)rr.GetPhyAddr(),
                      (__ubuf__ int*)st.GetPhyAddr(),
                      (__ubuf__ int*)en.GetPhyAddr(),
                      uniformRows,
                      rowRule,
                      rowStart,
                      rowEnd,
                      first,
                      full[0],
                      ks[0],
                      kn[0],
                      full[1],
                      ks[1],
                      kn[1],
                      full[2],
                      ks[2],
                      kn[2],
                      full[3],
                      ks[3],
                      kn[3],
                      (__ubuf__ float*)now.GetPhyAddr());
                else
                  SaraTailSoftmax<3, false>(
                      (__ubuf__ float*)scores.GetPhyAddr(),
                      (__ubuf__ float*)mx.GetPhyAddr(),
                      (__ubuf__ float*)sums.GetPhyAddr(),
                      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                      false,
                      scale,
                      (__ubuf__ int*)rr.GetPhyAddr(),
                      (__ubuf__ int*)st.GetPhyAddr(),
                      (__ubuf__ int*)en.GetPhyAddr(),
                      uniformRows,
                      rowRule,
                      rowStart,
                      rowEnd,
                      first,
                      full[0],
                      ks[0],
                      kn[0],
                      full[1],
                      ks[1],
                      kn[1],
                      full[2],
                      ks[2],
                      kn[2],
                      full[3],
                      ks[3],
                      kn[3],
                      (__ubuf__ float*)now.GetPhyAddr());
              }
            } else if (anyMask)
              SaraWideSoftmaxFp32Masked(
                  (__ubuf__ float*)scores.GetPhyAddr(),
                  (__ubuf__ float*)mx.GetPhyAddr(),
                  (__ubuf__ float*)sums.GetPhyAddr(),
                  (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                  false,
                  scale,
                  (__ubuf__ int*)rr.GetPhyAddr(),
                  (__ubuf__ int*)st.GetPhyAddr(),
                  (__ubuf__ int*)en.GetPhyAddr(),
                  uniformRows,
                  rowRule,
                  rowStart,
                  rowEnd,
                  first,
                  full[0],
                  ks[0],
                  kn[0],
                  full[1],
                  ks[1],
                  kn[1],
                  full[2],
                  ks[2],
                  kn[2],
                  full[3],
                  ks[3],
                  kn[3],
                  (__ubuf__ float*)now.GetPhyAddr());
            else
              SaraWideSoftmaxFp32<false>(
                  (__ubuf__ float*)scores.GetPhyAddr(),
                  (__ubuf__ float*)mx.GetPhyAddr(),
                  (__ubuf__ float*)sums.GetPhyAddr(),
                  (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                  false,
                  scale,
                  (__ubuf__ int*)rr.GetPhyAddr(),
                  (__ubuf__ int*)st.GetPhyAddr(),
                  (__ubuf__ int*)en.GetPhyAddr(),
                  uniformRows,
                  rowRule,
                  rowStart,
                  rowEnd,
                  first,
                  full[0],
                  ks[0],
                  kn[0],
                  full[1],
                  ks[1],
                  kn[1],
                  full[2],
                  ks[2],
                  kn[2],
                  full[3],
                  ks[3],
                  kn[3],
                  (__ubuf__ float*)now.GetPhyAddr());
          } else {
            if (smallTiles - tick * pages < 4) {
              if (smallTiles - tick * pages == 1) {
                if (anyMask)
                  SaraTailSoftmaxMasked<1, half, 512, false, true>(
                      (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                      (__ubuf__ float*)mx.GetPhyAddr(),
                      (__ubuf__ float*)sums.GetPhyAddr(),
                      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                      false,
                      1.0f,
                      (__ubuf__ int*)rr.GetPhyAddr(),
                      (__ubuf__ int*)st.GetPhyAddr(),
                      (__ubuf__ int*)en.GetPhyAddr(),
                      uniformRows,
                      rowRule,
                      rowStart,
                      rowEnd,
                      first,
                      full[0],
                      ks[0],
                      kn[0],
                      full[1],
                      ks[1],
                      kn[1],
                      full[2],
                      ks[2],
                      kn[2],
                      full[3],
                      ks[3],
                      kn[3],
                      (__ubuf__ float*)now.GetPhyAddr());
                else
                  SaraTailSoftmax<1, false, half, 512, false, -1, true>(
                      (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                      (__ubuf__ float*)mx.GetPhyAddr(),
                      (__ubuf__ float*)sums.GetPhyAddr(),
                      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                      false,
                      1.0f,
                      (__ubuf__ int*)rr.GetPhyAddr(),
                      (__ubuf__ int*)st.GetPhyAddr(),
                      (__ubuf__ int*)en.GetPhyAddr(),
                      uniformRows,
                      rowRule,
                      rowStart,
                      rowEnd,
                      first,
                      full[0],
                      ks[0],
                      kn[0],
                      full[1],
                      ks[1],
                      kn[1],
                      full[2],
                      ks[2],
                      kn[2],
                      full[3],
                      ks[3],
                      kn[3],
                      (__ubuf__ float*)now.GetPhyAddr());
              } else if (smallTiles - tick * pages == 2) {
                if (anyMask)
                  SaraTailSoftmaxMasked<2, half, 512, false, true>(
                      (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                      (__ubuf__ float*)mx.GetPhyAddr(),
                      (__ubuf__ float*)sums.GetPhyAddr(),
                      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                      false,
                      1.0f,
                      (__ubuf__ int*)rr.GetPhyAddr(),
                      (__ubuf__ int*)st.GetPhyAddr(),
                      (__ubuf__ int*)en.GetPhyAddr(),
                      uniformRows,
                      rowRule,
                      rowStart,
                      rowEnd,
                      first,
                      full[0],
                      ks[0],
                      kn[0],
                      full[1],
                      ks[1],
                      kn[1],
                      full[2],
                      ks[2],
                      kn[2],
                      full[3],
                      ks[3],
                      kn[3],
                      (__ubuf__ float*)now.GetPhyAddr());
                else
                  SaraTailSoftmax<2, false, half, 512, false, -1, true>(
                      (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                      (__ubuf__ float*)mx.GetPhyAddr(),
                      (__ubuf__ float*)sums.GetPhyAddr(),
                      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                      false,
                      1.0f,
                      (__ubuf__ int*)rr.GetPhyAddr(),
                      (__ubuf__ int*)st.GetPhyAddr(),
                      (__ubuf__ int*)en.GetPhyAddr(),
                      uniformRows,
                      rowRule,
                      rowStart,
                      rowEnd,
                      first,
                      full[0],
                      ks[0],
                      kn[0],
                      full[1],
                      ks[1],
                      kn[1],
                      full[2],
                      ks[2],
                      kn[2],
                      full[3],
                      ks[3],
                      kn[3],
                      (__ubuf__ float*)now.GetPhyAddr());
              } else if (smallTiles - tick * pages == 3) {
                if (anyMask)
                  SaraTailSoftmaxMasked<3, half, 512, false, true>(
                      (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                      (__ubuf__ float*)mx.GetPhyAddr(),
                      (__ubuf__ float*)sums.GetPhyAddr(),
                      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                      false,
                      1.0f,
                      (__ubuf__ int*)rr.GetPhyAddr(),
                      (__ubuf__ int*)st.GetPhyAddr(),
                      (__ubuf__ int*)en.GetPhyAddr(),
                      uniformRows,
                      rowRule,
                      rowStart,
                      rowEnd,
                      first,
                      full[0],
                      ks[0],
                      kn[0],
                      full[1],
                      ks[1],
                      kn[1],
                      full[2],
                      ks[2],
                      kn[2],
                      full[3],
                      ks[3],
                      kn[3],
                      (__ubuf__ float*)now.GetPhyAddr());
                else
                  SaraTailSoftmax<3, false, half, 512, false, -1, true>(
                      (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                      (__ubuf__ float*)mx.GetPhyAddr(),
                      (__ubuf__ float*)sums.GetPhyAddr(),
                      (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                      false,
                      1.0f,
                      (__ubuf__ int*)rr.GetPhyAddr(),
                      (__ubuf__ int*)st.GetPhyAddr(),
                      (__ubuf__ int*)en.GetPhyAddr(),
                      uniformRows,
                      rowRule,
                      rowStart,
                      rowEnd,
                      first,
                      full[0],
                      ks[0],
                      kn[0],
                      full[1],
                      ks[1],
                      kn[1],
                      full[2],
                      ks[2],
                      kn[2],
                      full[3],
                      ks[3],
                      kn[3],
                      (__ubuf__ float*)now.GetPhyAddr());
              }
            } else if (anyMask)
              SaraWideSoftmaxMasked<GUARD_DIAGONAL, true>(
                  (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                  (__ubuf__ float*)mx.GetPhyAddr(),
                  (__ubuf__ float*)sums.GetPhyAddr(),
                  (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                  false,
                  1.0f,
                  (__ubuf__ int*)rr.GetPhyAddr(),
                  (__ubuf__ int*)st.GetPhyAddr(),
                  (__ubuf__ int*)en.GetPhyAddr(),
                  uniformRows,
                  rowRule,
                  rowStart,
                  rowEnd,
                  first,
                  full[0],
                  ks[0],
                  kn[0],
                  full[1],
                  ks[1],
                  kn[1],
                  full[2],
                  ks[2],
                  kn[2],
                  full[3],
                  ks[3],
                  kn[3],
                  (__ubuf__ float*)now.GetPhyAddr());
            else
              SaraWideSoftmax<false, -1, GUARD_DIAGONAL, true>(
                  (__ubuf__ half*)bscores[ss * 32768].GetPhyAddr(),
                  (__ubuf__ float*)mx.GetPhyAddr(),
                  (__ubuf__ float*)sums.GetPhyAddr(),
                  (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)ph.GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)pl.GetPhyAddr(),
                  false,
                  1.0f,
                  (__ubuf__ int*)rr.GetPhyAddr(),
                  (__ubuf__ int*)st.GetPhyAddr(),
                  (__ubuf__ int*)en.GetPhyAddr(),
                  uniformRows,
                  rowRule,
                  rowStart,
                  rowEnd,
                  first,
                  full[0],
                  ks[0],
                  kn[0],
                  full[1],
                  ks[1],
                  kn[1],
                  full[2],
                  ks[2],
                  kn[2],
                  full[3],
                  ks[3],
                  kn[3],
                  (__ubuf__ float*)now.GetPhyAddr());
          }
          CrossCoreSetFlag<4, PIPE_V>(ss);
          CrossCoreWaitFlag<4, PIPE_V>(2);
          SetFlag<HardEvent::V_MTE3>(0);
          WaitFlag<HardEvent::V_MTE3>(0);
          DataCopy(pr[vid * 1024],
                   ph,
                   DataCopyParams(((smallTiles - tick * pages) < pages
                                       ? smallTiles - tick * pages
                                       : pages) *
                                      8,
                                  64,
                                  0,
                                  64));
          if (accurate)
            DataCopy(pr[32768 + vid * 1024],
                     pl,
                     DataCopyParams(((smallTiles - tick * pages) < pages
                                         ? smallTiles - tick * pages
                                         : pages) *
                                        8,
                                    64,
                                    0,
                                    64));
          CrossCoreSetFlag<4, PIPE_MTE3>(2);
          SetFlag<HardEvent::MTE3_V>(0);
          SaraUpdateRows((__ubuf__ float*)mx.GetPhyAddr(),
                         (__ubuf__ float*)sums.GetPhyAddr(),
                         (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                         (__ubuf__ float*)now.GetPhyAddr());
          if (privateDiagonal && tick + 1 == tiles) {
            int rows = qend - qstart - (int)vid * 64;
            rows = rows < 0 ? 0 : rows > 64 ? 64 : rows;
            if (rows > 0) {
              SetFlag<HardEvent::V_MTE2>(0);
              WaitFlag<HardEvent::V_MTE2>(0);
              DataCopyPad(privateTmp,
                          Q[((int64_t)(packed + vid * 64) * 8 + head) * 128],
                          DataCopyExtParams{(uint16_t)rows, 256, 1792, 0, 0},
                          DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
              DataCopyPad(
                  privateTmp[8192],
                  K[((int64_t)(packed + vid * 64) * num_kv_heads + kvhead) *
                    128],
                  DataCopyExtParams{(uint16_t)rows,
                                    256,
                                    (uint32_t)(num_kv_heads - 1) * 256,
                                    0,
                                    0},
                  DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
              DataCopyPad(
                  privateTmp[16384],
                  V[((int64_t)(packed + vid * 64) * num_kv_heads + kvhead) *
                    128],
                  DataCopyExtParams{(uint16_t)rows,
                                    256,
                                    (uint32_t)(num_kv_heads - 1) * 256,
                                    0,
                                    0},
                  DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
              SetFlag<HardEvent::MTE2_V>(1);
            }
          }
        }
      }
      if (tick >= 1) {
        const int pv = tick - 1, ps = pv % 2;
        int ks[4], kn[4], ki[4];
        for (int h = 0; h < pages; ++h) {
          int i = pv * pages + h;
          ki[h] = i >= gap0 && gap > 0 ? i + gap : i;
          ks[h] = ki[h] * 128;
          kn[h] =
              i < smallTiles ? (kend - ks[h] < 128 ? kend - ks[h] : 128) : 0;
        }
        if ASCEND_IS_AIV {
          CrossCoreWaitFlag<4, PIPE_V>(5);
          if (tick == tiles) {
            WaitFlag<HardEvent::MTE3_V>(0);
#define SARA_FINISH(LOW)                                                    \
  SaraFinalize128<LOW, half>((__ubuf__ float*)acc.GetPhyAddr(),             \
                             (__ubuf__ float*)otmp.GetPhyAddr(),            \
                             (__ubuf__ half*)obtmp.GetPhyAddr(),            \
                             (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(), \
                             (__ubuf__ float*)sums.GetPhyAddr(),            \
                             (__ubuf__ bfloat16_t*)ph.GetPhyAddr())
            if (privateDiagonal) {
              int rows = qend - qstart - (int)vid * 64;
              rows = rows < 0 ? 0 : rows > 64 ? 64 : rows;
              if (rows > 0) {
                WaitFlag<HardEvent::MTE2_V>(1);
                SaraFinishPrivateDiagonal(
                    (__ubuf__ float*)acc.GetPhyAddr(),
                    (__ubuf__ half*)obtmp.GetPhyAddr(),
                    (__ubuf__ float*)alphas[ps * 64].GetPhyAddr(),
                    (__ubuf__ float*)sums.GetPhyAddr(),
                    (__ubuf__ float*)mx.GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)privateTmp.GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)privateTmp[8192].GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)privateTmp[16384].GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)ph[24576].GetPhyAddr(),
                    scale,
                    rows);
                PipeBarrier<PIPE_ALL>();
              }
            } else if (accurate)
              SARA_FINISH(false);
            else
              SARA_FINISH(true);
#undef SARA_FINISH
          } else {
            if (accurate)
              SaraStreamRescale((__ubuf__ float*)acc.GetPhyAddr(),
                                (__ubuf__ float*)otmp.GetPhyAddr(),
                                (__ubuf__ float*)alphas[ps * 64].GetPhyAddr());
            else
              SaraNarrowRescale<half>(
                  (__ubuf__ float*)acc.GetPhyAddr(),
                  (__ubuf__ half*)obtmp.GetPhyAddr(),
                  (__ubuf__ float*)alphas[ps * 64].GetPhyAddr());
          }
          CrossCoreSetFlag<4, PIPE_V>(5);
        }
      }
    }

    if ASCEND_IS_AIV {
      SetFlag<HardEvent::V_MTE3>(0);
      WaitFlag<HardEvent::V_MTE3>(0);
      int valid = qend - qstart - (int)vid * 64;
      valid = valid < 0 ? 0 : valid > 64 ? 64 : valid;
      tl::ascend::copy_ub_to_gm<bfloat16_t, 128, 64>(
          O[((int64_t)(packed + vid * 64) * 8 + head) * 128],
          privateDiagonal ? ph[24576] : ph,
          8 * 128,
          valid,
          128);
      SetFlag<HardEvent::MTE3_V>(0);
    }
  }
  if ASCEND_IS_AIC {
    WaitFlag<HardEvent::MTE1_MTE2>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(1);
    WaitFlag<HardEvent::MTE1_MTE2>(2);
    WaitFlag<HardEvent::MTE1_MTE2>(4);
    WaitFlag<HardEvent::MTE1_MTE2>(5);
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);

    SaraStreamBothWaitFix(0);
    SaraStreamBothWaitFix(1);
    SaraStreamBothWaitFix(5);
  }
  if ASCEND_IS_AIV {
    for (int i = 2; i < 4; ++i) CrossCoreWaitFlag<4, PIPE_V>(i);
    WaitFlag<HardEvent::MTE3_V>(0);
  }
  PipeBarrier<PIPE_ALL>();
}
#endif  // SARA_PREFIX_STREAM_KERNEL_H
