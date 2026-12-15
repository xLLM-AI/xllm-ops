/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#ifndef MEGA_GDN_INPROJ_ND_MTP_DECODE_A5_KERNEL_H_
#define MEGA_GDN_INPROJ_ND_MTP_DECODE_A5_KERNEL_H_

#include <cstdint>
#include "kernel_operator.h"

namespace matmul {
__aicore__ inline void clearWorkspace(__gm__ uint8_t*) {}
}  // namespace matmul

namespace mega_gdn_inproj_mtp_a5 {

using namespace AscendC;

// Strictly disjoint FFTS cross-core sync flag IDs (0..10 out of 0..15, zero reuse across kernel)
constexpr uint16_t kFlagAicW1Bar0   = 0;   // Mode 0x0: all AICs finish QKV sub-wave 0 (+ BA)
constexpr uint16_t kFlagW1Ready0    = 1;   // Mode 0x2: each AIC wakes its 2 paired AIVs (sub-wave 0)
constexpr uint16_t kFlagAicW1Bar1   = 2;   // Mode 0x0: all AICs finish QKV sub-wave 1
constexpr uint16_t kFlagW1Ready1    = 3;   // Mode 0x2: each AIC wakes its 2 paired AIVs (sub-wave 1)
constexpr uint16_t kFlagAicW1Bar2   = 4;   // Mode 0x0: all AICs finish QKV sub-wave 2
constexpr uint16_t kFlagW1Ready2    = 5;   // Mode 0x2: each AIC wakes its 2 paired AIVs (sub-wave 2)
constexpr uint16_t kFlagAicW1Bar3   = 6;   // Mode 0x0: all AICs finish QKV sub-wave 3
constexpr uint16_t kFlagW1Ready3    = 7;   // Mode 0x2: each AIC wakes its 2 paired AIVs (sub-wave 3)
constexpr uint16_t kFlagAicWave2Bar = 8;   // Mode 0x0: all AICs finish Wave 2 (Z)
constexpr uint16_t kFlagWave2Ready  = 9;   // Mode 0x2: each AIC wakes its 2 paired AIVs (Wave 2 ready)
constexpr uint16_t kFlagAivConvBar  = 10;  // Mode 0x0: fallback Stage A Conv1d barrier (1-wave only)

__aicore__ inline void SignalAicQkvBar(uint32_t w) {
  switch (w) {
    case 0U: CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicW1Bar0); break;
    case 1U: CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicW1Bar1); break;
    case 2U: CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicW1Bar2); break;
    default: CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicW1Bar3); break;
  }
}

__aicore__ inline void WaitAicQkvBarAndWakeAiv(uint32_t w) {
  switch (w) {
    case 0U:
      CrossCoreWaitFlag(kFlagAicW1Bar0);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagW1Ready0);
      break;
    case 1U:
      CrossCoreWaitFlag(kFlagAicW1Bar1);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagW1Ready1);
      break;
    case 2U:
      CrossCoreWaitFlag(kFlagAicW1Bar2);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagW1Ready2);
      break;
    default:
      CrossCoreWaitFlag(kFlagAicW1Bar3);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagW1Ready3);
      break;
  }
}

__aicore__ inline void WaitAivQkvWave(int32_t w) {
  switch (w) {
    case 0: CrossCoreWaitFlag(kFlagW1Ready0); break;
    case 1: CrossCoreWaitFlag(kFlagW1Ready1); break;
    case 2: CrossCoreWaitFlag(kFlagW1Ready2); break;
    default: CrossCoreWaitFlag(kFlagW1Ready3); break;
  }
}

constexpr int32_t kHeadDim = 128;
constexpr int32_t kHeadStateElems = kHeadDim * kHeadDim;  // 16384
constexpr int32_t kMaxSeqLen = 17;
constexpr float kInvSqrtHeadDim = 0.08838834764831845f;   // 1 / sqrt(128)
constexpr float kRmsEps = 1e-6f;
constexpr float kInvHeadDim = 1.0f / 128.0f;

template <typename T, typename U>
struct IsSameT {
  static constexpr bool value = false;
};
template <typename T>
struct IsSameT<T, T> {
  static constexpr bool value = true;
};

// Adaptive L2 restraint: bypass L2 on large streaming SSM reads/writes (>= 8 MiB)
// so 64-128 MiB checkpoint writes never evict W_qkvz / hidden / wsQkv / wsZ from A5's 128 MiB L2!
template <typename StateT>
__aicore__ inline bool ShouldBypassL2SsmRead(int32_t B, int32_t NV) {
  return (static_cast<int64_t>(B) * static_cast<int64_t>(NV) * static_cast<int64_t>(sizeof(StateT))) >= 512LL;
}
template <typename StateT>
__aicore__ inline bool ShouldBypassL2SsmWrite(int32_t B, int32_t S, int32_t NV) {
  return (static_cast<int64_t>(B) * static_cast<int64_t>(S) * static_cast<int64_t>(NV) *
          static_cast<int64_t>(sizeof(StateT))) >= 512LL;
}

// Deterministic Multi-Sub-Wave Streaming QKV planner shared identically by AIC and AIV!
//   - B=32, NK=8, aiv=64 -> numQkvWaves=4 (2+2+2+2: 1 group/AIV/wave, ZERO idle bubbles!)
//   - B=16/24, NK=8, aiv=64 -> numQkvWaves=2 (4+4: 1-2 groups/AIV/wave, ZERO idle bubbles!)
//   - B=1..8 -> numQkvWaves=1 (classic 2-wave!)
__aicore__ inline void ResolveA5WavePlan(
    int32_t B, int32_t NK, int32_t NV, int32_t aivCoreNum,
    bool& useInlineGroup, int32_t& numQkvWaves) {
  const int32_t ratio = NV / NK;
  const int32_t totalGroups = B * NK;
  const int32_t totalHeads  = B * NV;
  const int32_t maxHeadsGroup = ((totalGroups + aivCoreNum - 1) / aivCoreNum) * ratio;
  const int32_t maxHeadsBal   = (totalHeads + aivCoreNum - 1) / aivCoreNum;
  useInlineGroup = (maxHeadsGroup <= maxHeadsBal);
  numQkvWaves = 1;
  if (!useInlineGroup || NK < 2) {
    return;
  }
  if ((NK % 4) == 0 && B * (NK / 4) >= aivCoreNum) {
    numQkvWaves = 4;
  } else if ((NK % 2) == 0 && B * (NK / 2) >= aivCoreNum) {
    numQkvWaves = 2;
  }
}

struct A5SubWavePlan {
  uint32_t segCount;
  uint32_t wStart[3];
  uint32_t dstCol[3];
  uint32_t cnt[3];
  uint32_t baStart;
  uint32_t baCnt;
  uint32_t baStep;
};

__aicore__ inline void BuildA5SubWavePlan(
    uint32_t aicIdx,
    uint32_t aicCoreNum,
    uint32_t nkHeads,
    uint32_t nvHeads,
    uint32_t hkBeg,
    uint32_t hkEnd,
    uint32_t baPanels,
    A5SubWavePlan& plan) {
  plan.segCount = 0U;
  plan.baStart = 0U;
  plan.baCnt = 0U;
  plan.baStep = aicCoreNum;
  if (aicIdx >= aicCoreNum) {
    return;
  }

  const uint32_t ratio = nvHeads / nkHeads;
  const uint32_t hkSpan = (hkEnd > hkBeg) ? (hkEnd - hkBeg) : 0U;
  const uint32_t qWStart = hkBeg * 8U;
  const uint32_t qCnt    = hkSpan * 8U;
  const uint32_t kWStart = (nkHeads + hkBeg) * 8U;
  const uint32_t kCnt    = hkSpan * 8U;
  const uint32_t vWStart = (2U * nkHeads + hkBeg * ratio) * 8U;
  const uint32_t vCnt    = hkSpan * ratio * 8U;

  // Fast Zero-Split 32-AIC Plan when ratio==2 and qCnt is divisible by 8
  if (aicCoreNum == 32U && ratio == 2U && qCnt > 0U && (qCnt % 8U) == 0U &&
      kCnt == qCnt && vCnt == 2U * qCnt) {
    const uint32_t perCore = qCnt / 8U;
    plan.segCount = 1U;
    if (aicIdx < 8U) {
      const uint32_t wS = qWStart + aicIdx * perCore;
      plan.wStart[0] = wS; plan.dstCol[0] = wS * 16U; plan.cnt[0] = perCore;
    } else if (aicIdx < 16U) {
      const uint32_t wS = kWStart + (aicIdx - 8U) * perCore;
      plan.wStart[0] = wS; plan.dstCol[0] = wS * 16U; plan.cnt[0] = perCore;
    } else {
      const uint32_t wS = vWStart + (aicIdx - 16U) * perCore;
      plan.wStart[0] = wS; plan.dstCol[0] = wS * 16U; plan.cnt[0] = perCore;
    }
    const uint32_t revIdx = 31U - aicIdx;
    if (revIdx < baPanels) {
      plan.baStart = revIdx;
      plan.baCnt = 1U + (baPanels - 1U - revIdx) / 32U;
      plan.baStep = 32U;
    }
    return;
  }

  const uint32_t subTotal = qCnt + kCnt + vCnt;
  if (subTotal > 0U) {
    const uint32_t myStart = (aicIdx * subTotal) / aicCoreNum;
    const uint32_t myEnd   = ((aicIdx + 1U) * subTotal) / aicCoreNum;
    const uint32_t segOffs[3]  = {0U, qCnt, qCnt + kCnt};
    const uint32_t segLens[3]  = {qCnt, kCnt, vCnt};
    const uint32_t segWBase[3] = {qWStart, kWStart, vWStart};
    for (uint32_t s = 0U; s < 3U; ++s) {
      const uint32_t lo = (myStart > segOffs[s]) ? myStart : segOffs[s];
      const uint32_t hi = (myEnd < segOffs[s] + segLens[s]) ? myEnd : (segOffs[s] + segLens[s]);
      if (hi > lo) {
        const uint32_t wS = segWBase[s] + (lo - segOffs[s]);
        const uint32_t idx = plan.segCount++;
        plan.wStart[idx] = wS;
        plan.dstCol[idx] = wS * 16U;
        plan.cnt[idx] = hi - lo;
      }
    }
  }
  const uint32_t revIdx = (aicCoreNum - 1U) - aicIdx;
  if (revIdx < baPanels) {
    plan.baStart = revIdx;
    plan.baCnt = 1U + (baPanels - 1U - revIdx) / aicCoreNum;
    plan.baStep = aicCoreNum;
  }
}

// ============================================================================
// A5 (DAV_3510) MTP AIC FAST-PATH ENGINE FOR K == 2048 (BM = 16, 32, 64; ANY M!)
//   - 3-Wave Early-Wake: Wave 1A wakes ALL 64 AIVs after only 25-50% of QKV!
//   - For M > 64 (e.g. M=128 at MTP B=32, S=4): BM=64 loops mBase=0, 64 per wave,
//     so Wave 1A (only 2 panels/AIC = 64 panels total = 4 MiB!) stays 100% L2-hot
//     on mBase=64, waking ALL 64 AIVs in ~7 us instead of 39 us, AND coalescing
//     up to 8 panels (128 cols) into 1 FixpipeParamsC310!
// ============================================================================
template <uint32_t BM>
class InProjNdMtpK2048A5Engine {
 public:
  static constexpr uint32_t kK = 2048;
  static constexpr uint32_t kMFractals = BM / 16;
  static constexpr uint32_t kPanelElems = 16U * kK;
  static constexpr uint32_t kBankElems = 2U * kPanelElems;   // 128 KiB (2 panels)
  static constexpr uint32_t kWeightBanks = (BM == 64U) ? 2U : 3U;
  static constexpr uint32_t kAbBanks = 2;
  static constexpr uint32_t kLocBanks = 2;
  static constexpr uint32_t kMaxFixPanels = 8;
  static constexpr uint32_t kLeafK2 = (BM == 64U) ? 256U : 512U;
  static constexpr uint32_t kLeafK1 = (BM == 16U) ? 1024U : ((BM == 32U) ? 512U : 256U);
  static constexpr uint32_t kA1Elems = BM * kK;
  static constexpr uint32_t kA2TotalElems = (BM == 16U) ? (16U * kK) : (kAbBanks * BM * kLeafK2);
  static constexpr uint32_t kB2BankElems = (BM == 64U) ? 8192U : 16384U;
  static constexpr uint32_t kPanelLocElems = BM * 16U;
  static constexpr uint32_t kLocBankElems = kMaxFixPanels * kPanelLocElems;

  static_assert((kA1Elems + kWeightBanks * kBankElems) * 2 <= 524288, "A5 L1 <= 512 KiB");
  static_assert(kA2TotalElems * 2 <= 65536, "A5 L0A <= 64 KiB");
  static_assert(kAbBanks * kB2BankElems * 2 <= 65536, "A5 L0B <= 64 KiB");
  static_assert(kLocBanks * kLocBankElems * 4 <= 262144, "A5 L0C <= 256 KiB");

  __aicore__ inline InProjNdMtpK2048A5Engine() {}

  __aicore__ inline void Run(
      GM_ADDR hiddenGmAddr,
      GM_ADDR qkvzWeightGmAddr,
      GM_ADDR baWeightGmAddr,
      GM_ADDR wsQkvGmAddr,
      GM_ADDR wsZGmAddr,
      GM_ADDR wsBaGmAddr,
      uint32_t totalM,
      uint32_t nkHeads,
      uint32_t nvHeads,
      uint32_t numQkvWaves,
      uint32_t convDim,
      uint32_t valueDim,
      uint32_t baStride,
      uint32_t aicCoreNum) {
    M_ = totalM;
    baRows_ = 2U * nvHeads;
    curLocBank_ = 0U;
    leafCounter_ = 0U;
    a1Loaded_ = false;
    a1NeedWait_ = false;
    a2Loaded_ = false;
    loadedMBase_ = 0xFFFFFFFFU;

    const uint32_t aicIdx = static_cast<uint32_t>(GetBlockIdx());

    pipe_.InitBuffer(a1Buffer_, kA1Elems * sizeof(bfloat16_t));
    pipe_.InitBuffer(b1Buffer_, kWeightBanks * kBankElems * sizeof(bfloat16_t));
    pipe_.InitBuffer(a2Buffer_, kA2TotalElems * sizeof(bfloat16_t));
    pipe_.InitBuffer(b2Buffer_, kAbBanks * kB2BankElems * sizeof(bfloat16_t));
    pipe_.InitBuffer(cBuffer_, kLocBanks * kLocBankElems * sizeof(float));

    a1_ = a1Buffer_.Get<bfloat16_t>();
    b1_ = b1Buffer_.Get<bfloat16_t>();
    a2_ = a2Buffer_.Get<bfloat16_t>();
    b2_ = b2Buffer_.Get<bfloat16_t>();
    cBuf_ = cBuffer_.Get<float>();

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hiddenGmAddr),
                         static_cast<uint64_t>(M_) * kK);
    wQkvzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzWeightGmAddr),
                             static_cast<uint64_t>(convDim + valueDim) * kK);
    // Single-pass weights (M <= BM): bypass L2 allocation; keep L2 ON for M > BM (92% L2 hit across mBase)!
    if (M_ <= BM) {
      wQkvzGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    wBaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(baWeightGmAddr),
                           static_cast<uint64_t>(baRows_) * kK);
    wsQkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsQkvGmAddr),
                             static_cast<uint64_t>(M_) * convDim);
    wsZGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsZGmAddr),
                           static_cast<uint64_t>(M_) * valueDim);
    wsBaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBaGmAddr),
                            static_cast<uint64_t>(M_) * baStride);

    a1Ready_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
    a1Free_  = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
    for (uint32_t b = 0; b < kWeightBanks; ++b) {
      bReady_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
      bFree_[b]  = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
      SetFlag<HardEvent::MTE1_MTE2>(bFree_[b]);
    }
    for (uint32_t b = 0; b < kAbBanks; ++b) {
      abReady_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_M>());
      abFree_[b]  = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_MTE1>());
      SetFlag<HardEvent::M_MTE1>(abFree_[b]);
    }
    for (uint32_t b = 0; b < kLocBanks; ++b) {
      locReady_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_FIX>());
      locFree_[b]  = static_cast<event_t>(pipe_.AllocEventID<HardEvent::FIX_M>());
      SetFlag<HardEvent::FIX_M>(locFree_[b]);
    }

    copyB1_.ndNum = 1;
    copyB1_.nValue = 16U;
    copyB1_.dValue = kK;
    copyB1_.srcDValue = kK;
    copyB1_.dstNzC0Stride = 16U;
    copyB1_.dstNzNStride = 1;

    copyB2_.ndNum = 1;
    copyB2_.nValue = 32U;
    copyB2_.dValue = kK;
    copyB2_.srcDValue = kK;
    copyB2_.dstNzC0Stride = 32U;
    copyB2_.dstNzNStride = 1;

    loadALeaf_.mStartPosition = 0;
    loadALeaf_.kStartPosition = 0;
    loadALeaf_.mStep = kMFractals;
    loadALeaf_.kStep = static_cast<uint16_t>(kLeafK2 / 16U);
    loadALeaf_.srcStride = static_cast<int32_t>(kMFractals);
    loadALeaf_.dstStride = kMFractals;
    loadALeaf_.ifTranspose = false;

    loadB1_.repeatTimes = static_cast<uint8_t>(kLeafK1 / 16U);
    loadB1_.srcStride = 1;
    loadB1_.dstGap = 0;
    loadB1_.ifTranspose = false;

    loadB2_.repeatTimes = static_cast<uint8_t>((kLeafK2 / 16U) * 2U);
    loadB2_.srcStride = 1;
    loadB2_.dstGap = 0;
    loadB2_.ifTranspose = false;

    mm1Init_.m = BM;
    mm1Init_.n = 16U;
    mm1Init_.k = kLeafK1;
    mm1Init_.cmatrixInitVal = true;
    mm1Init_.unitFlag = 0;
    mm1Accum_ = mm1Init_;
    mm1Accum_.cmatrixInitVal = false;

    mm2Init_.m = BM;
    mm2Init_.n = 32U;
    mm2Init_.k = kLeafK2;
    mm2Init_.cmatrixInitVal = true;
    mm2Init_.unitFlag = 0;
    mm2Accum_ = mm2Init_;
    mm2Accum_.cmatrixInitVal = false;

    const uint32_t convPanels = convDim / 16U;
    const uint32_t zPanels = valueDim / 16U;
    const uint32_t baPanels = (baRows_ + 15U) / 16U;
    const uint32_t hkStep = nkHeads / numQkvWaves;
    const uint32_t mCount = (M_ + BM - 1U) / BM;
    const uint32_t zStart = (aicIdx < aicCoreNum) ? ((aicIdx * zPanels) / aicCoreNum) : 0U;
    const uint32_t zEnd   = (aicIdx < aicCoreNum) ? (((aicIdx + 1U) * zPanels) / aicCoreNum) : 0U;

    // ==================== UNIFIED MULTI-WAVE QKV (+ BA on w==0) + ZIG-ZAG mBase + CROSS-WAVE PREFETCH ====================
    A5SubWavePlan curPlan{};
    BuildA5SubWavePlan(aicIdx, aicCoreNum, nkHeads, nvHeads, 0U, hkStep, baPanels, curPlan);
    uint32_t preloadedBursts = 0U;
    bool revM = false;

    for (uint32_t w = 0U; w < numQkvWaves; ++w) {
      if (curPlan.segCount > 0U || curPlan.baCnt > 0U) {
        for (uint32_t step = 0U; step < mCount; ++step) {
          const uint32_t mi = revM ? (mCount - 1U - step) : step;
          const uint32_t mBase = mi * BM;
          const uint32_t mValid = (M_ - mBase < BM) ? (M_ - mBase) : BM;
          EnsureResidentA(mBase, mValid);
          for (uint32_t s = 0U; s < curPlan.segCount; ++s) {
            RunContiguousRange(mBase, mValid, false, curPlan.wStart[s], curPlan.cnt[s],
                               wsQkvGm_, curPlan.dstCol[s], convDim, preloadedBursts);
            preloadedBursts = 0U;
          }
          for (uint32_t i = 0U; i < curPlan.baCnt; ++i) {
            const uint32_t bp = curPlan.baStart + i * curPlan.baStep;
            RunContiguousRange(mBase, mValid, true, bp, 1U, wsBaGm_, bp * 16U, baStride, 0U);
          }
        }
        if (mCount > 1U) {
          revM = !revM;
        }
      }

      SignalAicQkvBar(w);

      // Overlap next wave's weight prefetch with inter-AIC barrier when Zig-Zag a1_ already matches next first mBase!
      const uint32_t nextFirstMBase = (revM ? (mCount - 1U) : 0U) * BM;
      A5SubWavePlan nextPlan{};
      if (w + 1U < numQkvWaves) {
        BuildA5SubWavePlan(aicIdx, aicCoreNum, nkHeads, nvHeads,
                           (w + 1U) * hkStep, (w + 2U) * hkStep, 0U, nextPlan);
        if (a1Loaded_ && loadedMBase_ == nextFirstMBase && nextPlan.segCount > 0U) {
          const uint32_t chunkP = (nextPlan.cnt[0] > kMaxFixPanels) ? kMaxFixPanels : nextPlan.cnt[0];
          preloadedBursts = PrefetchChunkStart(nextPlan.wStart[0], chunkP);
        }
      } else if (a1Loaded_ && loadedMBase_ == nextFirstMBase && zEnd > zStart) {
        const uint32_t zCnt = zEnd - zStart;
        const uint32_t chunkP = (zCnt > kMaxFixPanels) ? kMaxFixPanels : zCnt;
        preloadedBursts = PrefetchChunkStart(convPanels + zStart, chunkP);
      }

      WaitAicQkvBarAndWakeAiv(w);
      curPlan = nextPlan;
    }

    // ==================== WAVE 2: Z (ZIG-ZAG mBase + ALREADY PRELOADED IN b1_!) ====================
    if (zEnd > zStart) {
      for (uint32_t step = 0U; step < mCount; ++step) {
        const uint32_t mi = revM ? (mCount - 1U - step) : step;
        const uint32_t mBase = mi * BM;
        const uint32_t mValid = (M_ - mBase < BM) ? (M_ - mBase) : BM;
        EnsureResidentA(mBase, mValid);
        RunContiguousRange(mBase, mValid, false, convPanels + zStart, zEnd - zStart,
                           wsZGm_, zStart * 16U, valueDim, preloadedBursts);
        preloadedBursts = 0U;
      }
    }
    CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave2Bar);
    CrossCoreWaitFlag(kFlagAicWave2Bar);
    CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave2Ready);

    if (a1NeedWait_) {
      WaitFlag<HardEvent::MTE2_MTE1>(a1Ready_);
      a1NeedWait_ = false;
    }
    for (uint32_t b = 0; b < kWeightBanks; ++b) {
      WaitFlag<HardEvent::MTE1_MTE2>(bFree_[b]);
      pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(bReady_[b]);
      pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(bFree_[b]);
    }
    for (uint32_t b = 0; b < kAbBanks; ++b) {
      WaitFlag<HardEvent::M_MTE1>(abFree_[b]);
      pipe_.ReleaseEventID<HardEvent::MTE1_M>(abReady_[b]);
      pipe_.ReleaseEventID<HardEvent::M_MTE1>(abFree_[b]);
    }
    for (uint32_t b = 0; b < kLocBanks; ++b) {
      WaitFlag<HardEvent::FIX_M>(locFree_[b]);
      pipe_.ReleaseEventID<HardEvent::M_FIX>(locReady_[b]);
      pipe_.ReleaseEventID<HardEvent::FIX_M>(locFree_[b]);
    }
    pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(a1Ready_);
    pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(a1Free_);
    PipeBarrier<PIPE_ALL>();
    pipe_.Destroy();
  }

 private:
  __aicore__ inline void EnsureResidentA(uint32_t mBase, uint32_t mValid) {
    if (a1Loaded_ && loadedMBase_ == mBase) {
      return;
    }
    if (a1Loaded_) {
      if (a1NeedWait_) {
        WaitFlag<HardEvent::MTE2_MTE1>(a1Ready_);
        a1NeedWait_ = false;
      }
      SetFlag<HardEvent::MTE1_MTE2>(a1Free_);
      WaitFlag<HardEvent::MTE1_MTE2>(a1Free_);
    }
    Nd2NzParams copyA{};
    copyA.ndNum = 1;
    copyA.nValue = static_cast<uint16_t>(mValid);
    copyA.dValue = kK;
    copyA.srcDValue = kK;
    copyA.dstNzC0Stride = static_cast<uint16_t>(BM);
    copyA.dstNzNStride = 1;
    DataCopy(a1_, xGm_[static_cast<uint64_t>(mBase) * kK], copyA);
    SetFlag<HardEvent::MTE2_MTE1>(a1Ready_);
    a1Loaded_ = true;
    a1NeedWait_ = true;
    a2Loaded_ = false;
    loadedMBase_ = mBase;
  }

  __aicore__ inline void CopyBurst(uint32_t bank, bool isBa, uint32_t pStart, uint32_t cnt) {
    const uint64_t wOff = static_cast<uint64_t>(pStart) * 16ULL * kK;
    if (isBa) {
      const uint32_t rowStart = pStart * 16U;
      const uint32_t rem = (baRows_ > rowStart) ? (baRows_ - rowStart) : 0U;
      const uint32_t actualRows = (rem < cnt * 16U) ? rem : (cnt * 16U);
      Nd2NzParams cp{};
      cp.ndNum = 1;
      cp.nValue = static_cast<uint16_t>(actualRows);
      cp.dValue = kK;
      cp.srcDValue = kK;
      cp.dstNzC0Stride = static_cast<uint16_t>(cnt * 16U);
      cp.dstNzNStride = 1;
      DataCopy(b1_[bank * kBankElems], wBaGm_[wOff], cp);
    } else if (cnt == 2U) {
      DataCopy(b1_[bank * kBankElems], wQkvzGm_[wOff], copyB2_);
    } else {
      DataCopy(b1_[bank * kBankElems], wQkvzGm_[wOff], copyB1_);
    }
  }

  __aicore__ inline void EnsureResidentA2() {
    if constexpr (BM == 16U) {
      if (!a2Loaded_) {
#pragma unroll
        for (uint32_t lf = 0; lf < 4U; ++lf) {
          LoadData(a2_[lf * 16U * kLeafK2], a1_[lf * 16U * kLeafK2], loadALeaf_);
        }
        a2Loaded_ = true;
      }
    }
  }

  __aicore__ inline uint32_t PrefetchChunkStart(uint32_t pStart, uint32_t numPanels) {
    const uint32_t numBursts = (numPanels + 1U) / 2U;
    const uint32_t prefDepth = (numBursts < kWeightBanks) ? numBursts : kWeightBanks;
    for (uint32_t s = 0; s < prefDepth; ++s) {
      const uint32_t pOff = s * 2U;
      const uint32_t cnt = (numPanels - pOff >= 2U) ? 2U : 1U;
      WaitFlag<HardEvent::MTE1_MTE2>(bFree_[s]);
      CopyBurst(s, false, pStart + pOff, cnt);
      SetFlag<HardEvent::MTE2_MTE1>(bReady_[s]);
    }
    return prefDepth;
  }

  __aicore__ inline void RunChunk(
      uint32_t mBase, uint32_t mValid, bool isBa, uint32_t pStart, uint32_t numPanels,
      const GlobalTensor<bfloat16_t>& dstGm, uint32_t dstColStart, uint32_t dstRowStride,
      uint32_t preloadedBursts) {
    const uint32_t numBursts = (numPanels + 1U) / 2U;
    const uint32_t prefDepth = (numBursts < kWeightBanks) ? numBursts : kWeightBanks;
    for (uint32_t s = preloadedBursts; s < prefDepth; ++s) {
      const uint32_t pOff = s * 2U;
      const uint32_t cnt = (numPanels - pOff >= 2U) ? 2U : 1U;
      WaitFlag<HardEvent::MTE1_MTE2>(bFree_[s]);
      CopyBurst(s, isBa, pStart + pOff, cnt);
      SetFlag<HardEvent::MTE2_MTE1>(bReady_[s]);
    }
    if (a1NeedWait_) {
      WaitFlag<HardEvent::MTE2_MTE1>(a1Ready_);
      a1NeedWait_ = false;
    }

    const uint32_t locBank = curLocBank_;
    auto accBase = cBuf_[locBank * kLocBankElems];
    bool locWaited = false;
    constexpr uint32_t kLeaves2 = kK / kLeafK2;
    constexpr uint32_t kLeaves1 = kK / kLeafK1;

    for (uint32_t bi = 0; bi < numBursts; ++bi) {
      const uint32_t bank = bi % kWeightBanks;
      const uint32_t pOff = bi * 2U;
      const uint32_t cnt = (numPanels - pOff >= 2U) ? 2U : 1U;

      WaitFlag<HardEvent::MTE2_MTE1>(bReady_[bank]);
      EnsureResidentA2();

      auto accTile = accBase[pOff * kPanelLocElems];
      if (cnt == 2U) {
        for (uint32_t lf = 0; lf < kLeaves2; ++lf) {
          const uint32_t abBank = (leafCounter_++) & 1U;
          WaitFlag<HardEvent::M_MTE1>(abFree_[abBank]);
          auto bTile = b2_[abBank * kB2BankElems];
          LocalTensor<bfloat16_t> aTile;
          if constexpr (BM == 16U) {
            aTile = a2_[lf * 16U * kLeafK2];
          } else {
            aTile = a2_[abBank * BM * kLeafK2];
            LoadData(aTile, a1_[lf * BM * kLeafK2], loadALeaf_);
          }
          LoadData(bTile, b1_[bank * kBankElems + lf * 32U * kLeafK2], loadB2_);
          SetFlag<HardEvent::MTE1_M>(abReady_[abBank]);

          if (lf + 1U == kLeaves2) {
            SetFlag<HardEvent::MTE1_MTE2>(bFree_[bank]);
            const uint32_t nextBi = bi + kWeightBanks;
            if (nextBi < numBursts) {
              const uint32_t nOff = nextBi * 2U;
              const uint32_t nCnt = (numPanels - nOff >= 2U) ? 2U : 1U;
              WaitFlag<HardEvent::MTE1_MTE2>(bFree_[bank]);
              CopyBurst(bank, isBa, pStart + nOff, nCnt);
              SetFlag<HardEvent::MTE2_MTE1>(bReady_[bank]);
            }
          }

          WaitFlag<HardEvent::MTE1_M>(abReady_[abBank]);
          if (!locWaited) {
            WaitFlag<HardEvent::FIX_M>(locFree_[locBank]);
            locWaited = true;
          }
          Mmad(accTile, aTile, bTile, (lf == 0U) ? mm2Init_ : mm2Accum_);
          PipeBarrier<PIPE_M>();
          SetFlag<HardEvent::M_MTE1>(abFree_[abBank]);
        }
      } else {
        for (uint32_t lf = 0; lf < kLeaves1; ++lf) {
          const uint32_t abBank = (leafCounter_++) & 1U;
          WaitFlag<HardEvent::M_MTE1>(abFree_[abBank]);
          auto bTile = b2_[abBank * kB2BankElems];
          LocalTensor<bfloat16_t> aTile;
          if constexpr (BM == 16U) {
            aTile = a2_[lf * 16U * kLeafK1];
          } else {
            aTile = a2_[abBank * BM * kLeafK1];
            LoadData(aTile, a1_[lf * BM * kLeafK1], loadALeaf_);
          }
          LoadData(bTile, b1_[bank * kBankElems + lf * 16U * kLeafK1], loadB1_);
          SetFlag<HardEvent::MTE1_M>(abReady_[abBank]);

          if (lf + 1U == kLeaves1) {
            SetFlag<HardEvent::MTE1_MTE2>(bFree_[bank]);
            const uint32_t nextBi = bi + kWeightBanks;
            if (nextBi < numBursts) {
              const uint32_t nOff = nextBi * 2U;
              const uint32_t nCnt = (numPanels - nOff >= 2U) ? 2U : 1U;
              WaitFlag<HardEvent::MTE1_MTE2>(bFree_[bank]);
              CopyBurst(bank, isBa, pStart + nOff, nCnt);
              SetFlag<HardEvent::MTE2_MTE1>(bReady_[bank]);
            }
          }

          WaitFlag<HardEvent::MTE1_M>(abReady_[abBank]);
          if (!locWaited) {
            WaitFlag<HardEvent::FIX_M>(locFree_[locBank]);
            locWaited = true;
          }
          Mmad(accTile, aTile, bTile, (lf == 0U) ? mm1Init_ : mm1Accum_);
          PipeBarrier<PIPE_M>();
          SetFlag<HardEvent::M_MTE1>(abFree_[abBank]);
        }
      }
    }

    SetFlag<HardEvent::M_FIX>(locReady_[locBank]);
    WaitFlag<HardEvent::M_FIX>(locReady_[locBank]);
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> store{};
    store.nSize = static_cast<uint16_t>(numPanels * 16U);
    store.mSize = static_cast<uint16_t>(mValid);
    store.srcStride = static_cast<uint16_t>(BM);
    store.dstStride = dstRowStride;
    store.quantPre = QuantMode_t::F322BF16;
    store.unitFlag = 0;
    store.dualDstCtl = 0;
    store.params.ndNum = 1;
    store.params.srcNdStride = 0;
    store.params.dstNdStride = 0;
    const uint64_t dstOff = static_cast<uint64_t>(mBase) * dstRowStride + dstColStart;
    Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(dstGm[dstOff], accBase, store);
    SetFlag<HardEvent::FIX_M>(locFree_[locBank]);
    curLocBank_ ^= 1U;
  }

  __aicore__ inline void RunContiguousRange(
      uint32_t mBase, uint32_t mValid, bool isBa, uint32_t rangeStart, uint32_t rangePanels,
      const GlobalTensor<bfloat16_t>& dstGm, uint32_t dstColOff, uint32_t dstRowStride,
      uint32_t preloadedBursts = 0U) {
    uint32_t done = 0U;
    while (done < rangePanels) {
      const uint32_t rem = rangePanels - done;
      const uint32_t chunkP = (rem > kMaxFixPanels) ? kMaxFixPanels : rem;
      RunChunk(mBase, mValid, isBa, rangeStart + done, chunkP, dstGm, dstColOff + done * 16U, dstRowStride,
               (done == 0U) ? preloadedBursts : 0U);
      done += chunkP;
    }
  }

  TPipe pipe_;
  TBuf<TPosition::A1> a1Buffer_;
  TBuf<TPosition::B1> b1Buffer_;
  TBuf<TPosition::A2> a2Buffer_;
  TBuf<TPosition::B2> b2Buffer_;
  TBuf<TPosition::CO1> cBuffer_;

  LocalTensor<bfloat16_t> a1_, b1_, a2_, b2_;
  LocalTensor<float> cBuf_;
  GlobalTensor<bfloat16_t> xGm_, wQkvzGm_, wBaGm_, wsQkvGm_, wsZGm_, wsBaGm_;

  Nd2NzParams copyB1_{}, copyB2_{};
  LoadData2DParamsV2 loadALeaf_{};
  LoadData2DParams loadB1_{}, loadB2_{};
  MmadParams mm1Init_{}, mm1Accum_{}, mm2Init_{}, mm2Accum_{};

  event_t bReady_[kWeightBanks], bFree_[kWeightBanks];
  event_t abReady_[kAbBanks], abFree_[kAbBanks];
  event_t locReady_[kLocBanks], locFree_[kLocBanks];
  event_t a1Ready_, a1Free_;

  uint32_t M_ = 0;
  uint32_t baRows_ = 0;
  uint32_t curLocBank_ = 0;
  uint32_t leafCounter_ = 0;
  bool a1Loaded_ = false;
  bool a1NeedWait_ = false;
  bool a2Loaded_ = false;
  uint32_t loadedMBase_ = 0xFFFFFFFFU;
};

// ============================================================================
// A5 (DAV_3510) MTP AIC GENERAL-K FALLBACK ENGINE (K != 2048, supports 3-wave!)
// ============================================================================
template <uint32_t BM>
class InProjNdMtpAicA5Engine {
 public:
  static constexpr uint32_t kStageK = 256;
  static constexpr uint32_t kLeafK = 64;
  static constexpr uint32_t kLeafKWide = 128;
  static constexpr uint32_t kMaxPanels = 8;
  static constexpr uint32_t kMaxBN = kMaxPanels * 16;
  static constexpr uint32_t kWeightBanks = 3;
  static constexpr uint32_t kAbBanks = 2;
  static constexpr uint32_t kLocBanks = 2;
  static constexpr uint32_t kMFractals = BM / 16;

  static constexpr uint32_t kA1CapElems = 131072;
  static constexpr uint32_t kA1StageElems = BM * kStageK;
  static constexpr uint32_t kB1BankElems = kMaxBN * kStageK;
  static constexpr uint32_t kA2BankElems = BM * kLeafKWide;
  static constexpr uint32_t kB2BankElems = kMaxBN * kLeafKWide;
  static constexpr uint32_t kLocBankElems = BM * kMaxBN;

  static_assert((kA1CapElems + kWeightBanks * kB1BankElems) * 2 <= 524288, "A5 L1 <= 512 KiB");
  static_assert(kWeightBanks * kA1StageElems <= kA1CapElems, "Staged A1 fits in L1 A1 cap");
  static_assert(kAbBanks * kA2BankElems * 2 <= 65536, "A5 L0A <= 64 KiB");
  static_assert(kAbBanks * kB2BankElems * 2 <= 65536, "A5 L0B <= 64 KiB");
  static_assert(kLocBanks * kLocBankElems * 4 <= 262144, "A5 L0C <= 256 KiB");

  __aicore__ inline InProjNdMtpAicA5Engine() {}

  __aicore__ inline void Run(
      GM_ADDR hiddenGmAddr,
      GM_ADDR qkvzWeightGmAddr,
      GM_ADDR baWeightGmAddr,
      GM_ADDR wsQkvGmAddr,
      GM_ADDR wsZGmAddr,
      GM_ADDR wsBaGmAddr,
      uint32_t totalM,
      uint32_t kSize,
      uint32_t nkHeads,
      uint32_t nvHeads,
      uint32_t numQkvWaves,
      uint32_t convDim,
      uint32_t valueDim,
      uint32_t baStride,
      uint32_t aicCoreNum) {
    M_ = totalM;
    K_ = kSize;
    baRows_ = 2U * nvHeads;
    numSegments_ = (K_ + kStageK - 1U) / kStageK;
    residentA_ = (static_cast<uint64_t>(BM) * static_cast<uint64_t>(K_) <= kA1CapElems);
    curLocBank_ = 0U;
    leafCounter_ = 0U;
    a1Loaded_ = false;
    a1NeedWait_ = false;
    loadedMBase_ = 0xFFFFFFFFU;

    const uint32_t aicIdx = static_cast<uint32_t>(GetBlockIdx());

    pipe_.InitBuffer(a1Buffer_, kA1CapElems * sizeof(bfloat16_t));
    pipe_.InitBuffer(b1Buffer_, kWeightBanks * kB1BankElems * sizeof(bfloat16_t));
    pipe_.InitBuffer(a2Buffer_, kAbBanks * kA2BankElems * sizeof(bfloat16_t));
    pipe_.InitBuffer(b2Buffer_, kAbBanks * kB2BankElems * sizeof(bfloat16_t));
    pipe_.InitBuffer(cBuffer_, kLocBanks * kLocBankElems * sizeof(float));

    a1_ = a1Buffer_.Get<bfloat16_t>();
    b1_ = b1Buffer_.Get<bfloat16_t>();
    a2_ = a2Buffer_.Get<bfloat16_t>();
    b2_ = b2Buffer_.Get<bfloat16_t>();
    cBuf_ = cBuffer_.Get<float>();

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hiddenGmAddr),
                         static_cast<uint64_t>(M_) * K_);
    wQkvzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzWeightGmAddr),
                             static_cast<uint64_t>(convDim + valueDim) * K_);
    if (M_ <= BM) {
      wQkvzGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    wBaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(baWeightGmAddr),
                           static_cast<uint64_t>(baRows_) * K_);
    wsQkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsQkvGmAddr),
                             static_cast<uint64_t>(M_) * convDim);
    wsZGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsZGmAddr),
                           static_cast<uint64_t>(M_) * valueDim);
    wsBaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBaGmAddr),
                            static_cast<uint64_t>(M_) * baStride);

    a1Ready_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
    a1Free_  = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
    for (uint32_t b = 0; b < kWeightBanks; ++b) {
      bReady_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
      bFree_[b]  = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
      SetFlag<HardEvent::MTE1_MTE2>(bFree_[b]);
    }
    for (uint32_t b = 0; b < kAbBanks; ++b) {
      abReady_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_M>());
      abFree_[b]  = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_MTE1>());
      SetFlag<HardEvent::M_MTE1>(abFree_[b]);
    }
    for (uint32_t b = 0; b < kLocBanks; ++b) {
      locReady_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_FIX>());
      locFree_[b]  = static_cast<event_t>(pipe_.AllocEventID<HardEvent::FIX_M>());
      SetFlag<HardEvent::FIX_M>(locFree_[b]);
    }

    const uint32_t convPanels = convDim / 16U;
    const uint32_t zPanels = valueDim / 16U;
    const uint32_t baPanels = (baRows_ + 15U) / 16U;
    const uint32_t hkStep = nkHeads / numQkvWaves;
    const uint32_t mCount = (M_ + BM - 1U) / BM;
    bool revM = false;

    for (uint32_t w = 0U; w < numQkvWaves; ++w) {
      A5SubWavePlan plan{};
      BuildA5SubWavePlan(aicIdx, aicCoreNum, nkHeads, nvHeads,
                         w * hkStep, (w + 1U) * hkStep, (w == 0U) ? baPanels : 0U, plan);
      if (plan.segCount > 0U || plan.baCnt > 0U) {
        for (uint32_t step = 0U; step < mCount; ++step) {
          const uint32_t mi = revM ? (mCount - 1U - step) : step;
          const uint32_t mBase = mi * BM;
          const uint32_t mValid = (M_ - mBase < BM) ? (M_ - mBase) : BM;
          if (residentA_) EnsureResidentA(mBase, mValid);
          for (uint32_t s = 0U; s < plan.segCount; ++s) {
            ComputePanelRange(mBase, mValid, false, plan.wStart[s], plan.cnt[s], wsQkvGm_, plan.dstCol[s], convDim);
          }
          for (uint32_t i = 0U; i < plan.baCnt; ++i) {
            const uint32_t bp = plan.baStart + i * plan.baStep;
            ComputePanelChunk(mBase, mValid, true, bp, 1U, wsBaGm_, bp * 16U, baStride);
          }
        }
        if (mCount > 1U) {
          revM = !revM;
        }
      }
      SignalAicQkvBar(w);
      WaitAicQkvBarAndWakeAiv(w);
    }

    if (aicIdx < aicCoreNum) {
      const uint32_t zStart = (aicIdx * zPanels) / aicCoreNum;
      const uint32_t zEnd   = ((aicIdx + 1U) * zPanels) / aicCoreNum;
      if (zEnd > zStart) {
        for (uint32_t step = 0U; step < mCount; ++step) {
          const uint32_t mi = revM ? (mCount - 1U - step) : step;
          const uint32_t mBase = mi * BM;
          const uint32_t mValid = (M_ - mBase < BM) ? (M_ - mBase) : BM;
          if (residentA_) EnsureResidentA(mBase, mValid);
          ComputePanelRange(mBase, mValid, false, convPanels + zStart, zEnd - zStart,
                            wsZGm_, zStart * 16U, valueDim);
        }
      }
    }
    CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave2Bar);
    CrossCoreWaitFlag(kFlagAicWave2Bar);
    CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave2Ready);

    if (a1NeedWait_) {
      WaitFlag<HardEvent::MTE2_MTE1>(a1Ready_);
      a1NeedWait_ = false;
    }
    for (uint32_t b = 0; b < kWeightBanks; ++b) {
      WaitFlag<HardEvent::MTE1_MTE2>(bFree_[b]);
      pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(bReady_[b]);
      pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(bFree_[b]);
    }
    for (uint32_t b = 0; b < kAbBanks; ++b) {
      WaitFlag<HardEvent::M_MTE1>(abFree_[b]);
      pipe_.ReleaseEventID<HardEvent::MTE1_M>(abReady_[b]);
      pipe_.ReleaseEventID<HardEvent::M_MTE1>(abFree_[b]);
    }
    for (uint32_t b = 0; b < kLocBanks; ++b) {
      WaitFlag<HardEvent::FIX_M>(locFree_[b]);
      pipe_.ReleaseEventID<HardEvent::M_FIX>(locReady_[b]);
      pipe_.ReleaseEventID<HardEvent::FIX_M>(locFree_[b]);
    }
    pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(a1Ready_);
    pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(a1Free_);
    PipeBarrier<PIPE_ALL>();
    pipe_.Destroy();
  }

 private:
  __aicore__ inline void EnsureResidentA(uint32_t mBase, uint32_t mValid) {
    if (a1Loaded_ && loadedMBase_ == mBase) return;
    if (a1Loaded_) {
      if (a1NeedWait_) {
        WaitFlag<HardEvent::MTE2_MTE1>(a1Ready_);
        a1NeedWait_ = false;
      }
      SetFlag<HardEvent::MTE1_MTE2>(a1Free_);
      WaitFlag<HardEvent::MTE1_MTE2>(a1Free_);
    }
    Nd2NzParams copyA{};
    copyA.ndNum = 1;
    copyA.nValue = static_cast<uint16_t>(mValid);
    copyA.dValue = K_;
    copyA.srcDValue = K_;
    copyA.dstNzC0Stride = static_cast<uint16_t>(BM);
    copyA.dstNzNStride = 1;
    DataCopy(a1_, xGm_[static_cast<uint64_t>(mBase) * K_], copyA);
    SetFlag<HardEvent::MTE2_MTE1>(a1Ready_);
    a1Loaded_ = true;
    a1NeedWait_ = true;
    loadedMBase_ = mBase;
  }

  __aicore__ inline void CopyStage(
      uint32_t mBase, uint32_t mValid, uint32_t bank, bool isBa, uint32_t pStart, uint32_t P, uint32_t seg) {
    const uint32_t kOff = seg * kStageK;
    const uint32_t segK = (K_ - kOff < kStageK) ? (K_ - kOff) : kStageK;
    if (!residentA_) {
      Nd2NzParams copyA{};
      copyA.ndNum = 1;
      copyA.nValue = static_cast<uint16_t>(mValid);
      copyA.dValue = segK;
      copyA.srcDValue = K_;
      copyA.dstNzC0Stride = static_cast<uint16_t>(BM);
      copyA.dstNzNStride = 1;
      const uint64_t aOff = static_cast<uint64_t>(mBase) * K_ + kOff;
      DataCopy(a1_[bank * kA1StageElems], xGm_[aOff], copyA);
    }
    uint32_t actualRows = P * 16U;
    if (isBa) {
      const uint32_t rowStart = pStart * 16U;
      const uint32_t rem = (baRows_ > rowStart) ? (baRows_ - rowStart) : 0U;
      actualRows = (rem < actualRows) ? rem : actualRows;
    }
    Nd2NzParams copyB{};
    copyB.ndNum = 1;
    copyB.nValue = static_cast<uint16_t>(actualRows);
    copyB.dValue = segK;
    copyB.srcDValue = K_;
    copyB.dstNzC0Stride = static_cast<uint16_t>(P * 16U);
    copyB.dstNzNStride = 1;
    const uint64_t wOff = static_cast<uint64_t>(pStart) * 16ULL * K_ + kOff;
    if (isBa) {
      DataCopy(b1_[bank * kB1BankElems], wBaGm_[wOff], copyB);
    } else {
      DataCopy(b1_[bank * kB1BankElems], wQkvzGm_[wOff], copyB);
    }
  }

  __aicore__ inline void ComputePanelChunk(
      uint32_t mBase, uint32_t mValid, bool isBa, uint32_t pStart, uint32_t P,
      const GlobalTensor<bfloat16_t>& dstGm, uint32_t dstColStart, uint32_t dstRowStride) {
    const uint32_t prefDepth = (numSegments_ < kWeightBanks) ? numSegments_ : kWeightBanks;
    for (uint32_t s = 0; s < prefDepth; ++s) {
      WaitFlag<HardEvent::MTE1_MTE2>(bFree_[s]);
      CopyStage(mBase, mValid, s, isBa, pStart, P, s);
      SetFlag<HardEvent::MTE2_MTE1>(bReady_[s]);
    }
    if (a1NeedWait_) {
      WaitFlag<HardEvent::MTE2_MTE1>(a1Ready_);
      a1NeedWait_ = false;
    }

    const uint32_t locBank = curLocBank_;
    auto acc = cBuf_[locBank * kLocBankElems];
    const uint32_t bnCols = P * 16U;

    for (uint32_t seg = 0; seg < numSegments_; ++seg) {
      const uint32_t bank = seg % kWeightBanks;
      const uint32_t kOff = seg * kStageK;
      const uint32_t segK = (K_ - kOff < kStageK) ? (K_ - kOff) : kStageK;
      const uint32_t leafK = ((segK % kLeafKWide) == 0U) ? kLeafKWide : kLeafK;
      const uint32_t innerCount = segK / leafK;

      WaitFlag<HardEvent::MTE2_MTE1>(bReady_[bank]);

      LoadData2DParamsV2 loadA{};
      loadA.mStartPosition = 0;
      loadA.kStartPosition = 0;
      loadA.mStep = kMFractals;
      loadA.kStep = static_cast<uint16_t>(leafK / 16U);
      loadA.srcStride = static_cast<int32_t>(kMFractals);
      loadA.dstStride = kMFractals;
      loadA.ifTranspose = false;

      LoadData2DParams loadB{};
      loadB.repeatTimes = static_cast<uint8_t>((leafK / 16U) * P);
      loadB.srcStride = 1;
      loadB.dstGap = 0;
      loadB.ifTranspose = false;

      for (uint32_t inner = 0; inner < innerCount; ++inner) {
        const uint32_t abBank = (leafCounter_++) & 1U;
        WaitFlag<HardEvent::M_MTE1>(abFree_[abBank]);
        auto aTile = a2_[abBank * kA2BankElems];
        auto bTile = b2_[abBank * kB2BankElems];

        const uint32_t aBase = residentA_
            ? (kOff + inner * leafK) * BM
            : (bank * kA1StageElems + inner * leafK * BM);
        LoadData(aTile, a1_[aBase], loadA);
        const uint32_t bBase = bank * kB1BankElems + inner * leafK * P * 16U;
        LoadData(bTile, b1_[bBase], loadB);
        SetFlag<HardEvent::MTE1_M>(abReady_[abBank]);

        if (inner + 1U == innerCount) {
          SetFlag<HardEvent::MTE1_MTE2>(bFree_[bank]);
          const uint32_t nextSeg = seg + kWeightBanks;
          if (nextSeg < numSegments_) {
            WaitFlag<HardEvent::MTE1_MTE2>(bFree_[bank]);
            CopyStage(mBase, mValid, bank, isBa, pStart, P, nextSeg);
            SetFlag<HardEvent::MTE2_MTE1>(bReady_[bank]);
          }
        }

        WaitFlag<HardEvent::MTE1_M>(abReady_[abBank]);
        if (seg == 0U && inner == 0U) {
          WaitFlag<HardEvent::FIX_M>(locFree_[locBank]);
        }
        MmadParams mm{};
        mm.m = BM;
        mm.n = bnCols;
        mm.k = leafK;
        mm.cmatrixInitVal = (seg == 0U && inner == 0U);
        mm.unitFlag = 0;
        Mmad(acc, aTile, bTile, mm);
        if (kMFractals * P < 16U) {
          PipeBarrier<PIPE_M>();
        }
        SetFlag<HardEvent::M_MTE1>(abFree_[abBank]);
      }
    }

    SetFlag<HardEvent::M_FIX>(locReady_[locBank]);
    WaitFlag<HardEvent::M_FIX>(locReady_[locBank]);
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> store{};
    store.nSize = static_cast<uint16_t>(bnCols);
    store.mSize = static_cast<uint16_t>(mValid);
    store.srcStride = static_cast<uint16_t>(BM);
    store.dstStride = dstRowStride;
    store.quantPre = QuantMode_t::F322BF16;
    store.unitFlag = 0;
    store.dualDstCtl = 0;
    store.params.ndNum = 1;
    store.params.srcNdStride = 0;
    store.params.dstNdStride = 0;
    const uint64_t dstOff = static_cast<uint64_t>(mBase) * dstRowStride + dstColStart;
    Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(dstGm[dstOff], acc, store);
    SetFlag<HardEvent::FIX_M>(locFree_[locBank]);
    curLocBank_ ^= 1U;
  }

  __aicore__ inline void ComputePanelRange(
      uint32_t mBase, uint32_t mValid, bool isBa, uint32_t rangeStartPanel, uint32_t rangePanels,
      const GlobalTensor<bfloat16_t>& dstGm, uint32_t dstColOffset, uint32_t dstRowStride) {
    uint32_t done = 0U;
    while (done < rangePanels) {
      const uint32_t rem = rangePanels - done;
      const uint32_t chunkP = (rem > kMaxPanels) ? kMaxPanels : rem;
      ComputePanelChunk(mBase, mValid, isBa, rangeStartPanel + done, chunkP,
                        dstGm, dstColOffset + done * 16U, dstRowStride);
      done += chunkP;
    }
  }

  TPipe pipe_;
  TBuf<TPosition::A1> a1Buffer_;
  TBuf<TPosition::B1> b1Buffer_;
  TBuf<TPosition::A2> a2Buffer_;
  TBuf<TPosition::B2> b2Buffer_;
  TBuf<TPosition::CO1> cBuffer_;

  LocalTensor<bfloat16_t> a1_, b1_, a2_, b2_;
  LocalTensor<float> cBuf_;
  GlobalTensor<bfloat16_t> xGm_, wQkvzGm_, wBaGm_, wsQkvGm_, wsZGm_, wsBaGm_;

  event_t bReady_[kWeightBanks], bFree_[kWeightBanks];
  event_t abReady_[kAbBanks], abFree_[kAbBanks];
  event_t locReady_[kLocBanks], locFree_[kLocBanks];
  event_t a1Ready_, a1Free_;

  uint32_t M_ = 0;
  uint32_t K_ = 0;
  uint32_t baRows_ = 0;
  uint32_t numSegments_ = 0;
  uint32_t curLocBank_ = 0;
  uint32_t leafCounter_ = 0;
  bool residentA_ = false;
  bool a1Loaded_ = false;
  bool a1NeedWait_ = false;
  uint32_t loadedMBase_ = 0xFFFFFFFFU;
};

// ============================================================================
// A5 (DAV_3510) MTP __VEC_SCOPE__ (AscendC::Reg) SIMD-VF MICRO-KERNELS
// ============================================================================

__simd_callee__ inline void RegStableSiLU(
    Reg::RegTensor<float>& dst, Reg::RegTensor<float>& x, Reg::MaskReg& maskAll) {
  Reg::RegTensor<float> absX, negAbsX, eVal, posX, negX, den;
  Reg::Abs(absX, x, maskAll);
  Reg::Muls(negAbsX, absX, -1.0f, maskAll);
  Reg::Exp(eVal, negAbsX, maskAll);
  Reg::Maxs(posX, x, 0.0f, maskAll);
  Reg::Mins(negX, x, 0.0f, maskAll);
  Reg::MulAddDst(posX, negX, eVal, maskAll);
  Reg::Adds(den, eVal, 1.0f, maskAll);
  Reg::Div(dst, posX, den, maskAll);
}

template <bool WriteBf16, bool WriteF32, bool DoL2Norm>
__aicore__ inline void MtpConv1dSiluVf(
    __ubuf__ bfloat16_t* convWPtr,
    __ubuf__ bfloat16_t* convSeqPtr,
    __ubuf__ bfloat16_t* outBf16Seq,
    __ubuf__ float* outF32Seq,
    uint16_t S,
    float l2Scale) {
  static constexpr Reg::CastTrait kB16ToF32Even = {
      Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
  static constexpr Reg::CastTrait kB16ToF32Odd = {
      Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
  static constexpr Reg::CastTrait kF32ToB16Odd = {
      Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
  static constexpr Reg::CastTrait kF32ToB16Even = {
      Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::MERGING, RoundMode::CAST_ROUND};

  __VEC_SCOPE__ {
    Reg::MaskReg maskB16 = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskB32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();

    Reg::RegTensor<bfloat16_t> w16, x16, out16;
    Reg::RegTensor<float> w0E, w0O, w1E, w1O, w2E, w2O, w3E, w3O;
    Reg::RegTensor<float> xE, xO, accE, accO, siluE, siluO;

    Reg::LoadAlign<bfloat16_t>(w16, convWPtr + 0 * kHeadDim);
    Reg::Cast<float, bfloat16_t, kB16ToF32Even>(w0E, w16, maskB16);
    Reg::Cast<float, bfloat16_t, kB16ToF32Odd>(w0O, w16, maskB16);
    Reg::LoadAlign<bfloat16_t>(w16, convWPtr + 1 * kHeadDim);
    Reg::Cast<float, bfloat16_t, kB16ToF32Even>(w1E, w16, maskB16);
    Reg::Cast<float, bfloat16_t, kB16ToF32Odd>(w1O, w16, maskB16);
    Reg::LoadAlign<bfloat16_t>(w16, convWPtr + 2 * kHeadDim);
    Reg::Cast<float, bfloat16_t, kB16ToF32Even>(w2E, w16, maskB16);
    Reg::Cast<float, bfloat16_t, kB16ToF32Odd>(w2O, w16, maskB16);
    Reg::LoadAlign<bfloat16_t>(w16, convWPtr + 3 * kHeadDim);
    Reg::Cast<float, bfloat16_t, kB16ToF32Even>(w3E, w16, maskB16);
    Reg::Cast<float, bfloat16_t, kB16ToF32Odd>(w3O, w16, maskB16);

    for (uint16_t s = 0; s < S; ++s) {
      const uint32_t base = static_cast<uint32_t>(s) * kHeadDim;
      Reg::LoadAlign<bfloat16_t>(x16, convSeqPtr + base + 0 * kHeadDim);
      Reg::Cast<float, bfloat16_t, kB16ToF32Even>(xE, x16, maskB16);
      Reg::Cast<float, bfloat16_t, kB16ToF32Odd>(xO, x16, maskB16);
      Reg::Mul(accE, w0E, xE, maskB32);
      Reg::Mul(accO, w0O, xO, maskB32);

      Reg::LoadAlign<bfloat16_t>(x16, convSeqPtr + base + 1 * kHeadDim);
      Reg::Cast<float, bfloat16_t, kB16ToF32Even>(xE, x16, maskB16);
      Reg::Cast<float, bfloat16_t, kB16ToF32Odd>(xO, x16, maskB16);
      Reg::MulAddDst(accE, w1E, xE, maskB32);
      Reg::MulAddDst(accO, w1O, xO, maskB32);

      Reg::LoadAlign<bfloat16_t>(x16, convSeqPtr + base + 2 * kHeadDim);
      Reg::Cast<float, bfloat16_t, kB16ToF32Even>(xE, x16, maskB16);
      Reg::Cast<float, bfloat16_t, kB16ToF32Odd>(xO, x16, maskB16);
      Reg::MulAddDst(accE, w2E, xE, maskB32);
      Reg::MulAddDst(accO, w2O, xO, maskB32);

      Reg::LoadAlign<bfloat16_t>(x16, convSeqPtr + base + 3 * kHeadDim);
      Reg::Cast<float, bfloat16_t, kB16ToF32Even>(xE, x16, maskB16);
      Reg::Cast<float, bfloat16_t, kB16ToF32Odd>(xO, x16, maskB16);
      Reg::MulAddDst(accE, w3E, xE, maskB32);
      Reg::MulAddDst(accO, w3O, xO, maskB32);

      RegStableSiLU(siluE, accE, maskB32);
      RegStableSiLU(siluO, accO, maskB32);

      Reg::Cast<bfloat16_t, float, kF32ToB16Odd>(out16, siluO, maskB32);
      Reg::Cast<bfloat16_t, float, kF32ToB16Even>(out16, siluE, maskB32);

      if constexpr (WriteBf16) {
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_NORM>(outBf16Seq + base, out16, maskB16);
      }
      if constexpr (WriteF32) {
        Reg::Cast<float, bfloat16_t, kB16ToF32Even>(siluE, out16, maskB16);
        Reg::Cast<float, bfloat16_t, kB16ToF32Odd>(siluO, out16, maskB16);
        if constexpr (DoL2Norm) {
          Reg::RegTensor<float> sqE, sumReg, scaleReg, invReg;
          Reg::Mul(sqE, siluE, siluE, maskB32);
          Reg::MulAddDst(sqE, siluO, siluO, maskB32);
          Reg::Reduce<Reg::ReduceType::SUM>(sumReg, sqE, maskB32);
          Reg::Duplicate(sumReg, sumReg, maskB32);
          Reg::Adds(sumReg, sumReg, kRmsEps, maskB32);
          Reg::Sqrt(sumReg, sumReg, maskB32);
          Reg::Duplicate(scaleReg, l2Scale, maskB32);
          Reg::Div(invReg, scaleReg, sumReg, maskB32);
          Reg::Mul(siluE, siluE, invReg, maskB32);
          Reg::Mul(siluO, siluO, invReg, maskB32);
        }
        Reg::StoreAlign<float, Reg::StoreDist::DIST_INTLV_B32>(outF32Seq + base, siluE, siluO, maskB32);
      }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
  }
}

__aicore__ inline void MtpBf16SeqToL2NormF32Vf(
    __ubuf__ bfloat16_t* inBf16Seq, __ubuf__ float* outF32Seq, uint16_t S, float l2Scale) {
  static constexpr Reg::CastTrait kB16ToF32Even = {
      Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
  static constexpr Reg::CastTrait kB16ToF32Odd = {
      Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

  __VEC_SCOPE__ {
    Reg::MaskReg maskB16 = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskB32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::RegTensor<bfloat16_t> in16;
    Reg::RegTensor<float> xE, xO, sq, sumReg, scaleReg, invReg;
    Reg::Duplicate(scaleReg, l2Scale, maskB32);

    for (uint16_t s = 0; s < S; ++s) {
      const uint32_t base = static_cast<uint32_t>(s) * kHeadDim;
      Reg::LoadAlign<bfloat16_t>(in16, inBf16Seq + base);
      Reg::Cast<float, bfloat16_t, kB16ToF32Even>(xE, in16, maskB16);
      Reg::Cast<float, bfloat16_t, kB16ToF32Odd>(xO, in16, maskB16);
      Reg::Mul(sq, xE, xE, maskB32);
      Reg::MulAddDst(sq, xO, xO, maskB32);
      Reg::Reduce<Reg::ReduceType::SUM>(sumReg, sq, maskB32);
      Reg::Duplicate(sumReg, sumReg, maskB32);
      Reg::Adds(sumReg, sumReg, kRmsEps, maskB32);
      Reg::Sqrt(sumReg, sumReg, maskB32);
      Reg::Div(invReg, scaleReg, sumReg, maskB32);
      Reg::Mul(xE, xE, invReg, maskB32);
      Reg::Mul(xO, xO, invReg, maskB32);
      Reg::StoreAlign<float, Reg::StoreDist::DIST_INTLV_B32>(outF32Seq + base, xE, xO, maskB32);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
  }
}

__aicore__ inline void ComputeRowGatesVf(
    __ubuf__ bfloat16_t* baRowBf16,
    __ubuf__ float* negExpAPtr,
    __ubuf__ float* dtBiasPtr,
    __ubuf__ float* decayOutPtr,
    __ubuf__ float* betaOutPtr,
    int32_t NV) {
  static constexpr Reg::CastTrait kB16ToF32Unpack = {
      Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

  __VEC_SCOPE__ {
    Reg::MaskReg maskB32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::RegTensor<bfloat16_t> b16, a16;
    Reg::RegTensor<float> bIn, aIn, dtBias, negExpA;
    Reg::RegTensor<float> absB, negAbsB, eNegAbsB, oneReg, zeroReg, posNum, denB, betaReg;
    Reg::RegTensor<float> spIn, spArg, eSp, log1pEsp, spReg, gReg, gSafe, decayReg;
    Reg::MaskReg mBGe0, mSpGt20, mSpLtNeg10, mSpLtNeg80, mGLtNeg88, mSpEq0;

    Reg::Duplicate(oneReg, 1.0f, maskB32);
    Reg::Duplicate(zeroReg, 0.0f, maskB32);

    const int32_t aOff = ((NV & 15) == 0) ? NV : 64;
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b16, baRowBf16);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(a16, baRowBf16 + aOff);
    Reg::Cast<float, bfloat16_t, kB16ToF32Unpack>(bIn, b16, maskB32);
    Reg::Cast<float, bfloat16_t, kB16ToF32Unpack>(aIn, a16, maskB32);
    Reg::LoadAlign<float>(dtBias, dtBiasPtr);
    Reg::LoadAlign<float>(negExpA, negExpAPtr);

    Reg::Abs(absB, bIn, maskB32);
    Reg::Muls(negAbsB, absB, -1.0f, maskB32);
    Reg::Exp(eNegAbsB, negAbsB, maskB32);
    Reg::Compares<float, CMPMODE::GE>(mBGe0, bIn, 0.0f, maskB32);
    Reg::Select(posNum, oneReg, eNegAbsB, mBGe0);
    Reg::Adds(denB, eNegAbsB, 1.0f, maskB32);
    Reg::Div(betaReg, posNum, denB, maskB32);

    Reg::Add(spIn, aIn, dtBias, maskB32);
    Reg::Maxs(spArg, spIn, -87.0f, maskB32);
    Reg::Mins(spArg, spArg, 20.0f, maskB32);
    Reg::Exp(eSp, spArg, maskB32);
    Reg::Adds(log1pEsp, eSp, 1.0f, maskB32);
    Reg::Ln(log1pEsp, log1pEsp, maskB32);

    Reg::Compares<float, CMPMODE::LT>(mSpLtNeg10, spIn, -10.0f, maskB32);
    Reg::Select(spReg, eSp, log1pEsp, mSpLtNeg10);
    Reg::Compares<float, CMPMODE::LT>(mSpLtNeg80, spIn, -87.0f, maskB32);
    Reg::Select(spReg, zeroReg, spReg, mSpLtNeg80);
    Reg::Compares<float, CMPMODE::GT>(mSpGt20, spIn, 20.0f, maskB32);
    Reg::Select(spReg, spIn, spReg, mSpGt20);

    Reg::Mul(gReg, negExpA, spReg, maskB32);
    Reg::Maxs(gSafe, gReg, -88.0f, maskB32);
    Reg::Exp(decayReg, gSafe, maskB32);
    Reg::Compares<float, CMPMODE::LT>(mGLtNeg88, gReg, -88.0f, maskB32);
    Reg::Select(decayReg, zeroReg, decayReg, mGLtNeg88);
    Reg::Compares<float, CMPMODE::EQ>(mSpEq0, spReg, 0.0f, maskB32);
    Reg::Select(decayReg, oneReg, decayReg, mSpEq0);

    Reg::StoreAlign<float>(decayOutPtr, decayReg, maskB32);
    Reg::StoreAlign<float>(betaOutPtr, betaReg, maskB32);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
  }
}

template <bool Fla>
__aicore__ inline void MtpRecurrenceFp32Vf(
    __ubuf__ float* hInPtr,
    __ubuf__ float* hOutPtr,
    __ubuf__ float* qPtr,
    __ubuf__ float* kPtr,
    __ubuf__ bfloat16_t* vBf16Ptr,
    __ubuf__ float* decayElemPtr,
    __ubuf__ float* betaElemPtr,
    __ubuf__ bfloat16_t* roBf16Ptr,
    __ubuf__ float* scratchPtr) {
  static constexpr Reg::CastTrait kB16ToF32Unpack = {
      Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
  static constexpr Reg::CastTrait kF32ToB16Odd = {
      Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
  static constexpr Reg::CastTrait kF32ToB16Even = {
      Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::MERGING, RoundMode::CAST_ROUND};

  if constexpr (Fla) {
    __VEC_SCOPE__ {
      Reg::MaskReg maskB16 = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
      Reg::MaskReg maskB32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();

      Reg::RegTensor<float> pred0, pred1, roDec0, roDec1;
      Reg::RegTensor<float> h0, h1, kBrc, qBrc;
      Reg::RegTensor<float> k0, k1, q0, q1, kqProd, kqDotReg;
      Reg::RegTensor<float> decayReg, betaReg, v0, v1, delta0, delta1, roE, roO;
      Reg::RegTensor<bfloat16_t> v16Lo, v16Hi, ro16;

      Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(decayReg, decayElemPtr);
      Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(betaReg, betaElemPtr);
      Reg::LoadAlign<float>(k0, kPtr);
      Reg::LoadAlign<float>(k1, kPtr + 64);
      Reg::LoadAlign<float>(q0, qPtr);
      Reg::LoadAlign<float>(q1, qPtr + 64);
      Reg::Mul(kqProd, k0, q0, maskB32);
      Reg::MulAddDst(kqProd, k1, q1, maskB32);
      Reg::Reduce<Reg::ReduceType::SUM>(kqDotReg, kqProd, maskB32);
      Reg::Duplicate(kqDotReg, kqDotReg, maskB32);

      Reg::Duplicate(pred0, 0.0f, maskB32);
      Reg::Duplicate(pred1, 0.0f, maskB32);
      Reg::Duplicate(roDec0, 0.0f, maskB32);
      Reg::Duplicate(roDec1, 0.0f, maskB32);

      for (uint16_t r = 0; r < static_cast<uint16_t>(128); ++r) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kBrc, kPtr + r);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(qBrc, qPtr + r);
        Reg::LoadAlign<float>(h0, hInPtr + static_cast<uint32_t>(r) * 128U);
        Reg::LoadAlign<float>(h1, hInPtr + static_cast<uint32_t>(r) * 128U + 64U);
        Reg::MulAddDst(pred0, h0, kBrc, maskB32);
        Reg::MulAddDst(pred1, h1, kBrc, maskB32);
        Reg::MulAddDst(roDec0, h0, qBrc, maskB32);
        Reg::MulAddDst(roDec1, h1, qBrc, maskB32);
      }

      Reg::Mul(pred0, pred0, decayReg, maskB32);
      Reg::Mul(pred1, pred1, decayReg, maskB32);
      Reg::Mul(roDec0, roDec0, decayReg, maskB32);
      Reg::Mul(roDec1, roDec1, decayReg, maskB32);

      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(v16Lo, vBf16Ptr);
      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(v16Hi, vBf16Ptr + 64);
      Reg::Cast<float, bfloat16_t, kB16ToF32Unpack>(v0, v16Lo, maskB32);
      Reg::Cast<float, bfloat16_t, kB16ToF32Unpack>(v1, v16Hi, maskB32);

      Reg::Sub(delta0, v0, pred0, maskB32);
      Reg::Sub(delta1, v1, pred1, maskB32);
      Reg::Mul(delta0, delta0, betaReg, maskB32);
      Reg::Mul(delta1, delta1, betaReg, maskB32);

      Reg::MulAddDst(roDec0, delta0, kqDotReg, maskB32);
      Reg::MulAddDst(roDec1, delta1, kqDotReg, maskB32);
      Reg::StoreAlign<float>(scratchPtr, roDec0, maskB32);
      Reg::StoreAlign<float>(scratchPtr + 64, roDec1, maskB32);
      Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
      Reg::LoadAlign<float, Reg::LoadDist::DIST_DINTLV_B32>(roE, roO, scratchPtr);
      Reg::Cast<bfloat16_t, float, kF32ToB16Odd>(ro16, roO, maskB32);
      Reg::Cast<bfloat16_t, float, kF32ToB16Even>(ro16, roE, maskB32);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_NORM>(roBf16Ptr, ro16, maskB16);

      for (uint16_t r = 0; r < static_cast<uint16_t>(128); ++r) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kBrc, kPtr + r);
        Reg::LoadAlign<float>(h0, hInPtr + static_cast<uint32_t>(r) * 128U);
        Reg::LoadAlign<float>(h1, hInPtr + static_cast<uint32_t>(r) * 128U + 64U);
        Reg::Mul(h0, h0, decayReg, maskB32);
        Reg::Mul(h1, h1, decayReg, maskB32);
        Reg::MulAddDst(h0, delta0, kBrc, maskB32);
        Reg::MulAddDst(h1, delta1, kBrc, maskB32);
        Reg::StoreAlign<float>(hOutPtr + static_cast<uint32_t>(r) * 128U, h0, maskB32);
        Reg::StoreAlign<float>(hOutPtr + static_cast<uint32_t>(r) * 128U + 64U, h1, maskB32);
      }
      Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
  } else {
    __ubuf__ float* predPtr  = scratchPtr;
    __ubuf__ float* roDecPtr = scratchPtr + 128;
    __ubuf__ float* deltaPtr = scratchPtr + 256;
    __VEC_SCOPE__ {
      Reg::MaskReg maskB16 = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
      Reg::MaskReg maskB32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();

      Reg::RegTensor<float> k0, k1, q0, q1, h0, h1, tK, tQ, rK, rQ;
      Reg::RegTensor<float> decayReg, betaReg, kqProd, kqDotReg;
      Reg::RegTensor<float> pred0, pred1, roDec0, roDec1, v0, v1, delta0, delta1, dBrc, roE, roO;
      Reg::RegTensor<bfloat16_t> v16Lo, v16Hi, ro16;

      Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(decayReg, decayElemPtr);
      Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(betaReg, betaElemPtr);
      Reg::LoadAlign<float>(k0, kPtr);
      Reg::LoadAlign<float>(k1, kPtr + 64);
      Reg::LoadAlign<float>(q0, qPtr);
      Reg::LoadAlign<float>(q1, qPtr + 64);
      Reg::Mul(kqProd, k0, q0, maskB32);
      Reg::MulAddDst(kqProd, k1, q1, maskB32);
      Reg::Reduce<Reg::ReduceType::SUM>(kqDotReg, kqProd, maskB32);
      Reg::Duplicate(kqDotReg, kqDotReg, maskB32);

      for (uint16_t v = 0; v < static_cast<uint16_t>(128); ++v) {
        Reg::LoadAlign<float>(h0, hInPtr + static_cast<uint32_t>(v) * 128U);
        Reg::LoadAlign<float>(h1, hInPtr + static_cast<uint32_t>(v) * 128U + 64U);
        Reg::Mul(tK, h0, k0, maskB32);
        Reg::MulAddDst(tK, h1, k1, maskB32);
        Reg::Reduce<Reg::ReduceType::SUM>(rK, tK, maskB32);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(predPtr + v, rK, maskB32);

        Reg::Mul(tQ, h0, q0, maskB32);
        Reg::MulAddDst(tQ, h1, q1, maskB32);
        Reg::Reduce<Reg::ReduceType::SUM>(rQ, tQ, maskB32);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(roDecPtr + v, rQ, maskB32);
      }
      Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

      Reg::LoadAlign<float>(pred0, predPtr);
      Reg::LoadAlign<float>(pred1, predPtr + 64);
      Reg::LoadAlign<float>(roDec0, roDecPtr);
      Reg::LoadAlign<float>(roDec1, roDecPtr + 64);
      Reg::Mul(pred0, pred0, decayReg, maskB32);
      Reg::Mul(pred1, pred1, decayReg, maskB32);
      Reg::Mul(roDec0, roDec0, decayReg, maskB32);
      Reg::Mul(roDec1, roDec1, decayReg, maskB32);

      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(v16Lo, vBf16Ptr);
      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(v16Hi, vBf16Ptr + 64);
      Reg::Cast<float, bfloat16_t, kB16ToF32Unpack>(v0, v16Lo, maskB32);
      Reg::Cast<float, bfloat16_t, kB16ToF32Unpack>(v1, v16Hi, maskB32);

      Reg::Sub(delta0, v0, pred0, maskB32);
      Reg::Sub(delta1, v1, pred1, maskB32);
      Reg::Mul(delta0, delta0, betaReg, maskB32);
      Reg::Mul(delta1, delta1, betaReg, maskB32);
      Reg::StoreAlign<float>(deltaPtr, delta0, maskB32);
      Reg::StoreAlign<float>(deltaPtr + 64, delta1, maskB32);

      Reg::MulAddDst(roDec0, delta0, kqDotReg, maskB32);
      Reg::MulAddDst(roDec1, delta1, kqDotReg, maskB32);
      Reg::StoreAlign<float>(roDecPtr, roDec0, maskB32);
      Reg::StoreAlign<float>(roDecPtr + 64, roDec1, maskB32);
      Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
      Reg::LoadAlign<float, Reg::LoadDist::DIST_DINTLV_B32>(roE, roO, roDecPtr);
      Reg::Cast<bfloat16_t, float, kF32ToB16Odd>(ro16, roO, maskB32);
      Reg::Cast<bfloat16_t, float, kF32ToB16Even>(ro16, roE, maskB32);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_NORM>(roBf16Ptr, ro16, maskB16);

      for (uint16_t v = 0; v < static_cast<uint16_t>(128); ++v) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(dBrc, deltaPtr + v);
        Reg::LoadAlign<float>(h0, hInPtr + static_cast<uint32_t>(v) * 128U);
        Reg::LoadAlign<float>(h1, hInPtr + static_cast<uint32_t>(v) * 128U + 64U);
        Reg::Mul(h0, h0, decayReg, maskB32);
        Reg::Mul(h1, h1, decayReg, maskB32);
        Reg::MulAddDst(h0, k0, dBrc, maskB32);
        Reg::MulAddDst(h1, k1, dBrc, maskB32);
        Reg::StoreAlign<float>(hOutPtr + static_cast<uint32_t>(v) * 128U, h0, maskB32);
        Reg::StoreAlign<float>(hOutPtr + static_cast<uint32_t>(v) * 128U + 64U, h1, maskB32);
      }
      Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
  }
}

template <bool Fla, typename StateT, bool FromLowIn>
__aicore__ inline void MtpRecurrenceLowStateVf(
    __ubuf__ StateT* hInLowPtr,
    __ubuf__ float* hLiveF32Ptr,
    __ubuf__ StateT* hOutLowPtr,
    __ubuf__ float* qPtr,
    __ubuf__ float* kPtr,
    __ubuf__ bfloat16_t* vBf16Ptr,
    __ubuf__ float* decayElemPtr,
    __ubuf__ float* betaElemPtr,
    __ubuf__ bfloat16_t* roBf16Ptr,
    __ubuf__ float* scratchPtr) {
  static constexpr Reg::CastTrait kB16ToF32Even = {
      Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
  static constexpr Reg::CastTrait kB16ToF32Odd = {
      Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
  static constexpr Reg::CastTrait kF32ToB16Odd = {
      Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
  static constexpr Reg::CastTrait kF32ToB16Even = {
      Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::MERGING, RoundMode::CAST_ROUND};
  static constexpr Reg::CastTrait kB16ToF32Unpack = {
      Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

  if constexpr (Fla) {
    __VEC_SCOPE__ {
      Reg::MaskReg maskB16 = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
      Reg::MaskReg maskB32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();

      Reg::RegTensor<float> predE, predO, roDecE, roDecO;
      Reg::RegTensor<float> hE, hO, kBrc, qBrc;
      Reg::RegTensor<float> k0, k1, q0, q1, kqProd, kqDotReg;
      Reg::RegTensor<float> decayReg, betaReg, vE, vO, deltaE, deltaO;
      Reg::RegTensor<StateT> h16, h16Out;
      Reg::RegTensor<bfloat16_t> v16, ro16;

      Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(decayReg, decayElemPtr);
      Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(betaReg, betaElemPtr);
      Reg::LoadAlign<float>(k0, kPtr);
      Reg::LoadAlign<float>(k1, kPtr + 64);
      Reg::LoadAlign<float>(q0, qPtr);
      Reg::LoadAlign<float>(q1, qPtr + 64);
      Reg::Mul(kqProd, k0, q0, maskB32);
      Reg::MulAddDst(kqProd, k1, q1, maskB32);
      Reg::Reduce<Reg::ReduceType::SUM>(kqDotReg, kqProd, maskB32);
      Reg::Duplicate(kqDotReg, kqDotReg, maskB32);

      Reg::Duplicate(predE, 0.0f, maskB32);
      Reg::Duplicate(predO, 0.0f, maskB32);
      Reg::Duplicate(roDecE, 0.0f, maskB32);
      Reg::Duplicate(roDecO, 0.0f, maskB32);

      for (uint16_t r = 0; r < static_cast<uint16_t>(128); ++r) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kBrc, kPtr + r);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(qBrc, qPtr + r);
        if constexpr (FromLowIn) {
          Reg::LoadAlign<StateT>(h16, hInLowPtr + static_cast<uint32_t>(r) * 128U);
          Reg::Cast<float, StateT, kB16ToF32Even>(hE, h16, maskB16);
          Reg::Cast<float, StateT, kB16ToF32Odd>(hO, h16, maskB16);
        } else {
          Reg::LoadAlign<float>(hE, hLiveF32Ptr + static_cast<uint32_t>(r) * 128U);
          Reg::LoadAlign<float>(hO, hLiveF32Ptr + static_cast<uint32_t>(r) * 128U + 64U);
        }
        Reg::MulAddDst(predE, hE, kBrc, maskB32);
        Reg::MulAddDst(predO, hO, kBrc, maskB32);
        Reg::MulAddDst(roDecE, hE, qBrc, maskB32);
        Reg::MulAddDst(roDecO, hO, qBrc, maskB32);
      }

      Reg::Mul(predE, predE, decayReg, maskB32);
      Reg::Mul(predO, predO, decayReg, maskB32);
      Reg::Mul(roDecE, roDecE, decayReg, maskB32);
      Reg::Mul(roDecO, roDecO, decayReg, maskB32);

      Reg::LoadAlign<bfloat16_t>(v16, vBf16Ptr);
      Reg::Cast<float, bfloat16_t, kB16ToF32Even>(vE, v16, maskB16);
      Reg::Cast<float, bfloat16_t, kB16ToF32Odd>(vO, v16, maskB16);

      Reg::Sub(deltaE, vE, predE, maskB32);
      Reg::Sub(deltaO, vO, predO, maskB32);
      Reg::Mul(deltaE, deltaE, betaReg, maskB32);
      Reg::Mul(deltaO, deltaO, betaReg, maskB32);

      Reg::MulAddDst(roDecE, deltaE, kqDotReg, maskB32);
      Reg::MulAddDst(roDecO, deltaO, kqDotReg, maskB32);
      Reg::Cast<bfloat16_t, float, kF32ToB16Odd>(ro16, roDecO, maskB32);
      Reg::Cast<bfloat16_t, float, kF32ToB16Even>(ro16, roDecE, maskB32);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_NORM>(roBf16Ptr, ro16, maskB16);

      for (uint16_t r = 0; r < static_cast<uint16_t>(128); ++r) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kBrc, kPtr + r);
        if constexpr (FromLowIn) {
          Reg::LoadAlign<StateT>(h16, hInLowPtr + static_cast<uint32_t>(r) * 128U);
          Reg::Cast<float, StateT, kB16ToF32Even>(hE, h16, maskB16);
          Reg::Cast<float, StateT, kB16ToF32Odd>(hO, h16, maskB16);
        } else {
          Reg::LoadAlign<float>(hE, hLiveF32Ptr + static_cast<uint32_t>(r) * 128U);
          Reg::LoadAlign<float>(hO, hLiveF32Ptr + static_cast<uint32_t>(r) * 128U + 64U);
        }
        Reg::Mul(hE, hE, decayReg, maskB32);
        Reg::Mul(hO, hO, decayReg, maskB32);
        Reg::MulAddDst(hE, deltaE, kBrc, maskB32);
        Reg::MulAddDst(hO, deltaO, kBrc, maskB32);
        Reg::StoreAlign<float>(hLiveF32Ptr + static_cast<uint32_t>(r) * 128U, hE, maskB32);
        Reg::StoreAlign<float>(hLiveF32Ptr + static_cast<uint32_t>(r) * 128U + 64U, hO, maskB32);
        Reg::Cast<StateT, float, kF32ToB16Odd>(h16Out, hO, maskB32);
        Reg::Cast<StateT, float, kF32ToB16Even>(h16Out, hE, maskB32);
        Reg::StoreAlign<StateT, Reg::StoreDist::DIST_NORM>(hOutLowPtr + static_cast<uint32_t>(r) * 128U, h16Out, maskB16);
      }
      Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
  } else {
    __ubuf__ float* predPtr  = scratchPtr;
    __ubuf__ float* roDecPtr = scratchPtr + 128;
    __ubuf__ float* deltaPtr = scratchPtr + 256;
    __VEC_SCOPE__ {
      Reg::MaskReg maskB16 = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
      Reg::MaskReg maskB32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();

      Reg::RegTensor<float> kE, kO, qE, qO, hE, hO, tK, tQ, rK, rQ;
      Reg::RegTensor<float> decayReg, betaReg, kqProd, kqDotReg;
      Reg::RegTensor<float> pred0, pred1, roDec0, roDec1, v0, v1, delta0, delta1, dBrc, roE, roO;
      Reg::RegTensor<StateT> h16, h16Out;
      Reg::RegTensor<bfloat16_t> v16Lo, v16Hi, ro16;

      Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(decayReg, decayElemPtr);
      Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(betaReg, betaElemPtr);
      Reg::LoadAlign<float, Reg::LoadDist::DIST_DINTLV_B32>(kE, kO, kPtr);
      Reg::LoadAlign<float, Reg::LoadDist::DIST_DINTLV_B32>(qE, qO, qPtr);
      Reg::Mul(kqProd, kE, qE, maskB32);
      Reg::MulAddDst(kqProd, kO, qO, maskB32);
      Reg::Reduce<Reg::ReduceType::SUM>(kqDotReg, kqProd, maskB32);
      Reg::Duplicate(kqDotReg, kqDotReg, maskB32);

      for (uint16_t v = 0; v < static_cast<uint16_t>(128); ++v) {
        if constexpr (FromLowIn) {
          Reg::LoadAlign<StateT>(h16, hInLowPtr + static_cast<uint32_t>(v) * 128U);
          Reg::Cast<float, StateT, kB16ToF32Even>(hE, h16, maskB16);
          Reg::Cast<float, StateT, kB16ToF32Odd>(hO, h16, maskB16);
        } else {
          Reg::LoadAlign<float>(hE, hLiveF32Ptr + static_cast<uint32_t>(v) * 128U);
          Reg::LoadAlign<float>(hO, hLiveF32Ptr + static_cast<uint32_t>(v) * 128U + 64U);
        }
        Reg::Mul(tK, hE, kE, maskB32);
        Reg::MulAddDst(tK, hO, kO, maskB32);
        Reg::Reduce<Reg::ReduceType::SUM>(rK, tK, maskB32);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(predPtr + v, rK, maskB32);

        Reg::Mul(tQ, hE, qE, maskB32);
        Reg::MulAddDst(tQ, hO, qO, maskB32);
        Reg::Reduce<Reg::ReduceType::SUM>(rQ, tQ, maskB32);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(roDecPtr + v, rQ, maskB32);
      }
      Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

      Reg::LoadAlign<float>(pred0, predPtr);
      Reg::LoadAlign<float>(pred1, predPtr + 64);
      Reg::LoadAlign<float>(roDec0, roDecPtr);
      Reg::LoadAlign<float>(roDec1, roDecPtr + 64);
      Reg::Mul(pred0, pred0, decayReg, maskB32);
      Reg::Mul(pred1, pred1, decayReg, maskB32);
      Reg::Mul(roDec0, roDec0, decayReg, maskB32);
      Reg::Mul(roDec1, roDec1, decayReg, maskB32);

      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(v16Lo, vBf16Ptr);
      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(v16Hi, vBf16Ptr + 64);
      Reg::Cast<float, bfloat16_t, kB16ToF32Unpack>(v0, v16Lo, maskB32);
      Reg::Cast<float, bfloat16_t, kB16ToF32Unpack>(v1, v16Hi, maskB32);

      Reg::Sub(delta0, v0, pred0, maskB32);
      Reg::Sub(delta1, v1, pred1, maskB32);
      Reg::Mul(delta0, delta0, betaReg, maskB32);
      Reg::Mul(delta1, delta1, betaReg, maskB32);
      Reg::StoreAlign<float>(deltaPtr, delta0, maskB32);
      Reg::StoreAlign<float>(deltaPtr + 64, delta1, maskB32);

      Reg::MulAddDst(roDec0, delta0, kqDotReg, maskB32);
      Reg::MulAddDst(roDec1, delta1, kqDotReg, maskB32);
      Reg::StoreAlign<float>(roDecPtr, roDec0, maskB32);
      Reg::StoreAlign<float>(roDecPtr + 64, roDec1, maskB32);
      Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
      Reg::LoadAlign<float, Reg::LoadDist::DIST_DINTLV_B32>(roE, roO, roDecPtr);
      Reg::Cast<bfloat16_t, float, kF32ToB16Odd>(ro16, roO, maskB32);
      Reg::Cast<bfloat16_t, float, kF32ToB16Even>(ro16, roE, maskB32);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_NORM>(roBf16Ptr, ro16, maskB16);

      for (uint16_t v = 0; v < static_cast<uint16_t>(128); ++v) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(dBrc, deltaPtr + v);
        if constexpr (FromLowIn) {
          Reg::LoadAlign<StateT>(h16, hInLowPtr + static_cast<uint32_t>(v) * 128U);
          Reg::Cast<float, StateT, kB16ToF32Even>(hE, h16, maskB16);
          Reg::Cast<float, StateT, kB16ToF32Odd>(hO, h16, maskB16);
        } else {
          Reg::LoadAlign<float>(hE, hLiveF32Ptr + static_cast<uint32_t>(v) * 128U);
          Reg::LoadAlign<float>(hO, hLiveF32Ptr + static_cast<uint32_t>(v) * 128U + 64U);
        }
        Reg::Mul(hE, hE, decayReg, maskB32);
        Reg::Mul(hO, hO, decayReg, maskB32);
        Reg::MulAddDst(hE, kE, dBrc, maskB32);
        Reg::MulAddDst(hO, kO, dBrc, maskB32);
        Reg::StoreAlign<float>(hLiveF32Ptr + static_cast<uint32_t>(v) * 128U, hE, maskB32);
        Reg::StoreAlign<float>(hLiveF32Ptr + static_cast<uint32_t>(v) * 128U + 64U, hO, maskB32);
        Reg::Cast<StateT, float, kF32ToB16Odd>(h16Out, hO, maskB32);
        Reg::Cast<StateT, float, kF32ToB16Even>(h16Out, hE, maskB32);
        Reg::StoreAlign<StateT, Reg::StoreDist::DIST_NORM>(hOutLowPtr + static_cast<uint32_t>(v) * 128U, h16Out, maskB16);
      }
      Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
  }
}

__aicore__ inline void RmsNormGatedVf(
    __ubuf__ bfloat16_t* roBf16Ptr,
    __ubuf__ bfloat16_t* zBf16Ptr,
    __ubuf__ bfloat16_t* normWBf16Ptr,
    __ubuf__ bfloat16_t* outBf16Ptr) {
  static constexpr Reg::CastTrait kB16ToF32Even = {
      Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
  static constexpr Reg::CastTrait kB16ToF32Odd = {
      Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
  static constexpr Reg::CastTrait kF32ToB16Odd = {
      Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
  static constexpr Reg::CastTrait kF32ToB16Even = {
      Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::MERGING, RoundMode::CAST_ROUND};

  __VEC_SCOPE__ {
    Reg::MaskReg maskB16 = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskB32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();

    Reg::RegTensor<bfloat16_t> ro16, z16, nw16, out16;
    Reg::RegTensor<float> roE, roO, zE, zO, nwE, nwO, siluE, siluO;
    Reg::RegTensor<float> sq, sumReg, oneReg, rmsInv;

    Reg::LoadAlign<bfloat16_t>(ro16, roBf16Ptr);
    Reg::Cast<float, bfloat16_t, kB16ToF32Even>(roE, ro16, maskB16);
    Reg::Cast<float, bfloat16_t, kB16ToF32Odd>(roO, ro16, maskB16);

    Reg::Mul(sq, roE, roE, maskB32);
    Reg::MulAddDst(sq, roO, roO, maskB32);
    Reg::Reduce<Reg::ReduceType::SUM>(sumReg, sq, maskB32);
    Reg::Duplicate(sumReg, sumReg, maskB32);
    Reg::Muls(sumReg, sumReg, kInvHeadDim, maskB32);
    Reg::Adds(sumReg, sumReg, kRmsEps, maskB32);
    Reg::Sqrt(sumReg, sumReg, maskB32);
    Reg::Duplicate(oneReg, 1.0f, maskB32);
    Reg::Div(rmsInv, oneReg, sumReg, maskB32);

    Reg::LoadAlign<bfloat16_t>(nw16, normWBf16Ptr);
    Reg::Cast<float, bfloat16_t, kB16ToF32Even>(nwE, nw16, maskB16);
    Reg::Cast<float, bfloat16_t, kB16ToF32Odd>(nwO, nw16, maskB16);

    Reg::LoadAlign<bfloat16_t>(z16, zBf16Ptr);
    Reg::Cast<float, bfloat16_t, kB16ToF32Even>(zE, z16, maskB16);
    Reg::Cast<float, bfloat16_t, kB16ToF32Odd>(zO, z16, maskB16);

    RegStableSiLU(siluE, zE, maskB32);
    RegStableSiLU(siluO, zO, maskB32);

    Reg::Mul(roE, roE, rmsInv, maskB32);
    Reg::Mul(roO, roO, rmsInv, maskB32);
    Reg::Mul(roE, roE, nwE, maskB32);
    Reg::Mul(roO, roO, nwO, maskB32);
    Reg::Mul(roE, roE, siluE, maskB32);
    Reg::Mul(roO, roO, siluO, maskB32);

    Reg::Cast<bfloat16_t, float, kF32ToB16Odd>(out16, roO, maskB32);
    Reg::Cast<bfloat16_t, float, kF32ToB16Even>(out16, roE, maskB32);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_NORM>(outBf16Ptr, out16, maskB16);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
  }
}

// ============================================================================
// A5 (DAV_3510) ROUND-3 ULTRA-FAST AIV GDN MTP DECODE ENGINE
//   - 4-Sub-Wave Streaming QKV (B=32: 2+2+2+2, B=16: 4+4, 100% single-batch!)
//   - kMaxDeferRo = 32 (8 KiB): ALL 32 ro vectors of B=32 S=4 fit with ZERO mid-loop Z stall!
//   - Double-Buffered Async Strided Conv1d (useDoubleConv for S <= 9): overlaps K MTE2 with
//     Q Conv1d+MTE3 and overlaps V convSOut MTE3 with S-step MtpRecurrence!
//   - Precomputed S-step Gates ONCE per batch b + Adaptive L2 Restraint!
//   - Total UB: 242.5 KiB <= 248 KiB (253,952 B)!
// ============================================================================
template <bool Fla, typename StateT>
class GdnMtpDecodeAivA5Engine {
 public:
  static constexpr bool kIsFp32 = IsSameT<StateT, float>::value;
  static constexpr int32_t kMaxDeferRo = 32;

  __aicore__ inline GdnMtpDecodeAivA5Engine() {}

  __aicore__ inline void Run(
      GM_ADDR wsQkvAddr,
      GM_ADDR wsZAddr,
      GM_ADDR wsBaAddr,
      GM_ADDR wsConvOutAddr,
      GM_ADDR convWeightAddr,
      GM_ADDR convStateAddr,
      GM_ADDR aLogAddr,
      GM_ADDR dtBiasAddr,
      GM_ADDR ssmStateAddr,
      GM_ADDR readIdxAddr,
      GM_ADDR writeIdxAddr,
      GM_ADDR acceptedAddr,
      GM_ADDR normWeightAddr,
      GM_ADDR convStateOutAddr,
      GM_ADDR ssmStateOutAddr,
      GM_ADDR outAddr,
      int32_t B,
      int32_t S,
      int32_t NK,
      int32_t NV,
      int32_t siw,
      int32_t baStride,
      int32_t aivCoreNum,
      int32_t convCacheSlots,
      int32_t ssmCacheSlots) {
    const int32_t aivIdx = static_cast<int32_t>(GetBlockIdx());
    const int32_t convTilesPerBatch = 2 * NK + NV;
    const int32_t convDim = convTilesPerBatch * kHeadDim;
    const int32_t valueDim = NV * kHeadDim;
    const int32_t ratio = NV / NK;
    const int64_t M = static_cast<int64_t>(B) * S;
    const uint16_t convRowGap = static_cast<uint16_t>((convDim - kHeadDim) / 16);
    const bool useDoubleConv = (S <= 9);

    bool useInlineGroup = false;
    int32_t numQkvWaves = 1;
    ResolveA5WavePlan(B, NK, NV, aivCoreNum, useInlineGroup, numQkvWaves);

    // 1. Allocate compact 242.5 KiB UB layout (<= 248 KiB)
    pipe_.InitBuffer(hPoolBuf_, 3 * kHeadStateElems * sizeof(float));             // 192 KiB
    pipe_.InitBuffer(qSeqF32Buf_, kMaxSeqLen * kHeadDim * sizeof(float));         // 8.5 KiB
    pipe_.InitBuffer(kSeqF32Buf_, kMaxSeqLen * kHeadDim * sizeof(float));         // 8.5 KiB
    pipe_.InitBuffer(vSeqBf16Buf_, kMaxSeqLen * kHeadDim * sizeof(bfloat16_t));   // 4.25 KiB
    pipe_.InitBuffer(convWBf16Buf_, 2 * 4 * kHeadDim * sizeof(bfloat16_t));       // 2.0 KiB (2 banks)
    pipe_.InitBuffer(convSeqBf16Buf_, 24 * kHeadDim * sizeof(bfloat16_t));        // 6.0 KiB (2x12 when S<=9, 1x24 when S>9)
    pipe_.InitBuffer(roDeferBuf_, kMaxDeferRo * kHeadDim * sizeof(bfloat16_t));   // 8.0 KiB (32 deferred ro vectors!)
    pipe_.InitBuffer(gatesSeqBuf_, kMaxSeqLen * 2 * 64 * sizeof(float));          // 8.5 KiB
    pipe_.InitBuffer(vecBf16Buf_, 7 * kHeadDim * sizeof(bfloat16_t));             // 1.75 KiB
    pipe_.InitBuffer(nonFlaScrBuf_, 3 * kHeadDim * sizeof(float));                // 1.5 KiB
    pipe_.InitBuffer(metaBuf_, 1536);                                             // 1.5 KiB

    hPoolRaw_       = hPoolBuf_.Get<uint8_t>();
    qSeqF32_        = qSeqF32Buf_.Get<float>();
    kSeqF32_        = kSeqF32Buf_.Get<float>();
    vSeqBf16_       = vSeqBf16Buf_.Get<bfloat16_t>();
    convWBf16_[0]   = convWBf16Buf_.Get<bfloat16_t>()[0];
    convWBf16_[1]   = convWBf16Buf_.Get<bfloat16_t>()[4 * kHeadDim];
    convSeqBf16_[0] = convSeqBf16Buf_.Get<bfloat16_t>()[0];
    convSeqBf16_[1] = convSeqBf16Buf_.Get<bfloat16_t>()[useDoubleConv ? (12 * kHeadDim) : 0];
    roDefer_        = roDeferBuf_.Get<bfloat16_t>();
    gatesSeq_       = gatesSeqBuf_.Get<float>();
    vecBf16_        = vecBf16Buf_.Get<bfloat16_t>();
    nonFlaScr_      = nonFlaScrBuf_.Get<float>();
    metaRaw_        = metaBuf_.Get<uint8_t>();

    for (int32_t b = 0; b < 3; ++b) {
      hF32Banks_[b] = hPoolRaw_[b * 65536].ReinterpretCast<float>();
    }
    hLiveF32_   = hPoolRaw_[0].ReinterpretCast<float>();
    hOutLow_[0] = hPoolRaw_[65536].ReinterpretCast<StateT>();
    hOutLow_[1] = hPoolRaw_[98304].ReinterpretCast<StateT>();
    hInLow_[0]  = hPoolRaw_[131072].ReinterpretCast<StateT>();
    hInLow_[1]  = hPoolRaw_[163840].ReinterpretCast<StateT>();

    decaySeq_ = gatesSeq_[0];
    betaSeq_  = gatesSeq_[kMaxSeqLen * 64];

    normWBf16_  = vecBf16_[0 * kHeadDim];
    zeroBf16_   = vecBf16_[1 * kHeadDim];
    zBf16_[0]   = vecBf16_[2 * kHeadDim];
    zBf16_[1]   = vecBf16_[3 * kHeadDim];
    outBf16_[0] = vecBf16_[4 * kHeadDim];
    outBf16_[1] = vecBf16_[5 * kHeadDim];
    baRowBf16_  = vecBf16_[6 * kHeadDim];

    aLogUb_     = metaRaw_[0].ReinterpretCast<float>();        // 256 B
    dtBiasUb_   = metaRaw_[256].ReinterpretCast<float>();      // 256 B
    negExpALog_ = metaRaw_[512].ReinterpretCast<float>();      // 256 B
    rIdxUb_     = metaRaw_[768].ReinterpretCast<int32_t>();    // 256 B (64 int32)
    wIdxUb_     = metaRaw_[1024].ReinterpretCast<int32_t>();   // 256 B (64 int32)
    accUb_      = metaRaw_[1280].ReinterpretCast<int32_t>();   // 128 B (32 int32)

    for (int32_t b = 0; b < 3; ++b) {
      evHReady_[b]      = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_V>());
      evHStore_[b]      = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE3>());
      evHStoreFreeV_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_V>());
      evHStoreFreeM_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>());
      evInFreeM2_[b]    = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE2>());
    }
    for (int32_t b = 0; b < 2; ++b) {
      evOutStore_[b]  = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE3>());
      evOutFreeV_[b]  = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_V>());
      evConvM2V_[b]   = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_V>());
      evConvVM2_[b]   = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE2>());
      evConvM2M3_[b]  = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE3>());
      evConvM3M2_[b]  = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>());
      // Disjoint lifecycle: FlushDeferredZ drains convVPending before reusing evConvM2V_/evConvVM2_!
      evZReady_[b]    = evConvM2V_[b];
      evZFreeM2_[b]   = evConvVM2_[b];
    }
    evMte2V_  = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_V>());
    evVMte2_  = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE2>());
    evMte2M3_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE3>());
    evM3M2_   = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>());
    evMte2S_  = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_S>());
    evSV_     = static_cast<event_t>(pipe_.AllocEventID<HardEvent::S_V>());
    evVS_     = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_S>());

    wsQkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsQkvAddr),
                             static_cast<uint64_t>(M) * convDim);
    wsZGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsZAddr),
                           static_cast<uint64_t>(M) * valueDim);
    wsBaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBaAddr),
                            static_cast<uint64_t>(M) * baStride);
    wsConvOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsConvOutAddr),
                                 static_cast<uint64_t>(M) * convDim);
    convWGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(convWeightAddr),
                             static_cast<uint64_t>(4) * convDim);
    convSGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(convStateAddr),
                             static_cast<uint64_t>(convCacheSlots) * static_cast<uint64_t>(S + 2) * convDim);
    convSOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(convStateOutAddr),
                                static_cast<uint64_t>(convCacheSlots) * static_cast<uint64_t>(S + 2) * convDim);
    aLogGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aLogAddr), static_cast<uint64_t>(NV));
    dtBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dtBiasAddr), static_cast<uint64_t>(NV));
    ssmSGm_.SetGlobalBuffer(reinterpret_cast<__gm__ StateT*>(ssmStateAddr),
                            static_cast<uint64_t>(ssmCacheSlots) * NV * kHeadStateElems);
    ssmSOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ StateT*>(ssmStateOutAddr),
                               static_cast<uint64_t>(ssmCacheSlots) * NV * kHeadStateElems);
    if (ShouldBypassL2SsmRead<StateT>(B, NV)) {
      ssmSGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    if (ShouldBypassL2SsmWrite<StateT>(B, S, NV)) {
      ssmSOutGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    rIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(readIdxAddr), static_cast<uint64_t>(B) * siw);
    wIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(writeIdxAddr), static_cast<uint64_t>(B) * siw);
    accGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(acceptedAddr), static_cast<uint64_t>(B));
    normWGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(normWeightAddr), kHeadDim);
    outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outAddr),
                           static_cast<uint64_t>(M) * NV * kHeadDim);

    // ==================== PHASE 0: Static params + metadata + Head Schedule + Preload H[0] ====================
    Duplicate<uint16_t>(zeroBf16_.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), kHeadDim);
    Duplicate<uint16_t>(baRowBf16_.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), kHeadDim);
    Duplicate<float>(aLogUb_, 0.0f, 64);
    Duplicate<float>(dtBiasUb_, 0.0f, 64);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(evVMte2_);
    WaitFlag<HardEvent::V_MTE2>(evVMte2_);
    SetFlag<HardEvent::V_MTE3>(evOutStore_[0]);
    WaitFlag<HardEvent::V_MTE3>(evOutStore_[0]);
    SetFlag<HardEvent::MTE3_V>(evOutFreeV_[0]);
    WaitFlag<HardEvent::MTE3_V>(evOutFreeV_[0]);

    DataCopy(normWBf16_, normWGm_, kHeadDim);
    DataCopyPad(aLogUb_, aLogGm_,
                DataCopyExtParams{1, static_cast<uint32_t>(NV * 4), 0, 0, 0},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
    DataCopyPad(dtBiasUb_, dtBiasGm_,
                DataCopyExtParams{1, static_cast<uint32_t>(NV * 4), 0, 0, 0},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
    DataCopyPad(rIdxUb_, rIdxGm_,
                DataCopyExtParams{1, static_cast<uint32_t>(B * siw * 4), 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    DataCopyPad(wIdxUb_, wIdxGm_,
                DataCopyExtParams{1, static_cast<uint32_t>(B * siw * 4), 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    DataCopyPad(accUb_, accGm_,
                DataCopyExtParams{1, static_cast<uint32_t>(B * 4), 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(evMte2V_);
    SetFlag<HardEvent::MTE2_S>(evMte2S_);

    WaitFlag<HardEvent::MTE2_V>(evMte2V_);
    Exp(negExpALog_, aLogUb_, 64);
    PipeBarrier<PIPE_V>();
    Muls(negExpALog_, negExpALog_, -1.0f, 64);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(evVMte2_);
    WaitFlag<HardEvent::V_MTE2>(evVMte2_);

    WaitFlag<HardEvent::MTE2_S>(evMte2S_);
    int32_t rConv[32], wConv[32], accN[32];
    int64_t rSsmCp[32], wSsmBase[32];
    uint8_t valid[32];
    const int64_t ssmScale = (siw == 2) ? 1LL : static_cast<int64_t>(S);
    for (int32_t b = 0; b < B; ++b) {
      const int32_t rc = rIdxUb_.GetValue(b * siw);
      const int32_t wc = wIdxUb_.GetValue(b * siw);
      const int32_t rs = rIdxUb_.GetValue(b * siw + siw - 1);
      const int32_t ws = wIdxUb_.GetValue(b * siw + siw - 1);
      const int32_t ac = accUb_.GetValue(b);
      rConv[b] = rc;
      wConv[b] = wc;
      accN[b]  = ac;
      bool ok = (rc >= 0 && wc >= 0 && rc < convCacheSlots && wc < convCacheSlots &&
                 rs >= 0 && ws >= 0 && ac >= 1 && ac <= S);
      int64_t rCp = 0;
      int64_t wBase = 0;
      if (ok) {
        rCp = static_cast<int64_t>(rs) * ssmScale + static_cast<int64_t>(ac - 1);
        wBase = static_cast<int64_t>(ws) * ssmScale;
        const int64_t wEnd = wBase + static_cast<int64_t>(S - 1);
        if (rCp < 0 || rCp >= ssmCacheSlots || wBase < 0 || wEnd >= ssmCacheSlots) {
          ok = false;
        }
      }
      rSsmCp[b]   = rCp;
      wSsmBase[b] = wBase;
      valid[b]    = ok ? 1 : 0;
    }

    // Build flat per-core head schedule matching AIC's multi-sub-wave QKV split (sized for >= 8 AIVs at B=32, NV=64)
    int16_t headB[256];
    int16_t headHv[256];
    int32_t waveEnd[4] = {0, 0, 0, 0};
    int32_t myHeads = 0;
    if (aivIdx < aivCoreNum) {
      if (numQkvWaves > 1) {
        const int32_t hkStep = NK / numQkvWaves;
        const int32_t totalGrpW = B * hkStep;
        const int32_t gStart = (aivIdx * totalGrpW) / aivCoreNum;
        const int32_t gEnd   = ((aivIdx + 1) * totalGrpW) / aivCoreNum;
        for (int32_t w = 0; w < numQkvWaves; ++w) {
          const int32_t hkBase = w * hkStep;
          for (int32_t g = gStart; g < gEnd; ++g) {
            const int32_t gb  = g / hkStep;
            const int32_t ghk = hkBase + (g % hkStep);
            for (int32_t r = 0; r < ratio; ++r) {
              headB[myHeads]  = static_cast<int16_t>(gb);
              headHv[myHeads] = static_cast<int16_t>(ghk * ratio + r);
              ++myHeads;
            }
          }
          waveEnd[w] = myHeads;
        }
      } else if (useInlineGroup) {
        const int32_t totalGroups = B * NK;
        const int32_t gStart = (aivIdx * totalGroups) / aivCoreNum;
        const int32_t gEnd   = ((aivIdx + 1) * totalGroups) / aivCoreNum;
        for (int32_t g = gStart; g < gEnd; ++g) {
          const int32_t gb  = g / NK;
          const int32_t ghk = g % NK;
          for (int32_t r = 0; r < ratio; ++r) {
            headB[myHeads]  = static_cast<int16_t>(gb);
            headHv[myHeads] = static_cast<int16_t>(ghk * ratio + r);
            ++myHeads;
          }
        }
        waveEnd[0] = myHeads;
      } else {
        const int32_t totalHeads = B * NV;
        const int32_t hStart = (aivIdx * totalHeads) / aivCoreNum;
        const int32_t hEnd   = ((aivIdx + 1) * totalHeads) / aivCoreNum;
        for (int32_t h = hStart; h < hEnd; ++h) {
          headB[myHeads]  = static_cast<int16_t>(h / NV);
          headHv[myHeads] = static_cast<int16_t>(h % NV);
          ++myHeads;
        }
        waveEnd[0] = myHeads;
      }
    }

    // Preload initial H[0] RIGHT NOW during AIC Wave 0!
    bool fp32HasLoad[3]     = {false, false, false};
    bool fp32StoreV[3]      = {false, false, false};
    bool fp32StoreM[3]      = {false, false, false};
    bool lowInHasLoad[2]    = {false, false};
    bool lowInNeedFreeM2[2] = {false, false};
    bool lowOutStoreV[2]    = {false, false};

    if (myHeads > 0) {
      const int32_t b0  = headB[0];
      const int32_t hv0 = headHv[0];
      if (valid[b0]) {
        const uint64_t ssmOff0 = (static_cast<uint64_t>(rSsmCp[b0]) * NV + hv0) * kHeadStateElems;
        if constexpr (kIsFp32) {
          DataCopy(hF32Banks_[0], ssmSGm_[ssmOff0].template ReinterpretCast<float>(), kHeadStateElems);
          SetFlag<HardEvent::MTE2_V>(evHReady_[0]);
          fp32HasLoad[0] = true;
        } else {
          DataCopy(hInLow_[0], ssmSGm_[ssmOff0], kHeadStateElems);
          SetFlag<HardEvent::MTE2_V>(evHReady_[0]);
          lowInHasLoad[0] = true;
        }
      }
    }

    // ==================== WAIT AIC WAVE 0 (OR FULL WAVE 1 IN 1-WAVE) ====================
    CrossCoreWaitFlag(kFlagW1Ready0);

    const uint64_t convSlotStride = static_cast<uint64_t>(S + 2) * convDim;
    __ubuf__ bfloat16_t* convWPtrs[2] = {
        reinterpret_cast<__ubuf__ bfloat16_t*>(convWBf16_[0].GetPhyAddr()),
        reinterpret_cast<__ubuf__ bfloat16_t*>(convWBf16_[1].GetPhyAddr()),
    };
    __ubuf__ bfloat16_t* convSeqPtrs[2] = {
        reinterpret_cast<__ubuf__ bfloat16_t*>(convSeqBf16_[0].GetPhyAddr()),
        reinterpret_cast<__ubuf__ bfloat16_t*>(convSeqBf16_[1].GetPhyAddr()),
    };
    __ubuf__ bfloat16_t* vSeqPtr    = reinterpret_cast<__ubuf__ bfloat16_t*>(vSeqBf16_.GetPhyAddr());
    __ubuf__ bfloat16_t* normWPtr   = reinterpret_cast<__ubuf__ bfloat16_t*>(normWBf16_.GetPhyAddr());
    __ubuf__ bfloat16_t* baRowPtr   = reinterpret_cast<__ubuf__ bfloat16_t*>(baRowBf16_.GetPhyAddr());
    __ubuf__ float* qSeqPtr         = reinterpret_cast<__ubuf__ float*>(qSeqF32_.GetPhyAddr());
    __ubuf__ float* kSeqPtr         = reinterpret_cast<__ubuf__ float*>(kSeqF32_.GetPhyAddr());
    __ubuf__ float* nonFlaScrPtr    = reinterpret_cast<__ubuf__ float*>(nonFlaScr_.GetPhyAddr());
    __ubuf__ float* negExpAPtr      = reinterpret_cast<__ubuf__ float*>(negExpALog_.GetPhyAddr());
    __ubuf__ float* dtBiasPtr       = reinterpret_cast<__ubuf__ float*>(dtBiasUb_.GetPhyAddr());
    __ubuf__ float* decaySeqPtr     = reinterpret_cast<__ubuf__ float*>(decaySeq_.GetPhyAddr());
    __ubuf__ float* betaSeqPtr      = reinterpret_cast<__ubuf__ float*>(betaSeq_.GetPhyAddr());

    // ==================== OPTIONAL FALLBACK STAGE A (ONLY when !useInlineGroup) ====================
    bool convM3Pending[2] = {false, false};
    bool convVPending[2]  = {false, false};
    int32_t convSeqIdx = 0;

    if (!useInlineGroup) {
      const int32_t totalConvTiles = B * convTilesPerBatch;
      if (aivIdx < aivCoreNum) {
        const int32_t tStart = (aivIdx * totalConvTiles) / aivCoreNum;
        const int32_t tEnd   = ((aivIdx + 1) * totalConvTiles) / aivCoreNum;
        for (int32_t tIdx = tStart; tIdx < tEnd; ++tIdx) {
          const int32_t b = tIdx / convTilesPerBatch;
          if (!valid[b]) continue;
          const int32_t tile = tIdx % convTilesPerBatch;
          const int32_t colOff = tile * kHeadDim;
          const uint64_t rHistBase =
              static_cast<uint64_t>(rConv[b]) * convSlotStride +
              static_cast<uint64_t>(accN[b] - 1) * convDim + colOff;
          const uint64_t wStateBase = static_cast<uint64_t>(wConv[b]) * convSlotStride + colOff;
          const uint64_t qkvBatchBase = static_cast<uint64_t>(b) * S * convDim + colOff;

          DataCopy(convWBf16_[0], convWGm_[colOff], DataCopyParams{4, 8, convRowGap, 0});
          DataCopy(convSeqBf16_[0][0], convSGm_[rHistBase], DataCopyParams{3, 8, convRowGap, 0});
          DataCopy(convSeqBf16_[0][3 * kHeadDim], wsQkvGm_[qkvBatchBase],
                   DataCopyParams{static_cast<uint16_t>(S), 8, convRowGap, 0});
          SetFlag<HardEvent::MTE2_MTE3>(evMte2M3_);
          SetFlag<HardEvent::MTE2_V>(evMte2V_);

          WaitFlag<HardEvent::MTE2_MTE3>(evMte2M3_);
          DataCopy(convSOutGm_[wStateBase], convSeqBf16_[0][1 * kHeadDim],
                   DataCopyParams{static_cast<uint16_t>(S + 2), 8, 0, convRowGap});
          SetFlag<HardEvent::MTE3_MTE2>(evM3M2_);

          WaitFlag<HardEvent::MTE2_V>(evMte2V_);
          MtpConv1dSiluVf<true, false, false>(
              convWPtrs[0], convSeqPtrs[0], vSeqPtr, nullptr, static_cast<uint16_t>(S), 1.0f);
          SetFlag<HardEvent::V_MTE3>(evOutStore_[0]);
          WaitFlag<HardEvent::V_MTE3>(evOutStore_[0]);
          DataCopy(wsConvOutGm_[qkvBatchBase], vSeqBf16_,
                   DataCopyParams{static_cast<uint16_t>(S), 8, 0, convRowGap});
          SetFlag<HardEvent::MTE3_V>(evOutFreeV_[0]);
          WaitFlag<HardEvent::MTE3_V>(evOutFreeV_[0]);

          SetFlag<HardEvent::V_MTE2>(evVMte2_);
          WaitFlag<HardEvent::V_MTE2>(evVMte2_);
          WaitFlag<HardEvent::MTE3_MTE2>(evM3M2_);
        }
      }
      CrossCoreSetFlag<0x0, PIPE_MTE3>(kFlagAivConvBar);
      CrossCoreWaitFlag(kFlagAivConvBar);
    }

    // ==================== MAIN STAGE: Multi-Wave S-Step Recurrence + 32-Slot Deferred Z RMSNorm ====================
    int32_t curWave = 0;
    bool wave2Waited  = false;
    int32_t cachedGateB = -1;
    int32_t cachedQkB   = -1;
    int32_t cachedQkHk  = -1;

    uint64_t deferOutOff[kMaxDeferRo];
    int32_t deferCount = 0;

    int32_t fp32Cur   = 0;
    int32_t fp32Other = 1;
    int32_t fp32Pref  = 2;
    bool fp32ReadNeedV[3] = {false, false, false};

    for (int32_t i = 0; i < myHeads; ++i) {
      while (curWave + 1 < numQkvWaves && i >= waveEnd[curWave]) {
        ++curWave;
        WaitAivQkvWave(curWave);
      }

      const int32_t b  = headB[i];
      const int32_t hv = headHv[i];
      const int32_t hk = hv / ratio;

      // Launch async MTE2 prefetch for head i + 1 BEFORE computing head i!
      if (i + 1 < myHeads) {
        const int32_t nb  = headB[i + 1];
        const int32_t nhv = headHv[i + 1];
        if (valid[nb]) {
          const uint64_t nextSsmOff = (static_cast<uint64_t>(rSsmCp[nb]) * NV + nhv) * kHeadStateElems;
          if constexpr (kIsFp32) {
            if (fp32ReadNeedV[fp32Pref]) {
              WaitFlag<HardEvent::V_MTE2>(evInFreeM2_[fp32Pref]);
              fp32ReadNeedV[fp32Pref] = false;
            }
            if (fp32StoreM[fp32Pref]) {
              WaitFlag<HardEvent::MTE3_MTE2>(evHStoreFreeM_[fp32Pref]);
              fp32StoreM[fp32Pref] = false;
            }
            DataCopy(hF32Banks_[fp32Pref], ssmSGm_[nextSsmOff].template ReinterpretCast<float>(), kHeadStateElems);
            SetFlag<HardEvent::MTE2_V>(evHReady_[fp32Pref]);
            fp32HasLoad[fp32Pref] = true;
          } else {
            const int32_t pSlot = (i + 1) & 1;
            if (lowInNeedFreeM2[pSlot]) {
              WaitFlag<HardEvent::V_MTE2>(evInFreeM2_[pSlot]);
              lowInNeedFreeM2[pSlot] = false;
            }
            DataCopy(hInLow_[pSlot], ssmSGm_[nextSsmOff], kHeadStateElems);
            SetFlag<HardEvent::MTE2_V>(evHReady_[pSlot]);
            lowInHasLoad[pSlot] = true;
          }
        }
      }

      if (!valid[b]) {
        for (int32_t s = 0; s < S; ++s) {
          const uint64_t outOff = ((static_cast<uint64_t>(b) * S + s) * NV + hv) * kHeadDim;
          DataCopy(outGm_[outOff], zeroBf16_, kHeadDim);
        }
        if constexpr (kIsFp32) {
          const int32_t oldCur = fp32Cur;
          fp32Cur = fp32Pref;
          fp32Pref = oldCur;
        }
        continue;
      }

      // 1. Precompute ALL S steps of gates ONCE per batch b (1 single DataCopy for all S baRows!)
      if (b != cachedGateB) {
        for (int32_t cb = 0; cb < 2; ++cb) {
          if (convVPending[cb])  { WaitFlag<HardEvent::V_MTE2>(evConvVM2_[cb]);    convVPending[cb] = false; }
          if (convM3Pending[cb]) { WaitFlag<HardEvent::MTE3_MTE2>(evConvM3M2_[cb]); convM3Pending[cb] = false; }
        }
        const uint64_t baBatchOff = static_cast<uint64_t>(b) * S * baStride;
        DataCopy(convSeqBf16_[0], wsBaGm_[baBatchOff], static_cast<uint32_t>(S * baStride));
        if ((NV & 15) != 0) {
          SetFlag<HardEvent::MTE2_S>(evMte2S_);
          WaitFlag<HardEvent::MTE2_S>(evMte2S_);
          for (int32_t s = 0; s < S; ++s) {
            const int32_t rowBase = s * baStride;
            for (int32_t x = 0; x < NV; ++x) {
              baRowBf16_.SetValue(x, convSeqBf16_[0].GetValue(rowBase + x));
              baRowBf16_.SetValue(64 + x, convSeqBf16_[0].GetValue(rowBase + NV + x));
            }
            SetFlag<HardEvent::S_V>(evSV_);
            WaitFlag<HardEvent::S_V>(evSV_);
            ComputeRowGatesVf(baRowPtr, negExpAPtr, dtBiasPtr,
                              decaySeqPtr + s * 64, betaSeqPtr + s * 64, NV);
            SetFlag<HardEvent::V_S>(evVS_);
            WaitFlag<HardEvent::V_S>(evVS_);
          }
        } else {
          SetFlag<HardEvent::MTE2_V>(evMte2V_);
          WaitFlag<HardEvent::MTE2_V>(evMte2V_);
          for (int32_t s = 0; s < S; ++s) {
            ComputeRowGatesVf(convSeqPtrs[0] + s * baStride, negExpAPtr, dtBiasPtr,
                              decaySeqPtr + s * 64, betaSeqPtr + s * 64, NV);
          }
        }
        SetFlag<HardEvent::V_MTE2>(evVMte2_);
        WaitFlag<HardEvent::V_MTE2>(evVMte2_);
        cachedGateB = b;
      }

      // 2. Prepare all S steps of normalized q[0..S-1], k[0..S-1], and v[0..S-1]
      const uint64_t rHistRow =
          static_cast<uint64_t>(rConv[b]) * convSlotStride +
          static_cast<uint64_t>(accN[b] - 1) * convDim;
      const uint64_t wStateRow = static_cast<uint64_t>(wConv[b]) * convSlotStride;
      const uint64_t qkvBatchRow = static_cast<uint64_t>(b) * S * convDim;

      if (useInlineGroup) {
        if (useDoubleConv) {
          if (b != cachedQkB || hk != cachedQkHk) {
            const int32_t cbQ = (convSeqIdx++) & 1;
            const int32_t cbK = (convSeqIdx++) & 1;
            const uint32_t qCol = static_cast<uint32_t>(hk * kHeadDim);
            const uint32_t kCol = static_cast<uint32_t>((NK + hk) * kHeadDim);

            if (convVPending[cbQ])  { WaitFlag<HardEvent::V_MTE2>(evConvVM2_[cbQ]);    convVPending[cbQ] = false; }
            if (convM3Pending[cbQ]) { WaitFlag<HardEvent::MTE3_MTE2>(evConvM3M2_[cbQ]); convM3Pending[cbQ] = false; }
            DataCopy(convWBf16_[cbQ], convWGm_[qCol], DataCopyParams{4, 8, convRowGap, 0});
            DataCopy(convSeqBf16_[cbQ][0], convSGm_[rHistRow + qCol], DataCopyParams{3, 8, convRowGap, 0});
            DataCopy(convSeqBf16_[cbQ][3 * kHeadDim], wsQkvGm_[qkvBatchRow + qCol],
                     DataCopyParams{static_cast<uint16_t>(S), 8, convRowGap, 0});
            SetFlag<HardEvent::MTE2_MTE3>(evConvM2M3_[cbQ]);
            SetFlag<HardEvent::MTE2_V>(evConvM2V_[cbQ]);

            if (convVPending[cbK])  { WaitFlag<HardEvent::V_MTE2>(evConvVM2_[cbK]);    convVPending[cbK] = false; }
            if (convM3Pending[cbK]) { WaitFlag<HardEvent::MTE3_MTE2>(evConvM3M2_[cbK]); convM3Pending[cbK] = false; }
            DataCopy(convWBf16_[cbK], convWGm_[kCol], DataCopyParams{4, 8, convRowGap, 0});
            DataCopy(convSeqBf16_[cbK][0], convSGm_[rHistRow + kCol], DataCopyParams{3, 8, convRowGap, 0});
            DataCopy(convSeqBf16_[cbK][3 * kHeadDim], wsQkvGm_[qkvBatchRow + kCol],
                     DataCopyParams{static_cast<uint16_t>(S), 8, convRowGap, 0});
            SetFlag<HardEvent::MTE2_MTE3>(evConvM2M3_[cbK]);
            SetFlag<HardEvent::MTE2_V>(evConvM2V_[cbK]);

            WaitFlag<HardEvent::MTE2_MTE3>(evConvM2M3_[cbQ]);
            DataCopy(convSOutGm_[wStateRow + qCol], convSeqBf16_[cbQ][1 * kHeadDim],
                     DataCopyParams{static_cast<uint16_t>(S + 2), 8, 0, convRowGap});
            SetFlag<HardEvent::MTE3_MTE2>(evConvM3M2_[cbQ]);
            convM3Pending[cbQ] = true;

            WaitFlag<HardEvent::MTE2_V>(evConvM2V_[cbQ]);
            MtpConv1dSiluVf<false, true, true>(
                convWPtrs[cbQ], convSeqPtrs[cbQ], nullptr, qSeqPtr, static_cast<uint16_t>(S), kInvSqrtHeadDim);
            SetFlag<HardEvent::V_MTE2>(evConvVM2_[cbQ]);
            convVPending[cbQ] = true;

            WaitFlag<HardEvent::MTE2_MTE3>(evConvM2M3_[cbK]);
            DataCopy(convSOutGm_[wStateRow + kCol], convSeqBf16_[cbK][1 * kHeadDim],
                     DataCopyParams{static_cast<uint16_t>(S + 2), 8, 0, convRowGap});
            SetFlag<HardEvent::MTE3_MTE2>(evConvM3M2_[cbK]);
            convM3Pending[cbK] = true;

            WaitFlag<HardEvent::MTE2_V>(evConvM2V_[cbK]);
            MtpConv1dSiluVf<false, true, true>(
                convWPtrs[cbK], convSeqPtrs[cbK], nullptr, kSeqPtr, static_cast<uint16_t>(S), 1.0f);
            SetFlag<HardEvent::V_MTE2>(evConvVM2_[cbK]);
            convVPending[cbK] = true;

            cachedQkB = b;
            cachedQkHk = hk;
          }
          // Inline Conv1d for V[b, hv] — convSOut MTE3 runs ASYNC during the S-step recurrence loop!
          const int32_t cbV = (convSeqIdx++) & 1;
          const uint32_t vCol = static_cast<uint32_t>((2 * NK + hv) * kHeadDim);
          if (convVPending[cbV])  { WaitFlag<HardEvent::V_MTE2>(evConvVM2_[cbV]);    convVPending[cbV] = false; }
          if (convM3Pending[cbV]) { WaitFlag<HardEvent::MTE3_MTE2>(evConvM3M2_[cbV]); convM3Pending[cbV] = false; }
          DataCopy(convWBf16_[cbV], convWGm_[vCol], DataCopyParams{4, 8, convRowGap, 0});
          DataCopy(convSeqBf16_[cbV][0], convSGm_[rHistRow + vCol], DataCopyParams{3, 8, convRowGap, 0});
          DataCopy(convSeqBf16_[cbV][3 * kHeadDim], wsQkvGm_[qkvBatchRow + vCol],
                   DataCopyParams{static_cast<uint16_t>(S), 8, convRowGap, 0});
          SetFlag<HardEvent::MTE2_MTE3>(evConvM2M3_[cbV]);
          SetFlag<HardEvent::MTE2_V>(evConvM2V_[cbV]);

          WaitFlag<HardEvent::MTE2_MTE3>(evConvM2M3_[cbV]);
          DataCopy(convSOutGm_[wStateRow + vCol], convSeqBf16_[cbV][1 * kHeadDim],
                   DataCopyParams{static_cast<uint16_t>(S + 2), 8, 0, convRowGap});
          SetFlag<HardEvent::MTE3_MTE2>(evConvM3M2_[cbV]);
          convM3Pending[cbV] = true;

          WaitFlag<HardEvent::MTE2_V>(evConvM2V_[cbV]);
          MtpConv1dSiluVf<true, false, false>(
              convWPtrs[cbV], convSeqPtrs[cbV], vSeqPtr, nullptr, static_cast<uint16_t>(S), 1.0f);
          SetFlag<HardEvent::V_MTE2>(evConvVM2_[cbV]);
          convVPending[cbV] = true;
        } else {
          if (b != cachedQkB || hk != cachedQkHk) {
            RunInlineMtpConvTile<false, true, true>(
                rHistRow, wStateRow, qkvBatchRow, static_cast<uint32_t>(hk * kHeadDim),
                convRowGap, S, nullptr, qSeqPtr, kInvSqrtHeadDim, convWPtrs[0], convSeqPtrs[0]);
            RunInlineMtpConvTile<false, true, true>(
                rHistRow, wStateRow, qkvBatchRow, static_cast<uint32_t>((NK + hk) * kHeadDim),
                convRowGap, S, nullptr, kSeqPtr, 1.0f, convWPtrs[0], convSeqPtrs[0]);
            cachedQkB = b;
            cachedQkHk = hk;
          }
          RunInlineMtpConvTile<true, false, false>(
              rHistRow, wStateRow, qkvBatchRow, static_cast<uint32_t>((2 * NK + hv) * kHeadDim),
              convRowGap, S, vSeqPtr, nullptr, 1.0f, convWPtrs[0], convSeqPtrs[0]);
        }
      } else {
        if (b != cachedQkB || hk != cachedQkHk) {
          DataCopy(convSeqBf16_[0], wsConvOutGm_[qkvBatchRow + static_cast<uint64_t>(hk) * kHeadDim],
                   DataCopyParams{static_cast<uint16_t>(S), 8, convRowGap, 0});
          SetFlag<HardEvent::MTE2_V>(evMte2V_);
          WaitFlag<HardEvent::MTE2_V>(evMte2V_);
          MtpBf16SeqToL2NormF32Vf(convSeqPtrs[0], qSeqPtr, static_cast<uint16_t>(S), kInvSqrtHeadDim);
          SetFlag<HardEvent::V_MTE2>(evVMte2_);
          WaitFlag<HardEvent::V_MTE2>(evVMte2_);

          DataCopy(convSeqBf16_[0], wsConvOutGm_[qkvBatchRow + static_cast<uint64_t>(NK + hk) * kHeadDim],
                   DataCopyParams{static_cast<uint16_t>(S), 8, convRowGap, 0});
          SetFlag<HardEvent::MTE2_V>(evMte2V_);
          WaitFlag<HardEvent::MTE2_V>(evMte2V_);
          MtpBf16SeqToL2NormF32Vf(convSeqPtrs[0], kSeqPtr, static_cast<uint16_t>(S), 1.0f);
          SetFlag<HardEvent::V_MTE2>(evVMte2_);
          WaitFlag<HardEvent::V_MTE2>(evVMte2_);
          cachedQkB = b;
          cachedQkHk = hk;
        }
        DataCopy(vSeqBf16_, wsConvOutGm_[qkvBatchRow + static_cast<uint64_t>(2 * NK + hv) * kHeadDim],
                 DataCopyParams{static_cast<uint16_t>(S), 8, convRowGap, 0});
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
      }

      // 3. Wait for prefetched initial H[i]
      if constexpr (kIsFp32) {
        if (fp32HasLoad[fp32Cur]) {
          WaitFlag<HardEvent::MTE2_V>(evHReady_[fp32Cur]);
          fp32HasLoad[fp32Cur] = false;
        }
      } else {
        const int32_t curInSlot = i & 1;
        if (lowInHasLoad[curInSlot]) {
          WaitFlag<HardEvent::MTE2_V>(evHReady_[curInSlot]);
          lowInHasLoad[curInSlot] = false;
        }
      }

      // 4. ULTRA-TIGHT S-step recurrence loop: ZERO MTE2, ZERO V_MTE2, ZERO Z wait!
      for (int32_t s = 0; s < S; ++s) {
        if (deferCount == kMaxDeferRo) {
          FlushDeferredZ(deferOutOff, deferCount, wave2Waited, convVPending, normWPtr);
        }
        const uint64_t rowIdx = static_cast<uint64_t>(b) * S + s;
        const uint64_t outOff = (rowIdx * NV + hv) * kHeadDim;
        const uint64_t ssmWriteOff =
            (static_cast<uint64_t>(wSsmBase[b] + s) * NV + hv) * kHeadStateElems;

        __ubuf__ float* qStepPtr = qSeqPtr + static_cast<uint32_t>(s) * kHeadDim;
        __ubuf__ float* kStepPtr = kSeqPtr + static_cast<uint32_t>(s) * kHeadDim;
        __ubuf__ bfloat16_t* vStepPtr = vSeqPtr + static_cast<uint32_t>(s) * kHeadDim;
        __ubuf__ float* decayStepPtr = decaySeqPtr + static_cast<uint32_t>(s) * 64U + hv;
        __ubuf__ float* betaStepPtr  = betaSeqPtr  + static_cast<uint32_t>(s) * 64U + hv;
        __ubuf__ bfloat16_t* roSlotPtr =
            reinterpret_cast<__ubuf__ bfloat16_t*>(roDefer_[deferCount * kHeadDim].GetPhyAddr());

        if constexpr (kIsFp32) {
          const int32_t dstBank = fp32Other;
          if (fp32StoreV[dstBank]) {
            WaitFlag<HardEvent::MTE3_V>(evHStoreFreeV_[dstBank]);
            fp32StoreV[dstBank] = false;
          }
          MtpRecurrenceFp32Vf<Fla>(
              reinterpret_cast<__ubuf__ float*>(hF32Banks_[fp32Cur].GetPhyAddr()),
              reinterpret_cast<__ubuf__ float*>(hF32Banks_[dstBank].GetPhyAddr()),
              qStepPtr, kStepPtr, vStepPtr,
              decayStepPtr, betaStepPtr, roSlotPtr, nonFlaScrPtr);
          if (s == S - 1) {
            // fp32Cur rotates to oldOther -> fp32Pref; invariant guarantees fp32ReadNeedV[fp32Cur] == false.
            SetFlag<HardEvent::V_MTE2>(evInFreeM2_[fp32Cur]);
            fp32ReadNeedV[fp32Cur] = true;
          }
          SetFlag<HardEvent::V_MTE3>(evHStore_[dstBank]);
          WaitFlag<HardEvent::V_MTE3>(evHStore_[dstBank]);
          DataCopy(ssmSOutGm_[ssmWriteOff].template ReinterpretCast<float>(),
                   hF32Banks_[dstBank], kHeadStateElems);
          SetFlag<HardEvent::MTE3_V>(evHStoreFreeV_[dstBank]);
          fp32StoreV[dstBank] = true;
          if (s == S - 2) {
            // Only the bank written at s == S - 2 rotates to oldOther -> fp32Pref for future MTE2 prefetch.
            // Causal chain M2(Wait MTE3_MTE2) -> MTE2_V -> V -> V_MTE3 -> M3(Set MTE3_MTE2) forbids double-set.
            SetFlag<HardEvent::MTE3_MTE2>(evHStoreFreeM_[dstBank]);
            fp32StoreM[dstBank] = true;
          }
          fp32Other = fp32Cur;
          fp32Cur   = dstBank;
        } else {
          const int32_t outSlot = s & 1;
          const int32_t curInSlot = i & 1;
          if (lowOutStoreV[outSlot]) {
            WaitFlag<HardEvent::MTE3_V>(evHStoreFreeV_[outSlot]);
            lowOutStoreV[outSlot] = false;
          }
          __ubuf__ float* hLivePtr = reinterpret_cast<__ubuf__ float*>(hLiveF32_.GetPhyAddr());
          __ubuf__ StateT* hOutPtr = reinterpret_cast<__ubuf__ StateT*>(hOutLow_[outSlot].GetPhyAddr());
          if (s == 0) {
            __ubuf__ StateT* hInPtr = reinterpret_cast<__ubuf__ StateT*>(hInLow_[curInSlot].GetPhyAddr());
            MtpRecurrenceLowStateVf<Fla, StateT, true>(
                hInPtr, hLivePtr, hOutPtr, qStepPtr, kStepPtr, vStepPtr,
                decayStepPtr, betaStepPtr, roSlotPtr, nonFlaScrPtr);
            SetFlag<HardEvent::V_MTE2>(evInFreeM2_[curInSlot]);
            lowInNeedFreeM2[curInSlot] = true;
          } else {
            MtpRecurrenceLowStateVf<Fla, StateT, false>(
                nullptr, hLivePtr, hOutPtr, qStepPtr, kStepPtr, vStepPtr,
                decayStepPtr, betaStepPtr, roSlotPtr, nonFlaScrPtr);
          }
          SetFlag<HardEvent::V_MTE3>(evHStore_[outSlot]);
          WaitFlag<HardEvent::V_MTE3>(evHStore_[outSlot]);
          DataCopy(ssmSOutGm_[ssmWriteOff], hOutLow_[outSlot], kHeadStateElems);
          SetFlag<HardEvent::MTE3_V>(evHStoreFreeV_[outSlot]);
          lowOutStoreV[outSlot] = true;
        }
        deferOutOff[deferCount++] = outOff;
      }

      if constexpr (kIsFp32) {
        const int32_t oldCur   = fp32Cur;
        const int32_t oldOther = fp32Other;
        const int32_t oldPref  = fp32Pref;
        fp32Cur   = oldPref;
        fp32Other = oldCur;
        fp32Pref  = oldOther;
      }

      // Release vSeqBf16_ read before next head overwrites it via MTE2
      if (!useInlineGroup) {
        SetFlag<HardEvent::V_MTE2>(evVMte2_);
        WaitFlag<HardEvent::V_MTE2>(evVMte2_);
      }
    }

    while (curWave + 1 < numQkvWaves) {
      ++curWave;
      WaitAivQkvWave(curWave);
    }
    FlushDeferredZ(deferOutOff, deferCount, wave2Waited, convVPending, normWPtr);
    if (!wave2Waited) {
      CrossCoreWaitFlag(kFlagWave2Ready);
    }

    for (int32_t b = 0; b < 3; ++b) {
      if (fp32ReadNeedV[b]) WaitFlag<HardEvent::V_MTE2>(evInFreeM2_[b]);
      if (fp32StoreV[b]) WaitFlag<HardEvent::MTE3_V>(evHStoreFreeV_[b]);
      if (fp32StoreM[b]) WaitFlag<HardEvent::MTE3_MTE2>(evHStoreFreeM_[b]);
    }
    for (int32_t b = 0; b < 2; ++b) {
      if (lowOutStoreV[b])    WaitFlag<HardEvent::MTE3_V>(evHStoreFreeV_[b]);
      if (lowInNeedFreeM2[b]) WaitFlag<HardEvent::V_MTE2>(evInFreeM2_[b]);
      if (convVPending[b])    WaitFlag<HardEvent::V_MTE2>(evConvVM2_[b]);
      if (convM3Pending[b])   WaitFlag<HardEvent::MTE3_MTE2>(evConvM3M2_[b]);
    }

    PipeBarrier<PIPE_ALL>();
    for (int32_t b = 0; b < 3; ++b) {
      pipe_.ReleaseEventID<HardEvent::MTE2_V>(evHReady_[b]);
      pipe_.ReleaseEventID<HardEvent::V_MTE3>(evHStore_[b]);
      pipe_.ReleaseEventID<HardEvent::MTE3_V>(evHStoreFreeV_[b]);
      pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(evHStoreFreeM_[b]);
      pipe_.ReleaseEventID<HardEvent::V_MTE2>(evInFreeM2_[b]);
    }
    for (int32_t b = 0; b < 2; ++b) {
      pipe_.ReleaseEventID<HardEvent::V_MTE3>(evOutStore_[b]);
      pipe_.ReleaseEventID<HardEvent::MTE3_V>(evOutFreeV_[b]);
      pipe_.ReleaseEventID<HardEvent::MTE2_V>(evConvM2V_[b]);
      pipe_.ReleaseEventID<HardEvent::V_MTE2>(evConvVM2_[b]);
      pipe_.ReleaseEventID<HardEvent::MTE2_MTE3>(evConvM2M3_[b]);
      pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(evConvM3M2_[b]);
    }
    pipe_.ReleaseEventID<HardEvent::MTE2_V>(evMte2V_);
    pipe_.ReleaseEventID<HardEvent::V_MTE2>(evVMte2_);
    pipe_.ReleaseEventID<HardEvent::MTE2_MTE3>(evMte2M3_);
    pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(evM3M2_);
    pipe_.ReleaseEventID<HardEvent::MTE2_S>(evMte2S_);
    pipe_.ReleaseEventID<HardEvent::S_V>(evSV_);
    pipe_.ReleaseEventID<HardEvent::V_S>(evVS_);
    pipe_.Destroy();
  }

 private:
  __aicore__ inline void FlushDeferredZ(
      const uint64_t* deferOutOff, int32_t& deferCount, bool& wave2Waited,
      bool* convVPending, __ubuf__ bfloat16_t* normWPtr) {
    if (deferCount == 0) {
      return;
    }
    for (int32_t b = 0; b < 2; ++b) {
      if (convVPending[b]) {
        WaitFlag<HardEvent::V_MTE2>(evConvVM2_[b]);
        convVPending[b] = false;
      }
    }
    if (!wave2Waited) {
      CrossCoreWaitFlag(kFlagWave2Ready);
      wave2Waited = true;
    }
    bool zInFlight[2] = {false, false};
    bool zNeedFree[2] = {false, false};
    bool oPending[2]  = {false, false};

    DataCopy(zBf16_[0], wsZGm_[deferOutOff[0]], kHeadDim);
    SetFlag<HardEvent::MTE2_V>(evZReady_[0]);
    zInFlight[0] = true;

    for (int32_t k = 0; k < deferCount; ++k) {
      const int32_t zb = k & 1;
      if (k + 1 < deferCount) {
        const int32_t nzb = (k + 1) & 1;
        if (zNeedFree[nzb]) {
          WaitFlag<HardEvent::V_MTE2>(evZFreeM2_[nzb]);
          zNeedFree[nzb] = false;
        }
        DataCopy(zBf16_[nzb], wsZGm_[deferOutOff[k + 1]], kHeadDim);
        SetFlag<HardEvent::MTE2_V>(evZReady_[nzb]);
        zInFlight[nzb] = true;
      }
      if (zInFlight[zb]) {
        WaitFlag<HardEvent::MTE2_V>(evZReady_[zb]);
        zInFlight[zb] = false;
      }
      if (oPending[zb]) {
        WaitFlag<HardEvent::MTE3_V>(evOutFreeV_[zb]);
        oPending[zb] = false;
      }
      RmsNormGatedVf(
          reinterpret_cast<__ubuf__ bfloat16_t*>(roDefer_[k * kHeadDim].GetPhyAddr()),
          reinterpret_cast<__ubuf__ bfloat16_t*>(zBf16_[zb].GetPhyAddr()),
          normWPtr,
          reinterpret_cast<__ubuf__ bfloat16_t*>(outBf16_[zb].GetPhyAddr()));
      SetFlag<HardEvent::V_MTE2>(evZFreeM2_[zb]);
      zNeedFree[zb] = true;
      SetFlag<HardEvent::V_MTE3>(evOutStore_[zb]);
      WaitFlag<HardEvent::V_MTE3>(evOutStore_[zb]);
      DataCopy(outGm_[deferOutOff[k]], outBf16_[zb], kHeadDim);
      SetFlag<HardEvent::MTE3_V>(evOutFreeV_[zb]);
      oPending[zb] = true;
    }
    for (int32_t b = 0; b < 2; ++b) {
      if (zNeedFree[b]) WaitFlag<HardEvent::V_MTE2>(evZFreeM2_[b]);
      if (oPending[b]) WaitFlag<HardEvent::MTE3_V>(evOutFreeV_[b]);
    }
    deferCount = 0;
  }

  template <bool WriteBf16, bool WriteF32, bool DoL2Norm>
  __aicore__ inline void RunInlineMtpConvTile(
      uint64_t rHistRow, uint64_t wStateRow, uint64_t qkvBatchRow,
      uint32_t colOff, uint16_t convRowGap, int32_t S,
      __ubuf__ bfloat16_t* outBf16Seq, __ubuf__ float* outF32Seq,
      float l2Scale, __ubuf__ bfloat16_t* convWPtr, __ubuf__ bfloat16_t* convSeqPtr) {
    DataCopy(convWBf16_[0], convWGm_[colOff], DataCopyParams{4, 8, convRowGap, 0});
    DataCopy(convSeqBf16_[0][0], convSGm_[rHistRow + colOff], DataCopyParams{3, 8, convRowGap, 0});
    DataCopy(convSeqBf16_[0][3 * kHeadDim], wsQkvGm_[qkvBatchRow + colOff],
             DataCopyParams{static_cast<uint16_t>(S), 8, convRowGap, 0});
    SetFlag<HardEvent::MTE2_MTE3>(evMte2M3_);
    SetFlag<HardEvent::MTE2_V>(evMte2V_);

    WaitFlag<HardEvent::MTE2_MTE3>(evMte2M3_);
    DataCopy(convSOutGm_[wStateRow + colOff], convSeqBf16_[0][1 * kHeadDim],
             DataCopyParams{static_cast<uint16_t>(S + 2), 8, 0, convRowGap});
    SetFlag<HardEvent::MTE3_MTE2>(evM3M2_);

    WaitFlag<HardEvent::MTE2_V>(evMte2V_);
    MtpConv1dSiluVf<WriteBf16, WriteF32, DoL2Norm>(
        convWPtr, convSeqPtr, outBf16Seq, outF32Seq, static_cast<uint16_t>(S), l2Scale);

    SetFlag<HardEvent::V_MTE2>(evVMte2_);
    WaitFlag<HardEvent::V_MTE2>(evVMte2_);
    WaitFlag<HardEvent::MTE3_MTE2>(evM3M2_);
  }

  TPipe pipe_;
  TBuf<TPosition::VECCALC> hPoolBuf_, qSeqF32Buf_, kSeqF32Buf_, vSeqBf16Buf_;
  TBuf<TPosition::VECCALC> convWBf16Buf_, convSeqBf16Buf_, roDeferBuf_, gatesSeqBuf_;
  TBuf<TPosition::VECCALC> vecBf16Buf_, nonFlaScrBuf_, metaBuf_;

  LocalTensor<uint8_t> hPoolRaw_, metaRaw_;
  LocalTensor<float> hF32Banks_[3], hLiveF32_, qSeqF32_, kSeqF32_, gatesSeq_, decaySeq_, betaSeq_, nonFlaScr_;
  LocalTensor<StateT> hOutLow_[2], hInLow_[2];
  LocalTensor<bfloat16_t> vSeqBf16_, convWBf16_[2], convSeqBf16_[2], roDefer_, vecBf16_;
  LocalTensor<bfloat16_t> normWBf16_, zeroBf16_, zBf16_[2], outBf16_[2], baRowBf16_;
  LocalTensor<float> aLogUb_, dtBiasUb_, negExpALog_;
  LocalTensor<int32_t> rIdxUb_, wIdxUb_, accUb_;

  GlobalTensor<bfloat16_t> wsQkvGm_, wsZGm_, wsBaGm_, wsConvOutGm_;
  GlobalTensor<bfloat16_t> convWGm_, convSGm_, convSOutGm_, normWGm_, outGm_;
  GlobalTensor<float> aLogGm_, dtBiasGm_;
  GlobalTensor<StateT> ssmSGm_, ssmSOutGm_;
  GlobalTensor<int32_t> rIdxGm_, wIdxGm_, accGm_;

  event_t evHReady_[3], evHStore_[3], evHStoreFreeV_[3], evHStoreFreeM_[3], evInFreeM2_[3];
  event_t evZReady_[2], evZFreeM2_[2], evOutStore_[2], evOutFreeV_[2];
  event_t evConvM2V_[2], evConvVM2_[2], evConvM2M3_[2], evConvM3M2_[2];
  event_t evMte2V_, evVMte2_, evMte2S_, evSV_, evVS_, evMte2M3_, evM3M2_;
};

}  // namespace mega_gdn_inproj_mtp_a5

#endif  // MEGA_GDN_INPROJ_ND_MTP_DECODE_A5_KERNEL_H_
