/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#ifndef MEGA_GDN_INPROJ_ND_DECODE_KERNEL_H_
#define MEGA_GDN_INPROJ_ND_DECODE_KERNEL_H_

#include <cstdint>
#include "kernel_operator.h"
#include "mega_gdn_decode_opt_kernel.h"

// We use direct FFTS CrossCoreSetFlag/CrossCoreWaitFlag instead of AscendC Matmul KFC.
// Override CANN MIX_AIC_1_2 wrapper's auto-inserted matmul::clearWorkspace(workspace)
// as a no-op to avoid unnecessary SysWorkspace GM zeroing + PIPE_ALL stall on every call.
namespace matmul {
__aicore__ inline void clearWorkspace(__gm__ uint8_t*) {}
}  // namespace matmul

namespace mega_gdn_inproj_opt {

using namespace AscendC;
using namespace mega_gdn_opt;

// FFTS cross-core sync flag IDs (0..7 strictly disjoint from AscendC system flags 8..15, ZERO reuse)
constexpr uint16_t kFlagAicWave1ABar = 0;  // Mode 0x0: all AICs finish Wave 1A (hk < splitHk + BA)
constexpr uint16_t kFlagWave1AReady  = 1;  // Mode 0x2: each AIC wakes its 2 paired AIVs (Wave 1A ready)
constexpr uint16_t kFlagAicWave1BBar = 2;  // Mode 0x0: all AICs finish Wave 1B (hk >= splitHk)
constexpr uint16_t kFlagWave1BReady  = 3;  // Mode 0x2: each AIC wakes its 2 paired AIVs (Wave 1B ready)
constexpr uint16_t kFlagAicWave2Bar  = 4;  // Mode 0x0: all AICs finish Wave 2 (Z)
constexpr uint16_t kFlagWave2Ready   = 5;  // Mode 0x2: each AIC wakes its 2 paired AIVs (Wave 2 ready)

// Wave mode selection (100% deterministic from B, NK, NV, isFp32State):
//   2 = 2-Wave Classic (B <= 4, NK < 2, or canonical B=16/32 BF16/FP16 with NoL2 + Phase-0 H[0] unpack):
//       Overlaps AIC Wave 2 Z (~7.8 us) with AIV Gates + Conv1d + H[0..2]!
//   5 = 2-Wave Zero-Contention Compute Overlap (canonical B=16/32 FP32 with NoL2):
//       Phase-0 preloads H[0..1] (pure read). During AIC Wave 2 Z (~7.8 us), AIV runs pure ZERO-HBM
//       Gates + Conv1d + NormQK + H[0] SSM + H[1] SSM (~6 us!), then waits Wave 2 before H_out MTE3!
//   3 = 3-Wave Early-Wake (other B >= 5, e.g. B=8, 12, 17, 24).
__aicore__ inline uint32_t ComputeDecodeWaveMode(
    uint32_t B, uint32_t NK, uint32_t NV, bool isFp32State) {
  (void)NV;
  (void)isFp32State;
  if (B <= 4U || NK < 2U) {
    return 2U;
  }
  // 3-Wave Early-Wake + Coprime AIC/AIV HBM Channel Spreading across B >= 5:
  //   - B=16 (splitHk=2): lc=0,1 wake at ~5 us and finish their 2 extra heads during Wave 1B,
  //     leaving ALL 48 cores with exactly 4 heads at Wave 1B ready!
  //   - B=32 (splitHk=3): Team A (16 cores) wakes at ~8 us, Team B (32 cores) has 10 single-batch heads!
  return 3U;
}

template <typename T>
__aicore__ inline __gm__ T* TagNoL2(__gm__ T* ptr) {
  AscendC::GlobalTensor<T> gt;
  gt.SetGlobalBuffer(ptr);
  gt.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
  return const_cast<__gm__ T*>(gt.GetPhyAddr());
}

// v27 Adaptive L2 Restraint: bypass L2 when per-layer SSM state >= 8 MiB
// (B * NV * sizeof(StateT) >= 512, since 16384 elems/head):
//   - FP32 (NV=16): B >= 8  (eliminates 33k-67k L2 thrash; DEC FP32 B=8 -12.1%, B=12 -15.7%)
//   - BF16/FP16 (NV=16): B >= 16 (keeps B<=8 4 MiB working set L2-resident)
template <typename StateT>
__aicore__ inline bool ShouldBypassL2Decode(int32_t B, int32_t NV) {
  return (static_cast<int64_t>(B) * static_cast<int64_t>(NV) * static_cast<int64_t>(sizeof(StateT))) >= 512LL;
}

__aicore__ inline uint32_t ComputeDecodeSplitHk(
    uint32_t waveMode, uint32_t B, uint32_t nkHeads, uint32_t nvHeads) {
  if (waveMode != 3U || nkHeads < 2U) {
    return nkHeads;
  }
  if (B == 16U && nkHeads == 8U && nvHeads == 16U) {
    return 2U;
  }
  if (B == 32U && nkHeads == 8U && nvHeads == 16U) {
    return 3U;
  }
  return nkHeads / 2U;
}

// ============================================================================
// Deterministic QKV+BA Sub-Wave Panel Planner (shared across all AIC engines)
//   Zero-split fast plans for canonical 35B TP=2 shapes (24 AIC cores):
//     - splitHk=2: Wave 1A <= 3 panels/core; Wave 1B == EXACTLY 8 panels/core!
//     - splitHk=3: Wave 1A <= 5 panels/core; Wave 1B <= 7 panels/core!
//     - splitHk=4: Wave 1A/1B <= 6 panels/core!
// ============================================================================
struct SubWavePlan {
  uint32_t segCount;
  uint32_t wStart[3];
  uint32_t dstCol[3];
  uint32_t cnt[3];
  uint32_t baStart;
  uint32_t baCnt;
  uint32_t baStep;
  uint32_t baContig;
};

__aicore__ inline void BuildSubWavePlan(
    uint32_t aicIdx,
    uint32_t aicCoreNum,
    uint32_t nkHeads,
    uint32_t nvHeads,
    uint32_t hkBeg,
    uint32_t hkEnd,
    uint32_t baPanels,
    SubWavePlan& plan) {
  plan.segCount = 0U;
  plan.baStart = 0U;
  plan.baCnt = 0U;
  plan.baStep = aicCoreNum;
  plan.baContig = 1U;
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
  const uint32_t subTotal = qCnt + kCnt + vCnt;

  // Fast Plan 1: splitHk=2 Wave 1A (Q=16, K=16, V=32, BA=2 -> max 3 panels/core, 0 splits!)
  if (aicCoreNum == 24U && qCnt == 16U && kCnt == 16U && vCnt == 32U && baPanels == 2U) {
    if (aicIdx < 6U) {
      const uint32_t s = (aicIdx * 16U) / 6U;
      const uint32_t e = ((aicIdx + 1U) * 16U) / 6U;
      plan.segCount = 1U; plan.wStart[0] = qWStart + s; plan.dstCol[0] = (qWStart + s) * 16U; plan.cnt[0] = e - s;
    } else if (aicIdx < 12U) {
      const uint32_t lc = aicIdx - 6U;
      const uint32_t s = (lc * 16U) / 6U;
      const uint32_t e = ((lc + 1U) * 16U) / 6U;
      plan.segCount = 1U; plan.wStart[0] = kWStart + s; plan.dstCol[0] = (kWStart + s) * 16U; plan.cnt[0] = e - s;
    } else if (aicIdx < 23U) {
      const uint32_t vc = aicIdx - 12U;
      const uint32_t s = (vc * 32U) / 11U;
      const uint32_t e = ((vc + 1U) * 32U) / 11U;
      plan.segCount = 1U; plan.wStart[0] = vWStart + s; plan.dstCol[0] = (vWStart + s) * 16U; plan.cnt[0] = e - s;
    } else {
      plan.baStart = 0U; plan.baCnt = 1U; plan.baContig = 2U;
    }
    return;
  }

  // Fast Plan 2: splitHk=2 Wave 1B (Q=48, K=48, V=96 -> EXACTLY 8 panels/core on ALL 24 cores!)
  if (aicCoreNum == 24U && qCnt == 48U && kCnt == 48U && vCnt == 96U && baPanels == 0U) {
    plan.segCount = 1U;
    const uint32_t wS = (aicIdx < 6U) ? (qWStart + aicIdx * 8U)
                       : (aicIdx < 12U) ? (kWStart + (aicIdx - 6U) * 8U)
                                        : (vWStart + (aicIdx - 12U) * 8U);
    plan.wStart[0] = wS; plan.dstCol[0] = wS * 16U; plan.cnt[0] = 8U;
    return;
  }

  // Fast Plan 3: splitHk=3 Wave 1A (Q=24, K=24, V=48, BA=2 -> max 5 panels/core, 0 splits!)
  if (aicCoreNum == 24U && qCnt == 24U && kCnt == 24U && vCnt == 48U && baPanels == 2U) {
    if (aicIdx < 6U) {
      const uint32_t wS = qWStart + aicIdx * 4U;
      plan.segCount = 1U; plan.wStart[0] = wS; plan.dstCol[0] = wS * 16U; plan.cnt[0] = 4U;
    } else if (aicIdx < 12U) {
      const uint32_t wS = kWStart + (aicIdx - 6U) * 4U;
      plan.segCount = 1U; plan.wStart[0] = wS; plan.dstCol[0] = wS * 16U; plan.cnt[0] = 4U;
    } else if (aicIdx < 23U) {
      const uint32_t vc = aicIdx - 12U;
      const uint32_t s = (vc * 48U) / 11U;
      const uint32_t e = ((vc + 1U) * 48U) / 11U;
      plan.segCount = 1U; plan.wStart[0] = vWStart + s; plan.dstCol[0] = (vWStart + s) * 16U; plan.cnt[0] = e - s;
    } else {
      plan.baStart = 0U; plan.baCnt = 1U; plan.baContig = 2U;
    }
    return;
  }

  // Fast Plan 4: splitHk=3 Wave 1B (Q=40, K=40, V=80 -> 6-7 panels/core, 0 splits!)
  if (aicCoreNum == 24U && qCnt == 40U && kCnt == 40U && vCnt == 80U && baPanels == 0U) {
    plan.segCount = 1U;
    if (aicIdx < 6U) {
      const uint32_t s = (aicIdx * 40U) / 6U;
      const uint32_t e = ((aicIdx + 1U) * 40U) / 6U;
      plan.wStart[0] = qWStart + s; plan.dstCol[0] = (qWStart + s) * 16U; plan.cnt[0] = e - s;
    } else if (aicIdx < 12U) {
      const uint32_t lc = aicIdx - 6U;
      const uint32_t s = (lc * 40U) / 6U;
      const uint32_t e = ((lc + 1U) * 40U) / 6U;
      plan.wStart[0] = kWStart + s; plan.dstCol[0] = (kWStart + s) * 16U; plan.cnt[0] = e - s;
    } else {
      const uint32_t vc = aicIdx - 12U;
      const uint32_t s = (vc * 80U) / 12U;
      const uint32_t e = ((vc + 1U) * 80U) / 12U;
      plan.wStart[0] = vWStart + s; plan.dstCol[0] = (vWStart + s) * 16U; plan.cnt[0] = e - s;
    }
    return;
  }

  // Fast Plan 5: splitHk=4 Wave 1A / 1B (Q=32, K=32, V=64 across 24 cores: 6 Q, 6 K, 12 V)
  if (aicCoreNum == 24U && qCnt == 32U && kCnt == 32U && vCnt == 64U &&
      (baPanels == 0U || baPanels == 2U)) {
    if (aicIdx < 6U) {
      const uint32_t s = (aicIdx * 32U) / 6U;
      const uint32_t e = ((aicIdx + 1U) * 32U) / 6U;
      plan.segCount = 1U;
      plan.wStart[0] = qWStart + s;
      plan.dstCol[0] = (qWStart + s) * 16U;
      plan.cnt[0] = e - s;
    } else if (aicIdx < 12U) {
      const uint32_t lc = aicIdx - 6U;
      const uint32_t s = (lc * 32U) / 6U;
      const uint32_t e = ((lc + 1U) * 32U) / 6U;
      plan.segCount = 1U;
      plan.wStart[0] = kWStart + s;
      plan.dstCol[0] = (kWStart + s) * 16U;
      plan.cnt[0] = e - s;
    } else {
      const uint32_t vc = aicIdx - 12U;
      if (baPanels == 2U) {
        uint32_t vs = 0U;
        uint32_t vn = 0U;
        if (vc < 6U) {
          vs = vc * 6U;
          vn = 6U;
        } else if (vc < 10U) {
          vs = 36U + (vc - 6U) * 5U;
          vn = 5U;
        } else if (vc == 10U) {
          vs = 56U;
          vn = 4U;
          plan.baStart = 0U;
          plan.baCnt = 1U;
        } else {
          vs = 60U;
          vn = 4U;
          plan.baStart = 1U;
          plan.baCnt = 1U;
        }
        plan.segCount = 1U;
        plan.wStart[0] = vWStart + vs;
        plan.dstCol[0] = (vWStart + vs) * 16U;
        plan.cnt[0] = vn;
      } else {
        const uint32_t s = (vc * 64U) / 12U;
        const uint32_t e = ((vc + 1U) * 64U) / 12U;
        plan.segCount = 1U;
        plan.wStart[0] = vWStart + s;
        plan.dstCol[0] = (vWStart + s) * 16U;
        plan.cnt[0] = e - s;
      }
    }
    return;
  }

  // General exact 3-segment partition for arbitrary (NK, NV, aicCoreNum, baPanels)
  if (subTotal > 0U) {
    const uint32_t discount = (baPanels > 0U && baPanels < aicCoreNum && subTotal >= 2U * aicCoreNum) ? 1U : 0U;
    const uint32_t effTotal = subTotal + discount * baPanels;
    const uint32_t effBase = effTotal / aicCoreNum;
    const uint32_t effRem = effTotal % aicCoreNum;
    uint32_t myStart = 0U;
    uint32_t myCount = 0U;
    uint32_t prefix = 0U;
    for (uint32_t c = 0U; c < aicCoreNum; ++c) {
      const uint32_t rc = (aicCoreNum - 1U) - c;
      const uint32_t cBa = (rc < baPanels) ? (1U + (baPanels - 1U - rc) / aicCoreNum) : 0U;
      const uint32_t cQkv = (effBase + static_cast<uint32_t>(c < effRem)) - discount * cBa;
      if (c == aicIdx) {
        myStart = prefix;
        myCount = cQkv;
      }
      prefix += cQkv;
    }
    const uint32_t myEnd = myStart + myCount;
    const uint32_t segOffs[3]   = {0U, qCnt, qCnt + kCnt};
    const uint32_t segLens[3]   = {qCnt, kCnt, vCnt};
    const uint32_t segWBase[3]  = {qWStart, kWStart, vWStart};
    for (uint32_t s = 0U; s < 3U; ++s) {
      const uint32_t lo = (myStart > segOffs[s]) ? myStart : segOffs[s];
      const uint32_t hi = (myEnd < segOffs[s] + segLens[s]) ? myEnd : (segOffs[s] + segLens[s]);
      if (hi > lo) {
        const uint32_t localStart = lo - segOffs[s];
        const uint32_t wS = segWBase[s] + localStart;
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
// AIC CUBE ENGINE (General K): 3-Wave Pipelined Dual-ND (Hardware ND2NZ) InProj MatMul
//   Zero weight modification: consumes original PyTorch ND [N_qkvz, K] + ND [2*NV, K]!
//   Wave 1A: QKV[0..splitHk) + BA -> wsQkv + wsBa -> FFTS Wave 1A
//   Wave 1B: QKV[splitHk..NK)     -> wsQkv        -> FFTS Wave 1B
//   Wave 2 : Z                    -> wsZ          -> FFTS Wave 2
// ============================================================================
template <uint32_t MAlign>
class InProjNdAicEngine {
 public:
  static constexpr uint32_t kStageK = 256;
  static constexpr uint32_t kLeafK = 64;
  static constexpr uint32_t kLeafKWide = 128;
  static constexpr uint32_t kMaxPanels = 12;
  static constexpr uint32_t kMaxBN = kMaxPanels * 16;
  static constexpr uint32_t kWeightBanks = 3;
  static constexpr uint32_t kAbBanks = 2;
  static constexpr uint32_t kLocBanks = 2;
  static constexpr uint32_t kMFractals = MAlign / 16;

  static constexpr uint32_t kA1CapElems = 98304;
  static constexpr uint32_t kA1StageElems = MAlign * kStageK;
  static constexpr uint32_t kB1BankElems = kMaxBN * kStageK;
  static constexpr uint32_t kA2BankElems = MAlign * kLeafKWide;
  static constexpr uint32_t kB2BankElems = 128 * kLeafKWide;
  static constexpr uint32_t kLocBankElems = MAlign * kMaxBN;

  static_assert((kA1CapElems + kWeightBanks * kB1BankElems) * 2 <= 524288, "L1 capacity <= 512KB");
  static_assert(kWeightBanks * kA1StageElems <= kA1CapElems, "Staged A1 capacity");
  static_assert(kAbBanks * kA2BankElems * 2 <= 65536, "L0A capacity <= 64KB");
  static_assert(kAbBanks * kB2BankElems * 2 <= 65536, "L0B capacity <= 64KB");
  static_assert(kMaxBN * kLeafK <= kB2BankElems, "L0B covers kMaxBN * kLeafK");
  static_assert(kLocBanks * kLocBankElems * 4 <= 131072, "L0C capacity <= 128KB");

  __aicore__ inline InProjNdAicEngine() {}

  __aicore__ __attribute__((noinline)) void Run(
      GM_ADDR hiddenGmAddr,
      GM_ADDR qkvzWeightGmAddr,
      GM_ADDR baWeightGmAddr,
      GM_ADDR wsQkvGmAddr,
      GM_ADDR wsZGmAddr,
      GM_ADDR wsBaGmAddr,
      uint32_t bSize,
      uint32_t kSize,
      uint32_t nkHeads,
      uint32_t nvHeads,
      uint32_t waveMode,
      uint32_t splitHk,
      uint32_t convDim,
      uint32_t valueDim,
      uint32_t baStride,
      uint32_t aicCoreNum) {
    B_ = bSize;
    K_ = kSize;
    baRows_ = 2U * nvHeads;
    numSegments_ = (K_ + kStageK - 1U) / kStageK;
    residentA_ = (static_cast<uint64_t>(MAlign) * static_cast<uint64_t>(K_) <= kA1CapElems);
    curLocBank_ = 0U;
    leafCounter_ = 0U;
    a1NeedWait_ = false;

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

    const uint32_t convPanels = convDim / 16U;
    const uint32_t zPanels = valueDim / 16U;
    const uint32_t baPanels = (2U * nvHeads + 15U) / 16U;

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hiddenGmAddr), static_cast<uint64_t>(B_) * K_);
    wQkvzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzWeightGmAddr),
                             static_cast<uint64_t>(convDim + valueDim) * K_);
    // Note: Keep default L2 caching enabled for ND weights so L2 coalesces ND2NZ's
    // 32B-per-row strided k1 slices within each 128B/512B HBM cacheline (proven -0.5~2.2us on Cold-L2 ABBA).
    wBaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(baWeightGmAddr),
                           static_cast<uint64_t>(baRows_) * K_);
    wsQkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsQkvGmAddr), static_cast<uint64_t>(B_) * convDim);
    wsZGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsZGmAddr), static_cast<uint64_t>(B_) * valueDim);
    wsBaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBaGmAddr), static_cast<uint64_t>(B_) * baStride);

    a1Ready_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
    for (uint32_t b = 0; b < kWeightBanks; ++b) {
      bReady_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
      bFree_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
      SetFlag<HardEvent::MTE1_MTE2>(bFree_[b]);
    }
    for (uint32_t b = 0; b < kAbBanks; ++b) {
      abReady_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_M>());
      abFree_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_MTE1>());
      SetFlag<HardEvent::M_MTE1>(abFree_[b]);
    }
    for (uint32_t b = 0; b < kLocBanks; ++b) {
      locReady_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_FIX>());
      locFree_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::FIX_M>());
      SetFlag<HardEvent::FIX_M>(locFree_[b]);
    }

    if (residentA_) {
      Nd2NzParams copyA{};
      copyA.ndNum = 1;
      copyA.nValue = static_cast<uint16_t>(B_);
      copyA.dValue = static_cast<uint16_t>(K_);
      copyA.srcDValue = static_cast<uint16_t>(K_);
      copyA.dstNzC0Stride = static_cast<uint16_t>(MAlign);
      copyA.dstNzNStride = 1;
      DataCopy(a1_, xGm_, copyA);
      SetFlag<HardEvent::MTE2_MTE1>(a1Ready_);
      a1NeedWait_ = true;
    }

    if (waveMode == 1U) {
      if (aicIdx < aicCoreNum) {
        const uint32_t totalQZ = convPanels + zPanels;
        const uint32_t myStart = (aicIdx * totalQZ) / aicCoreNum;
        const uint32_t myEnd   = ((aicIdx + 1U) * totalQZ) / aicCoreNum;
        if (myStart < convPanels) {
          const uint32_t qEnd = (myEnd < convPanels) ? myEnd : convPanels;
          if (qEnd > myStart) {
            ComputePanelRange(false, myStart, qEnd - myStart, wsQkvGm_, myStart * 16U, convDim);
          }
        }
        if (myEnd > convPanels) {
          const uint32_t zS = (myStart > convPanels) ? (myStart - convPanels) : 0U;
          const uint32_t zE = myEnd - convPanels;
          if (zE > zS) {
            ComputePanelRange(false, convPanels + zS, zE - zS, wsZGm_, zS * 16U, valueDim);
          }
        }
        const uint32_t revIdx = (aicCoreNum - 1U) - aicIdx;
        for (uint32_t bp = revIdx; bp < baPanels; bp += aicCoreNum) {
          ComputePanelChunk(true, bp, 1U, wsBaGm_, bp * 16U, baStride);
        }
      }
      CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave1ABar);
      CrossCoreWaitFlag(kFlagAicWave1ABar);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave1AReady);
    } else if (waveMode == 2U || waveMode == 5U) {
      if (aicIdx < aicCoreNum) {
        const uint32_t qStart = (aicIdx * convPanels) / aicCoreNum;
        const uint32_t qEnd   = ((aicIdx + 1U) * convPanels) / aicCoreNum;
        if (qEnd > qStart) {
          ComputePanelRange(false, qStart, qEnd - qStart, wsQkvGm_, qStart * 16U, convDim);
        }
        const uint32_t revIdx = (aicCoreNum - 1U) - aicIdx;
        for (uint32_t bp = revIdx; bp < baPanels; bp += aicCoreNum) {
          ComputePanelChunk(true, bp, 1U, wsBaGm_, bp * 16U, baStride);
        }
      }
      CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave1ABar);
      CrossCoreWaitFlag(kFlagAicWave1ABar);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave1AReady);

      if (aicIdx < aicCoreNum) {
        const uint32_t zStart = (aicIdx * zPanels) / aicCoreNum;
        const uint32_t myZPanels = ((aicIdx + 1U) * zPanels) / aicCoreNum - zStart;
        if (myZPanels > 0U) {
          ComputePanelRange(false, convPanels + zStart, myZPanels, wsZGm_, zStart * 16U, valueDim);
        }
      }
      CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave2Bar);
      CrossCoreWaitFlag(kFlagAicWave2Bar);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave2Ready);
    } else {
      SubWavePlan planA{}, planB{};
      BuildSubWavePlan(aicIdx, aicCoreNum, nkHeads, nvHeads, 0U, splitHk, baPanels, planA);
      BuildSubWavePlan(aicIdx, aicCoreNum, nkHeads, nvHeads, splitHk, nkHeads, 0U, planB);

      // ==================== WAVE 1A: QKV[0..splitHk) + BA ====================
      for (uint32_t s = 0U; s < planA.segCount; ++s) {
        ComputePanelRange(false, planA.wStart[s], planA.cnt[s], wsQkvGm_, planA.dstCol[s], convDim);
      }
      for (uint32_t bi = 0U; bi < planA.baCnt; ++bi) {
        const uint32_t bp = planA.baStart + bi * planA.baStep;
        ComputePanelChunk(true, bp, planA.baContig, wsBaGm_, bp * 16U, baStride);
      }
      CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave1ABar);
      CrossCoreWaitFlag(kFlagAicWave1ABar);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave1AReady);

      // ==================== WAVE 1B: QKV[splitHk..NK) ====================
      for (uint32_t s = 0U; s < planB.segCount; ++s) {
        ComputePanelRange(false, planB.wStart[s], planB.cnt[s], wsQkvGm_, planB.dstCol[s], convDim);
      }
      CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave1BBar);
      CrossCoreWaitFlag(kFlagAicWave1BBar);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave1BReady);

      // ==================== WAVE 2: Z ====================
      if (aicIdx < aicCoreNum) {
        const uint32_t zStart = (aicIdx * zPanels) / aicCoreNum;
        const uint32_t myZPanels = ((aicIdx + 1U) * zPanels) / aicCoreNum - zStart;
        if (myZPanels > 0U) {
          ComputePanelRange(false, convPanels + zStart, myZPanels, wsZGm_, zStart * 16U, valueDim);
        }
      }
      CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave2Bar);
      CrossCoreWaitFlag(kFlagAicWave2Bar);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave2Ready);
    }

    if (a1NeedWait_) {
      WaitFlag<HardEvent::MTE2_MTE1>(a1Ready_);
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
    PipeBarrier<PIPE_ALL>();
    pipe_.Destroy();
  }

 private:
  __aicore__ inline void CopyStage(uint32_t bank, bool isBa, uint32_t pStart, uint32_t P, uint32_t seg) {
    const uint32_t kOff = seg * kStageK;
    const uint32_t segK = (K_ - kOff < kStageK) ? (K_ - kOff) : kStageK;
    if (!residentA_) {
      Nd2NzParams copyA{};
      copyA.ndNum = 1;
      copyA.nValue = static_cast<uint16_t>(B_);
      copyA.dValue = static_cast<uint16_t>(segK);
      copyA.srcDValue = static_cast<uint16_t>(K_);
      copyA.dstNzC0Stride = static_cast<uint16_t>(MAlign);
      copyA.dstNzNStride = 1;
      DataCopy(a1_[bank * kA1StageElems], xGm_[kOff], copyA);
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
    copyB.dValue = static_cast<uint16_t>(segK);
    copyB.srcDValue = static_cast<uint16_t>(K_);
    copyB.dstNzC0Stride = static_cast<uint16_t>(P * 16U);
    copyB.dstNzNStride = 1;
    const uint64_t wOff = static_cast<uint64_t>(pStart) * 16ULL * K_ + kOff;
    if (isBa) {
      DataCopy(b1_[bank * kB1BankElems], wBaGm_[wOff], copyB);
    } else {
      DataCopy(b1_[bank * kB1BankElems], wQkvzGm_[wOff], copyB);
    }
  }

  __aicore__ inline void ComputePanelChunk(bool isBa, uint32_t pStart, uint32_t P,
                                           const GlobalTensor<bfloat16_t>& dstGm,
                                           uint32_t dstColStart, uint32_t dstRowStride) {
    const uint32_t prefDepth = (numSegments_ < kWeightBanks) ? numSegments_ : kWeightBanks;
    for (uint32_t s = 0; s < prefDepth; ++s) {
      WaitFlag<HardEvent::MTE1_MTE2>(bFree_[s]);
      CopyStage(s, isBa, pStart, P, s);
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
      const uint32_t leafK = (P <= 8U && (segK % kLeafKWide) == 0U) ? kLeafKWide : kLeafK;
      const uint32_t innerCount = segK / leafK;

      WaitFlag<HardEvent::MTE2_MTE1>(bReady_[bank]);

      LoadData2DParams loadA{};
      loadA.repeatTimes = static_cast<uint8_t>(leafK / 16U);
      loadA.srcStride = kMFractals;
      loadA.dstGap = 0;
      loadA.ifTranspose = false;

      // ND2NZ on [P*16, segK] yields [k1, n1, n0=16, k0=16] — directly contiguous for L0B (no transpose)!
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
            ? (kOff + inner * leafK) * MAlign
            : (bank * kA1StageElems + inner * leafK * MAlign);
#pragma unroll
        for (uint32_t mt = 0; mt < kMFractals; ++mt) {
          LoadData(aTile[mt * (leafK / 16U) * 256U], a1_[aBase + mt * 256U], loadA);
        }
        const uint32_t bBase = bank * kB1BankElems + inner * leafK * P * 16U;
        LoadData(bTile, b1_[bBase], loadB);
        SetFlag<HardEvent::MTE1_M>(abReady_[abBank]);

        if (inner + 1U == innerCount) {
          SetFlag<HardEvent::MTE1_MTE2>(bFree_[bank]);
          const uint32_t nextSeg = seg + kWeightBanks;
          if (nextSeg < numSegments_) {
            WaitFlag<HardEvent::MTE1_MTE2>(bFree_[bank]);
            CopyStage(bank, isBa, pStart, P, nextSeg);
            SetFlag<HardEvent::MTE2_MTE1>(bReady_[bank]);
          }
        }

        WaitFlag<HardEvent::MTE1_M>(abReady_[abBank]);
        if (seg == 0U && inner == 0U) {
          WaitFlag<HardEvent::FIX_M>(locFree_[locBank]);
        }
        MmadParams mm{};
        mm.m = MAlign;
        mm.n = bnCols;
        mm.k = leafK;
        mm.cmatrixInitVal = (seg == 0U && inner == 0U);
        mm.unitFlag = 0;
        Mmad(acc, aTile, bTile, mm);
        if (kMFractals * P < 10U) {
          PipeBarrier<PIPE_M>();
        }
        SetFlag<HardEvent::M_MTE1>(abFree_[abBank]);
      }
    }

    SetFlag<HardEvent::M_FIX>(locReady_[locBank]);
    WaitFlag<HardEvent::M_FIX>(locReady_[locBank]);
    FixpipeParamsV220 store{};
    store.nSize = static_cast<uint16_t>(bnCols);
    store.mSize = static_cast<uint16_t>(B_);
    store.srcStride = static_cast<uint16_t>(MAlign);
    store.dstStride = dstRowStride;
    store.ndNum = 1;
    store.quantPre = QuantMode_t::F322BF16;
    store.unitFlag = 0;
    Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(dstGm[dstColStart], acc, store);
    SetFlag<HardEvent::FIX_M>(locFree_[locBank]);
    curLocBank_ ^= 1U;
  }

  __aicore__ inline void ComputePanelRange(bool isBa, uint32_t rangeStartPanel, uint32_t rangePanels,
                                           const GlobalTensor<bfloat16_t>& dstGm,
                                           uint32_t dstColOffset, uint32_t dstRowStride) {
    uint32_t done = 0U;
    while (done < rangePanels) {
      const uint32_t rem = rangePanels - done;
      const uint32_t chunkP = (rem > kMaxPanels) ? kMaxPanels : rem;
      ComputePanelChunk(isBa, rangeStartPanel + done, chunkP, dstGm,
                        dstColOffset + done * 16U, dstRowStride);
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
  event_t a1Ready_;

  uint32_t B_ = 0;
  uint32_t K_ = 0;
  uint32_t baRows_ = 0;
  uint32_t numSegments_ = 0;
  uint32_t curLocBank_ = 0;
  uint32_t leafCounter_ = 0;
  bool residentA_ = false;
  bool a1NeedWait_ = false;
};

// ============================================================================
// AIC FAST-PATH ENGINE FOR K == 2048: Dual-ND Hardware ND2NZ 128 KiB 2-Panel
//   Streaming (3-Bank 384 KiB L1 Ring) + Single-LoadData Zero-Transpose L0B!
//   Zero weight modification: consumes original PyTorch ND [6144,2048] + [32,2048]!
// ============================================================================
template <uint32_t MAlign>
class InProjNdFullLeafK2048Engine {
 public:
  static constexpr uint32_t kK = 2048;
  static constexpr uint32_t kPanelElems = 16U * kK;
  static constexpr uint32_t kBankElems = 2U * kPanelElems;  // 2 contiguous panels = 128 KiB burst!
  static constexpr uint32_t kWeightBanks = 3;               // 3 * 128 KiB = 384 KiB (6 panels in flight!)
  static constexpr uint32_t kAbBanks = 2;
  static constexpr uint32_t kLocBanks = 2;
  static constexpr uint32_t kMaxFixPanels = 16;
  static constexpr uint32_t kLeafK = (MAlign == 16U) ? 1024U : 512U;
  static constexpr uint32_t kLeaves = kK / kLeafK;
  static constexpr uint32_t kA1Elems = MAlign * kK;
  static constexpr uint32_t kA2TotalElems = (MAlign == 16U) ? (16U * kK) : (kAbBanks * MAlign * kLeafK);
  static constexpr uint32_t kB2LeafElems = 16U * kLeafK;
  static constexpr uint32_t kB2BankElems = 16384U;          // 32 KiB per bank -> supports n=32, k=512 (2x32KB=64KB L0B)!
  static constexpr uint32_t kPanelLocElems = MAlign * 16U;
  static constexpr uint32_t kLocBankElems = kMaxFixPanels * kPanelLocElems;

  static_assert((kA1Elems + kWeightBanks * kBankElems) * 2 <= 524288, "L1 <= 512KB");
  static_assert(kA2TotalElems * 2 <= 65536, "L0A <= 64KB");
  static_assert(kAbBanks * kB2BankElems * 2 <= 65536, "L0B <= 64KB");
  static_assert(kLocBanks * kLocBankElems * 4 <= 131072, "L0C <= 128KB");

  __aicore__ inline InProjNdFullLeafK2048Engine() {}

  __aicore__ __attribute__((noinline)) void Run(
      GM_ADDR hiddenGmAddr,
      GM_ADDR qkvzWeightGmAddr,
      GM_ADDR baWeightGmAddr,
      GM_ADDR wsQkvGmAddr,
      GM_ADDR wsZGmAddr,
      GM_ADDR wsBaGmAddr,
      uint32_t B,
      uint32_t nkHeads,
      uint32_t nvHeads,
      uint32_t waveMode,
      uint32_t splitHk,
      uint32_t convDim,
      uint32_t valueDim,
      uint32_t baStride,
      uint32_t aicCoreNum) {
    B_ = B;
    convDim_ = convDim;
    valueDim_ = valueDim;
    baStride_ = baStride;
    baRows_ = 2U * nvHeads;
    curLocBank_ = 0U;
    leafCounter_ = 0U;
    a2Loaded_ = false;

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

    const uint32_t convPanels = convDim / 16U;
    const uint32_t zPanels = valueDim / 16U;
    const uint32_t baPanels = (2U * nvHeads + 15U) / 16U;

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hiddenGmAddr), static_cast<uint64_t>(B_) * kK);
    wQkvzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzWeightGmAddr),
                             static_cast<uint64_t>(convDim + valueDim) * kK);
    // Keep default L2 caching enabled for ND weights so L2 coalesces ND2NZ's 32B strided k1 slices!
    wBaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(baWeightGmAddr),
                           static_cast<uint64_t>(baRows_) * kK);
    wsQkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsQkvGmAddr), static_cast<uint64_t>(B_) * convDim);
    wsZGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsZGmAddr), static_cast<uint64_t>(B_) * valueDim);
    wsBaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBaGmAddr), static_cast<uint64_t>(B_) * baStride);

    for (uint32_t b = 0; b < kWeightBanks; ++b) {
      bReady_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
      bFree_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
      SetFlag<HardEvent::MTE1_MTE2>(bFree_[b]);
    }
    for (uint32_t b = 0; b < kAbBanks; ++b) {
      abReady_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_M>());
      abFree_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_MTE1>());
      SetFlag<HardEvent::M_MTE1>(abFree_[b]);
    }
    for (uint32_t b = 0; b < kLocBanks; ++b) {
      locReady_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_FIX>());
      locFree_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::FIX_M>());
      SetFlag<HardEvent::FIX_M>(locFree_[b]);
    }

    // a1_ DMA precedes all b1_ DMAs on in-order PIPE_MTE2, so the first WaitFlag<MTE2_MTE1>(bReady_)
    // guarantees a1_ completion without an extra event ID.
    if (aicIdx < aicCoreNum) {
      Nd2NzParams copyA{};
      copyA.ndNum = 1;
      copyA.nValue = static_cast<uint16_t>(B_);
      copyA.dValue = kK;
      copyA.srcDValue = kK;
      copyA.dstNzC0Stride = static_cast<uint16_t>(MAlign);
      copyA.dstNzNStride = 1;
      DataCopy(a1_, xGm_, copyA);
    }

    // Hardware ND2NZ for [16, 2048] (1 panel = 64 KiB) and [32, 2048] (2 panels = 128 KiB):
    // Produces [k1=0..127, n1=0..cnt-1, n0=0..15, k0=0..15] directly in L0B-ready layout (ifTranspose=false)!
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

    loadB_.repeatTimes = static_cast<uint8_t>(kLeafK / 16U);
    loadB_.srcStride = 1;
    loadB_.dstGap = 0;
    loadB_.ifTranspose = false;

    // For 2-panel burst (n=32, k=512): 32 K-fractals x 2 N-fractals = 64 consecutive fractals!
    loadB2_.repeatTimes = 64U;
    loadB2_.srcStride = 1;
    loadB2_.dstGap = 0;
    loadB2_.ifTranspose = false;

    mmInit_.m = MAlign;
    mmInit_.n = 16U;
    mmInit_.k = kLeafK;
    mmInit_.cmatrixInitVal = true;
    mmInit_.unitFlag = 0;
    mmAccum_ = mmInit_;
    mmAccum_.cmatrixInitVal = false;

    mm32Init_.m = MAlign;
    mm32Init_.n = 32U;
    mm32Init_.k = 512U;
    mm32Init_.cmatrixInitVal = true;
    mm32Init_.unitFlag = 0;
    mm32Accum_ = mm32Init_;
    mm32Accum_.cmatrixInitVal = false;

    storeBase_.mSize = static_cast<uint16_t>(B_);
    storeBase_.srcStride = static_cast<uint16_t>(MAlign);
    storeBase_.ndNum = 1;
    storeBase_.quantPre = QuantMode_t::F322BF16;
    storeBase_.unitFlag = 0;

    if (waveMode == 1U) {
      if (aicCoreNum == 24U && convPanels == 256U && zPanels == 128U && baPanels == 2U) {
        if (aicIdx < 24U) {
          const uint32_t pIdx = (aicIdx * 7U) % 24U;
          const bool hasBa = (aicIdx < 2U);
          bool baPref = false;
          if (pIdx < 16U) {
            baPref = RunContiguousRange(false, pIdx * 16U, 16U, wsQkvGm_, pIdx * 256U, convDim_,
                                        false, hasBa, true, aicIdx);
          } else {
            const uint32_t zc = pIdx - 16U;
            baPref = RunContiguousRange(false, 256U + zc * 16U, 16U, wsZGm_, zc * 256U, valueDim_,
                                        false, hasBa, true, aicIdx);
          }
          if (hasBa) {
            RunContiguousRange(true, aicIdx, 1U, wsBaGm_, aicIdx * 16U, baStride_,
                               baPref, false, false, 0U);
          }
        }
      } else if (aicIdx < aicCoreNum) {
        const uint32_t totalQZ = convPanels + zPanels;
        const uint32_t myStart = (aicIdx * totalQZ) / aicCoreNum;
        const uint32_t myEnd   = ((aicIdx + 1U) * totalQZ) / aicCoreNum;
        if (myStart < convPanels) {
          const uint32_t qEnd = (myEnd < convPanels) ? myEnd : convPanels;
          if (qEnd > myStart) {
            RunContiguousRange(false, myStart, qEnd - myStart, wsQkvGm_, myStart * 16U, convDim_,
                               false, false, false, 0U);
          }
        }
        if (myEnd > convPanels) {
          const uint32_t zS = (myStart > convPanels) ? (myStart - convPanels) : 0U;
          const uint32_t zE = myEnd - convPanels;
          if (zE > zS) {
            RunContiguousRange(false, convPanels + zS, zE - zS, wsZGm_, zS * 16U, valueDim_,
                               false, false, false, 0U);
          }
        }
        const uint32_t revIdx = (aicCoreNum - 1U) - aicIdx;
        for (uint32_t bp = revIdx; bp < baPanels; bp += aicCoreNum) {
          RunContiguousRange(true, bp, 1U, wsBaGm_, bp * 16U, baStride_, false, false, false, 0U);
        }
      }
      CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave1ABar);
      CrossCoreWaitFlag(kFlagAicWave1ABar);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave1AReady);
    } else if (waveMode == 2U || waveMode == 5U) {
      uint32_t zStart = 0U, nZ = 0U;
      if (aicCoreNum == 24U && convPanels == 256U && baPanels == 2U) {
        if (aicIdx < 24U) {
          const uint32_t pIdx = (B_ >= 32U) ? ((aicIdx * 7U) % 24U) : aicIdx;
          if (pIdx < 16U) {
            RunContiguousRange(false, pIdx * 11U, 11U, wsQkvGm_, pIdx * 176U, convDim_,
                               false, false, false, 0U);
          } else if (pIdx < 22U) {
            const uint32_t qs = 176U + (pIdx - 16U) * 10U;
            RunContiguousRange(false, qs, 10U, wsQkvGm_, qs * 16U, convDim_,
                               false, false, false, 0U);
          } else {
            const uint32_t qs = 236U + (pIdx - 22U) * 10U;
            const uint32_t bp = pIdx - 22U;
            const bool baPref = RunContiguousRange(false, qs, 10U, wsQkvGm_, qs * 16U, convDim_,
                                                   false, true, true, bp);
            RunContiguousRange(true, bp, 1U, wsBaGm_, bp * 16U, baStride_, baPref, false, false, 0U);
          }
          zStart = (pIdx * zPanels) / 24U;
          nZ = ((pIdx + 1U) * zPanels) / 24U - zStart;
        }
      } else if (aicIdx < aicCoreNum) {
        const uint32_t qStart = (aicIdx * convPanels) / aicCoreNum;
        const uint32_t qEnd   = ((aicIdx + 1U) * convPanels) / aicCoreNum;
        if (qEnd > qStart) {
          RunContiguousRange(false, qStart, qEnd - qStart, wsQkvGm_, qStart * 16U, convDim_,
                             false, false, false, 0U);
        }
        const uint32_t revIdx = (aicCoreNum - 1U) - aicIdx;
        for (uint32_t bp = revIdx; bp < baPanels; bp += aicCoreNum) {
          RunContiguousRange(true, bp, 1U, wsBaGm_, bp * 16U, baStride_, false, false, false, 0U);
        }
        zStart = (aicIdx * zPanels) / aicCoreNum;
        nZ = ((aicIdx + 1U) * zPanels) / aicCoreNum - zStart;
      }
      CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave1ABar);
      const bool wave2Prefetched = (nZ > 0U) && PrefetchFirstChunk(false, convPanels + zStart, nZ);
      CrossCoreWaitFlag(kFlagAicWave1ABar);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave1AReady);

      if (nZ > 0U) {
        RunContiguousRange(false, convPanels + zStart, nZ, wsZGm_, zStart * 16U, valueDim_,
                           wave2Prefetched, false, false, 0U);
      }
      CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave2Bar);
      CrossCoreWaitFlag(kFlagAicWave2Bar);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave2Ready);
    } else {
      const uint32_t pIdx = (aicCoreNum == 24U && aicIdx < 24U && B_ >= 32U) ? ((aicIdx * 7U) % 24U) : aicIdx;
      SubWavePlan planA{}, planB{};
      BuildSubWavePlan(pIdx, aicCoreNum, nkHeads, nvHeads, 0U, splitHk, baPanels, planA);
      BuildSubWavePlan(pIdx, aicCoreNum, nkHeads, nvHeads, splitHk, nkHeads, 0U, planB);

      uint32_t zStart = 0U, nZ = 0U;
      if (aicIdx < aicCoreNum) {
        zStart = (pIdx * zPanels) / aicCoreNum;
        nZ = ((pIdx + 1U) * zPanels) / aicCoreNum - zStart;
      }

      const bool tailPrefBa = (planA.segCount == 1U && planA.baCnt == 1U && planA.baContig == 1U);
      bool baPref = false;
      for (uint32_t s = 0U; s < planA.segCount; ++s) {
        baPref = RunContiguousRange(false, planA.wStart[s], planA.cnt[s], wsQkvGm_, planA.dstCol[s], convDim_,
                                    false, tailPrefBa, true, planA.baStart);
      }
      for (uint32_t bi = 0U; bi < planA.baCnt; ++bi) {
        const uint32_t bp = planA.baStart + bi * planA.baStep;
        RunContiguousRange(true, bp, planA.baContig, wsBaGm_, bp * 16U, baStride_,
                           (tailPrefBa && bi == 0U && baPref), false, false, 0U);
      }

      CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave1ABar);
      const bool wave1BPrefetched =
          (planB.segCount > 0U && planB.cnt[0] > 0U) && PrefetchFirstChunk(false, planB.wStart[0], planB.cnt[0]);
      CrossCoreWaitFlag(kFlagAicWave1ABar);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave1AReady);

      for (uint32_t s = 0U; s < planB.segCount; ++s) {
        RunContiguousRange(false, planB.wStart[s], planB.cnt[s], wsQkvGm_, planB.dstCol[s], convDim_,
                           (s == 0U && wave1BPrefetched), false, false, 0U);
      }

      CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave1BBar);
      const bool wave2Prefetched = (nZ > 0U) && PrefetchFirstChunk(false, convPanels + zStart, nZ);
      CrossCoreWaitFlag(kFlagAicWave1BBar);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave1BReady);

      if (nZ > 0U) {
        RunContiguousRange(false, convPanels + zStart, nZ, wsZGm_, zStart * 16U, valueDim_,
                           wave2Prefetched, false, false, 0U);
      }

      CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave2Bar);
      CrossCoreWaitFlag(kFlagAicWave2Bar);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave2Ready);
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
    PipeBarrier<PIPE_ALL>();
    pipe_.Destroy();
  }

 private:
  __aicore__ inline void LoadWeightPanels(uint32_t bank, bool isBa, uint32_t panelStart, uint32_t cnt) {
    if (isBa) {
      const uint32_t rowStart = panelStart * 16U;
      const uint32_t remRows = (baRows_ > rowStart) ? (baRows_ - rowStart) : 0U;
      const uint32_t actualRows = (remRows < cnt * 16U) ? remRows : (cnt * 16U);
      Nd2NzParams copyBa{};
      copyBa.ndNum = 1;
      copyBa.nValue = static_cast<uint16_t>(actualRows);
      copyBa.dValue = kK;
      copyBa.srcDValue = kK;
      copyBa.dstNzC0Stride = static_cast<uint16_t>(cnt * 16U);
      copyBa.dstNzNStride = 1;
      DataCopy(b1_[bank * kBankElems], wBaGm_[static_cast<uint64_t>(rowStart) * kK], copyBa);
    } else {
      DataCopy(b1_[bank * kBankElems],
               wQkvzGm_[static_cast<uint64_t>(panelStart) * kPanelElems],
               (cnt == 2U) ? copyB2_ : copyB1_);
    }
  }

  __aicore__ inline void EnsureA2Loaded() {
    if constexpr (MAlign == 16U) {
      if (!a2Loaded_) {
        a2Loaded_ = true;
        LoadData2DParams loadA{};
        loadA.repeatTimes = 128U;
        loadA.srcStride = 1;
        loadA.dstGap = 0;
        loadA.ifTranspose = false;
        LoadData(a2_, a1_, loadA);
      }
    }
  }

  __aicore__ inline static uint32_t CalcFastStartSlots(uint32_t chunkP, uint32_t* slotOff, uint32_t* slotCnt) {
    if (chunkP == 0U) return 0U;
    uint32_t n = 0U;
    uint32_t off = 0U;
    if (chunkP >= 3U && (MAlign == 16U || ((chunkP & 1U) == 1U))) {
      slotOff[n] = 0U;
      slotCnt[n] = 1U;
      ++n;
      off = 1U;
    }
    while (off < chunkP) {
      const uint32_t rem = chunkP - off;
      const uint32_t cnt = (rem >= 2U) ? 2U : 1U;
      slotOff[n] = off;
      slotCnt[n] = cnt;
      ++n;
      off += cnt;
    }
    return n;
  }

  __aicore__ __attribute__((noinline)) bool PrefetchFirstChunk(bool isBa, uint32_t wStart, uint32_t totalCount) {
    if (totalCount == 0U) {
      return false;
    }
    const uint32_t firstChunk = (totalCount > kMaxFixPanels) ? kMaxFixPanels : totalCount;
    uint32_t slotOff[10], slotCnt[10];
    const uint32_t numSlots = CalcFastStartSlots(firstChunk, slotOff, slotCnt);
    const uint32_t pref = (numSlots < kWeightBanks) ? numSlots : kWeightBanks;
    for (uint32_t s = 0U; s < pref; ++s) {
      WaitFlag<HardEvent::MTE1_MTE2>(bFree_[s]);
      LoadWeightPanels(s, isBa, wStart + slotOff[s], slotCnt[s]);
      SetFlag<HardEvent::MTE2_MTE1>(bReady_[s]);
    }
    return true;
  }

  __aicore__ inline void ComputePanelFromB1(uint32_t b1OffElems, uint32_t locOffElems,
                                            uint32_t bank, uint32_t nextCnt,
                                            bool nextIsBa, uint32_t nextWeightPanel) {
    WaitFlag<HardEvent::MTE2_MTE1>(bReady_[bank]);
    EnsureA2Loaded();

    auto acc = cBuf_[locOffElems];

    if constexpr (MAlign == 16U) {
      {
        const uint32_t ab = (leafCounter_++) & 1U;
        WaitFlag<HardEvent::M_MTE1>(abFree_[ab]);
        LoadData(b2_[ab * kB2BankElems], b1_[b1OffElems], loadB_);
        SetFlag<HardEvent::MTE1_M>(abReady_[ab]);
        WaitFlag<HardEvent::MTE1_M>(abReady_[ab]);
        Mmad(acc, a2_[0], b2_[ab * kB2BankElems], mmInit_);
        PipeBarrier<PIPE_M>();
        SetFlag<HardEvent::M_MTE1>(abFree_[ab]);
      }
      {
        const uint32_t ab = (leafCounter_++) & 1U;
        WaitFlag<HardEvent::M_MTE1>(abFree_[ab]);
        LoadData(b2_[ab * kB2BankElems], b1_[b1OffElems + kB2LeafElems], loadB_);
        SetFlag<HardEvent::MTE1_M>(abReady_[ab]);
        SetFlag<HardEvent::MTE1_MTE2>(bFree_[bank]);
        if (nextCnt > 0U) {
          WaitFlag<HardEvent::MTE1_MTE2>(bFree_[bank]);
          LoadWeightPanels(bank, nextIsBa, nextWeightPanel, nextCnt);
          SetFlag<HardEvent::MTE2_MTE1>(bReady_[bank]);
        }
        WaitFlag<HardEvent::MTE1_M>(abReady_[ab]);
        Mmad(acc, a2_[kB2LeafElems], b2_[ab * kB2BankElems], mmAccum_);
        SetFlag<HardEvent::M_MTE1>(abFree_[ab]);
      }
    } else {
      LoadData2DParams loadA{};
      loadA.repeatTimes = static_cast<uint8_t>(kLeafK / 16U);
      loadA.srcStride = 2;
      loadA.dstGap = 0;
      loadA.ifTranspose = false;
      constexpr uint32_t kA2Bank = MAlign * kLeafK;
      for (uint32_t leaf = 0U; leaf < kLeaves; ++leaf) {
        const uint32_t ab = (leafCounter_++) & 1U;
        WaitFlag<HardEvent::M_MTE1>(abFree_[ab]);
        auto aTile = a2_[ab * kA2Bank];
        auto bTile = b2_[ab * kB2BankElems];
        const uint32_t aOff = leaf * kA2Bank;
        LoadData(aTile[0], a1_[aOff], loadA);
        LoadData(aTile[kA2Bank / 2U], a1_[aOff + 256U], loadA);
        LoadData(bTile, b1_[b1OffElems + leaf * kB2LeafElems], loadB_);
        SetFlag<HardEvent::MTE1_M>(abReady_[ab]);
        if (leaf + 1U == kLeaves) {
          SetFlag<HardEvent::MTE1_MTE2>(bFree_[bank]);
          if (nextCnt > 0U) {
            WaitFlag<HardEvent::MTE1_MTE2>(bFree_[bank]);
            LoadWeightPanels(bank, nextIsBa, nextWeightPanel, nextCnt);
            SetFlag<HardEvent::MTE2_MTE1>(bReady_[bank]);
          }
        }
        WaitFlag<HardEvent::MTE1_M>(abReady_[ab]);
        Mmad(acc, aTile, bTile, (leaf == 0U) ? mmInit_ : mmAccum_);
        if (leaf + 1U < kLeaves) {
          PipeBarrier<PIPE_M>();
        }
        SetFlag<HardEvent::M_MTE1>(abFree_[ab]);
      }
    }
  }

  // Dual-panel (n=32, k=512) compute for BOTH MAlign==16 and MAlign==32!
  // Single contiguous 64-fractal LoadData with ifTranspose=false directly from ND2NZ b1_!
  __aicore__ inline void ComputeTwoPanelsFromB1(uint32_t b1OffElems, uint32_t locOffElems,
                                                uint32_t bank, uint32_t nextCnt,
                                                bool nextIsBa, uint32_t nextWeightPanel) {
    WaitFlag<HardEvent::MTE2_MTE1>(bReady_[bank]);
    EnsureA2Loaded();

    auto acc = cBuf_[locOffElems];
    LoadData2DParams loadA{};
    if constexpr (MAlign == 32U) {
      loadA.repeatTimes = 32U;
      loadA.srcStride = 2;
      loadA.dstGap = 0;
      loadA.ifTranspose = false;
    }
    constexpr uint32_t kA2Bank32 = 32U * 512U;

    for (uint32_t leaf = 0U; leaf < 4U; ++leaf) {
      const uint32_t ab = (leafCounter_++) & 1U;
      WaitFlag<HardEvent::M_MTE1>(abFree_[ab]);
      auto bTile = b2_[ab * kB2BankElems];
      LoadData(bTile, b1_[b1OffElems + leaf * 16384U], loadB2_);
      if constexpr (MAlign == 32U) {
        auto aTile = a2_[ab * kA2Bank32];
        const uint32_t aOff = leaf * kA2Bank32;
        LoadData(aTile[0],             a1_[aOff],        loadA);
        LoadData(aTile[kA2Bank32 / 2], a1_[aOff + 256U], loadA);
      }
      SetFlag<HardEvent::MTE1_M>(abReady_[ab]);
      if (leaf == 3U) {
        SetFlag<HardEvent::MTE1_MTE2>(bFree_[bank]);
        if (nextCnt > 0U) {
          WaitFlag<HardEvent::MTE1_MTE2>(bFree_[bank]);
          LoadWeightPanels(bank, nextIsBa, nextWeightPanel, nextCnt);
          SetFlag<HardEvent::MTE2_MTE1>(bReady_[bank]);
        }
      }
      WaitFlag<HardEvent::MTE1_M>(abReady_[ab]);
      if constexpr (MAlign == 16U) {
        Mmad(acc, a2_[leaf * 8192U], bTile, (leaf == 0U) ? mm32Init_ : mm32Accum_);
      } else {
        Mmad(acc, a2_[ab * kA2Bank32], bTile, (leaf == 0U) ? mm32Init_ : mm32Accum_);
      }
      if (leaf < 3U) {
        PipeBarrier<PIPE_M>();
      }
      SetFlag<HardEvent::M_MTE1>(abFree_[ab]);
    }
  }

  __aicore__ __attribute__((noinline)) bool RunContiguousRange(
      bool isBa, uint32_t wStartPanel, uint32_t totalCount,
      const GlobalTensor<bfloat16_t>& dstGm,
      uint32_t dstColStart, uint32_t dstStride,
      bool firstChunkPrefetched,
      bool hasTailPrefetch, bool tailIsBa, uint32_t tailWPanel) {
    bool tailPrefetched = false;
    uint32_t done = 0U;
    while (done < totalCount) {
      const uint32_t rem = totalCount - done;
      const uint32_t chunkP = (rem > kMaxFixPanels) ? kMaxFixPanels : rem;
      const uint32_t chunkWStart = wStartPanel + done;
      uint32_t slotOff[10], slotCnt[10];
      const uint32_t numSlots = CalcFastStartSlots(chunkP, slotOff, slotCnt);

      if (!(done == 0U && firstChunkPrefetched)) {
        const uint32_t pref = (numSlots < kWeightBanks) ? numSlots : kWeightBanks;
        for (uint32_t s = 0U; s < pref; ++s) {
          WaitFlag<HardEvent::MTE1_MTE2>(bFree_[s]);
          LoadWeightPanels(s, isBa, chunkWStart + slotOff[s], slotCnt[s]);
          SetFlag<HardEvent::MTE2_MTE1>(bReady_[s]);
        }
      }

      const uint32_t locBank = curLocBank_;
      curLocBank_ ^= 1U;
      const uint32_t locBase = locBank * kLocBankElems;

      WaitFlag<HardEvent::FIX_M>(locFree_[locBank]);
      for (uint32_t s = 0U; s < numSlots; ++s) {
        const uint32_t bank = s % kWeightBanks;
        uint32_t nextCnt = 0U;
        bool nextIsBa = isBa;
        uint32_t nextWp = 0U;
        if (s + kWeightBanks < numSlots) {
          const uint32_t ns = s + kWeightBanks;
          nextWp = chunkWStart + slotOff[ns];
          nextCnt = slotCnt[ns];
        } else if (hasTailPrefetch && !tailPrefetched && (done + chunkP == totalCount) &&
                   (bank == 0U) && (s + 1U < numSlots)) {
          nextIsBa = tailIsBa;
          nextWp = tailWPanel;
          nextCnt = 1U;
          tailPrefetched = true;
        }

        const uint32_t b1Off = bank * kBankElems;
        if (slotCnt[s] == 2U) {
          ComputeTwoPanelsFromB1(b1Off, locBase + slotOff[s] * kPanelLocElems, bank, nextCnt, nextIsBa, nextWp);
        } else {
          ComputePanelFromB1(b1Off, locBase + slotOff[s] * kPanelLocElems, bank, nextCnt, nextIsBa, nextWp);
        }
      }

      SetFlag<HardEvent::M_FIX>(locReady_[locBank]);
      WaitFlag<HardEvent::M_FIX>(locReady_[locBank]);
      FixpipeParamsV220 store = storeBase_;
      store.nSize = static_cast<uint16_t>(chunkP * 16U);
      store.dstStride = dstStride;
      Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(dstGm[dstColStart + done * 16U], cBuf_[locBase], store);
      SetFlag<HardEvent::FIX_M>(locFree_[locBank]);

      done += chunkP;
    }
    return tailPrefetched;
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

  Nd2NzParams copyB1_{};
  Nd2NzParams copyB2_{};
  LoadData2DParams loadB_{};
  LoadData2DParams loadB2_{};
  MmadParams mmInit_{};
  MmadParams mmAccum_{};
  MmadParams mm32Init_{};
  MmadParams mm32Accum_{};
  FixpipeParamsV220 storeBase_{};

  uint32_t B_ = 0;
  uint32_t convDim_ = 0;
  uint32_t valueDim_ = 0;
  uint32_t baStride_ = 0;
  uint32_t baRows_ = 0;
  uint32_t curLocBank_ = 0;
  uint32_t leafCounter_ = 0;
  bool a2Loaded_ = false;
};

template <uint32_t MAlign>
__aicore__ inline void RunInProjNdAic(
    GM_ADDR hiddenGmAddr,
    GM_ADDR qkvzWeightGmAddr,
    GM_ADDR baWeightGmAddr,
    GM_ADDR wsQkvGmAddr,
    GM_ADDR wsZGmAddr,
    GM_ADDR wsBaGmAddr,
    uint32_t B,
    uint32_t K,
    uint32_t NK,
    uint32_t NV,
    uint32_t waveMode,
    uint32_t splitHk,
    uint32_t convDim,
    uint32_t valueDim,
    uint32_t baStride,
    uint32_t aicCoreNum) {
  if (K == 2048U) {
    InProjNdFullLeafK2048Engine<MAlign> fastEng;
    fastEng.Run(hiddenGmAddr, qkvzWeightGmAddr, baWeightGmAddr, wsQkvGmAddr, wsZGmAddr, wsBaGmAddr,
                B, NK, NV, waveMode, splitHk, convDim, valueDim, baStride, aicCoreNum);
  } else {
    InProjNdAicEngine<MAlign> engine;
    engine.Run(hiddenGmAddr, qkvzWeightGmAddr, baWeightGmAddr, wsQkvGmAddr, wsZGmAddr, wsBaGmAddr,
               B, K, NK, NV, waveMode, splitHk, convDim, valueDim, baStride, aicCoreNum);
  }
}

// ============================================================================
// AIV HELPERS: Upfront Split Core Assignment & Head-Indexed MidHead
// ============================================================================
__aicore__ inline void ResolveUpfrontCoreSplit(
    int32_t coreIdx, int32_t coreNum, int32_t B, int32_t NK, int32_t splitHk,
    int32_t& b0, int32_t& hkA, int32_t& gA, int32_t& hkB, int32_t& gB) {
  hkA = 0; gA = 0; hkB = 0; gB = 0;
  const bool uniformPerBatch = (B > 0) && ((coreNum % B) == 0);
  if (uniformPerBatch && NK == 8 && splitHk == 2 && (coreNum / B) == 3) {
    // B=16 (48 cores = 3 cores/batch, splitHk=2 -> 4.2 MB Wave 1A wakes lc=0,1 at ~5.5 us!):
    b0 = coreIdx / 3;
    const int32_t lc = coreIdx % 3;
    if (lc == 0) {
      hkA = 0; gA = 1; hkB = 2; gB = 2;
    } else if (lc == 1) {
      hkA = 1; gA = 1; hkB = 4; gB = 2;
    } else {
      hkA = 0; gA = 0; hkB = 6; gB = 2;
    }
    return;
  }
  if (uniformPerBatch && NK == 8 && splitHk == 4 && (coreNum / B) == 3) {
    b0 = coreIdx / 3;
    const int32_t lc = coreIdx % 3;
    if (lc == 0) {
      hkA = 0; gA = 2; hkB = 4; gB = 1;
    } else if (lc == 1) {
      hkA = 2; gA = 2; hkB = 5; gB = 1;
    } else {
      hkA = 0; gA = 0; hkB = 6; gB = 2;
    }
    return;
  }
  if (uniformPerBatch && NK == 8 && splitHk == 4 && (coreNum / B) == 4) {
    // B=8, 12 (4 cores/batch): ALL cores wake on Wave 1A!
    //   lc: {lc} (Wave 1A) + {4 + lc} (Wave 1B)
    b0 = coreIdx / 4;
    const int32_t lc = coreIdx % 4;
    hkA = lc; gA = 1; hkB = 4 + lc; gB = 1;
    return;
  }

  const int32_t totalGroups = B * NK;
  const int32_t grpStart = (coreIdx * totalGroups) / coreNum;
  const int32_t G = ((coreIdx + 1) * totalGroups) / coreNum - grpStart;
  b0 = grpStart / NK;
  if (G <= 0) {
    return;
  }
  const int32_t hk0 = grpStart % NK;
  if (hk0 + G <= splitHk) {
    hkA = hk0; gA = G;
  } else if (hk0 >= splitHk) {
    hkB = hk0; gB = G;
  } else {
    hkA = hk0; gA = splitHk - hk0;
    hkB = splitHk; gB = hk0 + G - splitHk;
  }
}

// Batched 4-Tap Conv1d (3 barriers vs 8! Requires 16 KB accBuf & tilesPerGrp <= 4 -> rowElems <= 512)
__aicore__ inline void RunBatched4TapConv1d(
    __ubuf__ float* qkvFp32,
    __ubuf__ bfloat16_t* convWBf16,
    __ubuf__ bfloat16_t* convInBf16,
    __ubuf__ float* accBuf,
    int32_t tilesPerGrp,
    int32_t rowElems,
    uint8_t repConv) {
  if (tilesPerGrp <= 4) {
    const uint8_t rep4 = static_cast<uint8_t>(4 * repConv);
    const uint8_t rep2 = static_cast<uint8_t>(2 * repConv);
    __ubuf__ float* wAll  = accBuf;
    __ubuf__ float* inAll = accBuf + 2048;
    vconv_bf162f32(wAll,  convWBf16,  rep4, 1, 1, 8, 4);
    vconv_bf162f32(inAll, convInBf16, rep4, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmul(wAll, wAll, inAll, rep4, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(wAll, wAll, wAll + 2 * rowElems, rep2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(qkvFp32, wAll, wAll + rowElems, repConv, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  } else {
    __ubuf__ float* wTmp  = accBuf;
    __ubuf__ float* inTmp = accBuf + 1024;
    vconv_bf162f32(wTmp,  convWBf16,  repConv, 1, 1, 8, 4);
    vconv_bf162f32(inTmp, convInBf16, repConv, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmul(qkvFp32, wTmp, inTmp, repConv, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 1; k < 4; ++k) {
      vconv_bf162f32(wTmp,  convWBf16  + k * rowElems, repConv, 1, 1, 8, 4);
      vconv_bf162f32(inTmp, convInBf16 + k * rowElems, repConv, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      vmla(qkvFp32, wTmp, inTmp, repConv, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
    }
  }
}

// Lockstep 16-row Dual MatVec (Fla=true): predDst = H^T * k, roDecDst = H^T * q
// Saves 64 tree-add repeats + 6 pipe_barriers AND eliminates post-RankOneUpdate MatVec(q)!
__aicore__ inline void MatVec128DualFla(
    __ubuf__ float* predDst,
    __ubuf__ float* roDecDst,
    __ubuf__ float* hPtr,
    __ubuf__ float* brcKPtr,
    __ubuf__ float* brcQPtr,
    __ubuf__ float* accBuf) {
  __ubuf__ float* accK = accBuf;
  __ubuf__ float* accQ = accBuf + 2048;

  vmul(accK,      hPtr,      brcKPtr, 16, 1, 1, 0, 16, 16, 1);
  vmul(accK + 64, hPtr + 64, brcKPtr, 16, 1, 1, 0, 16, 16, 1);
  vmul(accQ,      hPtr,      brcQPtr, 16, 1, 1, 0, 16, 16, 1);
  vmul(accQ + 64, hPtr + 64, brcQPtr, 16, 1, 1, 0, 16, 16, 1);
  pipe_barrier(PIPE_V);

#pragma unroll
  for (int32_t c = 1; c < 8; ++c) {
    __ubuf__ float* hC = hPtr + c * 2048;
    __ubuf__ float* bK = brcKPtr + c * 128;
    __ubuf__ float* bQ = brcQPtr + c * 128;
    vmla(accK,      hC,      bK, 16, 1, 1, 0, 16, 16, 1);
    vmla(accK + 64, hC + 64, bK, 16, 1, 1, 0, 16, 16, 1);
    vmla(accQ,      hC,      bQ, 16, 1, 1, 0, 16, 16, 1);
    vmla(accQ + 64, hC + 64, bQ, 16, 1, 1, 0, 16, 16, 1);
    pipe_barrier(PIPE_V);
  }

  vadd(accK, accK, accK + 1024, 16, 1, 1, 1, 8, 8, 8);
  vadd(accQ, accQ, accQ + 1024, 16, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(accK, accK, accK +  512,  8, 1, 1, 1, 8, 8, 8);
  vadd(accQ, accQ, accQ +  512,  8, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(accK, accK, accK +  256,  4, 1, 1, 1, 8, 8, 8);
  vadd(accQ, accQ, accQ +  256,  4, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(predDst,  accK, accK + 128, 2, 1, 1, 1, 8, 8, 8);
  vadd(roDecDst, accQ, accQ + 128, 2, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
}

// Compute delta = (v - pred) * beta AND ro = roDec + (k^T q) * delta (pure PIPE_V, 0 scalar sync!)
__aicore__ inline void ComputeDeltaAndRoFla(
    __ubuf__ float* predBuf,
    __ubuf__ float* roDec,
    __ubuf__ float* deltaBuf,
    __ubuf__ float* vPtr,
    __ubuf__ float* kPtr,
    __ubuf__ float* qPtr,
    __ubuf__ float* brcBetaH,
    __ubuf__ bfloat16_t* roBf16Dst,
    __ubuf__ float* accBuf) {
  __ubuf__ float* kqTmp = accBuf + 768;
  __ubuf__ float* kqSum = accBuf + 1024;
  __ubuf__ float* kqBrc = accBuf + 1280;
  vsub(deltaBuf, vPtr, predBuf, 2, 1, 1, 1, 8, 8, 8);
  vmul(kqTmp, kPtr, qPtr, 2, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vmul(deltaBuf, deltaBuf, brcBetaH, 2, 1, 1, 0, 8, 8, 0);
  vadd(kqTmp, kqTmp, kqTmp + 64, 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vcadd(kqSum, kqTmp, 1, 1, 1, 8, 0);
  pipe_barrier(PIPE_V);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(kqBrc),
        reinterpret_cast<__ubuf__ uint32_t*>(kqSum), 1, 8, 1);
  pipe_barrier(PIPE_V);
  vmul(kqTmp, deltaBuf, kqBrc, 2, 1, 1, 0, 8, 8, 0);
  pipe_barrier(PIPE_V);
  vadd(roDec, roDec, kqTmp, 2, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vconv_f322bf16r(roBf16Dst, roDec, 2, 1, 1, 4, 8);
  pipe_barrier(PIPE_V);
}

// Fused Rank-1 + Decay + Cast (Fla=true, LowPrec FP16/BF16 ssm_state):
//   Computes dst16 = Cast<StateT>(k * delta^T + decay * hFp32) in 4 x 32-row chunks (16 KiB in accBuf),
//   replacing self-conflicting 64KB vmul(hFp32, hFp32, brcDecay) + 4-port vmla(hFp32, delta, brcK)
//   with zero-bank-conflict 3-port vmul + vaxpy and hiding wait_flag(PIPE_MTE3, PIPE_V, outEv) behind chunk 0!
template <typename StateT>
__aicore__ inline void FusedRankOneDecayCastLowPrec(
    __ubuf__ StateT* dst16,
    __ubuf__ float* hFp32,
    __ubuf__ float* deltaBuf,
    __ubuf__ float* brcKBuf,
    __ubuf__ float* accBuf,
    float decayVal,
    bool waitOutEv,
    event_t outEv) {
#pragma unroll
  for (int32_t c = 0; c < 4; ++c) {
    __ubuf__ float* hChunk  = hFp32   + c * 4096;
    __ubuf__ float* brcKC   = brcKBuf + c * 256;
    __ubuf__ StateT* dChunk = dst16   + c * 4096;
    vmul(accBuf,      deltaBuf,      brcKC, 32, 1, 1, 0, 16, 0, 1);
    vmul(accBuf + 64, deltaBuf + 64, brcKC, 32, 1, 1, 0, 16, 0, 1);
    pipe_barrier(PIPE_V);
    vaxpy(accBuf, hChunk, decayVal, 64, 1, 1, 8, 8);
    if (c == 0 && waitOutEv) {
      wait_flag(PIPE_MTE3, PIPE_V, outEv);
    }
    pipe_barrier(PIPE_V);
    if constexpr (mega_gdn_opt::IsSameType<StateT, bfloat16_t>::value) {
      vconv_f322bf16r(dChunk, accBuf, 64, 1, 1, 4, 8);
    } else {
      vconv_f322f16r(dChunk, accBuf, 64, 1, 1, 4, 8);
    }
    pipe_barrier(PIPE_V);
  }
}

template <bool Fla, int32_t CurBuf, bool WriteCs>
__aicore__ inline void ProcessMidHeadSplitNoConvOut(
    event_t curEv,
    event_t nextEv,
    int32_t globalH,
    int32_t localH,
    int32_t curG,
    int32_t curR,
    int32_t totalHeads,
    const int32_t* headHv,
    __ubuf__ float* hBuf0,
    __ubuf__ float* hBuf1,
    __ubuf__ float* allQ,
    __ubuf__ float* allK,
    __ubuf__ float* allV,
    __ubuf__ float* brcQBuf,
    __ubuf__ float* brcKBuf,
    __ubuf__ float* brcDecayUb,
    __ubuf__ float* brcBetaUb,
    __ubuf__ float* accBuf,
    __ubuf__ float* predBuf,
    __ubuf__ float* deltaBuf,
    __ubuf__ bfloat16_t* defReadoutBf16,
    __gm__ float* ssmBatchInBase,
    __gm__ float* ssmBatchOutBase,
    __gm__ bfloat16_t* convStateOutGm,
    __ubuf__ bfloat16_t* convInBf16,
    int32_t ws0,
    int32_t convStateStride,
    int32_t rowElems,
    int32_t qOff,
    int32_t kOff,
    int32_t vOff,
    int32_t ubKOff,
    int32_t ubVOff,
    uint16_t lenQ,
    uint16_t lenV,
    uint16_t gmStrQ,
    uint16_t gmStrV,
    uint16_t ubStrQ,
    uint16_t ubStrV,
    bool signalCsDoneToMte2,
    bool paceMte3,
    bool waitWave2BeforeStore = false) {
  __ubuf__ float* hPtr = (CurBuf == 0) ? hBuf0 : hBuf1;

  __ubuf__ float* qPtr = allQ + curG * kHeadDim;
  __ubuf__ float* kPtr = allK + curG * kHeadDim;
  __ubuf__ float* vPtr = allV + localH * kHeadDim;
  if constexpr (Fla) {
    if (curR == 0) {
      Broadcast128(brcQBuf, qPtr);
      Broadcast128(brcKBuf, kPtr);
      pipe_barrier(PIPE_V);
    }
  }

  __ubuf__ float* brcDecayH = brcDecayUb + localH * 8;
  __ubuf__ float* brcBetaH  = brcBetaUb  + localH * 8;
  __gm__ float* hOutDst = ssmBatchOutBase + static_cast<int64_t>(headHv[globalH]) * kSsmElems;

  wait_flag(PIPE_MTE2, PIPE_V, curEv);
  vmul(hPtr,        hPtr,        brcDecayH, 128, 1, 1, 0, 8, 8, 0);
  vmul(hPtr + 8192, hPtr + 8192, brcDecayH, 128, 1, 1, 0, 8, 8, 0);
  pipe_barrier(PIPE_V);

  if constexpr (Fla) {
    __ubuf__ float* roDec = accBuf + 512;
    MatVec128DualFla(predBuf, roDec, hPtr, brcKBuf, brcQBuf, accBuf);
    ComputeDeltaAndRoFla(predBuf, roDec, deltaBuf, vPtr, kPtr, qPtr, brcBetaH,
                         defReadoutBf16 + globalH * kHeadDim, accBuf);
  } else {
    MatVec128<false>(predBuf, hPtr, kPtr, brcKBuf, accBuf);
    vsub(deltaBuf, vPtr, predBuf, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(deltaBuf, deltaBuf, brcBetaH, 2, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
  }

  RankOneUpdate128<Fla>(hPtr, kPtr, deltaBuf, brcKBuf, brcQBuf);
  pipe_barrier(PIPE_V);

  set_flag(PIPE_V, PIPE_MTE3, curEv);
  wait_flag(PIPE_V, PIPE_MTE3, curEv);
  if (paceMte3) {
    wait_flag(PIPE_MTE2, PIPE_MTE3, nextEv);
  }
  if (waitWave2BeforeStore) {
    CrossCoreWaitFlag(kFlagWave2Ready);
  }
  copy_ubuf_to_gm(hOutDst, hPtr, 0, 1, 2048, 0, 0);
  if constexpr (WriteCs) {
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    __gm__ bfloat16_t* csoBase = convStateOutGm + static_cast<int64_t>(ws0) * convStateStride;
    __ubuf__ bfloat16_t* saveBase = convInBf16 + rowElems;
    copy_ubuf_to_gm(csoBase + qOff, saveBase + 0,      0, 3, lenQ, ubStrQ, gmStrQ);
    copy_ubuf_to_gm(csoBase + kOff, saveBase + ubKOff, 0, 3, lenQ, ubStrQ, gmStrQ);
    copy_ubuf_to_gm(csoBase + vOff, saveBase + ubVOff, 0, 3, lenV, ubStrV, gmStrV);
    if (signalCsDoneToMte2) {
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    }
  }
  set_flag(PIPE_MTE3, PIPE_MTE2, curEv);

  if constexpr (!Fla) {
    MatVec128<false>(predBuf, hPtr, qPtr, brcQBuf, accBuf);
    vconv_f322bf16r(defReadoutBf16 + globalH * kHeadDim, predBuf, 2, 1, 1, 4, 8);
  }
  set_flag(PIPE_V, PIPE_MTE2, curEv);

  if (globalH + 2 < totalHeads) {
    wait_flag(PIPE_MTE3, PIPE_MTE2, curEv);
    wait_flag(PIPE_V,    PIPE_MTE2, curEv);
    copy_gm_to_ubuf(hPtr, ssmBatchInBase + static_cast<int64_t>(headHv[globalH + 2]) * kSsmElems,
                    0, 1, 2048, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V,    curEv);
    if (paceMte3) {
      set_flag(PIPE_MTE2, PIPE_MTE3, curEv);
    }
  }
}

// Local copy of ProcessLastHeadSplit using EVENT_ID5 (avoids SDK-reserved EVENT_ID6 on V220).
template <bool Fla>
__aicore__ inline void ProcessLastHeadSplitInproj(
    event_t curEv,
    int32_t h,
    int32_t g,
    int32_t r,
    __ubuf__ float* hPtr,
    __ubuf__ float* allQ,
    __ubuf__ float* allK,
    __ubuf__ float* allV,
    __ubuf__ float* brcQBuf,
    __ubuf__ float* brcKBuf,
    __ubuf__ float* brcDecayUb,
    __ubuf__ float* brcBetaUb,
    __ubuf__ float* accBuf,
    __ubuf__ float* predBuf,
    __ubuf__ float* deltaBuf,
    __ubuf__ bfloat16_t* defReadoutBf16,
    __gm__ float* hOutDst) {
  __ubuf__ float* qPtr = allQ + g * kHeadDim;
  __ubuf__ float* kPtr = allK + g * kHeadDim;
  __ubuf__ float* vPtr = allV + h * kHeadDim;
  if (r == 0) {
    Broadcast128(brcQBuf, qPtr);
    Broadcast128(brcKBuf, kPtr);
    pipe_barrier(PIPE_V);
  }
  __ubuf__ float* brcDecayH = brcDecayUb + h * 8;
  __ubuf__ float* brcBetaH  = brcBetaUb  + h * 8;

  wait_flag(PIPE_MTE2, PIPE_V, curEv);
  vmul(hPtr,        hPtr,        brcDecayH, 128, 1, 1, 0, 8, 8, 0);
  vmul(hPtr + 8192, hPtr + 8192, brcDecayH, 128, 1, 1, 0, 8, 8, 0);
  pipe_barrier(PIPE_V);

  __ubuf__ float* hTopPtr = hPtr;
  __ubuf__ float* hBotPtr = hPtr + kHalfElems;
  if constexpr (Fla) {
    // Dual-MatVec eliminates trailing MatVec(q) and launches split-half MTE3 stores earlier!
    __ubuf__ float* roDec = accBuf + 512;
    MatVec128DualFla(predBuf, roDec, hPtr, brcKBuf, brcQBuf, accBuf);
    ComputeDeltaAndRoFla(predBuf, roDec, deltaBuf, vPtr, kPtr, qPtr, brcBetaH,
                         defReadoutBf16 + h * kHeadDim, accBuf);

    RankOneUpdate64Fla(hTopPtr, deltaBuf, brcKBuf);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, curEv);
    wait_flag(PIPE_V, PIPE_MTE3, curEv);
    copy_ubuf_to_gm(hOutDst, hTopPtr, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, curEv);
    set_flag(PIPE_V, PIPE_MTE2, curEv);

    RankOneUpdate64Fla(hBotPtr, deltaBuf, brcKBuf + 512);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    copy_ubuf_to_gm(hOutDst + kHalfElems, hBotPtr, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
  } else {
    MatVec128<false>(predBuf, hPtr, kPtr, brcKBuf, accBuf);
    vsub(deltaBuf, vPtr, predBuf, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(deltaBuf, deltaBuf, brcBetaH, 2, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);

    RankOneUpdate64NonFla(hTopPtr, kPtr, deltaBuf, brcQBuf);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, curEv);
    wait_flag(PIPE_V, PIPE_MTE3, curEv);
    copy_ubuf_to_gm(hOutDst, hTopPtr, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, curEv);
    MatVec64NonFla(predBuf, hTopPtr, qPtr, accBuf);
    set_flag(PIPE_V, PIPE_MTE2, curEv);

    RankOneUpdate64NonFla(hBotPtr, kPtr, deltaBuf + 64, brcQBuf);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    copy_ubuf_to_gm(hOutDst + kHalfElems, hBotPtr, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
    MatVec64NonFla(predBuf + 64, hBotPtr, qPtr, accBuf);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
    vconv_f322bf16r(defReadoutBf16 + h * kHeadDim, predBuf, 2, 1, 1, 4, 8);
  }
}

// ============================================================================
// AIV ENGINE 1 (FP32 ssm_state, Upfront Pure with 3-Wave Early-Wake):
//   - Heavy cores (B=8, 12, 16) wake on Wave 1A (~10 us instead of ~26 us!)
//     and seamlessly prefetch Wave-1B H matrices during Wave-1A SSM!
//   - Wave-1B-only cores (3b+2 at B=16) defer H prefetch until after Wave 1A
//     so AIC Wave 1A runs at uncontended peak HBM bandwidth!
// ============================================================================
template <bool Fla>
__aicore__ inline void RunFusedUpfrontPureFp32(
    __gm__ bfloat16_t* wsQkvGm,
    __gm__ bfloat16_t* wsZGm,
    __gm__ bfloat16_t* wsBaGm,
    __gm__ bfloat16_t* convWGm,
    __gm__ bfloat16_t* convStateGm,
    __gm__ float* aLogGm,
    __gm__ float* dtBiasGm,
    __gm__ float* ssmStateGm,
    __gm__ int32_t* readIdxGm,
    __gm__ int32_t* writeIdxGm,
    __gm__ bfloat16_t* normWGm,
    __gm__ bfloat16_t* convStateOutGm,
    __gm__ float* ssmStateOutGm,
    __gm__ bfloat16_t* outGm,
    int32_t B,
    int32_t NK,
    int32_t NV,
    int32_t waveMode,
    int32_t splitHk,
    int32_t baStride,
    int32_t aivActiveCores,
    int32_t numCacheSlots) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int32_t coreIdx = static_cast<int32_t>(AscendC::GetBlockIdx());
  if (coreIdx >= aivActiveCores) {
    CrossCoreWaitFlag(kFlagWave1AReady);
    if (waveMode == 3) CrossCoreWaitFlag(kFlagWave1BReady);
    if (waveMode != 1) CrossCoreWaitFlag(kFlagWave2Ready);
    return;
  }

  int32_t b0 = 0, hkA = 0, gA = 0, hkB = 0, gB = 0;
  ResolveUpfrontCoreSplit(coreIdx, aivActiveCores, B, NK, splitHk, b0, hkA, gA, hkB, gB);
  const int32_t G = gA + gB;
  if (G <= 0) {
    CrossCoreWaitFlag(kFlagWave1AReady);
    if (waveMode == 3) CrossCoreWaitFlag(kFlagWave1BReady);
    if (waveMode != 1) CrossCoreWaitFlag(kFlagWave2Ready);
    return;
  }

  const int32_t ratio = NV / NK;
  const int32_t tilesPerGrp = 2 + ratio;
  const int32_t headsA = gA * ratio;
  const int32_t headsB = gB * ratio;
  const int32_t totalHeads = headsA + headsB;
  const int32_t hvA = hkA * ratio;
  const int32_t hvB = hkB * ratio;
  const int32_t convTilesTotal = 2 * NK + NV;
  const int32_t convDim = convTilesTotal * kHeadDim;
  const int32_t convStateStride = 3 * convDim;
  const int32_t ssmStateStride = NV * kSsmElems;
  const int32_t vWidth = NV * kHeadDim;

  int32_t headHv[8];
  for (int32_t i = 0; i < headsA; ++i) headHv[i] = hvA + i;
  for (int32_t i = 0; i < headsB; ++i) headHv[headsA + i] = hvB + i;

  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
  pipe.InitBuffer(ubBuf, 196096);
  __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubBuf.Get<uint8_t>().GetPhyAddr());

  __ubuf__ float* hBuf0          = reinterpret_cast<__ubuf__ float*>(ub + 0);
  __ubuf__ float* hBuf1          = reinterpret_cast<__ubuf__ float*>(ub + 65536);
  __ubuf__ float* accBuf         = reinterpret_cast<__ubuf__ float*>(ub + 131328);
  __ubuf__ float* brcKBuf        = reinterpret_cast<__ubuf__ float*>(ub + 147968);
  __ubuf__ float* brcQBuf        = reinterpret_cast<__ubuf__ float*>(ub + 152064);
  __ubuf__ float* brcDecayUb     = reinterpret_cast<__ubuf__ float*>(ub + 156160);
  __ubuf__ float* brcBetaUb      = reinterpret_cast<__ubuf__ float*>(ub + 156416);
  __ubuf__ float* predBuf        = reinterpret_cast<__ubuf__ float*>(ub + 156672);
  __ubuf__ float* deltaBuf       = reinterpret_cast<__ubuf__ float*>(ub + 157440);
  __ubuf__ float* allQkvFp32     = reinterpret_cast<__ubuf__ float*>(ub + 157952);
  __ubuf__ float* normWFp32      = reinterpret_cast<__ubuf__ float*>(ub + 164096);
  __ubuf__ bfloat16_t* normWBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 164608);

  __ubuf__ bfloat16_t* defReadoutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 164864);
  __ubuf__ bfloat16_t* defZBf16       = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 166912);
  __ubuf__ bfloat16_t* defOutBf16     = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 168960);

  __ubuf__ int32_t* readIdxUb    = reinterpret_cast<__ubuf__ int32_t*>(ub + 171008);
  __ubuf__ int32_t* writeIdxUb   = reinterpret_cast<__ubuf__ int32_t*>(ub + 171072);
  __ubuf__ bfloat16_t* aGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 171136);  // 128 B (64 bf16, full vconv read width)
  __ubuf__ bfloat16_t* bGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 171264);  // 128 B (64 bf16, full vconv read width)
  __ubuf__ float* aGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 171520);
  __ubuf__ float* bGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 171776);
  __ubuf__ float* aLogGrpFp32    = reinterpret_cast<__ubuf__ float*>(ub + 172032);  // 256 B (0..7 A, 8..15 B)
  __ubuf__ float* dtGrpFp32      = reinterpret_cast<__ubuf__ float*>(ub + 172288);  // 256 B (0..7 A, 8..15 B)
  __ubuf__ float* decayUb        = reinterpret_cast<__ubuf__ float*>(ub + 172544);
  __ubuf__ float* betaUb         = reinterpret_cast<__ubuf__ float*>(ub + 172800);
  __ubuf__ float* gateTmp0       = reinterpret_cast<__ubuf__ float*>(ub + 173056);
  __ubuf__ float* gateTmp1       = reinterpret_cast<__ubuf__ float*>(ub + 173312);
  __ubuf__ float* ones64         = reinterpret_cast<__ubuf__ float*>(ub + 173568);
  __ubuf__ float* twenty64       = reinterpret_cast<__ubuf__ float*>(ub + 173824);
  __ubuf__ float* sumZeroBuf     = reinterpret_cast<__ubuf__ float*>(ub + 174080);
  __ubuf__ float* brcNormBuf     = reinterpret_cast<__ubuf__ float*>(ub + 174336);

  __ubuf__ bfloat16_t* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(accBuf);
  __ubuf__ bfloat16_t* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 174592);
  __ubuf__ bfloat16_t* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 186880);
  __ubuf__ float* convWTmp         = reinterpret_cast<__ubuf__ float*>(ub + 193024);
  __ubuf__ float* convInTmp        = brcKBuf;
  __ubuf__ float* convSiluTmp      = brcQBuf;

  // ======== PHASE 0 (Overlapped with AIC Wave 1A!) ========
  copy_gm_to_ubuf_align_b32(readIdxUb,  readIdxGm  + b0, 0, 1, 4, 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(writeIdxUb, writeIdxGm + b0, 0, 1, 4, 0, 0, 0, 0);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

  copy_gm_to_ubuf(normWBf16, normWGm, 0, 1, 8, 0, 0);
  const bool hasA = (gA > 0);
  const bool hasB = (gB > 0);
  if (hasA) {
    copy_gm_to_ubuf_align_b32(aLogGrpFp32, aLogGm + hvA,   0, 1, static_cast<uint32_t>(headsA * 4), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(dtGrpFp32,   dtBiasGm + hvA, 0, 1, static_cast<uint32_t>(headsA * 4), 0, 0, 0, 0);
  }
  if (hasB) {
    const int32_t bOff = hasA ? 8 : 0;  // 32B aligned!
    copy_gm_to_ubuf_align_b32(aLogGrpFp32 + bOff, aLogGm + hvB,   0, 1, static_cast<uint32_t>(headsB * 4), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(dtGrpFp32   + bOff, dtBiasGm + hvB, 0, 1, static_cast<uint32_t>(headsB * 4), 0, 0, 0, 0);
  }
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

  const int32_t p0G = hasA ? gA : gB;
  const int32_t p0Hk = hasA ? hkA : hkB;
  const int32_t p0Hv = hasA ? hvA : hvB;
  const int32_t p0Heads = p0G * ratio;
  const int32_t p0Tiles = p0G * tilesPerGrp;
  const int32_t p0RowElems = p0Tiles * kHeadDim;
  const int32_t p0QOff = p0Hk * kHeadDim;
  const int32_t p0KOff = (NK + p0Hk) * kHeadDim;
  const int32_t p0VOff = (2 * NK + p0Hv) * kHeadDim;
  const uint16_t p0LenQ = static_cast<uint16_t>(p0G * 8);
  const uint16_t p0LenV = static_cast<uint16_t>(p0Heads * 8);
  const uint16_t p0GmStrQ = static_cast<uint16_t>((convTilesTotal - p0G) * 8);
  const uint16_t p0GmStrV = static_cast<uint16_t>((convTilesTotal - p0Heads) * 8);
  const uint16_t p0UbStrQ = static_cast<uint16_t>((p0Tiles - p0G) * 8);
  const uint16_t p0UbStrV = static_cast<uint16_t>((2 * p0G) * 8);
  const int32_t p0UbKOff  = p0G * kHeadDim;
  const int32_t p0UbVOff  = 2 * p0G * kHeadDim;

  copy_gm_to_ubuf(convWBf16 + 0,        convWGm + p0QOff, 0, 4, p0LenQ, p0GmStrQ, p0UbStrQ);
  copy_gm_to_ubuf(convWBf16 + p0UbKOff, convWGm + p0KOff, 0, 4, p0LenQ, p0GmStrQ, p0UbStrQ);
  copy_gm_to_ubuf(convWBf16 + p0UbVOff, convWGm + p0VOff, 0, 4, p0LenV, p0GmStrV, p0UbStrV);

  vector_dup(ones64,     1.0f,  1, 1, 1, 8, 8);
  vector_dup(twenty64,   20.0f, 1, 1, 1, 8, 8);
  vector_dup(sumZeroBuf, 0.0f,  1, 1, 1, 8, 8);
  vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(aGrpBf16), static_cast<uint16_t>(0), 1, 1, 1, 8, 8);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);

  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
  const int32_t rs0 = readIdxUb[0];
  const int32_t ws0 = writeIdxUb[0];

  if (rs0 < 0 || ws0 < 0 || rs0 >= numCacheSlots || ws0 >= numCacheSlots) {
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
    vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(defOutBf16),
               static_cast<uint16_t>(0), static_cast<uint8_t>(totalHeads), 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    __gm__ bfloat16_t* outRowBase = outGm + static_cast<int64_t>(b0) * vWidth;
    if (hasA) {
      copy_ubuf_to_gm(outRowBase + static_cast<int64_t>(hvA) * kHeadDim, defOutBf16,
                      0, 1, static_cast<uint16_t>(headsA * 8), 0, 0);
    }
    if (hasB) {
      copy_ubuf_to_gm(outRowBase + static_cast<int64_t>(hvB) * kHeadDim, defOutBf16 + headsA * kHeadDim,
                      0, 1, static_cast<uint16_t>(headsB * 8), 0, 0);
    }
    CrossCoreWaitFlag(kFlagWave1AReady);
    if (waveMode == 3) CrossCoreWaitFlag(kFlagWave1BReady);
    if (waveMode != 1) CrossCoreWaitFlag(kFlagWave2Ready);
    pipe_barrier(PIPE_ALL);
    return;
  }

  __gm__ bfloat16_t* csBase = convStateGm + static_cast<int64_t>(rs0) * convStateStride;
  copy_gm_to_ubuf(convInBf16 + 0,        csBase + p0QOff, 0, 3, p0LenQ, p0GmStrQ, p0UbStrQ);
  copy_gm_to_ubuf(convInBf16 + p0UbKOff, csBase + p0KOff, 0, 3, p0LenQ, p0GmStrQ, p0UbStrQ);
  copy_gm_to_ubuf(convInBf16 + p0UbVOff, csBase + p0VOff, 0, 3, p0LenV, p0GmStrV, p0UbStrV);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

  const bool noL2 = (waveMode == 1 || waveMode == 5 || ((waveMode == 2 || waveMode == 3) && ShouldBypassL2Decode<float>(B, NV)));
  __gm__ float* ssmInPtr  = noL2 ? TagNoL2(ssmStateGm)    : ssmStateGm;
  __gm__ float* ssmOutPtr = noL2 ? TagNoL2(ssmStateOutGm) : ssmStateOutGm;
  __gm__ float* ssmBatchInBase  = ssmInPtr  + static_cast<int64_t>(rs0) * ssmStateStride;
  __gm__ float* ssmBatchOutBase = ssmOutPtr + static_cast<int64_t>(ws0) * ssmStateStride;

  // Phase-0 Pure-Read H[0] + H[1] UB prefetch overlaps AIC Wave 1 with ZERO H_out write turnaround!
  const bool paceMte3 = false;
  if (hasA) {
    copy_gm_to_ubuf(hBuf0, ssmBatchInBase + static_cast<int64_t>(headHv[0]) * kSsmElems, 0, 1, 2048, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (totalHeads >= 2) {
      copy_gm_to_ubuf(hBuf1, ssmBatchInBase + static_cast<int64_t>(headHv[1]) * kSsmElems, 0, 1, 2048, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
  }

  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
  vconv_bf162f32(normWFp32, normWBf16, 2, 1, 1, 8, 4);

  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  for (int32_t tOff = 0; tOff < p0Tiles; tOff += 6) {
    const int32_t cnt = (p0Tiles - tOff) < 6 ? (p0Tiles - tOff) : 6;
    const uint8_t rep = static_cast<uint8_t>(2 * cnt);
    const int32_t eOff = tOff * kHeadDim;
    vconv_bf162f32(convWTmp,  convWBf16  + eOff, rep, 1, 1, 8, 4);
    vconv_bf162f32(convInTmp, convInBf16 + eOff, rep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmul(allQkvFp32 + eOff, convWTmp, convInTmp, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 1; k < 3; ++k) {
      vconv_bf162f32(convWTmp,  convWBf16  + k * p0RowElems + eOff, rep, 1, 1, 8, 4);
      vconv_bf162f32(convInTmp, convInBf16 + k * p0RowElems + eOff, rep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      vmla(allQkvFp32 + eOff, convWTmp, convInTmp, rep, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
    }
  }

  // ======== PHASE 1: WAIT AIC WAVE 1A ========
  CrossCoreWaitFlag(kFlagWave1AReady);
  if (!hasA) {
    // Wave-1B-only core (e.g., 3b+2 at B=16): prefetch H[0] + H[1] NOW during Wave 1B!
    copy_gm_to_ubuf(hBuf0, ssmBatchInBase + static_cast<int64_t>(headHv[0]) * kSsmElems, 0, 1, 2048, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (totalHeads >= 2) {
      copy_gm_to_ubuf(hBuf1, ssmBatchInBase + static_cast<int64_t>(headHv[1]) * kSsmElems, 0, 1, 2048, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V,    EVENT_ID1);
      if (paceMte3) {
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
      }
    }
    CrossCoreWaitFlag(kFlagWave1BReady);
  }

  __gm__ bfloat16_t* baRow = wsBaGm + static_cast<int64_t>(b0) * baStride;
  __gm__ bfloat16_t* qkvBase = wsQkvGm + static_cast<int64_t>(b0) * convDim;

  // Complete Tap-3 Conv1d + Gates + NormQK for the first part (p0: A if hasA else B)
  copy_gm_to_ubuf_align_b16(bGrpBf16, baRow + p0Hv,      0, 1, static_cast<uint32_t>(p0Heads * 2), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b16(aGrpBf16, baRow + NV + p0Hv, 0, 1, static_cast<uint32_t>(p0Heads * 2), 0, 0, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

  __ubuf__ bfloat16_t* row3 = convInBf16 + 3 * p0RowElems;
  copy_gm_to_ubuf(row3 + 0,        qkvBase + p0QOff, 0, 1, p0LenQ, 0, 0);
  copy_gm_to_ubuf(row3 + p0UbKOff, qkvBase + p0KOff, 0, 1, p0LenQ, 0, 0);
  copy_gm_to_ubuf(row3 + p0UbVOff, qkvBase + p0VOff, 0, 1, p0LenV, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V,    EVENT_ID2);
  set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);

  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  vconv_bf162f32(aGrpFp32, aGrpBf16, 1, 1, 1, 8, 4);
  vconv_bf162f32(bGrpFp32, bGrpBf16, 1, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);
  ComputeGates64(decayUb, betaUb, aGrpFp32, bGrpFp32, aLogGrpFp32, dtGrpFp32,
                 gateTmp0, gateTmp1, ones64, twenty64);
  pipe_barrier(PIPE_V);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcDecayUb),
        reinterpret_cast<__ubuf__ uint32_t*>(decayUb), 1, 8, 1);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcBetaUb),
        reinterpret_cast<__ubuf__ uint32_t*>(betaUb),  1, 8, 1);

  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  for (int32_t tOff = 0; tOff < p0Tiles; tOff += 6) {
    const int32_t cnt = (p0Tiles - tOff) < 6 ? (p0Tiles - tOff) : 6;
    const uint8_t rep = static_cast<uint8_t>(2 * cnt);
    const int32_t eOff = tOff * kHeadDim;
    vconv_bf162f32(convWTmp,  convWBf16  + 3 * p0RowElems + eOff, rep, 1, 1, 8, 4);
    vconv_bf162f32(convInTmp, convInBf16 + 3 * p0RowElems + eOff, rep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmla(allQkvFp32 + eOff, convWTmp, convInTmp, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(convSiluTmp, allQkvFp32 + eOff, -1.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vexp(convSiluTmp, convSiluTmp, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(convSiluTmp, convSiluTmp, 1.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(allQkvFp32 + eOff, allQkvFp32 + eOff, convSiluTmp, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322bf16r(convOutBf16 + eOff, allQkvFp32 + eOff, rep, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vconv_bf162f32(allQkvFp32 + eOff, convOutBf16 + eOff, rep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
  }

  NormalizeQkBatch(p0G, allQkvFp32, accBuf, sumZeroBuf, brcNormBuf);

  __ubuf__ float* allQ = allQkvFp32;
  __ubuf__ float* allK = allQkvFp32 + p0G * kHeadDim;
  __ubuf__ float* allV = allQkvFp32 + 2 * p0G * kHeadDim;

  bool wave2Done = (waveMode == 1);
  if (waveMode == 5 && (!Fla || totalHeads < 4 || (hasA && hasB))) {
    CrossCoreWaitFlag(kFlagWave2Ready);
    wave2Done = true;
  }

  // Single-head fast-path (only possible when totalHeads == 1, so only one part exists)
  if (totalHeads == 1) {
    if constexpr (Fla) {
      Broadcast128(brcQBuf, allQ);
      Broadcast128(brcKBuf, allK);
      pipe_barrier(PIPE_V);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vmul(hBuf0,        hBuf0,        brcDecayUb, 128, 1, 1, 0, 8, 8, 0);
    vmul(hBuf0 + 8192, hBuf0 + 8192, brcDecayUb, 128, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
    MatVec128<Fla>(predBuf, hBuf0, allK, brcKBuf, accBuf);
    vsub(deltaBuf, allV, predBuf, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(deltaBuf, deltaBuf, brcBetaUb, 2, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
    RankOneUpdate128<Fla>(hBuf0, allK, deltaBuf, brcKBuf, brcQBuf);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(ssmBatchOutBase + static_cast<int64_t>(headHv[0]) * kSsmElems, hBuf0, 0, 1, 2048, 0, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    __gm__ bfloat16_t* csoBase = convStateOutGm + static_cast<int64_t>(ws0) * convStateStride;
    __ubuf__ bfloat16_t* saveBase = convInBf16 + p0RowElems;
    copy_ubuf_to_gm(csoBase + p0QOff, saveBase + 0,        0, 3, p0LenQ, p0UbStrQ, p0GmStrQ);
    copy_ubuf_to_gm(csoBase + p0KOff, saveBase + p0UbKOff, 0, 3, p0LenQ, p0UbStrQ, p0GmStrQ);
    copy_ubuf_to_gm(csoBase + p0VOff, saveBase + p0UbVOff, 0, 3, p0LenV, p0UbStrV, p0GmStrV);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);

    MatVec128<Fla>(predBuf, hBuf0, allQ, brcQBuf, accBuf);
    vconv_f322bf16r(defReadoutBf16, predBuf, 2, 1, 1, 4, 8);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

    if (waveMode == 3 && hasA) {
      CrossCoreWaitFlag(kFlagWave1BReady);
    }
    if (!wave2Done) {
      CrossCoreWaitFlag(kFlagWave2Ready);
      wave2Done = true;
    }
    copy_gm_to_ubuf(defZBf16,
                    wsZGm + static_cast<int64_t>(b0) * vWidth + static_cast<int64_t>(p0Hv) * kHeadDim,
                    0, 1, 8, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    BatchedRmsNormSilu(1, defOutBf16, defReadoutBf16, defZBf16,
                       normWFp32, accBuf, sumZeroBuf, brcNormBuf);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    copy_ubuf_to_gm(outGm + static_cast<int64_t>(b0) * vWidth + static_cast<int64_t>(p0Hv) * kHeadDim,
                    defOutBf16, 0, 1, 8, 0, 0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID0);
    pipe_barrier(PIPE_ALL);
    return;
  }

  // ======== PHASE 2: DELTA-RULE SSM LOOP (Part 0, plus Part B if two-part core!) ========
  const int32_t lastMid = totalHeads - 1;
  const int32_t p0MidEnd = (hasA && hasB) ? p0Heads : lastMid;
  int32_t curG = 0;
  int32_t curR = 0;
  int32_t hStart = 0;
  const bool needSignalCs = (hasA && hasB);

  // WaveMode 5 (Zero-Contention 2-Wave FP32): Compute H[0] + H[1] FULL SSM purely on PIPE_V
  // during AIC Wave 2 Z (ZERO HBM reads/writes -> ~6 us hidden!), then wait Wave 2 before flushing MTE3!
  if constexpr (Fla) {
    if (waveMode == 5 && !wave2Done && totalHeads >= 4 && !(hasA && hasB)) {
      __ubuf__ float* roDec = accBuf + 512;
      // Head 0 (hBuf0)
      Broadcast128(brcQBuf, allQ);
      Broadcast128(brcKBuf, allK);
      pipe_barrier(PIPE_V);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      vmul(hBuf0,        hBuf0,        brcDecayUb + 0, 128, 1, 1, 0, 8, 8, 0);
      vmul(hBuf0 + 8192, hBuf0 + 8192, brcDecayUb + 0, 128, 1, 1, 0, 8, 8, 0);
      pipe_barrier(PIPE_V);
      MatVec128DualFla(predBuf, roDec, hBuf0, brcKBuf, brcQBuf, accBuf);
      ComputeDeltaAndRoFla(predBuf, roDec, deltaBuf, allV + 0 * kHeadDim, allK, allQ, brcBetaUb + 0,
                           defReadoutBf16 + 0 * kHeadDim, accBuf);
      RankOneUpdate128<true>(hBuf0, allK, deltaBuf, brcKBuf, brcQBuf);
      pipe_barrier(PIPE_V);

      // Head 1 (hBuf1; ratio==2 -> same group curG=0, curR=1 -> brcQ/brcK already ready!)
      if (++curR == ratio) {
        curR = 0;
        ++curG;
        Broadcast128(brcQBuf, allQ + curG * kHeadDim);
        Broadcast128(brcKBuf, allK + curG * kHeadDim);
        pipe_barrier(PIPE_V);
      }
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
      vmul(hBuf1,        hBuf1,        brcDecayUb + 8, 128, 1, 1, 0, 8, 8, 0);
      vmul(hBuf1 + 8192, hBuf1 + 8192, brcDecayUb + 8, 128, 1, 1, 0, 8, 8, 0);
      pipe_barrier(PIPE_V);
      MatVec128DualFla(predBuf, roDec, hBuf1, brcKBuf, brcQBuf, accBuf);
      ComputeDeltaAndRoFla(predBuf, roDec, deltaBuf, allV + 1 * kHeadDim,
                           allK + curG * kHeadDim, allQ + curG * kHeadDim, brcBetaUb + 8,
                           defReadoutBf16 + 1 * kHeadDim, accBuf);
      RankOneUpdate128<true>(hBuf1, allK + curG * kHeadDim, deltaBuf, brcKBuf, brcQBuf);
      pipe_barrier(PIPE_V);
      if (++curR == ratio) { curR = 0; ++curG; }

      // AIC Wave 2 Z finishes here -> flush H_out[0], H_out[1], convStateOut & load H[2], H[3]!
      CrossCoreWaitFlag(kFlagWave2Ready);
      wave2Done = true;

      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      copy_ubuf_to_gm(ssmBatchOutBase + static_cast<int64_t>(headHv[0]) * kSsmElems, hBuf0, 0, 1, 2048, 0, 0);
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);

      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
      copy_ubuf_to_gm(ssmBatchOutBase + static_cast<int64_t>(headHv[1]) * kSsmElems, hBuf1, 0, 1, 2048, 0, 0);
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
      {
        __gm__ bfloat16_t* csoBase = convStateOutGm + static_cast<int64_t>(ws0) * convStateStride;
        __ubuf__ bfloat16_t* saveBase = convInBf16 + p0RowElems;
        copy_ubuf_to_gm(csoBase + p0QOff, saveBase + 0,        0, 3, p0LenQ, p0UbStrQ, p0GmStrQ);
        copy_ubuf_to_gm(csoBase + p0KOff, saveBase + p0UbKOff, 0, 3, p0LenQ, p0UbStrQ, p0GmStrQ);
        copy_ubuf_to_gm(csoBase + p0VOff, saveBase + p0UbVOff, 0, 3, p0LenV, p0UbStrV, p0GmStrV);
      }

      if (totalHeads > 2) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        copy_gm_to_ubuf(hBuf0, ssmBatchInBase + static_cast<int64_t>(headHv[2]) * kSsmElems, 0, 1, 2048, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      }
      if (totalHeads > 3) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        copy_gm_to_ubuf(hBuf1, ssmBatchInBase + static_cast<int64_t>(headHv[3]) * kSsmElems, 0, 1, 2048, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
      }
      hStart = 2;
    }
  }

  bool wave1BWaited = !(waveMode == 3 && hasA && !hasB);
  bool zPreloaded = false;
  for (int32_t h = hStart; h < p0MidEnd; ++h) {
    if (h == lastMid - 1 && wave2Done && !(hasA && hasB) && !zPreloaded) {
      __gm__ bfloat16_t* zRowBase = wsZGm + static_cast<int64_t>(b0) * vWidth;
      if (hasA) {
        copy_gm_to_ubuf(defZBf16, zRowBase + static_cast<int64_t>(hvA) * kHeadDim,
                        0, 1, static_cast<uint16_t>(headsA * 8), 0, 0);
      }
      if (hasB) {
        copy_gm_to_ubuf(defZBf16 + headsA * kHeadDim, zRowBase + static_cast<int64_t>(hvB) * kHeadDim,
                        0, 1, static_cast<uint16_t>(headsB * 8), 0, 0);
      }
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
      zPreloaded = true;
    }
    if (h == 0) {
      ProcessMidHeadSplitNoConvOut<Fla, 0, true>(
          EVENT_ID0, EVENT_ID1, 0, 0, 0, 0, totalHeads, headHv,
          hBuf0, hBuf1, allQ, allK, allV, brcQBuf, brcKBuf,
          brcDecayUb, brcBetaUb, accBuf, predBuf, deltaBuf, defReadoutBf16,
          ssmBatchInBase, ssmBatchOutBase, convStateOutGm, convInBf16,
          ws0, convStateStride, p0RowElems, p0QOff, p0KOff, p0VOff, p0UbKOff, p0UbVOff,
          p0LenQ, p0LenV, p0GmStrQ, p0GmStrV, p0UbStrQ, p0UbStrV, needSignalCs, paceMte3,
          false);
    } else if (h & 1) {
      ProcessMidHeadSplitNoConvOut<Fla, 1, false>(
          EVENT_ID1, EVENT_ID0, h, h, curG, curR, totalHeads, headHv,
          hBuf0, hBuf1, allQ, allK, allV, brcQBuf, brcKBuf,
          brcDecayUb, brcBetaUb, accBuf, predBuf, deltaBuf, defReadoutBf16,
          ssmBatchInBase, ssmBatchOutBase, convStateOutGm, convInBf16,
          ws0, convStateStride, p0RowElems, p0QOff, p0KOff, p0VOff, p0UbKOff, p0UbVOff,
          p0LenQ, p0LenV, p0GmStrQ, p0GmStrV, p0UbStrQ, p0UbStrV, false, paceMte3);
    } else {
      ProcessMidHeadSplitNoConvOut<Fla, 0, false>(
          EVENT_ID0, EVENT_ID1, h, h, curG, curR, totalHeads, headHv,
          hBuf0, hBuf1, allQ, allK, allV, brcQBuf, brcKBuf,
          brcDecayUb, brcBetaUb, accBuf, predBuf, deltaBuf, defReadoutBf16,
          ssmBatchInBase, ssmBatchOutBase, convStateOutGm, convInBf16,
          ws0, convStateStride, p0RowElems, p0QOff, p0KOff, p0VOff, p0UbKOff, p0UbVOff,
          p0LenQ, p0LenV, p0GmStrQ, p0GmStrV, p0UbStrQ, p0UbStrV, false, paceMte3);
    }
    if (++curR == ratio) { curR = 0; ++curG; }
  }

  int32_t lastLocalIdx = lastMid;
  __ubuf__ bfloat16_t* lastRoBase = defReadoutBf16;

  if (hasA && hasB) {
    // Part B (Wave 1B): H[hvB+0] (and H[hvB+1]) ALREADY prefetched into hBuf0/hBuf1!
    // Hoist Part B wsBa (ready at Wave 1A!) + convW + convState + Gates + Conv1d taps 0..2
    // BEFORE CrossCoreWaitFlag(kFlagWave1BReady) -> hides ~2.5-3.0 us behind Wave 1B!
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);

    const int32_t bTiles = gB * tilesPerGrp;
    const int32_t bRowElems = bTiles * kHeadDim;
    const int32_t bQOff = hkB * kHeadDim;
    const int32_t bKOff = (NK + hkB) * kHeadDim;
    const int32_t bVOff = (2 * NK + hvB) * kHeadDim;
    const uint16_t bLenQ = static_cast<uint16_t>(gB * 8);
    const uint16_t bLenV = static_cast<uint16_t>(headsB * 8);
    const uint16_t bGmStrQ = static_cast<uint16_t>((convTilesTotal - gB) * 8);
    const uint16_t bGmStrV = static_cast<uint16_t>((convTilesTotal - headsB) * 8);
    const uint16_t bUbStrQ = static_cast<uint16_t>((bTiles - gB) * 8);
    const uint16_t bUbStrV = static_cast<uint16_t>((2 * gB) * 8);
    const int32_t bUbKOff  = gB * kHeadDim;
    const int32_t bUbVOff  = 2 * gB * kHeadDim;

    copy_gm_to_ubuf_align_b16(bGrpBf16, baRow + hvB,      0, 1, static_cast<uint32_t>(headsB * 2), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b16(aGrpBf16, baRow + NV + hvB, 0, 1, static_cast<uint32_t>(headsB * 2), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    copy_gm_to_ubuf(convWBf16 + 0,       convWGm + bQOff, 0, 4, bLenQ, bGmStrQ, bUbStrQ);
    copy_gm_to_ubuf(convWBf16 + bUbKOff, convWGm + bKOff, 0, 4, bLenQ, bGmStrQ, bUbStrQ);
    copy_gm_to_ubuf(convWBf16 + bUbVOff, convWGm + bVOff, 0, 4, bLenV, bGmStrV, bUbStrV);

    copy_gm_to_ubuf(convInBf16 + 0,       csBase + bQOff, 0, 3, bLenQ, bGmStrQ, bUbStrQ);
    copy_gm_to_ubuf(convInBf16 + bUbKOff, csBase + bKOff, 0, 3, bLenQ, bGmStrQ, bUbStrQ);
    copy_gm_to_ubuf(convInBf16 + bUbVOff, csBase + bVOff, 0, 3, bLenV, bGmStrV, bUbStrV);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    vconv_bf162f32(aGrpFp32, aGrpBf16, 1, 1, 1, 8, 4);
    vconv_bf162f32(bGrpFp32, bGrpBf16, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    ComputeGates64(decayUb, betaUb, aGrpFp32, bGrpFp32, aLogGrpFp32 + 8, dtGrpFp32 + 8,
                   gateTmp0, gateTmp1, ones64, twenty64);
    pipe_barrier(PIPE_V);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcDecayUb),
          reinterpret_cast<__ubuf__ uint32_t*>(decayUb), 1, 8, 1);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcBetaUb),
          reinterpret_cast<__ubuf__ uint32_t*>(betaUb),  1, 8, 1);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    for (int32_t tOff = 0; tOff < bTiles; tOff += 6) {
      const int32_t cnt = (bTiles - tOff) < 6 ? (bTiles - tOff) : 6;
      const uint8_t rep = static_cast<uint8_t>(2 * cnt);
      const int32_t eOff = tOff * kHeadDim;
      vconv_bf162f32(convWTmp,  convWBf16  + eOff, rep, 1, 1, 8, 4);
      vconv_bf162f32(convInTmp, convInBf16 + eOff, rep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      vmul(allQkvFp32 + eOff, convWTmp, convInTmp, rep, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      for (int32_t k = 1; k < 3; ++k) {
        vconv_bf162f32(convWTmp,  convWBf16  + k * bRowElems + eOff, rep, 1, 1, 8, 4);
        vconv_bf162f32(convInTmp, convInBf16 + k * bRowElems + eOff, rep, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vmla(allQkvFp32 + eOff, convWTmp, convInTmp, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
      }
    }
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);

    CrossCoreWaitFlag(kFlagWave1BReady);

    __ubuf__ bfloat16_t* bRow3 = convInBf16 + 3 * bRowElems;
    copy_gm_to_ubuf(bRow3 + 0,       qkvBase + bQOff, 0, 1, bLenQ, 0, 0);
    copy_gm_to_ubuf(bRow3 + bUbKOff, qkvBase + bKOff, 0, 1, bLenQ, 0, 0);
    copy_gm_to_ubuf(bRow3 + bUbVOff, qkvBase + bVOff, 0, 1, bLenV, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V,    EVENT_ID2);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);

    // Issue convStateOut[hkB] MTE3 in parallel with Part B Tap-3 Conv1d compute
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    {
      __gm__ bfloat16_t* csoBase = convStateOutGm + static_cast<int64_t>(ws0) * convStateStride;
      __ubuf__ bfloat16_t* saveBase = convInBf16 + bRowElems;
      copy_ubuf_to_gm(csoBase + bQOff, saveBase + 0,       0, 3, bLenQ, bUbStrQ, bGmStrQ);
      copy_ubuf_to_gm(csoBase + bKOff, saveBase + bUbKOff, 0, 3, bLenQ, bUbStrQ, bGmStrQ);
      copy_ubuf_to_gm(csoBase + bVOff, saveBase + bUbVOff, 0, 3, bLenV, bUbStrV, bGmStrV);
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    for (int32_t tOff = 0; tOff < bTiles; tOff += 6) {
      const int32_t cnt = (bTiles - tOff) < 6 ? (bTiles - tOff) : 6;
      const uint8_t rep = static_cast<uint8_t>(2 * cnt);
      const int32_t eOff = tOff * kHeadDim;
      vconv_bf162f32(convWTmp,  convWBf16  + 3 * bRowElems + eOff, rep, 1, 1, 8, 4);
      vconv_bf162f32(convInTmp, convInBf16 + 3 * bRowElems + eOff, rep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      vmla(allQkvFp32 + eOff, convWTmp, convInTmp, rep, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      vmuls(convSiluTmp, allQkvFp32 + eOff, -1.0f, rep, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vexp(convSiluTmp, convSiluTmp, rep, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vadds(convSiluTmp, convSiluTmp, 1.0f, rep, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vdiv(allQkvFp32 + eOff, allQkvFp32 + eOff, convSiluTmp, rep, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      vconv_f322bf16r(convOutBf16 + eOff, allQkvFp32 + eOff, rep, 1, 1, 4, 8);
      pipe_barrier(PIPE_V);
      vconv_bf162f32(allQkvFp32 + eOff, convOutBf16 + eOff, rep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
    }

    NormalizeQkBatch(gB, allQkvFp32, accBuf, sumZeroBuf, brcNormBuf);
    allQ = allQkvFp32;
    allK = allQkvFp32 + gB * kHeadDim;
    allV = allQkvFp32 + 2 * gB * kHeadDim;

    curG = 0;
    curR = 0;
    for (int32_t lh = 0; lh < headsB - 1; ++lh) {
      const int32_t gh = headsA + lh;
      if (gh & 1) {
        ProcessMidHeadSplitNoConvOut<Fla, 1, false>(
            EVENT_ID1, EVENT_ID0, gh, lh, curG, curR, totalHeads, headHv,
            hBuf0, hBuf1, allQ, allK, allV, brcQBuf, brcKBuf,
            brcDecayUb, brcBetaUb, accBuf, predBuf, deltaBuf, defReadoutBf16,
            ssmBatchInBase, ssmBatchOutBase, convStateOutGm, convInBf16,
            ws0, convStateStride, bRowElems, bQOff, bKOff, bVOff, bUbKOff, bUbVOff,
            bLenQ, bLenV, bGmStrQ, bGmStrV, bUbStrQ, bUbStrV, false, paceMte3);
      } else {
        ProcessMidHeadSplitNoConvOut<Fla, 0, false>(
            EVENT_ID0, EVENT_ID1, gh, lh, curG, curR, totalHeads, headHv,
            hBuf0, hBuf1, allQ, allK, allV, brcQBuf, brcKBuf,
            brcDecayUb, brcBetaUb, accBuf, predBuf, deltaBuf, defReadoutBf16,
            ssmBatchInBase, ssmBatchOutBase, convStateOutGm, convInBf16,
            ws0, convStateStride, bRowElems, bQOff, bKOff, bVOff, bUbKOff, bUbVOff,
            bLenQ, bLenV, bGmStrQ, bGmStrV, bUbStrQ, bUbStrV, false, paceMte3);
      }
      if (++curR == ratio) { curR = 0; ++curG; }
    }
    lastLocalIdx = headsB - 1;
    lastRoBase = defReadoutBf16 + headsA * kHeadDim;
  } else if (!wave1BWaited) {
    // Pure Wave-1A core in 3-Wave mode: consume Wave 1B flag (0-cycle wait!) before Wave 2
    CrossCoreWaitFlag(kFlagWave1BReady);
    wave1BWaited = true;
  }

  // ======== PHASE 3: WAIT WAVE 2 (if not already waited) + L2-HOT Z LOAD + GATED RMSNORM ========
  if (!zPreloaded) {
    if (!wave2Done) {
      CrossCoreWaitFlag(kFlagWave2Ready);
      wave2Done = true;
    }
    __gm__ bfloat16_t* zRowBase = wsZGm + static_cast<int64_t>(b0) * vWidth;
    if (hasA) {
      copy_gm_to_ubuf(defZBf16, zRowBase + static_cast<int64_t>(hvA) * kHeadDim,
                      0, 1, static_cast<uint16_t>(headsA * 8), 0, 0);
    }
    if (hasB) {
      copy_gm_to_ubuf(defZBf16 + headsA * kHeadDim, zRowBase + static_cast<int64_t>(hvB) * kHeadDim,
                      0, 1, static_cast<uint16_t>(headsB * 8), 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  }
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

  BatchedRmsNormSilu(lastMid, defOutBf16, defReadoutBf16, defZBf16,
                     normWFp32, accBuf, sumZeroBuf, brcNormBuf);

  __gm__ float* hLastOutDst = ssmBatchOutBase + static_cast<int64_t>(headHv[lastMid]) * kSsmElems;
  if (lastMid & 1) {
    ProcessLastHeadSplitInproj<Fla>(
        EVENT_ID1, lastLocalIdx, curG, curR, hBuf1, allQ, allK, allV, brcQBuf, brcKBuf,
        brcDecayUb, brcBetaUb, accBuf, predBuf, deltaBuf, lastRoBase, hLastOutDst);
  } else {
    ProcessLastHeadSplitInproj<Fla>(
        EVENT_ID0, lastLocalIdx, curG, curR, hBuf0, allQ, allK, allV, brcQBuf, brcKBuf,
        brcDecayUb, brcBetaUb, accBuf, predBuf, deltaBuf, lastRoBase, hLastOutDst);
  }

  BatchedRmsNormSilu(1,
                     defOutBf16     + lastMid * kHeadDim,
                     defReadoutBf16 + lastMid * kHeadDim,
                     defZBf16       + lastMid * kHeadDim,
                     normWFp32, accBuf, sumZeroBuf, brcNormBuf);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
  __gm__ bfloat16_t* outRowBase = outGm + static_cast<int64_t>(b0) * vWidth;
  if (hasA) {
    copy_ubuf_to_gm(outRowBase + static_cast<int64_t>(hvA) * kHeadDim, defOutBf16,
                    0, 1, static_cast<uint16_t>(headsA * 8), 0, 0);
  }
  if (hasB) {
    copy_ubuf_to_gm(outRowBase + static_cast<int64_t>(hvB) * kHeadDim, defOutBf16 + headsA * kHeadDim,
                    0, 1, static_cast<uint16_t>(headsB * 8), 0, 0);
  }

  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
  wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID5);
  pipe_barrier(PIPE_ALL);
}

// ============================================================================
// AIV ENGINE 2 (FP16/BF16 ssm_state, Upfront Pure with 3-Wave Early-Wake):
// ============================================================================
template <bool Fla, typename StateT>
__aicore__ inline void RunFusedUpfrontPureLowPrec(
    __gm__ bfloat16_t* wsQkvGm,
    __gm__ bfloat16_t* wsZGm,
    __gm__ bfloat16_t* wsBaGm,
    __gm__ bfloat16_t* convWGm,
    __gm__ bfloat16_t* convStateGm,
    __gm__ float* aLogGm,
    __gm__ float* dtBiasGm,
    __gm__ StateT* ssmStateGm,
    __gm__ int32_t* readIdxGm,
    __gm__ int32_t* writeIdxGm,
    __gm__ bfloat16_t* normWGm,
    __gm__ bfloat16_t* convStateOutGm,
    __gm__ StateT* ssmStateOutGm,
    __gm__ bfloat16_t* outGm,
    int32_t B,
    int32_t NK,
    int32_t NV,
    int32_t waveMode,
    int32_t splitHk,
    int32_t baStride,
    int32_t aivActiveCores,
    int32_t numCacheSlots) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int32_t coreIdx = static_cast<int32_t>(AscendC::GetBlockIdx());
  if (coreIdx >= aivActiveCores) {
    CrossCoreWaitFlag(kFlagWave1AReady);
    if (waveMode == 3) CrossCoreWaitFlag(kFlagWave1BReady);
    if (waveMode != 1) CrossCoreWaitFlag(kFlagWave2Ready);
    return;
  }

  int32_t b0 = 0, hkA = 0, gA = 0, hkB = 0, gB = 0;
  ResolveUpfrontCoreSplit(coreIdx, aivActiveCores, B, NK, splitHk, b0, hkA, gA, hkB, gB);
  const int32_t G = gA + gB;
  if (G <= 0) {
    CrossCoreWaitFlag(kFlagWave1AReady);
    if (waveMode == 3) CrossCoreWaitFlag(kFlagWave1BReady);
    if (waveMode != 1) CrossCoreWaitFlag(kFlagWave2Ready);
    return;
  }

  const int32_t ratio = NV / NK;
  const int32_t tilesPerGrp = 2 + ratio;
  const int32_t headsA = gA * ratio;
  const int32_t headsB = gB * ratio;
  const int32_t totalHeads = headsA + headsB;
  const int32_t hvA = hkA * ratio;
  const int32_t hvB = hkB * ratio;
  const int32_t convTilesTotal = 2 * NK + NV;
  const int32_t convDim = convTilesTotal * kHeadDim;
  const int32_t convStateStride = 3 * convDim;
  const int32_t ssmStateStride = NV * kSsmElems;
  const int32_t vWidth = NV * kHeadDim;

  int32_t headHv[8];
  for (int32_t i = 0; i < headsA; ++i) headHv[i] = hvA + i;
  for (int32_t i = 0; i < headsB; ++i) headHv[headsA + i] = hvB + i;

  // Bank-Deconflicted UB Layout for LowPrec UpfrontPure (ZERO Bank-0 CastState16K conflicts!):
  //   hFp32   : %1024 ==   0 (Bank 0)
  //   in16    : %1024 == 256 (Bank 8)  -> zero conflict with hFp32
  //   out16   : %1024 == 512 (Bank 16) -> zero conflict with hFp32
  //   accBuf  : %1024 == 768 (Bank 24) -> zero conflict with hFp32 & brcKBuf/brcQBuf
  //   brcKBuf : %1024 == 256 (Bank 8)  -> zero conflict with hFp32, accBuf, deltaBuf
  //   deltaBuf: %1024 == 512 (Bank 16) -> zero conflict with hFp32 & brcKBuf
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
  pipe.InitBuffer(ubBuf, 194048);
  __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubBuf.Get<uint8_t>().GetPhyAddr());

  __ubuf__ float*  hFp32          = reinterpret_cast<__ubuf__ float*>(ub + 0);        // 65,536 B (B0)
  __ubuf__ StateT* in16           = reinterpret_cast<__ubuf__ StateT*>(ub + 65792);   // 32,768 B (B8),  ends  98,560
  __ubuf__ StateT* out16          = reinterpret_cast<__ubuf__ StateT*>(ub + 98816);   // 32,768 B (B16), ends 131,584
  __ubuf__ float* accBuf          = reinterpret_cast<__ubuf__ float*>(ub + 131840);   // 16,384 B (B24), ends 148,224
  __ubuf__ float* brcKBuf         = reinterpret_cast<__ubuf__ float*>(ub + 148736);   //  4,096 B (B8),  ends 152,832
  __ubuf__ float* brcQBuf         = reinterpret_cast<__ubuf__ float*>(ub + 152832);   //  4,096 B (B8),  ends 156,928
  __ubuf__ float* brcDecayUb      = reinterpret_cast<__ubuf__ float*>(ub + 156928);   //    256 B (B8),  ends 157,184
  __ubuf__ float* brcBetaUb       = reinterpret_cast<__ubuf__ float*>(ub + 157184);   //    256 B (B16), ends 157,440
  __ubuf__ float* predBuf         = reinterpret_cast<__ubuf__ float*>(ub + 157440);   //    512 B (B24), ends 157,952
  __ubuf__ float* deltaBuf        = reinterpret_cast<__ubuf__ float*>(ub + 158208);   //    512 B (B16), ends 158,720
  __ubuf__ float* allQkvFp32      = reinterpret_cast<__ubuf__ float*>(ub + 158720);   //  6,144 B,       ends 164,864
  __ubuf__ float* normWFp32       = reinterpret_cast<__ubuf__ float*>(ub + 164864);   //    512 B,       ends 165,376
  __ubuf__ bfloat16_t* normWBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 165376); // 256 B,      ends 165,632

  __ubuf__ bfloat16_t* defReadoutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 165632); // 2,048 B
  __ubuf__ bfloat16_t* defZBf16       = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 167680); // 2,048 B
  __ubuf__ bfloat16_t* defOutBf16     = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 169728); // 2,048 B, ends 171,776

  __ubuf__ int32_t* readIdxUb    = reinterpret_cast<__ubuf__ int32_t*>(ub + 171776);
  __ubuf__ int32_t* writeIdxUb   = reinterpret_cast<__ubuf__ int32_t*>(ub + 171840);
  __ubuf__ bfloat16_t* aGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 171904);  // 128 B (64 bf16, full vconv read width)
  __ubuf__ bfloat16_t* bGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 172032);  // 128 B (64 bf16, full vconv read width)
  __ubuf__ float* aGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 172288);
  __ubuf__ float* bGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 172544);
  __ubuf__ float* aLogGrpFp32    = reinterpret_cast<__ubuf__ float*>(ub + 172800);
  __ubuf__ float* dtGrpFp32      = reinterpret_cast<__ubuf__ float*>(ub + 173056);
  __ubuf__ float* decayUb        = reinterpret_cast<__ubuf__ float*>(ub + 173312);
  __ubuf__ float* betaUb         = reinterpret_cast<__ubuf__ float*>(ub + 173568);
  __ubuf__ float* gateTmp0       = reinterpret_cast<__ubuf__ float*>(ub + 173824);
  __ubuf__ float* gateTmp1       = reinterpret_cast<__ubuf__ float*>(ub + 174080);
  __ubuf__ float* ones64         = reinterpret_cast<__ubuf__ float*>(ub + 174336);
  __ubuf__ float* twenty64       = reinterpret_cast<__ubuf__ float*>(ub + 174592);
  __ubuf__ float* sumZeroBuf     = reinterpret_cast<__ubuf__ float*>(ub + 174848);
  __ubuf__ float* brcNormBuf     = reinterpret_cast<__ubuf__ float*>(ub + 175104);  // 256 B, ends 175,360

  __ubuf__ bfloat16_t* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(accBuf);
  __ubuf__ bfloat16_t* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 175360);  // 12,288 B, ends 187,648
  __ubuf__ bfloat16_t* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 187648);  //  3,072 B, ends 190,720
  __ubuf__ float* convWTmp         = reinterpret_cast<__ubuf__ float*>(ub + 190720);       //  3,072 B, ends 193,792
  __ubuf__ float* convInTmp        = brcKBuf;
  __ubuf__ float* convSiluTmp      = brcQBuf;

  // Phase 0: overlapped with AIC Wave 1A!
  copy_gm_to_ubuf_align_b32(readIdxUb,  readIdxGm  + b0, 0, 1, 4, 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(writeIdxUb, writeIdxGm + b0, 0, 1, 4, 0, 0, 0, 0);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

  copy_gm_to_ubuf(normWBf16, normWGm, 0, 1, 8, 0, 0);
  const bool hasA = (gA > 0);
  const bool hasB = (gB > 0);
  if (hasA) {
    copy_gm_to_ubuf_align_b32(aLogGrpFp32, aLogGm + hvA,   0, 1, static_cast<uint32_t>(headsA * 4), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(dtGrpFp32,   dtBiasGm + hvA, 0, 1, static_cast<uint32_t>(headsA * 4), 0, 0, 0, 0);
  }
  if (hasB) {
    const int32_t bOff = hasA ? 8 : 0;
    copy_gm_to_ubuf_align_b32(aLogGrpFp32 + bOff, aLogGm + hvB,   0, 1, static_cast<uint32_t>(headsB * 4), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(dtGrpFp32   + bOff, dtBiasGm + hvB, 0, 1, static_cast<uint32_t>(headsB * 4), 0, 0, 0, 0);
  }
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

  const int32_t p0G = hasA ? gA : gB;
  const int32_t p0Hk = hasA ? hkA : hkB;
  const int32_t p0Hv = hasA ? hvA : hvB;
  const int32_t p0Heads = p0G * ratio;
  const int32_t p0Tiles = p0G * tilesPerGrp;
  const int32_t p0RowElems = p0Tiles * kHeadDim;
  const int32_t p0QOff = p0Hk * kHeadDim;
  const int32_t p0KOff = (NK + p0Hk) * kHeadDim;
  const int32_t p0VOff = (2 * NK + p0Hv) * kHeadDim;
  const uint16_t p0LenQ = static_cast<uint16_t>(p0G * 8);
  const uint16_t p0LenV = static_cast<uint16_t>(p0Heads * 8);
  const uint16_t p0GmStrQ = static_cast<uint16_t>((convTilesTotal - p0G) * 8);
  const uint16_t p0GmStrV = static_cast<uint16_t>((convTilesTotal - p0Heads) * 8);
  const uint16_t p0UbStrQ = static_cast<uint16_t>((p0Tiles - p0G) * 8);
  const uint16_t p0UbStrV = static_cast<uint16_t>((2 * p0G) * 8);
  const int32_t p0UbKOff  = p0G * kHeadDim;
  const int32_t p0UbVOff  = 2 * p0G * kHeadDim;

  copy_gm_to_ubuf(convWBf16 + 0,        convWGm + p0QOff, 0, 4, p0LenQ, p0GmStrQ, p0UbStrQ);
  copy_gm_to_ubuf(convWBf16 + p0UbKOff, convWGm + p0KOff, 0, 4, p0LenQ, p0GmStrQ, p0UbStrQ);
  copy_gm_to_ubuf(convWBf16 + p0UbVOff, convWGm + p0VOff, 0, 4, p0LenV, p0GmStrV, p0UbStrV);

  vector_dup(ones64,     1.0f,  1, 1, 1, 8, 8);
  vector_dup(twenty64,   20.0f, 1, 1, 1, 8, 8);
  vector_dup(sumZeroBuf, 0.0f,  1, 1, 1, 8, 8);
  vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(aGrpBf16), static_cast<uint16_t>(0), 1, 1, 1, 8, 8);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);

  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
  const int32_t rs0 = readIdxUb[0];
  const int32_t ws0 = writeIdxUb[0];

  if (rs0 < 0 || ws0 < 0 || rs0 >= numCacheSlots || ws0 >= numCacheSlots) {
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
    vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(defOutBf16),
               static_cast<uint16_t>(0), static_cast<uint8_t>(totalHeads), 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    __gm__ bfloat16_t* outRowBase = outGm + static_cast<int64_t>(b0) * vWidth;
    if (hasA) {
      copy_ubuf_to_gm(outRowBase + static_cast<int64_t>(hvA) * kHeadDim, defOutBf16,
                      0, 1, static_cast<uint16_t>(headsA * 8), 0, 0);
    }
    if (hasB) {
      copy_ubuf_to_gm(outRowBase + static_cast<int64_t>(hvB) * kHeadDim, defOutBf16 + headsA * kHeadDim,
                      0, 1, static_cast<uint16_t>(headsB * 8), 0, 0);
    }
    CrossCoreWaitFlag(kFlagWave1AReady);
    if (waveMode == 3) CrossCoreWaitFlag(kFlagWave1BReady);
    if (waveMode != 1) CrossCoreWaitFlag(kFlagWave2Ready);
    pipe_barrier(PIPE_ALL);
    return;
  }

  __gm__ bfloat16_t* csBase = convStateGm + static_cast<int64_t>(rs0) * convStateStride;
  copy_gm_to_ubuf(convInBf16 + 0,        csBase + p0QOff, 0, 3, p0LenQ, p0GmStrQ, p0UbStrQ);
  copy_gm_to_ubuf(convInBf16 + p0UbKOff, csBase + p0KOff, 0, 3, p0LenQ, p0GmStrQ, p0UbStrQ);
  copy_gm_to_ubuf(convInBf16 + p0UbVOff, csBase + p0VOff, 0, 3, p0LenV, p0GmStrV, p0UbStrV);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

  const bool fastHighBatch = (waveMode == 1 || waveMode == 2 || waveMode == 3 || waveMode == 5) && (B >= 16) && (NK == 8) && (NV == 16);
  const bool noL2 = (waveMode == 1 || fastHighBatch || ((waveMode == 2 || waveMode == 3) && ShouldBypassL2Decode<StateT>(B, NV)));
  __gm__ StateT* ssmInPtr  = noL2 ? TagNoL2(ssmStateGm)    : ssmStateGm;
  __gm__ StateT* ssmOutPtr = noL2 ? TagNoL2(ssmStateOutGm) : ssmStateOutGm;
  __gm__ StateT* ssmBatchInBase  = ssmInPtr  + static_cast<int64_t>(rs0) * ssmStateStride;
  __gm__ StateT* ssmBatchOutBase = ssmOutPtr + static_cast<int64_t>(ws0) * ssmStateStride;

  if (hasA) {
    copy_gm_to_ubuf(in16, ssmBatchInBase + static_cast<int64_t>(headHv[0]) * kSsmElems, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (fastHighBatch && totalHeads >= 2) {
      // Issue H[1] IMMEDIATELY at t=0 into out16 (zero delay!); H[0] unpacks into hFp32 freeing in16 as outBuf!
      copy_gm_to_ubuf(out16, ssmBatchInBase + static_cast<int64_t>(headHv[1]) * kSsmElems, 0, 1, 1024, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
  }

  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
  vconv_bf162f32(normWFp32, normWBf16, 2, 1, 1, 8, 4);

  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  for (int32_t tOff = 0; tOff < p0Tiles; tOff += 6) {
    const int32_t cnt = (p0Tiles - tOff) < 6 ? (p0Tiles - tOff) : 6;
    const uint8_t rep = static_cast<uint8_t>(2 * cnt);
    const int32_t eOff = tOff * kHeadDim;
    vconv_bf162f32(convWTmp,  convWBf16  + eOff, rep, 1, 1, 8, 4);
    vconv_bf162f32(convInTmp, convInBf16 + eOff, rep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmul(allQkvFp32 + eOff, convWTmp, convInTmp, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 1; k < 3; ++k) {
      vconv_bf162f32(convWTmp,  convWBf16  + k * p0RowElems + eOff, rep, 1, 1, 8, 4);
      vconv_bf162f32(convInTmp, convInBf16 + k * p0RowElems + eOff, rep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      vmla(allQkvFp32 + eOff, convWTmp, convInTmp, rep, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
    }
  }

  // Phase-0 H[0] unpack -> hFp32 (100% hidden behind AIC Wave 1; H[1] ALREADY in flight to out16!)
  if (fastHighBatch && hasA) {
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    CastState16KToFp32<StateT>(hFp32, in16);
    pipe_barrier(PIPE_V);
  }

  // Phase 1: Wait AIC Wave 1A
  float decayArr[8];
  __gm__ bfloat16_t* baRow = wsBaGm + static_cast<int64_t>(b0) * baStride;
  __gm__ bfloat16_t* qkvBase = wsQkvGm + static_cast<int64_t>(b0) * convDim;
  CrossCoreWaitFlag(kFlagWave1AReady);
  if (!hasA) {
    // Hoist H[0..1] preload + H[0] unpack + wsBa gates (ready at Wave 1A!) BEFORE Wave 1B wait!
    copy_gm_to_ubuf(in16, ssmBatchInBase + static_cast<int64_t>(headHv[0]) * kSsmElems, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (fastHighBatch && totalHeads >= 2) {
      copy_gm_to_ubuf(out16, ssmBatchInBase + static_cast<int64_t>(headHv[1]) * kSsmElems, 0, 1, 1024, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    copy_gm_to_ubuf_align_b16(bGrpBf16, baRow + p0Hv,      0, 1, static_cast<uint32_t>(p0Heads * 2), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b16(aGrpBf16, baRow + NV + p0Hv, 0, 1, static_cast<uint32_t>(p0Heads * 2), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    vconv_bf162f32(aGrpFp32, aGrpBf16, 1, 1, 1, 8, 4);
    vconv_bf162f32(bGrpFp32, bGrpBf16, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    ComputeGates64(decayUb, betaUb, aGrpFp32, bGrpFp32, aLogGrpFp32, dtGrpFp32,
                   gateTmp0, gateTmp1, ones64, twenty64);
    pipe_barrier(PIPE_V);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcDecayUb),
          reinterpret_cast<__ubuf__ uint32_t*>(decayUb), 1, 8, 1);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcBetaUb),
          reinterpret_cast<__ubuf__ uint32_t*>(betaUb),  1, 8, 1);
    if constexpr (Fla) {
      set_flag(PIPE_V, PIPE_S, EVENT_ID3);
      wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
      for (int32_t j = 0; j < p0Heads; ++j) {
        decayArr[j] = decayUb[j];
      }
      set_flag(PIPE_S, PIPE_V, EVENT_ID3);
      wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    }
    if (fastHighBatch) {
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      CastState16KToFp32<StateT>(hFp32, in16);
      pipe_barrier(PIPE_V);
    }
    CrossCoreWaitFlag(kFlagWave1BReady);
  }

  if (hasA) {
    copy_gm_to_ubuf_align_b16(bGrpBf16, baRow + p0Hv,      0, 1, static_cast<uint32_t>(p0Heads * 2), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b16(aGrpBf16, baRow + NV + p0Hv, 0, 1, static_cast<uint32_t>(p0Heads * 2), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  }

  __ubuf__ bfloat16_t* row3 = convInBf16 + 3 * p0RowElems;
  copy_gm_to_ubuf(row3 + 0,        qkvBase + p0QOff, 0, 1, p0LenQ, 0, 0);
  copy_gm_to_ubuf(row3 + p0UbKOff, qkvBase + p0KOff, 0, 1, p0LenQ, 0, 0);
  copy_gm_to_ubuf(row3 + p0UbVOff, qkvBase + p0VOff, 0, 1, p0LenV, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V,    EVENT_ID2);
  set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);

  if (hasA) {
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    vconv_bf162f32(aGrpFp32, aGrpBf16, 1, 1, 1, 8, 4);
    vconv_bf162f32(bGrpFp32, bGrpBf16, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    ComputeGates64(decayUb, betaUb, aGrpFp32, bGrpFp32, aLogGrpFp32, dtGrpFp32,
                   gateTmp0, gateTmp1, ones64, twenty64);
    pipe_barrier(PIPE_V);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcDecayUb),
          reinterpret_cast<__ubuf__ uint32_t*>(decayUb), 1, 8, 1);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcBetaUb),
          reinterpret_cast<__ubuf__ uint32_t*>(betaUb),  1, 8, 1);
    if constexpr (Fla) {
      set_flag(PIPE_V, PIPE_S, EVENT_ID3);
      wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
      for (int32_t j = 0; j < p0Heads; ++j) {
        decayArr[j] = decayUb[j];
      }
      set_flag(PIPE_S, PIPE_V, EVENT_ID3);
      wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    }
  }

  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  for (int32_t tOff = 0; tOff < p0Tiles; tOff += 6) {
    const int32_t cnt = (p0Tiles - tOff) < 6 ? (p0Tiles - tOff) : 6;
    const uint8_t rep = static_cast<uint8_t>(2 * cnt);
    const int32_t eOff = tOff * kHeadDim;
    vconv_bf162f32(convWTmp,  convWBf16  + 3 * p0RowElems + eOff, rep, 1, 1, 8, 4);
    vconv_bf162f32(convInTmp, convInBf16 + 3 * p0RowElems + eOff, rep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmla(allQkvFp32 + eOff, convWTmp, convInTmp, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(convSiluTmp, allQkvFp32 + eOff, -1.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vexp(convSiluTmp, convSiluTmp, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(convSiluTmp, convSiluTmp, 1.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(allQkvFp32 + eOff, allQkvFp32 + eOff, convSiluTmp, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322bf16r(convOutBf16 + eOff, allQkvFp32 + eOff, rep, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vconv_bf162f32(allQkvFp32 + eOff, convOutBf16 + eOff, rep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
  }

  NormalizeQkBatch(p0G, allQkvFp32, accBuf, sumZeroBuf, brcNormBuf);

  if (waveMode == 4) {
    // Clean 2-Wave: Gates + Conv1d + SiLU + NormQK overlapped with AIC Wave 2 Z (0 HBM contention!).
    // Wait Wave 2 complete, then stream H[0..last] at 100% uncontended peak HBM bandwidth!
    CrossCoreWaitFlag(kFlagWave2Ready);
    copy_gm_to_ubuf(in16, ssmBatchInBase + static_cast<int64_t>(headHv[0]) * kSsmElems, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  }

  __ubuf__ float* allQ = allQkvFp32;
  __ubuf__ float* allK = allQkvFp32 + p0G * kHeadDim;
  __ubuf__ float* allV = allQkvFp32 + 2 * p0G * kHeadDim;

  __gm__ bfloat16_t* zRowBase = wsZGm + static_cast<int64_t>(b0) * vWidth;
  bool wave1BWaited = !(waveMode == 3 && hasA && !hasB);
  bool wave2Done = (waveMode == 1 || waveMode == 4);
  bool zPreloaded = false;
  int32_t curG = 0;
  int32_t curR = 0;
  int32_t hStart = 0;

  // WaveMode 5 (Zero-Contention 2-Wave LowPrec): Compute H[0] + H[1] FULL SSM purely on PIPE_V
  // during AIC Wave 2 Z (ZERO HBM writes!), then wait Wave 2 before flushing MTE3 & loading H[2]!
  if constexpr (Fla) {
    if (waveMode == 5 && fastHighBatch && totalHeads >= 3 && !(hasA && hasB)) {
      __ubuf__ float* roDec = accBuf + 512;
      // Head 0 (hFp32 ALREADY unpacked in Phase 0; in16 is FREE!)
      Broadcast128(brcQBuf, allQ);
      Broadcast128(brcKBuf, allK);
      pipe_barrier(PIPE_V);
      vmul(hFp32,        hFp32,        brcDecayUb + 0, 128, 1, 1, 0, 8, 8, 0);
      vmul(hFp32 + 8192, hFp32 + 8192, brcDecayUb + 0, 128, 1, 1, 0, 8, 8, 0);
      pipe_barrier(PIPE_V);
      MatVec128DualFla(predBuf, roDec, hFp32, brcKBuf, brcQBuf, accBuf);
      ComputeDeltaAndRoFla(predBuf, roDec, deltaBuf, allV + 0 * kHeadDim, allK, allQ, brcBetaUb + 0,
                           defReadoutBf16 + 0 * kHeadDim, accBuf);
      RankOneUpdate128<true>(hFp32, allK, deltaBuf, brcKBuf, brcQBuf);
      pipe_barrier(PIPE_V);
      CastFp32ToState16K<StateT>(in16, hFp32);
      pipe_barrier(PIPE_V);

      if (++curR == ratio) {
        curR = 0;
        ++curG;
        Broadcast128(brcQBuf, allQ + curG * kHeadDim);
        Broadcast128(brcKBuf, allK + curG * kHeadDim);
        pipe_barrier(PIPE_V);
      }

      // Head 1: unpack H[1] from out16 -> hFp32 & run FULL SSM (ZERO HBM writes!)
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
      CastState16KToFp32<StateT>(hFp32, out16);
      pipe_barrier(PIPE_V);
      vmul(hFp32,        hFp32,        brcDecayUb + 8, 128, 1, 1, 0, 8, 8, 0);
      vmul(hFp32 + 8192, hFp32 + 8192, brcDecayUb + 8, 128, 1, 1, 0, 8, 8, 0);
      pipe_barrier(PIPE_V);
      MatVec128DualFla(predBuf, roDec, hFp32, brcKBuf, brcQBuf, accBuf);
      ComputeDeltaAndRoFla(predBuf, roDec, deltaBuf, allV + 1 * kHeadDim,
                           allK + curG * kHeadDim, allQ + curG * kHeadDim, brcBetaUb + 8,
                           defReadoutBf16 + 1 * kHeadDim, accBuf);
      RankOneUpdate128<true>(hFp32, allK + curG * kHeadDim, deltaBuf, brcKBuf, brcQBuf);
      pipe_barrier(PIPE_V);
      if (++curR == ratio) { curR = 0; ++curG; }

      // AIC Wave 2 Z finishes here -> flush H_out[0] + convStateOut, prefetch H[2], pack & flush H_out[1]!
      CrossCoreWaitFlag(kFlagWave2Ready);
      wave2Done = true;

      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      copy_ubuf_to_gm(ssmBatchOutBase + static_cast<int64_t>(headHv[0]) * kSsmElems, in16, 0, 1, 1024, 0, 0);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
      {
        __gm__ bfloat16_t* csoBase = convStateOutGm + static_cast<int64_t>(ws0) * convStateStride;
        __ubuf__ bfloat16_t* saveBase = convInBf16 + p0RowElems;
        copy_ubuf_to_gm(csoBase + p0QOff, saveBase + 0,        0, 3, p0LenQ, p0UbStrQ, p0GmStrQ);
        copy_ubuf_to_gm(csoBase + p0KOff, saveBase + p0UbKOff, 0, 3, p0LenQ, p0UbStrQ, p0GmStrQ);
        copy_ubuf_to_gm(csoBase + p0VOff, saveBase + p0UbVOff, 0, 3, p0LenV, p0UbStrV, p0GmStrV);
      }

      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
      copy_gm_to_ubuf(out16, ssmBatchInBase + static_cast<int64_t>(headHv[2]) * kSsmElems, 0, 1, 1024, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
      CastFp32ToState16K<StateT>(in16, hFp32);
      pipe_barrier(PIPE_V);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      copy_ubuf_to_gm(ssmBatchOutBase + static_cast<int64_t>(headHv[1]) * kSsmElems, in16, 0, 1, 1024, 0, 0);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
      hStart = 2;
    }
  }
  if (waveMode == 5 && !wave2Done) {
    CrossCoreWaitFlag(kFlagWave2Ready);
    wave2Done = true;
  }

  for (int32_t h = hStart; h < p0Heads; ++h) {
    __ubuf__ float* qPtr = allQ + curG * kHeadDim;
    __ubuf__ float* kPtr = allK + curG * kHeadDim;
    __ubuf__ float* vPtr = allV + h * kHeadDim;
    if constexpr (Fla) {
      if (curR == 0) {
        Broadcast128(brcQBuf, qPtr);
        Broadcast128(brcKBuf, kPtr);
        pipe_barrier(PIPE_V);
      }
    }

    __ubuf__ float* brcDecayH = brcDecayUb + h * 8;
    __ubuf__ float* brcBetaH  = brcBetaUb  + h * 8;

    __ubuf__ StateT* myInBuf  = fastHighBatch ? out16 : in16;
    __ubuf__ StateT* myOutBuf = fastHighBatch ? in16  : out16;
    const event_t myInEv      = fastHighBatch ? EVENT_ID1 : EVENT_ID0;
    const event_t myOutEv     = fastHighBatch ? EVENT_ID0 : EVENT_ID1;

    if (!(fastHighBatch && h == 0)) {
      wait_flag(PIPE_MTE2, PIPE_V, myInEv);
      CastState16KToFp32<StateT>(hFp32, myInBuf);
      pipe_barrier(PIPE_V);
      if (h + 1 < totalHeads) {
        set_flag(PIPE_V, PIPE_MTE2, myInEv);
        wait_flag(PIPE_V, PIPE_MTE2, myInEv);
        copy_gm_to_ubuf(myInBuf, ssmBatchInBase + static_cast<int64_t>(headHv[h + 1]) * kSsmElems,
                        0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, myInEv);
      } else if (fastHighBatch && !(hasA && hasB)) {
        // Overlap L2-hot Z load with last head's SSM compute + H_out store!
        if (!wave1BWaited) {
          CrossCoreWaitFlag(kFlagWave1BReady);
          wave1BWaited = true;
        }
        if (!wave2Done) {
          CrossCoreWaitFlag(kFlagWave2Ready);
          wave2Done = true;
        }
        if (hasA) {
          copy_gm_to_ubuf(defZBf16, zRowBase + static_cast<int64_t>(hvA) * kHeadDim,
                          0, 1, static_cast<uint16_t>(headsA * 8), 0, 0);
        }
        if (hasB) {
          copy_gm_to_ubuf(defZBf16 + headsA * kHeadDim, zRowBase + static_cast<int64_t>(hvB) * kHeadDim,
                          0, 1, static_cast<uint16_t>(headsB * 8), 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        zPreloaded = true;
      }
    }

    if constexpr (Fla) {
      __ubuf__ float* roDec = accBuf + 512;
      MatVec128DualFla(predBuf, roDec, hFp32, brcKBuf, brcQBuf, accBuf);
      vmul(predBuf, predBuf, brcDecayH, 2, 1, 1, 0, 8, 8, 0);
      vmul(roDec,   roDec,   brcDecayH, 2, 1, 1, 0, 8, 8, 0);
      pipe_barrier(PIPE_V);
      ComputeDeltaAndRoFla(predBuf, roDec, deltaBuf, vPtr, kPtr, qPtr, brcBetaH,
                           defReadoutBf16 + h * kHeadDim, accBuf);
      FusedRankOneDecayCastLowPrec<StateT>(
          myOutBuf, hFp32, deltaBuf, brcKBuf, accBuf, decayArr[h], (h > 0), myOutEv);
    } else {
      vmul(hFp32,        hFp32,        brcDecayH, 128, 1, 1, 0, 8, 8, 0);
      vmul(hFp32 + 8192, hFp32 + 8192, brcDecayH, 128, 1, 1, 0, 8, 8, 0);
      pipe_barrier(PIPE_V);
      MatVec128<false>(predBuf, hFp32, kPtr, brcKBuf, accBuf);
      vsub(deltaBuf, vPtr, predBuf, 2, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      vmul(deltaBuf, deltaBuf, brcBetaH, 2, 1, 1, 0, 8, 8, 0);
      pipe_barrier(PIPE_V);
      RankOneUpdate128<false>(hFp32, kPtr, deltaBuf, brcKBuf, brcQBuf);
      pipe_barrier(PIPE_V);
      if (h > 0) {
        wait_flag(PIPE_MTE3, PIPE_V, myOutEv);
      }
      CastFp32ToState16K<StateT>(myOutBuf, hFp32);
      pipe_barrier(PIPE_V);
    }
    set_flag(PIPE_V, PIPE_MTE3, myOutEv);
    wait_flag(PIPE_V, PIPE_MTE3, myOutEv);
    copy_ubuf_to_gm(ssmBatchOutBase + static_cast<int64_t>(headHv[h]) * kSsmElems, myOutBuf, 0, 1, 1024, 0, 0);
    if (h == 0) {
      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
      __gm__ bfloat16_t* csoBase = convStateOutGm + static_cast<int64_t>(ws0) * convStateStride;
      __ubuf__ bfloat16_t* saveBase = convInBf16 + p0RowElems;
      copy_ubuf_to_gm(csoBase + p0QOff, saveBase + 0,        0, 3, p0LenQ, p0UbStrQ, p0GmStrQ);
      copy_ubuf_to_gm(csoBase + p0KOff, saveBase + p0UbKOff, 0, 3, p0LenQ, p0UbStrQ, p0GmStrQ);
      copy_ubuf_to_gm(csoBase + p0VOff, saveBase + p0UbVOff, 0, 3, p0LenV, p0UbStrV, p0GmStrV);
      if (hasA && hasB) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
      }
    }
    set_flag(PIPE_MTE3, PIPE_V, myOutEv);

    if constexpr (!Fla) {
      MatVec128<false>(predBuf, hFp32, qPtr, brcQBuf, accBuf);
      vconv_f322bf16r(defReadoutBf16 + h * kHeadDim, predBuf, 2, 1, 1, 4, 8);
      pipe_barrier(PIPE_V);
    }

    if (++curR == ratio) { curR = 0; ++curG; }
  }

  if (hasA && hasB) {
    // Part B (Wave 1B): hoist wsBa + convW + convState + Gates + taps 0..2 + H[headsA] unpack
    // BEFORE CrossCoreWaitFlag(kFlagWave1BReady) -> hides ~3 us behind Wave 1B!
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);

    const int32_t bTiles = gB * tilesPerGrp;
    const int32_t bRowElems = bTiles * kHeadDim;
    const int32_t bQOff = hkB * kHeadDim;
    const int32_t bKOff = (NK + hkB) * kHeadDim;
    const int32_t bVOff = (2 * NK + hvB) * kHeadDim;
    const uint16_t bLenQ = static_cast<uint16_t>(gB * 8);
    const uint16_t bLenV = static_cast<uint16_t>(headsB * 8);
    const uint16_t bGmStrQ = static_cast<uint16_t>((convTilesTotal - gB) * 8);
    const uint16_t bGmStrV = static_cast<uint16_t>((convTilesTotal - headsB) * 8);
    const uint16_t bUbStrQ = static_cast<uint16_t>((bTiles - gB) * 8);
    const uint16_t bUbStrV = static_cast<uint16_t>((2 * gB) * 8);
    const int32_t bUbKOff  = gB * kHeadDim;
    const int32_t bUbVOff  = 2 * gB * kHeadDim;

    copy_gm_to_ubuf_align_b16(bGrpBf16, baRow + hvB,      0, 1, static_cast<uint32_t>(headsB * 2), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b16(aGrpBf16, baRow + NV + hvB, 0, 1, static_cast<uint32_t>(headsB * 2), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    copy_gm_to_ubuf(convWBf16 + 0,       convWGm + bQOff, 0, 4, bLenQ, bGmStrQ, bUbStrQ);
    copy_gm_to_ubuf(convWBf16 + bUbKOff, convWGm + bKOff, 0, 4, bLenQ, bGmStrQ, bUbStrQ);
    copy_gm_to_ubuf(convWBf16 + bUbVOff, convWGm + bVOff, 0, 4, bLenV, bGmStrV, bUbStrV);

    copy_gm_to_ubuf(convInBf16 + 0,       csBase + bQOff, 0, 3, bLenQ, bGmStrQ, bUbStrQ);
    copy_gm_to_ubuf(convInBf16 + bUbKOff, csBase + bKOff, 0, 3, bLenQ, bGmStrQ, bUbStrQ);
    copy_gm_to_ubuf(convInBf16 + bUbVOff, csBase + bVOff, 0, 3, bLenV, bGmStrV, bUbStrV);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    vconv_bf162f32(aGrpFp32, aGrpBf16, 1, 1, 1, 8, 4);
    vconv_bf162f32(bGrpFp32, bGrpBf16, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    ComputeGates64(decayUb, betaUb, aGrpFp32, bGrpFp32, aLogGrpFp32 + 8, dtGrpFp32 + 8,
                   gateTmp0, gateTmp1, ones64, twenty64);
    pipe_barrier(PIPE_V);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcDecayUb),
          reinterpret_cast<__ubuf__ uint32_t*>(decayUb), 1, 8, 1);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcBetaUb),
          reinterpret_cast<__ubuf__ uint32_t*>(betaUb),  1, 8, 1);
    if constexpr (Fla) {
      set_flag(PIPE_V, PIPE_S, EVENT_ID3);
      wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
      for (int32_t j = 0; j < headsB; ++j) {
        decayArr[j] = decayUb[j];
      }
      set_flag(PIPE_S, PIPE_V, EVENT_ID3);
      wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    for (int32_t tOff = 0; tOff < bTiles; tOff += 6) {
      const int32_t cnt = (bTiles - tOff) < 6 ? (bTiles - tOff) : 6;
      const uint8_t rep = static_cast<uint8_t>(2 * cnt);
      const int32_t eOff = tOff * kHeadDim;
      vconv_bf162f32(convWTmp,  convWBf16  + eOff, rep, 1, 1, 8, 4);
      vconv_bf162f32(convInTmp, convInBf16 + eOff, rep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      vmul(allQkvFp32 + eOff, convWTmp, convInTmp, rep, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      for (int32_t k = 1; k < 3; ++k) {
        vconv_bf162f32(convWTmp,  convWBf16  + k * bRowElems + eOff, rep, 1, 1, 8, 4);
        vconv_bf162f32(convInTmp, convInBf16 + k * bRowElems + eOff, rep, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vmla(allQkvFp32 + eOff, convWTmp, convInTmp, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
      }
    }
    if (fastHighBatch) {
      // Unpack H[headsA] into hFp32 and prefetch H[headsA+1] into out16 while waiting for Wave 1B!
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
      CastState16KToFp32<StateT>(hFp32, out16);
      pipe_barrier(PIPE_V);
      if (headsA + 1 < totalHeads) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        copy_gm_to_ubuf(out16, ssmBatchInBase + static_cast<int64_t>(headHv[headsA + 1]) * kSsmElems,
                        0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
      }
    }
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);

    CrossCoreWaitFlag(kFlagWave1BReady);

    __ubuf__ bfloat16_t* bRow3 = convInBf16 + 3 * bRowElems;
    copy_gm_to_ubuf(bRow3 + 0,       qkvBase + bQOff, 0, 1, bLenQ, 0, 0);
    copy_gm_to_ubuf(bRow3 + bUbKOff, qkvBase + bKOff, 0, 1, bLenQ, 0, 0);
    copy_gm_to_ubuf(bRow3 + bUbVOff, qkvBase + bVOff, 0, 1, bLenV, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V,    EVENT_ID2);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);

    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    {
      __gm__ bfloat16_t* csoBase = convStateOutGm + static_cast<int64_t>(ws0) * convStateStride;
      __ubuf__ bfloat16_t* saveBase = convInBf16 + bRowElems;
      copy_ubuf_to_gm(csoBase + bQOff, saveBase + 0,       0, 3, bLenQ, bUbStrQ, bGmStrQ);
      copy_ubuf_to_gm(csoBase + bKOff, saveBase + bUbKOff, 0, 3, bLenQ, bUbStrQ, bGmStrQ);
      copy_ubuf_to_gm(csoBase + bVOff, saveBase + bUbVOff, 0, 3, bLenV, bUbStrV, bGmStrV);
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    for (int32_t tOff = 0; tOff < bTiles; tOff += 6) {
      const int32_t cnt = (bTiles - tOff) < 6 ? (bTiles - tOff) : 6;
      const uint8_t rep = static_cast<uint8_t>(2 * cnt);
      const int32_t eOff = tOff * kHeadDim;
      vconv_bf162f32(convWTmp,  convWBf16  + 3 * bRowElems + eOff, rep, 1, 1, 8, 4);
      vconv_bf162f32(convInTmp, convInBf16 + 3 * bRowElems + eOff, rep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      vmla(allQkvFp32 + eOff, convWTmp, convInTmp, rep, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      vmuls(convSiluTmp, allQkvFp32 + eOff, -1.0f, rep, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vexp(convSiluTmp, convSiluTmp, rep, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vadds(convSiluTmp, convSiluTmp, 1.0f, rep, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vdiv(allQkvFp32 + eOff, allQkvFp32 + eOff, convSiluTmp, rep, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      vconv_f322bf16r(convOutBf16 + eOff, allQkvFp32 + eOff, rep, 1, 1, 4, 8);
      pipe_barrier(PIPE_V);
      vconv_bf162f32(allQkvFp32 + eOff, convOutBf16 + eOff, rep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
    }

    NormalizeQkBatch(gB, allQkvFp32, accBuf, sumZeroBuf, brcNormBuf);
    allQ = allQkvFp32;
    allK = allQkvFp32 + gB * kHeadDim;
    allV = allQkvFp32 + 2 * gB * kHeadDim;

    curG = 0;
    curR = 0;
    for (int32_t lh = 0; lh < headsB; ++lh) {
      const int32_t gh = headsA + lh;
      __ubuf__ float* qPtr = allQ + curG * kHeadDim;
      __ubuf__ float* kPtr = allK + curG * kHeadDim;
      __ubuf__ float* vPtr = allV + lh * kHeadDim;
      if constexpr (Fla) {
        if (curR == 0) {
          Broadcast128(brcQBuf, qPtr);
          Broadcast128(brcKBuf, kPtr);
          pipe_barrier(PIPE_V);
        }
      }

      __ubuf__ float* brcDecayH = brcDecayUb + lh * 8;
      __ubuf__ float* brcBetaH  = brcBetaUb  + lh * 8;

      __ubuf__ StateT* myInBuf  = fastHighBatch ? out16 : in16;
      __ubuf__ StateT* myOutBuf = fastHighBatch ? in16  : out16;
      const event_t myInEv      = fastHighBatch ? EVENT_ID1 : EVENT_ID0;
      const event_t myOutEv     = fastHighBatch ? EVENT_ID0 : EVENT_ID1;

      if (!(fastHighBatch && lh == 0)) {
        wait_flag(PIPE_MTE2, PIPE_V, myInEv);
        CastState16KToFp32<StateT>(hFp32, myInBuf);
        pipe_barrier(PIPE_V);
        if (gh + 1 < totalHeads) {
          set_flag(PIPE_V, PIPE_MTE2, myInEv);
          wait_flag(PIPE_V, PIPE_MTE2, myInEv);
          copy_gm_to_ubuf(myInBuf, ssmBatchInBase + static_cast<int64_t>(headHv[gh + 1]) * kSsmElems,
                          0, 1, 1024, 0, 0);
          set_flag(PIPE_MTE2, PIPE_V, myInEv);
        } else if (fastHighBatch) {
          // Overlap L2-hot Z load with last head's SSM compute + H_out store!
          if (!wave2Done) {
            CrossCoreWaitFlag(kFlagWave2Ready);
            wave2Done = true;
          }
          if (hasA) {
            copy_gm_to_ubuf(defZBf16, zRowBase + static_cast<int64_t>(hvA) * kHeadDim,
                            0, 1, static_cast<uint16_t>(headsA * 8), 0, 0);
          }
          if (hasB) {
            copy_gm_to_ubuf(defZBf16 + headsA * kHeadDim, zRowBase + static_cast<int64_t>(hvB) * kHeadDim,
                            0, 1, static_cast<uint16_t>(headsB * 8), 0, 0);
          }
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
          zPreloaded = true;
        }
      }

      if constexpr (Fla) {
        __ubuf__ float* roDec = accBuf + 512;
        MatVec128DualFla(predBuf, roDec, hFp32, brcKBuf, brcQBuf, accBuf);
        vmul(predBuf, predBuf, brcDecayH, 2, 1, 1, 0, 8, 8, 0);
        vmul(roDec,   roDec,   brcDecayH, 2, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        ComputeDeltaAndRoFla(predBuf, roDec, deltaBuf, vPtr, kPtr, qPtr, brcBetaH,
                             defReadoutBf16 + gh * kHeadDim, accBuf);
        FusedRankOneDecayCastLowPrec<StateT>(
            myOutBuf, hFp32, deltaBuf, brcKBuf, accBuf, decayArr[lh], true, myOutEv);
      } else {
        vmul(hFp32,        hFp32,        brcDecayH, 128, 1, 1, 0, 8, 8, 0);
        vmul(hFp32 + 8192, hFp32 + 8192, brcDecayH, 128, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        MatVec128<false>(predBuf, hFp32, kPtr, brcKBuf, accBuf);
        vsub(deltaBuf, vPtr, predBuf, 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmul(deltaBuf, deltaBuf, brcBetaH, 2, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        RankOneUpdate128<false>(hFp32, kPtr, deltaBuf, brcKBuf, brcQBuf);
        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE3, PIPE_V, myOutEv);
        CastFp32ToState16K<StateT>(myOutBuf, hFp32);
        pipe_barrier(PIPE_V);
      }
      set_flag(PIPE_V, PIPE_MTE3, myOutEv);
      wait_flag(PIPE_V, PIPE_MTE3, myOutEv);
      copy_ubuf_to_gm(ssmBatchOutBase + static_cast<int64_t>(headHv[gh]) * kSsmElems, myOutBuf, 0, 1, 1024, 0, 0);
      set_flag(PIPE_MTE3, PIPE_V, myOutEv);

      if constexpr (!Fla) {
        MatVec128<false>(predBuf, hFp32, qPtr, brcQBuf, accBuf);
        vconv_f322bf16r(defReadoutBf16 + gh * kHeadDim, predBuf, 2, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
      }

      if (++curR == ratio) { curR = 0; ++curG; }
    }
  } else if (!wave1BWaited) {
    CrossCoreWaitFlag(kFlagWave1BReady);
    wave1BWaited = true;
  }

  // Phase 3: Wait Wave 2 (if not already preloaded on last head) + L2-hot Z load + BatchedRmsNormSilu!
  if (!zPreloaded) {
    if (!wave2Done) {
      CrossCoreWaitFlag(kFlagWave2Ready);
      wave2Done = true;
    }
    if (hasA) {
      copy_gm_to_ubuf(defZBf16, zRowBase + static_cast<int64_t>(hvA) * kHeadDim,
                      0, 1, static_cast<uint16_t>(headsA * 8), 0, 0);
    }
    if (hasB) {
      copy_gm_to_ubuf(defZBf16 + headsA * kHeadDim, zRowBase + static_cast<int64_t>(hvB) * kHeadDim,
                      0, 1, static_cast<uint16_t>(headsB * 8), 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  }
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

  BatchedRmsNormSilu(totalHeads, defOutBf16, defReadoutBf16, defZBf16,
                     normWFp32, accBuf, sumZeroBuf, brcNormBuf);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
  __gm__ bfloat16_t* outRowBase = outGm + static_cast<int64_t>(b0) * vWidth;
  if (hasA) {
    copy_ubuf_to_gm(outRowBase + static_cast<int64_t>(hvA) * kHeadDim, defOutBf16,
                    0, 1, static_cast<uint16_t>(headsA * 8), 0, 0);
  }
  if (hasB) {
    copy_ubuf_to_gm(outRowBase + static_cast<int64_t>(hvB) * kHeadDim, defOutBf16 + headsA * kHeadDim,
                    0, 1, static_cast<uint16_t>(headsB * 8), 0, 0);
  }

  wait_flag(PIPE_MTE3, PIPE_V, fastHighBatch ? EVENT_ID0 : EVENT_ID1);
  pipe_barrier(PIPE_ALL);
}

// ============================================================================
// AIV STREAM HELPER: Head-Balanced + Wave-1A-First Schedule Builder (ZERO SyncAll!)
//   Partitions B * NV V-heads evenly across all 48 cores (max 11 heads at B=32 vs 12!).
//   Only the core owning r == 0 of a K-group writes convStateOut (zero write races!).
//   Sorts owned local K-groups so hk < splitHk run FIRST (after Wave 1A) and
//   hk >= splitHk run SECOND (after Wave 1B), waking ALL 48 cores ~15 us earlier!
// ============================================================================
__aicore__ inline void BuildStreamHeadSchedule(
    int32_t coreIdx, int32_t coreNum, int32_t B, int32_t NK, int32_t NV, int32_t splitHk,
    int32_t& totalOwnedHeads, int32_t& wave1ACount, int32_t& minBatch, int32_t& maxBatch,
    int32_t* hBi, int32_t* hHk, int32_t* hHv, int32_t* hR,
    uint8_t* hIsNewGrp, uint8_t* hWriteCs) {
  const int32_t ratio = NV / NK;
  const int32_t totalHeads = B * NV;
  // Asymmetric splitHk=3 fast schedule for B=32 (NK=8, NV=16, 48 cores):
  //   Team A (cores  0..15): 6 complete K-groups = 12 heads (hk in {0,1,2}), wakes at ~6 us!
  //   Team B (cores 16..47): 5 complete K-groups = 10 heads (single batch b=coreIdx-16, hk in {3..7})!
  //   16*12 + 32*10 = 512 exact, ZERO split K-groups, -9.1% fewer heads on late cores!
  if (B == 32 && NK == 8 && NV == 16 && coreNum == 48 && splitHk == 3) {
    int32_t outIdx = 0;
    if (coreIdx < 16) {
      const int32_t gStart = coreIdx * 6;
      minBatch = gStart / 3;
      maxBatch = (gStart + 5) / 3;
      for (int32_t gi = 0; gi < 6; ++gi) {
        const int32_t g = gStart + ((gi + coreIdx) % 6);
        const int32_t bi = g / 3;
        const int32_t hk = g % 3;
        for (int32_t r = 0; r < 2; ++r) {
          hBi[outIdx] = bi;
          hHk[outIdx] = hk;
          hHv[outIdx] = hk * 2 + r;
          hR[outIdx]  = r;
          hIsNewGrp[outIdx] = (r == 0) ? 1U : 0U;
          hWriteCs[outIdx]  = 1U;
          ++outIdx;
        }
      }
      totalOwnedHeads = 12;
      wave1ACount = 12;
    } else {
      const int32_t bi = ((coreIdx - 16) * 7 + 3) & 31;
      minBatch = bi;
      maxBatch = bi;
      for (int32_t hi = 0; hi < 5; ++hi) {
        const int32_t hk = 3 + ((hi + coreIdx) % 5);
        for (int32_t r = 0; r < 2; ++r) {
          hBi[outIdx] = bi;
          hHk[outIdx] = hk;
          hHv[outIdx] = hk * 2 + r;
          hR[outIdx]  = r;
          hIsNewGrp[outIdx] = (r == 0) ? 1U : 0U;
          hWriteCs[outIdx]  = 1U;
          ++outIdx;
        }
      }
      totalOwnedHeads = 10;
      wave1ACount = 0;
    }
    return;
  }

  // General Stream schedule: assign COMPLETE K-groups to each core (zero split K-groups -> zero
  // in-place convStateOut == convState read-after-write race across cores!).
  const int32_t totalGrps = B * NK;
  const int32_t gStart = (coreIdx * totalGrps) / coreNum;
  const int32_t gEnd   = ((coreIdx + 1) * totalGrps) / coreNum;
  const int32_t numGrps = gEnd - gStart;
  totalOwnedHeads = numGrps * ratio;
  wave1ACount = 0;
  minBatch = 0;
  maxBatch = 0;
  if (numGrps <= 0) {
    return;
  }

  minBatch = gStart / NK;
  maxBatch = (gEnd - 1) / NK;

  int32_t gBi[64], gHk[64];
  for (int32_t gi = 0; gi < numGrps; ++gi) {
    const int32_t g = gStart + gi;
    gBi[gi] = g / NK;
    gHk[gi] = g % NK;
  }

  // Emit Wave 1A (hk < splitHk) first, then Wave 1B (hk >= splitHk);
  // in Clean 2-Wave (splitHk == NK), cyclically rotate K-groups per core to spread HBM channels!
  const int32_t grpRot = (splitHk >= NK && numGrps > 1) ? ((coreIdx * 3) % numGrps) : 0;
  int32_t outIdx = 0;
  for (int32_t wave = 0; wave < 2; ++wave) {
    for (int32_t gi = 0; gi < numGrps; ++gi) {
      const int32_t g = (gi + grpRot) % numGrps;
      const bool isWaveA = (gHk[g] < splitHk);
      if ((wave == 0 && !isWaveA) || (wave == 1 && isWaveA)) continue;
      const int32_t bi = gBi[g];
      const int32_t hk = gHk[g];
      for (int32_t k = 0; k < ratio; ++k) {
        hBi[outIdx] = bi;
        hHk[outIdx] = hk;
        hHv[outIdx] = hk * ratio + k;
        hR[outIdx]  = k;
        hIsNewGrp[outIdx] = (k == 0) ? 1U : 0U;
        hWriteCs[outIdx]  = 1U;
        ++outIdx;
      }
    }
    if (wave == 0) {
      wave1ACount = outIdx;
    }
  }
}

__aicore__ inline void IssueConvStateOnlyLoad(
    __ubuf__ bfloat16_t* convInBf16,
    __gm__ bfloat16_t* convStateGm,
    int32_t rs, int32_t hk, int32_t NK, int32_t ratio,
    int32_t tilesPerGrp, int32_t convStateStride,
    int32_t convStrideBlk, int32_t convVStrideBlk) {
  const int32_t qOff = hk * kHeadDim;
  const int32_t kOff = (NK + hk) * kHeadDim;
  const int32_t vOff = (2 * NK + hk * ratio) * kHeadDim;
  const uint16_t dstStrideQ = static_cast<uint16_t>((tilesPerGrp - 1) * 8);
  const uint16_t dstStrideV = static_cast<uint16_t>(2 * 8);
  __gm__ bfloat16_t* csBase = convStateGm + static_cast<int64_t>(rs) * convStateStride;
  copy_gm_to_ubuf(convInBf16 + 0,            csBase + qOff, 0, 3, 8, static_cast<uint16_t>(convStrideBlk), dstStrideQ);
  copy_gm_to_ubuf(convInBf16 + kHeadDim,     csBase + kOff, 0, 3, 8, static_cast<uint16_t>(convStrideBlk), dstStrideQ);
  copy_gm_to_ubuf(convInBf16 + 2 * kHeadDim, csBase + vOff, 0, 3, static_cast<uint16_t>(8 * ratio), static_cast<uint16_t>(convVStrideBlk), dstStrideV);
}

__aicore__ inline void IssueConvQkvRow3Load(
    __ubuf__ bfloat16_t* convInBf16,
    __gm__ bfloat16_t* qkvGm,
    int32_t bIdx, int32_t hk, int32_t NK, int32_t ratio,
    int32_t rowElems, int32_t convDim) {
  const int32_t qOff = hk * kHeadDim;
  const int32_t kOff = (NK + hk) * kHeadDim;
  const int32_t vOff = (2 * NK + hk * ratio) * kHeadDim;
  __gm__ bfloat16_t* qkvBase = qkvGm + static_cast<int64_t>(bIdx) * convDim;
  __ubuf__ bfloat16_t* row3 = convInBf16 + 3 * rowElems;
  copy_gm_to_ubuf(row3 + 0,            qkvBase + qOff, 0, 1, 8, 0, 0);
  copy_gm_to_ubuf(row3 + kHeadDim,     qkvBase + kOff, 0, 1, 8, 0, 0);
  copy_gm_to_ubuf(row3 + 2 * kHeadDim, qkvBase + vOff, 0, 1, static_cast<uint16_t>(8 * ratio), 0, 0);
}

// ============================================================================
// AIV ENGINE 3 (FP32 ssm_state, High-Batch Streaming Engine: B=17..32):
//   - Head-Balanced (max 11 heads at B=32 instead of 12, ZERO SyncAll!)
//   - 3-Wave Early-Wake (ALL 48 cores wake on Wave 1A!)
//   - Overlapped Next-Group Conv1d Prefetch + Phase-0 Group-0 convState Preload!
// ============================================================================
template <bool Fla>
__aicore__ inline void RunFusedStreamFp32(
    __gm__ bfloat16_t* wsQkvGm,
    __gm__ bfloat16_t* wsZGm,
    __gm__ bfloat16_t* wsBaGm,
    __gm__ bfloat16_t* convWGm,
    __gm__ bfloat16_t* convStateGm,
    __gm__ float* aLogGm,
    __gm__ float* dtBiasGm,
    __gm__ float* ssmStateGm,
    __gm__ int32_t* readIdxGm,
    __gm__ int32_t* writeIdxGm,
    __gm__ bfloat16_t* normWGm,
    __gm__ bfloat16_t* convStateOutGm,
    __gm__ float* ssmStateOutGm,
    __gm__ bfloat16_t* outGm,
    int32_t B,
    int32_t NK,
    int32_t NV,
    int32_t waveMode,
    int32_t splitHk,
    int32_t baStride,
    int32_t aivActiveCores,
    int32_t numCacheSlots) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int32_t coreIdx = static_cast<int32_t>(AscendC::GetBlockIdx());
  if (coreIdx >= aivActiveCores) {
    CrossCoreWaitFlag(kFlagWave1AReady);
    if (waveMode == 3) CrossCoreWaitFlag(kFlagWave1BReady);
    if (waveMode != 1) CrossCoreWaitFlag(kFlagWave2Ready);
    return;
  }

  int32_t totalOwnedHeads = 0, wave1ACount = 0, minBatch = 0, maxBatch = 0;
  int32_t hBi[64], hHk[64], hHv[64], hR[64];
  uint8_t hIsNewGrp[64], hWriteCs[64];
  BuildStreamHeadSchedule(coreIdx, aivActiveCores, B, NK, NV, splitHk,
                          totalOwnedHeads, wave1ACount, minBatch, maxBatch,
                          hBi, hHk, hHv, hR, hIsNewGrp, hWriteCs);
  if (totalOwnedHeads <= 0) {
    CrossCoreWaitFlag(kFlagWave1AReady);
    if (waveMode == 3) CrossCoreWaitFlag(kFlagWave1BReady);
    if (waveMode != 1) CrossCoreWaitFlag(kFlagWave2Ready);
    return;
  }

  const int32_t ratio = NV / NK;
  const int32_t tilesPerGrp = 2 + ratio;
  const int32_t convDim = (2 * NK + NV) * kHeadDim;
  const int32_t convStrideBlk = (convDim - kHeadDim) * 2 / 32;
  const int32_t convVStrideBlk = (convDim - ratio * kHeadDim) * 2 / 32;
  const int32_t convStateStride = 3 * convDim;
  const int32_t ssmStateStride = NV * kSsmElems;
  const int32_t vWidth = NV * kHeadDim;
  const int32_t rowElems = tilesPerGrp * kHeadDim;
  const int32_t bSpan = maxBatch - minBatch + 1;
  int32_t gateCount = totalOwnedHeads < 64 ? totalOwnedHeads : 64;

  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
  pipe.InitBuffer(ubBuf, 195584);
  __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubBuf.Get<uint8_t>().GetPhyAddr());

  __ubuf__ float* hBuf[2] = {
      reinterpret_cast<__ubuf__ float*>(ub + 0),
      reinterpret_cast<__ubuf__ float*>(ub + 65536),
  };
  __ubuf__ float* accBuf         = reinterpret_cast<__ubuf__ float*>(ub + 131328);
  __ubuf__ float* brcKBuf        = reinterpret_cast<__ubuf__ float*>(ub + 147968);
  __ubuf__ float* brcQBuf        = reinterpret_cast<__ubuf__ float*>(ub + 152064);
  __ubuf__ float* brcDecayUb     = reinterpret_cast<__ubuf__ float*>(ub + 156160);
  __ubuf__ float* brcBetaUb      = reinterpret_cast<__ubuf__ float*>(ub + 158208);
  __ubuf__ float* deltaBuf       = reinterpret_cast<__ubuf__ float*>(ub + 160512);
  __ubuf__ float* predBuf        = reinterpret_cast<__ubuf__ float*>(ub + 161024);
  __ubuf__ float* qkvFp32        = reinterpret_cast<__ubuf__ float*>(ub + 161536);

  __ubuf__ bfloat16_t* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 164608);
  __ubuf__ bfloat16_t* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 170752);
  __ubuf__ bfloat16_t* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 176896);
  __ubuf__ float* normWFp32        = reinterpret_cast<__ubuf__ float*>(ub + 178432);
  __ubuf__ bfloat16_t* normWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 178944);

  __ubuf__ bfloat16_t* defReadoutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 179200);
  __ubuf__ bfloat16_t* defZBf16       = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 183296);
  __ubuf__ bfloat16_t* defOutBf16     = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 187392);

  __ubuf__ int32_t* readIdxUb    = reinterpret_cast<__ubuf__ int32_t*>(ub + 191488);
  __ubuf__ int32_t* writeIdxUb   = reinterpret_cast<__ubuf__ int32_t*>(ub + 191616);
  __ubuf__ float* aLogUb         = reinterpret_cast<__ubuf__ float*>(ub + 191744);
  __ubuf__ float* dtBiasUb       = reinterpret_cast<__ubuf__ float*>(ub + 192000);
  __ubuf__ bfloat16_t* aGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 192256);
  __ubuf__ bfloat16_t* bGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 192384);
  __ubuf__ float* aGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 192512);
  __ubuf__ float* bGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 192768);
  __ubuf__ float* aLogGrpFp32    = reinterpret_cast<__ubuf__ float*>(ub + 193024);
  __ubuf__ float* dtGrpFp32      = reinterpret_cast<__ubuf__ float*>(ub + 193280);
  __ubuf__ float* decayUb        = reinterpret_cast<__ubuf__ float*>(ub + 193536);
  __ubuf__ float* betaUb         = reinterpret_cast<__ubuf__ float*>(ub + 193792);
  __ubuf__ float* gateTmp0       = reinterpret_cast<__ubuf__ float*>(ub + 194048);
  __ubuf__ float* gateTmp1       = reinterpret_cast<__ubuf__ float*>(ub + 194304);
  __ubuf__ float* ones64         = reinterpret_cast<__ubuf__ float*>(ub + 194560);
  __ubuf__ float* twenty64       = reinterpret_cast<__ubuf__ float*>(ub + 194816);
  __ubuf__ float* sumZeroBuf     = reinterpret_cast<__ubuf__ float*>(ub + 195072);
  __ubuf__ float* brcNormBuf     = gateTmp0;

  // Phase 0: Overlapped with AIC Wave 1A!
  copy_gm_to_ubuf_align_b32(readIdxUb,  readIdxGm  + minBatch, 0, 1, static_cast<uint32_t>(bSpan * 4), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(writeIdxUb, writeIdxGm + minBatch, 0, 1, static_cast<uint32_t>(bSpan * 4), 0, 0, 0, 0);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

  copy_gm_to_ubuf(normWBf16, normWGm, 0, 1, 8, 0, 0);
  copy_gm_to_ubuf_align_b32(aLogUb,   aLogGm,   0, 1, static_cast<uint32_t>(NV * 4), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(dtBiasUb, dtBiasGm, 0, 1, static_cast<uint32_t>(NV * 4), 0, 0, 0, 0);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

  vector_dup(ones64,     1.0f,  1, 1, 1, 8, 8);
  vector_dup(twenty64,   20.0f, 1, 1, 1, 8, 8);
  vector_dup(sumZeroBuf, 0.0f,  1, 1, 1, 8, 8);
  vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(aGrpBf16), static_cast<uint16_t>(0), 1, 1, 1, 8, 8);
  set_flag(PIPE_V, PIPE_S, EVENT_ID3);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID3);

  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
  int32_t rSlotLocal[kMaxBatch];
  int32_t wSlotLocal[kMaxBatch];
  bool anyInvalid = false;
  for (int32_t j = 0; j < bSpan; ++j) {
    const int32_t rVal = readIdxUb[j];
    const int32_t wVal = writeIdxUb[j];
    rSlotLocal[j] = rVal;
    wSlotLocal[j] = wVal;
    if (rVal < 0 || wVal < 0 || rVal >= numCacheSlots || wVal >= numCacheSlots) {
      anyInvalid = true;
    }
  }
  if (anyInvalid) {
    vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(defOutBf16),
               static_cast<uint16_t>(0), 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    int32_t newTotal = 0;
    int32_t newWave1A = 0;
    for (int32_t i = 0; i < totalOwnedHeads; ++i) {
      const int32_t rb = hBi[i] - minBatch;
      const int32_t rv = rSlotLocal[rb];
      const int32_t wv = wSlotLocal[rb];
      if (rv < 0 || wv < 0 || rv >= numCacheSlots || wv >= numCacheSlots) {
        copy_ubuf_to_gm(outGm + static_cast<int64_t>(hBi[i]) * vWidth +
                            static_cast<int64_t>(hHv[i]) * kHeadDim,
                        defOutBf16, 0, 1, 8, 0, 0);
        continue;
      }
      if (i < wave1ACount) ++newWave1A;
      hBi[newTotal]       = hBi[i];
      hHk[newTotal]       = hHk[i];
      hHv[newTotal]       = hHv[i];
      hR[newTotal]        = hR[i];
      hIsNewGrp[newTotal] = (newTotal == 0 || hBi[newTotal] != hBi[newTotal - 1] ||
                             hHk[newTotal] != hHk[newTotal - 1]) ? 1 : 0;
      hWriteCs[newTotal]  = hWriteCs[i];
      ++newTotal;
    }
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    totalOwnedHeads = newTotal;
    wave1ACount = newWave1A;
    gateCount = totalOwnedHeads < 64 ? totalOwnedHeads : 64;
    if (totalOwnedHeads == 0) {
      wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
      CrossCoreWaitFlag(kFlagWave1AReady);
      if (waveMode == 3) CrossCoreWaitFlag(kFlagWave1BReady);
      if (waveMode != 1) CrossCoreWaitFlag(kFlagWave2Ready);
      pipe_barrier(PIPE_ALL);
      return;
    }
  }
  IssueConvWeightLoad(convWBf16, convWGm, hHk[0], NK, ratio, tilesPerGrp, convStrideBlk, convVStrideBlk);

  // Preload Group 0 convState (3 rows) during Phase 0!
  const int32_t rs0 = rSlotLocal[hBi[0] - minBatch];
  IssueConvStateOnlyLoad(convInBf16, convStateGm, rs0, hHk[0], NK, ratio,
                         tilesPerGrp, convStateStride, convStrideBlk, convVStrideBlk);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

  // Overlap MTE2 + MTE3 + NoL2 streaming H + Phase-0/Wave-1B Pure-Read H[0..1] UB prefetch for BOTH Team A & Team B!
  const bool noL2 = (waveMode == 1 || waveMode == 5 || ((waveMode == 2 || waveMode == 3) && ShouldBypassL2Decode<float>(B, NV)));
  if (noL2) {
    ssmStateGm    = TagNoL2(ssmStateGm);
    ssmStateOutGm = TagNoL2(ssmStateOutGm);
  }
  const bool useFastWave1Dual = (waveMode == 1 || waveMode == 5 || ((waveMode == 2 || waveMode == 3) && B >= 16)) && Fla;
  const bool preloadH1 = (totalOwnedHeads >= 2) &&
                         (waveMode == 1 || waveMode == 5 || ((waveMode == 2 || waveMode == 3) && B >= 16));
  __gm__ float* h0Src = ssmStateGm + static_cast<int64_t>(rs0) * ssmStateStride +
                        static_cast<int64_t>(hHv[0]) * kSsmElems;
  if (wave1ACount > 0) {
    if (useFastWave1Dual) {
      copy_gm_to_ubuf(hBuf[0], h0Src, 0, 1, 2048, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    } else {
      copy_gm_to_ubuf(hBuf[0],              h0Src,              0, 1, 1024, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      copy_gm_to_ubuf(hBuf[0] + kHalfElems, h0Src + kHalfElems, 0, 1, 1024, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
    }
    if (preloadH1) {
      __gm__ float* h1Src = ssmStateGm +
                            static_cast<int64_t>(rSlotLocal[hBi[1] - minBatch]) * ssmStateStride +
                            static_cast<int64_t>(hHv[1]) * kSsmElems;
      copy_gm_to_ubuf(hBuf[1], h1Src, 0, 1, 2048, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
  }

  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  vconv_bf162f32(normWFp32, normWBf16, 2, 1, 1, 8, 4);

  // Precompute Group 0 Conv1d taps 0..2 during Phase 0 (100% hidden behind AIC!)
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  {
    const uint8_t repConv0 = static_cast<uint8_t>(2 * tilesPerGrp);
    __ubuf__ float* wTmp0  = accBuf;
    __ubuf__ float* inTmp0 = accBuf + 1024;
    vconv_bf162f32(wTmp0,  convWBf16,  repConv0, 1, 1, 8, 4);
    vconv_bf162f32(inTmp0, convInBf16, repConv0, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmul(qkvFp32, wTmp0, inTmp0, repConv0, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 1; k < 3; ++k) {
      vconv_bf162f32(wTmp0,  convWBf16  + k * rowElems, repConv0, 1, 1, 8, 4);
      vconv_bf162f32(inTmp0, convInBf16 + k * rowElems, repConv0, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      vmla(qkvFp32, wTmp0, inTmp0, repConv0, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
    }
  }

  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
  for (int32_t i = 0; i < gateCount; ++i) {
    const int32_t hv = hHv[i];
    aLogGrpFp32[i] = aLogUb[hv];
    dtGrpFp32[i]   = dtBiasUb[hv];
  }
  set_flag(PIPE_S, PIPE_V, EVENT_ID5);

  // Phase 1: Wait AIC Wave 1A (or Full 1-Wave!)
  CrossCoreWaitFlag(kFlagWave1AReady);
  bool wave1BWaited = (waveMode != 3);
  if (wave1ACount == 0) {
    // Team B (32 of 48 cores at B=32): hoist H[0..1] preload AND wsBa + ComputeGates64 (wsBa ready at Wave 1A!)
    // during AIC Wave 1B (~15 us) -> zero cold stall at Wave 1B wakeup!
    if (useFastWave1Dual) {
      copy_gm_to_ubuf(hBuf[0], h0Src, 0, 1, 2048, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    } else {
      copy_gm_to_ubuf(hBuf[0],              h0Src,              0, 1, 1024, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      copy_gm_to_ubuf(hBuf[0] + kHalfElems, h0Src + kHalfElems, 0, 1, 1024, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
    }
    if (preloadH1) {
      __gm__ float* h1Src = ssmStateGm +
                            static_cast<int64_t>(rSlotLocal[hBi[1] - minBatch]) * ssmStateStride +
                            static_cast<int64_t>(hHv[1]) * kSsmElems;
      copy_gm_to_ubuf(hBuf[1], h1Src, 0, 1, 2048, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    copy_gm_to_ubuf_align_b16(defZBf16, wsBaGm + static_cast<int64_t>(minBatch) * baStride,
                              0, 1, static_cast<uint32_t>(bSpan * baStride * 2), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    for (int32_t i = 0; i < gateCount; ++i) {
      const int32_t rb = hBi[i] - minBatch;
      const int32_t hv = hHv[i];
      bGrpBf16[i] = defZBf16[rb * baStride + hv];
      aGrpBf16[i] = defZBf16[rb * baStride + NV + hv];
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
    vconv_bf162f32(aGrpFp32, aGrpBf16, 1, 1, 1, 8, 4);
    vconv_bf162f32(bGrpFp32, bGrpBf16, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    ComputeGates64(decayUb, betaUb, aGrpFp32, bGrpFp32, aLogGrpFp32, dtGrpFp32,
                   gateTmp0, gateTmp1, ones64, twenty64);
    pipe_barrier(PIPE_V);
    const uint8_t gateBrcRep = static_cast<uint8_t>((gateCount + 7) / 8);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcDecayUb),
          reinterpret_cast<__ubuf__ uint32_t*>(decayUb), 1, 8, gateBrcRep);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcBetaUb),
          reinterpret_cast<__ubuf__ uint32_t*>(betaUb),  1, 8, gateBrcRep);
    if (!wave1BWaited) {
      CrossCoreWaitFlag(kFlagWave1BReady);
      wave1BWaited = true;
    }
    IssueConvQkvRow3Load(convInBf16, wsQkvGm, hBi[0], hHk[0], NK, ratio, rowElems, convDim);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    if (hWriteCs[0]) {
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    }
  } else {
    // Load wsBa [minBatch..maxBatch] into defZBf16 (unused until Wave 2) and compute ALL gates!
    copy_gm_to_ubuf_align_b16(defZBf16, wsBaGm + static_cast<int64_t>(minBatch) * baStride,
                              0, 1, static_cast<uint32_t>(bSpan * baStride * 2), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

    // Group 0: convW + convState(rows 0..2) ALREADY loaded in Phase 0; load only wsQkv row 3!
    IssueConvQkvRow3Load(convInBf16, wsQkvGm, hBi[0], hHk[0], NK, ratio, rowElems, convDim);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    if (hWriteCs[0]) {
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    }

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    for (int32_t i = 0; i < gateCount; ++i) {
      const int32_t rb = hBi[i] - minBatch;
      const int32_t hv = hHv[i];
      bGrpBf16[i] = defZBf16[rb * baStride + hv];
      aGrpBf16[i] = defZBf16[rb * baStride + NV + hv];
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);

    vconv_bf162f32(aGrpFp32, aGrpBf16, 1, 1, 1, 8, 4);
    vconv_bf162f32(bGrpFp32, bGrpBf16, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    ComputeGates64(decayUb, betaUb, aGrpFp32, bGrpFp32, aLogGrpFp32, dtGrpFp32,
                   gateTmp0, gateTmp1, ones64, twenty64);
    pipe_barrier(PIPE_V);
    const uint8_t gateBrcRep = static_cast<uint8_t>((gateCount + 7) / 8);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcDecayUb),
          reinterpret_cast<__ubuf__ uint32_t*>(decayUb), 1, 8, gateBrcRep);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcBetaUb),
          reinterpret_cast<__ubuf__ uint32_t*>(betaUb),  1, 8, gateBrcRep);
  }

  int32_t defOutB[kDeferredCap];
  int32_t defOutHv[kDeferredCap];
  int32_t defCount = 0;
  int32_t defBatchStart = 0;
  bool zWaveReady = (waveMode == 1);
  int32_t lastBuf = 0;
  event_t lastEv = EVENT_ID0;
  bool convPrefetched = true;
  bool csMte3Pending = false;
  bool convVPending = false;
  int32_t iStart = 0;

  // WaveMode 5 (Zero-Contention 2-Wave FP32): Compute Group-0 Conv1d + H[0] + H[1] FULL SSM
  // purely during AIC Wave 2 Z (ZERO HBM writes!), then wait Wave 2 before flushing MTE3!
  if constexpr (Fla) {
    if (waveMode == 5 && totalOwnedHeads >= 4 && (!hIsNewGrp[1] || !hWriteCs[0])) {
      // Group 0 Tap-3 Conv1d + SiLU + NormQK
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      const uint8_t repConv = static_cast<uint8_t>(2 * tilesPerGrp);
      __ubuf__ float* wTmp    = accBuf;
      __ubuf__ float* inTmp   = accBuf + 1024;
      __ubuf__ float* siluTmp = accBuf + 2048;
      vconv_bf162f32(wTmp,  convWBf16  + 3 * rowElems, repConv, 1, 1, 8, 4);
      vconv_bf162f32(inTmp, convInBf16 + 3 * rowElems, repConv, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      vmla(qkvFp32, wTmp, inTmp, repConv, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      vmuls(siluTmp, qkvFp32, -1.0f, repConv, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vexp(siluTmp, siluTmp, repConv, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vadds(siluTmp, siluTmp, 1.0f, repConv, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vdiv(qkvFp32, qkvFp32, siluTmp, repConv, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      vconv_f322bf16r(convOutBf16, qkvFp32, repConv, 1, 1, 4, 8);
      pipe_barrier(PIPE_V);
      vconv_bf162f32(qkvFp32, convOutBf16, repConv, 1, 1, 8, 4);
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
      convVPending = true;
      pipe_barrier(PIPE_V);
      NormalizeQkPair<true>(qkvFp32, accBuf, sumZeroBuf, brcNormBuf, brcQBuf, brcKBuf);

      // Head 0 (hBuf[0]) FULL SSM on PIPE_V (ZERO HBM traffic!)
      {
        __ubuf__ float* roDec = accBuf + 512;
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vmul(hBuf[0],        hBuf[0],        brcDecayUb + 0, 128, 1, 1, 0, 8, 8, 0);
        vmul(hBuf[0] + 8192, hBuf[0] + 8192, brcDecayUb + 0, 128, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        MatVec128DualFla(predBuf, roDec, hBuf[0], brcKBuf, brcQBuf, accBuf);
        ComputeDeltaAndRoFla(predBuf, roDec, deltaBuf,
                             qkvFp32 + (2 + hR[0]) * kHeadDim, qkvFp32 + kHeadDim, qkvFp32,
                             brcBetaUb + 0, defReadoutBf16 + 0 * kHeadDim, accBuf);
        RankOneUpdate128<true>(hBuf[0], qkvFp32 + kHeadDim, deltaBuf, brcKBuf, brcQBuf);
        pipe_barrier(PIPE_V);
        defOutB[0]  = hBi[0];
        defOutHv[0] = hHv[0];
        defCount    = 1;
      }

      // If Head 1 starts a new K-group (r0==1 => hWriteCs[0]==0), load & run Group 1 Conv1d now!
      int32_t csIdx = 0;
      if (hIsNewGrp[1]) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        convVPending = false;
        const int32_t bi1 = hBi[1], hk1 = hHk[1];
        IssueConvWeightLoad(convWBf16, convWGm, hk1, NK, ratio, tilesPerGrp, convStrideBlk, convVStrideBlk);
        IssueConvInputLoad(convInBf16, convStateGm, wsQkvGm, bi1, rSlotLocal[bi1 - minBatch], hk1, NK, ratio,
                           tilesPerGrp, rowElems, convDim, convStateStride, convStrideBlk, convVStrideBlk);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        if (hWriteCs[1]) {
          set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
        }
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        RunBatched4TapConv1d(qkvFp32, convWBf16, convInBf16, accBuf, tilesPerGrp, rowElems, repConv);
        vmuls(siluTmp, qkvFp32, -1.0f, repConv, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vexp(siluTmp, siluTmp, repConv, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(siluTmp, siluTmp, 1.0f, repConv, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(qkvFp32, qkvFp32, siluTmp, repConv, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322bf16r(convOutBf16, qkvFp32, repConv, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
        vconv_bf162f32(qkvFp32, convOutBf16, repConv, 1, 1, 8, 4);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        convVPending = true;
        pipe_barrier(PIPE_V);
        NormalizeQkPair<true>(qkvFp32, accBuf, sumZeroBuf, brcNormBuf, brcQBuf, brcKBuf);
        csIdx = 1;
      }

      // Head 1 (hBuf[1]) FULL SSM on PIPE_V (ZERO HBM writes!)
      {
        __ubuf__ float* roDec = accBuf + 512;
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        vmul(hBuf[1],        hBuf[1],        brcDecayUb + 8, 128, 1, 1, 0, 8, 8, 0);
        vmul(hBuf[1] + 8192, hBuf[1] + 8192, brcDecayUb + 8, 128, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        MatVec128DualFla(predBuf, roDec, hBuf[1], brcKBuf, brcQBuf, accBuf);
        ComputeDeltaAndRoFla(predBuf, roDec, deltaBuf,
                             qkvFp32 + (2 + hR[1]) * kHeadDim, qkvFp32 + kHeadDim, qkvFp32,
                             brcBetaUb + 8, defReadoutBf16 + 1 * kHeadDim, accBuf);
        RankOneUpdate128<true>(hBuf[1], qkvFp32 + kHeadDim, deltaBuf, brcKBuf, brcQBuf);
        pipe_barrier(PIPE_V);
        defOutB[1]  = hBi[1];
        defOutHv[1] = hHv[1];
        defCount    = 2;
      }

      // AIC Wave 2 Z finishes here -> flush H_out[0], H_out[1], convStateOut & load H[2], H[3]!
      CrossCoreWaitFlag(kFlagWave2Ready);
      zWaveReady = true;

      __gm__ float* hOut0 = ssmStateOutGm + static_cast<int64_t>(wSlotLocal[hBi[0] - minBatch]) * ssmStateStride +
                            static_cast<int64_t>(hHv[0]) * kSsmElems;
      __gm__ float* hOut1 = ssmStateOutGm + static_cast<int64_t>(wSlotLocal[hBi[1] - minBatch]) * ssmStateStride +
                            static_cast<int64_t>(hHv[1]) * kSsmElems;
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      copy_ubuf_to_gm(hOut0, hBuf[0], 0, 1, 2048, 0, 0);
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);

      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
      copy_ubuf_to_gm(hOut1, hBuf[1], 0, 1, 2048, 0, 0);
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

      if (hWriteCs[csIdx]) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
        const int32_t csHk = hHk[csIdx];
        const int32_t csWs = wSlotLocal[hBi[csIdx] - minBatch];
        const int32_t qOff = csHk * kHeadDim;
        const int32_t kOff = (NK + csHk) * kHeadDim;
        const int32_t vOff = (2 * NK + csHk * ratio) * kHeadDim;
        const uint16_t srcStrideQ = static_cast<uint16_t>((tilesPerGrp - 1) * 8);
        const uint16_t srcStrideV = static_cast<uint16_t>(2 * 8);
        __gm__ bfloat16_t* csoBase = convStateOutGm + static_cast<int64_t>(csWs) * convStateStride;
        __ubuf__ bfloat16_t* saveBase = convInBf16 + rowElems;
        copy_ubuf_to_gm(csoBase + qOff, saveBase + 0,            0, 3, 8, srcStrideQ, static_cast<uint16_t>(convStrideBlk));
        copy_ubuf_to_gm(csoBase + kOff, saveBase + kHeadDim,     0, 3, 8, srcStrideQ, static_cast<uint16_t>(convStrideBlk));
        copy_ubuf_to_gm(csoBase + vOff, saveBase + 2 * kHeadDim, 0, 3, static_cast<uint16_t>(8 * ratio), srcStrideV, static_cast<uint16_t>(convVStrideBlk));
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        csMte3Pending = true;
      }

      // Prefetch Group 1 (head 2) L2-hot Conv1d AHEAD of H[2]/H[3] 64KB HBM reads!
      if (hIsNewGrp[2]) {
        if (csMte3Pending) {
          wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
          csMte3Pending = false;
        }
        if (convVPending) {
          wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
          convVPending = false;
        }
        const int32_t nbi = hBi[2];
        const int32_t nhk = hHk[2];
        IssueConvWeightLoad(convWBf16, convWGm, nhk, NK, ratio, tilesPerGrp, convStrideBlk, convVStrideBlk);
        IssueConvInputLoad(convInBf16, convStateGm, wsQkvGm, nbi, rSlotLocal[nbi - minBatch], nhk, NK, ratio,
                           tilesPerGrp, rowElems, convDim, convStateStride, convStrideBlk, convVStrideBlk);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        if (hWriteCs[2]) {
          set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
        }
        convPrefetched = true;
      } else {
        convPrefetched = false;
      }

      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
      copy_gm_to_ubuf(hBuf[0],
                      ssmStateGm + static_cast<int64_t>(rSlotLocal[hBi[2] - minBatch]) * ssmStateStride +
                          static_cast<int64_t>(hHv[2]) * kSsmElems,
                      0, 1, 2048, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
      copy_gm_to_ubuf(hBuf[1],
                      ssmStateGm + static_cast<int64_t>(rSlotLocal[hBi[3] - minBatch]) * ssmStateStride +
                          static_cast<int64_t>(hHv[3]) * kSsmElems,
                      0, 1, 2048, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

      iStart = 2;
    }
  }
  if (waveMode == 5 && !zWaveReady) {
    CrossCoreWaitFlag(kFlagWave2Ready);
    zWaveReady = true;
  }

  bool zPrefetched = false;
  for (int32_t i = iStart; i < totalOwnedHeads; ++i) {
    const int32_t bi = hBi[i];
    const int32_t hk = hHk[i];
    const int32_t hv = hHv[i];
    const int32_t r  = hR[i];
    const int32_t ws = wSlotLocal[bi - minBatch];

    const int32_t curBuf = i & 1;
    const int32_t nextBuf = curBuf ^ 1;
    const event_t curEv = (curBuf == 0) ? EVENT_ID0 : EVENT_ID1;
    const event_t nextEv = (curBuf == 0) ? EVENT_ID1 : EVENT_ID0;
    __ubuf__ float* hPtr = hBuf[curBuf];

    if (hIsNewGrp[i]) {
      if (!convPrefetched) {
        if (i == wave1ACount && !wave1BWaited) {
          CrossCoreWaitFlag(kFlagWave1BReady);
          wave1BWaited = true;
        }
        if (csMte3Pending) {
          wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
          csMte3Pending = false;
        }
        if (convVPending) {
          wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
          convVPending = false;
        }
        IssueConvWeightLoad(convWBf16, convWGm, hk, NK, ratio, tilesPerGrp, convStrideBlk, convVStrideBlk);
        IssueConvInputLoad(convInBf16, convStateGm, wsQkvGm, bi, rSlotLocal[bi - minBatch], hk, NK, ratio,
                           tilesPerGrp, rowElems, convDim, convStateStride, convStrideBlk, convVStrideBlk);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        if (hWriteCs[i]) {
          set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
        }
      }
      convPrefetched = false;

      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      const uint8_t repConv = static_cast<uint8_t>(2 * tilesPerGrp);
      __ubuf__ float* wTmp = accBuf;
      __ubuf__ float* inTmp = accBuf + 1024;
      __ubuf__ float* siluTmp = accBuf + 2048;

      if (i == 0) {
        // Group 0 taps 0..2 were already accumulated into qkvFp32 in Phase 0!
        vconv_bf162f32(wTmp,  convWBf16  + 3 * rowElems, repConv, 1, 1, 8, 4);
        vconv_bf162f32(inTmp, convInBf16 + 3 * rowElems, repConv, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vmla(qkvFp32, wTmp, inTmp, repConv, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
      } else {
        RunBatched4TapConv1d(qkvFp32, convWBf16, convInBf16, accBuf, tilesPerGrp, rowElems, repConv);
      }
      vmuls(siluTmp, qkvFp32, -1.0f, repConv, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vexp(siluTmp, siluTmp, repConv, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vadds(siluTmp, siluTmp, 1.0f, repConv, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vdiv(qkvFp32, qkvFp32, siluTmp, repConv, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      vconv_f322bf16r(convOutBf16, qkvFp32, repConv, 1, 1, 4, 8);
      pipe_barrier(PIPE_V);
      vconv_bf162f32(qkvFp32, convOutBf16, repConv, 1, 1, 8, 4);
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
      convVPending = true;
      if (hWriteCs[i]) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
        const int32_t qOff = hk * kHeadDim;
        const int32_t kOff = (NK + hk) * kHeadDim;
        const int32_t vOff = (2 * NK + hk * ratio) * kHeadDim;
        const uint16_t srcStrideQ = static_cast<uint16_t>((tilesPerGrp - 1) * 8);
        const uint16_t srcStrideV = static_cast<uint16_t>(2 * 8);
        __gm__ bfloat16_t* csoBase = convStateOutGm + static_cast<int64_t>(ws) * convStateStride;
        __ubuf__ bfloat16_t* saveBase = convInBf16 + rowElems;
        copy_ubuf_to_gm(csoBase + qOff, saveBase + 0,            0, 3, 8, srcStrideQ, static_cast<uint16_t>(convStrideBlk));
        copy_ubuf_to_gm(csoBase + kOff, saveBase + kHeadDim,     0, 3, 8, srcStrideQ, static_cast<uint16_t>(convStrideBlk));
        copy_ubuf_to_gm(csoBase + vOff, saveBase + 2 * kHeadDim, 0, 3, static_cast<uint16_t>(8 * ratio), srcStrideV, static_cast<uint16_t>(convVStrideBlk));
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        csMte3Pending = true;
      }
      pipe_barrier(PIPE_V);
      NormalizeQkPair<Fla>(qkvFp32, accBuf, sumZeroBuf, brcNormBuf, brcQBuf, brcKBuf);
    }

    if (i == 0 && totalOwnedHeads >= 2 && !preloadH1) {
      __gm__ float* h1Src = ssmStateGm +
                            static_cast<int64_t>(rSlotLocal[hBi[1] - minBatch]) * ssmStateStride +
                            static_cast<int64_t>(hHv[1]) * kSsmElems;
      copy_gm_to_ubuf(hBuf[1], h1Src, 0, 1, 2048, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    __ubuf__ float* qPtr = qkvFp32;
    __ubuf__ float* kPtr = qkvFp32 + kHeadDim;
    __ubuf__ float* vPtr = qkvFp32 + (2 + r) * kHeadDim;
    __ubuf__ float* brcDecayH = brcDecayUb + i * 8;
    __ubuf__ float* brcBetaH  = brcBetaUb  + i * 8;
    __gm__ float* hOutDst = ssmStateOutGm + static_cast<int64_t>(ws) * ssmStateStride +
                            static_cast<int64_t>(hv) * kSsmElems;

    const bool isLast = (i + 1 == totalOwnedHeads);
    if (isLast && !zPrefetched) {
      if (!wave1BWaited) {
        CrossCoreWaitFlag(kFlagWave1BReady);
        wave1BWaited = true;
      }
      if (!zWaveReady) {
        CrossCoreWaitFlag(kFlagWave2Ready);
        zWaveReady = true;
      }
      const int32_t finalDefCount = totalOwnedHeads - defBatchStart;
      if (finalDefCount > 0 && finalDefCount <= kDeferredCap) {
        LoadCoalescedZ(defZBf16, wsZGm, hBi, hHv, defBatchStart, finalDefCount, vWidth);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        zPrefetched = true;
      }
    }
    const bool useDualRo = useFastWave1Dual || (Fla && (i > 0) && (!isLast));

    if (useDualRo) {
      wait_flag(PIPE_MTE2, PIPE_V, curEv);
      vmul(hPtr,        hPtr,        brcDecayH, 128, 1, 1, 0, 8, 8, 0);
      vmul(hPtr + 8192, hPtr + 8192, brcDecayH, 128, 1, 1, 0, 8, 8, 0);
      pipe_barrier(PIPE_V);
      __ubuf__ float* roDec = accBuf + 512;
      MatVec128DualFla(predBuf, roDec, hPtr, brcKBuf, brcQBuf, accBuf);
      ComputeDeltaAndRoFla(predBuf, roDec, deltaBuf, vPtr, kPtr, qPtr, brcBetaH,
                           defReadoutBf16 + defCount * kHeadDim, accBuf);
    } else if (i == 0) {
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      vmul(hPtr, hPtr, brcDecayH, 128, 1, 1, 0, 8, 8, 0);
      pipe_barrier(PIPE_V);
      if constexpr (Fla) {
        MatVec64FlaInit(accBuf, hPtr, brcKBuf);
      } else {
        MatVec64NonFla(predBuf, hPtr, kPtr, accBuf);
      }
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
      vmul(hPtr + kHalfElems, hPtr + kHalfElems, brcDecayH, 128, 1, 1, 0, 8, 8, 0);
      pipe_barrier(PIPE_V);
      if constexpr (Fla) {
        MatVec64FlaAccum(accBuf, hPtr + kHalfElems, brcKBuf + 512);
        ReduceAcc16To1(predBuf, accBuf);
      } else {
        MatVec64NonFla(predBuf + 64, hPtr + kHalfElems, kPtr, accBuf);
      }
      vsub(deltaBuf, vPtr, predBuf, 2, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      vmul(deltaBuf, deltaBuf, brcBetaH, 2, 1, 1, 0, 8, 8, 0);
      pipe_barrier(PIPE_V);
    } else {
      wait_flag(PIPE_MTE2, PIPE_V, curEv);
      vmul(hPtr,        hPtr,        brcDecayH, 128, 1, 1, 0, 8, 8, 0);
      vmul(hPtr + 8192, hPtr + 8192, brcDecayH, 128, 1, 1, 0, 8, 8, 0);
      pipe_barrier(PIPE_V);
      MatVec128<Fla>(predBuf, hPtr, kPtr, brcKBuf, accBuf);
      vsub(deltaBuf, vPtr, predBuf, 2, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      vmul(deltaBuf, deltaBuf, brcBetaH, 2, 1, 1, 0, 8, 8, 0);
      pipe_barrier(PIPE_V);
    }

    if (!isLast || useFastWave1Dual) {
      RankOneUpdate128<Fla>(hPtr, kPtr, deltaBuf, brcKBuf, brcQBuf);
      pipe_barrier(PIPE_V);
      set_flag(PIPE_V, PIPE_MTE3, curEv);
      wait_flag(PIPE_V, PIPE_MTE3, curEv);
      copy_ubuf_to_gm(hOutDst, hPtr, 0, 1, 2048, 0, 0);
      set_flag(PIPE_MTE3, PIPE_MTE2, curEv);

      if (!useDualRo) {
        MatVec128<Fla>(predBuf, hPtr, qPtr, brcQBuf, accBuf);
        vconv_f322bf16r(defReadoutBf16 + defCount * kHeadDim, predBuf, 2, 1, 1, 4, 8);
      }
      set_flag(PIPE_V, PIPE_MTE2, curEv);

      // Issue tiny L2-hot next-group Conv1d prefetch AHEAD of 64KB H[i] MTE3->MTE2 wait
      // so PIPE_MTE2 fetches wsQkv/convW immediately without blocking behind 64KB HBM MTE3!
      int32_t prefIdx = -1;
      if (!isLast && !convPrefetched) {
        if ((i + 1 < totalOwnedHeads) && hIsNewGrp[i + 1] && (i + 1 != wave1ACount || wave1BWaited)) {
          prefIdx = i + 1;
        } else if ((i + 2 < totalOwnedHeads) && !hIsNewGrp[i + 1] && hIsNewGrp[i + 2] &&
                   (i + 2 != wave1ACount || wave1BWaited)) {
          prefIdx = i + 2;
        }
      }
      if (prefIdx >= 0) {
        if (csMte3Pending) {
          wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
          csMte3Pending = false;
        }
        if (convVPending) {
          wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
          convVPending = false;
        }
        const int32_t nbi = hBi[prefIdx];
        const int32_t nhk = hHk[prefIdx];
        IssueConvWeightLoad(convWBf16, convWGm, nhk, NK, ratio, tilesPerGrp, convStrideBlk, convVStrideBlk);
        IssueConvInputLoad(convInBf16, convStateGm, wsQkvGm, nbi, rSlotLocal[nbi - minBatch], nhk, NK, ratio,
                           tilesPerGrp, rowElems, convDim, convStateStride, convStrideBlk, convVStrideBlk);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        if (hWriteCs[prefIdx]) {
          set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
        }
        convPrefetched = true;
      }

      if (!isLast && i + 2 < totalOwnedHeads) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, curEv);
        wait_flag(PIPE_V,    PIPE_MTE2, curEv);
        __gm__ float* hNextSrc = ssmStateGm +
                                 static_cast<int64_t>(rSlotLocal[hBi[i + 2] - minBatch]) * ssmStateStride +
                                 static_cast<int64_t>(hHv[i + 2]) * kSsmElems;
        copy_gm_to_ubuf(hPtr, hNextSrc, 0, 1, 2048, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V,    curEv);
      }
    } else {
      __ubuf__ float* hTopPtr = hPtr;
      __ubuf__ float* hBotPtr = hPtr + kHalfElems;
      if constexpr (Fla) {
        RankOneUpdate64Fla(hTopPtr, deltaBuf, brcKBuf);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE3, curEv);
        wait_flag(PIPE_V, PIPE_MTE3, curEv);
        copy_ubuf_to_gm(hOutDst, hTopPtr, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, curEv);
        MatVec64FlaInit(accBuf, hTopPtr, brcQBuf);
        set_flag(PIPE_V, PIPE_MTE2, curEv);

        RankOneUpdate64Fla(hBotPtr, deltaBuf, brcKBuf + 512);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        copy_ubuf_to_gm(hOutDst + kHalfElems, hBotPtr, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        MatVec64FlaAccum(accBuf, hBotPtr, brcQBuf + 512);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
        ReduceAcc16To1(predBuf, accBuf);
        vconv_f322bf16r(defReadoutBf16 + defCount * kHeadDim, predBuf, 2, 1, 1, 4, 8);
      } else {
        RankOneUpdate64NonFla(hTopPtr, kPtr, deltaBuf, brcQBuf);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE3, curEv);
        wait_flag(PIPE_V, PIPE_MTE3, curEv);
        copy_ubuf_to_gm(hOutDst, hTopPtr, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, curEv);
        MatVec64NonFla(predBuf, hTopPtr, qPtr, accBuf);
        set_flag(PIPE_V, PIPE_MTE2, curEv);

        RankOneUpdate64NonFla(hBotPtr, kPtr, deltaBuf + 64, brcQBuf);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        copy_ubuf_to_gm(hOutDst + kHalfElems, hBotPtr, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        MatVec64NonFla(predBuf + 64, hBotPtr, qPtr, accBuf);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
        vconv_f322bf16r(defReadoutBf16 + defCount * kHeadDim, predBuf, 2, 1, 1, 4, 8);
      }
    }

    defOutB[defCount]  = bi;
    defOutHv[defCount] = hv;
    ++defCount;
    lastBuf = curBuf;
    lastEv  = curEv;

    if (defCount == kDeferredCap && !isLast) {
      if (!wave1BWaited) {
        CrossCoreWaitFlag(kFlagWave1BReady);
        wave1BWaited = true;
      }
      if (!zWaveReady) {
        CrossCoreWaitFlag(kFlagWave2Ready);
        zWaveReady = true;
      }
      LoadCoalescedZ(defZBf16, wsZGm, hBi, hHv, defBatchStart, defCount, vWidth);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

      for (int32_t off = 0; off < defCount; off += 8) {
        const int32_t chunk = (defCount - off < 8) ? (defCount - off) : 8;
        BatchedRmsNormSilu(chunk,
                           defOutBf16 + off * kHeadDim,
                           defReadoutBf16 + off * kHeadDim,
                           defZBf16 + off * kHeadDim,
                           normWFp32, accBuf, sumZeroBuf, brcNormBuf);
      }
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
      StoreCoalescedOut(outGm, defOutBf16, defOutB, defOutHv, defCount, vWidth);
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
      defBatchStart = i + 1;
      defCount = 0;
    }
  }

  if (!wave1BWaited) {
    CrossCoreWaitFlag(kFlagWave1BReady);
    wave1BWaited = true;
  }
  if (!zWaveReady) {
    CrossCoreWaitFlag(kFlagWave2Ready);
    zWaveReady = true;
  }
  if (defCount > 0) {
    if (!zPrefetched) {
      LoadCoalescedZ(defZBf16, wsZGm, hBi, hHv, defBatchStart, defCount, vWidth);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

    const int32_t freeBuf = lastBuf ^ 1;
    const event_t freeEv  = (freeBuf == 0) ? EVENT_ID0 : EVENT_ID1;
    if (totalOwnedHeads >= 2) {
      wait_flag(PIPE_MTE3, PIPE_MTE2, freeEv);
      wait_flag(PIPE_V,    PIPE_MTE2, freeEv);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    }
    BatchedRmsNormSilu(defCount, defOutBf16, defReadoutBf16, defZBf16,
                       normWFp32, hBuf[freeBuf], sumZeroBuf, brcNormBuf);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    StoreCoalescedOut(outGm, defOutBf16, defOutB, defOutHv, defCount, vWidth);
  }
  wait_flag(PIPE_MTE3, PIPE_MTE2, lastEv);
  wait_flag(PIPE_V,    PIPE_MTE2, lastEv);
  if (!useFastWave1Dual) {
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
    wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID5);
  }
  if (csMte3Pending) {
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
  }
  if (convVPending) {
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  }
  pipe_barrier(PIPE_ALL);
}

// ============================================================================
// AIV ENGINE 4 (FP16/BF16 ssm_state, High-Batch Streaming Engine: B=17..32):
//   - Head-Balanced (max 11 heads at B=32, ZERO SyncAll!)
//   - 3-Wave Early-Wake + Overlapped Next-Group Conv1d Prefetch!
// ============================================================================
template <bool Fla, typename StateT>
__aicore__ inline void RunFusedStreamLowPrec(
    __gm__ bfloat16_t* wsQkvGm,
    __gm__ bfloat16_t* wsZGm,
    __gm__ bfloat16_t* wsBaGm,
    __gm__ bfloat16_t* convWGm,
    __gm__ bfloat16_t* convStateGm,
    __gm__ float* aLogGm,
    __gm__ float* dtBiasGm,
    __gm__ StateT* ssmStateGm,
    __gm__ int32_t* readIdxGm,
    __gm__ int32_t* writeIdxGm,
    __gm__ bfloat16_t* normWGm,
    __gm__ bfloat16_t* convStateOutGm,
    __gm__ StateT* ssmStateOutGm,
    __gm__ bfloat16_t* outGm,
    int32_t B,
    int32_t NK,
    int32_t NV,
    int32_t waveMode,
    int32_t splitHk,
    int32_t baStride,
    int32_t aivActiveCores,
    int32_t numCacheSlots) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int32_t coreIdx = static_cast<int32_t>(AscendC::GetBlockIdx());
  if (coreIdx >= aivActiveCores) {
    CrossCoreWaitFlag(kFlagWave1AReady);
    if (waveMode == 3) CrossCoreWaitFlag(kFlagWave1BReady);
    if (waveMode != 1) CrossCoreWaitFlag(kFlagWave2Ready);
    return;
  }

  int32_t totalOwnedHeads = 0, wave1ACount = 0, minBatch = 0, maxBatch = 0;
  int32_t hBi[64], hHk[64], hHv[64], hR[64];
  uint8_t hIsNewGrp[64], hWriteCs[64];
  BuildStreamHeadSchedule(coreIdx, aivActiveCores, B, NK, NV, splitHk,
                          totalOwnedHeads, wave1ACount, minBatch, maxBatch,
                          hBi, hHk, hHv, hR, hIsNewGrp, hWriteCs);
  if (totalOwnedHeads <= 0) {
    CrossCoreWaitFlag(kFlagWave1AReady);
    if (waveMode == 3) CrossCoreWaitFlag(kFlagWave1BReady);
    if (waveMode != 1) CrossCoreWaitFlag(kFlagWave2Ready);
    return;
  }

  const int32_t ratio = NV / NK;
  const int32_t tilesPerGrp = 2 + ratio;
  const int32_t convDim = (2 * NK + NV) * kHeadDim;
  const int32_t convStrideBlk = (convDim - kHeadDim) * 2 / 32;
  const int32_t convVStrideBlk = (convDim - ratio * kHeadDim) * 2 / 32;
  const int32_t convStateStride = 3 * convDim;
  const int32_t ssmStateStride = NV * kSsmElems;
  const int32_t vWidth = NV * kHeadDim;
  const int32_t rowElems = tilesPerGrp * kHeadDim;
  const int32_t bSpan = maxBatch - minBatch + 1;
  int32_t gateCount = totalOwnedHeads < 64 ? totalOwnedHeads : 64;

  // Bank-Deconflicted UB Layout for LowPrec Stream (ZERO Bank-0 CastState16K conflicts!):
  //   hFp32   : %1024 ==   0 (Bank 0)
  //   in16    : %1024 == 256 (Bank 8)
  //   out16   : %1024 == 512 (Bank 16)
  //   accBuf  : %1024 == 768 (Bank 24)
  //   brcKBuf : %1024 == 256 (Bank 8)
  //   deltaBuf: %1024 == 512 (Bank 16)
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
  pipe.InitBuffer(ubBuf, 196352);
  __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubBuf.Get<uint8_t>().GetPhyAddr());

  __ubuf__ float*  hFp32          = reinterpret_cast<__ubuf__ float*>(ub + 0);        // 65,536 B (B0)
  __ubuf__ StateT* in16           = reinterpret_cast<__ubuf__ StateT*>(ub + 65792);   // 32,768 B (B8),  ends  98,560
  __ubuf__ StateT* out16          = reinterpret_cast<__ubuf__ StateT*>(ub + 98816);   // 32,768 B (B16), ends 131,584
  __ubuf__ float* accBuf          = reinterpret_cast<__ubuf__ float*>(ub + 131840);   // 16,384 B (B24), ends 148,224
  __ubuf__ float* brcKBuf         = reinterpret_cast<__ubuf__ float*>(ub + 148736);   //  4,096 B (B8),  ends 152,832
  __ubuf__ float* brcQBuf         = reinterpret_cast<__ubuf__ float*>(ub + 152832);   //  4,096 B (B8),  ends 156,928
  __ubuf__ float* brcDecayUb      = reinterpret_cast<__ubuf__ float*>(ub + 156928);   //  2,048 B
  __ubuf__ float* brcBetaUb       = reinterpret_cast<__ubuf__ float*>(ub + 158976);   //  2,048 B,       ends 161,024
  __ubuf__ float* deltaBuf        = reinterpret_cast<__ubuf__ float*>(ub + 161280);   //    512 B (B16), ends 161,792
  __ubuf__ float* predBuf         = reinterpret_cast<__ubuf__ float*>(ub + 161792);   //    512 B (B0),  ends 162,304
  __ubuf__ float* qkvFp32         = reinterpret_cast<__ubuf__ float*>(ub + 162304);   //  3,072 B,       ends 165,376

  __ubuf__ bfloat16_t* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 165376); // 6,144 B
  __ubuf__ bfloat16_t* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 171520); // 6,144 B
  __ubuf__ bfloat16_t* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 177664); // 1,536 B
  __ubuf__ float* normWFp32        = reinterpret_cast<__ubuf__ float*>(ub + 179200);      //   512 B
  __ubuf__ bfloat16_t* normWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 179712); //   256 B

  __ubuf__ bfloat16_t* defReadoutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 179968); // 4,096 B
  __ubuf__ bfloat16_t* defZBf16       = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 184064); // 4,096 B
  __ubuf__ bfloat16_t* defOutBf16     = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 188160); // 4,096 B, ends 192,256

  __ubuf__ int32_t* readIdxUb    = reinterpret_cast<__ubuf__ int32_t*>(ub + 192256);
  __ubuf__ int32_t* writeIdxUb   = reinterpret_cast<__ubuf__ int32_t*>(ub + 192384);
  __ubuf__ float* aLogUb         = reinterpret_cast<__ubuf__ float*>(ub + 192512);
  __ubuf__ float* dtBiasUb       = reinterpret_cast<__ubuf__ float*>(ub + 192768);
  __ubuf__ bfloat16_t* aGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 193024);
  __ubuf__ bfloat16_t* bGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 193152);
  __ubuf__ float* aGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 193280);
  __ubuf__ float* bGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 193536);
  __ubuf__ float* aLogGrpFp32    = reinterpret_cast<__ubuf__ float*>(ub + 193792);
  __ubuf__ float* dtGrpFp32      = reinterpret_cast<__ubuf__ float*>(ub + 194048);
  __ubuf__ float* decayUb        = reinterpret_cast<__ubuf__ float*>(ub + 194304);
  __ubuf__ float* betaUb         = reinterpret_cast<__ubuf__ float*>(ub + 194560);
  __ubuf__ float* gateTmp0       = reinterpret_cast<__ubuf__ float*>(ub + 194816);
  __ubuf__ float* gateTmp1       = reinterpret_cast<__ubuf__ float*>(ub + 195072);
  __ubuf__ float* ones64         = reinterpret_cast<__ubuf__ float*>(ub + 195328);
  __ubuf__ float* twenty64       = reinterpret_cast<__ubuf__ float*>(ub + 195584);
  __ubuf__ float* sumZeroBuf     = reinterpret_cast<__ubuf__ float*>(ub + 195840);  // 256 B, ends 196,096 <= 196,352
  __ubuf__ float* brcNormBuf     = gateTmp0;

  // Phase 0: overlapped with AIC Wave 1A!
  copy_gm_to_ubuf_align_b32(readIdxUb,  readIdxGm  + minBatch, 0, 1, static_cast<uint32_t>(bSpan * 4), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(writeIdxUb, writeIdxGm + minBatch, 0, 1, static_cast<uint32_t>(bSpan * 4), 0, 0, 0, 0);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

  copy_gm_to_ubuf(normWBf16, normWGm, 0, 1, 8, 0, 0);
  copy_gm_to_ubuf_align_b32(aLogUb,   aLogGm,   0, 1, static_cast<uint32_t>(NV * 4), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(dtBiasUb, dtBiasGm, 0, 1, static_cast<uint32_t>(NV * 4), 0, 0, 0, 0);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

  vector_dup(ones64,     1.0f,  1, 1, 1, 8, 8);
  vector_dup(twenty64,   20.0f, 1, 1, 1, 8, 8);
  vector_dup(sumZeroBuf, 0.0f,  1, 1, 1, 8, 8);
  vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(aGrpBf16), static_cast<uint16_t>(0), 1, 1, 1, 8, 8);
  set_flag(PIPE_V, PIPE_S, EVENT_ID3);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID3);

  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
  int32_t rSlotLocal[kMaxBatch];
  int32_t wSlotLocal[kMaxBatch];
  bool anyInvalid = false;
  for (int32_t j = 0; j < bSpan; ++j) {
    const int32_t rVal = readIdxUb[j];
    const int32_t wVal = writeIdxUb[j];
    rSlotLocal[j] = rVal;
    wSlotLocal[j] = wVal;
    if (rVal < 0 || wVal < 0 || rVal >= numCacheSlots || wVal >= numCacheSlots) {
      anyInvalid = true;
    }
  }
  if (anyInvalid) {
    vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(defOutBf16),
               static_cast<uint16_t>(0), 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    int32_t newTotal = 0;
    int32_t newWave1A = 0;
    for (int32_t i = 0; i < totalOwnedHeads; ++i) {
      const int32_t rb = hBi[i] - minBatch;
      const int32_t rv = rSlotLocal[rb];
      const int32_t wv = wSlotLocal[rb];
      if (rv < 0 || wv < 0 || rv >= numCacheSlots || wv >= numCacheSlots) {
        copy_ubuf_to_gm(outGm + static_cast<int64_t>(hBi[i]) * vWidth +
                            static_cast<int64_t>(hHv[i]) * kHeadDim,
                        defOutBf16, 0, 1, 8, 0, 0);
        continue;
      }
      if (i < wave1ACount) ++newWave1A;
      hBi[newTotal]       = hBi[i];
      hHk[newTotal]       = hHk[i];
      hHv[newTotal]       = hHv[i];
      hR[newTotal]        = hR[i];
      hIsNewGrp[newTotal] = (newTotal == 0 || hBi[newTotal] != hBi[newTotal - 1] ||
                             hHk[newTotal] != hHk[newTotal - 1]) ? 1 : 0;
      hWriteCs[newTotal]  = hWriteCs[i];
      ++newTotal;
    }
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    totalOwnedHeads = newTotal;
    wave1ACount = newWave1A;
    gateCount = totalOwnedHeads < 64 ? totalOwnedHeads : 64;
    if (totalOwnedHeads == 0) {
      wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
      CrossCoreWaitFlag(kFlagWave1AReady);
      if (waveMode == 3) CrossCoreWaitFlag(kFlagWave1BReady);
      if (waveMode != 1) CrossCoreWaitFlag(kFlagWave2Ready);
      pipe_barrier(PIPE_ALL);
      return;
    }
  }
  IssueConvWeightLoad(convWBf16, convWGm, hHk[0], NK, ratio, tilesPerGrp, convStrideBlk, convVStrideBlk);

  const int32_t rs0 = rSlotLocal[hBi[0] - minBatch];
  IssueConvStateOnlyLoad(convInBf16, convStateGm, rs0, hHk[0], NK, ratio,
                         tilesPerGrp, convStateStride, convStrideBlk, convVStrideBlk);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

  const bool fastHighBatch = (waveMode == 1 || waveMode == 2 || waveMode == 3 || waveMode == 5) && (B >= 16) && (NK == 8) && (NV == 16);
  if (waveMode == 1 || fastHighBatch || ((waveMode == 2 || waveMode == 3) && ShouldBypassL2Decode<StateT>(B, NV))) {
    ssmStateGm    = TagNoL2(ssmStateGm);
    ssmStateOutGm = TagNoL2(ssmStateOutGm);
  }
  __gm__ StateT* h0Src = ssmStateGm + static_cast<int64_t>(rs0) * ssmStateStride +
                         static_cast<int64_t>(hHv[0]) * kSsmElems;
  if (wave1ACount > 0) {
    copy_gm_to_ubuf(in16, h0Src, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (fastHighBatch && totalOwnedHeads >= 2) {
      // Issue H[1] IMMEDIATELY at t=0 into out16 (zero delay!); H[0] unpacks into hFp32 freeing in16 as outBuf!
      __gm__ StateT* h1Src = ssmStateGm +
                             static_cast<int64_t>(rSlotLocal[hBi[1] - minBatch]) * ssmStateStride +
                             static_cast<int64_t>(hHv[1]) * kSsmElems;
      copy_gm_to_ubuf(out16, h1Src, 0, 1, 1024, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
  }

  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  vconv_bf162f32(normWFp32, normWBf16, 2, 1, 1, 8, 4);

  // Precompute Group 0 Conv1d taps 0..2 during Phase 0 (100% hidden behind AIC!)
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  {
    const uint8_t repConv0 = static_cast<uint8_t>(2 * tilesPerGrp);
    __ubuf__ float* wTmp0  = accBuf;
    __ubuf__ float* inTmp0 = accBuf + 1024;
    vconv_bf162f32(wTmp0,  convWBf16,  repConv0, 1, 1, 8, 4);
    vconv_bf162f32(inTmp0, convInBf16, repConv0, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmul(qkvFp32, wTmp0, inTmp0, repConv0, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 1; k < 3; ++k) {
      vconv_bf162f32(wTmp0,  convWBf16  + k * rowElems, repConv0, 1, 1, 8, 4);
      vconv_bf162f32(inTmp0, convInBf16 + k * rowElems, repConv0, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      vmla(qkvFp32, wTmp0, inTmp0, repConv0, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
    }
  }

  // Phase-0 H[0] unpack -> hFp32 (100% hidden behind AIC Wave 1; H[1] ALREADY in flight to out16!)
  if (fastHighBatch && wave1ACount > 0) {
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    CastState16KToFp32<StateT>(hFp32, in16);
    pipe_barrier(PIPE_V);
  }

  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
  for (int32_t i = 0; i < gateCount; ++i) {
    const int32_t hv = hHv[i];
    aLogGrpFp32[i] = aLogUb[hv];
    dtGrpFp32[i]   = dtBiasUb[hv];
  }
  set_flag(PIPE_S, PIPE_V, EVENT_ID5);

  // Phase 1: Wait AIC Wave 1A (or Full 1-Wave!)
  float decayArr[64];
  CrossCoreWaitFlag(kFlagWave1AReady);
  bool wave1BWaited = (waveMode != 3);
  if (wave1ACount == 0) {
    // Team B (32 of 48 cores at B=32): hoist H[0..1] preload + wsBa gates + H[0] unpack during Wave 1B!
    copy_gm_to_ubuf(in16, h0Src, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (fastHighBatch && totalOwnedHeads >= 2) {
      __gm__ StateT* h1Src = ssmStateGm +
                             static_cast<int64_t>(rSlotLocal[hBi[1] - minBatch]) * ssmStateStride +
                             static_cast<int64_t>(hHv[1]) * kSsmElems;
      copy_gm_to_ubuf(out16, h1Src, 0, 1, 1024, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    copy_gm_to_ubuf_align_b16(defZBf16, wsBaGm + static_cast<int64_t>(minBatch) * baStride,
                              0, 1, static_cast<uint32_t>(bSpan * baStride * 2), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    for (int32_t i = 0; i < gateCount; ++i) {
      const int32_t rb = hBi[i] - minBatch;
      const int32_t hv = hHv[i];
      bGrpBf16[i] = defZBf16[rb * baStride + hv];
      aGrpBf16[i] = defZBf16[rb * baStride + NV + hv];
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
    vconv_bf162f32(aGrpFp32, aGrpBf16, 1, 1, 1, 8, 4);
    vconv_bf162f32(bGrpFp32, bGrpBf16, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    ComputeGates64(decayUb, betaUb, aGrpFp32, bGrpFp32, aLogGrpFp32, dtGrpFp32,
                   gateTmp0, gateTmp1, ones64, twenty64);
    pipe_barrier(PIPE_V);
    const uint8_t gateBrcRep = static_cast<uint8_t>((gateCount + 7) / 8);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcDecayUb),
          reinterpret_cast<__ubuf__ uint32_t*>(decayUb), 1, 8, gateBrcRep);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcBetaUb),
          reinterpret_cast<__ubuf__ uint32_t*>(betaUb),  1, 8, gateBrcRep);
    if constexpr (Fla) {
      set_flag(PIPE_V, PIPE_S, EVENT_ID3);
      wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
      for (int32_t gi = 0; gi < gateCount; ++gi) {
        decayArr[gi] = decayUb[gi];
      }
      set_flag(PIPE_S, PIPE_V, EVENT_ID3);
      wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    }
    if (fastHighBatch) {
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      CastState16KToFp32<StateT>(hFp32, in16);
      pipe_barrier(PIPE_V);
    }
    if (!wave1BWaited) {
      CrossCoreWaitFlag(kFlagWave1BReady);
      wave1BWaited = true;
    }
    IssueConvQkvRow3Load(convInBf16, wsQkvGm, hBi[0], hHk[0], NK, ratio, rowElems, convDim);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    if (hWriteCs[0]) {
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    }
  } else {
    copy_gm_to_ubuf_align_b16(defZBf16, wsBaGm + static_cast<int64_t>(minBatch) * baStride,
                              0, 1, static_cast<uint32_t>(bSpan * baStride * 2), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

    IssueConvQkvRow3Load(convInBf16, wsQkvGm, hBi[0], hHk[0], NK, ratio, rowElems, convDim);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    if (hWriteCs[0]) {
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    }

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    for (int32_t i = 0; i < gateCount; ++i) {
      const int32_t rb = hBi[i] - minBatch;
      const int32_t hv = hHv[i];
      bGrpBf16[i] = defZBf16[rb * baStride + hv];
      aGrpBf16[i] = defZBf16[rb * baStride + NV + hv];
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);

    vconv_bf162f32(aGrpFp32, aGrpBf16, 1, 1, 1, 8, 4);
    vconv_bf162f32(bGrpFp32, bGrpBf16, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    ComputeGates64(decayUb, betaUb, aGrpFp32, bGrpFp32, aLogGrpFp32, dtGrpFp32,
                   gateTmp0, gateTmp1, ones64, twenty64);
    pipe_barrier(PIPE_V);
    const uint8_t gateBrcRep = static_cast<uint8_t>((gateCount + 7) / 8);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcDecayUb),
          reinterpret_cast<__ubuf__ uint32_t*>(decayUb), 1, 8, gateBrcRep);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcBetaUb),
          reinterpret_cast<__ubuf__ uint32_t*>(betaUb),  1, 8, gateBrcRep);
    if constexpr (Fla) {
      set_flag(PIPE_V, PIPE_S, EVENT_ID3);
      wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
      for (int32_t gi = 0; gi < gateCount; ++gi) {
        decayArr[gi] = decayUb[gi];
      }
      set_flag(PIPE_S, PIPE_V, EVENT_ID3);
      wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    }
  }

  int32_t defOutB[kDeferredCap];
  int32_t defOutHv[kDeferredCap];
  int32_t defCount = 0;
  int32_t defBatchStart = 0;
  bool zWaveReady = (waveMode == 1);
  bool convPrefetched = true;
  bool csMte3Pending = false;
  bool convVPending = false;
  int32_t iStart = 0;

  // WaveMode 5 (Zero-Contention 2-Wave LowPrec): Compute Group-0 Conv1d + H[0] + H[1] FULL SSM
  // purely during AIC Wave 2 Z (ZERO HBM writes!), then wait Wave 2 before flushing MTE3 & loading H[2]!
  if constexpr (Fla) {
    if (waveMode == 5 && fastHighBatch && totalOwnedHeads >= 3 && (!hIsNewGrp[1] || !hWriteCs[0])) {
      // Group 0 Tap-3 Conv1d + SiLU + NormQK
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      const uint8_t repConv = static_cast<uint8_t>(2 * tilesPerGrp);
      __ubuf__ float* wTmp    = accBuf;
      __ubuf__ float* inTmp   = accBuf + 1024;
      __ubuf__ float* siluTmp = accBuf + 2048;
      vconv_bf162f32(wTmp,  convWBf16  + 3 * rowElems, repConv, 1, 1, 8, 4);
      vconv_bf162f32(inTmp, convInBf16 + 3 * rowElems, repConv, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      vmla(qkvFp32, wTmp, inTmp, repConv, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      vmuls(siluTmp, qkvFp32, -1.0f, repConv, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vexp(siluTmp, siluTmp, repConv, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vadds(siluTmp, siluTmp, 1.0f, repConv, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vdiv(qkvFp32, qkvFp32, siluTmp, repConv, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      vconv_f322bf16r(convOutBf16, qkvFp32, repConv, 1, 1, 4, 8);
      pipe_barrier(PIPE_V);
      vconv_bf162f32(qkvFp32, convOutBf16, repConv, 1, 1, 8, 4);
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
      convVPending = true;
      pipe_barrier(PIPE_V);
      NormalizeQkPair<true>(qkvFp32, accBuf, sumZeroBuf, brcNormBuf, brcQBuf, brcKBuf);

      // Head 0 (hFp32 ALREADY unpacked in Phase 0; in16 is FREE!) -> pack H[0]_out into in16 (ZERO MTE3!)
      {
        __ubuf__ float* roDec = accBuf + 512;
        vmul(hFp32,        hFp32,        brcDecayUb + 0, 128, 1, 1, 0, 8, 8, 0);
        vmul(hFp32 + 8192, hFp32 + 8192, brcDecayUb + 0, 128, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        MatVec128DualFla(predBuf, roDec, hFp32, brcKBuf, brcQBuf, accBuf);
        ComputeDeltaAndRoFla(predBuf, roDec, deltaBuf,
                             qkvFp32 + (2 + hR[0]) * kHeadDim, qkvFp32 + kHeadDim, qkvFp32,
                             brcBetaUb + 0, defReadoutBf16 + 0 * kHeadDim, accBuf);
        RankOneUpdate128<true>(hFp32, qkvFp32 + kHeadDim, deltaBuf, brcKBuf, brcQBuf);
        pipe_barrier(PIPE_V);
        CastFp32ToState16K<StateT>(in16, hFp32);
        pipe_barrier(PIPE_V);
        defOutB[0]  = hBi[0];
        defOutHv[0] = hHv[0];
        defCount    = 1;
      }

      // Unpack H[1] from out16 -> hFp32 (frees out16 for H[2]!)
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
      CastState16KToFp32<StateT>(hFp32, out16);
      pipe_barrier(PIPE_V);

      int32_t csIdx = 0;
      if (hIsNewGrp[1]) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        convVPending = false;
        const int32_t bi1 = hBi[1], hk1 = hHk[1];
        IssueConvWeightLoad(convWBf16, convWGm, hk1, NK, ratio, tilesPerGrp, convStrideBlk, convVStrideBlk);
        IssueConvInputLoad(convInBf16, convStateGm, wsQkvGm, bi1, rSlotLocal[bi1 - minBatch], hk1, NK, ratio,
                           tilesPerGrp, rowElems, convDim, convStateStride, convStrideBlk, convVStrideBlk);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        if (hWriteCs[1]) {
          set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
        }
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        RunBatched4TapConv1d(qkvFp32, convWBf16, convInBf16, accBuf, tilesPerGrp, rowElems, repConv);
        vmuls(siluTmp, qkvFp32, -1.0f, repConv, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vexp(siluTmp, siluTmp, repConv, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(siluTmp, siluTmp, 1.0f, repConv, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(qkvFp32, qkvFp32, siluTmp, repConv, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322bf16r(convOutBf16, qkvFp32, repConv, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
        vconv_bf162f32(qkvFp32, convOutBf16, repConv, 1, 1, 8, 4);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        convVPending = true;
        pipe_barrier(PIPE_V);
        NormalizeQkPair<true>(qkvFp32, accBuf, sumZeroBuf, brcNormBuf, brcQBuf, brcKBuf);
        csIdx = 1;
      }

      // Head 1 (hFp32) FULL SSM on PIPE_V (ZERO HBM writes!)
      {
        __ubuf__ float* roDec = accBuf + 512;
        vmul(hFp32,        hFp32,        brcDecayUb + 8, 128, 1, 1, 0, 8, 8, 0);
        vmul(hFp32 + 8192, hFp32 + 8192, brcDecayUb + 8, 128, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        MatVec128DualFla(predBuf, roDec, hFp32, brcKBuf, brcQBuf, accBuf);
        ComputeDeltaAndRoFla(predBuf, roDec, deltaBuf,
                             qkvFp32 + (2 + hR[1]) * kHeadDim, qkvFp32 + kHeadDim, qkvFp32,
                             brcBetaUb + 8, defReadoutBf16 + 1 * kHeadDim, accBuf);
        RankOneUpdate128<true>(hFp32, qkvFp32 + kHeadDim, deltaBuf, brcKBuf, brcQBuf);
        pipe_barrier(PIPE_V);
        defOutB[1]  = hBi[1];
        defOutHv[1] = hHv[1];
        defCount    = 2;
      }

      // AIC Wave 2 Z finishes here -> flush H_out[0] + convStateOut, prefetch Group 2 + H[2], pack & flush H_out[1]!
      CrossCoreWaitFlag(kFlagWave2Ready);
      zWaveReady = true;

      __gm__ StateT* hOut0 = ssmStateOutGm + static_cast<int64_t>(wSlotLocal[hBi[0] - minBatch]) * ssmStateStride +
                             static_cast<int64_t>(hHv[0]) * kSsmElems;
      __gm__ StateT* hOut1 = ssmStateOutGm + static_cast<int64_t>(wSlotLocal[hBi[1] - minBatch]) * ssmStateStride +
                             static_cast<int64_t>(hHv[1]) * kSsmElems;
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      copy_ubuf_to_gm(hOut0, in16, 0, 1, 1024, 0, 0);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);

      if (hWriteCs[csIdx]) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
        const int32_t csHk = hHk[csIdx];
        const int32_t csWs = wSlotLocal[hBi[csIdx] - minBatch];
        const int32_t qOff = csHk * kHeadDim;
        const int32_t kOff = (NK + csHk) * kHeadDim;
        const int32_t vOff = (2 * NK + csHk * ratio) * kHeadDim;
        const uint16_t srcStrideQ = static_cast<uint16_t>((tilesPerGrp - 1) * 8);
        const uint16_t srcStrideV = static_cast<uint16_t>(2 * 8);
        __gm__ bfloat16_t* csoBase = convStateOutGm + static_cast<int64_t>(csWs) * convStateStride;
        __ubuf__ bfloat16_t* saveBase = convInBf16 + rowElems;
        copy_ubuf_to_gm(csoBase + qOff, saveBase + 0,            0, 3, 8, srcStrideQ, static_cast<uint16_t>(convStrideBlk));
        copy_ubuf_to_gm(csoBase + kOff, saveBase + kHeadDim,     0, 3, 8, srcStrideQ, static_cast<uint16_t>(convStrideBlk));
        copy_ubuf_to_gm(csoBase + vOff, saveBase + 2 * kHeadDim, 0, 3, static_cast<uint16_t>(8 * ratio), srcStrideV, static_cast<uint16_t>(convVStrideBlk));
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        csMte3Pending = true;
      }

      if (hIsNewGrp[2]) {
        if (csMte3Pending) {
          wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
          csMte3Pending = false;
        }
        if (convVPending) {
          wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
          convVPending = false;
        }
        const int32_t nbi = hBi[2];
        const int32_t nhk = hHk[2];
        IssueConvWeightLoad(convWBf16, convWGm, nhk, NK, ratio, tilesPerGrp, convStrideBlk, convVStrideBlk);
        IssueConvInputLoad(convInBf16, convStateGm, wsQkvGm, nbi, rSlotLocal[nbi - minBatch], nhk, NK, ratio,
                           tilesPerGrp, rowElems, convDim, convStateStride, convStrideBlk, convVStrideBlk);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        if (hWriteCs[2]) {
          set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
        }
        convPrefetched = true;
      } else {
        convPrefetched = false;
      }

      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
      __gm__ StateT* h2Src = ssmStateGm +
                             static_cast<int64_t>(rSlotLocal[hBi[2] - minBatch]) * ssmStateStride +
                             static_cast<int64_t>(hHv[2]) * kSsmElems;
      copy_gm_to_ubuf(out16, h2Src, 0, 1, 1024, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
      CastFp32ToState16K<StateT>(in16, hFp32);
      pipe_barrier(PIPE_V);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      copy_ubuf_to_gm(hOut1, in16, 0, 1, 1024, 0, 0);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);

      iStart = 2;
    }
  }
  if (waveMode == 5 && !zWaveReady) {
    CrossCoreWaitFlag(kFlagWave2Ready);
    zWaveReady = true;
  }

  bool zPrefetched = false;
  for (int32_t i = iStart; i < totalOwnedHeads; ++i) {
    const int32_t bi = hBi[i];
    const int32_t hk = hHk[i];
    const int32_t hv = hHv[i];
    const int32_t r  = hR[i];
    const int32_t ws = wSlotLocal[bi - minBatch];

    if (hIsNewGrp[i]) {
      if (!convPrefetched) {
        if (i == wave1ACount && !wave1BWaited) {
          CrossCoreWaitFlag(kFlagWave1BReady);
          wave1BWaited = true;
        }
        if (csMte3Pending) {
          wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
          csMte3Pending = false;
        }
        if (convVPending) {
          wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
          convVPending = false;
        }
        IssueConvWeightLoad(convWBf16, convWGm, hk, NK, ratio, tilesPerGrp, convStrideBlk, convVStrideBlk);
        IssueConvInputLoad(convInBf16, convStateGm, wsQkvGm, bi, rSlotLocal[bi - minBatch], hk, NK, ratio,
                           tilesPerGrp, rowElems, convDim, convStateStride, convStrideBlk, convVStrideBlk);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        if (hWriteCs[i]) {
          set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
        }
      }
      convPrefetched = false;

      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      const uint8_t repConv = static_cast<uint8_t>(2 * tilesPerGrp);
      __ubuf__ float* wTmp = accBuf;
      __ubuf__ float* inTmp = accBuf + 1024;
      __ubuf__ float* siluTmp = accBuf + 2048;

      if (i == 0) {
        // Group 0 taps 0..2 were already accumulated into qkvFp32 in Phase 0!
        vconv_bf162f32(wTmp,  convWBf16  + 3 * rowElems, repConv, 1, 1, 8, 4);
        vconv_bf162f32(inTmp, convInBf16 + 3 * rowElems, repConv, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vmla(qkvFp32, wTmp, inTmp, repConv, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
      } else {
        RunBatched4TapConv1d(qkvFp32, convWBf16, convInBf16, accBuf, tilesPerGrp, rowElems, repConv);
      }
      vmuls(siluTmp, qkvFp32, -1.0f, repConv, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vexp(siluTmp, siluTmp, repConv, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vadds(siluTmp, siluTmp, 1.0f, repConv, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vdiv(qkvFp32, qkvFp32, siluTmp, repConv, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      vconv_f322bf16r(convOutBf16, qkvFp32, repConv, 1, 1, 4, 8);
      pipe_barrier(PIPE_V);
      vconv_bf162f32(qkvFp32, convOutBf16, repConv, 1, 1, 8, 4);
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
      convVPending = true;
      if (hWriteCs[i]) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
        const int32_t qOff = hk * kHeadDim;
        const int32_t kOff = (NK + hk) * kHeadDim;
        const int32_t vOff = (2 * NK + hk * ratio) * kHeadDim;
        const uint16_t srcStrideQ = static_cast<uint16_t>((tilesPerGrp - 1) * 8);
        const uint16_t srcStrideV = static_cast<uint16_t>(2 * 8);
        __gm__ bfloat16_t* csoBase = convStateOutGm + static_cast<int64_t>(ws) * convStateStride;
        __ubuf__ bfloat16_t* saveBase = convInBf16 + rowElems;
        copy_ubuf_to_gm(csoBase + qOff, saveBase + 0,            0, 3, 8, srcStrideQ, static_cast<uint16_t>(convStrideBlk));
        copy_ubuf_to_gm(csoBase + kOff, saveBase + kHeadDim,     0, 3, 8, srcStrideQ, static_cast<uint16_t>(convStrideBlk));
        copy_ubuf_to_gm(csoBase + vOff, saveBase + 2 * kHeadDim, 0, 3, static_cast<uint16_t>(8 * ratio), srcStrideV, static_cast<uint16_t>(convVStrideBlk));
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        csMte3Pending = true;
      }
      pipe_barrier(PIPE_V);
      NormalizeQkPair<Fla>(qkvFp32, accBuf, sumZeroBuf, brcNormBuf, brcQBuf, brcKBuf);
    }

    __ubuf__ float* qPtr = qkvFp32;
    __ubuf__ float* kPtr = qkvFp32 + kHeadDim;
    __ubuf__ float* vPtr = qkvFp32 + (2 + r) * kHeadDim;
    __ubuf__ float* brcDecayH = brcDecayUb + i * 8;
    __ubuf__ float* brcBetaH  = brcBetaUb  + i * 8;
    __gm__ StateT* hOutDst = ssmStateOutGm + static_cast<int64_t>(ws) * ssmStateStride +
                             static_cast<int64_t>(hv) * kSsmElems;

    __ubuf__ StateT* myInBuf  = fastHighBatch ? out16 : in16;
    __ubuf__ StateT* myOutBuf = fastHighBatch ? in16  : out16;
    const event_t myInEv      = fastHighBatch ? EVENT_ID1 : EVENT_ID0;
    const event_t myOutEv     = fastHighBatch ? EVENT_ID0 : EVENT_ID1;

    const bool isLast = (i + 1 == totalOwnedHeads);
    if (!(fastHighBatch && i == 0)) {
      wait_flag(PIPE_MTE2, PIPE_V, myInEv);
      CastState16KToFp32<StateT>(hFp32, myInBuf);
      pipe_barrier(PIPE_V);
      if (i + 1 < totalOwnedHeads) {
        if (!convPrefetched && !csMte3Pending && hIsNewGrp[i + 1] && (i + 1 != wave1ACount || wave1BWaited)) {
          if (convVPending) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            convVPending = false;
          }
          const int32_t nbi = hBi[i + 1];
          const int32_t nhk = hHk[i + 1];
          IssueConvWeightLoad(convWBf16, convWGm, nhk, NK, ratio, tilesPerGrp, convStrideBlk, convVStrideBlk);
          IssueConvInputLoad(convInBf16, convStateGm, wsQkvGm, nbi, rSlotLocal[nbi - minBatch], nhk, NK, ratio,
                             tilesPerGrp, rowElems, convDim, convStateStride, convStrideBlk, convVStrideBlk);
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
          if (hWriteCs[i + 1]) {
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
          }
          convPrefetched = true;
        }
        set_flag(PIPE_V, PIPE_MTE2, myInEv);
        wait_flag(PIPE_V, PIPE_MTE2, myInEv);
        __gm__ StateT* hNextSrc = ssmStateGm +
                                  static_cast<int64_t>(rSlotLocal[hBi[i + 1] - minBatch]) * ssmStateStride +
                                  static_cast<int64_t>(hHv[i + 1]) * kSsmElems;
        copy_gm_to_ubuf(myInBuf, hNextSrc, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, myInEv);
      } else if (!zPrefetched) {
        if (!wave1BWaited) {
          CrossCoreWaitFlag(kFlagWave1BReady);
          wave1BWaited = true;
        }
        if (!zWaveReady) {
          CrossCoreWaitFlag(kFlagWave2Ready);
          zWaveReady = true;
        }
        const int32_t finalDefCount = totalOwnedHeads - defBatchStart;
        if (finalDefCount > 0 && finalDefCount <= kDeferredCap) {
          LoadCoalescedZ(defZBf16, wsZGm, hBi, hHv, defBatchStart, finalDefCount, vWidth);
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
          zPrefetched = true;
        }
      }
    } else if (isLast && !zPrefetched) {
      if (!wave1BWaited) {
        CrossCoreWaitFlag(kFlagWave1BReady);
        wave1BWaited = true;
      }
      if (!zWaveReady) {
        CrossCoreWaitFlag(kFlagWave2Ready);
        zWaveReady = true;
      }
      const int32_t finalDefCount = totalOwnedHeads - defBatchStart;
      if (finalDefCount > 0 && finalDefCount <= kDeferredCap) {
        LoadCoalescedZ(defZBf16, wsZGm, hBi, hHv, defBatchStart, finalDefCount, vWidth);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        zPrefetched = true;
      }
    }

    if constexpr (Fla) {
      __ubuf__ float* roDec = accBuf + 512;
      MatVec128DualFla(predBuf, roDec, hFp32, brcKBuf, brcQBuf, accBuf);
      vmul(predBuf, predBuf, brcDecayH, 2, 1, 1, 0, 8, 8, 0);
      vmul(roDec,   roDec,   brcDecayH, 2, 1, 1, 0, 8, 8, 0);
      pipe_barrier(PIPE_V);
      ComputeDeltaAndRoFla(predBuf, roDec, deltaBuf, vPtr, kPtr, qPtr, brcBetaH,
                           defReadoutBf16 + defCount * kHeadDim, accBuf);
      FusedRankOneDecayCastLowPrec<StateT>(
          myOutBuf, hFp32, deltaBuf, brcKBuf, accBuf, decayArr[i], (i > 0), myOutEv);
    } else {
      vmul(hFp32,        hFp32,        brcDecayH, 128, 1, 1, 0, 8, 8, 0);
      vmul(hFp32 + 8192, hFp32 + 8192, brcDecayH, 128, 1, 1, 0, 8, 8, 0);
      pipe_barrier(PIPE_V);
      MatVec128<false>(predBuf, hFp32, kPtr, brcKBuf, accBuf);
      vsub(deltaBuf, vPtr, predBuf, 2, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      vmul(deltaBuf, deltaBuf, brcBetaH, 2, 1, 1, 0, 8, 8, 0);
      pipe_barrier(PIPE_V);
      RankOneUpdate128<false>(hFp32, kPtr, deltaBuf, brcKBuf, brcQBuf);
      pipe_barrier(PIPE_V);
      if (i > 0) {
        wait_flag(PIPE_MTE3, PIPE_V, myOutEv);
      }
      CastFp32ToState16K<StateT>(myOutBuf, hFp32);
      pipe_barrier(PIPE_V);
    }
    set_flag(PIPE_V, PIPE_MTE3, myOutEv);
    wait_flag(PIPE_V, PIPE_MTE3, myOutEv);
    copy_ubuf_to_gm(hOutDst, myOutBuf, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, myOutEv);

    if constexpr (!Fla) {
      MatVec128<false>(predBuf, hFp32, qPtr, brcQBuf, accBuf);
      vconv_f322bf16r(defReadoutBf16 + defCount * kHeadDim, predBuf, 2, 1, 1, 4, 8);
      pipe_barrier(PIPE_V);
    }

    int32_t prefIdx = -1;
    if (!convPrefetched) {
      if ((i + 1 < totalOwnedHeads) && hIsNewGrp[i + 1] && (i + 1 != wave1ACount || wave1BWaited)) {
        prefIdx = i + 1;
      } else if ((i + 2 < totalOwnedHeads) && !hIsNewGrp[i + 1] && hIsNewGrp[i + 2] &&
                 (i + 2 != wave1ACount || wave1BWaited)) {
        prefIdx = i + 2;
      }
    }
    if (prefIdx >= 0) {
      if (csMte3Pending) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        csMte3Pending = false;
      }
      if (convVPending) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        convVPending = false;
      }
      const int32_t nbi = hBi[prefIdx];
      const int32_t nhk = hHk[prefIdx];
      IssueConvWeightLoad(convWBf16, convWGm, nhk, NK, ratio, tilesPerGrp, convStrideBlk, convVStrideBlk);
      IssueConvInputLoad(convInBf16, convStateGm, wsQkvGm, nbi, rSlotLocal[nbi - minBatch], nhk, NK, ratio,
                         tilesPerGrp, rowElems, convDim, convStateStride, convStrideBlk, convVStrideBlk);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      if (hWriteCs[prefIdx]) {
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
      }
      convPrefetched = true;
    }

    defOutB[defCount]  = bi;
    defOutHv[defCount] = hv;
    ++defCount;

    if (defCount == kDeferredCap && !isLast) {
      if (!wave1BWaited) {
        CrossCoreWaitFlag(kFlagWave1BReady);
        wave1BWaited = true;
      }
      if (!zWaveReady) {
        CrossCoreWaitFlag(kFlagWave2Ready);
        zWaveReady = true;
      }
      LoadCoalescedZ(defZBf16, wsZGm, hBi, hHv, defBatchStart, defCount, vWidth);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

      for (int32_t off = 0; off < defCount; off += 8) {
        const int32_t chunk = (defCount - off < 8) ? (defCount - off) : 8;
        BatchedRmsNormSilu(chunk,
                           defOutBf16 + off * kHeadDim,
                           defReadoutBf16 + off * kHeadDim,
                           defZBf16 + off * kHeadDim,
                           normWFp32, accBuf, sumZeroBuf, brcNormBuf);
      }
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
      StoreCoalescedOut(outGm, defOutBf16, defOutB, defOutHv, defCount, vWidth);
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
      defBatchStart = i + 1;
      defCount = 0;
    }
  }

  if (!wave1BWaited) {
    CrossCoreWaitFlag(kFlagWave1BReady);
    wave1BWaited = true;
  }
  if (!zWaveReady) {
    CrossCoreWaitFlag(kFlagWave2Ready);
    zWaveReady = true;
  }
  if (defCount > 0) {
    if (!zPrefetched) {
      LoadCoalescedZ(defZBf16, wsZGm, hBi, hHv, defBatchStart, defCount, vWidth);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

    BatchedRmsNormSilu(defCount, defOutBf16, defReadoutBf16, defZBf16,
                       normWFp32, hFp32, sumZeroBuf, brcNormBuf);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    StoreCoalescedOut(outGm, defOutBf16, defOutB, defOutHv, defCount, vWidth);
  }
  wait_flag(PIPE_MTE3, PIPE_V, fastHighBatch ? EVENT_ID0 : EVENT_ID1);
  if (csMte3Pending) {
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
  }
  if (convVPending) {
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  }
  pipe_barrier(PIPE_ALL);
}

}  // namespace mega_gdn_inproj_opt

#endif  // MEGA_GDN_INPROJ_ND_DECODE_KERNEL_H_
