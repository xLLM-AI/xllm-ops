/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#ifndef MEGA_GDN_INPROJ_ND_MTP_DECODE_KERNEL_H_
#define MEGA_GDN_INPROJ_ND_MTP_DECODE_KERNEL_H_

#include <cstdint>
#include "kernel_operator.h"
#include "mega_gdn_mtp_decode_opt_kernel.h"

// Direct FFTS CrossCoreSetFlag/CrossCoreWaitFlag without AscendC Matmul KFC.
// Override CANN MIX_AIC_1_2 wrapper's auto-inserted matmul::clearWorkspace(workspace)
// as a no-op to avoid SysWorkspace GM zeroing + PIPE_ALL stall on every call.
namespace matmul {
__aicore__ inline void clearWorkspace(__gm__ uint8_t*) {}
}  // namespace matmul

namespace mega_gdn_inproj_mtp_opt {

using namespace AscendC;
using namespace mega_gdn_mtp_opt;

// FFTS cross-core sync flag IDs (ALL 8 user flags 0..7 strictly distinct, ZERO reuse!)
constexpr uint16_t kFlagAicWave1ABar = 0;  // Mode 0x0: all AICs finish Wave 1A (hk < splitHk + BA)
constexpr uint16_t kFlagWave1AReady  = 1;  // Mode 0x2: each AIC wakes its 2 paired AIVs (Wave 1A)
constexpr uint16_t kFlagAicWave1BBar = 2;  // Mode 0x0: all AICs finish Wave 1B (hk >= splitHk)
constexpr uint16_t kFlagWave1BReady  = 3;  // Mode 0x2: each AIC wakes its 2 paired AIVs (Wave 1B)
constexpr uint16_t kFlagAivSyncA     = 4;  // Mode 0x0 (all AIVs): sync after Phase 0 / Phase 1A Conv1d
constexpr uint16_t kFlagAicWave2Bar  = 5;  // Mode 0x0: all AICs finish Wave 2 (Z)
constexpr uint16_t kFlagWave2Ready   = 6;  // Mode 0x2: each AIC wakes its 2 paired AIVs (Wave 2)
constexpr uint16_t kFlagAivSyncB     = 7;  // Mode 0x0 (all AIVs): sync after Phase 1B Conv1d

// Cube-assisted MTP (v24 Hybrid: B=16 Order A 14-bank sA=16; B=32 Order B 14-bank sA=16):
//   Strictly active when splitHk == NK (Wave1B/SyncB flags 2, 3, 7 are unused!).
//   - Order A (B < 32): Wave 2 skips flag 6 -> Stage 2 signals flags 2 & 3 (sA=16 serialized).
//   - Order B (B >= 32): Stage 2 signals flags 2 & 3 (sA=16 serialized) -> Wave 2 uses flags 5 & 6.
constexpr uint16_t kFlagCubeProjAReady = 2;  // Mode 0x2 (AIC->AIV): Stage 2 Cube projections ready (sA=16)
constexpr uint16_t kFlagCubeProjBReady = 3;  // Mode 0x2 (AIC->AIV): Stage 2 Cube complete (sA=16)
constexpr uint16_t kFlagAivQkReady     = 7;  // Mode 0x2 (AIV->AIC): all AIVs finished wsNormQk + wsConvV

template <typename T>
__aicore__ inline __gm__ T* TagNoL2Mtp(__gm__ T* ptr) {
  AscendC::GlobalTensor<T> gt;
  gt.SetGlobalBuffer(ptr);
  gt.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
  return const_cast<__gm__ T*>(gt.GetPhyAddr());
}

// v27 Adaptive L2 Restraint (non-Cube MTP paths): bypass L2 when per-layer SSM state write
// volume >= 16 MiB (B * S * NV * sizeof(StateT) >= 1024, since 16384 elems/head):
//   - FP32 (S=4, NV=16): B >= 4 (MTP FP32 B=4 -4.2%, B=8 -8.5%, 0 L2 miss)
//   - BF16/FP16 (S=4, NV=16): B >= 8 (eliminates 59k+ L2 thrash on B=8, B=12 -2.2%; keeps B<=4 in L2)
template <typename StateT>
__aicore__ inline bool ShouldBypassL2Mtp(int32_t B, int32_t S, int32_t NV) {
  return (static_cast<int64_t>(B) * static_cast<int64_t>(S) * static_cast<int64_t>(NV) *
          static_cast<int64_t>(sizeof(StateT))) >= 1024LL;
}

struct MtpBatchMeta {
  int32_t rConv[32];
  int32_t wConv[32];
  int32_t rSsm[32];
  int32_t wSsm[32];
  int32_t acc[32];
  uint8_t valid[32];
};

// Phase-0 DCache-bypassing metadata loader overlapped with InitStaticParams!
// Issues readIdx/writeIdx/accepted MTE2 loads into kUbOutCache (EVENT_ID3) BEFORE
// InitStaticParams (which uses kUbZCache..kUbTwenty64 and EVENT_ID2 only), so all 6
// Phase-0 DMAs execute concurrently with zero extra latency. Enforces unified validity
// across conv/ssm indices, cache-slot bounds, and 1 <= accepted <= S.
__aicore__ inline void InitStaticParamsAndMeta(
    __gm__ bfloat16_t* normWGm,
    __gm__ float* aLogGm,
    __gm__ float* dtBiasGm,
    int32_t NV,
    __gm__ int32_t* readIdxGm,
    __gm__ int32_t* writeIdxGm,
    __gm__ int32_t* acceptedGm,
    int32_t B,
    int32_t S,
    int32_t stateIdxWidth,
    int32_t convCacheSlots,
    int32_t ssmCacheSlots,
    MtpBatchMeta& meta) {
  auto* rUb = reinterpret_cast<__ubuf__ int32_t*>(kUbOutCache);        // 256 B (64 int32)
  auto* wUb = reinterpret_cast<__ubuf__ int32_t*>(kUbOutCache + 256);  // 256 B (64 int32)
  auto* aUb = reinterpret_cast<__ubuf__ int32_t*>(kUbOutCache + 512);  // 128 B (32 int32)
  const uint32_t idxBytes = static_cast<uint32_t>(B * stateIdxWidth * 4);
  const uint32_t accBytes = static_cast<uint32_t>(B * 4);
  copy_gm_to_ubuf_align_b32(rUb, readIdxGm,  0, 1, idxBytes, 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(wUb, writeIdxGm, 0, 1, idxBytes, 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(aUb, acceptedGm, 0, 1, accBytes, 0, 0, 0, 0);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

  InitStaticParams(normWGm, aLogGm, dtBiasGm, NV);

  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
  const int64_t ssmScale = (stateIdxWidth == 2) ? 1LL : static_cast<int64_t>(S);
  for (int32_t b = 0; b < B; ++b) {
    const int32_t rc = rUb[b * stateIdxWidth];
    const int32_t wc = wUb[b * stateIdxWidth];
    const int32_t rs = rUb[b * stateIdxWidth + stateIdxWidth - 1];
    const int32_t ws = wUb[b * stateIdxWidth + stateIdxWidth - 1];
    const int32_t ac = aUb[b];
    meta.rConv[b] = rc;
    meta.wConv[b] = wc;
    meta.rSsm[b]  = rs;
    meta.wSsm[b]  = ws;
    meta.acc[b]   = ac;
    bool ok = (rc >= 0 && wc >= 0 && rc < convCacheSlots && wc < convCacheSlots &&
               rs >= 0 && ws >= 0 && ac >= 1 && ac <= S);
    if (ok) {
      const int64_t rCp = static_cast<int64_t>(rs) * ssmScale + static_cast<int64_t>(ac - 1);
      const int64_t wCpEnd = static_cast<int64_t>(ws) * ssmScale + static_cast<int64_t>(S - 1);
      if (rCp < 0 || rCp >= ssmCacheSlots || wCpEnd < 0 || wCpEnd >= ssmCacheSlots) {
        ok = false;
      }
    }
    meta.valid[b] = ok ? 1 : 0;
  }
  set_flag(PIPE_S, PIPE_V, EVENT_ID3);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
}

// Deterministic Wave 1A split shared identically between AIC and AIV!
//   - splitHk == NK: Clean 2-Wave (Wave 1 = ALL QKV+BA uncontended, Wave 2 = Z; NO Wave 1B barrier!)
//   - splitHk <  NK: 3-Wave Early-Wake (Wave 1A = hk < splitHk + BA, Wave 1B = hk >= splitHk, Wave 2 = Z)
__aicore__ inline uint32_t ComputeMtpSplitHk(
    uint32_t B, uint32_t NK, uint32_t aivActiveCores, bool isHeadBalanced) {
  if (NK <= 1U) {
    return NK;
  }
  if (isHeadBalanced) {
    // B=32 FP32 (NK=8, 48 cores): Clean 2-Wave uncontended QKV+BA + Balanced 32x11 + 16x10 Inline-Conv1d!
    // Keeps AIC MTE2 uncontended (40 us vs 69 us in 3-Wave) and eliminates Wave-1B Team-B stalls!
    if (B == 32U && NK == 8U && aivActiveCores == 48U) {
      return NK;
    }
    // Small/Mid HeadBalanced (B=1,2,8 BF16): Clean 2-Wave + Inline-Conv1d (ZERO SyncAllAiv!)
    return NK;
  }
  if (B <= 2U || (B == 8U && NK == 8U)) {
    return NK;
  }
  if (NK == 8U && aivActiveCores == 3U * B) {
    // B=16 (48 cores = 3 cores/batch): splitHk=2 wakes BOTH heavy 6-head cores (lc=0,1)
    // in ~6 us via 4-bank BN=128 AIC, then ALL 48 cores run 4 heads in parallel!
    return 2U;
  }
  return NK / 2U;
}

// ============================================================================
// Deterministic QKV+BA Sub-Wave Planner for MTP AIC Engines
//   Zero-split fast plans for canonical 35B TP=2 shapes (24 AIC cores):
//     - splitHk=2 Wave 1A (Q=16, K=16, V=32, BA=2): max 3 panels/core, 1 chunk/core!
//     - splitHk=2 Wave 1B (Q=48, K=48, V=96, BA=0): EXACTLY 8 panels/core, 1 chunk/core!
//     - splitHk=4 Wave 1A/1B (Q=32, K=32, V=64):    max 6 panels/core, 1 chunk/core!
// ============================================================================
struct MtpSubWavePlan {
  uint32_t segCount;
  uint32_t wStart[3];
  uint32_t dstCol[3];
  uint32_t cnt[3];
  uint32_t baStart;
  uint32_t baCnt;     // number of BA chunks (each baStep apart unless baContig > 1)
  uint32_t baStep;
  uint32_t baContig;  // >1 when contiguous BA panels are coalesced into 1 chunk!
};

__aicore__ inline void BuildMtpSubWavePlan(
    uint32_t aicIdx,
    uint32_t aicCoreNum,
    uint32_t nkHeads,
    uint32_t nvHeads,
    uint32_t hkBeg,
    uint32_t hkEnd,
    uint32_t baPanels,
    MtpSubWavePlan& plan) {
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

  // Fast Plan 0: Full 2-Wave QKV+BA (256 QKV + 2 BA across 24 cores -> max 11 panels, max 2 DualM64 chunks!)
  //   Cores  0..17: 11 QKV panels (0..197)
  //   Cores 18..22: 10 QKV panels (198..247)
  //   Core  23:      8 QKV panels (248..255, 1 chunk!) + 2 contiguous BA panels (1 chunk!)
  if (aicCoreNum == 24U && hkBeg == 0U && hkEnd == nkHeads && subTotal == 256U && baPanels == 2U) {
    plan.segCount = 1U;
    if (aicIdx < 18U) {
      const uint32_t s = aicIdx * 11U;
      plan.wStart[0] = s;
      plan.dstCol[0] = s * 16U;
      plan.cnt[0] = 11U;
    } else if (aicIdx < 23U) {
      const uint32_t s = 198U + (aicIdx - 18U) * 10U;
      plan.wStart[0] = s;
      plan.dstCol[0] = s * 16U;
      plan.cnt[0] = 10U;
    } else {
      plan.wStart[0] = 248U;
      plan.dstCol[0] = 248U * 16U;
      plan.cnt[0] = 8U;
      plan.baStart = 0U;
      plan.baCnt = 1U;
      plan.baContig = 2U;
    }
    return;
  }

  // Fast Plan 1: Wave 1A for splitHk=2 (66 panels across 24 cores -> max 3 panels/core, 0 splits!)
  if (aicCoreNum == 24U && qCnt == 16U && kCnt == 16U && vCnt == 32U && baPanels == 2U) {
    if (aicIdx < 6U) {
      const uint32_t s = (aicIdx * 16U) / 6U;
      const uint32_t e = ((aicIdx + 1U) * 16U) / 6U;
      plan.segCount = 1U;
      plan.wStart[0] = qWStart + s;
      plan.dstCol[0] = (qWStart + s) * 16U;
      plan.cnt[0] = e - s;
    } else if (aicIdx < 12U) {
      const uint32_t lc = aicIdx - 6U;
      const uint32_t s = (lc * 16U) / 6U;
      const uint32_t e = ((lc + 1U) * 16U) / 6U;
      plan.segCount = 1U;
      plan.wStart[0] = kWStart + s;
      plan.dstCol[0] = (kWStart + s) * 16U;
      plan.cnt[0] = e - s;
    } else if (aicIdx < 23U) {
      const uint32_t vc = aicIdx - 12U;
      const uint32_t s = (vc * 32U) / 11U;
      const uint32_t e = ((vc + 1U) * 32U) / 11U;
      plan.segCount = 1U;
      plan.wStart[0] = vWStart + s;
      plan.dstCol[0] = (vWStart + s) * 16U;
      plan.cnt[0] = e - s;
    } else {
      // Core 23: BOTH BA panels coalesced into ONE single 2-panel chunk!
      plan.baStart = 0U;
      plan.baCnt = 1U;
      plan.baContig = 2U;
    }
    return;
  }

  // Fast Plan 2: Wave 1B for splitHk=2 (192 panels across 24 cores -> EXACTLY 8 panels/core!)
  if (aicCoreNum == 24U && qCnt == 48U && kCnt == 48U && vCnt == 96U && baPanels == 0U) {
    plan.segCount = 1U;
    if (aicIdx < 6U) {
      const uint32_t wS = qWStart + aicIdx * 8U;
      plan.wStart[0] = wS;
      plan.dstCol[0] = wS * 16U;
      plan.cnt[0] = 8U;
    } else if (aicIdx < 12U) {
      const uint32_t wS = kWStart + (aicIdx - 6U) * 8U;
      plan.wStart[0] = wS;
      plan.dstCol[0] = wS * 16U;
      plan.cnt[0] = 8U;
    } else {
      const uint32_t wS = vWStart + (aicIdx - 12U) * 8U;
      plan.wStart[0] = wS;
      plan.dstCol[0] = wS * 16U;
      plan.cnt[0] = 8U;
    }
    return;
  }

  // Fast Plan 2B: Wave 1A for splitHk=3 (Q=24, K=24, V=48, BA=2 -> max 5 panels/core, 1 chunk/core!)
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

  // Fast Plan 2C: Wave 1B for splitHk=3 (Q=40, K=40, V=80 -> 6-7 panels/core, EXACTLY 1 chunk/core!)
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

  // Fast Plan 3: Wave 1A / 1B for splitHk=4 (Q=32, K=32, V=64 across 24 cores -> max 6 panels/core!)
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
        uint32_t vs = 0U, vn = 0U;
        if (vc < 6U) {
          vs = vc * 6U; vn = 6U;
        } else if (vc < 10U) {
          vs = 36U + (vc - 6U) * 5U; vn = 5U;
        } else if (vc == 10U) {
          vs = 56U; vn = 4U; plan.baStart = 0U; plan.baCnt = 1U;
        } else {
          vs = 60U; vn = 4U; plan.baStart = 1U; plan.baCnt = 1U;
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

  // General exact 3-segment partition
  if (subTotal > 0U) {
    const uint32_t discount = (baPanels > 0U && baPanels < aicCoreNum && subTotal >= 2U * aicCoreNum) ? 1U : 0U;
    const uint32_t effTotal = subTotal + discount * baPanels;
    const uint32_t effBase = effTotal / aicCoreNum;
    const uint32_t effRem = effTotal % aicCoreNum;
    uint32_t myStart = 0U, myCount = 0U, prefix = 0U;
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
    plan.baContig = 1U;
  }
}

// ============================================================================
// AIC CUBE ENGINE 1 (General K != 2048, M <= 64): Dual-ND (ND2NZ) InProj MatMul
//   Zero weight modification: consumes original PyTorch ND [N_qkvz,K] + [2*NV,K]!
//   Single contiguous zero-transpose LoadData(ifTranspose=false) per leaf!
// ============================================================================
template <uint32_t BM, uint32_t MaxPanels, uint32_t WeightBanks, uint32_t A1CapElems, uint32_t StageK = 256U>
class InProjNdMtpAicEngine {
 public:
  static constexpr uint32_t kStageK = StageK;
  static constexpr uint32_t kLeafK = 64;
  static constexpr uint32_t kLeafKWide = 128;
  static constexpr uint32_t kMaxBN = MaxPanels * 16;
  static constexpr uint32_t kAbBanks = 2;
  static constexpr uint32_t kLocBanks = 2;
  static constexpr uint32_t kMFractals = BM / 16;
  static constexpr bool kAllowWideLeaf = (BM * kLeafKWide * 2U * kAbBanks <= 65536U);

  static constexpr uint32_t kA1StageElems = BM * kStageK;
  static constexpr uint32_t kB1BankElems = kMaxBN * kStageK;
  static constexpr uint32_t kA2BankElems = BM * (kAllowWideLeaf ? kLeafKWide : kLeafK);
  static constexpr uint32_t kB2BankElems = kAllowWideLeaf ? (128U * kLeafKWide) : (kMaxBN * kLeafK);
  static constexpr uint32_t kLocBankElems = BM * kMaxBN;

  static_assert((A1CapElems + WeightBanks * kB1BankElems) * 2 <= 524288, "L1 capacity <= 512KB");
  static_assert(WeightBanks * kA1StageElems <= A1CapElems, "Staged A1 capacity");
  static_assert(kAbBanks * kA2BankElems * 2 <= 65536, "L0A capacity <= 64KB");
  static_assert(kAbBanks * kB2BankElems * 2 <= 65536, "L0B capacity <= 64KB");
  static_assert(kMaxBN * kLeafK <= kB2BankElems, "L0B covers kMaxBN * kLeafK");
  static_assert(kLocBanks * kLocBankElems * 4 <= 131072, "L0C capacity <= 128KB");

  __aicore__ inline InProjNdMtpAicEngine() {}

  __aicore__ __attribute__((noinline)) void Run(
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
      uint32_t splitHk,
      uint32_t convDim,
      uint32_t valueDim,
      uint32_t baStride,
      uint32_t aicCoreNum,
      bool skipWave2AivSignal = false) {
    M_ = totalM;
    K_ = kSize;
    baRows_ = 2U * nvHeads;
    numSegments_ = (K_ + kStageK - 1U) / kStageK;
    residentA_ = (static_cast<uint64_t>(BM) * static_cast<uint64_t>(K_) <= A1CapElems);
    curLocBank_ = 0U;
    leafCounter_ = 0U;
    a1NeedWait_ = false;
    curMOff_ = 0U;
    curM_ = 0U;

    const uint32_t aicIdx = static_cast<uint32_t>(GetBlockIdx());

    pipe_.InitBuffer(a1Buffer_, A1CapElems * sizeof(bfloat16_t));
    pipe_.InitBuffer(b1Buffer_, WeightBanks * kB1BankElems * sizeof(bfloat16_t));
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

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hiddenGmAddr), static_cast<uint64_t>(M_) * K_);
    wQkvzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzWeightGmAddr),
                             static_cast<uint64_t>(convDim + valueDim) * K_);
    wBaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(baWeightGmAddr),
                           static_cast<uint64_t>(baRows_) * K_);
    wQkvzGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    wBaGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    wsQkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsQkvGmAddr), static_cast<uint64_t>(M_) * convDim);
    wsZGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsZGmAddr), static_cast<uint64_t>(M_) * valueDim);
    wsBaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBaGmAddr), static_cast<uint64_t>(M_) * baStride);

    a1Ready_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
    for (uint32_t b = 0; b < WeightBanks; ++b) {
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

    const bool singleMTile = (M_ <= BM);
    if (singleMTile) {
      curMOff_ = 0U;
      curM_ = M_;
      if (residentA_) {
        LoadResidentA(0U, M_);
      }
    }

    const uint32_t pIdx = (aicCoreNum == 24U && aicIdx < 24U && M_ >= 64U) ? ((aicIdx * 7U) % 24U) : aicIdx;
    MtpSubWavePlan planA{}, planB{};
    BuildMtpSubWavePlan(pIdx, aicCoreNum, nkHeads, nvHeads, 0U, splitHk, baPanels, planA);
    BuildMtpSubWavePlan(pIdx, aicCoreNum, nkHeads, nvHeads, splitHk, nkHeads, 0U, planB);

    uint32_t zStart = 0U, myZPanels = 0U;
    if (aicIdx < aicCoreNum) {
      zStart = (pIdx * zPanels) / aicCoreNum;
      myZPanels = ((pIdx + 1U) * zPanels) / aicCoreNum - zStart;
    }

    if (planA.segCount > 0U || planA.baCnt > 0U) {
      for (uint32_t mOff = 0U; mOff < M_; mOff += BM) {
        if (!singleMTile) {
          if (mOff > 0U && residentA_) PipeBarrier<PIPE_ALL>();
          curMOff_ = mOff;
          curM_ = (M_ - mOff < BM) ? (M_ - mOff) : BM;
          if (residentA_) LoadResidentA(curMOff_, curM_);
        }
        for (uint32_t s = 0U; s < planA.segCount; ++s) {
          ComputePanelRange(false, planA.wStart[s], planA.cnt[s], wsQkvGm_, planA.dstCol[s], convDim, false);
        }
        for (uint32_t bi = 0U; bi < planA.baCnt; ++bi) {
          const uint32_t bp = planA.baStart + bi * planA.baStep;
          ComputePanelRange(true, bp, planA.baContig, wsBaGm_, bp * 16U, baStride, false);
        }
      }
    }
    const bool hasWave1B = (splitHk < nkHeads);
    CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave1ABar);
    bool wave1BPrefetched = false;
    bool wave2Prefetched = false;
    if (singleMTile) {
      if (hasWave1B && planB.segCount > 0U && planB.cnt[0] > 0U) {
        wave1BPrefetched = PrefetchFirstChunk(false, planB.wStart[0], planB.cnt[0]);
      } else if (!hasWave1B && myZPanels > 0U) {
        wave2Prefetched = PrefetchFirstChunk(false, convPanels + zStart, myZPanels);
      }
    }
    CrossCoreWaitFlag(kFlagAicWave1ABar);
    CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave1AReady);

    if (hasWave1B) {
      if (planB.segCount > 0U) {
        for (uint32_t mOff = 0U; mOff < M_; mOff += BM) {
          if (!singleMTile) {
            if (residentA_) PipeBarrier<PIPE_ALL>();
            curMOff_ = mOff;
            curM_ = (M_ - mOff < BM) ? (M_ - mOff) : BM;
            if (residentA_) LoadResidentA(curMOff_, curM_);
          }
          for (uint32_t s = 0U; s < planB.segCount; ++s) {
            ComputePanelRange(false, planB.wStart[s], planB.cnt[s], wsQkvGm_, planB.dstCol[s], convDim,
                              (singleMTile && s == 0U && wave1BPrefetched));
          }
        }
      }
      CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave1BBar);
      if (singleMTile && myZPanels > 0U) {
        wave2Prefetched = PrefetchFirstChunk(false, convPanels + zStart, myZPanels);
      }
      CrossCoreWaitFlag(kFlagAicWave1BBar);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave1BReady);
    }

    if (myZPanels > 0U) {
      for (uint32_t mOff = 0U; mOff < M_; mOff += BM) {
        if (!singleMTile) {
          if (residentA_) PipeBarrier<PIPE_ALL>();
          curMOff_ = mOff;
          curM_ = (M_ - mOff < BM) ? (M_ - mOff) : BM;
          if (residentA_) LoadResidentA(curMOff_, curM_);
        }
        ComputePanelRange(false, convPanels + zStart, myZPanels, wsZGm_, zStart * 16U, valueDim,
                          (singleMTile && wave2Prefetched));
      }
    }
    CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave2Bar);
    CrossCoreWaitFlag(kFlagAicWave2Bar);
    if (!skipWave2AivSignal) {
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave2Ready);
    }

    if (a1NeedWait_) {
      WaitFlag<HardEvent::MTE2_MTE1>(a1Ready_);
    }
    for (uint32_t b = 0; b < WeightBanks; ++b) {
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
  __aicore__ inline void LoadResidentA(uint32_t mOff, uint32_t mRows) {
    if (a1NeedWait_) {
      WaitFlag<HardEvent::MTE2_MTE1>(a1Ready_);
      a1NeedWait_ = false;
    }
    Nd2NzParams copyA{};
    copyA.ndNum = 1;
    copyA.nValue = static_cast<uint16_t>(mRows);
    copyA.dValue = static_cast<uint16_t>(K_);
    copyA.srcDValue = static_cast<uint16_t>(K_);
    copyA.dstNzC0Stride = static_cast<uint16_t>(BM);
    copyA.dstNzNStride = 1;
    DataCopy(a1_, xGm_[static_cast<uint64_t>(mOff) * K_], copyA);
    SetFlag<HardEvent::MTE2_MTE1>(a1Ready_);
    a1NeedWait_ = true;
  }

  __aicore__ inline void CopyStage(uint32_t bank, bool isBa, uint32_t pStart, uint32_t P, uint32_t seg) {
    const uint32_t kOff = seg * kStageK;
    const uint32_t segK = (K_ - kOff < kStageK) ? (K_ - kOff) : kStageK;
    if (!residentA_) {
      Nd2NzParams copyA{};
      copyA.ndNum = 1;
      copyA.nValue = static_cast<uint16_t>(curM_);
      copyA.dValue = static_cast<uint16_t>(segK);
      copyA.srcDValue = static_cast<uint16_t>(K_);
      copyA.dstNzC0Stride = static_cast<uint16_t>(BM);
      copyA.dstNzNStride = 1;
      DataCopy(a1_[bank * kA1StageElems], xGm_[static_cast<uint64_t>(curMOff_) * K_ + kOff], copyA);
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

  __aicore__ inline bool PrefetchFirstChunk(bool isBa, uint32_t rangeStartPanel, uint32_t rangePanels) {
    if (rangePanels == 0U) return false;
    const uint32_t chunkP = (rangePanels > MaxPanels) ? MaxPanels : rangePanels;
    const uint32_t prefDepth = (numSegments_ < WeightBanks) ? numSegments_ : WeightBanks;
    for (uint32_t s = 0U; s < prefDepth; ++s) {
      WaitFlag<HardEvent::MTE1_MTE2>(bFree_[s]);
      CopyStage(s, isBa, rangeStartPanel, chunkP, s);
      SetFlag<HardEvent::MTE2_MTE1>(bReady_[s]);
    }
    return true;
  }

  __aicore__ inline void ComputePanelChunk(bool isBa, uint32_t pStart, uint32_t P,
                                           const GlobalTensor<bfloat16_t>& dstGm,
                                           uint32_t dstColStart, uint32_t dstRowStride,
                                           bool alreadyPrefetched) {
    if (!alreadyPrefetched) {
      const uint32_t prefDepth = (numSegments_ < WeightBanks) ? numSegments_ : WeightBanks;
      for (uint32_t s = 0; s < prefDepth; ++s) {
        WaitFlag<HardEvent::MTE1_MTE2>(bFree_[s]);
        CopyStage(s, isBa, pStart, P, s);
        SetFlag<HardEvent::MTE2_MTE1>(bReady_[s]);
      }
    }
    if (a1NeedWait_) {
      WaitFlag<HardEvent::MTE2_MTE1>(a1Ready_);
      a1NeedWait_ = false;
    }

    const uint32_t locBank = curLocBank_;
    auto acc = cBuf_[locBank * kLocBankElems];
    const uint32_t bnCols = P * 16U;

    for (uint32_t seg = 0; seg < numSegments_; ++seg) {
      const uint32_t bank = seg % WeightBanks;
      const uint32_t kOff = seg * kStageK;
      const uint32_t segK = (K_ - kOff < kStageK) ? (K_ - kOff) : kStageK;
      const uint32_t leafK = (kAllowWideLeaf && P <= 8U && (segK % kLeafKWide) == 0U) ? kLeafKWide : kLeafK;
      const uint32_t innerCount = segK / leafK;

      WaitFlag<HardEvent::MTE2_MTE1>(bReady_[bank]);

      LoadData2DParams loadA{};
      loadA.repeatTimes = static_cast<uint8_t>(leafK / 16U);
      loadA.srcStride = kMFractals;
      loadA.dstGap = 0;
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
#pragma unroll
        for (uint32_t mt = 0; mt < kMFractals; ++mt) {
          LoadData(aTile[mt * (leafK / 16U) * 256U], a1_[aBase + mt * 256U], loadA);
        }
        const uint32_t bBase = bank * kB1BankElems + inner * leafK * P * 16U;
        LoadData(bTile, b1_[bBase], loadB);
        SetFlag<HardEvent::MTE1_M>(abReady_[abBank]);

        if (inner + 1U == innerCount) {
          SetFlag<HardEvent::MTE1_MTE2>(bFree_[bank]);
          const uint32_t nextSeg = seg + WeightBanks;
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
        mm.m = BM;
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
    store.mSize = static_cast<uint16_t>(curM_);
    store.srcStride = static_cast<uint16_t>(BM);
    store.dstStride = dstRowStride;
    store.ndNum = 1;
    store.quantPre = QuantMode_t::F322BF16;
    store.unitFlag = 0;
    const uint64_t dstOff = static_cast<uint64_t>(curMOff_) * dstRowStride + dstColStart;
    Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(dstGm[dstOff], acc, store);
    SetFlag<HardEvent::FIX_M>(locFree_[locBank]);
    curLocBank_ ^= 1U;
  }

  __aicore__ inline void ComputePanelRange(bool isBa, uint32_t rangeStartPanel, uint32_t rangePanels,
                                           const GlobalTensor<bfloat16_t>& dstGm,
                                           uint32_t dstColOffset, uint32_t dstRowStride,
                                           bool firstChunkPrefetched = false) {
    uint32_t done = 0U;
    while (done < rangePanels) {
      const uint32_t rem = rangePanels - done;
      const uint32_t chunkP = (rem > MaxPanels) ? MaxPanels : rem;
      ComputePanelChunk(isBa, rangeStartPanel + done, chunkP, dstGm,
                        dstColOffset + done * 16U, dstRowStride,
                        (done == 0U && firstChunkPrefetched));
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

  event_t bReady_[WeightBanks], bFree_[WeightBanks];
  event_t abReady_[kAbBanks], abFree_[kAbBanks];
  event_t locReady_[kLocBanks], locFree_[kLocBanks];
  event_t a1Ready_;

  uint32_t M_ = 0;
  uint32_t K_ = 0;
  uint32_t baRows_ = 0;
  uint32_t numSegments_ = 0;
  uint32_t curLocBank_ = 0;
  uint32_t leafCounter_ = 0;
  uint32_t curMOff_ = 0;
  uint32_t curM_ = 0;
  bool residentA_ = false;
  bool a1NeedWait_ = false;
};

// ============================================================================
// AIC FAST-PATH ENGINE FOR MTP (K == 2048, M <= 32):
//   Proven 3-Bank x 128 KiB (2-Panel) Full-Row ND2NZ + Fast-Start + L2 Coalescing!
//   Uses (aicIdx*7)%24 HBM bank swizzle to avoid channel pileup on 24 MiB ND weights.
// ============================================================================
template <uint32_t MAlign>
class InProjNdMtpFullLeafK2048Engine {
 public:
  static constexpr uint32_t kK = 2048;
  static constexpr uint32_t kPanelElems = 16U * kK;
  static constexpr uint32_t kBankElems = 2U * kPanelElems;
  static constexpr uint32_t kWeightBanks = 3;
  static constexpr uint32_t kAbBanks = 2;
  static constexpr uint32_t kLocBanks = 2;
  static constexpr uint32_t kMaxFixPanels = 16;
  static constexpr uint32_t kLeafK = (MAlign == 16U) ? 1024U : 512U;
  static constexpr uint32_t kLeaves = kK / kLeafK;
  static constexpr uint32_t kA1Elems = MAlign * kK;
  static constexpr uint32_t kA2TotalElems = (MAlign == 16U) ? (16U * kK) : (kAbBanks * MAlign * kLeafK);
  static constexpr uint32_t kB2LeafElems = 16U * kLeafK;
  static constexpr uint32_t kB2BankElems = 16384U;
  static constexpr uint32_t kPanelLocElems = MAlign * 16U;
  static constexpr uint32_t kLocBankElems = kMaxFixPanels * kPanelLocElems;

  static_assert((kA1Elems + kWeightBanks * kBankElems) * 2 <= 524288, "L1 <= 512KB");
  static_assert(kA2TotalElems * 2 <= 65536, "L0A <= 64KB");
  static_assert(kAbBanks * kB2BankElems * 2 <= 65536, "L0B <= 64KB");
  static_assert(kLocBanks * kLocBankElems * 4 <= 131072, "L0C <= 128KB");

  __aicore__ inline InProjNdMtpFullLeafK2048Engine() {}

  __aicore__ __attribute__((noinline)) void Run(
      GM_ADDR hiddenGmAddr,
      GM_ADDR qkvzWeightGmAddr,
      GM_ADDR baWeightGmAddr,
      GM_ADDR wsQkvGmAddr,
      GM_ADDR wsZGmAddr,
      GM_ADDR wsBaGmAddr,
      uint32_t totalM,
      uint32_t nkHeads,
      uint32_t nvHeads,
      uint32_t splitHk,
      uint32_t convDim,
      uint32_t valueDim,
      uint32_t baStride,
      uint32_t aicCoreNum,
      bool skipWave2AivSignal = false) {
    M_ = totalM;
    convDim_ = convDim;
    valueDim_ = valueDim;
    baStride_ = baStride;
    baRows_ = 2U * nvHeads;
    curLocBank_ = 0U;
    leafCounter_ = 0U;
    a2Loaded_ = false;

    const uint32_t aicIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t pIdx = (MAlign >= 32U && aicCoreNum == 24U && aicIdx < 24U) ? ((aicIdx * 7U) % 24U) : aicIdx;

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

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hiddenGmAddr), static_cast<uint64_t>(M_) * kK);
    wQkvzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzWeightGmAddr),
                             static_cast<uint64_t>(convDim + valueDim) * kK);
    wBaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(baWeightGmAddr),
                           static_cast<uint64_t>(baRows_) * kK);
    wQkvzGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    wBaGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    wsQkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsQkvGmAddr), static_cast<uint64_t>(M_) * convDim);
    wsZGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsZGmAddr), static_cast<uint64_t>(M_) * valueDim);
    wsBaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBaGmAddr), static_cast<uint64_t>(M_) * baStride);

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

    if (aicIdx < aicCoreNum) {
      Nd2NzParams copyA{};
      copyA.ndNum = 1;
      copyA.nValue = static_cast<uint16_t>(M_);
      copyA.dValue = kK;
      copyA.srcDValue = kK;
      copyA.dstNzC0Stride = static_cast<uint16_t>(MAlign);
      copyA.dstNzNStride = 1;
      DataCopy(a1_, xGm_, copyA);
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

    loadB_.repeatTimes = static_cast<uint8_t>(kLeafK / 16U);
    loadB_.srcStride = 1;
    loadB_.dstGap = 0;
    loadB_.ifTranspose = false;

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

    storeBase_.mSize = static_cast<uint16_t>(M_);
    storeBase_.srcStride = static_cast<uint16_t>(MAlign);
    storeBase_.ndNum = 1;
    storeBase_.quantPre = QuantMode_t::F322BF16;
    storeBase_.unitFlag = 0;

    MtpSubWavePlan planA{}, planB{};
    BuildMtpSubWavePlan(pIdx, aicCoreNum, nkHeads, nvHeads, 0U, splitHk, baPanels, planA);
    BuildMtpSubWavePlan(pIdx, aicCoreNum, nkHeads, nvHeads, splitHk, nkHeads, 0U, planB);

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

    const bool hasWave1B = (splitHk < nkHeads);
    CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave1ABar);
    bool wave1BPrefetched = false;
    bool wave2Prefetched = false;
    if (hasWave1B) {
      wave1BPrefetched =
          (planB.segCount > 0U && planB.cnt[0] > 0U) && PrefetchFirstChunk(false, planB.wStart[0], planB.cnt[0]);
    } else if (nZ > 0U) {
      wave2Prefetched = PrefetchFirstChunk(false, convPanels + zStart, nZ);
    }
    CrossCoreWaitFlag(kFlagAicWave1ABar);
    CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave1AReady);

    if (hasWave1B) {
      for (uint32_t s = 0U; s < planB.segCount; ++s) {
        RunContiguousRange(false, planB.wStart[s], planB.cnt[s], wsQkvGm_, planB.dstCol[s], convDim_,
                           (s == 0U && wave1BPrefetched), false, false, 0U);
      }
      CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave1BBar);
      if (nZ > 0U) {
        wave2Prefetched = PrefetchFirstChunk(false, convPanels + zStart, nZ);
      }
      CrossCoreWaitFlag(kFlagAicWave1BBar);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave1BReady);
    }

    if (nZ > 0U) {
      RunContiguousRange(false, convPanels + zStart, nZ, wsZGm_, zStart * 16U, valueDim_,
                         wave2Prefetched, false, false, 0U);
    }
    CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave2Bar);
    CrossCoreWaitFlag(kFlagAicWave2Bar);
    if (!skipWave2AivSignal) {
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
    if (totalCount == 0U) return false;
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

  uint32_t M_ = 0;
  uint32_t convDim_ = 0;
  uint32_t valueDim_ = 0;
  uint32_t baStride_ = 0;
  uint32_t baRows_ = 0;
  uint32_t curLocBank_ = 0;
  uint32_t leafCounter_ = 0;
  bool a2Loaded_ = false;
};

// ============================================================================
// AIC WIDE-N=32 FULL-K ENGINE FOR MTP (K == 2048, 32 < M <= 64, e.g. B=12,16 S=4):
//   - Full X[64, 2048] resident in L1 (256 KiB, loaded ONCE!)
//   - 2-bank x 2-panel (128 KiB) FULL-ROW dValue=2048 ND2NZ bursts (256 KiB -> L1=512 KiB exact!)
//   - Eliminates 8x K-slicing (dValue=256) strided HBM reads AND uses 1 single zero-transpose
//     LoadData(repeatTimes=32, ifTranspose=false) per leaf for Mmad(64, 32, 256)!
// ============================================================================
class InProjNdMtpWideK2048M64Engine {
 public:
  static constexpr uint32_t kMAlign = 64;
  static constexpr uint32_t kMFractals = 4;
  static constexpr uint32_t kK = 2048;
  static constexpr uint32_t kPanelElems = 16U * kK;          // 64 KiB
  static constexpr uint32_t kBankElems = 2U * kPanelElems;   // 128 KiB
  static constexpr uint32_t kWeightBanks = 2;                // 256 KiB
  static constexpr uint32_t kAbBanks = 2;
  static constexpr uint32_t kLocBanks = 2;
  static constexpr uint32_t kMaxFixPanels = 12;              // 192 cols per Fixpipe (1 chunk for 11-panel Wave 1!)
  static constexpr uint32_t kLeafK = 256;
  static constexpr uint32_t kLeaves = kK / kLeafK;           // 8
  static constexpr uint32_t kA1Elems = kMAlign * kK;         // 256 KiB
  static constexpr uint32_t kA2BankElems = kMAlign * kLeafK; // 32 KiB
  static constexpr uint32_t kB2BankElems = 32U * kLeafK;     // 16 KiB (N=32!)
  static constexpr uint32_t kPanelLocElems = kMAlign * 16U;  // 4 KiB
  static constexpr uint32_t kLocBankElems = kMaxFixPanels * kPanelLocElems;  // 48 KiB (2*48 = 96 KiB <= 128 KiB!)

  static_assert((kA1Elems + kWeightBanks * kBankElems) * 2 <= 524288, "WideM64 L1 <= 512KB");
  static_assert((kAbBanks * kA2BankElems) * 2 <= 65536, "WideM64 L0A <= 64KB");
  static_assert((kAbBanks * kB2BankElems) * 2 <= 65536, "WideM64 L0B <= 64KB");
  static_assert((kLocBanks * kLocBankElems) * 4 <= 131072, "WideM64 L0C <= 128KB");

  __aicore__ inline InProjNdMtpWideK2048M64Engine() {}

  __aicore__ __attribute__((noinline)) void Run(
      GM_ADDR hiddenGmAddr,
      GM_ADDR qkvzWeightGmAddr,
      GM_ADDR baWeightGmAddr,
      GM_ADDR wsQkvGmAddr,
      GM_ADDR wsZGmAddr,
      GM_ADDR wsBaGmAddr,
      uint32_t totalM,
      uint32_t nkHeads,
      uint32_t nvHeads,
      uint32_t splitHk,
      uint32_t convDim,
      uint32_t valueDim,
      uint32_t baStride,
      uint32_t aicCoreNum,
      bool skipWave2AivSignal = false) {
    M_ = totalM;
    convDim_ = convDim;
    valueDim_ = valueDim;
    baStride_ = baStride;
    baRows_ = 2U * nvHeads;
    curLocBank_ = 0U;
    leafCounter_ = 0U;

    const uint32_t aicIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t pIdx = (aicCoreNum == 24U && aicIdx < 24U) ? ((aicIdx * 7U) % 24U) : aicIdx;

    pipe_.InitBuffer(a1Buffer_, kA1Elems * sizeof(bfloat16_t));
    pipe_.InitBuffer(b1Buffer_, kWeightBanks * kBankElems * sizeof(bfloat16_t));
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

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hiddenGmAddr), static_cast<uint64_t>(M_) * kK);
    wQkvzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzWeightGmAddr),
                             static_cast<uint64_t>(convDim + valueDim) * kK);
    wBaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(baWeightGmAddr),
                           static_cast<uint64_t>(baRows_) * kK);
    wQkvzGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    wBaGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    wsQkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsQkvGmAddr), static_cast<uint64_t>(M_) * convDim);
    wsZGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsZGmAddr), static_cast<uint64_t>(M_) * valueDim);
    wsBaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBaGmAddr), static_cast<uint64_t>(M_) * baStride);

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

    if (aicIdx < aicCoreNum) {
      Nd2NzParams copyA{};
      copyA.ndNum = 1;
      copyA.nValue = static_cast<uint16_t>(M_);
      copyA.dValue = kK;
      copyA.srcDValue = kK;
      copyA.dstNzC0Stride = static_cast<uint16_t>(kMAlign);
      copyA.dstNzNStride = 1;
      DataCopy(a1_, xGm_, copyA);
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

    loadA_.repeatTimes = static_cast<uint8_t>(kLeafK / 16U);  // 16
    loadA_.srcStride = kMFractals;
    loadA_.dstGap = 0;
    loadA_.ifTranspose = false;

    loadB1_.repeatTimes = static_cast<uint8_t>(kLeafK / 16U);       // 16 fractals
    loadB1_.srcStride = 1;
    loadB1_.dstGap = 0;
    loadB1_.ifTranspose = false;

    loadB2_.repeatTimes = static_cast<uint8_t>((kLeafK / 16U) * 2U); // 32 fractals contiguous!
    loadB2_.srcStride = 1;
    loadB2_.dstGap = 0;
    loadB2_.ifTranspose = false;

    mm1Init_.m = kMAlign; mm1Init_.n = 16U; mm1Init_.k = kLeafK;
    mm1Init_.cmatrixInitVal = true; mm1Init_.unitFlag = 0;
    mm1Accum_ = mm1Init_; mm1Accum_.cmatrixInitVal = false;

    mm2Init_.m = kMAlign; mm2Init_.n = 32U; mm2Init_.k = kLeafK;
    mm2Init_.cmatrixInitVal = true; mm2Init_.unitFlag = 0;
    mm2Accum_ = mm2Init_; mm2Accum_.cmatrixInitVal = false;

    storeBase_.mSize = static_cast<uint16_t>(M_);
    storeBase_.srcStride = static_cast<uint16_t>(kMAlign);
    storeBase_.ndNum = 1;
    storeBase_.quantPre = QuantMode_t::F322BF16;
    storeBase_.unitFlag = 0;

    MtpSubWavePlan planA{}, planB{};
    BuildMtpSubWavePlan(pIdx, aicCoreNum, nkHeads, nvHeads, 0U, splitHk, baPanels, planA);
    BuildMtpSubWavePlan(pIdx, aicCoreNum, nkHeads, nvHeads, splitHk, nkHeads, 0U, planB);

    uint32_t zStart = 0U, nZ = 0U;
    if (aicIdx < aicCoreNum) {
      zStart = (pIdx * zPanels) / aicCoreNum;
      nZ = ((pIdx + 1U) * zPanels) / aicCoreNum - zStart;
    }

    for (uint32_t s = 0U; s < planA.segCount; ++s) {
      RunContiguousRange(false, planA.wStart[s], planA.cnt[s], wsQkvGm_, planA.dstCol[s], convDim_, false);
    }
    for (uint32_t bi = 0U; bi < planA.baCnt; ++bi) {
      const uint32_t bp = planA.baStart + bi * planA.baStep;
      RunContiguousRange(true, bp, planA.baContig, wsBaGm_, bp * 16U, baStride_, false);
    }

    const bool hasWave1B = (splitHk < nkHeads);
    CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave1ABar);
    bool wave1BPrefetched = false;
    bool wave2Prefetched = false;
    if (hasWave1B) {
      wave1BPrefetched =
          (planB.segCount > 0U && planB.cnt[0] > 0U) && PrefetchFirstChunk(false, planB.wStart[0], planB.cnt[0]);
    } else if (nZ > 0U) {
      wave2Prefetched = PrefetchFirstChunk(false, convPanels + zStart, nZ);
    }
    CrossCoreWaitFlag(kFlagAicWave1ABar);
    CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave1AReady);

    if (hasWave1B) {
      for (uint32_t s = 0U; s < planB.segCount; ++s) {
        RunContiguousRange(false, planB.wStart[s], planB.cnt[s], wsQkvGm_, planB.dstCol[s], convDim_,
                           (s == 0U && wave1BPrefetched));
      }
      CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave1BBar);
      if (nZ > 0U) {
        wave2Prefetched = PrefetchFirstChunk(false, convPanels + zStart, nZ);
      }
      CrossCoreWaitFlag(kFlagAicWave1BBar);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave1BReady);
    }

    if (nZ > 0U) {
      RunContiguousRange(false, convPanels + zStart, nZ, wsZGm_, zStart * 16U, valueDim_, wave2Prefetched);
    }
    CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave2Bar);
    CrossCoreWaitFlag(kFlagAicWave2Bar);
    if (!skipWave2AivSignal) {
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

  __aicore__ inline static uint32_t CalcFastStartSlots(uint32_t chunkP, uint32_t* slotOff, uint32_t* slotCnt) {
    if (chunkP == 0U) return 0U;
    uint32_t n = 0U;
    uint32_t off = 0U;
    if (chunkP >= 3U && ((chunkP & 1U) == 1U)) {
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

  __aicore__ inline bool PrefetchFirstChunk(bool isBa, uint32_t wStart, uint32_t totalCount) {
    if (totalCount == 0U) return false;
    const uint32_t firstChunk = (totalCount > kMaxFixPanels) ? kMaxFixPanels : totalCount;
    uint32_t slotOff[8], slotCnt[8];
    const uint32_t numSlots = CalcFastStartSlots(firstChunk, slotOff, slotCnt);
    const uint32_t pref = (numSlots < kWeightBanks) ? numSlots : kWeightBanks;
    for (uint32_t s = 0U; s < pref; ++s) {
      WaitFlag<HardEvent::MTE1_MTE2>(bFree_[s]);
      LoadWeightPanels(s, isBa, wStart + slotOff[s], slotCnt[s]);
      SetFlag<HardEvent::MTE2_MTE1>(bReady_[s]);
    }
    return true;
  }

  __aicore__ inline void ComputeSlotIntoLoc(uint32_t bank, uint32_t slotCnt, uint32_t locOffElems,
                                            uint32_t nextCnt, bool nextIsBa, uint32_t nextWeightPanel) {
    WaitFlag<HardEvent::MTE2_MTE1>(bReady_[bank]);

    auto acc = cBuf_[locOffElems];
    const uint32_t b1Base = bank * kBankElems;
    constexpr uint32_t kA2RowElems = (kLeafK / 16U) * 256U;
    const uint32_t bLeafElems = slotCnt * 16U * kLeafK;  // 8,192 (slotCnt=2) or 4,096 (slotCnt=1)

    for (uint32_t leaf = 0U; leaf < kLeaves; ++leaf) {
      const uint32_t ab = (leafCounter_++) & 1U;
      WaitFlag<HardEvent::M_MTE1>(abFree_[ab]);
      auto aTile = a2_[ab * kA2BankElems];
      auto bTile = b2_[ab * kB2BankElems];
      const uint32_t aOff = leaf * kA2BankElems;
#pragma unroll
      for (uint32_t mt = 0U; mt < kMFractals; ++mt) {
        LoadData(aTile[mt * kA2RowElems], a1_[aOff + mt * 256U], loadA_);
      }
      LoadData(bTile, b1_[b1Base + leaf * bLeafElems], (slotCnt == 2U) ? loadB2_ : loadB1_);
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
      if (slotCnt == 2U) {
        Mmad(acc, aTile, bTile, (leaf == 0U) ? mm2Init_ : mm2Accum_);
      } else {
        Mmad(acc, aTile, bTile, (leaf == 0U) ? mm1Init_ : mm1Accum_);
      }
      if (leaf + 1U < kLeaves) {
        PipeBarrier<PIPE_M>();
      }
      SetFlag<HardEvent::M_MTE1>(abFree_[ab]);
    }
  }

  __aicore__ __attribute__((noinline)) void RunContiguousRange(
      bool isBa, uint32_t wStartPanel, uint32_t totalCount,
      const GlobalTensor<bfloat16_t>& dstGm,
      uint32_t dstColStart, uint32_t dstStride,
      bool firstChunkPrefetched) {
    uint32_t done = 0U;
    while (done < totalCount) {
      const uint32_t rem = totalCount - done;
      const uint32_t chunkP = (rem > kMaxFixPanels) ? kMaxFixPanels : rem;
      const uint32_t chunkWStart = wStartPanel + done;
      uint32_t slotOff[8], slotCnt[8];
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
        const uint32_t bank = s & 1U;
        uint32_t nextCnt = 0U;
        uint32_t nextWp = 0U;
        if (s + kWeightBanks < numSlots) {
          const uint32_t ns = s + kWeightBanks;
          nextWp = chunkWStart + slotOff[ns];
          nextCnt = slotCnt[ns];
        }
        ComputeSlotIntoLoc(bank, slotCnt[s], locBase + slotOff[s] * kPanelLocElems, nextCnt, isBa, nextWp);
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

  Nd2NzParams copyB1_{}, copyB2_{};
  LoadData2DParams loadA_{}, loadB1_{}, loadB2_{};
  MmadParams mm1Init_{}, mm1Accum_{}, mm2Init_{}, mm2Accum_{};
  FixpipeParamsV220 storeBase_{};

  uint32_t M_ = 0;
  uint32_t convDim_ = 0;
  uint32_t valueDim_ = 0;
  uint32_t baStride_ = 0;
  uint32_t baRows_ = 0;
  uint32_t curLocBank_ = 0;
  uint32_t leafCounter_ = 0;
};

// ============================================================================
// AIC DUAL-M64 ENGINE FOR MTP (M > 64, ALL K: e.g. B=32 S=4 -> M=128): Dual-ND
//   Uses StageK=512 (1 KiB per row) for 2x longer ND2NZ bursts on K=4096!
// ============================================================================
template <uint32_t StageK = 512U, uint32_t WeightBanks = 2U>
class InProjNdMtpAicDualM64Engine {
 public:
  static constexpr uint32_t kBM = 64;
  static constexpr uint32_t kMFractals = kBM / 16;
  static constexpr uint32_t kStageK = StageK;
  static constexpr uint32_t kLeafK = 128;
  static constexpr uint32_t kMaxPanels = 8;
  static constexpr uint32_t kMaxBN = kMaxPanels * 16;
  static constexpr uint32_t kWeightBanks = WeightBanks;
  static constexpr uint32_t kAbBanks = 2;
  static constexpr uint32_t kLocPairs = 2;

  static constexpr uint32_t kA1HalfElems = kBM * kStageK;
  static constexpr uint32_t kA1BankElems = 2U * kA1HalfElems;
  static constexpr uint32_t kB1BankElems = kMaxBN * kStageK;
  static constexpr uint32_t kA2TileElems = kBM * kLeafK;
  static constexpr uint32_t kB2BankElems = kMaxBN * kLeafK;
  static constexpr uint32_t kLocTileElems = kBM * kMaxBN;

  static_assert((kWeightBanks * (kA1BankElems + kB1BankElems)) * 2 <= 524288, "DualM64 L1 <= 512KB");
  static_assert((kAbBanks * 2U * kA2TileElems) * 2 <= 65536, "DualM64 L0A <= 64KB");
  static_assert((kAbBanks * kB2BankElems) * 2 <= 65536, "DualM64 L0B <= 64KB");
  static_assert((kLocPairs * 2U * kLocTileElems) * 4 <= 131072, "DualM64 L0C <= 128KB");

  __aicore__ inline InProjNdMtpAicDualM64Engine() {}

  __aicore__ __attribute__((noinline)) void Run(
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
      uint32_t splitHk,
      uint32_t convDim,
      uint32_t valueDim,
      uint32_t baStride,
      uint32_t aicCoreNum,
      bool skipWave2AivSignal = false,
      uint32_t phaseMode = 0U) {
    M_ = totalM;
    K_ = kSize;
    baRows_ = 2U * nvHeads;
    numSegments_ = (K_ + kStageK - 1U) / kStageK;
    curLocPair_ = 0U;
    leafCounter_ = 0U;

    const uint32_t aicIdx = static_cast<uint32_t>(GetBlockIdx());

    pipe_.InitBuffer(a1Buffer_, kWeightBanks * kA1BankElems * sizeof(bfloat16_t));
    pipe_.InitBuffer(b1Buffer_, kWeightBanks * kB1BankElems * sizeof(bfloat16_t));
    pipe_.InitBuffer(a2Buffer_, kAbBanks * 2U * kA2TileElems * sizeof(bfloat16_t));
    pipe_.InitBuffer(b2Buffer_, kAbBanks * kB2BankElems * sizeof(bfloat16_t));
    pipe_.InitBuffer(cBuffer_, kLocPairs * 2U * kLocTileElems * sizeof(float));

    a1_ = a1Buffer_.Get<bfloat16_t>();
    b1_ = b1Buffer_.Get<bfloat16_t>();
    a2_ = a2Buffer_.Get<bfloat16_t>();
    b2_ = b2Buffer_.Get<bfloat16_t>();
    cBuf_ = cBuffer_.Get<float>();

    const uint32_t convPanels = convDim / 16U;
    const uint32_t zPanels = valueDim / 16U;
    const uint32_t baPanels = (2U * nvHeads + 15U) / 16U;

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hiddenGmAddr), static_cast<uint64_t>(M_) * K_);
    wQkvzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzWeightGmAddr),
                             static_cast<uint64_t>(convDim + valueDim) * K_);
    wBaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(baWeightGmAddr),
                           static_cast<uint64_t>(baRows_) * K_);
    wQkvzGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    wBaGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    wsQkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsQkvGmAddr), static_cast<uint64_t>(M_) * convDim);
    wsZGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsZGmAddr), static_cast<uint64_t>(M_) * valueDim);
    wsBaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBaGmAddr), static_cast<uint64_t>(M_) * baStride);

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
    for (uint32_t b = 0; b < kLocPairs; ++b) {
      locReady_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_FIX>());
      locFree_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::FIX_M>());
      SetFlag<HardEvent::FIX_M>(locFree_[b]);
    }

    loadA_.repeatTimes = kLeafK / 16U;
    loadA_.srcStride = kMFractals;
    loadA_.dstGap = 0;
    loadA_.ifTranspose = false;

    const uint32_t pIdx = (aicCoreNum == 24U && aicIdx < 24U && M_ >= 64U) ? ((aicIdx * 7U) % 24U) : aicIdx;
    MtpSubWavePlan planA{}, planB{};
    BuildMtpSubWavePlan(pIdx, aicCoreNum, nkHeads, nvHeads, 0U, splitHk, baPanels, planA);
    BuildMtpSubWavePlan(pIdx, aicCoreNum, nkHeads, nvHeads, splitHk, nkHeads, 0U, planB);

    uint32_t zStart = 0U, myZPanels = 0U;
    if (aicIdx < aicCoreNum) {
      zStart = (pIdx * zPanels) / aicCoreNum;
      myZPanels = ((pIdx + 1U) * zPanels) / aicCoreNum - zStart;
    }
    const bool singleMPair = (M_ <= 2U * kBM);
    if (singleMPair) {
      mPairOff_ = 0U;
      mRows0_ = (M_ < kBM) ? M_ : kBM;
      mRows1_ = (M_ > kBM) ? (M_ - kBM) : 0U;
    }

    const bool hasWave1B = (splitHk < nkHeads);
    bool wave1BPrefetched = false;
    bool wave2Prefetched = false;
    if (phaseMode != 2U) {
      if (planA.segCount > 0U || planA.baCnt > 0U) {
        for (uint32_t mPairOff = 0U; mPairOff < M_; mPairOff += 2U * kBM) {
          mPairOff_ = mPairOff;
          const uint32_t remM = M_ - mPairOff;
          mRows0_ = (remM < kBM) ? remM : kBM;
          mRows1_ = (remM > kBM) ? ((remM - kBM < kBM) ? (remM - kBM) : kBM) : 0U;
          for (uint32_t s = 0U; s < planA.segCount; ++s) {
            ComputePanelRange(false, planA.wStart[s], planA.cnt[s], wsQkvGm_, planA.dstCol[s], convDim, false);
          }
          for (uint32_t bi = 0U; bi < planA.baCnt; ++bi) {
            const uint32_t bp = planA.baStart + bi * planA.baStep;
            ComputePanelRange(true, bp, planA.baContig, wsBaGm_, bp * 16U, baStride, false);
          }
        }
      }
      CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave1ABar);
      if (singleMPair) {
        if (hasWave1B && planB.segCount > 0U && planB.cnt[0] > 0U) {
          wave1BPrefetched = PrefetchFirstChunk(false, planB.wStart[0], planB.cnt[0]);
        } else if (!hasWave1B && phaseMode == 0U && myZPanels > 0U) {
          wave2Prefetched = PrefetchFirstChunk(false, convPanels + zStart, myZPanels);
        }
      }
      CrossCoreWaitFlag(kFlagAicWave1ABar);
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave1AReady);

      if (hasWave1B) {
        if (planB.segCount > 0U) {
          for (uint32_t mPairOff = 0U; mPairOff < M_; mPairOff += 2U * kBM) {
            mPairOff_ = mPairOff;
            const uint32_t remM = M_ - mPairOff;
            mRows0_ = (remM < kBM) ? remM : kBM;
            mRows1_ = (remM > kBM) ? ((remM - kBM < kBM) ? (remM - kBM) : kBM) : 0U;
            for (uint32_t s = 0U; s < planB.segCount; ++s) {
              ComputePanelRange(false, planB.wStart[s], planB.cnt[s], wsQkvGm_, planB.dstCol[s], convDim,
                                (singleMPair && s == 0U && wave1BPrefetched));
            }
          }
        }
        CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave1BBar);
        if (singleMPair && phaseMode == 0U && myZPanels > 0U) {
          wave2Prefetched = PrefetchFirstChunk(false, convPanels + zStart, myZPanels);
        }
        CrossCoreWaitFlag(kFlagAicWave1BBar);
        CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave1BReady);
      }
    }

    if (phaseMode != 1U) {
      if (myZPanels > 0U) {
        for (uint32_t mPairOff = 0U; mPairOff < M_; mPairOff += 2U * kBM) {
          mPairOff_ = mPairOff;
          const uint32_t remM = M_ - mPairOff;
          mRows0_ = (remM < kBM) ? remM : kBM;
          mRows1_ = (remM > kBM) ? ((remM - kBM < kBM) ? (remM - kBM) : kBM) : 0U;
          ComputePanelRange(false, convPanels + zStart, myZPanels, wsZGm_, zStart * 16U, valueDim,
                            (singleMPair && wave2Prefetched));
        }
      }
      CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicWave2Bar);
      CrossCoreWaitFlag(kFlagAicWave2Bar);
      if (!skipWave2AivSignal) {
        CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagWave2Ready);
      }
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
    for (uint32_t b = 0; b < kLocPairs; ++b) {
      WaitFlag<HardEvent::FIX_M>(locFree_[b]);
      pipe_.ReleaseEventID<HardEvent::M_FIX>(locReady_[b]);
      pipe_.ReleaseEventID<HardEvent::FIX_M>(locFree_[b]);
    }
    PipeBarrier<PIPE_ALL>();
    pipe_.Destroy();
  }

 private:
  __aicore__ inline void CopyStage(uint32_t bank, bool isBa, uint32_t pStart, uint32_t P, uint32_t seg) {
    const uint32_t kOff = seg * kStageK;
    const uint32_t segK = (K_ - kOff < kStageK) ? (K_ - kOff) : kStageK;

    Nd2NzParams copyA0{};
    copyA0.ndNum = 1;
    copyA0.nValue = static_cast<uint16_t>(mRows0_);
    copyA0.dValue = static_cast<uint16_t>(segK);
    copyA0.srcDValue = static_cast<uint16_t>(K_);
    copyA0.dstNzC0Stride = static_cast<uint16_t>(kBM);
    copyA0.dstNzNStride = 1;
    DataCopy(a1_[bank * kA1BankElems], xGm_[static_cast<uint64_t>(mPairOff_) * K_ + kOff], copyA0);

    if (mRows1_ > 0U) {
      Nd2NzParams copyA1 = copyA0;
      copyA1.nValue = static_cast<uint16_t>(mRows1_);
      DataCopy(a1_[bank * kA1BankElems + kA1HalfElems],
               xGm_[static_cast<uint64_t>(mPairOff_ + kBM) * K_ + kOff], copyA1);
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

  __aicore__ inline bool PrefetchFirstChunk(bool isBa, uint32_t rangeStartPanel, uint32_t rangePanels) {
    if (rangePanels == 0U) return false;
    const uint32_t chunkP = (rangePanels > kMaxPanels) ? kMaxPanels : rangePanels;
    const uint32_t prefDepth = (numSegments_ < kWeightBanks) ? numSegments_ : kWeightBanks;
    for (uint32_t s = 0U; s < prefDepth; ++s) {
      WaitFlag<HardEvent::MTE1_MTE2>(bFree_[s]);
      CopyStage(s, isBa, rangeStartPanel, chunkP, s);
      SetFlag<HardEvent::MTE2_MTE1>(bReady_[s]);
    }
    return true;
  }

  __aicore__ inline void ComputePanelChunk(bool isBa, uint32_t pStart, uint32_t P,
                                           const GlobalTensor<bfloat16_t>& dstGm,
                                           uint32_t dstColStart, uint32_t dstRowStride,
                                           bool alreadyPrefetched,
                                           uint32_t nextChunkWStart = 0U,
                                           uint32_t nextChunkP = 0U) {
    if (!alreadyPrefetched) {
      const uint32_t prefDepth = (numSegments_ < kWeightBanks) ? numSegments_ : kWeightBanks;
      for (uint32_t s = 0; s < prefDepth; ++s) {
        WaitFlag<HardEvent::MTE1_MTE2>(bFree_[s]);
        CopyStage(s, isBa, pStart, P, s);
        SetFlag<HardEvent::MTE2_MTE1>(bReady_[s]);
      }
    }

    const uint32_t locPair = (kLocPairs > 1U) ? curLocPair_ : 0U;
    auto acc0 = cBuf_[(locPair * 2U) * kLocTileElems];
    auto acc1 = cBuf_[(locPair * 2U + 1U) * kLocTileElems];
    const uint32_t bnCols = P * 16U;

    for (uint32_t seg = 0; seg < numSegments_; ++seg) {
      const uint32_t bank = seg & (kWeightBanks - 1U);
      const uint32_t kOff = seg * kStageK;
      const uint32_t segK = (K_ - kOff < kStageK) ? (K_ - kOff) : kStageK;
      const uint32_t leafK = ((segK % kLeafK) == 0U) ? kLeafK : 64U;
      const uint32_t leafKFracs = leafK / 16U;
      const uint32_t innerCount = segK / leafK;

      WaitFlag<HardEvent::MTE2_MTE1>(bReady_[bank]);

      LoadData2DParams loadA = loadA_;
      loadA.repeatTimes = static_cast<uint8_t>(leafKFracs);

      LoadData2DParams loadB{};
      loadB.repeatTimes = static_cast<uint8_t>(leafKFracs * P);
      loadB.srcStride = 1;
      loadB.dstGap = 0;
      loadB.ifTranspose = false;

      for (uint32_t inner = 0; inner < innerCount; ++inner) {
        const uint32_t abBank = (leafCounter_++) & 1U;
        WaitFlag<HardEvent::M_MTE1>(abFree_[abBank]);
        auto aTile0 = a2_[(abBank * 2U) * kA2TileElems];
        auto aTile1 = a2_[(abBank * 2U + 1U) * kA2TileElems];
        auto bTile = b2_[abBank * kB2BankElems];

        const uint32_t aOff0 = bank * kA1BankElems + inner * leafK * kBM;
#pragma unroll
        for (uint32_t mt = 0; mt < kMFractals; ++mt) {
          LoadData(aTile0[mt * leafKFracs * 256U], a1_[aOff0 + mt * 256U], loadA);
        }
        if (mRows1_ > 0U) {
          const uint32_t aOff1 = aOff0 + kA1HalfElems;
#pragma unroll
          for (uint32_t mt = 0; mt < kMFractals; ++mt) {
            LoadData(aTile1[mt * leafKFracs * 256U], a1_[aOff1 + mt * 256U], loadA);
          }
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
          } else if (nextChunkP > 0U) {
            WaitFlag<HardEvent::MTE1_MTE2>(bFree_[bank]);
            CopyStage(bank, isBa, nextChunkWStart, nextChunkP, bank);
            SetFlag<HardEvent::MTE2_MTE1>(bReady_[bank]);
          }
        }

        WaitFlag<HardEvent::MTE1_M>(abReady_[abBank]);
        if (seg == 0U && inner == 0U) {
          WaitFlag<HardEvent::FIX_M>(locFree_[locPair]);
        }
        MmadParams mm{};
        mm.m = kBM;
        mm.n = bnCols;
        mm.k = leafK;
        mm.cmatrixInitVal = (seg == 0U && inner == 0U);
        mm.unitFlag = 0;
        Mmad(acc0, aTile0, bTile, mm);
        if (mRows1_ > 0U) {
          Mmad(acc1, aTile1, bTile, mm);
        }
        if (kMFractals * P < 10U) {
          PipeBarrier<PIPE_M>();
        }
        SetFlag<HardEvent::M_MTE1>(abFree_[abBank]);
      }
    }

    SetFlag<HardEvent::M_FIX>(locReady_[locPair]);
    WaitFlag<HardEvent::M_FIX>(locReady_[locPair]);
    FixpipeParamsV220 store{};
    store.nSize = static_cast<uint16_t>(bnCols);
    store.mSize = static_cast<uint16_t>(mRows0_);
    store.srcStride = static_cast<uint16_t>(kBM);
    store.dstStride = dstRowStride;
    store.ndNum = 1;
    store.quantPre = QuantMode_t::F322BF16;
    store.unitFlag = 0;
    const uint64_t dstOff0 = static_cast<uint64_t>(mPairOff_) * dstRowStride + dstColStart;
    Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(dstGm[dstOff0], acc0, store);
    if (mRows1_ > 0U) {
      store.mSize = static_cast<uint16_t>(mRows1_);
      const uint64_t dstOff1 = static_cast<uint64_t>(mPairOff_ + kBM) * dstRowStride + dstColStart;
      Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(dstGm[dstOff1], acc1, store);
    }
    SetFlag<HardEvent::FIX_M>(locFree_[locPair]);
    if constexpr (kLocPairs > 1U) {
      curLocPair_ ^= 1U;
    }
  }

  __aicore__ inline void ComputePanelRange(bool isBa, uint32_t rangeStartPanel, uint32_t rangePanels,
                                           const GlobalTensor<bfloat16_t>& dstGm,
                                           uint32_t dstColOffset, uint32_t dstRowStride,
                                           bool firstChunkPrefetched = false) {
    const bool canChainPref = (numSegments_ >= kWeightBanks) && ((numSegments_ & (kWeightBanks - 1U)) == 0U);
    uint32_t done = 0U;
    bool curPrefetched = firstChunkPrefetched;
    while (done < rangePanels) {
      const uint32_t rem = rangePanels - done;
      const uint32_t chunkP = (rem > kMaxPanels) ? kMaxPanels : rem;
      const uint32_t nextDone = done + chunkP;
      uint32_t nextWStart = 0U, nextP = 0U;
      if (canChainPref && nextDone < rangePanels) {
        const uint32_t nextRem = rangePanels - nextDone;
        nextWStart = rangeStartPanel + nextDone;
        nextP = (nextRem > kMaxPanels) ? kMaxPanels : nextRem;
      }
      ComputePanelChunk(isBa, rangeStartPanel + done, chunkP, dstGm,
                        dstColOffset + done * 16U, dstRowStride,
                        curPrefetched, nextWStart, nextP);
      curPrefetched = (nextP > 0U);
      done = nextDone;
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
  event_t locReady_[kLocPairs], locFree_[kLocPairs];
  LoadData2DParams loadA_;

  uint32_t M_ = 0;
  uint32_t K_ = 0;
  uint32_t baRows_ = 0;
  uint32_t numSegments_ = 0;
  uint32_t curLocPair_ = 0;
  uint32_t leafCounter_ = 0;
  uint32_t mPairOff_ = 0;
  uint32_t mRows0_ = 0;
  uint32_t mRows1_ = 0;
};

__aicore__ inline void RunInProjNdMtpAicDualM64OrderB(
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
    uint32_t splitHk,
    uint32_t convDim,
    uint32_t valueDim,
    uint32_t baStride,
    uint32_t aicCoreNum,
    uint32_t phaseMode) {
  InProjNdMtpAicDualM64Engine<512U, 2U> dualEng;
  dualEng.Run(hiddenGmAddr, qkvzWeightGmAddr, baWeightGmAddr, wsQkvGmAddr, wsZGmAddr, wsBaGmAddr,
              totalM, kSize, nkHeads, nvHeads, splitHk, convDim, valueDim, baStride, aicCoreNum,
              false, phaseMode);
}

__aicore__ inline void RunInProjNdMtpAicDispatch(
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
    uint32_t splitHk,
    uint32_t convDim,
    uint32_t valueDim,
    uint32_t baStride,
    uint32_t aicCoreNum,
    bool skipWave2AivSignal = false) {
  if (totalM <= 16U) {
    if (kSize == 2048U) {
      InProjNdMtpFullLeafK2048Engine<16U> fastEng;
      fastEng.Run(hiddenGmAddr, qkvzWeightGmAddr, baWeightGmAddr, wsQkvGmAddr, wsZGmAddr, wsBaGmAddr,
                  totalM, nkHeads, nvHeads, splitHk, convDim, valueDim, baStride, aicCoreNum, skipWave2AivSignal);
    } else {
      InProjNdMtpAicEngine<16U, 12U, 3U, 98304U> eng;
      eng.Run(hiddenGmAddr, qkvzWeightGmAddr, baWeightGmAddr, wsQkvGmAddr, wsZGmAddr, wsBaGmAddr,
              totalM, kSize, nkHeads, nvHeads, splitHk, convDim, valueDim, baStride, aicCoreNum, skipWave2AivSignal);
    }
  } else if (totalM <= 32U) {
    if (kSize == 2048U) {
      InProjNdMtpFullLeafK2048Engine<32U> fastEng;
      fastEng.Run(hiddenGmAddr, qkvzWeightGmAddr, baWeightGmAddr, wsQkvGmAddr, wsZGmAddr, wsBaGmAddr,
                  totalM, nkHeads, nvHeads, splitHk, convDim, valueDim, baStride, aicCoreNum, skipWave2AivSignal);
    } else {
      InProjNdMtpAicEngine<32U, 12U, 3U, 98304U> eng;
      eng.Run(hiddenGmAddr, qkvzWeightGmAddr, baWeightGmAddr, wsQkvGmAddr, wsZGmAddr, wsBaGmAddr,
              totalM, kSize, nkHeads, nvHeads, splitHk, convDim, valueDim, baStride, aicCoreNum, skipWave2AivSignal);
    }
  } else if (totalM <= 64U) {
    if (kSize == 2048U) {
      InProjNdMtpWideK2048M64Engine wideEng;
      wideEng.Run(hiddenGmAddr, qkvzWeightGmAddr, baWeightGmAddr, wsQkvGmAddr, wsZGmAddr, wsBaGmAddr,
                  totalM, nkHeads, nvHeads, splitHk, convDim, valueDim, baStride, aicCoreNum, skipWave2AivSignal);
    } else {
      InProjNdMtpAicEngine<64U, 4U, 3U, 131072U, 512U> eng;
      eng.Run(hiddenGmAddr, qkvzWeightGmAddr, baWeightGmAddr, wsQkvGmAddr, wsZGmAddr, wsBaGmAddr,
              totalM, kSize, nkHeads, nvHeads, splitHk, convDim, valueDim, baStride, aicCoreNum, skipWave2AivSignal);
    }
  } else {
    InProjNdMtpAicDualM64Engine<512U, 2U> dualEng;
    dualEng.Run(hiddenGmAddr, qkvzWeightGmAddr, baWeightGmAddr, wsQkvGmAddr, wsZGmAddr, wsBaGmAddr,
                totalM, kSize, nkHeads, nvHeads, splitHk, convDim, valueDim, baStride, aicCoreNum,
                skipWave2AivSignal, 0U);
  }
}

// ============================================================================
// AIV HELPER: Full-FP32 Gate Computation (aligned with MegaGdnInprojNdDecode's
// ComputeGates64: keeps g and beta in FP32 without intermediate BF16 truncation,
// eliminating ~0.78% 1-ULP decay quantization step on fp32 ssm_state AND saving
// 4 vector cast ops + 2 pipe barriers per chunk!)
// ============================================================================
__aicore__ inline void ComputeGates64MtpToRegsFp32(int32_t N,
                                                   float* decayReg,
                                                   float* betaReg) {
  auto* aPackBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAPackBf16);
  auto* bPackBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbBPackBf16);
  auto* aPackFp32 = reinterpret_cast<__ubuf__ float*>(kUbAPackFp32);
  auto* bPackFp32 = reinterpret_cast<__ubuf__ float*>(kUbBPackFp32);
  auto* expAPack  = reinterpret_cast<__ubuf__ float*>(kUbExpAPack);
  auto* dtPack    = reinterpret_cast<__ubuf__ float*>(kUbDtPack);
  auto* decayFp32 = reinterpret_cast<__ubuf__ float*>(kUbDecayFp32);
  auto* betaFp32  = reinterpret_cast<__ubuf__ float*>(kUbBetaFp32);
  auto* tmp0      = reinterpret_cast<__ubuf__ float*>(kUbGateTmp0);
  auto* tmp1      = reinterpret_cast<__ubuf__ float*>(kUbGateTmp1);
  auto* ones64    = reinterpret_cast<__ubuf__ float*>(kUbOnes64);
  auto* twenty64  = reinterpret_cast<__ubuf__ float*>(kUbTwenty64);

  set_flag(PIPE_S, PIPE_V, EVENT_ID2);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID2);

  vconv_bf162f32(aPackFp32, aPackBf16, 1, 1, 1, 8, 4);
  vconv_bf162f32(bPackFp32, bPackBf16, 1, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);

  vadd(tmp1, aPackFp32, dtPack, 1, 1, 1, 1, 8, 8, 8);
  vmuls(tmp0, bPackFp32, -1.0f, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  vmin(decayFp32, tmp1, twenty64, 1, 1, 1, 1, 8, 8, 8);
  vexp(tmp0, tmp0, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  vexp(decayFp32, decayFp32, 1, 1, 1, 8, 8);
  vadds(tmp0, tmp0, 1.0f, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  vadds(decayFp32, decayFp32, 1.0f, 1, 1, 1, 8, 8);
  vdiv(betaFp32, ones64, tmp0, 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);

  vln(decayFp32, decayFp32, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  vmax(tmp1, tmp1, decayFp32, 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);

  vmul(decayFp32, tmp1, expAPack, 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vmuls(decayFp32, decayFp32, -1.0f, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vexp(decayFp32, decayFp32, 1, 1, 1, 8, 8);

  set_flag(PIPE_V, PIPE_S, EVENT_ID2);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
  for (int32_t i = 0; i < N; ++i) {
    decayReg[i] = decayFp32[i];
    betaReg[i]  = betaFp32[i];
  }
}

// ============================================================================
// AIV HELPER: Single-DMA Gate Loader from Packed L2-Hot wsBa [B*S, baStride]
// ============================================================================
__aicore__ inline void PrecomputeGatesFromWsBa(
    int32_t headCount,
    int32_t S,
    int32_t NV,
    int32_t baStride,
    const int32_t* headB,
    const int32_t* headHv,
    __gm__ bfloat16_t* wsBaGm,
    float* decayOut,
    float* betaOut) {
  auto* baUb      = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
  auto* aPackBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAPackBf16);
  auto* bPackBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbBPackBf16);
  auto* expAPack  = reinterpret_cast<__ubuf__ float*>(kUbExpAPack);
  auto* dtPack    = reinterpret_cast<__ubuf__ float*>(kUbDtPack);
  auto* expALog   = reinterpret_cast<__ubuf__ float*>(kUbExpALog);
  auto* dtBias    = reinterpret_cast<__ubuf__ float*>(kUbDtBias);

  const int32_t maxHeadsPerChunk = 64 / S;
  int32_t loadedBatch = -1;

  for (int32_t h0 = 0; h0 < headCount; h0 += maxHeadsPerChunk) {
    const int32_t hc = (headCount - h0 < maxHeadsPerChunk) ? (headCount - h0) : maxHeadsPerChunk;
    int32_t p = 0;
    for (int32_t hi = 0; hi < hc; ++hi) {
      const int32_t bIdx = headB[h0 + hi];
      const int32_t hv   = headHv[h0 + hi];
      if (bIdx != loadedBatch) {
        const int64_t elemStart = static_cast<int64_t>(bIdx) * S * baStride;
        const uint32_t copyBytes = static_cast<uint32_t>(S * baStride * 2);
        copy_gm_to_ubuf_align_b16(baUb, wsBaGm + elemStart, 0, 1, copyBytes, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        loadedBatch = bIdx;
      }
      const float expAVal = expALog[hv];
      const float dtVal   = dtBias[hv];
      for (int32_t t = 0; t < S; ++t) {
        const int32_t rowOff = t * baStride;
        bPackBf16[p] = baUb[rowOff + hv];
        aPackBf16[p] = baUb[rowOff + NV + hv];
        expAPack[p]  = expAVal;
        dtPack[p]    = dtVal;
        ++p;
      }
    }
    ComputeGates64MtpToRegsFp32(p, decayOut + h0 * S, betaOut + h0 * S);
  }
}

// Helper: Run single-batch coalesced Conv1d + NormalizeQk into qAllFp32 / kAllFp32 / vAllBf16
// using scratchBufAddr (kUbH1 or kUbH0, 64 KB) for convWFp32 + convInBf16!
__aicore__ inline void RunCoalescedMtpConv1dAndNorm(
    int32_t scratchBufAddr,
    int32_t b0, int32_t hk0, int32_t numGroups, int32_t S, int32_t NK, int32_t NV,
    int32_t readSlot, int32_t writeSlot, int32_t accepted,
    bool convWAndStatePreloaded,
    __gm__ bfloat16_t* wsQkvGm,
    __gm__ bfloat16_t* convWGm,
    __gm__ bfloat16_t* convStateGm,
    __gm__ bfloat16_t* convStateOutGm,
    __ubuf__ float* qAllFp32,
    __ubuf__ float* kAllFp32,
    __ubuf__ bfloat16_t* vAllBf16) {
  const int32_t ratio = NV / NK;
  const int32_t tilesPerGrp = 2 + ratio;
  const int32_t totTiles = numGroups * tilesPerGrp;
  const int32_t convDim = (2 * NK + NV) * kHeadDim;
  const int32_t convStateLen = S + 2;
  const int32_t convStateStride = convStateLen * convDim;
  const int32_t hv0 = hk0 * ratio;

  const int32_t qTiles = numGroups;
  const int32_t vTiles = numGroups * ratio;
  const int32_t cRowElems = totTiles * kHeadDim;
  const uint16_t lenQBlk = static_cast<uint16_t>(qTiles * 8);
  const uint16_t lenVBlk = static_cast<uint16_t>(vTiles * 8);
  const uint16_t gmGapQ  = static_cast<uint16_t>((convDim - qTiles * kHeadDim) / 16);
  const uint16_t gmGapV  = static_cast<uint16_t>((convDim - vTiles * kHeadDim) / 16);
  const uint16_t ubGapQ  = static_cast<uint16_t>((totTiles - qTiles) * 8);
  const uint16_t ubGapV  = static_cast<uint16_t>((totTiles - vTiles) * 8);

  auto* convWFp32   = reinterpret_cast<__ubuf__ float*>(scratchBufAddr);
  auto* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(scratchBufAddr + 24576);
  auto* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
  auto* convAcc     = reinterpret_cast<__ubuf__ float*>(kUbAcc);
  auto* convTmp     = reinterpret_cast<__ubuf__ float*>(kUbAcc + 6144);
  auto* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbBrcVec);

  const int32_t qOff = hk0 * kHeadDim;
  const int32_t kOff = (NK + hk0) * kHeadDim;
  const int32_t vOff = (2 * NK + hv0) * kHeadDim;

  if (!convWAndStatePreloaded) {
    copy_gm_to_ubuf(convWBf16 + 0,                   convWGm + qOff, 0, 4, lenQBlk, gmGapQ, ubGapQ);
    copy_gm_to_ubuf(convWBf16 + qTiles * kHeadDim,   convWGm + kOff, 0, 4, lenQBlk, gmGapQ, ubGapQ);
    copy_gm_to_ubuf(convWBf16 + 2*qTiles * kHeadDim, convWGm + vOff, 0, 4, lenVBlk, gmGapV, ubGapV);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

    __gm__ bfloat16_t* csReadBase = convStateGm + static_cast<int64_t>(readSlot) * convStateStride +
                                    static_cast<int64_t>(accepted - 1) * convDim;
    copy_gm_to_ubuf(convInBf16 + 0,                   csReadBase + qOff, 0, 3, lenQBlk, gmGapQ, ubGapQ);
    copy_gm_to_ubuf(convInBf16 + qTiles * kHeadDim,   csReadBase + kOff, 0, 3, lenQBlk, gmGapQ, ubGapQ);
    copy_gm_to_ubuf(convInBf16 + 2*qTiles * kHeadDim, csReadBase + vOff, 0, 3, lenVBlk, gmGapV, ubGapV);
  }

  __gm__ bfloat16_t* qkvBase = wsQkvGm + static_cast<int64_t>(b0) * S * convDim;
  __ubuf__ bfloat16_t* qkvDst = convInBf16 + 3 * cRowElems;
  copy_gm_to_ubuf(qkvDst + 0,                   qkvBase + qOff, 0, static_cast<uint16_t>(S), lenQBlk, gmGapQ, ubGapQ);
  copy_gm_to_ubuf(qkvDst + qTiles * kHeadDim,   qkvBase + kOff, 0, static_cast<uint16_t>(S), lenQBlk, gmGapQ, ubGapQ);
  copy_gm_to_ubuf(qkvDst + 2*qTiles * kHeadDim, qkvBase + vOff, 0, static_cast<uint16_t>(S), lenVBlk, gmGapV, ubGapV);

  set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

  if (!convWAndStatePreloaded) {
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    const uint8_t wRep = static_cast<uint8_t>(4 * totTiles * 2);
    vconv_bf162f32(convWFp32, convWBf16, wRep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
  }

  wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
  __gm__ bfloat16_t* csWriteBase = convStateOutGm + static_cast<int64_t>(writeSlot) * convStateStride;
  __ubuf__ bfloat16_t* csSrc = convInBf16 + cRowElems;
  copy_ubuf_to_gm(csWriteBase + qOff, csSrc + 0,                   0, static_cast<uint16_t>(convStateLen), lenQBlk, ubGapQ, gmGapQ);
  copy_ubuf_to_gm(csWriteBase + kOff, csSrc + qTiles * kHeadDim,   0, static_cast<uint16_t>(convStateLen), lenQBlk, ubGapQ, gmGapQ);
  copy_ubuf_to_gm(csWriteBase + vOff, csSrc + 2*qTiles * kHeadDim, 0, static_cast<uint16_t>(convStateLen), lenVBlk, ubGapV, gmGapV);

  const uint8_t tRep = static_cast<uint8_t>(totTiles * 2);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  for (int32_t ct = 0; ct < S; ++ct) {
    vconv_bf162f32(convTmp, convInBf16 + (ct + 0) * cRowElems, tRep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmul(convAcc, convWFp32 + 0 * cRowElems, convTmp, tRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vconv_bf162f32(convTmp, convInBf16 + (ct + 1) * cRowElems, tRep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmla(convAcc, convWFp32 + 1 * cRowElems, convTmp, tRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vconv_bf162f32(convTmp, convInBf16 + (ct + 2) * cRowElems, tRep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmla(convAcc, convWFp32 + 2 * cRowElems, convTmp, tRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vconv_bf162f32(convTmp, convInBf16 + (ct + 3) * cRowElems, tRep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmla(convAcc, convWFp32 + 3 * cRowElems, convTmp, tRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vmuls(convTmp, convAcc, -1.0f, tRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vexp(convTmp, convTmp, tRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(convTmp, convTmp, 1.0f, tRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(convAcc, convAcc, convTmp, tRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vconv_f322bf16r(convOutBf16, convAcc, tRep, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);

    for (int32_t gi = 0; gi < numGroups; ++gi) {
      vconv_bf162f32(qAllFp32 + (gi * S + ct) * kHeadDim,
                     convOutBf16 + gi * kHeadDim, 2, 1, 1, 8, 4);
      vconv_bf162f32(kAllFp32 + (gi * S + ct) * kHeadDim,
                     convOutBf16 + (qTiles + gi) * kHeadDim, 2, 1, 1, 8, 4);
      for (int32_t lv = 0; lv < ratio; ++lv) {
        auto* vDstU16 = reinterpret_cast<__ubuf__ uint16_t*>(vAllBf16 + ((gi * ratio + lv) * S + ct) * kHeadDim);
        auto* vSrcU16 = reinterpret_cast<__ubuf__ uint16_t*>(convOutBf16 + (2 * qTiles + gi * ratio + lv) * kHeadDim);
        vor(vDstU16, vSrcU16, vSrcU16, 1, 1, 1, 1, 8, 8, 8);
      }
    }
    pipe_barrier(PIPE_V);
  }

  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);

  auto* accBuf = reinterpret_cast<__ubuf__ float*>(kUbAcc);
  NormalizeQkRows<true>(numGroups * S, qAllFp32, accBuf,
                        reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                        reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
  NormalizeQkRows<false>(numGroups * S, kAllFp32, accBuf,
                         reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                         reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
}

// ============================================================================
// FAST LOCKSTEP DUAL-MATVEC RECURRENT ENGINE FOR StaticS==4, Fla==true:
//   Computes pred_raw = H_src^T * k_t AND ro_raw = H_src^T * q_t in ONE
//   16-row lockstep pass (saves 64 tree-add repeats + 6 pipe_barriers/token!)
//   and evaluates ro_t = decay * ro_raw + (k_t^T * q_t) * delta_t in pure PIPE_V
//   BEFORE hDst update -> ZERO trailing MatVec(q) after hDst store!
// ============================================================================
template <typename StateT, event_t SrcEv, event_t DstEv>
__aicore__ inline void RunOneTokenStepFastFla(
    __ubuf__ float* hSrc,
    __ubuf__ float* hDst,
    __ubuf__ float* deltaBuf,
    bool waitLoadSrc,
    bool waitStoreDst,
    bool prefetchNextOnLast,
    __gm__ StateT* nextHInitGm,
    bool signalStoreToMte2,
    bool signalStoreToV,
    bool signalLastToMte2,
    __ubuf__ float* qRow,
    __ubuf__ float* kRow,
    __ubuf__ bfloat16_t* vBf16Row,
    float decayVal,
    float betaVal,
    __ubuf__ bfloat16_t* roBf16Row,
    __gm__ StateT* ssmCheckpointDstGm,
    bool waitStoreSrcOnFirst = false,
    bool waitStoreDstLowPrec = false,
    bool keepLowPrecStoreAsync = true,
    bool barrierAfterRo = false) {
  auto* accK    = reinterpret_cast<__ubuf__ float*>(kUbAcc);
  auto* accQ    = reinterpret_cast<__ubuf__ float*>(kUbAcc + 8192);
  auto* predBuf = reinterpret_cast<__ubuf__ float*>(kUbPred);
  auto* brcK    = reinterpret_cast<__ubuf__ float*>(kUbBrcVec);
  // In StaticS==4, zCache/roCache/outCache only use [0..1024) B; tails are 100% free & Bank-24 aligned!
  auto* kqTmp   = reinterpret_cast<__ubuf__ float*>(kUbZCache + 1024);    // 512 B (ends 160,640)
  auto* kqSum   = reinterpret_cast<__ubuf__ float*>(kUbZCache + 1536);    // 256 B (ends 160,896)
  auto* kqBrc   = reinterpret_cast<__ubuf__ float*>(kUbZCache + 1792);    // 256 B (ends 161,152 <= 163,712)
  auto* brcQLo  = reinterpret_cast<__ubuf__ float*>(kUbRoCache + 1920);   // 2048 B, %1024==768 (Bank 24)
  auto* brcQHi  = reinterpret_cast<__ubuf__ float*>(kUbOutCache + 1408);  // 2048 B, %1024==768 (Bank 24)

  if (waitLoadSrc) {
    wait_flag(PIPE_MTE2, PIPE_V, SrcEv);
    if constexpr (!mega_gdn_mtp_opt::IsSameType<StateT, float>::value) {
      if (waitStoreSrcOnFirst) {
        wait_flag(PIPE_MTE3, PIPE_V, SrcEv);
      }
      UnpackState16KInPlace<StateT>(hSrc, accK);
    }
  }

  // Step 1: Lockstep Dual-MatVec pred_raw = hSrc^T * k_t AND ro_raw = hSrc^T * q_t,
  //   interleaved with (k_t^T * q_t) dot-product -> eliminates 5 pipe_barriers/token!
  Broadcast128(brcK, kRow);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcQLo),
        reinterpret_cast<__ubuf__ uint32_t*>(qRow), 1, 8, 8);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcQHi),
        reinterpret_cast<__ubuf__ uint32_t*>(qRow + 64), 1, 8, 8);
  vconv_bf162f32(deltaBuf, vBf16Row, 2, 1, 1, 8, 4);
  vmul(kqTmp, kRow, qRow, 2, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);

  vmul(accK,      hSrc,      brcK,   16, 1, 1, 0, 16, 16, 1);
  vmul(accK + 64, hSrc + 64, brcK,   16, 1, 1, 0, 16, 16, 1);
  vmul(accQ,      hSrc,      brcQLo, 16, 1, 1, 0, 16, 16, 1);
  vmul(accQ + 64, hSrc + 64, brcQLo, 16, 1, 1, 0, 16, 16, 1);
  vadd(kqTmp, kqTmp, kqTmp + 64, 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
#pragma unroll
  for (int32_t c = 1; c < 4; ++c) {
    __ubuf__ float* hC = hSrc + c * 2048;
    vmla(accK,      hC,      brcK   + c * 128, 16, 1, 1, 0, 16, 16, 1);
    vmla(accK + 64, hC + 64, brcK   + c * 128, 16, 1, 1, 0, 16, 16, 1);
    vmla(accQ,      hC,      brcQLo + c * 128, 16, 1, 1, 0, 16, 16, 1);
    vmla(accQ + 64, hC + 64, brcQLo + c * 128, 16, 1, 1, 0, 16, 16, 1);
    if (c == 1) {
      vcadd(kqSum, kqTmp, 1, 1, 1, 8, 0);
    } else if (c == 2) {
      vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(kqBrc),
            reinterpret_cast<__ubuf__ uint32_t*>(kqSum), 1, 8, 1);
    }
    pipe_barrier(PIPE_V);
  }
#pragma unroll
  for (int32_t c = 4; c < 8; ++c) {
    __ubuf__ float* hC = hSrc + c * 2048;
    vmla(accK,      hC,      brcK   + c * 128,       16, 1, 1, 0, 16, 16, 1);
    vmla(accK + 64, hC + 64, brcK   + c * 128,       16, 1, 1, 0, 16, 16, 1);
    vmla(accQ,      hC,      brcQHi + (c - 4) * 128, 16, 1, 1, 0, 16, 16, 1);
    vmla(accQ + 64, hC + 64, brcQHi + (c - 4) * 128, 16, 1, 1, 0, 16, 16, 1);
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
  __ubuf__ float* roRaw = accK + 512;
  vadd(predBuf, accK, accK + 128, 2, 1, 1, 1, 8, 8, 8);
  vadd(roRaw,   accQ, accQ + 128, 2, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);

  // Step 2: delta = (v - decay * pred_raw) * beta; roRaw = decay * ro_raw
  float negDecay = -decayVal;
  vaxpy(deltaBuf, predBuf, negDecay, 2, 1, 1, 8, 8);
  vmuls(roRaw, roRaw, decayVal, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vmuls(deltaBuf, deltaBuf, betaVal, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  // Step 3: Deferred MTE3 wait right before writing hDst
  if constexpr (mega_gdn_mtp_opt::IsSameType<StateT, float>::value) {
    if (waitStoreDst) {
      wait_flag(PIPE_MTE3, PIPE_V, DstEv);
    }
  } else {
    if (waitStoreDstLowPrec) {
      wait_flag(PIPE_MTE3, PIPE_V, DstEv);
    }
  }

  // Step 4: hDst = k_t * delta^T + decay * hSrc, interleaved with ro = decay*ro_raw + (k^T q)*delta
  vmul(kqTmp,     deltaBuf,      kqBrc, 2,   1, 1, 0, 8,  8, 0);
  vmul(hDst,      deltaBuf,      brcK,  128, 1, 1, 0, 16, 0, 1);
  vmul(hDst + 64, deltaBuf + 64, brcK,  128, 1, 1, 0, 16, 0, 1);
  pipe_barrier(PIPE_V);
  vadd(roRaw, roRaw, kqTmp, 2, 1, 1, 1, 8, 8, 8);
  vaxpy(hDst,        hSrc,        decayVal, 128, 1, 1, 8, 8);
  vaxpy(hDst + 8192, hSrc + 8192, decayVal, 128, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  // Step 5: Prefetch nextH FIRST (avoids queueing read behind t=3 64KB write!), then stream hDst + overlap ro cast!
  if constexpr (mega_gdn_mtp_opt::IsSameType<StateT, float>::value) {
    if (prefetchNextOnLast) {
      set_flag(PIPE_V, PIPE_MTE2, SrcEv);
      wait_flag(PIPE_V, PIPE_MTE2, SrcEv);
      wait_flag(PIPE_MTE3, PIPE_MTE2, SrcEv);
      LoadState16K<StateT>(hSrc, nextHInitGm);
      set_flag(PIPE_MTE2, PIPE_V, SrcEv);
    }
    set_flag(PIPE_V, PIPE_MTE3, DstEv);
    wait_flag(PIPE_V, PIPE_MTE3, DstEv);
    copy_ubuf_to_gm(ssmCheckpointDstGm, hDst, 0, 1, 2048, 0, 0);
    if (signalStoreToMte2 || signalLastToMte2) {
      set_flag(PIPE_MTE3, PIPE_MTE2, DstEv);
    } else if (signalStoreToV) {
      set_flag(PIPE_MTE3, PIPE_V, DstEv);
    }
    vconv_f322bf16r(roBf16Row, roRaw, 2, 1, 1, 4, 8);
    if (barrierAfterRo) {
      pipe_barrier(PIPE_V);
    }
  } else {
    // LoadState16K loads into upper 32 KiB (hSrc + 8192), so staging out16 in lower 32 KiB (hSrc + 0)
    // is 100% disjoint with next-head LoadState16K (zero MTE3->MTE2 stall and zero UB hazard!).
    vconv_f322bf16r(roBf16Row, roRaw, 2, 1, 1, 4, 8);
    auto* out16 = reinterpret_cast<__ubuf__ StateT*>(hSrc);
    CastFp32ToState16K<StateT>(out16, hDst);
    set_flag(PIPE_V, PIPE_MTE3, SrcEv);
    wait_flag(PIPE_V, PIPE_MTE3, SrcEv);
    copy_ubuf_to_gm(ssmCheckpointDstGm, out16, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, SrcEv);

    if (prefetchNextOnLast) {
      set_flag(PIPE_V, PIPE_MTE2, SrcEv);
      wait_flag(PIPE_V, PIPE_MTE2, SrcEv);
      LoadState16K<StateT>(hSrc, nextHInitGm);
      set_flag(PIPE_MTE2, PIPE_V, SrcEv);
    }
    if (!keepLowPrecStoreAsync) {
      wait_flag(PIPE_MTE3, PIPE_V, SrcEv);
    }
    if (barrierAfterRo) {
      pipe_barrier(PIPE_V);
    }
  }
}

template <bool Fla, int32_t StaticS, typename StateT = float>
__aicore__ inline int32_t RunHeadRecurrentFast(
    int32_t S,
    int32_t initBuf,
    bool prevHeadStoredOtherBuf,
    bool hasNextHead,
    bool nextIsNewGroup,
    __gm__ StateT* nextHInitGm,
    __ubuf__ float* qBaseFp32,
    __ubuf__ float* kBaseFp32,
    __ubuf__ bfloat16_t* vBaseBf16,
    const float* headDecay,
    const float* headBeta,
    __gm__ StateT* ssmWriteBaseGm,
    int64_t ssmCpStepElems) {
  if constexpr (Fla && StaticS == 4) {
    auto* h0      = reinterpret_cast<__ubuf__ float*>(kUbH0);
    auto* h1      = reinterpret_cast<__ubuf__ float*>(kUbH1);
    auto* deltaH0 = reinterpret_cast<__ubuf__ float*>(kUbDeltaH0);
    auto* deltaH1 = reinterpret_cast<__ubuf__ float*>(kUbDeltaH1);
    auto* roCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbRoCache);
    if (initBuf == 0) {
      RunOneTokenStepFastFla<StateT, EVENT_ID0, EVENT_ID1>(h0, h1, deltaH1,
          true, prevHeadStoredOtherBuf, false, nullptr, false, true, false,
          qBaseFp32 + 0 * 128, kBaseFp32 + 0 * 128, vBaseBf16 + 0 * 128,
          headDecay[0], headBeta[0], roCache + 0 * 128,
          ssmWriteBaseGm + 0 * ssmCpStepElems, prevHeadStoredOtherBuf, false, true, false);
      RunOneTokenStepFastFla<StateT, EVENT_ID1, EVENT_ID0>(h1, h0, deltaH0,
          false, false, false, nullptr, false, true, false,
          qBaseFp32 + 1 * 128, kBaseFp32 + 1 * 128, vBaseBf16 + 1 * 128,
          headDecay[1], headBeta[1], roCache + 1 * 128,
          ssmWriteBaseGm + 1 * ssmCpStepElems, false, true, true, false);
      RunOneTokenStepFastFla<StateT, EVENT_ID0, EVENT_ID1>(h0, h1, deltaH1,
          false, true, false, nullptr, hasNextHead || nextIsNewGroup, false, false,
          qBaseFp32 + 2 * 128, kBaseFp32 + 2 * 128, vBaseBf16 + 2 * 128,
          headDecay[2], headBeta[2], roCache + 2 * 128,
          ssmWriteBaseGm + 2 * ssmCpStepElems, false, true, true, false);
      RunOneTokenStepFastFla<StateT, EVENT_ID1, EVENT_ID0>(h1, h0, deltaH0,
          false, true, hasNextHead, nextHInitGm, false, hasNextHead, nextIsNewGroup,
          qBaseFp32 + 3 * 128, kBaseFp32 + 3 * 128, vBaseBf16 + 3 * 128,
          headDecay[3], headBeta[3], roCache + 3 * 128,
          ssmWriteBaseGm + 3 * ssmCpStepElems, false, true, hasNextHead, true);
      return 1;
    } else {
      RunOneTokenStepFastFla<StateT, EVENT_ID1, EVENT_ID0>(h1, h0, deltaH0,
          true, prevHeadStoredOtherBuf, false, nullptr, false, true, false,
          qBaseFp32 + 0 * 128, kBaseFp32 + 0 * 128, vBaseBf16 + 0 * 128,
          headDecay[0], headBeta[0], roCache + 0 * 128,
          ssmWriteBaseGm + 0 * ssmCpStepElems, prevHeadStoredOtherBuf, false, true, false);
      RunOneTokenStepFastFla<StateT, EVENT_ID0, EVENT_ID1>(h0, h1, deltaH1,
          false, false, false, nullptr, false, true, false,
          qBaseFp32 + 1 * 128, kBaseFp32 + 1 * 128, vBaseBf16 + 1 * 128,
          headDecay[1], headBeta[1], roCache + 1 * 128,
          ssmWriteBaseGm + 1 * ssmCpStepElems, false, true, true, false);
      RunOneTokenStepFastFla<StateT, EVENT_ID1, EVENT_ID0>(h1, h0, deltaH0,
          false, true, false, nullptr, hasNextHead || nextIsNewGroup, false, false,
          qBaseFp32 + 2 * 128, kBaseFp32 + 2 * 128, vBaseBf16 + 2 * 128,
          headDecay[2], headBeta[2], roCache + 2 * 128,
          ssmWriteBaseGm + 2 * ssmCpStepElems, false, true, true, false);
      RunOneTokenStepFastFla<StateT, EVENT_ID0, EVENT_ID1>(h0, h1, deltaH1,
          false, true, hasNextHead, nextHInitGm, false, hasNextHead, nextIsNewGroup,
          qBaseFp32 + 3 * 128, kBaseFp32 + 3 * 128, vBaseBf16 + 3 * 128,
          headDecay[3], headBeta[3], roCache + 3 * 128,
          ssmWriteBaseGm + 3 * ssmCpStepElems, false, true, hasNextHead, true);
      return 0;
    }
  } else {
    return RunHeadRecurrent<Fla, StaticS, StateT>(
        S, initBuf, prevHeadStoredOtherBuf, hasNextHead, nextIsNewGroup, nextHInitGm,
        qBaseFp32, kBaseFp32, vBaseBf16, headDecay, headBeta, ssmWriteBaseGm, ssmCpStepElems);
  }
}

// ============================================================================
// AIV ENGINE 1: FUSED_QK_GRP WITH 3-WAVE EARLY-WAKE (ZERO AIV SyncAll!)
//   - At B=16 (48 cores = 3 cores/batch, splitHk=2):
//       lc=0: Wave 1A runs hk=0 (2 heads, wakes at ~9 us!), Wave 1B runs hk={2,3} (4 heads)
//       lc=1: Wave 1A runs hk=1 (2 heads, wakes at ~9 us!), Wave 1B runs hk={4,5} (4 heads)
//       lc=2: Wave 1B runs hk={6,7} (4 heads) — ALL 48 cores finish simultaneously!
//   - At B=8, 12 (4 cores/batch, splitHk=4):
//       ALL cores wake on Wave 1A (hk=lc) then run Wave 1B (hk=4+lc)!
//   - Defers Z-norm for Wave-1A heads into tail of kUbQkRegion (2 KB UB, zero Wave-2 wait!).
// ============================================================================
template <bool Fla, int32_t StaticS, typename StateT = float>
__aicore__ inline void RunFusedInprojMtpQkGroup(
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
    __gm__ int32_t* acceptedGm,
    __gm__ bfloat16_t* normWGm,
    __gm__ bfloat16_t* convStateOutGm,
    __gm__ StateT* ssmStateOutGm,
    __gm__ bfloat16_t* outGm,
    int32_t B,
    int32_t runtimeS,
    int32_t NK,
    int32_t NV,
    int32_t splitHk,
    int32_t baStride,
    int32_t aivActiveCores,
    int32_t convCacheSlots,
    int32_t ssmCacheSlots) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int32_t coreIdx = static_cast<int32_t>(AscendC::GetBlockIdx());
  const bool hasWave1B = (splitHk < NK);
  if (coreIdx >= aivActiveCores) {
    CrossCoreWaitFlag(kFlagWave1AReady);
    if (hasWave1B) {
      CrossCoreWaitFlag(kFlagWave1BReady);
    }
    CrossCoreWaitFlag(kFlagWave2Ready);
    return;
  }

  const int32_t S = (StaticS > 0) ? StaticS : runtimeS;
  const int32_t coreNum = aivActiveCores;
  const int32_t ratio = NV / NK;
  const int32_t tilesPerGrp = 2 + ratio;
  const int32_t rowElems = tilesPerGrp * kHeadDim;
  const int32_t convDim = (2 * NK + NV) * kHeadDim;
  const int32_t convStateLen = S + 2;
  const int32_t convStateStride = convStateLen * convDim;
  const int32_t vWidth = NV * kHeadDim;
  const int64_t ssmCpStride = static_cast<int64_t>(NV) * kSsmElems;

  const uint16_t convStrideBlk  = static_cast<uint16_t>((convDim - kHeadDim) / 16);
  const uint16_t convVStrideBlk = static_cast<uint16_t>((convDim - ratio * kHeadDim) / 16);
  const uint16_t ubStrideQ      = static_cast<uint16_t>((tilesPerGrp - 1) * 8);
  const uint16_t ubStrideV      = static_cast<uint16_t>(2 * 8);
  const uint16_t zOutStrideBlk  = static_cast<uint16_t>((NV - 1) * 8);

  // Phase 0: Overlapped with AIC Wave 1A!
  if (ShouldBypassL2Mtp<StateT>(B, S, NV)) {
    ssmStateGm    = TagNoL2Mtp(ssmStateGm);
    ssmStateOutGm = TagNoL2Mtp(ssmStateOutGm);
  }
  MtpBatchMeta meta;
  InitStaticParamsAndMeta(normWGm, aLogGm, dtBiasGm, NV,
                          readIdxGm, writeIdxGm, acceptedGm,
                          B, S, 1, convCacheSlots, ssmCacheSlots, meta);

  // ---- FAST PATH: 2-Phase Early-Wake Split (B=16 3-cores/batch & B=8/12 4-cores/batch, S<=5) ----
  const bool is3PerBatchSplit = (NK == 8) && (coreNum == 3 * B) && (splitHk == 2) && (S <= 5) && (ratio <= 2);
  const bool is4PerBatchSplit = (NK == 8) && (coreNum == 4 * B) && (splitHk == 4) && (S <= 5) && (ratio <= 4);

  if (is3PerBatchSplit || is4PerBatchSplit) {
    int32_t b0 = 0, hkA = 0, gA = 0, hkB = 0, gB = 0;
    if (is3PerBatchSplit) {
      b0 = coreIdx / 3;
      const int32_t lc = coreIdx % 3;
      if (lc == 0)      { hkA = 0; gA = 1; hkB = 2; gB = 2; }
      else if (lc == 1) { hkA = 1; gA = 1; hkB = 4; gB = 2; }
      else              { hkA = 0; gA = 0; hkB = 6; gB = 2; }
    } else {
      b0 = coreIdx / 4;
      const int32_t lc = coreIdx % 4;
      hkA = lc; gA = 1; hkB = 4 + lc; gB = 1;
    }

    const int32_t headsA = gA * ratio;
    const int32_t headsB = gB * ratio;
    const int32_t hvA = hkA * ratio;
    const int32_t hvB = hkB * ratio;
    const int32_t totalHeads = headsA + headsB;

    const int32_t readSlot  = meta.rConv[b0];
    const int32_t writeSlot = meta.wConv[b0];
    const int32_t accepted  = meta.acc[b0];

    if (!meta.valid[b0]) {
      auto* outCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache);
      vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(outCache),
                 static_cast<uint16_t>(0), static_cast<uint8_t>(S), 1, 1, 8, 8);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      for (int32_t h = 0; h < headsA; ++h) {
        copy_ubuf_to_gm(outGm + static_cast<int64_t>(b0) * S * vWidth + (hvA + h) * kHeadDim,
                        outCache, 0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
      }
      for (int32_t h = 0; h < headsB; ++h) {
        copy_ubuf_to_gm(outGm + static_cast<int64_t>(b0) * S * vWidth + (hvB + h) * kHeadDim,
                        outCache, 0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
      }
      CrossCoreWaitFlag(kFlagWave1AReady);
      if (hasWave1B) CrossCoreWaitFlag(kFlagWave1BReady);
      CrossCoreWaitFlag(kFlagWave2Ready);
      pipe_barrier(PIPE_ALL);
      return;
    }

    const int64_t rCp = static_cast<int64_t>(readSlot) * S + (accepted - 1);
    const int64_t wCp = static_cast<int64_t>(writeSlot) * S;

    const int32_t p0G = (gA > 0) ? gA : gB;
    const int32_t p0Hk = (gA > 0) ? hkA : hkB;
    const int32_t p0Hv = p0Hk * ratio;
    const int32_t p0TotTiles = p0G * tilesPerGrp;
    const uint16_t p0LenQ = static_cast<uint16_t>(p0G * 8);
    const uint16_t p0LenV = static_cast<uint16_t>(p0G * ratio * 8);
    const uint16_t p0GmGapQ = static_cast<uint16_t>((convDim - p0G * kHeadDim) / 16);
    const uint16_t p0GmGapV = static_cast<uint16_t>((convDim - p0G * ratio * kHeadDim) / 16);
    const uint16_t p0UbGapQ = static_cast<uint16_t>((p0TotTiles - p0G) * 8);
    const uint16_t p0UbGapV = static_cast<uint16_t>((p0TotTiles - p0G * ratio) * 8);
    const int32_t p0QOff = p0Hk * kHeadDim;
    const int32_t p0KOff = (NK + p0Hk) * kHeadDim;
    const int32_t p0VOff = (2 * NK + p0Hv) * kHeadDim;

    // Phase 0: Wave-1A cores prefetch H[hvA+0]; Wave-1B-only cores defer H prefetch until after Wave 1A!
    if (gA > 0) {
      LoadState16K<StateT>(reinterpret_cast<__ubuf__ float*>(kUbH0),
                           ssmStateGm + rCp * ssmCpStride + static_cast<int64_t>(hvA) * kSsmElems);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    auto* p0ConvWFp32  = reinterpret_cast<__ubuf__ float*>(kUbH1);
    auto* p0ConvInBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbH1 + 24576);
    auto* p0ConvWBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
    copy_gm_to_ubuf(p0ConvWBf16 + 0,                 convWGm + p0QOff, 0, 4, p0LenQ, p0GmGapQ, p0UbGapQ);
    copy_gm_to_ubuf(p0ConvWBf16 + p0G * kHeadDim,    convWGm + p0KOff, 0, 4, p0LenQ, p0GmGapQ, p0UbGapQ);
    copy_gm_to_ubuf(p0ConvWBf16 + 2*p0G * kHeadDim,  convWGm + p0VOff, 0, 4, p0LenV, p0GmGapV, p0UbGapV);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

    __gm__ bfloat16_t* csReadBase = convStateGm + static_cast<int64_t>(readSlot) * convStateStride +
                                    static_cast<int64_t>(accepted - 1) * convDim;
    copy_gm_to_ubuf(p0ConvInBf16 + 0,                csReadBase + p0QOff, 0, 3, p0LenQ, p0GmGapQ, p0UbGapQ);
    copy_gm_to_ubuf(p0ConvInBf16 + p0G * kHeadDim,   csReadBase + p0KOff, 0, 3, p0LenQ, p0GmGapQ, p0UbGapQ);
    copy_gm_to_ubuf(p0ConvInBf16 + 2*p0G * kHeadDim, csReadBase + p0VOff, 0, 3, p0LenV, p0GmGapV, p0UbGapV);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    vconv_bf162f32(p0ConvWFp32, p0ConvWBf16, static_cast<uint8_t>(4 * p0TotTiles * 2), 1, 1, 8, 4);
    pipe_barrier(PIPE_V);

    // Build full head lists for 1-shot wsBa gate precomputation
    int32_t allBi[16], allHv[16];
    for (int32_t i = 0; i < headsA; ++i) { allBi[i] = b0; allHv[i] = hvA + i; }
    for (int32_t i = 0; i < headsB; ++i) { allBi[headsA + i] = b0; allHv[headsA + i] = hvB + i; }

    float decayReg[64];
    float betaReg[64];

    // WAIT WAVE 1A (~9 us!)
    CrossCoreWaitFlag(kFlagWave1AReady);

    if (gA == 0) {
      // Wave-1B-only core (lc=2 at B=16): prefetch H[hvB+0] NOW during Wave 1B, then wait Wave 1B!
      LoadState16K<StateT>(reinterpret_cast<__ubuf__ float*>(kUbH0),
                           ssmStateGm + rCp * ssmCpStride + static_cast<int64_t>(hvB) * kSsmElems);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      PrecomputeGatesFromWsBa(headsB, S, NV, baStride, allBi, allHv, wsBaGm, decayReg, betaReg);
      if (hasWave1B) CrossCoreWaitFlag(kFlagWave1BReady);

      auto* qAllFp32 = reinterpret_cast<__ubuf__ float*>(kUbQkRegion);
      auto* kAllFp32 = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + gB * S * 512);
      auto* vAllBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + gB * S * 1024);
      RunCoalescedMtpConv1dAndNorm(kUbH1, b0, hkB, gB, S, NK, NV, readSlot, writeSlot, accepted, true,
                                   wsQkvGm, convWGm, convStateGm, convStateOutGm,
                                   qAllFp32, kAllFp32, vAllBf16);

      int32_t initBuf = 0;
      bool outStorePending = false;
      bool zWaitFree = false;
      bool wave2Waited = false;
      auto* zCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache);
      for (int32_t k = 0; k < headsB; ++k) {
        const int32_t hv = hvB + k;
        const int32_t gi = k / ratio;
        const int32_t lv = k % ratio;
        const bool hasNext = (k + 1 < headsB);
        if (k > 0) {
          if (zWaitFree) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); zWaitFree = false; }
          copy_gm_to_ubuf(zCache, wsZGm + static_cast<int64_t>(b0) * S * vWidth + hv * kHeadDim,
                          0, static_cast<uint16_t>(S), 8, zOutStrideBlk, 0);
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        }
        __gm__ StateT* nextHInitGm = hasNext
            ? (ssmStateGm + rCp * ssmCpStride + static_cast<int64_t>(hv + 1) * kSsmElems) : nullptr;
        initBuf = RunHeadRecurrentFast<Fla, StaticS, StateT>(
            S, initBuf, (k > 0), hasNext, false, nextHInitGm,
            qAllFp32 + gi * S * kHeadDim, kAllFp32 + gi * S * kHeadDim,
            vAllBf16 + (gi * ratio + lv) * S * kHeadDim,
            decayReg + k * S, betaReg + k * S,
            ssmStateOutGm + wCp * ssmCpStride + static_cast<int64_t>(hv) * kSsmElems,
            ssmCpStride);
        if (k == 0) {
          CrossCoreWaitFlag(kFlagWave2Ready);
          wave2Waited = true;
          copy_gm_to_ubuf(zCache, wsZGm + static_cast<int64_t>(b0) * S * vWidth + hv * kHeadDim,
                          0, static_cast<uint16_t>(S), 8, zOutStrideBlk, 0);
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        }
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        if (outStorePending) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); outStorePending = false; }
        BatchedRmsNormSiluMtp(S);
        if (hasNext) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); zWaitFree = true; }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(outGm + static_cast<int64_t>(b0) * S * vWidth + hv * kHeadDim,
                        reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache),
                        0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        outStorePending = true;
      }
      if (!wave2Waited) CrossCoreWaitFlag(kFlagWave2Ready);
      if (outStorePending) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      pipe_barrier(PIPE_ALL);
      return;
    }

    // ---- Two-Part Core (gA > 0 && gB > 0): Part A runs IMMEDIATELY after Wave 1A! ----
    // Reserve tail of kUbQkRegion for Wave-1A deferred readouts (<= 5120 B; Part B QKV <= 15360 B < 18432 B!)
    auto* defRoA = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 18432);
    auto* qAFp32 = reinterpret_cast<__ubuf__ float*>(kUbQkRegion);
    auto* kAFp32 = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + gA * S * 512);
    auto* vABf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + gA * S * 1024);

    RunCoalescedMtpConv1dAndNorm(kUbH1, b0, hkA, gA, S, NK, NV, readSlot, writeSlot, accepted, true,
                                 wsQkvGm, convWGm, convStateGm, convStateOutGm,
                                 qAFp32, kAFp32, vABf16);

    // Precompute ALL gates (headsA + headsB) from L2-hot wsBa (already 100% ready at Wave 1A!)
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    PrecomputeGatesFromWsBa(totalHeads, S, NV, baStride, allBi, allHv, wsBaGm, decayReg, betaReg);

    int32_t initBuf = 0;
    for (int32_t k = 0; k < headsA; ++k) {
      const int32_t hv = hvA + k;
      const int32_t gi = k / ratio;
      const int32_t lv = k % ratio;
      const int32_t nextHv = (k + 1 < headsA) ? (hvA + k + 1) : hvB;  // Prefetch H[hvB+0] on last head of Part A!
      __gm__ StateT* nextHInitGm = ssmStateGm + rCp * ssmCpStride + static_cast<int64_t>(nextHv) * kSsmElems;

      initBuf = RunHeadRecurrentFast<Fla, StaticS, StateT>(
          S, initBuf, (k > 0), true, false, nextHInitGm,
          qAFp32 + gi * S * kHeadDim, kAFp32 + gi * S * kHeadDim,
          vABf16 + (gi * ratio + lv) * S * kHeadDim,
          decayReg + k * S, betaReg + k * S,
          ssmStateOutGm + wCp * ssmCpStride + static_cast<int64_t>(hv) * kSsmElems,
          ssmCpStride);

      // Save S*128 BF16 readout into defRoA (zero Wave-2 stall!)
      auto* dstU16 = reinterpret_cast<__ubuf__ uint16_t*>(defRoA + k * S * kHeadDim);
      auto* srcU16 = reinterpret_cast<__ubuf__ uint16_t*>(kUbRoCache);
      vor(dstU16, srcU16, srcU16, static_cast<uint8_t>(S), 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
    }

    // Drain convBuf = (initBuf ^ 1) before Part B Conv1d reuses it!
    // Remember: initBuf already holds prefetched H[hvB+0] (EVENT_ID0/1)!
    const int32_t convBuf = initBuf ^ 1;
    const int32_t convBufAddr = (convBuf == 0) ? kUbH0 : kUbH1;
    const event_t convEv = (convBuf == 0) ? EVENT_ID0 : EVENT_ID1;
    if constexpr (mega_gdn_mtp_opt::IsSameType<StateT, float>::value) {
      wait_flag(PIPE_MTE3, PIPE_V, convEv);
    }
    set_flag(PIPE_V, PIPE_MTE2, convEv);
    wait_flag(PIPE_V, PIPE_MTE2, convEv);

    // WAIT WAVE 1B (0-cycle wait at B=16!)
    if (hasWave1B) CrossCoreWaitFlag(kFlagWave1BReady);

    auto* qBFp32 = reinterpret_cast<__ubuf__ float*>(kUbQkRegion);
    auto* kBFp32 = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + gB * S * 512);
    auto* vBBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + gB * S * 1024);
    RunCoalescedMtpConv1dAndNorm(convBufAddr, b0, hkB, gB, S, NK, NV, readSlot, writeSlot, accepted, false,
                                 wsQkvGm, convWGm, convStateGm, convStateOutGm,
                                 qBFp32, kBFp32, vBBf16);

    bool outStorePending = false;
    bool zWaitFree = false;
    bool wave2Waited = false;
    auto* zCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache);
    // For FP32, we already consumed convEv's PIPE_MTE3->PIPE_V above;
    // for LowPrec, initBuf[0..32KB) still has pending async MTE3 on initEv!
    const bool prevStoredOnPartBFirst = !mega_gdn_mtp_opt::IsSameType<StateT, float>::value;

    for (int32_t k = 0; k < headsB; ++k) {
      const int32_t hv = hvB + k;
      const int32_t gi = k / ratio;
      const int32_t lv = k % ratio;
      const bool hasNext = (k + 1 < headsB);
      if (k > 0) {
        if (zWaitFree) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); zWaitFree = false; }
        copy_gm_to_ubuf(zCache, wsZGm + static_cast<int64_t>(b0) * S * vWidth + hv * kHeadDim,
                        0, static_cast<uint16_t>(S), 8, zOutStrideBlk, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      }
      __gm__ StateT* nextHInitGm = hasNext
          ? (ssmStateGm + rCp * ssmCpStride + static_cast<int64_t>(hv + 1) * kSsmElems) : nullptr;
      initBuf = RunHeadRecurrentFast<Fla, StaticS, StateT>(
          S, initBuf, (k > 0) ? true : prevStoredOnPartBFirst, hasNext, false, nextHInitGm,
          qBFp32 + gi * S * kHeadDim, kBFp32 + gi * S * kHeadDim,
          vBBf16 + (gi * ratio + lv) * S * kHeadDim,
          decayReg + (headsA + k) * S, betaReg + (headsA + k) * S,
          ssmStateOutGm + wCp * ssmCpStride + static_cast<int64_t>(hv) * kSsmElems,
          ssmCpStride);

      if (k == 0) {
        CrossCoreWaitFlag(kFlagWave2Ready);
        wave2Waited = true;
        copy_gm_to_ubuf(zCache, wsZGm + static_cast<int64_t>(b0) * S * vWidth + hv * kHeadDim,
                        0, static_cast<uint16_t>(S), 8, zOutStrideBlk, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      }
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      if (outStorePending) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); outStorePending = false; }
      BatchedRmsNormSiluMtp(S);
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
      zWaitFree = true;
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      copy_ubuf_to_gm(outGm + static_cast<int64_t>(b0) * S * vWidth + hv * kHeadDim,
                      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache),
                      0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      outStorePending = true;
    }

    if (!wave2Waited) {
      CrossCoreWaitFlag(kFlagWave2Ready);
      wave2Waited = true;
    }

    // Deferred Z-Norm Epilogue for Wave-1A heads (L2-hot wsZ + UB-resident defRoA -> ~0.4 us!)
    for (int32_t k = 0; k < headsA; ++k) {
      const int32_t hv = hvA + k;
      if (zWaitFree) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); zWaitFree = false; }
      copy_gm_to_ubuf(zCache, wsZGm + static_cast<int64_t>(b0) * S * vWidth + hv * kHeadDim,
                      0, static_cast<uint16_t>(S), 8, zOutStrideBlk, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      auto* dstRo = reinterpret_cast<__ubuf__ uint16_t*>(kUbRoCache);
      auto* srcRo = reinterpret_cast<__ubuf__ uint16_t*>(defRoA + k * S * kHeadDim);
      vor(dstRo, srcRo, srcRo, static_cast<uint8_t>(S), 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      if (outStorePending) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); outStorePending = false; }
      BatchedRmsNormSiluMtp(S);
      if (k + 1 < headsA) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); zWaitFree = true; }
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      copy_ubuf_to_gm(outGm + static_cast<int64_t>(b0) * S * vWidth + hv * kHeadDim,
                      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache),
                      0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      outStorePending = true;
    }

    if (outStorePending) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    pipe_barrier(PIPE_ALL);
    return;
  }

  // ---- GENERAL FUSED_QK_GRP PATH (B=1,2,4 / S > 5 / other NK) ----
  const int32_t totalGroups = B * NK;
  const int32_t gStart = (coreIdx * totalGroups) / coreNum;
  const int32_t gEnd   = ((coreIdx + 1) * totalGroups) / coreNum;
  if (gStart >= gEnd) {
    CrossCoreWaitFlag(kFlagWave1AReady);
    if (hasWave1B) CrossCoreWaitFlag(kFlagWave1BReady);
    CrossCoreWaitFlag(kFlagWave2Ready);
    return;
  }

  // Check if ALL owned groups lie strictly in Wave 1A (hk < splitHk)
  bool allInWave1A = true;
  for (int32_t g = gStart; g < gEnd; ++g) {
    if ((g % NK) >= splitHk) {
      allInWave1A = false;
      break;
    }
  }

  const int32_t numGroups = gEnd - gStart;
  const int32_t maxChunkAcc = 16384 / (2 * tilesPerGrp * 512);
  const int32_t chunkS = (S < maxChunkAcc) ? S : maxChunkAcc;

  const int32_t totalHeadsCore = numGroups * ratio;
  const int32_t upfrontQkBytes = numGroups * (S * 1024 + ratio * S * 256);
  const bool canUpfrontAll = (upfrontQkBytes <= kUbQkRegionSize) &&
                             (numGroups * S <= 32) &&
                             (totalHeadsCore <= 16) &&
                             (totalHeadsCore * S <= 64);

  bool wave1BWaited = !hasWave1B;
  bool wave2Waited = false;

  if (canUpfrontAll) {
    auto* qAllFp32 = reinterpret_cast<__ubuf__ float*>(kUbQkRegion);
    auto* kAllFp32 = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + numGroups * S * 512);
    auto* vAllBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + numGroups * S * 1024);

    int32_t vBi[16], vHv[16], vGrpIdx[16], vLv[16];
    int64_t vReadCp[16], vWriteCp[16];
    int32_t validCount = 0;

    const int32_t b0 = gStart / NK;
    const int32_t bLast = (gEnd - 1) / NK;
    const int32_t totTiles = numGroups * tilesPerGrp;
    const bool singleBatchCoalesced = (b0 == bLast) && (numGroups >= 2) &&
                                      (totTiles <= 12) && (S <= 5);

    if (singleBatchCoalesced) {
      const int32_t hk0 = gStart % NK;
      const int32_t hv0 = hk0 * ratio;
      const int32_t readSlot = meta.rConv[b0];
      const int32_t writeSlot = meta.wConv[b0];
      const int32_t accepted = meta.acc[b0];

      if (!meta.valid[b0]) {
        auto* outCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache);
        vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(outCache),
                   static_cast<uint16_t>(0), static_cast<uint8_t>(S), 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        for (int32_t h = 0; h < totalHeadsCore; ++h) {
          copy_ubuf_to_gm(outGm + static_cast<int64_t>(b0) * S * vWidth + (hv0 + h) * kHeadDim,
                          outCache, 0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
        }
        CrossCoreWaitFlag(kFlagWave1AReady);
        if (hasWave1B) CrossCoreWaitFlag(kFlagWave1BReady);
        CrossCoreWaitFlag(kFlagWave2Ready);
        pipe_barrier(PIPE_ALL);
        return;
      }

      const int64_t rCp = static_cast<int64_t>(readSlot) * S + (accepted - 1);
      const int64_t wCp = static_cast<int64_t>(writeSlot) * S;
      for (int32_t gi = 0; gi < numGroups; ++gi) {
        for (int32_t lv = 0; lv < ratio; ++lv) {
          vBi[validCount] = b0;
          vHv[validCount] = hv0 + gi * ratio + lv;
          vGrpIdx[validCount] = gi;
          vLv[validCount] = lv;
          vReadCp[validCount] = rCp;
          vWriteCp[validCount] = wCp;
          ++validCount;
        }
      }

      if (allInWave1A) {
        LoadState16K<StateT>(reinterpret_cast<__ubuf__ float*>(kUbH0),
                             ssmStateGm + rCp * ssmCpStride + static_cast<int64_t>(hv0) * kSsmElems);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      }

      const uint16_t lenQBlk = static_cast<uint16_t>(numGroups * 8);
      const uint16_t lenVBlk = static_cast<uint16_t>(numGroups * ratio * 8);
      const uint16_t gmGapQ  = static_cast<uint16_t>((convDim - numGroups * kHeadDim) / 16);
      const uint16_t gmGapV  = static_cast<uint16_t>((convDim - numGroups * ratio * kHeadDim) / 16);
      const uint16_t ubGapQ  = static_cast<uint16_t>((totTiles - numGroups) * 8);
      const uint16_t ubGapV  = static_cast<uint16_t>((totTiles - numGroups * ratio) * 8);
      auto* convWFp32   = reinterpret_cast<__ubuf__ float*>(kUbH1);
      auto* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbH1 + 24576);
      auto* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
      const int32_t qOff = hk0 * kHeadDim;
      const int32_t kOff = (NK + hk0) * kHeadDim;
      const int32_t vOff = (2 * NK + hv0) * kHeadDim;

      copy_gm_to_ubuf(convWBf16 + 0,                      convWGm + qOff, 0, 4, lenQBlk, gmGapQ, ubGapQ);
      copy_gm_to_ubuf(convWBf16 + numGroups * kHeadDim,   convWGm + kOff, 0, 4, lenQBlk, gmGapQ, ubGapQ);
      copy_gm_to_ubuf(convWBf16 + 2*numGroups * kHeadDim, convWGm + vOff, 0, 4, lenVBlk, gmGapV, ubGapV);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

      __gm__ bfloat16_t* csReadBase = convStateGm + static_cast<int64_t>(readSlot) * convStateStride +
                                      static_cast<int64_t>(accepted - 1) * convDim;
      copy_gm_to_ubuf(convInBf16 + 0,                      csReadBase + qOff, 0, 3, lenQBlk, gmGapQ, ubGapQ);
      copy_gm_to_ubuf(convInBf16 + numGroups * kHeadDim,   csReadBase + kOff, 0, 3, lenQBlk, gmGapQ, ubGapQ);
      copy_gm_to_ubuf(convInBf16 + 2*numGroups * kHeadDim, csReadBase + vOff, 0, 3, lenVBlk, gmGapV, ubGapV);

      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
      vconv_bf162f32(convWFp32, convWBf16, static_cast<uint8_t>(4 * totTiles * 2), 1, 1, 8, 4);
      pipe_barrier(PIPE_V);

      CrossCoreWaitFlag(kFlagWave1AReady);
      if (!allInWave1A) {
        LoadState16K<StateT>(reinterpret_cast<__ubuf__ float*>(kUbH0),
                             ssmStateGm + rCp * ssmCpStride + static_cast<int64_t>(hv0) * kSsmElems);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        CrossCoreWaitFlag(kFlagWave1BReady);
        wave1BWaited = true;
      }

      RunCoalescedMtpConv1dAndNorm(kUbH1, b0, hk0, numGroups, S, NK, NV, readSlot, writeSlot, accepted, true,
                                   wsQkvGm, convWGm, convStateGm, convStateOutGm,
                                   qAllFp32, kAllFp32, vAllBf16);
    } else {
      CrossCoreWaitFlag(kFlagWave1AReady);
      if (!allInWave1A) {
        CrossCoreWaitFlag(kFlagWave1BReady);
        wave1BWaited = true;
      }
      bool firstHPrefetched = false;
      bool zeroOutPending = false;
      bool convLoopEventPending = false;
      int32_t validGrpCount = 0;
      for (int32_t gi = 0; gi < numGroups; ++gi) {
        const int32_t g = gStart + gi;
        const int32_t bIdx = g / NK;
        const int32_t hk = g % NK;
        const int32_t hv0 = hk * ratio;
        const int32_t readSlot = meta.rConv[bIdx];
        const int32_t writeSlot = meta.wConv[bIdx];
        const int32_t accepted = meta.acc[bIdx];

        if (!meta.valid[bIdx]) {
          auto* outCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache);
          if (!zeroOutPending) {
            vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(outCache),
                       static_cast<uint16_t>(0), static_cast<uint8_t>(S), 1, 1, 8, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            zeroOutPending = true;
          }
          for (int32_t lv = 0; lv < ratio; ++lv) {
            copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * S * vWidth + (hv0 + lv) * kHeadDim,
                            outCache, 0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
          }
          continue;
        }

        const int32_t vgi = validGrpCount++;
        const int64_t rCp = static_cast<int64_t>(readSlot) * S + (accepted - 1);
        const int64_t wCp = static_cast<int64_t>(writeSlot) * S;
        for (int32_t lv = 0; lv < ratio; ++lv) {
          vBi[validCount] = bIdx; vHv[validCount] = hv0 + lv;
          vGrpIdx[validCount] = vgi; vLv[validCount] = lv;
          vReadCp[validCount] = rCp; vWriteCp[validCount] = wCp;
          ++validCount;
        }

        if (!firstHPrefetched) {
          LoadState16K<StateT>(reinterpret_cast<__ubuf__ float*>(kUbH0),
                               ssmStateGm + rCp * ssmCpStride + static_cast<int64_t>(hv0) * kSsmElems);
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
          firstHPrefetched = true;
        }

        auto* convWFp32   = reinterpret_cast<__ubuf__ float*>(kUbH1);
        auto* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
        auto* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbH1 + 12288);
        auto* convInFp32  = reinterpret_cast<__ubuf__ float*>(kUbH1 + 43008);
        auto* convAcc     = reinterpret_cast<__ubuf__ float*>(kUbAcc);
        auto* convTmp     = reinterpret_cast<__ubuf__ float*>(kUbAcc + 8192);
        auto* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbBrcVec);

        const int32_t qOff = hk * kHeadDim;
        const int32_t kOff = (NK + hk) * kHeadDim;
        const int32_t vOff = (2 * NK + hv0) * kHeadDim;

        if (convLoopEventPending) {
          wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
          wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
          convLoopEventPending = false;
        }

        copy_gm_to_ubuf(convWBf16 + 0,            convWGm + qOff, 0, 4, 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(convWBf16 + kHeadDim,     convWGm + kOff, 0, 4, 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(convWBf16 + 2 * kHeadDim, convWGm + vOff, 0, 4, static_cast<uint16_t>(8 * ratio), convVStrideBlk, ubStrideV);

        __gm__ bfloat16_t* csReadBase = convStateGm + static_cast<int64_t>(readSlot) * convStateStride +
                                        static_cast<int64_t>(accepted - 1) * convDim;
        copy_gm_to_ubuf(convInBf16 + 0,            csReadBase + qOff, 0, 3, 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(convInBf16 + kHeadDim,     csReadBase + kOff, 0, 3, 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(convInBf16 + 2 * kHeadDim, csReadBase + vOff, 0, 3, static_cast<uint16_t>(8 * ratio), convVStrideBlk, ubStrideV);

        __gm__ bfloat16_t* qkvBase = wsQkvGm + static_cast<int64_t>(bIdx) * S * convDim;
        __ubuf__ bfloat16_t* qkvDst = convInBf16 + 3 * rowElems;
        copy_gm_to_ubuf(qkvDst + 0,            qkvBase + qOff, 0, static_cast<uint16_t>(S), 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(qkvDst + kHeadDim,     qkvBase + kOff, 0, static_cast<uint16_t>(S), 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(qkvDst + 2 * kHeadDim, qkvBase + vOff, 0, static_cast<uint16_t>(S), static_cast<uint16_t>(8 * ratio), convVStrideBlk, ubStrideV);

        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
        __gm__ bfloat16_t* csWriteBase = convStateOutGm + static_cast<int64_t>(writeSlot) * convStateStride;
        __ubuf__ bfloat16_t* csSrc = convInBf16 + rowElems;
        copy_ubuf_to_gm(csWriteBase + qOff, csSrc + 0,            0, static_cast<uint16_t>(convStateLen), 8, ubStrideQ, convStrideBlk);
        copy_ubuf_to_gm(csWriteBase + kOff, csSrc + kHeadDim,     0, static_cast<uint16_t>(convStateLen), 8, ubStrideQ, convStrideBlk);
        copy_ubuf_to_gm(csWriteBase + vOff, csSrc + 2 * kHeadDim, 0, static_cast<uint16_t>(convStateLen), static_cast<uint16_t>(8 * ratio), ubStrideV, convVStrideBlk);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        const uint8_t wRep = static_cast<uint8_t>(4 * tilesPerGrp * 2);
        vconv_bf162f32(convWFp32, convWBf16, wRep, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);

        const uint8_t rowRep = static_cast<uint8_t>(tilesPerGrp * 2);
        for (int32_t t0 = 0; t0 < S; t0 += chunkS) {
          const int32_t cs = (S - t0 < chunkS) ? (S - t0) : chunkS;
          const uint8_t inRep  = static_cast<uint8_t>((cs + 3) * tilesPerGrp * 2);
          const uint8_t outRep = static_cast<uint8_t>(cs * tilesPerGrp * 2);

          vconv_bf162f32(convInFp32, convInBf16 + t0 * rowElems, inRep, 1, 1, 8, 4);
          pipe_barrier(PIPE_V);

          for (int32_t ct = 0; ct < cs; ++ct) {
            __ubuf__ float* aRow = convAcc + ct * rowElems;
            __ubuf__ float* in0  = convInFp32 + ct * rowElems;
            vmul(aRow, convWFp32 + 0 * rowElems, in0 + 0 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vmla(aRow, convWFp32 + 1 * rowElems, in0 + 1 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vmla(aRow, convWFp32 + 2 * rowElems, in0 + 2 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vmla(aRow, convWFp32 + 3 * rowElems, in0 + 3 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
          }

          vmuls(convTmp, convAcc, -1.0f, outRep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
          vexp(convTmp, convTmp, outRep, 1, 1, 8, 8);         pipe_barrier(PIPE_V);
          vadds(convTmp, convTmp, 1.0f, outRep, 1, 1, 8, 8);  pipe_barrier(PIPE_V);
          vdiv(convAcc, convAcc, convTmp, outRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);

          vconv_f322bf16r(convOutBf16, convAcc, outRep, 1, 1, 4, 8);
          pipe_barrier(PIPE_V);

          for (int32_t ct = 0; ct < cs; ++ct) {
            __ubuf__ bfloat16_t* srcRow = convOutBf16 + ct * rowElems;
            vconv_bf162f32(qAllFp32 + (vgi * S + t0 + ct) * kHeadDim, srcRow + 0,        2, 1, 1, 8, 4);
            vconv_bf162f32(kAllFp32 + (vgi * S + t0 + ct) * kHeadDim, srcRow + kHeadDim, 2, 1, 1, 8, 4);
            for (int32_t lv = 0; lv < ratio; ++lv) {
              auto* vDstU16 = reinterpret_cast<__ubuf__ uint16_t*>(vAllBf16 + ((vgi * ratio + lv) * S + t0 + ct) * kHeadDim);
              auto* vSrcU16 = reinterpret_cast<__ubuf__ uint16_t*>(srcRow + (2 + lv) * kHeadDim);
              vor(vDstU16, vSrcU16, vSrcU16, 1, 1, 1, 1, 8, 8, 8);
            }
          }
          pipe_barrier(PIPE_V);
        }

        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        convLoopEventPending = true;
      }
      if (convLoopEventPending) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        convLoopEventPending = false;
      }
      if (zeroOutPending) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      }
      if (validCount == 0) {
        if (!wave1BWaited) CrossCoreWaitFlag(kFlagWave1BReady);
        CrossCoreWaitFlag(kFlagWave2Ready);
        pipe_barrier(PIPE_ALL);
        return;
      }
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);

      auto* accBuf = reinterpret_cast<__ubuf__ float*>(kUbAcc);
      NormalizeQkRows<true>(validGrpCount * S, qAllFp32, accBuf,
                            reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                            reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
      NormalizeQkRows<false>(validGrpCount * S, kAllFp32, accBuf,
                             reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                             reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
    }

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    float decayReg[64];
    float betaReg[64];
    PrecomputeGatesFromWsBa(validCount, S, NV, baStride, vBi, vHv, wsBaGm, decayReg, betaReg);

    int32_t initBuf = 0;
    bool outStorePending = false;
    bool zWaitFree = false;
    auto* zCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache);

    for (int32_t k = 0; k < validCount; ++k) {
      const int32_t bIdx = vBi[k];
      const int32_t hv   = vHv[k];
      const int32_t gi   = vGrpIdx[k];
      const int32_t lv   = vLv[k];
      const bool hasNext = (k + 1 < validCount);

      if (k > 0) {
        if (zWaitFree) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); zWaitFree = false; }
        copy_gm_to_ubuf(zCache,
                        wsZGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                        0, static_cast<uint16_t>(S), 8, zOutStrideBlk, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      }

      __gm__ StateT* nextHInitGm = hasNext
          ? (ssmStateGm + vReadCp[k + 1] * ssmCpStride + static_cast<int64_t>(vHv[k + 1]) * kSsmElems)
          : nullptr;

      initBuf = RunHeadRecurrentFast<Fla, StaticS, StateT>(
          S, initBuf, (k > 0), hasNext, false, nextHInitGm,
          qAllFp32 + gi * S * kHeadDim, kAllFp32 + gi * S * kHeadDim,
          vAllBf16 + (gi * ratio + lv) * S * kHeadDim,
          decayReg + k * S, betaReg + k * S,
          ssmStateOutGm + vWriteCp[k] * ssmCpStride + static_cast<int64_t>(hv) * kSsmElems,
          ssmCpStride);

      if (k == 0) {
        if (!wave1BWaited) { CrossCoreWaitFlag(kFlagWave1BReady); wave1BWaited = true; }
        CrossCoreWaitFlag(kFlagWave2Ready);
        wave2Waited = true;
        copy_gm_to_ubuf(zCache,
                        wsZGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                        0, static_cast<uint16_t>(S), 8, zOutStrideBlk, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      }

      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      if (outStorePending) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); outStorePending = false; }
      BatchedRmsNormSiluMtp(S);
      if (hasNext) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); zWaitFree = true; }
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache),
                      0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      outStorePending = true;
    }

    if (!wave1BWaited) CrossCoreWaitFlag(kFlagWave1BReady);
    if (!wave2Waited) CrossCoreWaitFlag(kFlagWave2Ready);
    if (outStorePending) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    pipe_barrier(PIPE_ALL);
    return;
  }

  // ---- GENERAL STREAMING PATH (large G or large S up to S=17) ----
  CrossCoreWaitFlag(kFlagWave1AReady);
  if (!allInWave1A) {
    CrossCoreWaitFlag(kFlagWave1BReady);
    wave1BWaited = true;
  }

  const bool keepAllVInUb = (S * 1024 + ratio * S * 256 <= kUbQkRegionSize);
  auto* qCacheFp32  = reinterpret_cast<__ubuf__ float*>(kUbQkRegion);
  auto* kCacheFp32  = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + (keepAllVInUb ? S * 512 : 8704));
  auto* vRegionBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(
      kUbQkRegion + (keepAllVInUb ? S * 1024 : 17408));

  bool outStorePending = false;
  int32_t curInitBuf = 0;
  bool hBufHasPendingMte3[2] = {false, false};

  for (int32_t g = gStart; g < gEnd; ++g) {
    const int32_t bIdx = g / NK;
    const int32_t hk = g % NK;
    const int32_t hv0 = hk * ratio;
    const int32_t readSlot = meta.rConv[bIdx];
    const int32_t writeSlot = meta.wConv[bIdx];
    const int32_t accepted = meta.acc[bIdx];

    if (!meta.valid[bIdx]) {
      auto* outCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache);
      if (outStorePending) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); outStorePending = false; }
      vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(outCache),
                 static_cast<uint16_t>(0), static_cast<uint8_t>(S), 1, 1, 8, 8);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      for (int32_t lv = 0; lv < ratio; ++lv) {
        copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * S * vWidth + (hv0 + lv) * kHeadDim,
                        outCache, 0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
      }
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      outStorePending = true;
      continue;
    }

    const int32_t convBuf = curInitBuf ^ 1;
    const int32_t convBufAddr = (convBuf == 0) ? kUbH0 : kUbH1;
    const int32_t initBufAddr = (curInitBuf == 0) ? kUbH0 : kUbH1;

    const int64_t readCp = static_cast<int64_t>(readSlot) * S + (accepted - 1);
    const int64_t writeCpBase = static_cast<int64_t>(writeSlot) * S;
    if (hBufHasPendingMte3[curInitBuf]) {
      if (curInitBuf == 0) {
        if constexpr (mega_gdn_mtp_opt::IsSameType<StateT, float>::value) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      } else {
        if constexpr (mega_gdn_mtp_opt::IsSameType<StateT, float>::value) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
      }
      hBufHasPendingMte3[curInitBuf] = false;
    }
    LoadState16K<StateT>(reinterpret_cast<__ubuf__ float*>(initBufAddr),
                         ssmStateGm + readCp * ssmCpStride + static_cast<int64_t>(hv0) * kSsmElems);
    if (curInitBuf == 0) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    else                 set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    if (hBufHasPendingMte3[convBuf]) {
      if (convBuf == 0) {
        if constexpr (mega_gdn_mtp_opt::IsSameType<StateT, float>::value) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      } else {
        if constexpr (mega_gdn_mtp_opt::IsSameType<StateT, float>::value) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
      }
      hBufHasPendingMte3[convBuf] = false;
    }

    auto* convWFp32   = reinterpret_cast<__ubuf__ float*>(convBufAddr);
    auto* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
    auto* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(convBufAddr + 12288);
    auto* convInFp32  = reinterpret_cast<__ubuf__ float*>(convBufAddr + 43008);
    auto* convAcc     = reinterpret_cast<__ubuf__ float*>(kUbAcc);
    auto* convTmp     = reinterpret_cast<__ubuf__ float*>(kUbAcc + 8192);
    auto* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbBrcVec);

    const int32_t qOff = hk * kHeadDim;
    const int32_t kOff = (NK + hk) * kHeadDim;
    const int32_t vOff = (2 * NK + hv0) * kHeadDim;

    copy_gm_to_ubuf(convWBf16 + 0,            convWGm + qOff, 0, 4, 8, convStrideBlk, ubStrideQ);
    copy_gm_to_ubuf(convWBf16 + kHeadDim,     convWGm + kOff, 0, 4, 8, convStrideBlk, ubStrideQ);
    copy_gm_to_ubuf(convWBf16 + 2 * kHeadDim, convWGm + vOff, 0, 4, static_cast<uint16_t>(8 * ratio), convVStrideBlk, ubStrideV);

    __gm__ bfloat16_t* csReadBase = convStateGm + static_cast<int64_t>(readSlot) * convStateStride +
                                    static_cast<int64_t>(accepted - 1) * convDim;
    copy_gm_to_ubuf(convInBf16 + 0,            csReadBase + qOff, 0, 3, 8, convStrideBlk, ubStrideQ);
    copy_gm_to_ubuf(convInBf16 + kHeadDim,     csReadBase + kOff, 0, 3, 8, convStrideBlk, ubStrideQ);
    copy_gm_to_ubuf(convInBf16 + 2 * kHeadDim, csReadBase + vOff, 0, 3, static_cast<uint16_t>(8 * ratio), convVStrideBlk, ubStrideV);

    __gm__ bfloat16_t* qkvBase = wsQkvGm + static_cast<int64_t>(bIdx) * S * convDim;
    __ubuf__ bfloat16_t* qkvDst = convInBf16 + 3 * rowElems;
    copy_gm_to_ubuf(qkvDst + 0,            qkvBase + qOff, 0, static_cast<uint16_t>(S), 8, convStrideBlk, ubStrideQ);
    copy_gm_to_ubuf(qkvDst + kHeadDim,     qkvBase + kOff, 0, static_cast<uint16_t>(S), 8, convStrideBlk, ubStrideQ);
    copy_gm_to_ubuf(qkvDst + 2 * kHeadDim, qkvBase + vOff, 0, static_cast<uint16_t>(S), static_cast<uint16_t>(8 * ratio), convVStrideBlk, ubStrideV);

    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    __gm__ bfloat16_t* csWriteBase = convStateOutGm + static_cast<int64_t>(writeSlot) * convStateStride;
    __ubuf__ bfloat16_t* csSrc = convInBf16 + rowElems;
    copy_ubuf_to_gm(csWriteBase + qOff, csSrc + 0,            0, static_cast<uint16_t>(convStateLen), 8, ubStrideQ, convStrideBlk);
    copy_ubuf_to_gm(csWriteBase + kOff, csSrc + kHeadDim,     0, static_cast<uint16_t>(convStateLen), 8, ubStrideQ, convStrideBlk);
    copy_ubuf_to_gm(csWriteBase + vOff, csSrc + 2 * kHeadDim, 0, static_cast<uint16_t>(convStateLen), static_cast<uint16_t>(8 * ratio), ubStrideV, convVStrideBlk);
    // Drain convStateOutGm MTE3 reads of convInBf16 (convBufAddr+12288) before RunHeadRecurrent overwrites hDst=convBufAddr on PIPE_V.
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    const uint8_t wRep = static_cast<uint8_t>(4 * tilesPerGrp * 2);
    vconv_bf162f32(convWFp32, convWBf16, wRep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);

    const uint8_t rowRep = static_cast<uint8_t>(tilesPerGrp * 2);
    for (int32_t t0 = 0; t0 < S; t0 += chunkS) {
      const int32_t cs = (S - t0 < chunkS) ? (S - t0) : chunkS;
      const uint8_t inRep  = static_cast<uint8_t>((cs + 3) * tilesPerGrp * 2);
      const uint8_t outRep = static_cast<uint8_t>(cs * tilesPerGrp * 2);

      vconv_bf162f32(convInFp32, convInBf16 + t0 * rowElems, inRep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);

      for (int32_t ct = 0; ct < cs; ++ct) {
        __ubuf__ float* aRow = convAcc + ct * rowElems;
        __ubuf__ float* in0  = convInFp32 + ct * rowElems;
        vmul(aRow, convWFp32 + 0 * rowElems, in0 + 0 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmla(aRow, convWFp32 + 1 * rowElems, in0 + 1 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmla(aRow, convWFp32 + 2 * rowElems, in0 + 2 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmla(aRow, convWFp32 + 3 * rowElems, in0 + 3 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
      }

      vmuls(convTmp, convAcc, -1.0f, outRep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
      vexp(convTmp, convTmp, outRep, 1, 1, 8, 8);         pipe_barrier(PIPE_V);
      vadds(convTmp, convTmp, 1.0f, outRep, 1, 1, 8, 8);  pipe_barrier(PIPE_V);
      vdiv(convAcc, convAcc, convTmp, outRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);

      if (!keepAllVInUb && t0 > 0) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
      vconv_f322bf16r(convOutBf16, convAcc, outRep, 1, 1, 4, 8);
      pipe_barrier(PIPE_V);

      if (!keepAllVInUb) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        __gm__ bfloat16_t* coBase = wsQkvGm + static_cast<int64_t>(bIdx * S + t0) * convDim;
        copy_ubuf_to_gm(coBase + vOff, convOutBf16 + 2 * kHeadDim, 0, static_cast<uint16_t>(cs), static_cast<uint16_t>(8 * ratio), ubStrideV, convVStrideBlk);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
      }

      for (int32_t ct = 0; ct < cs; ++ct) {
        __ubuf__ bfloat16_t* srcRow = convOutBf16 + ct * rowElems;
        vconv_bf162f32(qCacheFp32 + (t0 + ct) * kHeadDim, srcRow + 0,        2, 1, 1, 8, 4);
        vconv_bf162f32(kCacheFp32 + (t0 + ct) * kHeadDim, srcRow + kHeadDim, 2, 1, 1, 8, 4);
        if (keepAllVInUb) {
          for (int32_t lv = 0; lv < ratio; ++lv) {
            auto* vDstU16 = reinterpret_cast<__ubuf__ uint16_t*>(vRegionBf16 + (lv * S + t0 + ct) * kHeadDim);
            auto* vSrcU16 = reinterpret_cast<__ubuf__ uint16_t*>(srcRow + (2 + lv) * kHeadDim);
            vor(vDstU16, vSrcU16, vSrcU16, 1, 1, 1, 1, 8, 8, 8);
          }
        }
      }
      pipe_barrier(PIPE_V);
    }

    if (!keepAllVInUb) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
    }

    NormalizeQkRows<true>(S,  qCacheFp32, convAcc,
                          reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                          reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
    NormalizeQkRows<false>(S, kCacheFp32, convAcc,
                           reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                           reinterpret_cast<__ubuf__ float*>(kUbBrcRms));

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    int32_t gBi[4], gHv[4];
    for (int32_t lv = 0; lv < ratio; ++lv) { gBi[lv] = bIdx; gHv[lv] = hv0 + lv; }
    float grpDecay[4 * kMaxS];
    float grpBeta[4 * kMaxS];
    PrecomputeGatesFromWsBa(ratio, S, NV, baStride, gBi, gHv, wsBaGm, grpDecay, grpBeta);

    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);

    int32_t headInitBuf = curInitBuf;
    bool hasNextGrp = false;
    for (int32_t ng = g + 1; ng < gEnd; ++ng) {
      if (meta.valid[ng / NK]) {
        hasNextGrp = true;
        break;
      }
    }

    for (int32_t lv = 0; lv < ratio; ++lv) {
      const int32_t hv = hv0 + lv;
      const bool hasNextHead = (lv + 1 < ratio);
      const bool nextIsNewGrp = (!hasNextHead) && hasNextGrp;

      auto* zCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache);
      if (wave2Waited) {
        copy_gm_to_ubuf(zCache,
                        wsZGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                        0, static_cast<uint16_t>(S), 8, zOutStrideBlk, 0);
      }
      __ubuf__ bfloat16_t* vHeadBf16 = keepAllVInUb ? (vRegionBf16 + lv * S * kHeadDim) : vRegionBf16;
      if (!keepAllVInUb) {
        copy_gm_to_ubuf(vHeadBf16,
                        wsQkvGm + static_cast<int64_t>(bIdx) * S * convDim + (2 * NK + hv) * kHeadDim,
                        0, static_cast<uint16_t>(S), 8, convStrideBlk, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      } else if (wave2Waited) {
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      }

      __gm__ StateT* nextHInitGm = hasNextHead
          ? (ssmStateGm + readCp * ssmCpStride + static_cast<int64_t>(hv + 1) * kSsmElems)
          : nullptr;

      const int32_t nextInitBuf = RunHeadRecurrent<Fla, StaticS, StateT>(
          S, headInitBuf, (lv > 0), hasNextHead, nextIsNewGrp, nextHInitGm,
          qCacheFp32, kCacheFp32, vHeadBf16,
          grpDecay + lv * S, grpBeta + lv * S,
          ssmStateOutGm + writeCpBase * ssmCpStride + static_cast<int64_t>(hv) * kSsmElems,
          ssmCpStride);

      if (!wave2Waited) {
        if (!wave1BWaited) { CrossCoreWaitFlag(kFlagWave1BReady); wave1BWaited = true; }
        CrossCoreWaitFlag(kFlagWave2Ready);
        wave2Waited = true;
        copy_gm_to_ubuf(zCache,
                        wsZGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                        0, static_cast<uint16_t>(S), 8, zOutStrideBlk, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      } else if (keepAllVInUb) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      }
      if (outStorePending) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); outStorePending = false; }
      BatchedRmsNormSiluMtp(S);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache),
                      0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      outStorePending = true;

      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);

      if (nextIsNewGrp) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        hBufHasPendingMte3[0] = true;
        hBufHasPendingMte3[1] = true;
        curInitBuf = nextInitBuf ^ 1;
      }
      headInitBuf = nextInitBuf;
    }
  }

  if (!wave1BWaited) CrossCoreWaitFlag(kFlagWave1BReady);
  if (!wave2Waited) CrossCoreWaitFlag(kFlagWave2Ready);
  if (outStorePending) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
  pipe_barrier(PIPE_ALL);
}

// ============================================================================
// HEAD_BALANCED SUB-HELPERS: Sub-Range Parallel Conv1d & SSM Stage Runner
// ============================================================================
__aicore__ inline void MapConvSubTile(
    int32_t localTile, int32_t hkBeg, int32_t hkEnd, int32_t NK, int32_t ratio,
    int32_t& actualTile, int32_t& blockId) {
  const int32_t hkSpan = hkEnd - hkBeg;
  if (localTile < hkSpan) {
    actualTile = hkBeg + localTile;
    blockId = 0;  // Q
  } else if (localTile < 2 * hkSpan) {
    actualTile = NK + hkBeg + (localTile - hkSpan);
    blockId = 1;  // K
  } else {
    actualTile = 2 * NK + hkBeg * ratio + (localTile - 2 * hkSpan);
    blockId = 2;  // V
  }
}

template <int32_t StaticS>
__aicore__ inline void RunHeadBalancedConv1dStage(
    int32_t coreIdx, int32_t coreNum, int32_t B, int32_t S, int32_t NK, int32_t NV,
    int32_t hkBeg, int32_t hkEnd,
    const MtpBatchMeta& meta,
    __gm__ bfloat16_t* wsQkvGm,
    __gm__ bfloat16_t* wsConvOutGm,
    __gm__ bfloat16_t* convWGm,
    __gm__ bfloat16_t* convStateGm,
    __gm__ bfloat16_t* convStateOutGm) {
  if (hkBeg >= hkEnd) {
    return;
  }
  const int32_t ratio = NV / NK;
  const int32_t hkSpan = hkEnd - hkBeg;
  const int32_t subTilesPerBatch = 2 * hkSpan + hkSpan * ratio;
  const int32_t convDim = (2 * NK + NV) * kHeadDim;
  const int32_t convStateLen = S + 2;
  const int32_t convStateStride = convStateLen * convDim;

  const int32_t totalConvTasks = B * subTilesPerBatch;
  const int32_t cStart = (coreIdx * totalConvTasks) / coreNum;
  const int32_t cEnd   = ((coreIdx + 1) * totalConvTasks) / coreNum;

  if constexpr (StaticS == 4) {
    auto* convWFp32  = reinterpret_cast<__ubuf__ float*>(kUbH1);
    auto* convInFp32 = reinterpret_cast<__ubuf__ float*>(kUbH1 + 8192);
    auto* convAcc    = reinterpret_cast<__ubuf__ float*>(kUbH1 + 24576);
    auto* convTmp    = reinterpret_cast<__ubuf__ float*>(kUbH1 + 40960);

    int32_t idx = cStart;
    int32_t pp = 0;
    bool slotPending[2] = {false, false};
    while (idx < cEnd) {
      const int32_t bIdx = idx / subTilesPerBatch;
      const int32_t lTile0 = idx % subTilesPerBatch;
      int32_t actualTile0 = 0, blk0 = 0;
      MapConvSubTile(lTile0, hkBeg, hkEnd, NK, ratio, actualTile0, blk0);
      int32_t T = 1;
      while (T < 4 && (idx + T) < cEnd && ((idx + T) / subTilesPerBatch) == bIdx) {
        int32_t aT = 0, bT = 0;
        MapConvSubTile((idx + T) % subTilesPerBatch, hkBeg, hkEnd, NK, ratio, aT, bT);
        if (bT != blk0 || aT != actualTile0 + T) break;
        ++T;
      }
      if (!meta.valid[bIdx]) {
        idx += T;
        continue;
      }
      const int32_t rSlot = meta.rConv[bIdx];
      const int32_t wSlot = meta.wConv[bIdx];
      const int32_t accepted = meta.acc[bIdx];
      const int32_t chOff = actualTile0 * kHeadDim;
      const int32_t rowElems = T * kHeadDim;
      const uint16_t lenBlk = static_cast<uint16_t>(T * 8);
      const uint16_t gmGapBlk = static_cast<uint16_t>((convDim - T * kHeadDim) / 16);

      const int32_t slotBase = kUbH0 + pp * 32768;
      auto* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(slotBase);
      auto* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(slotBase + 4096);
      auto* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(slotBase + 16384);

      if (slotPending[pp]) {
        if (pp == 0) {
          wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
          wait_flag(PIPE_MTE3, PIPE_V,    EVENT_ID0);
        } else {
          wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
          wait_flag(PIPE_MTE3, PIPE_V,    EVENT_ID1);
        }
        slotPending[pp] = false;
      }

      copy_gm_to_ubuf(convWBf16, convWGm + chOff, 0, 4, lenBlk, gmGapBlk, 0);
      copy_gm_to_ubuf(convInBf16,
                      convStateGm + static_cast<int64_t>(rSlot) * convStateStride +
                          static_cast<int64_t>(accepted - 1) * convDim + chOff,
                      0, 3, lenBlk, gmGapBlk, 0);
      copy_gm_to_ubuf(convInBf16 + 3 * rowElems,
                      wsQkvGm + static_cast<int64_t>(bIdx) * 4 * convDim + chOff,
                      0, 4, lenBlk, gmGapBlk, 0);
      if (pp == 0) {
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        set_flag(PIPE_MTE2, PIPE_V,    EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
      } else {
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        set_flag(PIPE_MTE2, PIPE_V,    EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
      }

      copy_ubuf_to_gm(convStateOutGm + static_cast<int64_t>(wSlot) * convStateStride + chOff,
                      convInBf16 + rowElems, 0, 6, lenBlk, 0, gmGapBlk);

      if (pp == 0) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      else         wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

      const uint8_t wRep   = static_cast<uint8_t>(4 * T * 2);
      const uint8_t inRep  = static_cast<uint8_t>(7 * T * 2);
      const uint8_t rowRep = static_cast<uint8_t>(T * 2);
      const uint8_t outRep = static_cast<uint8_t>(4 * T * 2);

      vconv_bf162f32(convWFp32,  convWBf16,  wRep,  1, 1, 8, 4);
      vconv_bf162f32(convInFp32, convInBf16, inRep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);

      for (int32_t t = 0; t < 4; ++t) {
        __ubuf__ float* aRow = convAcc + t * rowElems;
        __ubuf__ float* in0  = convInFp32 + t * rowElems;
        vmul(aRow, convWFp32 + 0 * rowElems, in0 + 0 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmla(aRow, convWFp32 + 1 * rowElems, in0 + 1 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmla(aRow, convWFp32 + 2 * rowElems, in0 + 2 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmla(aRow, convWFp32 + 3 * rowElems, in0 + 3 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
      }

      vmuls(convTmp, convAcc, -1.0f, outRep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
      vexp(convTmp, convTmp, outRep, 1, 1, 8, 8);         pipe_barrier(PIPE_V);
      vadds(convTmp, convTmp, 1.0f, outRep, 1, 1, 8, 8);  pipe_barrier(PIPE_V);
      vdiv(convAcc, convAcc, convTmp, outRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
      vconv_f322bf16r(convOutBf16, convAcc, outRep, 1, 1, 4, 8); pipe_barrier(PIPE_V);

      if (pp == 0) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
      }
      copy_ubuf_to_gm(wsConvOutGm + static_cast<int64_t>(bIdx) * 4 * convDim + chOff,
                      convOutBf16, 0, 4, lenBlk, 0, gmGapBlk);
      // Always arm MTE3->MTE2 and MTE3->V (including the final tile!) so callers that
      // immediately LoadState16K into kUbH0 cannot clobber in-flight convStateOut/wsConvOut stores.
      if (pp == 0) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_V,    EVENT_ID0);
      } else {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_V,    EVENT_ID1);
      }
      slotPending[pp] = true;
      pp ^= 1;
      idx += T;
    }
    if (slotPending[0]) {
      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
      wait_flag(PIPE_MTE3, PIPE_V,    EVENT_ID0);
    }
    if (slotPending[1]) {
      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
      wait_flag(PIPE_MTE3, PIPE_V,    EVENT_ID1);
    }
  } else {
    auto* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbH0);
    auto* convWFp32   = reinterpret_cast<__ubuf__ float*>(kUbH0 + 4096);
    auto* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbH0 + 16384);
    auto* convInFp32  = reinterpret_cast<__ubuf__ float*>(kUbH1);
    auto* convAcc     = reinterpret_cast<__ubuf__ float*>(kUbH1 + 32768);
    auto* convTmp     = reinterpret_cast<__ubuf__ float*>(kUbAcc);
    auto* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbH0 + 49152);

    const int32_t maxT = (S <= 4) ? 4 : ((S <= 8) ? 2 : 1);
    int32_t idx = cStart;
    bool prevStorePending = false;
    while (idx < cEnd) {
      const int32_t bIdx = idx / subTilesPerBatch;
      const int32_t lTile0 = idx % subTilesPerBatch;
      int32_t actualTile0 = 0, blk0 = 0;
      MapConvSubTile(lTile0, hkBeg, hkEnd, NK, ratio, actualTile0, blk0);
      int32_t T = 1;
      while (T < maxT && (idx + T) < cEnd && ((idx + T) / subTilesPerBatch) == bIdx) {
        int32_t aT = 0, bT = 0;
        MapConvSubTile((idx + T) % subTilesPerBatch, hkBeg, hkEnd, NK, ratio, aT, bT);
        if (bT != blk0 || aT != actualTile0 + T) break;
        ++T;
      }
      if (!meta.valid[bIdx]) {
        idx += T;
        continue;
      }
      const int32_t rSlot = meta.rConv[bIdx];
      const int32_t wSlot = meta.wConv[bIdx];
      const int32_t accepted = meta.acc[bIdx];
      const int32_t chOff = actualTile0 * kHeadDim;
      const int32_t rowElems = T * kHeadDim;
      const uint16_t lenBlk = static_cast<uint16_t>(T * 8);
      const uint16_t gmGapBlk = static_cast<uint16_t>((convDim - T * kHeadDim) / 16);

      if (prevStorePending) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_V,    EVENT_ID2);
        prevStorePending = false;
      }

      copy_gm_to_ubuf(convWBf16, convWGm + chOff, 0, 4, lenBlk, gmGapBlk, 0);
      copy_gm_to_ubuf(convInBf16,
                      convStateGm + static_cast<int64_t>(rSlot) * convStateStride +
                          static_cast<int64_t>(accepted - 1) * convDim + chOff,
                      0, 3, lenBlk, gmGapBlk, 0);
      copy_gm_to_ubuf(convInBf16 + 3 * rowElems,
                      wsQkvGm + static_cast<int64_t>(bIdx) * S * convDim + chOff,
                      0, static_cast<uint16_t>(S), lenBlk, gmGapBlk, 0);
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
      copy_ubuf_to_gm(convStateOutGm + static_cast<int64_t>(wSlot) * convStateStride + chOff,
                      convInBf16 + rowElems,
                      0, static_cast<uint16_t>(convStateLen), lenBlk, 0, gmGapBlk);

      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      const uint8_t wRep   = static_cast<uint8_t>(4 * T * 2);
      const uint8_t inRep  = static_cast<uint8_t>((S + 3) * T * 2);
      const uint8_t rowRep = static_cast<uint8_t>(T * 2);
      const uint8_t outRep = static_cast<uint8_t>(S * T * 2);

      vconv_bf162f32(convWFp32,  convWBf16,  wRep,  1, 1, 8, 4);
      vconv_bf162f32(convInFp32, convInBf16, inRep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);

      for (int32_t t = 0; t < S; ++t) {
        __ubuf__ float* aRow = convAcc + t * rowElems;
        __ubuf__ float* in0  = convInFp32 + t * rowElems;
        vmul(aRow, convWFp32 + 0 * rowElems, in0 + 0 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmla(aRow, convWFp32 + 1 * rowElems, in0 + 1 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmla(aRow, convWFp32 + 2 * rowElems, in0 + 2 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmla(aRow, convWFp32 + 3 * rowElems, in0 + 3 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
      }

      vmuls(convTmp, convAcc, -1.0f, outRep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
      vexp(convTmp, convTmp, outRep, 1, 1, 8, 8);         pipe_barrier(PIPE_V);
      vadds(convTmp, convTmp, 1.0f, outRep, 1, 1, 8, 8);  pipe_barrier(PIPE_V);
      vdiv(convAcc, convAcc, convTmp, outRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
      vconv_f322bf16r(convOutBf16, convAcc, outRep, 1, 1, 4, 8); pipe_barrier(PIPE_V);

      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      copy_ubuf_to_gm(wsConvOutGm + static_cast<int64_t>(bIdx) * S * convDim + chOff,
                      convOutBf16, 0, static_cast<uint16_t>(S), lenBlk, 0, gmGapBlk);
      // Always arm MTE3->MTE2 and MTE3->V (including the final tile!) so LoadState16K(kUbH0)
      // after SyncAllAiv cannot overwrite convInBf16/convOutBf16 while MTE3 is still reading UB!
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
      set_flag(PIPE_MTE3, PIPE_V,    EVENT_ID2);
      prevStorePending = true;
      idx += T;
    }
    if (prevStorePending) {
      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
      wait_flag(PIPE_MTE3, PIPE_V,    EVENT_ID2);
    }
  }
}

// ============================================================================
// AIV ENGINE 2: HEAD_BALANCED WITH 2-STAGE EARLY-WAKE PIPELINE (B=32 M=128!)
//   - Stage A (wakes at t ≈ 10 us after Wave 1A, hk < splitHk):
//       Phase 1A Conv1d (25% tiles) -> SyncAllAiv(4) -> Phase 2A SSM (2..3 heads/core)!
//       Saves tiny S*128 BF16 readouts into dead V-slots of wsConvOutGm (zero Wave-2 stall!).
//   - Stage B (0-cycle wait for Wave 1B at B=32!):
//       Phase 1B Conv1d (75% tiles) -> SyncAllAiv(7) -> Phase 2B SSM (8 heads/core exact!)
//       + Wave 2 Z-Norm + tiny ~0.8 us deferred Stage-A Z-Norm epilogue!
// ============================================================================
__aicore__ inline int32_t RunHeadRecurrentSplitFp32(
    int32_t initBuf,
    bool prevHeadStoredOtherBuf,
    bool hasNextHead,
    bool waitSplitHalf,
    __gm__ float* nextHInitGm,
    __ubuf__ float* qGrpFp32,
    __ubuf__ float* kGrpFp32,
    __ubuf__ bfloat16_t* vBf16Row,
    const float* headDecay,
    const float* headBeta,
    __gm__ float* ssmWriteBaseGm,
    int64_t ssmCpStepElems);

__aicore__ inline void BatchedRmsNormSiluMtpBatch(
    int32_t M,
    __ubuf__ bfloat16_t* outAll,
    __ubuf__ bfloat16_t* roAll,
    __ubuf__ bfloat16_t* zAll,
    __ubuf__ float* work64K);

template <bool Fla, int32_t StaticS, typename StateT = float>
__aicore__ inline void RunFusedInprojMtpHeadBalanced(
    __gm__ bfloat16_t* wsQkvGm,
    __gm__ bfloat16_t* wsZGm,
    __gm__ bfloat16_t* wsBaGm,
    __gm__ bfloat16_t* wsConvOutGm,
    __gm__ bfloat16_t* wsRoGm,
    __gm__ bfloat16_t* convWGm,
    __gm__ bfloat16_t* convStateGm,
    __gm__ float* aLogGm,
    __gm__ float* dtBiasGm,
    __gm__ StateT* ssmStateGm,
    __gm__ int32_t* readIdxGm,
    __gm__ int32_t* writeIdxGm,
    __gm__ int32_t* acceptedGm,
    __gm__ bfloat16_t* normWGm,
    __gm__ bfloat16_t* convStateOutGm,
    __gm__ StateT* ssmStateOutGm,
    __gm__ bfloat16_t* outGm,
    int32_t B,
    int32_t runtimeS,
    int32_t NK,
    int32_t NV,
    int32_t splitHk,
    int32_t stateIdxWidth,
    int32_t baStride,
    int32_t aivActiveCores,
    int32_t convCacheSlots,
    int32_t ssmCacheSlots) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int32_t coreIdx = static_cast<int32_t>(AscendC::GetBlockIdx());
  const int32_t ratio = NV / NK;
  const bool hasWave1B = (splitHk < NK);
  const bool useAsymInlineConvB16 =
      (StaticS == 4) && (B == 16) && (NK == 8) && (NV == 16) &&
      (aivActiveCores == 48) && (splitHk == 3) && (stateIdxWidth == 1);
  const bool useInlineConv =
      ((StaticS == 4) && !hasWave1B && (ratio <= 2) && (stateIdxWidth == 1)) || useAsymInlineConvB16;
  if (coreIdx >= aivActiveCores) {
    if (useInlineConv) {
      SyncAllAiv(kFlagAivSyncA);
    }
    CrossCoreWaitFlag(kFlagWave1AReady);
    if (!useInlineConv) {
      SyncAllAiv(kFlagAivSyncA);
      if (hasWave1B) {
        CrossCoreWaitFlag(kFlagWave1BReady);
        SyncAllAiv(kFlagAivSyncB);
      }
    } else if (hasWave1B) {
      CrossCoreWaitFlag(kFlagWave1BReady);
    }
    CrossCoreWaitFlag(kFlagWave2Ready);
    return;
  }

  const int32_t S = (StaticS > 0) ? StaticS : runtimeS;
  const int32_t coreNum = aivActiveCores;
  const int32_t convDim = (2 * NK + NV) * kHeadDim;
  const int32_t vWidth = NV * kHeadDim;
  const int64_t ssmCpStride = static_cast<int64_t>(NV) * kSsmElems;
  const int32_t ssmSlotScale = (stateIdxWidth == 2) ? 1 : S;

  const uint16_t convStrideBlk = static_cast<uint16_t>((convDim - kHeadDim) / 16);
  const uint16_t zOutStrideBlk = static_cast<uint16_t>((NV - 1) * 8);

  // Phase 0: Overlap static param load + exp(aLog) with AIC Wave 1A!
  // Note: Do NOT TagNoL2Mtp(convStateOutGm) — 256-B strided stores rely on L2 write-combining!
  if (ShouldBypassL2Mtp<StateT>(B, S, NV)) {
    ssmStateGm    = TagNoL2Mtp(ssmStateGm);
    ssmStateOutGm = TagNoL2Mtp(ssmStateOutGm);
  }
  MtpBatchMeta meta;
  InitStaticParamsAndMeta(normWGm, aLogGm, dtBiasGm, NV,
                          readIdxGm, writeIdxGm, acceptedGm,
                          B, S, stateIdxWidth, convCacheSlots, ssmCacheSlots, meta);

  // ==================== FAST PATH: ZERO-SyncAllAiv INLINE-CONV1D HEAD_BALANCED ====================
  //   - B=1,2,8,32 (2-Wave): standard contiguous head balance, ZERO SyncAllAiv!
  //   - B=16 FP32 (Asymmetric splitHk=3): Team A (16 cores) runs 6 heads (hk 0..2) at Wave 1A (~9 us),
  //     Team B (32 cores) runs 5 heads (hk 3..7, 2 cores/batch) at Wave 1B (~20 us)!
  if constexpr (StaticS == 4) {
    if (useInlineConv) {
      constexpr int32_t kMaxHeadsPerCore = 64;
      constexpr int32_t kGateBufCap = 256;
      constexpr int32_t kUbDefRoOff = kUbQkRegion + 18432;  // 5,248 B free -> 5 x 1 KB deferred roCache!

      const int32_t tilesPerGrp = 2 + ratio;
      const int32_t cRowElems = tilesPerGrp * kHeadDim;
      const int32_t convStateStride = 6 * convDim;
      const uint16_t lenVBlk = static_cast<uint16_t>(ratio * 8);
      const uint16_t convVStrideBlk = static_cast<uint16_t>((convDim - ratio * kHeadDim) / 16);
      const uint16_t ubStrideQ = static_cast<uint16_t>((tilesPerGrp - 1) * 8);
      const uint16_t ubStrideV = static_cast<uint16_t>(2 * 8);
      const uint8_t wRep = static_cast<uint8_t>(4 * tilesPerGrp * 2);
      const uint8_t tRep = static_cast<uint8_t>(tilesPerGrp * 2);

      int32_t vBi[kMaxHeadsPerCore], vHv[kMaxHeadsPerCore], vHk[kMaxHeadsPerCore];
      int32_t vReadSlot[kMaxHeadsPerCore], vWriteSlot[kMaxHeadsPerCore], vAcc[kMaxHeadsPerCore];
      int64_t vReadCp[kMaxHeadsPerCore], vWriteCp[kMaxHeadsPerCore];
      bool vWriteConv[kMaxHeadsPerCore];
      int32_t validCount = 0;

      const bool isTeamB = useAsymInlineConvB16 && (coreIdx >= 16);
      int32_t rawBi[kMaxHeadsPerCore], rawHv[kMaxHeadsPerCore];
      int32_t rawCount = 0;
      if (useAsymInlineConvB16) {
        if (!isTeamB) {
          const int32_t bIdx = coreIdx;
          for (int32_t hv = 0; hv < 6; ++hv) {
            rawBi[rawCount] = bIdx; rawHv[rawCount++] = hv;
          }
        } else {
          const int32_t bIdx = (coreIdx - 16) / 2;
          const int32_t lc = (coreIdx - 16) & 1;
          const int32_t hvStart = (lc == 0) ? 6 : 11;
          for (int32_t hv = hvStart; hv < hvStart + 5; ++hv) {
            rawBi[rawCount] = bIdx; rawHv[rawCount++] = hv;
          }
        }
      } else {
        const int32_t totalHeads = B * NV;
        const int32_t hStart = (coreIdx * totalHeads) / coreNum;
        const int32_t hEnd   = ((coreIdx + 1) * totalHeads) / coreNum;
        for (int32_t hIdx = hStart; hIdx < hEnd; ++hIdx) {
          rawBi[rawCount] = hIdx / NV;
          rawHv[rawCount++] = hIdx % NV;
        }
      }
      bool zeroStorePending = false;
      for (int32_t ri = 0; ri < rawCount; ++ri) {
        const int32_t bIdx = rawBi[ri];
        const int32_t hv = rawHv[ri];
        if (!meta.valid[bIdx]) {
          auto* outCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache);
          if (!zeroStorePending) {
            vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(outCache),
                       static_cast<uint16_t>(0), 4, 1, 1, 8, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            zeroStorePending = true;
          }
          copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * 4 * vWidth + hv * kHeadDim,
                          outCache, 0, 4, 8, 0, zOutStrideBlk);
          continue;
        }
        const int32_t rSlot = meta.rConv[bIdx];
        const int32_t wSlot = meta.wConv[bIdx];
        const int32_t accepted = meta.acc[bIdx];
        vBi[validCount] = bIdx;
        vHv[validCount] = hv;
        vHk[validCount] = hv / ratio;
        vReadSlot[validCount] = rSlot;
        vWriteSlot[validCount] = wSlot;
        vAcc[validCount] = accepted;
        vReadCp[validCount]  = static_cast<int64_t>(rSlot) * 4 + (accepted - 1);
        vWriteCp[validCount] = static_cast<int64_t>(wSlot) * 4;
        vWriteConv[validCount] = ((hv % ratio) == 0);
        ++validCount;
      }
      if (zeroStorePending) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      }

      if (validCount == 0) {
        SyncAllAiv(kFlagAivSyncA);
        CrossCoreWaitFlag(kFlagWave1AReady);
        if (hasWave1B) CrossCoreWaitFlag(kFlagWave1BReady);
        CrossCoreWaitFlag(kFlagWave2Ready);
        pipe_barrier(PIPE_ALL);
        return;
      }

      // Disjoint UB regions inside kUbQkRegion (23,680 B; [0..18,432) active, [18,432..23,552) deferred roCache)
      auto* qGrpFp32    = reinterpret_cast<__ubuf__ float*>(kUbQkRegion);
      auto* kGrpFp32    = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + 2048);
      auto* vGrpBf16    = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 4096);
      auto* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 6144);
      auto* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 10240);

      // Bank-Deconflicted Batched 4-token Conv1d UB layout (ZERO bank conflicts on every repeat!):
      //   convWFp32   : kUbAcc +    0.. 8192 (%1024==512, Banks 16..23; reused as convSiluTmp & convOut4)
      //   convAcc     : kUbAcc + 8448..16640 (%1024==768, Banks 24..31; ends 148,224 <= 148,480 kUbDeltaH1)
      //   convRow0/1  : kUbBrcVec + 256..4352 (%1024==0,  Banks  0.. 7; ends 153,600 <= 153,856 kUbPred)
      auto* convWFp32   = reinterpret_cast<__ubuf__ float*>(kUbAcc);
      auto* convAcc     = reinterpret_cast<__ubuf__ float*>(kUbAcc + 8448);
      auto* convRow0    = reinterpret_cast<__ubuf__ float*>(kUbBrcVec + 256);
      auto* convRow1    = reinterpret_cast<__ubuf__ float*>(kUbBrcVec + 2304);
      auto* convSiluTmp = reinterpret_cast<__ubuf__ float*>(kUbAcc);
      auto* convOut4    = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
      auto* zCache      = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache);

      // Phase 0: Preload Group 0 convW (L2-shared 32 KB) + convState (tiny 3 KB/core -> zero HBM contention!)
      {
        const int32_t hk0 = vHk[0];
        const int32_t hvBase0 = hk0 * ratio;
        const int32_t qOff0 = hk0 * kHeadDim;
        const int32_t kOff0 = (NK + hk0) * kHeadDim;
        const int32_t vOff0 = (2 * NK + hvBase0) * kHeadDim;
        copy_gm_to_ubuf(convWBf16 + 0,            convWGm + qOff0, 0, 4, 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(convWBf16 + kHeadDim,     convWGm + kOff0, 0, 4, 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(convWBf16 + 2 * kHeadDim, convWGm + vOff0, 0, 4, lenVBlk, convVStrideBlk, ubStrideV);

        __gm__ bfloat16_t* csRead0 = convStateGm + static_cast<int64_t>(vReadSlot[0]) * convStateStride +
                                     static_cast<int64_t>(vAcc[0] - 1) * convDim;
        copy_gm_to_ubuf(convInBf16 + 0,            csRead0 + qOff0, 0, 3, 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(convInBf16 + kHeadDim,     csRead0 + kOff0, 0, 3, 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(convInBf16 + 2 * kHeadDim, csRead0 + vOff0, 0, 3, lenVBlk, convVStrideBlk, ubStrideV);
      }
      // Mark completion of csRead0 on MTE2->MTE3 BEFORE issuing H[0] preload, so MTE3 can signal
      // kFlagAivSyncA as soon as the 3 KB csRead0 finishes while MTE2 streams 64 KB H[0] in parallel!
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4);

      // Phase-0 pure-read H[0] preload for 2-Wave / Team A (overlaps AIC Wave 1A AND kFlagAivSyncA!)
      const bool preloadH0Phase0 = (!isTeamB) && (B >= 16);
      if (preloadH0Phase0) {
        LoadState16K<StateT>(reinterpret_cast<__ubuf__ float*>(kUbH0),
                             ssmStateGm + vReadCp[0] * ssmCpStride + static_cast<int64_t>(vHv[0]) * kSsmElems);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      }

      // Non-blocking Phase-0 all-AIV barrier: guarantees every split-K-group reader has finished
      // loading old convState (csRead0) into UB before ANY core passes Wave 1A and writes
      // convStateOutGm, without stalling Team A's 64 KB H[0] preload behind pipe_barrier(PIPE_ALL)!
      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4);
      ffts_cross_core_sync(PIPE_MTE3, static_cast<uint16_t>(0x1u + ((kFlagAivSyncA & 0xfu) << 8)));
      wait_flag_dev(kFlagAivSyncA);

      // WAIT WAVE 1A (Full QKV+BA in 2-Wave, or hk 0..2 + BA in ~8 us for Asymmetric B=32!)
      CrossCoreWaitFlag(kFlagWave1AReady);

      // Precompute ALL gates from L2-hot wsBa (already 100% ready at Wave 1A!)
      float allDecay[kGateBufCap];
      float allBeta[kGateBufCap];
      PrecomputeGatesFromWsBa(validCount, 4, NV, baStride, vBi, vHv, wsBaGm, allDecay, allBeta);

      bool wave1BWaited = !hasWave1B;
      if (isTeamB) {
        // Team B (32 cores): prefetch H[0] during Wave 1B, then wait Wave 1B -> 0 cold stall on wakeup!
        LoadState16K<StateT>(reinterpret_cast<__ubuf__ float*>(kUbH0),
                             ssmStateGm + vReadCp[0] * ssmCpStride + static_cast<int64_t>(vHv[0]) * kSsmElems);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        CrossCoreWaitFlag(kFlagWave1BReady);
        wave1BWaited = true;

        const int32_t hk0 = vHk[0];
        const int32_t hvBase0 = hk0 * ratio;
        const int32_t qOff0 = hk0 * kHeadDim;
        const int32_t kOff0 = (NK + hk0) * kHeadDim;
        const int32_t vOff0 = (2 * NK + hvBase0) * kHeadDim;
        __gm__ bfloat16_t* qkvBase0 = wsQkvGm + static_cast<int64_t>(vBi[0]) * 4 * convDim;
        __ubuf__ bfloat16_t* qkvDst0 = convInBf16 + 3 * cRowElems;
        copy_gm_to_ubuf(qkvDst0 + 0,            qkvBase0 + qOff0, 0, 4, 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(qkvDst0 + kHeadDim,     qkvBase0 + kOff0, 0, 4, 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(qkvDst0 + 2 * kHeadDim, qkvBase0 + vOff0, 0, 4, lenVBlk, convVStrideBlk, ubStrideV);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        if (vWriteConv[0]) {
          set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4);
        }
      } else {
        // Team A / 2-Wave: queue Group 0 L2-hot wsQkv FIRST, then cold H[0] behind it!
        const int32_t hk0 = vHk[0];
        const int32_t hvBase0 = hk0 * ratio;
        const int32_t qOff0 = hk0 * kHeadDim;
        const int32_t kOff0 = (NK + hk0) * kHeadDim;
        const int32_t vOff0 = (2 * NK + hvBase0) * kHeadDim;
        __gm__ bfloat16_t* qkvBase0 = wsQkvGm + static_cast<int64_t>(vBi[0]) * 4 * convDim;
        __ubuf__ bfloat16_t* qkvDst0 = convInBf16 + 3 * cRowElems;
        copy_gm_to_ubuf(qkvDst0 + 0,            qkvBase0 + qOff0, 0, 4, 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(qkvDst0 + kHeadDim,     qkvBase0 + kOff0, 0, 4, 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(qkvDst0 + 2 * kHeadDim, qkvBase0 + vOff0, 0, 4, lenVBlk, convVStrideBlk, ubStrideV);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        if (vWriteConv[0]) {
          set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4);
        }
        if (!preloadH0Phase0) {
          LoadState16K<StateT>(reinterpret_cast<__ubuf__ float*>(kUbH0),
                               ssmStateGm + vReadCp[0] * ssmCpStride + static_cast<int64_t>(vHv[0]) * kSsmElems);
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
      }

      // Defer Wave-2 Z-norm up to 11 heads on FP32 split path (5 in kUbDefRoOff + 3 in kUbRoCache+1024 + 3 in kUbOutCache+1024)
      // -> ZERO loop wsZ / Wave-2 stalls & 1-2 shot vectorized Batched Z-Norm overlapped with last H_4 MTE3!
      constexpr bool kUseAllDeferFp32 = (StaticS == 4) && Fla && mega_gdn_mtp_opt::IsSameType<StateT, float>::value;
      const int32_t deferWave2Heads = kUseAllDeferFp32
          ? 11
          : (useAsymInlineConvB16 ? (isTeamB ? 3 : 5)
                                  : ((B >= 32) ? 5 : ((B >= 16) ? 3 : 0)));
      int32_t defB[11], defHv[11];
      int32_t defCount = 0;

      int32_t initBuf = 0;
      int32_t cachedQkGrp = -1;
      bool convPrefetchedWriteState = vWriteConv[0];
      bool convStateStorePending = false;
      bool convBufWaitV = false;
      bool wave2Waited = false;
      bool outStorePending = false;
      bool zWaitFree = false;

      for (int32_t k = 0; k < validCount; ++k) {
        const int32_t bIdx = vBi[k];
        const int32_t hv   = vHv[k];
        const int32_t hk   = vHk[k];
        const int32_t lv   = hv % ratio;
        const int32_t qkGrp = bIdx * NK + hk;
        const bool needQk = (qkGrp != cachedQkGrp);
        const bool hasNext = (k + 1 < validCount);
        const bool nextNeedsNewGrp = hasNext && ((vBi[k + 1] * NK + vHk[k + 1]) != qkGrp);

        if (needQk) {
          if (convPrefetchedWriteState) {
            const int32_t hvBase = hk * ratio;
            const int32_t qOff = hk * kHeadDim;
            const int32_t kOff = (NK + hk) * kHeadDim;
            const int32_t vOff = (2 * NK + hvBase) * kHeadDim;
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4);
            __gm__ bfloat16_t* csWrite = convStateOutGm + static_cast<int64_t>(vWriteSlot[k]) * convStateStride;
            __ubuf__ bfloat16_t* csSrc = convInBf16 + cRowElems;
            copy_ubuf_to_gm(csWrite + qOff, csSrc + 0,            0, 6, 8, ubStrideQ, convStrideBlk);
            copy_ubuf_to_gm(csWrite + kOff, csSrc + kHeadDim,     0, 6, 8, ubStrideQ, convStrideBlk);
            copy_ubuf_to_gm(csWrite + vOff, csSrc + 2 * kHeadDim, 0, 6, lenVBlk, ubStrideV, convVStrideBlk);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
            convStateStorePending = true;
          }

          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
          // Batched 4-token Double-Buffered Conv1d + 4-token Vectorized SiLU (13 barriers vs 56!)
          const uint8_t all4Rep = static_cast<uint8_t>(4 * tRep);
          vconv_bf162f32(convWFp32, convWBf16, wRep, 1, 1, 8, 4);
          vconv_bf162f32(convRow0,  convInBf16 + 0 * cRowElems, tRep, 1, 1, 8, 4);
          pipe_barrier(PIPE_V);

          // r = 0 -> acc[0] += w[0]*row0; prefetch row1
          vmul(convAcc + 0 * cRowElems, convWFp32 + 0 * cRowElems, convRow0, tRep, 1, 1, 1, 8, 8, 8);
          vconv_bf162f32(convRow1, convInBf16 + 1 * cRowElems, tRep, 1, 1, 8, 4);
          pipe_barrier(PIPE_V);

          // r = 1 -> acc[0] += w[1]*row1, acc[1] = w[0]*row1; prefetch row2
          vmla(convAcc + 0 * cRowElems, convWFp32 + 1 * cRowElems, convRow1, tRep, 1, 1, 1, 8, 8, 8);
          vmul(convAcc + 1 * cRowElems, convWFp32 + 0 * cRowElems, convRow1, tRep, 1, 1, 1, 8, 8, 8);
          vconv_bf162f32(convRow0, convInBf16 + 2 * cRowElems, tRep, 1, 1, 8, 4);
          pipe_barrier(PIPE_V);

          // r = 2 -> acc[0..2]; prefetch row3
          vmla(convAcc + 0 * cRowElems, convWFp32 + 2 * cRowElems, convRow0, tRep, 1, 1, 1, 8, 8, 8);
          vmla(convAcc + 1 * cRowElems, convWFp32 + 1 * cRowElems, convRow0, tRep, 1, 1, 1, 8, 8, 8);
          vmul(convAcc + 2 * cRowElems, convWFp32 + 0 * cRowElems, convRow0, tRep, 1, 1, 1, 8, 8, 8);
          vconv_bf162f32(convRow1, convInBf16 + 3 * cRowElems, tRep, 1, 1, 8, 4);
          pipe_barrier(PIPE_V);

          // r = 3 -> acc[0..3]; prefetch row4
          vmla(convAcc + 0 * cRowElems, convWFp32 + 3 * cRowElems, convRow1, tRep, 1, 1, 1, 8, 8, 8);
          vmla(convAcc + 1 * cRowElems, convWFp32 + 2 * cRowElems, convRow1, tRep, 1, 1, 1, 8, 8, 8);
          vmla(convAcc + 2 * cRowElems, convWFp32 + 1 * cRowElems, convRow1, tRep, 1, 1, 1, 8, 8, 8);
          vmul(convAcc + 3 * cRowElems, convWFp32 + 0 * cRowElems, convRow1, tRep, 1, 1, 1, 8, 8, 8);
          vconv_bf162f32(convRow0, convInBf16 + 4 * cRowElems, tRep, 1, 1, 8, 4);
          pipe_barrier(PIPE_V);

          // r = 4 -> acc[1..3]; prefetch row5
          vmla(convAcc + 1 * cRowElems, convWFp32 + 3 * cRowElems, convRow0, tRep, 1, 1, 1, 8, 8, 8);
          vmla(convAcc + 2 * cRowElems, convWFp32 + 2 * cRowElems, convRow0, tRep, 1, 1, 1, 8, 8, 8);
          vmla(convAcc + 3 * cRowElems, convWFp32 + 1 * cRowElems, convRow0, tRep, 1, 1, 1, 8, 8, 8);
          vconv_bf162f32(convRow1, convInBf16 + 5 * cRowElems, tRep, 1, 1, 8, 4);
          pipe_barrier(PIPE_V);

          // r = 5 -> acc[2..3]; prefetch row6 (last read of convInBf16!)
          vmla(convAcc + 2 * cRowElems, convWFp32 + 3 * cRowElems, convRow1, tRep, 1, 1, 1, 8, 8, 8);
          vmla(convAcc + 3 * cRowElems, convWFp32 + 2 * cRowElems, convRow1, tRep, 1, 1, 1, 8, 8, 8);
          vconv_bf162f32(convRow0, convInBf16 + 6 * cRowElems, tRep, 1, 1, 8, 4);
          pipe_barrier(PIPE_V);

          // r = 6 -> acc[3] finished; convWBf16 & convInBf16 now 100% free!
          vmla(convAcc + 3 * cRowElems, convWFp32 + 3 * cRowElems, convRow0, tRep, 1, 1, 1, 8, 8, 8);
          pipe_barrier(PIPE_V);

          // 4-token vectorized SiLU (reuses dead convWFp32 at kUbAcc + 0 as convSiluTmp & convOut4!)
          vmuls(convSiluTmp, convAcc, -1.0f, all4Rep, 1, 1, 8, 8);         pipe_barrier(PIPE_V);
          vexp(convSiluTmp, convSiluTmp, all4Rep, 1, 1, 8, 8);             pipe_barrier(PIPE_V);
          vadds(convSiluTmp, convSiluTmp, 1.0f, all4Rep, 1, 1, 8, 8);      pipe_barrier(PIPE_V);
          vdiv(convAcc, convAcc, convSiluTmp, all4Rep, 1, 1, 1, 8, 8, 8);  pipe_barrier(PIPE_V);
          vconv_f322bf16r(convOut4, convAcc, all4Rep, 1, 1, 4, 8);         pipe_barrier(PIPE_V);

          for (int32_t ct = 0; ct < 4; ++ct) {
            __ubuf__ bfloat16_t* cRow = convOut4 + ct * cRowElems;
            vconv_bf162f32(qGrpFp32 + ct * kHeadDim, cRow + 0,        2, 1, 1, 8, 4);
            vconv_bf162f32(kGrpFp32 + ct * kHeadDim, cRow + kHeadDim, 2, 1, 1, 8, 4);
            for (int32_t vl = 0; vl < ratio; ++vl) {
              auto* vDstU16 = reinterpret_cast<__ubuf__ uint16_t*>(vGrpBf16 + (vl * 4 + ct) * kHeadDim);
              auto* vSrcU16 = reinterpret_cast<__ubuf__ uint16_t*>(cRow + (2 + vl) * kHeadDim);
              vor(vDstU16, vSrcU16, vSrcU16, 1, 1, 1, 1, 8, 8, 8);
            }
          }
          pipe_barrier(PIPE_V);

          set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
          convBufWaitV = true;

          NormalizeQkRows<true>(4,  qGrpFp32, reinterpret_cast<__ubuf__ float*>(kUbAcc),
                                reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                                reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
          NormalizeQkRows<false>(4, kGrpFp32, reinterpret_cast<__ubuf__ float*>(kUbAcc),
                                 reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                                 reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
          cachedQkGrp = qkGrp;
        }

        if (nextNeedsNewGrp) {
          if (convStateStorePending) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
            convStateStorePending = false;
          }
          if (convBufWaitV) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
            convBufWaitV = false;
          }
          const int32_t nb = vBi[k + 1];
          const int32_t nhk = vHk[k + 1];
          const int32_t nhvBase = nhk * ratio;
          const int32_t nqOff = nhk * kHeadDim;
          const int32_t nkOff = (NK + nhk) * kHeadDim;
          const int32_t nvOff = (2 * NK + nhvBase) * kHeadDim;
          copy_gm_to_ubuf(convWBf16 + 0,            convWGm + nqOff, 0, 4, 8, convStrideBlk, ubStrideQ);
          copy_gm_to_ubuf(convWBf16 + kHeadDim,     convWGm + nkOff, 0, 4, 8, convStrideBlk, ubStrideQ);
          copy_gm_to_ubuf(convWBf16 + 2 * kHeadDim, convWGm + nvOff, 0, 4, lenVBlk, convVStrideBlk, ubStrideV);

          __gm__ bfloat16_t* nCsRead = convStateGm + static_cast<int64_t>(vReadSlot[k + 1]) * convStateStride +
                                       static_cast<int64_t>(vAcc[k + 1] - 1) * convDim;
          copy_gm_to_ubuf(convInBf16 + 0,            nCsRead + nqOff, 0, 3, 8, convStrideBlk, ubStrideQ);
          copy_gm_to_ubuf(convInBf16 + kHeadDim,     nCsRead + nkOff, 0, 3, 8, convStrideBlk, ubStrideQ);
          copy_gm_to_ubuf(convInBf16 + 2 * kHeadDim, nCsRead + nvOff, 0, 3, lenVBlk, convVStrideBlk, ubStrideV);

          __gm__ bfloat16_t* nQkvBase = wsQkvGm + static_cast<int64_t>(nb) * 4 * convDim;
          __ubuf__ bfloat16_t* nQkvDst = convInBf16 + 3 * cRowElems;
          copy_gm_to_ubuf(nQkvDst + 0,            nQkvBase + nqOff, 0, 4, 8, convStrideBlk, ubStrideQ);
          copy_gm_to_ubuf(nQkvDst + kHeadDim,     nQkvBase + nkOff, 0, 4, 8, convStrideBlk, ubStrideQ);
          copy_gm_to_ubuf(nQkvDst + 2 * kHeadDim, nQkvBase + nvOff, 0, 4, lenVBlk, convVStrideBlk, ubStrideV);

          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
          convPrefetchedWriteState = vWriteConv[k + 1];
          if (convPrefetchedWriteState) {
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4);
          }
        }

        if (wave2Waited) {
          if (zWaitFree) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); zWaitFree = false; }
          copy_gm_to_ubuf(zCache, wsZGm + static_cast<int64_t>(bIdx) * 4 * vWidth + hv * kHeadDim,
                          0, 4, 8, zOutStrideBlk, 0);
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        }

        __gm__ StateT* nextHInitGm = hasNext
            ? (ssmStateGm + vReadCp[k + 1] * ssmCpStride + static_cast<int64_t>(vHv[k + 1]) * kSsmElems)
            : nullptr;

        if constexpr (StaticS == 4 && Fla && mega_gdn_mtp_opt::IsSameType<StateT, float>::value) {
          initBuf = RunHeadRecurrentSplitFp32(
              initBuf, (k > 0), hasNext, (k > 0), nextHInitGm,
              qGrpFp32, kGrpFp32, vGrpBf16 + lv * 4 * kHeadDim,
              allDecay + k * 4, allBeta + k * 4,
              ssmStateOutGm + vWriteCp[k] * ssmCpStride + static_cast<int64_t>(hv) * kSsmElems,
              ssmCpStride);
        } else {
          initBuf = RunHeadRecurrentFast<Fla, 4, StateT>(
              4, initBuf, (k > 0), hasNext, false, nextHInitGm,
              qGrpFp32, kGrpFp32, vGrpBf16 + lv * 4 * kHeadDim,
              allDecay + k * 4, allBeta + k * 4,
              ssmStateOutGm + vWriteCp[k] * ssmCpStride + static_cast<int64_t>(hv) * kSsmElems,
              ssmCpStride);
        }

        if (!wave2Waited && k < deferWave2Heads) {
          const int32_t defAddr = (defCount < 5)
              ? (kUbDefRoOff + defCount * 1024)
              : ((defCount < 8)
                     ? (kUbRoCache + 1024 + (defCount - 5) * 1024)
                     : (kUbOutCache + 1024 + (defCount - 8) * 1024));
          auto* dstRo = reinterpret_cast<__ubuf__ uint16_t*>(defAddr);
          auto* srcRo = reinterpret_cast<__ubuf__ uint16_t*>(kUbRoCache);
          vor(dstRo, srcRo, srcRo, 4, 1, 1, 1, 8, 8, 8);
          pipe_barrier(PIPE_V);
          defB[defCount] = bIdx;
          defHv[defCount] = hv;
          ++defCount;
          continue;
        }

        if (!wave2Waited) {
          if (!wave1BWaited) { CrossCoreWaitFlag(kFlagWave1BReady); wave1BWaited = true; }
          CrossCoreWaitFlag(kFlagWave2Ready);
          wave2Waited = true;
          copy_gm_to_ubuf(zCache, wsZGm + static_cast<int64_t>(bIdx) * 4 * vWidth + hv * kHeadDim,
                          0, 4, 8, zOutStrideBlk, 0);
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        }

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        if (outStorePending) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); outStorePending = false; }
        BatchedRmsNormSiluMtp(4);
        if (hasNext || defCount > 0) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); zWaitFree = true; }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * 4 * vWidth + hv * kHeadDim,
                        reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache),
                        0, 4, 8, 0, zOutStrideBlk);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        outStorePending = true;
      }

      if (!wave1BWaited) {
        CrossCoreWaitFlag(kFlagWave1BReady);
        wave1BWaited = true;
      }
      if (!wave2Waited) {
        CrossCoreWaitFlag(kFlagWave2Ready);
        wave2Waited = true;
      }
      if (defCount > 0) {
        if constexpr (kUseAllDeferFp32) {
          // Wait prior H_3 MTE3 on the FREE 64 KB buffer (initBuf), then run Batched Z-Norm in chunks of <=6 heads
          // (24 rows -> 6+6+6+36 = 54 KB <= 64 KB) 100% OVERLAPPED with last head's 64 KB H_4 MTE3!
          const int32_t hFreeBase = (initBuf == 0) ? kUbH0 : kUbH1;
          const event_t freeEv    = (initBuf == 0) ? EVENT_ID0 : EVENT_ID1;
          wait_flag(PIPE_MTE3, PIPE_V, freeEv);
          if (zWaitFree) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); zWaitFree = false; }
          set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
          wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);

          auto* zBatch   = reinterpret_cast<__ubuf__ bfloat16_t*>(hFreeBase + 0);      // 6 KiB
          auto* roBatch  = reinterpret_cast<__ubuf__ bfloat16_t*>(hFreeBase + 8192);   // 6 KiB
          auto* outBatch = reinterpret_cast<__ubuf__ bfloat16_t*>(hFreeBase + 16384);  // 6 KiB
          auto* work36K  = reinterpret_cast<__ubuf__ float*>(hFreeBase + 24576);       // 36 KiB, ends 61,440 <= 65,536

          for (int32_t off = 0; off < defCount; off += 6) {
            const int32_t cnt = ((defCount - off) < 6) ? (defCount - off) : 6;
            if (off > 0) {
              wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            }
            for (int32_t j = 0; j < cnt; ++j) {
              const int32_t d = off + j;
              copy_gm_to_ubuf(zBatch + j * 512,
                              wsZGm + static_cast<int64_t>(defB[d]) * 4 * vWidth + defHv[d] * kHeadDim,
                              0, 4, 8, zOutStrideBlk, 0);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            for (int32_t j = 0; j < cnt; ++j) {
              const int32_t d = off + j;
              const int32_t srcAddr = (d < 5)
                  ? (kUbDefRoOff + d * 1024)
                  : ((d < 8)
                         ? (kUbRoCache + 1024 + (d - 5) * 1024)
                         : (kUbOutCache + 1024 + (d - 8) * 1024));
              vor(reinterpret_cast<__ubuf__ uint16_t*>(roBatch + j * 512),
                  reinterpret_cast<__ubuf__ uint16_t*>(srcAddr),
                  reinterpret_cast<__ubuf__ uint16_t*>(srcAddr), 4, 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            if (outStorePending) {
              wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
              outStorePending = false;
            }
            BatchedRmsNormSiluMtpBatch(cnt * 4, outBatch, roBatch, zBatch, work36K);
            if (off + 6 < defCount) {
              set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            }
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            for (int32_t j = 0; j < cnt; ++j) {
              const int32_t d = off + j;
              copy_ubuf_to_gm(outGm + static_cast<int64_t>(defB[d]) * 4 * vWidth + defHv[d] * kHeadDim,
                              outBatch + j * 512, 0, 4, 8, 0, zOutStrideBlk);
            }
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
            outStorePending = true;
          }
        } else {
          for (int32_t d = 0; d < defCount; ++d) {
            if (zWaitFree) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); zWaitFree = false; }
            copy_gm_to_ubuf(zCache,
                            wsZGm + static_cast<int64_t>(defB[d]) * 4 * vWidth + defHv[d] * kHeadDim,
                            0, 4, 8, zOutStrideBlk, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            auto* dstRo = reinterpret_cast<__ubuf__ uint16_t*>(kUbRoCache);
            auto* srcRo = reinterpret_cast<__ubuf__ uint16_t*>(kUbDefRoOff + d * 1024);
            pipe_barrier(PIPE_V);
            vor(dstRo, srcRo, srcRo, 4, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            if (outStorePending) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); outStorePending = false; }
            BatchedRmsNormSiluMtp(4);
            if (d + 1 < defCount) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); zWaitFree = true; }
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            copy_ubuf_to_gm(outGm + static_cast<int64_t>(defB[d]) * 4 * vWidth + defHv[d] * kHeadDim,
                            reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache),
                            0, 4, 8, 0, zOutStrideBlk);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
            outStorePending = true;
          }
        }
      }
      if (convBufWaitV) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
      }
      if (convStateStorePending) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
      }
      if (outStorePending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      }
      pipe_barrier(PIPE_ALL);
      return;
    }
  }

  // ==================== FALLBACK STAGE A (Dynamic S or ratio>2 or 3-Wave) ====================
  CrossCoreWaitFlag(kFlagWave1AReady);

  RunHeadBalancedConv1dStage<StaticS>(
      coreIdx, coreNum, B, S, NK, NV, 0, splitHk, meta,
      wsQkvGm, wsConvOutGm, convWGm, convStateGm, convStateOutGm);

  SyncAllAiv(kFlagAivSyncA);

  constexpr int32_t kMaxHeadsPerCore = 64;
  constexpr int32_t kUbDefRoAOff = kUbQkRegion + 10240;  // 13,440 B free in kUbQkRegion for StaticS==4!
  constexpr int32_t kUbDefRoACap = 13;                   // 13 * 1024 B = 13,312 B <= 13,440 B
  int32_t defAB[kMaxHeadsPerCore];
  int32_t defAHv[kMaxHeadsPerCore];
  int32_t defACount = 0;
  bool defAInUb = false;

  // Phase 2A SSM: run hv in [0, splitHk * ratio), defer Z-norm (UB-resident for StaticS==4, dedicated wsRoGm fallback!)
  {
    const int32_t hvAEnd = splitHk * ratio;
    const int32_t totalHeadsA = B * hvAEnd;
    const int32_t hStart = (coreIdx * totalHeadsA) / coreNum;
    const int32_t hEnd   = ((coreIdx + 1) * totalHeadsA) / coreNum;

    int32_t vBi[kMaxHeadsPerCore], vHv[kMaxHeadsPerCore], vHk[kMaxHeadsPerCore];
    int64_t vReadCp[kMaxHeadsPerCore], vWriteCp[kMaxHeadsPerCore];
    int32_t validCount = 0;

    bool zeroStorePending = false;
    for (int32_t hIdx = hStart; hIdx < hEnd; ++hIdx) {
      const int32_t bIdx = hIdx / hvAEnd;
      const int32_t hv = hIdx % hvAEnd;
      if (!meta.valid[bIdx]) {
        auto* outCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache);
        if (!zeroStorePending) {
          vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(outCache),
                     static_cast<uint16_t>(0), static_cast<uint8_t>(S), 1, 1, 8, 8);
          set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
          wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
          zeroStorePending = true;
        }
        copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                        outCache, 0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
        continue;
      }
      const int32_t rSsm = meta.rSsm[bIdx];
      const int32_t wSsm = meta.wSsm[bIdx];
      const int32_t accepted = meta.acc[bIdx];
      vBi[validCount] = bIdx;
      vHv[validCount] = hv;
      vHk[validCount] = hv / ratio;
      vReadCp[validCount]  = static_cast<int64_t>(rSsm) * ssmSlotScale + (accepted - 1);
      vWriteCp[validCount] = static_cast<int64_t>(wSsm) * ssmSlotScale;
      defAB[defACount]  = bIdx;
      defAHv[defACount] = hv;
      ++defACount;
      ++validCount;
    }
    if (zeroStorePending) {
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    }

    if (validCount > 0) {
      LoadState16K<StateT>(reinterpret_cast<__ubuf__ float*>(kUbH0),
                           ssmStateGm + vReadCp[0] * ssmCpStride + static_cast<int64_t>(vHv[0]) * kSsmElems);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

      constexpr int32_t kGateBufCap = 256;
      const bool precompAll = (validCount * S <= kGateBufCap);
      float allDecay[kGateBufCap];
      float allBeta[kGateBufCap];
      if (precompAll) {
        PrecomputeGatesFromWsBa(validCount, S, NV, baStride, vBi, vHv, wsBaGm, allDecay, allBeta);
      }

      if constexpr (StaticS == 4) {
        auto* qCacheFp32 = reinterpret_cast<__ubuf__ float*>(kUbQkRegion);
        auto* kCacheFp32 = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + 2048);
        __ubuf__ bfloat16_t* vBuf[2]  = {reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 4096),
                                         reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 5120)};
        __ubuf__ bfloat16_t* qBf16[2] = {reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 6144),
                                         reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 8192)};
        __ubuf__ bfloat16_t* kBf16[2] = {reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 7168),
                                         reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 9216)};
        auto* accBuf = reinterpret_cast<__ubuf__ float*>(kUbAcc);

        {
          const int32_t b0 = vBi[0], hv0 = vHv[0], hk0 = vHk[0];
          const int64_t convOff0 = static_cast<int64_t>(b0) * 4 * convDim;
          copy_gm_to_ubuf(qBf16[0], wsConvOutGm + convOff0 + hk0 * kHeadDim, 0, 4, 8, convStrideBlk, 0);
          copy_gm_to_ubuf(kBf16[0], wsConvOutGm + convOff0 + (NK + hk0) * kHeadDim, 0, 4, 8, convStrideBlk, 0);
          copy_gm_to_ubuf(vBuf[0],  wsConvOutGm + convOff0 + (2 * NK + hv0) * kHeadDim, 0, 4, 8, convStrideBlk, 0);
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        }

        int32_t initBuf = 0;
        int32_t cachedQkGrp = -1;
        bool roStorePending = false;
        for (int32_t k = 0; k < validCount; ++k) {
          const int32_t cur = k & 1;
          const int32_t nxt = cur ^ 1;
          const int32_t bIdx = vBi[k], hv = vHv[k], hk = vHk[k];
          const int32_t qkGrp = bIdx * NK + hk;
          const bool needQk = (qkGrp != cachedQkGrp);
          const bool hasNext = (k + 1 < validCount);

          if (cur == 0) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
          else          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

          if (needQk) {
            vconv_bf162f32(qCacheFp32, qBf16[cur], 8, 1, 1, 8, 4);
            vconv_bf162f32(kCacheFp32, kBf16[cur], 8, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            NormalizeQkRows<true>(4,  qCacheFp32, accBuf,
                                  reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                                  reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
            NormalizeQkRows<false>(4, kCacheFp32, accBuf,
                                   reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                                   reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
            cachedQkGrp = qkGrp;
          }

          if (hasNext) {
            if (k >= 1) {
              if (nxt == 0) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
              else          wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
            }
            const int32_t nb = vBi[k + 1], nhv = vHv[k + 1], nhk = vHk[k + 1];
            const int32_t nGrp = nb * NK + nhk;
            const int64_t nConvOff = static_cast<int64_t>(nb) * 4 * convDim;
            if (nGrp != qkGrp) {
              copy_gm_to_ubuf(qBf16[nxt], wsConvOutGm + nConvOff + nhk * kHeadDim, 0, 4, 8, convStrideBlk, 0);
              copy_gm_to_ubuf(kBf16[nxt], wsConvOutGm + nConvOff + (NK + nhk) * kHeadDim, 0, 4, 8, convStrideBlk, 0);
            }
            copy_gm_to_ubuf(vBuf[nxt], wsConvOutGm + nConvOff + (2 * NK + nhv) * kHeadDim, 0, 4, 8, convStrideBlk, 0);
            if (nxt == 0) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
            else          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
          }

          if (roStorePending) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
            roStorePending = false;
          }

          __gm__ StateT* nextHInitGm = hasNext
              ? (ssmStateGm + vReadCp[k + 1] * ssmCpStride + static_cast<int64_t>(vHv[k + 1]) * kSsmElems)
              : nullptr;

          initBuf = RunHeadRecurrent<Fla, 4, StateT>(
              4, initBuf, (k > 0), hasNext, false, nextHInitGm,
              qCacheFp32, kCacheFp32, vBuf[cur],
              allDecay + k * 4, allBeta + k * 4,
              ssmStateOutGm + vWriteCp[k] * ssmCpStride + static_cast<int64_t>(hv) * kSsmElems,
              ssmCpStride);

          if (k + 2 < validCount) {
            if (cur == 0) set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
            else          set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
          }

          // Store 1 KB roCache in UB (zero GM traffic!) when StaticS==4 && validCount<=13, else dedicated wsRoGm!
          if (validCount <= kUbDefRoACap) {
            defAInUb = true;
            auto* dstRo = reinterpret_cast<__ubuf__ uint16_t*>(kUbDefRoAOff + k * 1024);
            auto* srcRo = reinterpret_cast<__ubuf__ uint16_t*>(kUbRoCache);
            vor(dstRo, srcRo, srcRo, 4, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
          } else {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            copy_ubuf_to_gm(wsRoGm + static_cast<int64_t>(bIdx) * 4 * vWidth + hv * kHeadDim,
                            reinterpret_cast<__ubuf__ bfloat16_t*>(kUbRoCache),
                            0, 4, 8, 0, zOutStrideBlk);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
            roStorePending = true;
          }
        }
        if (roStorePending) {
          wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        }
      } else {
        auto* qCacheFp32 = reinterpret_cast<__ubuf__ float*>(kUbQDyn);
        auto* kCacheFp32 = reinterpret_cast<__ubuf__ float*>(kUbKDyn);
        auto* vCacheBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbVDyn);
        auto* accBuf     = reinterpret_cast<__ubuf__ float*>(kUbAcc);

        int32_t initBuf = 0;
        int32_t cachedQkGrp = -1;
        bool roStorePending = false;
        bool vWaitFree = false;
        for (int32_t k = 0; k < validCount; ++k) {
          const int32_t bIdx = vBi[k], hv = vHv[k], hk = vHk[k];
          const int32_t qkGrp = bIdx * NK + hk;
          const bool needQk = (qkGrp != cachedQkGrp);
          const bool hasNext = (k + 1 < validCount);

          float localDecay[kMaxS], localBeta[kMaxS];
          if (!precompAll) {
            if (vWaitFree) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); vWaitFree = false; }
            int32_t oneB[1] = {bIdx}, oneHv[1] = {hv};
            PrecomputeGatesFromWsBa(1, S, NV, baStride, oneB, oneHv, wsBaGm, localDecay, localBeta);
          }
          if (vWaitFree) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); vWaitFree = false; }

          const int64_t convBatchOff = static_cast<int64_t>(bIdx) * S * convDim;
          if (needQk) {
            auto* qBf16Tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
            auto* kBf16Tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc + 4608);
            copy_gm_to_ubuf(qBf16Tmp, wsConvOutGm + convBatchOff + hk * kHeadDim,
                            0, static_cast<uint16_t>(S), 8, convStrideBlk, 0);
            copy_gm_to_ubuf(kBf16Tmp, wsConvOutGm + convBatchOff + (NK + hk) * kHeadDim,
                            0, static_cast<uint16_t>(S), 8, convStrideBlk, 0);
          }
          copy_gm_to_ubuf(vCacheBf16, wsConvOutGm + convBatchOff + (2 * NK + hv) * kHeadDim,
                          0, static_cast<uint16_t>(S), 8, convStrideBlk, 0);
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

          if (needQk) {
            auto* qBf16Tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
            auto* kBf16Tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc + 4608);
            vconv_bf162f32(qCacheFp32, qBf16Tmp, static_cast<uint8_t>(2 * S), 1, 1, 8, 4);
            vconv_bf162f32(kCacheFp32, kBf16Tmp, static_cast<uint8_t>(2 * S), 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            NormalizeQkRows<true>(S,  qCacheFp32, accBuf,
                                  reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                                  reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
            NormalizeQkRows<false>(S, kCacheFp32, accBuf,
                                   reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                                   reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
            cachedQkGrp = qkGrp;
          }

          if (roStorePending) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); roStorePending = false; }

          __gm__ StateT* nextHInitGm = hasNext
              ? (ssmStateGm + vReadCp[k + 1] * ssmCpStride + static_cast<int64_t>(vHv[k + 1]) * kSsmElems)
              : nullptr;

          initBuf = RunHeadRecurrent<Fla, StaticS, StateT>(
              S, initBuf, (k > 0), hasNext, false, nextHInitGm,
              qCacheFp32, kCacheFp32, vCacheBf16,
              precompAll ? (allDecay + k * S) : localDecay,
              precompAll ? (allBeta  + k * S) : localBeta,
              ssmStateOutGm + vWriteCp[k] * ssmCpStride + static_cast<int64_t>(hv) * kSsmElems,
              ssmCpStride);

          if (hasNext) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); vWaitFree = true; }
          set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
          wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
          copy_ubuf_to_gm(wsRoGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                          reinterpret_cast<__ubuf__ bfloat16_t*>(kUbRoCache),
                          0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
          set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
          roStorePending = true;
        }
        if (roStorePending) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      }

      // Cleanly drain all Stage-A MTE3 stores before Stage-B Conv1d reuses kUbH0/kUbH1!
      pipe_barrier(PIPE_ALL);
    }
  }

  // ==================== STAGE B (Wave 1B: hk >= splitHk; skipped when splitHk == NK!) ====================
  bool wave2Waited = false;
  bool outStorePending = false;

  if (hasWave1B) {
    CrossCoreWaitFlag(kFlagWave1BReady);

    RunHeadBalancedConv1dStage<StaticS>(
        coreIdx, coreNum, B, S, NK, NV, splitHk, NK, meta,
        wsQkvGm, wsConvOutGm, convWGm, convStateGm, convStateOutGm);

    SyncAllAiv(kFlagAivSyncB);

    const int32_t hvBStart = splitHk * ratio;
    const int32_t hvBCount = NV - hvBStart;
    const int32_t totalHeadsB = B * hvBCount;
    const int32_t hStart = (coreIdx * totalHeadsB) / coreNum;
    const int32_t hEnd   = ((coreIdx + 1) * totalHeadsB) / coreNum;

    int32_t vBi[kMaxHeadsPerCore], vHv[kMaxHeadsPerCore], vHk[kMaxHeadsPerCore];
    int64_t vReadCp[kMaxHeadsPerCore], vWriteCp[kMaxHeadsPerCore];
    int32_t validCount = 0;

    bool zeroStorePending = false;
    for (int32_t hIdx = hStart; hIdx < hEnd; ++hIdx) {
      const int32_t bIdx = hIdx / hvBCount;
      const int32_t hv = hvBStart + (hIdx % hvBCount);
      if (!meta.valid[bIdx]) {
        auto* outCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache);
        if (!zeroStorePending) {
          vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(outCache),
                     static_cast<uint16_t>(0), static_cast<uint8_t>(S), 1, 1, 8, 8);
          set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
          wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
          zeroStorePending = true;
        }
        copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                        outCache, 0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
        continue;
      }
      const int32_t rSsm = meta.rSsm[bIdx];
      const int32_t wSsm = meta.wSsm[bIdx];
      const int32_t accepted = meta.acc[bIdx];
      vBi[validCount] = bIdx;
      vHv[validCount] = hv;
      vHk[validCount] = hv / ratio;
      vReadCp[validCount]  = static_cast<int64_t>(rSsm) * ssmSlotScale + (accepted - 1);
      vWriteCp[validCount] = static_cast<int64_t>(wSsm) * ssmSlotScale;
      ++validCount;
    }
    if (zeroStorePending) {
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    }

    if (validCount > 0) {
      LoadState16K<StateT>(reinterpret_cast<__ubuf__ float*>(kUbH0),
                           ssmStateGm + vReadCp[0] * ssmCpStride + static_cast<int64_t>(vHv[0]) * kSsmElems);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

      constexpr int32_t kGateBufCap = 256;
      const bool precompAll = (validCount * S <= kGateBufCap);
      float allDecay[kGateBufCap];
      float allBeta[kGateBufCap];
      if (precompAll) {
        PrecomputeGatesFromWsBa(validCount, S, NV, baStride, vBi, vHv, wsBaGm, allDecay, allBeta);
      }

      if constexpr (StaticS == 4) {
        auto* qCacheFp32 = reinterpret_cast<__ubuf__ float*>(kUbQkRegion);
        auto* kCacheFp32 = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + 2048);
        __ubuf__ bfloat16_t* vBuf[2]  = {reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 4096),
                                         reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 5120)};
        __ubuf__ bfloat16_t* qBf16[2] = {reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 6144),
                                         reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 8192)};
        __ubuf__ bfloat16_t* kBf16[2] = {reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 7168),
                                         reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 9216)};
        __ubuf__ bfloat16_t* zBuf[2]  = {reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache),
                                         reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache + 1024)};
        auto* accBuf = reinterpret_cast<__ubuf__ float*>(kUbAcc);

        {
          const int32_t b0 = vBi[0], hv0 = vHv[0], hk0 = vHk[0];
          const int64_t convOff0 = static_cast<int64_t>(b0) * 4 * convDim;
          copy_gm_to_ubuf(qBf16[0], wsConvOutGm + convOff0 + hk0 * kHeadDim, 0, 4, 8, convStrideBlk, 0);
          copy_gm_to_ubuf(kBf16[0], wsConvOutGm + convOff0 + (NK + hk0) * kHeadDim, 0, 4, 8, convStrideBlk, 0);
          copy_gm_to_ubuf(vBuf[0],  wsConvOutGm + convOff0 + (2 * NK + hv0) * kHeadDim, 0, 4, 8, convStrideBlk, 0);
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        }

        int32_t initBuf = 0;
        int32_t cachedQkGrp = -1;
        for (int32_t k = 0; k < validCount; ++k) {
          const int32_t cur = k & 1;
          const int32_t nxt = cur ^ 1;
          const int32_t bIdx = vBi[k], hv = vHv[k], hk = vHk[k];
          const int32_t qkGrp = bIdx * NK + hk;
          const bool needQk = (qkGrp != cachedQkGrp);
          const bool hasNext = (k + 1 < validCount);

          if (cur == 0) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
          else          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

          if (needQk) {
            vconv_bf162f32(qCacheFp32, qBf16[cur], 8, 1, 1, 8, 4);
            vconv_bf162f32(kCacheFp32, kBf16[cur], 8, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            NormalizeQkRows<true>(4,  qCacheFp32, accBuf,
                                  reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                                  reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
            NormalizeQkRows<false>(4, kCacheFp32, accBuf,
                                   reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                                   reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
            cachedQkGrp = qkGrp;
          }

          if (hasNext) {
            if (k >= 1) {
              if (nxt == 0) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
              else          wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
            }
            const int32_t nb = vBi[k + 1], nhv = vHv[k + 1], nhk = vHk[k + 1];
            const int32_t nGrp = nb * NK + nhk;
            const int64_t nConvOff = static_cast<int64_t>(nb) * 4 * convDim;
            if (nGrp != qkGrp) {
              copy_gm_to_ubuf(qBf16[nxt], wsConvOutGm + nConvOff + nhk * kHeadDim, 0, 4, 8, convStrideBlk, 0);
              copy_gm_to_ubuf(kBf16[nxt], wsConvOutGm + nConvOff + (NK + nhk) * kHeadDim, 0, 4, 8, convStrideBlk, 0);
            }
            copy_gm_to_ubuf(vBuf[nxt], wsConvOutGm + nConvOff + (2 * NK + nhv) * kHeadDim, 0, 4, 8, convStrideBlk, 0);
            if (wave2Waited) {
              copy_gm_to_ubuf(zBuf[nxt], wsZGm + static_cast<int64_t>(nb) * 4 * vWidth + nhv * kHeadDim, 0, 4, 8, zOutStrideBlk, 0);
            }
            if (nxt == 0) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
            else          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
          }

          __gm__ StateT* nextHInitGm = hasNext
              ? (ssmStateGm + vReadCp[k + 1] * ssmCpStride + static_cast<int64_t>(vHv[k + 1]) * kSsmElems)
              : nullptr;

          initBuf = RunHeadRecurrent<Fla, 4, StateT>(
              4, initBuf, (k > 0), hasNext, false, nextHInitGm,
              qCacheFp32, kCacheFp32, vBuf[cur],
              allDecay + k * 4, allBeta + k * 4,
              ssmStateOutGm + vWriteCp[k] * ssmCpStride + static_cast<int64_t>(hv) * kSsmElems,
              ssmCpStride);

          if (!wave2Waited) {
            CrossCoreWaitFlag(kFlagWave2Ready);
            wave2Waited = true;
            copy_gm_to_ubuf(zBuf[cur], wsZGm + static_cast<int64_t>(bIdx) * 4 * vWidth + hv * kHeadDim, 0, 4, 8, zOutStrideBlk, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
          } else if (k == 1) {
            copy_gm_to_ubuf(zBuf[cur], wsZGm + static_cast<int64_t>(bIdx) * 4 * vWidth + hv * kHeadDim, 0, 4, 8, zOutStrideBlk, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
          }

          if (outStorePending) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); outStorePending = false; }
          BatchedRmsNormSiluMtp(4, zBuf[cur]);
          if (k + 2 < validCount) {
            if (cur == 0) set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
            else          set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
          }
          set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
          wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
          copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * 4 * vWidth + hv * kHeadDim,
                          reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache),
                          0, 4, 8, 0, zOutStrideBlk);
          set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
          outStorePending = true;
        }
      } else {
        auto* qCacheFp32 = reinterpret_cast<__ubuf__ float*>(kUbQDyn);
        auto* kCacheFp32 = reinterpret_cast<__ubuf__ float*>(kUbKDyn);
        auto* vCacheBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbVDyn);
        auto* zCacheBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache);
        auto* accBuf     = reinterpret_cast<__ubuf__ float*>(kUbAcc);

        int32_t initBuf = 0;
        int32_t cachedQkGrp = -1;
        bool zvWaitFree = false;
        for (int32_t k = 0; k < validCount; ++k) {
          const int32_t bIdx = vBi[k], hv = vHv[k], hk = vHk[k];
          const int32_t qkGrp = bIdx * NK + hk;
          const bool needQk = (qkGrp != cachedQkGrp);
          const bool hasNext = (k + 1 < validCount);

          float localDecay[kMaxS], localBeta[kMaxS];
          if (!precompAll) {
            if (zvWaitFree) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); zvWaitFree = false; }
            int32_t oneB[1] = {bIdx}, oneHv[1] = {hv};
            PrecomputeGatesFromWsBa(1, S, NV, baStride, oneB, oneHv, wsBaGm, localDecay, localBeta);
          }
          if (zvWaitFree) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); zvWaitFree = false; }

          const int64_t convBatchOff = static_cast<int64_t>(bIdx) * S * convDim;
          if (needQk) {
            auto* qBf16Tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
            auto* kBf16Tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc + 4608);
            copy_gm_to_ubuf(qBf16Tmp, wsConvOutGm + convBatchOff + hk * kHeadDim,
                            0, static_cast<uint16_t>(S), 8, convStrideBlk, 0);
            copy_gm_to_ubuf(kBf16Tmp, wsConvOutGm + convBatchOff + (NK + hk) * kHeadDim,
                            0, static_cast<uint16_t>(S), 8, convStrideBlk, 0);
          }
          copy_gm_to_ubuf(vCacheBf16, wsConvOutGm + convBatchOff + (2 * NK + hv) * kHeadDim,
                          0, static_cast<uint16_t>(S), 8, convStrideBlk, 0);
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

          if (wave2Waited) {
            copy_gm_to_ubuf(zCacheBf16, wsZGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                            0, static_cast<uint16_t>(S), 8, zOutStrideBlk, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
          }

          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
          if (needQk) {
            auto* qBf16Tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
            auto* kBf16Tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc + 4608);
            vconv_bf162f32(qCacheFp32, qBf16Tmp, static_cast<uint8_t>(2 * S), 1, 1, 8, 4);
            vconv_bf162f32(kCacheFp32, kBf16Tmp, static_cast<uint8_t>(2 * S), 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            NormalizeQkRows<true>(S,  qCacheFp32, accBuf,
                                  reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                                  reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
            NormalizeQkRows<false>(S, kCacheFp32, accBuf,
                                   reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                                   reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
            cachedQkGrp = qkGrp;
          }

          __gm__ StateT* nextHInitGm = hasNext
              ? (ssmStateGm + vReadCp[k + 1] * ssmCpStride + static_cast<int64_t>(vHv[k + 1]) * kSsmElems)
              : nullptr;

          initBuf = RunHeadRecurrent<Fla, StaticS, StateT>(
              S, initBuf, (k > 0), hasNext, false, nextHInitGm,
              qCacheFp32, kCacheFp32, vCacheBf16,
              precompAll ? (allDecay + k * S) : localDecay,
              precompAll ? (allBeta  + k * S) : localBeta,
              ssmStateOutGm + vWriteCp[k] * ssmCpStride + static_cast<int64_t>(hv) * kSsmElems,
              ssmCpStride);

          if (!wave2Waited) {
            CrossCoreWaitFlag(kFlagWave2Ready);
            wave2Waited = true;
            copy_gm_to_ubuf(zCacheBf16, wsZGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                            0, static_cast<uint16_t>(S), 8, zOutStrideBlk, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
          }
          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
          if (outStorePending) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); outStorePending = false; }
          BatchedRmsNormSiluMtp(S);
          if (hasNext) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); zvWaitFree = true; }
          set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
          wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
          copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                          reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache),
                          0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
          set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
          outStorePending = true;
        }
      }
    }
  }

  if (!wave2Waited) {
    CrossCoreWaitFlag(kFlagWave2Ready);
    wave2Waited = true;
  }

  // ==================== DEFERRED STAGE-A Z-NORM EPILOGUE (~0.4 us UB / ~0.8 us GM!) ====================
  if (defACount > 0) {
    auto* zCache  = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache);
    auto* roCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbRoCache);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    for (int32_t k = 0; k < defACount; ++k) {
      const int32_t bIdx = defAB[k];
      const int32_t hv   = defAHv[k];
      copy_gm_to_ubuf(zCache,
                      wsZGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                      0, static_cast<uint16_t>(S), 8, zOutStrideBlk, 0);
      if (defAInUb) {
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        auto* dstRo = reinterpret_cast<__ubuf__ uint16_t*>(kUbRoCache);
        auto* srcRo = reinterpret_cast<__ubuf__ uint16_t*>(kUbDefRoAOff + k * 1024);
        vor(dstRo, srcRo, srcRo, 4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
      } else {
        copy_gm_to_ubuf(roCache,
                        wsRoGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                        0, static_cast<uint16_t>(S), 8, zOutStrideBlk, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
      }
      if (outStorePending) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); outStorePending = false; }
      BatchedRmsNormSiluMtp(S);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache),
                      0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      outStorePending = true;
      if (k + 1 < defACount) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
      }
    }
  }

  if (outStorePending) {
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
  }
  pipe_barrier(PIPE_ALL);
}

// ============================================================================
// MTP v8 CUBE-ASSISTED H_0^T [K_4, Q_4] ENGINE (S == 4, Fla == true, B >= 16)
//   - Eliminates 100% of AIV MatVec128 / vmla / tree-add (-55% aiv_vec!)
//   - Warms H_0 (8.4-33.6 MB << 192 MB L2) in L2 via idle AIC Cube unit
//   - Exact 2-term BF16 split (k_hi+k_lo, q_hi+q_lo -> 16 rows) for BF16 state
//   - Native FP32 Cube Mmad<float,float,float> + LoadDataWithTranspose for FP32 state
//   - Exact 4x4 Gram solver recovers delta[0..3] & ro[0..3] in ~0.04 us!
// ============================================================================

__aicore__ inline int32_t PermuteCubeBatch(int32_t rawB, int32_t B) {
  if ((B & (B - 1)) == 0 && B >= 16) {
    return (rawB * 7 + 3) & (B - 1);
  }
  return rawB;
}

__aicore__ inline void ResolveOwnedCubeBatch(
    int32_t rawB,
    int32_t Bi,
    __gm__ int32_t* rPtr,
    __gm__ int32_t* wPtr,
    __gm__ int32_t* aPtr,
    int32_t convCacheSlots,
    int32_t ssmCacheSlots,
    int32_t& cachedRawB,
    int32_t& cachedBIdx,
    int64_t& cachedRCp,
    int32_t& outBIdx,
    int64_t& outRCp) {
  if (rawB == cachedRawB) {
    outBIdx = cachedBIdx;
    outRCp  = cachedRCp;
    return;
  }
  const int32_t bIdx = PermuteCubeBatch(rawB, Bi);
  __asm__ __volatile__("");
  dcci(reinterpret_cast<__gm__ void*>(rPtr + bIdx), SINGLE_CACHE_LINE);
  dcci(reinterpret_cast<__gm__ void*>(wPtr + bIdx), SINGLE_CACHE_LINE);
  dcci(reinterpret_cast<__gm__ void*>(aPtr + bIdx), SINGLE_CACHE_LINE);
  __asm__ __volatile__("");
  const int32_t rs = rPtr[bIdx];
  const int32_t ws = wPtr[bIdx];
  const int32_t ac = aPtr[bIdx];
  int64_t cp = -1;
  if (rs >= 0 && ws >= 0 && rs < convCacheSlots && ws < convCacheSlots &&
      ac >= 1 && ac <= 4) {
    const int64_t rCp = static_cast<int64_t>(rs) * 4LL + static_cast<int64_t>(ac - 1);
    const int64_t wCpEnd = static_cast<int64_t>(ws) * 4LL + 3LL;
    if (rCp >= 0 && rCp < ssmCacheSlots && wCpEnd >= 0 && wCpEnd < ssmCacheSlots) {
      cp = rCp;
    }
  }
  cachedRawB = rawB;
  cachedBIdx = bIdx;
  cachedRCp  = cp;
  outBIdx = bIdx;
  outRCp  = cp;
}

template <typename StateT, bool UseOrderB = true>
class MtpCubeStateProjEngine {
 public:
  static constexpr bool kIsBf16 = mega_gdn_mtp_opt::IsSameType<StateT, bfloat16_t>::value;
  static_assert(kIsBf16, "Cube-assisted MTP path only supports BF16 ssm_state");
  // v24 Hybrid Stage 2 L1 Pipeline:
  //   - Order B (UseOrderB=true,  B>=32): 14-bank L1 preload (504 KiB <= 512 KiB) during AIV Stage 1 + kTailWindow=6.
  //   - Order A (UseOrderB=false, B< 32): 8-bank L1 streaming (288 KiB, 32 KiB-aligned b1Buffer_, zero startup stall!).
  static constexpr uint32_t kHBanks = UseOrderB ? 14U : 8U;
  static constexpr uint32_t kOrderABanks = 8U;
  static constexpr uint32_t kTailWindow = 6U;
  static constexpr uint32_t kAbBanks = 2U;
  static constexpr uint32_t kLocBanks = 4U;  // 4 * 8 KiB = 32 KiB <= 128 KiB L0C -> zero FIX_M stall!
  static constexpr uint32_t kA1Elems = 16U * 128U;       // 2,048 elems (4 KiB BF16 / 8 KiB FP32)
  static constexpr uint32_t kB1Elems = 128U * 128U;      // 16,384 elems (32 KiB BF16 / 64 KiB FP32)
  static constexpr uint32_t kA2Elems = kIsBf16 ? (16U * 128U) : (16U * 64U);
  static constexpr uint32_t kB2Elems = kIsBf16 ? (128U * 128U) : (64U * 128U);
  static constexpr uint32_t kLocElems = 16U * 128U;      // 2,048 floats = 8 KiB
  static constexpr uint32_t kProjRows = kIsBf16 ? 16U : 8U;
  static constexpr uint32_t kProjStrideElems = kProjRows * 128U;

  static_assert(kHBanks * (kA1Elems + kB1Elems) * sizeof(StateT) <= 524288, "CubeProj L1 <= 512KB");
  static_assert(kAbBanks * kA2Elems * sizeof(StateT) <= 65536, "CubeProj L0A <= 64KB");
  static_assert(kAbBanks * kB2Elems * sizeof(StateT) <= 65536, "CubeProj L0B <= 64KB");
  static_assert(kLocBanks * kLocElems * sizeof(float) <= 131072, "CubeProj L0C <= 128KB");

  struct HeadJob {
    int32_t bIdx;
    int32_t hk;
    int32_t hv;
    int64_t rCp;
  };

  __aicore__ inline MtpCubeStateProjEngine() {}

  __aicore__ __attribute__((noinline)) void Run(
      GM_ADDR ssmStateAddr,
      GM_ADDR readIdxAddr,
      GM_ADDR writeIdxAddr,
      GM_ADDR acceptedAddr,
      GM_ADDR wsNormQkAddr,
      GM_ADDR wsProjAddr,
      uint32_t B,
      uint32_t NK,
      uint32_t NV,
      uint32_t aicCoreNum,
      int32_t convCacheSlots,
      int32_t ssmCacheSlots) {
    const uint32_t aicIdx = static_cast<uint32_t>(GetBlockIdx());
    const int32_t Bi = static_cast<int32_t>(B);
    const int32_t NVi = static_cast<int32_t>(NV);
    const int32_t totalHeads = Bi * NVi;
    const int32_t aivCoreNum = static_cast<int32_t>(aicCoreNum * 2U);
    ssmCpStride_ = static_cast<int64_t>(NV) * 16384LL;
    NK_ = NK;
    NV_ = NV;

    auto* rPtr = reinterpret_cast<__gm__ int32_t*>(readIdxAddr);
    auto* wPtr = reinterpret_cast<__gm__ int32_t*>(writeIdxAddr);
    auto* aPtr = reinterpret_cast<__gm__ int32_t*>(acceptedAddr);

    // v26 Tail-Read-Aligned 2-Buffer Stage 2 <-> Stage 3 CV Overlap (only 2 PIPE_FIX flags!):
    //   - B>=32 (Order B): sA=6 (splitAEnd=12, aligns with M3_i4 final tail H_0 issue at i=11)
    //   - B<=16 (Order A): sA=2 (splitAEnd= 4, aligns right after final tail H_0 issue at i=2)
    //   - 17..31 (Order A): sA=16 (serialized, avoids cold 16-head HBM R/W contention on non-pow2 B=24)
    HeadJob jobs[64];
    uint32_t nTotal = 0U;
    uint32_t splitAEnd = 0U;
    if (aicIdx < aicCoreNum) {
      const int32_t aiv0 = static_cast<int32_t>(aicIdx * 2U);
      const int32_t aiv1 = aiv0 + 1;
      const int32_t hS0 = (aiv0 * totalHeads) / aivCoreNum;
      const int32_t hE0 = ((aiv0 + 1) * totalHeads) / aivCoreNum;
      const int32_t hS1 = (aiv1 * totalHeads) / aivCoreNum;
      const int32_t hE1 = ((aiv1 + 1) * totalHeads) / aivCoreNum;

      int32_t cachedRawB = -1;
      int32_t cachedBIdx = -1;
      int64_t cachedRCp  = -1;

      const int32_t sA = (Bi >= 32) ? 6 : 16;
      const int32_t aEnd0 = (hS0 + sA < hE0) ? (hS0 + sA) : hE0;
      const int32_t aEnd1 = (hS1 + sA < hE1) ? (hS1 + sA) : hE1;
      for (int32_t hIdx = hS0; hIdx < aEnd0; ++hIdx) {
        int32_t bIdx = 0;
        int64_t rCp = -1;
        ResolveOwnedCubeBatch(hIdx / NVi, Bi, rPtr, wPtr, aPtr, convCacheSlots, ssmCacheSlots,
                              cachedRawB, cachedBIdx, cachedRCp, bIdx, rCp);
        const int32_t hv = hIdx % NVi;
        if (rCp >= 0 && nTotal < 64U) { jobs[nTotal++] = {bIdx, hv / 2, hv, rCp}; }
      }
      for (int32_t hIdx = hS1; hIdx < aEnd1; ++hIdx) {
        int32_t bIdx = 0;
        int64_t rCp = -1;
        ResolveOwnedCubeBatch(hIdx / NVi, Bi, rPtr, wPtr, aPtr, convCacheSlots, ssmCacheSlots,
                              cachedRawB, cachedBIdx, cachedRCp, bIdx, rCp);
        const int32_t hv = hIdx % NVi;
        if (rCp >= 0 && nTotal < 64U) { jobs[nTotal++] = {bIdx, hv / 2, hv, rCp}; }
      }
      splitAEnd = nTotal;
      for (int32_t hIdx = aEnd0; hIdx < hE0; ++hIdx) {
        int32_t bIdx = 0;
        int64_t rCp = -1;
        ResolveOwnedCubeBatch(hIdx / NVi, Bi, rPtr, wPtr, aPtr, convCacheSlots, ssmCacheSlots,
                              cachedRawB, cachedBIdx, cachedRCp, bIdx, rCp);
        const int32_t hv = hIdx % NVi;
        if (rCp >= 0 && nTotal < 64U) { jobs[nTotal++] = {bIdx, hv / 2, hv, rCp}; }
      }
      for (int32_t hIdx = aEnd1; hIdx < hE1; ++hIdx) {
        int32_t bIdx = 0;
        int64_t rCp = -1;
        ResolveOwnedCubeBatch(hIdx / NVi, Bi, rPtr, wPtr, aPtr, convCacheSlots, ssmCacheSlots,
                              cachedRawB, cachedBIdx, cachedRCp, bIdx, rCp);
        const int32_t hv = hIdx % NVi;
        if (rCp >= 0 && nTotal < 64U) { jobs[nTotal++] = {bIdx, hv / 2, hv, rCp}; }
      }
    }

    pipe_.InitBuffer(a1Buffer_, kHBanks * kA1Elems * sizeof(StateT));
    pipe_.InitBuffer(b1Buffer_, kHBanks * kB1Elems * sizeof(StateT));
    pipe_.InitBuffer(a2Buffer_, kAbBanks * kA2Elems * sizeof(StateT));
    pipe_.InitBuffer(b2Buffer_, kAbBanks * kB2Elems * sizeof(StateT));
    pipe_.InitBuffer(cBuffer_, kLocBanks * kLocElems * sizeof(float));

    a1_ = a1Buffer_.Get<StateT>();
    b1_ = b1Buffer_.Get<StateT>();
    a2_ = a2Buffer_.Get<StateT>();
    b2_ = b2Buffer_.Get<StateT>();
    cBuf_ = cBuffer_.Get<float>();

    // Keep L2 cache ENABLED on ssmGm_ so AIV Stage 3 gets ~100% L2 hit on H_0!
    ssmGm_.SetGlobalBuffer(reinterpret_cast<__gm__ StateT*>(ssmStateAddr),
                           static_cast<uint64_t>(ssmCacheSlots) * static_cast<uint64_t>(ssmCpStride_));
    qkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ StateT*>(wsNormQkAddr),
                          static_cast<uint64_t>(B) * NK * kA1Elems);
    projGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsProjAddr),
                            static_cast<uint64_t>(B) * NV * kProjStrideElems);

    for (uint32_t b = 0; b < 8U; ++b) {
      bReady_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
      bFree_[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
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
    curLoc_ = 0U;
    abCounter_ = 0U;

    if constexpr (UseOrderB) {
      const uint32_t pref = (nTotal < kHBanks) ? nTotal : kHBanks;
      // Order B (B>=32): Preload up to 14 H_0 banks into L1 BEFORE kFlagAivQkReady (overlaps AIV Stage 1!),
      // then issue 1x4KB a1[0] (bReady_[0]) to wake Cube immediately while a1[1..pref-1] overlap job 0 MMAD!
      for (uint32_t i = 0U; i < pref; ++i) {
        IssueJobLoadB(i, jobs[i]);
      }
      CrossCoreWaitFlag(kFlagAivQkReady);
      if (pref > 0U) {
        IssueJobLoadA(0U, jobs[0]);
        SetFlag<HardEvent::MTE2_MTE1>(bReady_[0]);
      }
      if (pref > 1U) {
        for (uint32_t i = 1U; i < pref; ++i) {
          IssueJobLoadA(i, jobs[i]);
        }
        SetFlag<HardEvent::MTE2_MTE1>(bReady_[1]);
      }
      RunJobListOrderB(jobs, nTotal, pref, splitAEnd);
    } else {
      // Order A (B<32): Wave 2 Z already finished, so kFlagAivQkReady is already ready (0 us wait)!
      // Use 8-bank per-job streaming so Cube starts MMAD[0] after ONLY 1 head (~0.4 us), zero 11-head stall!
      for (uint32_t b = 0U; b < kOrderABanks; ++b) {
        SetFlag<HardEvent::MTE1_MTE2>(bFree_[b]);
      }
      CrossCoreWaitFlag(kFlagAivQkReady);
      RunJobListOrderA(jobs, nTotal, splitAEnd);
      for (uint32_t b = 0U; b < kOrderABanks; ++b) {
        WaitFlag<HardEvent::MTE1_MTE2>(bFree_[b]);
      }
    }

    for (uint32_t b = 0; b < 8U; ++b) {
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
  __aicore__ inline void IssueJobLoadA(uint32_t bank, const HeadJob& job) {
    Nd2NzParams copyA{};
    copyA.ndNum = 1;
    copyA.nValue = static_cast<uint16_t>(kProjRows);
    copyA.dValue = 128;
    copyA.srcDValue = 128;
    copyA.dstNzC0Stride = 16;
    copyA.dstNzNStride = 1;
    const uint64_t aOff = (static_cast<uint64_t>(job.bIdx) * NK_ + static_cast<uint64_t>(job.hk)) * kA1Elems;
    DataCopy(a1_[bank * kA1Elems], qkGm_[aOff], copyA);
  }

  __aicore__ inline void IssueJobLoadB(uint32_t bank, const HeadJob& job) {
    Nd2NzParams copyB{};
    copyB.ndNum = 1;
    copyB.nValue = 128;
    copyB.dValue = 128;
    copyB.srcDValue = 128;
    copyB.dstNzC0Stride = 128;
    copyB.dstNzNStride = 1;
    const uint64_t bOff = static_cast<uint64_t>(job.rCp) * static_cast<uint64_t>(ssmCpStride_) +
                          static_cast<uint64_t>(job.hv) * 16384ULL;
    DataCopy(b1_[bank * kB1Elems], ssmGm_[bOff], copyB);
  }

  __aicore__ inline void IssueJobLoad(uint32_t bank, const HeadJob& job) {
    IssueJobLoadA(bank, job);
    IssueJobLoadB(bank, job);
  }

  __aicore__ inline void RunJobListOrderA(const HeadJob* jobs, uint32_t nJobs, uint32_t splitAEnd) {
    if (splitAEnd == 0U) {
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagCubeProjAReady);
    }
    if (nJobs == 0U) {
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagCubeProjBReady);
      return;
    }
    const uint32_t pref = (nJobs < kOrderABanks) ? nJobs : kOrderABanks;
    for (uint32_t i = 0U; i < pref; ++i) {
      WaitFlag<HardEvent::MTE1_MTE2>(bFree_[i]);
      IssueJobLoad(i, jobs[i]);
      SetFlag<HardEvent::MTE2_MTE1>(bReady_[i]);
    }

    uint32_t bank = 0U;
    for (uint32_t i = 0U; i < nJobs; ++i) {
      const uint32_t locBank = curLoc_;
      curLoc_ = (curLoc_ + 1U) & (kLocBanks - 1U);
      auto acc = cBuf_[locBank * kLocElems];

      WaitFlag<HardEvent::MTE2_MTE1>(bReady_[bank]);

      const uint32_t ab = (abCounter_++) & 1U;
      WaitFlag<HardEvent::M_MTE1>(abFree_[ab]);
      auto aTile = a2_[ab * kA2Elems];
      auto bTile = b2_[ab * kB2Elems];

      LoadData2DParams loadA{};
      loadA.repeatTimes = 8;
      loadA.srcStride = 1;
      loadA.dstGap = 0;
      loadA.ifTranspose = false;
      LoadData(aTile, a1_[bank * kA1Elems], loadA);

      LoadData2DParams loadB{};
      loadB.repeatTimes = 8;
      loadB.srcStride = 8;
      loadB.dstGap = 0;
      loadB.ifTranspose = true;
      const uint32_t bBase = bank * kB1Elems;
#pragma unroll
      for (uint32_t ki = 0U; ki < 8U; ++ki) {
        LoadData(bTile[ki * 8U * 256U], b1_[bBase + ki * 256U], loadB);
      }
      SetFlag<HardEvent::MTE1_M>(abReady_[ab]);

      SetFlag<HardEvent::MTE1_MTE2>(bFree_[bank]);
      if (i + kOrderABanks < nJobs) {
        WaitFlag<HardEvent::MTE1_MTE2>(bFree_[bank]);
        IssueJobLoad(bank, jobs[i + kOrderABanks]);
        SetFlag<HardEvent::MTE2_MTE1>(bReady_[bank]);
      }

      WaitFlag<HardEvent::MTE1_M>(abReady_[ab]);
      WaitFlag<HardEvent::FIX_M>(locFree_[locBank]);
      MmadParams mm{};
      mm.m = 16;
      mm.n = 128;
      mm.k = 128;
      mm.cmatrixInitVal = true;
      mm.unitFlag = 0;
      Mmad(acc, aTile, bTile, mm);
      SetFlag<HardEvent::M_MTE1>(abFree_[ab]);

      SetFlag<HardEvent::M_FIX>(locReady_[locBank]);
      WaitFlag<HardEvent::M_FIX>(locReady_[locBank]);
      FixpipeParamsV220 store{};
      store.nSize = 128;
      store.mSize = static_cast<uint16_t>(kProjRows);
      store.srcStride = 16;
      store.dstStride = 128;
      store.ndNum = 1;
      store.unitFlag = 0;
      const uint64_t pOff =
          (static_cast<uint64_t>(jobs[i].bIdx) * NV_ + static_cast<uint64_t>(jobs[i].hv)) * kProjStrideElems;
      Fixpipe<float, float, CFG_ROW_MAJOR>(projGm_[pOff], acc, store);
      if (i + 1U == splitAEnd) {
        CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagCubeProjAReady);
      }
      SetFlag<HardEvent::FIX_M>(locFree_[locBank]);
      bank = (bank + 1U) & (kOrderABanks - 1U);
    }
    CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagCubeProjBReady);
  }

  __aicore__ inline void RunJobListOrderB(const HeadJob* jobs, uint32_t nJobs, uint32_t pref,
                                          uint32_t splitAEnd) {
    if (splitAEnd == 0U) {
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagCubeProjAReady);
    }
    if (nJobs == 0U) {
      CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagCubeProjBReady);
      return;
    }

    if constexpr (!kIsBf16) {
      const uint8_t padZero[4] = {0, 0, 0, 0};
      Load3DSetFMatrixBCal(1, 128, padZero);
    }

    uint32_t bank = 0U;
    uint32_t tailBank = 0U;
    for (uint32_t i = 0U; i < nJobs; ++i) {
      const uint32_t locBank = curLoc_;
      curLoc_ = (curLoc_ + 1U) & (kLocBanks - 1U);
      auto acc = cBuf_[locBank * kLocElems];

      if (i == 0U) {
        WaitFlag<HardEvent::MTE2_MTE1>(bReady_[0]);
      } else if (i == 1U && 1U < pref) {
        WaitFlag<HardEvent::MTE2_MTE1>(bReady_[1]);
      } else if (i >= kHBanks) {
        WaitFlag<HardEvent::MTE2_MTE1>(bReady_[(i - kHBanks + 2U) & 7U]);
      }

      // Pure Order-B Early Tail Refill starting at i=4 (10-head lead for t=14..21, 8-head for t>=22)
      uint32_t tailJob = nJobs;
      uint32_t tailSlot = 0U;
      if (i >= 4U && i < 12U) {
        tailSlot = i - 4U;
        tailJob = kHBanks + tailSlot;
      } else if (i >= kHBanks) {
        tailJob = i + 8U;
        tailSlot = (i - 6U) & 7U;
      }
      const bool issueTail = (tailJob < nJobs);

      if constexpr (kIsBf16) {
        const uint32_t ab = (abCounter_++) & 1U;
        WaitFlag<HardEvent::M_MTE1>(abFree_[ab]);
        auto aTile = a2_[ab * kA2Elems];
        auto bTile = b2_[ab * kB2Elems];

        LoadData2DParams loadA{};
        loadA.repeatTimes = 8;
        loadA.srcStride = 1;
        loadA.dstGap = 0;
        loadA.ifTranspose = false;
        LoadData(aTile, a1_[bank * kA1Elems], loadA);

        LoadData2DParams loadB{};
        loadB.repeatTimes = 8;
        loadB.srcStride = 8;
        loadB.dstGap = 0;
        loadB.ifTranspose = true;
        const uint32_t bBase = bank * kB1Elems;
#pragma unroll
        for (uint32_t ki = 0U; ki < 8U; ++ki) {
          LoadData(bTile[ki * 8U * 256U], b1_[bBase + ki * 256U], loadB);
        }
        SetFlag<HardEvent::MTE1_M>(abReady_[ab]);

        if (issueTail) {
          const uint32_t rdySlot = (tailSlot + 2U) & 7U;
          SetFlag<HardEvent::MTE1_MTE2>(bFree_[tailSlot]);
          WaitFlag<HardEvent::MTE1_MTE2>(bFree_[tailSlot]);
          IssueJobLoad(tailBank, jobs[tailJob]);
          SetFlag<HardEvent::MTE2_MTE1>(bReady_[rdySlot]);
          if (++tailBank == kHBanks) { tailBank = 0U; }
        }

        WaitFlag<HardEvent::MTE1_M>(abReady_[ab]);
        WaitFlag<HardEvent::FIX_M>(locFree_[locBank]);
        MmadParams mm{};
        mm.m = 16;
        mm.n = 128;
        mm.k = 128;
        mm.cmatrixInitVal = true;
        mm.unitFlag = 0;
        Mmad(acc, aTile, bTile, mm);
        SetFlag<HardEvent::M_MTE1>(abFree_[ab]);
      } else {
        LoadData2DParams loadA{};
        loadA.repeatTimes = 8;
        loadA.srcStride = 1;
        loadA.dstGap = 0;
        loadA.ifTranspose = false;
        const uint32_t aBase = bank * kA1Elems;
        const uint32_t bBase = bank * kB1Elems;

#pragma unroll
        for (uint32_t kl = 0U; kl < 2U; ++kl) {
          const uint32_t ab = (abCounter_++) & 1U;
          WaitFlag<HardEvent::M_MTE1>(abFree_[ab]);
          auto aTile = a2_[ab * kA2Elems];
          auto bTile = b2_[ab * kB2Elems];
          LoadData(aTile, a1_[aBase + kl * 1024U], loadA);
          LoadData3DParamsV2Pro loadB3d;
          loadB3d.channelSize = 128;
          loadB3d.extConfig = (static_cast<uint64_t>(kl * 64U) << 48) |
                              (static_cast<uint64_t>(0U) << 32) |
                              (static_cast<uint64_t>(64U) << 16) |
                              static_cast<uint64_t>(128U);
          loadB3d.fMatrixCtrl = true;
          LoadData<float>(bTile, b1_[bBase], loadB3d);
          SetFlag<HardEvent::MTE1_M>(abReady_[ab]);

          if (kl == 1U && issueTail) {
            const uint32_t rdySlot = (tailSlot + 2U) & 7U;
            SetFlag<HardEvent::MTE1_MTE2>(bFree_[tailSlot]);
            WaitFlag<HardEvent::MTE1_MTE2>(bFree_[tailSlot]);
            IssueJobLoad(tailBank, jobs[tailJob]);
            SetFlag<HardEvent::MTE2_MTE1>(bReady_[rdySlot]);
            if (++tailBank == kHBanks) { tailBank = 0U; }
          }

          WaitFlag<HardEvent::MTE1_M>(abReady_[ab]);
          if (kl == 0U) {
            WaitFlag<HardEvent::FIX_M>(locFree_[locBank]);
          }
          MmadParams mm{};
          mm.m = 16;
          mm.n = 128;
          mm.k = 64;
          mm.cmatrixInitVal = (kl == 0U);
          mm.unitFlag = 0;
          Mmad(acc, aTile, bTile, mm);
          if (kl == 0U) {
            PipeBarrier<PIPE_M>();
          }
          SetFlag<HardEvent::M_MTE1>(abFree_[ab]);
        }
      }

      SetFlag<HardEvent::M_FIX>(locReady_[locBank]);
      WaitFlag<HardEvent::M_FIX>(locReady_[locBank]);
      FixpipeParamsV220 store{};
      store.nSize = 128;
      store.mSize = static_cast<uint16_t>(kProjRows);
      store.srcStride = 16;
      store.dstStride = 128;
      store.ndNum = 1;
      store.unitFlag = 0;
      const uint64_t pOff =
          (static_cast<uint64_t>(jobs[i].bIdx) * NV_ + static_cast<uint64_t>(jobs[i].hv)) * kProjStrideElems;
      Fixpipe<float, float, CFG_ROW_MAJOR>(projGm_[pOff], acc, store);
      if (i + 1U == splitAEnd) {
        CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagCubeProjAReady);
      }
      SetFlag<HardEvent::FIX_M>(locFree_[locBank]);
      if (++bank == kHBanks) { bank = 0U; }
    }
    CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagCubeProjBReady);
  }

  TPipe pipe_;
  TBuf<TPosition::A1> a1Buffer_;
  TBuf<TPosition::B1> b1Buffer_;
  TBuf<TPosition::A2> a2Buffer_;
  TBuf<TPosition::B2> b2Buffer_;
  TBuf<TPosition::CO1> cBuffer_;

  LocalTensor<StateT> a1_, b1_, a2_, b2_;
  LocalTensor<float> cBuf_;
  GlobalTensor<StateT> ssmGm_, qkGm_;
  GlobalTensor<float> projGm_;

  event_t bReady_[8U], bFree_[8U];
  event_t abReady_[kAbBanks], abFree_[kAbBanks];
  event_t locReady_[kLocBanks], locFree_[kLocBanks];

  int64_t ssmCpStride_ = 0;
  uint32_t NK_ = 0;
  uint32_t NV_ = 0;
  uint32_t curLoc_ = 0;
  uint32_t abCounter_ = 0;
};

template <typename StateT, bool UseOrderB = true>
__aicore__ inline void RunMtpCubeStateProj(
    GM_ADDR ssmStateAddr,
    GM_ADDR readIdxAddr,
    GM_ADDR writeIdxAddr,
    GM_ADDR acceptedAddr,
    GM_ADDR wsNormQkAddr,
    GM_ADDR wsProjAddr,
    uint32_t B,
    uint32_t NK,
    uint32_t NV,
    uint32_t aicCoreNum,
    int32_t convCacheSlots,
    int32_t ssmCacheSlots) {
  MtpCubeStateProjEngine<StateT, UseOrderB> eng;
  eng.Run(ssmStateAddr, readIdxAddr, writeIdxAddr, acceptedAddr, wsNormQkAddr, wsProjAddr,
          B, NK, NV, aicCoreNum, convCacheSlots, ssmCacheSlots);
}

// ============================================================================
// AIV HELPER: Exact 4x4 Gram Solver -> deltaAll[0..3] & kUbRoCache[0..3]
// ============================================================================
__aicore__ inline void SolveMtp4GramAndRo(
    __ubuf__ float* qGrpFp32,
    __ubuf__ float* kGrpFp32,
    __ubuf__ float* vGrpFp32,
    __ubuf__ float* p0Raw,
    __ubuf__ float* o0Raw,
    const float* headDecay,
    const float* headBeta,
    __ubuf__ float* deltaAll) {
  auto* dotProd    = reinterpret_cast<__ubuf__ float*>(kUbAcc);          // 16 x 128 = 2048 f32
  auto* dotHalf    = reinterpret_cast<__ubuf__ float*>(kUbAcc + 8192);   // 16 x  64 = 1024 f32
  auto* dotScalars = reinterpret_cast<__ubuf__ float*>(kUbAcc + 12288);  // 64 f32
  auto* roTmp      = reinterpret_cast<__ubuf__ float*>(kUbAcc);          // 4 x 128 = 512 f32 (reused after dots!)
  auto* pTmp       = reinterpret_cast<__ubuf__ float*>(kUbAcc + 2048);   // 128 f32

  __ubuf__ float* k0 = kGrpFp32 + 0 * 128;
  __ubuf__ float* k1 = kGrpFp32 + 1 * 128;
  __ubuf__ float* k2 = kGrpFp32 + 2 * 128;
  __ubuf__ float* k3 = kGrpFp32 + 3 * 128;
  __ubuf__ float* q0 = qGrpFp32 + 0 * 128;
  __ubuf__ float* q1 = qGrpFp32 + 1 * 128;
  __ubuf__ float* q2 = qGrpFp32 + 2 * 128;
  __ubuf__ float* q3 = qGrpFp32 + 3 * 128;

  // Batch all 16 length-128 dot products in ONE vectorized pass (~0.02 us!)
  vmul(dotProd +  0 * 128, k0, k1, 2, 1, 1, 1, 8, 8, 8);
  vmul(dotProd +  1 * 128, k0, k2, 2, 1, 1, 1, 8, 8, 8);
  vmul(dotProd +  2 * 128, k0, k3, 2, 1, 1, 1, 8, 8, 8);
  vmul(dotProd +  3 * 128, k1, k2, 2, 1, 1, 1, 8, 8, 8);
  vmul(dotProd +  4 * 128, k1, k3, 2, 1, 1, 1, 8, 8, 8);
  vmul(dotProd +  5 * 128, k2, k3, 2, 1, 1, 1, 8, 8, 8);
  vmul(dotProd +  6 * 128, k0, q0, 2, 1, 1, 1, 8, 8, 8);
  vmul(dotProd +  7 * 128, k0, q1, 2, 1, 1, 1, 8, 8, 8);
  vmul(dotProd +  8 * 128, k0, q2, 2, 1, 1, 1, 8, 8, 8);
  vmul(dotProd +  9 * 128, k0, q3, 2, 1, 1, 1, 8, 8, 8);
  vmul(dotProd + 10 * 128, k1, q1, 2, 1, 1, 1, 8, 8, 8);
  vmul(dotProd + 11 * 128, k1, q2, 2, 1, 1, 1, 8, 8, 8);
  vmul(dotProd + 12 * 128, k1, q3, 2, 1, 1, 1, 8, 8, 8);
  vmul(dotProd + 13 * 128, k2, q2, 2, 1, 1, 1, 8, 8, 8);
  vmul(dotProd + 14 * 128, k2, q3, 2, 1, 1, 1, 8, 8, 8);
  vmul(dotProd + 15 * 128, k3, q3, 2, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(dotHalf, dotProd, dotProd + 64, 16, 1, 1, 1, 8, 16, 16);
  pipe_barrier(PIPE_V);
  vcadd(dotScalars, dotHalf, 16, 1, 1, 8, 0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID5);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID5);

  float kk01 = dotScalars[0];
  float kk02 = dotScalars[1];
  float kk03 = dotScalars[2];
  float kk12 = dotScalars[3];
  float kk13 = dotScalars[4];
  float kk23 = dotScalars[5];
  float kq00 = dotScalars[6];
  float kq01 = dotScalars[7];
  float kq02 = dotScalars[8];
  float kq03 = dotScalars[9];
  float kq11 = dotScalars[10];
  float kq12 = dotScalars[11];
  float kq13 = dotScalars[12];
  float kq22 = dotScalars[13];
  float kq23 = dotScalars[14];
  float kq33 = dotScalars[15];
  set_flag(PIPE_S, PIPE_V, EVENT_ID5);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID5);

  float g0 = headDecay[0], g1 = headDecay[1], g2 = headDecay[2], g3 = headDecay[3];
  float b0 = headBeta[0],  b1 = headBeta[1],  b2 = headBeta[2],  b3 = headBeta[3];
  float ng0 = -g0, ng1 = -g1, ng2 = -g2, ng3 = -g3;
  float g01 = g0 * g1;
  float g012 = g01 * g2;
  float g0123 = g012 * g3;
  float g12 = g1 * g2;
  float g123 = g12 * g3;
  float g23 = g2 * g3;
  float c_g1_kq01 = g1 * kq01;
  float c_g1_kk02 = g1 * kk02;
  float c_g12_kq02 = g12 * kq02;
  float c_g2_kq12 = g2 * kq12;
  float c_g12_kk03 = g12 * kk03;
  float c_g123_kq03 = g123 * kq03;
  float c_g2_kk13 = g2 * kk13;
  float c_g23_kq13 = g23 * kq13;
  float c_g3_kq23 = g3 * kq23;

  __ubuf__ float* d0 = deltaAll + 0 * 128;
  __ubuf__ float* d1 = deltaAll + 1 * 128;
  __ubuf__ float* d2 = deltaAll + 2 * 128;
  __ubuf__ float* d3 = deltaAll + 3 * 128;

  // Token 0
  vmuls(d0, p0Raw + 0 * 128, ng0, 2, 1, 1, 8, 8);
  vmuls(roTmp + 0 * 128, o0Raw + 0 * 128, g0, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(d0, d0, vGrpFp32 + 0 * 128, 2, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vmuls(d0, d0, b0, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vaxpy(roTmp + 0 * 128, d0, kq00, 2, 1, 1, 8, 8);

  // Token 1
  vmuls(pTmp, p0Raw + 1 * 128, g0, 2, 1, 1, 8, 8);
  vmuls(roTmp + 1 * 128, o0Raw + 1 * 128, g01, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vaxpy(pTmp, d0, kk01, 2, 1, 1, 8, 8);
  vaxpy(roTmp + 1 * 128, d0, c_g1_kq01, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vmuls(d1, pTmp, ng1, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(d1, d1, vGrpFp32 + 1 * 128, 2, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vmuls(d1, d1, b1, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vaxpy(roTmp + 1 * 128, d1, kq11, 2, 1, 1, 8, 8);

  // Token 2
  vmuls(pTmp, p0Raw + 2 * 128, g01, 2, 1, 1, 8, 8);
  vmuls(roTmp + 2 * 128, o0Raw + 2 * 128, g012, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vaxpy(pTmp, d0, c_g1_kk02, 2, 1, 1, 8, 8);
  vaxpy(roTmp + 2 * 128, d0, c_g12_kq02, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vaxpy(pTmp, d1, kk12, 2, 1, 1, 8, 8);
  vaxpy(roTmp + 2 * 128, d1, c_g2_kq12, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vmuls(d2, pTmp, ng2, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(d2, d2, vGrpFp32 + 2 * 128, 2, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vmuls(d2, d2, b2, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vaxpy(roTmp + 2 * 128, d2, kq22, 2, 1, 1, 8, 8);

  // Token 3
  vmuls(pTmp, p0Raw + 3 * 128, g012, 2, 1, 1, 8, 8);
  vmuls(roTmp + 3 * 128, o0Raw + 3 * 128, g0123, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vaxpy(pTmp, d0, c_g12_kk03, 2, 1, 1, 8, 8);
  vaxpy(roTmp + 3 * 128, d0, c_g123_kq03, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vaxpy(pTmp, d1, c_g2_kk13, 2, 1, 1, 8, 8);
  vaxpy(roTmp + 3 * 128, d1, c_g23_kq13, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vaxpy(pTmp, d2, kk23, 2, 1, 1, 8, 8);
  vaxpy(roTmp + 3 * 128, d2, c_g3_kq23, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vmuls(d3, pTmp, ng3, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(d3, d3, vGrpFp32 + 3 * 128, 2, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vmuls(d3, d3, b3, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vaxpy(roTmp + 3 * 128, d3, kq33, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  vconv_f322bf16r(reinterpret_cast<__ubuf__ bfloat16_t*>(kUbRoCache), roTmp, 8, 1, 1, 4, 8);
  pipe_barrier(PIPE_V);
}

// ============================================================================
// AIV HELPER: Zero-MatVec Rank-1 State Update Only (H_t -> H_{t+1} + MTE3)
//   - Bank-deconflicted delta staging (deltaLo & deltaHi both in Banks 8..23, ZERO brcK conflict!)
// ============================================================================
template <typename StateT>
__aicore__ inline void RunOneTokenRankOneOnly(
    __ubuf__ float* hSrc,
    __ubuf__ float* hDst,
    event_t srcEv,
    event_t dstEv,
    bool waitLoadSrc,
    bool waitStoreDst,
    bool prefetchNextOnLast,
    __gm__ StateT* nextHInitGm,
    bool signalStoreToMte2,
    bool signalStoreToV,
    __ubuf__ float* kRow,
    __ubuf__ float* deltaSrc,
    float decayVal,
    __gm__ StateT* ssmCheckpointDstGm,
    bool waitStoreSrcOnFirst,
    bool waitStoreDstLowPrec,
    bool keepLowPrecStoreAsync,
    bool splitHalfPrefetch = false) {
  auto* brcK = reinterpret_cast<__ubuf__ float*>(kUbBrcVec);  // Bank 24..31
  // Strictly bank-deconflicted delta staging for BOTH hDst==h0 (Bank 0) & hDst==h1 (Bank 8):
  //   - hDst==h0 (B0/B16 lo, B8/B24 hi): dLo=kUbDeltaH0 (B8),  dHi=kUbDeltaH1 (B16) -> ZERO conflict!
  //   - hDst==h1 (B8/B24 lo, B16/B0 hi): dLo=kUbDeltaH1 (B16), dHi=kUbDeltaH0 (B8)  -> ZERO conflict!
  const bool dstIsH0 = (dstEv == EVENT_ID0);
  auto* dLo  = reinterpret_cast<__ubuf__ float*>(dstIsH0 ? kUbDeltaH0 : kUbDeltaH1);
  auto* dHi  = reinterpret_cast<__ubuf__ float*>(dstIsH0 ? kUbDeltaH1 : kUbDeltaH0);

  Broadcast128(brcK, kRow);
  vor(reinterpret_cast<__ubuf__ uint16_t*>(dLo),
      reinterpret_cast<__ubuf__ uint16_t*>(deltaSrc),
      reinterpret_cast<__ubuf__ uint16_t*>(deltaSrc), 1, 1, 1, 1, 8, 8, 8);
  vor(reinterpret_cast<__ubuf__ uint16_t*>(dHi),
      reinterpret_cast<__ubuf__ uint16_t*>(deltaSrc + 64),
      reinterpret_cast<__ubuf__ uint16_t*>(deltaSrc + 64), 1, 1, 1, 1, 8, 8, 8);

  if (waitLoadSrc) {
    wait_flag(PIPE_MTE2, PIPE_V, srcEv);
  }
  pipe_barrier(PIPE_V);

  if constexpr (mega_gdn_mtp_opt::IsSameType<StateT, float>::value) {
    if (waitStoreDst) {
      wait_flag(PIPE_MTE3, PIPE_V, dstEv);
    }
    // hDst = k_t * delta^T + decay * hSrc (ZERO MatVec, ZERO bank conflict!)
    vmul(hDst,      dLo, brcK, 128, 1, 1, 0, 16, 0, 1);
    vmul(hDst + 64, dHi, brcK, 128, 1, 1, 0, 16, 0, 1);
    pipe_barrier(PIPE_V);
    vaxpy(hDst,        hSrc,        decayVal, 128, 1, 1, 8, 8);
    vaxpy(hDst + 8192, hSrc + 8192, decayVal, 128, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  } else if (waitLoadSrc) {
    // Fused zero-copy t=0 Unpack + Rank-1 + Decay directly from hSrc[32KB..64KB) -> hDst via 16KB kUbAcc (Bank 16):
    //   - Eliminates 64-repeat vor copy & hSrc self-bank conflict from UnpackState16KInPlace!
    //   - Never touches hSrc[0..32KB), hiding prev-head t=3 MTE3 drain (waitStoreSrcOnFirst) behind all 768 repeats!
    auto* accBuf = reinterpret_cast<__ubuf__ float*>(kUbAcc);
    auto* src16  = reinterpret_cast<__ubuf__ StateT*>(hSrc) + kSsmElems;
#pragma unroll
    for (int32_t c = 0; c < 4; ++c) {
      if constexpr (mega_gdn_mtp_opt::IsSameType<StateT, bfloat16_t>::value) {
        vconv_bf162f32(accBuf, src16 + c * 4096, 64, 1, 1, 8, 4);
      } else {
        vconv_f162f32(accBuf, src16 + c * 4096, 64, 1, 1, 8, 4);
      }
      vmul(hDst + c * 4096,      dLo, brcK + c * 256, 32, 1, 1, 0, 16, 0, 1);
      vmul(hDst + c * 4096 + 64, dHi, brcK + c * 256, 32, 1, 1, 0, 16, 0, 1);
      pipe_barrier(PIPE_V);
      vaxpy(hDst + c * 4096, accBuf, decayVal, 64, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
    }
    if (waitStoreSrcOnFirst) {
      wait_flag(PIPE_MTE3, PIPE_V, srcEv);
    }
  } else if (waitStoreDstLowPrec) {
    // Split-half MTE3 overlap: prior token's out16 only occupies hDst[0..32KB) (rows 0..63),
    // so compute upper 32KB (rows 64..127) FIRST while MTE3 drains lower 32KB in parallel!
    vmul(hDst + 8192,      dLo, brcK + 512, 64, 1, 1, 0, 16, 0, 1);
    vmul(hDst + 8192 + 64, dHi, brcK + 512, 64, 1, 1, 0, 16, 0, 1);
    pipe_barrier(PIPE_V);
    vaxpy(hDst + 8192, hSrc + 8192, decayVal, 128, 1, 1, 8, 8);
    if (prefetchNextOnLast) {
      // hSrc[32KB..64KB) read is complete; prefetch next head's 32KB H_0 into upper 32KB
      // overlapped with t=2 MTE3 drain, lower-half Rank-1, and CastFp32ToState16K (disjoint lower 32KB).
      set_flag(PIPE_V, PIPE_MTE2, srcEv);
      wait_flag(PIPE_V, PIPE_MTE2, srcEv);
      LoadState16K<StateT>(hSrc, nextHInitGm);
      set_flag(PIPE_MTE2, PIPE_V, srcEv);
    }
    wait_flag(PIPE_MTE3, PIPE_V, dstEv);
    vmul(hDst,      dLo, brcK, 64, 1, 1, 0, 16, 0, 1);
    vmul(hDst + 64, dHi, brcK, 64, 1, 1, 0, 16, 0, 1);
    pipe_barrier(PIPE_V);
    vaxpy(hDst, hSrc, decayVal, 128, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  } else {
    vmul(hDst,      dLo, brcK, 128, 1, 1, 0, 16, 0, 1);
    vmul(hDst + 64, dHi, brcK, 128, 1, 1, 0, 16, 0, 1);
    pipe_barrier(PIPE_V);
    vaxpy(hDst,        hSrc,        decayVal, 128, 1, 1, 8, 8);
    vaxpy(hDst + 8192, hSrc + 8192, decayVal, 128, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  }

  if constexpr (mega_gdn_mtp_opt::IsSameType<StateT, float>::value) {
    if (prefetchNextOnLast) {
      set_flag(PIPE_V, PIPE_MTE2, srcEv);
      wait_flag(PIPE_V, PIPE_MTE2, srcEv);
      wait_flag(PIPE_MTE3, PIPE_MTE2, srcEv);
      if (splitHalfPrefetch) {
        copy_gm_to_ubuf(hSrc,        nextHInitGm,        0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, srcEv);
        copy_gm_to_ubuf(hSrc + 8192, nextHInitGm + 8192, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
      } else {
        LoadState16K<StateT>(hSrc, nextHInitGm);
        set_flag(PIPE_MTE2, PIPE_V, srcEv);
      }
    }
    set_flag(PIPE_V, PIPE_MTE3, dstEv);
    wait_flag(PIPE_V, PIPE_MTE3, dstEv);
    copy_ubuf_to_gm(ssmCheckpointDstGm, hDst, 0, 1, 2048, 0, 0);
    if (signalStoreToMte2) {
      set_flag(PIPE_MTE3, PIPE_MTE2, dstEv);
    } else if (signalStoreToV) {
      set_flag(PIPE_MTE3, PIPE_V, dstEv);
    }
  } else {
    // LoadState16K loads into upper 32 KiB (hSrc + 8192), so staging out16 in lower 32 KiB (hSrc + 0)
    // is 100% disjoint with next-head LoadState16K (zero MTE3->MTE2 stall and zero UB hazard!).
    auto* out16 = reinterpret_cast<__ubuf__ StateT*>(hSrc);
    CastFp32ToState16K<StateT>(out16, hDst);
    set_flag(PIPE_V, PIPE_MTE3, srcEv);
    wait_flag(PIPE_V, PIPE_MTE3, srcEv);
    copy_ubuf_to_gm(ssmCheckpointDstGm, out16, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, srcEv);

    if (prefetchNextOnLast && !waitStoreDstLowPrec) {
      set_flag(PIPE_V, PIPE_MTE2, srcEv);
      wait_flag(PIPE_V, PIPE_MTE2, srcEv);
      LoadState16K<StateT>(hSrc, nextHInitGm);
      set_flag(PIPE_MTE2, PIPE_V, srcEv);
    }
    if (!keepLowPrecStoreAsync) {
      wait_flag(PIPE_MTE3, PIPE_V, srcEv);
    }
  }
}

template <typename StateT>
__aicore__ inline int32_t RunHeadRankOneOnly(
    int32_t initBuf,
    bool prevHeadStoredOtherBuf,
    bool hasNextHead,
    __gm__ StateT* nextHInitGm,
    __ubuf__ float* kBaseFp32,
    __ubuf__ float* deltaAll,
    const float* headDecay,
    __gm__ StateT* ssmWriteBaseGm,
    int64_t ssmCpStepElems,
    bool waitInitLoad = true,
    bool splitHalfPrefetch = false) {
  auto* h0 = reinterpret_cast<__ubuf__ float*>(kUbH0);
  auto* h1 = reinterpret_cast<__ubuf__ float*>(kUbH1);
  if (initBuf == 0) {
    RunOneTokenRankOneOnly<StateT>(h0, h1, EVENT_ID0, EVENT_ID1,
        waitInitLoad, prevHeadStoredOtherBuf, false, nullptr, false, true,
        kBaseFp32 + 0 * 128, deltaAll + 0 * 128, headDecay[0],
        ssmWriteBaseGm + 0 * ssmCpStepElems, prevHeadStoredOtherBuf, false, true, false);
    RunOneTokenRankOneOnly<StateT>(h1, h0, EVENT_ID1, EVENT_ID0,
        false, false, false, nullptr, false, true,
        kBaseFp32 + 1 * 128, deltaAll + 1 * 128, headDecay[1],
        ssmWriteBaseGm + 1 * ssmCpStepElems, false, true, true, false);
    RunOneTokenRankOneOnly<StateT>(h0, h1, EVENT_ID0, EVENT_ID1,
        false, true, false, nullptr, hasNextHead, false,
        kBaseFp32 + 2 * 128, deltaAll + 2 * 128, headDecay[2],
        ssmWriteBaseGm + 2 * ssmCpStepElems, false, true, true, false);
    RunOneTokenRankOneOnly<StateT>(h1, h0, EVENT_ID1, EVENT_ID0,
        false, true, hasNextHead, nextHInitGm, false, hasNextHead,
        kBaseFp32 + 3 * 128, deltaAll + 3 * 128, headDecay[3],
        ssmWriteBaseGm + 3 * ssmCpStepElems, false, true, true, splitHalfPrefetch);
    return 1;
  } else {
    RunOneTokenRankOneOnly<StateT>(h1, h0, EVENT_ID1, EVENT_ID0,
        waitInitLoad, prevHeadStoredOtherBuf, false, nullptr, false, true,
        kBaseFp32 + 0 * 128, deltaAll + 0 * 128, headDecay[0],
        ssmWriteBaseGm + 0 * ssmCpStepElems, prevHeadStoredOtherBuf, false, true, false);
    RunOneTokenRankOneOnly<StateT>(h0, h1, EVENT_ID0, EVENT_ID1,
        false, false, false, nullptr, false, true,
        kBaseFp32 + 1 * 128, deltaAll + 1 * 128, headDecay[1],
        ssmWriteBaseGm + 1 * ssmCpStepElems, false, true, true, false);
    RunOneTokenRankOneOnly<StateT>(h1, h0, EVENT_ID1, EVENT_ID0,
        false, true, false, nullptr, hasNextHead, false,
        kBaseFp32 + 2 * 128, deltaAll + 2 * 128, headDecay[2],
        ssmWriteBaseGm + 2 * ssmCpStepElems, false, true, true, false);
    RunOneTokenRankOneOnly<StateT>(h0, h1, EVENT_ID0, EVENT_ID1,
        false, true, hasNextHead, nextHInitGm, false, hasNextHead,
        kBaseFp32 + 3 * 128, deltaAll + 3 * 128, headDecay[3],
        ssmWriteBaseGm + 3 * ssmCpStepElems, false, true, true, splitHalfPrefetch);
    return 0;
  }
}

// ============================================================================
// AIV HELPER: Fast 32-Repeat FP32 Per-Token Streaming + Split-Half H_0[next] Overlap
//   - Preserves optimal repeat=32 MatVec128<true> (ZERO extra aiv_vec cycles!)
//   - Hides lower 32 KB of H_0[next] behind t=3 upper 64-row Rank-1 + Step 6 Q-MatVec
//   - Hides upper 32 KB of H_0[next] (EVENT_ID6) behind next head's t=0 lower 64-row K-MatVec!
// ============================================================================
__aicore__ inline void RunOneTokenSplitFp32(
    __ubuf__ float* hSrc,
    __ubuf__ float* hDst,
    __ubuf__ float* deltaBuf,
    event_t srcEv,
    event_t dstEv,
    bool waitLoadSrc,
    bool waitSplitHalf,
    bool waitStoreDst,
    bool prefetchNextOnLast,
    __gm__ float* nextHInitGm,
    bool signalStoreToMte2,
    bool signalStoreToV,
    __ubuf__ float* qRow,
    __ubuf__ float* kRow,
    __ubuf__ bfloat16_t* vBf16Row,
    float decayVal,
    float betaVal,
    __ubuf__ bfloat16_t* roBf16Row,
    __gm__ float* ssmCheckpointDstGm) {
  auto* accBuf  = reinterpret_cast<__ubuf__ float*>(kUbAcc);
  auto* predBuf = reinterpret_cast<__ubuf__ float*>(kUbPred);
  auto* brcVec  = reinterpret_cast<__ubuf__ float*>(kUbBrcVec);

  // Overlap Broadcast128(k) + v_t bf16->fp32 with H_0[0..32KB) load wait!
  Broadcast128(brcVec, kRow);
  vconv_bf162f32(deltaBuf, vBf16Row, 2, 1, 1, 8, 4);
  if (waitLoadSrc) {
    wait_flag(PIPE_MTE2, PIPE_V, srcEv);
  }
  pipe_barrier(PIPE_V);

  // Step 1: 32-repeat MatVec128<true>(hSrc, k_t), waiting EVENT_ID6 right before upper 64 rows!
  vmul(accBuf,      hSrc,             brcVec,       32, 1, 1, 0, 16, 16, 1);
  vmul(accBuf + 64, hSrc + 64,        brcVec,       32, 1, 1, 0, 16, 16, 1);
  pipe_barrier(PIPE_V);
  vmla(accBuf,      hSrc + 4096,      brcVec + 256, 32, 1, 1, 0, 16, 16, 1);
  vmla(accBuf + 64, hSrc + 4096 + 64, brcVec + 256, 32, 1, 1, 0, 16, 16, 1);
  if (waitSplitHalf) {
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
  }
  pipe_barrier(PIPE_V);
  vmla(accBuf,      hSrc + 8192,      brcVec + 512, 32, 1, 1, 0, 16, 16, 1);
  vmla(accBuf + 64, hSrc + 8192 + 64, brcVec + 512, 32, 1, 1, 0, 16, 16, 1);
  pipe_barrier(PIPE_V);
  vmla(accBuf,      hSrc + 12288,      brcVec + 768, 32, 1, 1, 0, 16, 16, 1);
  vmla(accBuf + 64, hSrc + 12288 + 64, brcVec + 768, 32, 1, 1, 0, 16, 16, 1);
  pipe_barrier(PIPE_V);
  vadd(accBuf,  accBuf, accBuf + 2048, 32, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vadd(accBuf,  accBuf, accBuf + 1024, 16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vadd(accBuf,  accBuf, accBuf +  512,  8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vadd(accBuf,  accBuf, accBuf +  256,  4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vadd(predBuf, accBuf, accBuf +  128,  2, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);

  // Step 2: delta = (v_t - decay * pred_raw) * beta
  float negDecay = -decayVal;
  vaxpy(deltaBuf, predBuf, negDecay, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vmuls(deltaBuf, deltaBuf, betaVal, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  // Step 3: Deferred MTE3 wait right before first write to hDst
  if (waitStoreDst) {
    wait_flag(PIPE_MTE3, PIPE_V, dstEv);
  }

  // Step 4: hDst = k_t * delta^T + decay * hSrc (+ Split-Half H_0[next] on last token!)
  if (prefetchNextOnLast) {
    vmul(hDst,      deltaBuf,      brcVec, 64, 1, 1, 0, 16, 0, 1);
    vmul(hDst + 64, deltaBuf + 64, brcVec, 64, 1, 1, 0, 16, 0, 1);
    pipe_barrier(PIPE_V);
    vaxpy(hDst, hSrc, decayVal, 128, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    set_flag(PIPE_V, PIPE_MTE2, srcEv);
    wait_flag(PIPE_V, PIPE_MTE2, srcEv);
    wait_flag(PIPE_MTE3, PIPE_MTE2, srcEv);
    copy_gm_to_ubuf(hSrc, nextHInitGm, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, srcEv);

    vmul(hDst + 8192,      deltaBuf,      brcVec + 512, 64, 1, 1, 0, 16, 0, 1);
    vmul(hDst + 8192 + 64, deltaBuf + 64, brcVec + 512, 64, 1, 1, 0, 16, 0, 1);
    pipe_barrier(PIPE_V);
    vaxpy(hDst + 8192, hSrc + 8192, decayVal, 128, 1, 1, 8, 8);
    Broadcast128(brcVec, qRow);
    pipe_barrier(PIPE_V);

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
    copy_gm_to_ubuf(hSrc + 8192, nextHInitGm + 8192, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
  } else {
    vmul(hDst,      deltaBuf,      brcVec, 128, 1, 1, 0, 16, 0, 1);
    vmul(hDst + 64, deltaBuf + 64, brcVec, 128, 1, 1, 0, 16, 0, 1);
    pipe_barrier(PIPE_V);
    vaxpy(hDst,        hSrc,        decayVal, 128, 1, 1, 8, 8);
    vaxpy(hDst + 8192, hSrc + 8192, decayVal, 128, 1, 1, 8, 8);
    Broadcast128(brcVec, qRow);
    pipe_barrier(PIPE_V);
  }

  // Step 5: Stream hDst checkpoint to GM
  set_flag(PIPE_V, PIPE_MTE3, dstEv);
  wait_flag(PIPE_V, PIPE_MTE3, dstEv);
  copy_ubuf_to_gm(ssmCheckpointDstGm, hDst, 0, 1, 2048, 0, 0);
  if (signalStoreToMte2) {
    set_flag(PIPE_MTE3, PIPE_MTE2, dstEv);
  } else if (signalStoreToV) {
    set_flag(PIPE_MTE3, PIPE_V, dstEv);
  }

  // Step 6: Readout = hDst^T * q_t (overlaps with MTE3 & Split-Half H_0[next]!)
  MatVec128<true>(predBuf, hDst, qRow, brcVec, accBuf);
  vconv_f322bf16r(roBf16Row, predBuf, 2, 1, 1, 4, 8);
  pipe_barrier(PIPE_V);
}

__aicore__ inline int32_t RunHeadRecurrentSplitFp32(
    int32_t initBuf,
    bool prevHeadStoredOtherBuf,
    bool hasNextHead,
    bool waitSplitHalf,
    __gm__ float* nextHInitGm,
    __ubuf__ float* qGrpFp32,
    __ubuf__ float* kGrpFp32,
    __ubuf__ bfloat16_t* vBf16Row,
    const float* headDecay,
    const float* headBeta,
    __gm__ float* ssmWriteBaseGm,
    int64_t ssmCpStepElems) {
  auto* h0      = reinterpret_cast<__ubuf__ float*>(kUbH0);
  auto* h1      = reinterpret_cast<__ubuf__ float*>(kUbH1);
  auto* deltaH0 = reinterpret_cast<__ubuf__ float*>(kUbDeltaH0);
  auto* deltaH1 = reinterpret_cast<__ubuf__ float*>(kUbDeltaH1);
  auto* roCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbRoCache);

  if (initBuf == 0) {
    RunOneTokenSplitFp32(h0, h1, deltaH1, EVENT_ID0, EVENT_ID1,
        true, waitSplitHalf, prevHeadStoredOtherBuf, false, nullptr, false, true,
        qGrpFp32 + 0 * 128, kGrpFp32 + 0 * 128, vBf16Row + 0 * 128,
        headDecay[0], headBeta[0], roCache + 0 * 128,
        ssmWriteBaseGm + 0 * ssmCpStepElems);
    RunOneTokenSplitFp32(h1, h0, deltaH0, EVENT_ID1, EVENT_ID0,
        false, false, false, false, nullptr, false, true,
        qGrpFp32 + 1 * 128, kGrpFp32 + 1 * 128, vBf16Row + 1 * 128,
        headDecay[1], headBeta[1], roCache + 1 * 128,
        ssmWriteBaseGm + 1 * ssmCpStepElems);
    RunOneTokenSplitFp32(h0, h1, deltaH1, EVENT_ID0, EVENT_ID1,
        false, false, true, false, nullptr, hasNextHead, !hasNextHead,
        qGrpFp32 + 2 * 128, kGrpFp32 + 2 * 128, vBf16Row + 2 * 128,
        headDecay[2], headBeta[2], roCache + 2 * 128,
        ssmWriteBaseGm + 2 * ssmCpStepElems);
    RunOneTokenSplitFp32(h1, h0, deltaH0, EVENT_ID1, EVENT_ID0,
        false, false, true, hasNextHead, nextHInitGm, false, hasNextHead,
        qGrpFp32 + 3 * 128, kGrpFp32 + 3 * 128, vBf16Row + 3 * 128,
        headDecay[3], headBeta[3], roCache + 3 * 128,
        ssmWriteBaseGm + 3 * ssmCpStepElems);
    return 1;
  } else {
    RunOneTokenSplitFp32(h1, h0, deltaH0, EVENT_ID1, EVENT_ID0,
        true, waitSplitHalf, prevHeadStoredOtherBuf, false, nullptr, false, true,
        qGrpFp32 + 0 * 128, kGrpFp32 + 0 * 128, vBf16Row + 0 * 128,
        headDecay[0], headBeta[0], roCache + 0 * 128,
        ssmWriteBaseGm + 0 * ssmCpStepElems);
    RunOneTokenSplitFp32(h0, h1, deltaH1, EVENT_ID0, EVENT_ID1,
        false, false, false, false, nullptr, false, true,
        qGrpFp32 + 1 * 128, kGrpFp32 + 1 * 128, vBf16Row + 1 * 128,
        headDecay[1], headBeta[1], roCache + 1 * 128,
        ssmWriteBaseGm + 1 * ssmCpStepElems);
    RunOneTokenSplitFp32(h1, h0, deltaH0, EVENT_ID1, EVENT_ID0,
        false, false, true, false, nullptr, hasNextHead, !hasNextHead,
        qGrpFp32 + 2 * 128, kGrpFp32 + 2 * 128, vBf16Row + 2 * 128,
        headDecay[2], headBeta[2], roCache + 2 * 128,
        ssmWriteBaseGm + 2 * ssmCpStepElems);
    RunOneTokenSplitFp32(h0, h1, deltaH1, EVENT_ID0, EVENT_ID1,
        false, false, true, hasNextHead, nextHInitGm, false, hasNextHead,
        qGrpFp32 + 3 * 128, kGrpFp32 + 3 * 128, vBf16Row + 3 * 128,
        headDecay[3], headBeta[3], roCache + 3 * 128,
        ssmWriteBaseGm + 3 * ssmCpStepElems);
    return 0;
  }
}

// Vectorized multi-head RMSNorm + SiLU gate for deferred epilogue (M <= 32 rows in 1 shot!)
// work64K must point to 64 KiB scratch (e.g. dead kUbH1): 3 * 32 * 512 B = 48 KiB <= 64 KiB!
__aicore__ inline void BatchedRmsNormSiluMtpBatch(
    int32_t M,
    __ubuf__ bfloat16_t* outAll,
    __ubuf__ bfloat16_t* roAll,
    __ubuf__ bfloat16_t* zAll,
    __ubuf__ float* work64K) {
  auto* normW  = reinterpret_cast<__ubuf__ float*>(kUbNormW);
  auto* rmsBuf = reinterpret_cast<__ubuf__ float*>(kUbRmsSum);
  auto* brcRms = reinterpret_cast<__ubuf__ float*>(kUbBrcRms);
  const uint8_t rep2M = static_cast<uint8_t>(2 * M);
  __ubuf__ float* xFp32   = work64K;
  __ubuf__ float* zFp32   = work64K + M * 128;
  __ubuf__ float* tmpFp32 = work64K + 2 * M * 128;

  vconv_bf162f32(xFp32, roAll, rep2M, 1, 1, 8, 4);
  vconv_bf162f32(zFp32, zAll,  rep2M, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);

  vmul(tmpFp32, xFp32, xFp32, rep2M, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(tmpFp32, tmpFp32, tmpFp32 + 64, static_cast<uint8_t>(M), 1, 1, 1, 16, 16, 16);
  pipe_barrier(PIPE_V);
  vcadd(rmsBuf, tmpFp32, static_cast<uint8_t>(M), 1, 1, 16, 0);
  pipe_barrier(PIPE_V);

  vmuls(rmsBuf, rmsBuf, 1.0f / 128.0f, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(rmsBuf, rmsBuf, 1.0e-6f, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vsqrt(rmsBuf, rmsBuf, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  const uint8_t brcRep = static_cast<uint8_t>((M + 7) / 8);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcRms),
        reinterpret_cast<__ubuf__ uint32_t*>(rmsBuf), 1, 8, brcRep);
  pipe_barrier(PIPE_V);

  vdiv(xFp32,      xFp32,      brcRms, static_cast<uint8_t>(M), 1, 1, 0, 16, 16, 1);
  vdiv(xFp32 + 64, xFp32 + 64, brcRms, static_cast<uint8_t>(M), 1, 1, 0, 16, 16, 1);
  pipe_barrier(PIPE_V);

  vmul(xFp32,      xFp32,      normW,      static_cast<uint8_t>(M), 1, 1, 1, 16, 16, 0);
  vmul(xFp32 + 64, xFp32 + 64, normW + 64, static_cast<uint8_t>(M), 1, 1, 1, 16, 16, 0);
  vmuls(tmpFp32, zFp32, -1.0f, rep2M, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vexp(tmpFp32, tmpFp32, rep2M, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(tmpFp32, tmpFp32, 1.0f, rep2M, 1, 1, 8, 8);
  vmul(xFp32, xFp32, zFp32, rep2M, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vdiv(xFp32, xFp32, tmpFp32, rep2M, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vconv_f322bf16r(outAll, xFp32, rep2M, 1, 1, 4, 8);
  pipe_barrier(PIPE_V);
}

// ============================================================================
// AIV HELPER: Lockstep 16-row Dual MatVec for Hybrid Stage 2 FP32 (H_0^T * [k, q])
// ============================================================================
__aicore__ inline void MatVec128DualMtp(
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

// ============================================================================
// AIV MAIN ENGINE: MTP v8 Cube-Assisted Pipeline (S==4, Fla==true, B>=16)
// ============================================================================
template <typename StateT>
__aicore__ inline void RunFusedInprojMtpCubeAssisted(
    __gm__ bfloat16_t* wsQkvGm,
    __gm__ bfloat16_t* wsZGm,
    __gm__ bfloat16_t* wsBaGm,
    __gm__ bfloat16_t* wsConvVGm,
    __gm__ StateT* wsNormQkGm,
    __gm__ float* wsProjGm,
    __gm__ bfloat16_t* convWGm,
    __gm__ bfloat16_t* convStateGm,
    __gm__ float* aLogGm,
    __gm__ float* dtBiasGm,
    __gm__ StateT* ssmStateGm,
    __gm__ int32_t* readIdxGm,
    __gm__ int32_t* writeIdxGm,
    __gm__ int32_t* acceptedGm,
    __gm__ bfloat16_t* normWGm,
    __gm__ bfloat16_t* convStateOutGm,
    __gm__ StateT* ssmStateOutGm,
    __gm__ bfloat16_t* outGm,
    int32_t B,
    int32_t NK,
    int32_t NV,
    int32_t baStride,
    int32_t aivActiveCores,
    int32_t convCacheSlots,
    int32_t ssmCacheSlots) {
  constexpr bool kIsBf16 = mega_gdn_mtp_opt::IsSameType<StateT, bfloat16_t>::value;
  constexpr int32_t kProjStrideElems = kIsBf16 ? (16 * 128) : (8 * 128);
  set_mask_norm();
  set_vector_mask(-1, -1);

  const bool useOrderB = (B >= 32);
  const int32_t sA = (B >= 32) ? 6 : 16;
  const int32_t coreIdx = static_cast<int32_t>(AscendC::GetBlockIdx());
  if (coreIdx >= aivActiveCores) {
    CrossCoreWaitFlag(kFlagWave1AReady);
    SyncAllAiv(kFlagAivSyncA);
    CrossCoreSetFlag<0x2, PIPE_MTE3>(kFlagAivQkReady);
    CrossCoreWaitFlag(kFlagCubeProjAReady);
    CrossCoreWaitFlag(kFlagCubeProjBReady);
    if (useOrderB) {
      CrossCoreWaitFlag(kFlagWave2Ready);
    }
    return;
  }

  const int32_t coreNum = aivActiveCores;
  const int32_t ratio = 2;
  const int32_t tilesPerGrp = 4;
  const int32_t cRowElems = tilesPerGrp * kHeadDim;  // 512
  const int32_t convDim = (2 * NK + NV) * kHeadDim;
  const int32_t convStateStride = 6 * convDim;
  const int32_t vWidth = NV * kHeadDim;
  const int64_t ssmCpStride = static_cast<int64_t>(NV) * kSsmElems;
  const uint16_t convStrideBlk = static_cast<uint16_t>((convDim - kHeadDim) / 16);
  const uint16_t convVStrideBlk = static_cast<uint16_t>((convDim - ratio * kHeadDim) / 16);
  const uint16_t lenVBlk = static_cast<uint16_t>(ratio * 8);
  const uint16_t ubStrideQ = static_cast<uint16_t>((tilesPerGrp - 1) * 8);
  const uint16_t ubStrideV = static_cast<uint16_t>(2 * 8);
  const uint16_t zOutStrideBlk = static_cast<uint16_t>((NV - 1) * 8);
  const uint8_t wRep = static_cast<uint8_t>(4 * tilesPerGrp * 2);
  const uint8_t tRep = static_cast<uint8_t>(tilesPerGrp * 2);

  // Stage 0 (overlapped with AIC Wave 1 QKV+BA): init static params + metadata + Stage 3 schedule
  MtpBatchMeta meta;
  InitStaticParamsAndMeta(normWGm, aLogGm, dtBiasGm, NV,
                          readIdxGm, writeIdxGm, acceptedGm,
                          B, 4, 1, convCacheSlots, ssmCacheSlots, meta);

  constexpr int32_t kMaxHeads = 32;
  int32_t vBi[kMaxHeads], vHv[kMaxHeads], vHk[kMaxHeads];
  int64_t vReadCp[kMaxHeads], vWriteCp[kMaxHeads];
  int32_t validCount = 0;
  int32_t validSplitA = 0;

  const int32_t totalHeads = B * NV;
  const int32_t hStart = (coreIdx * totalHeads) / coreNum;
  const int32_t hEnd   = ((coreIdx + 1) * totalHeads) / coreNum;
  bool zeroStorePending = false;
  for (int32_t i = 0; i < (hEnd - hStart); ++i) {
    const int32_t hIdx = hStart + i;
    const int32_t bIdx = PermuteCubeBatch(hIdx / NV, B);
    const int32_t hv = hIdx % NV;
    if (!meta.valid[bIdx]) {
      auto* outCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache);
      if (!zeroStorePending) {
        vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(outCache),
                   static_cast<uint16_t>(0), 4, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        zeroStorePending = true;
      }
      copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * 4 * vWidth + hv * kHeadDim,
                      outCache, 0, 4, 8, 0, zOutStrideBlk);
      continue;
    }
    const int32_t rSlot = meta.rConv[bIdx];
    const int32_t wSlot = meta.wConv[bIdx];
    const int32_t acc = meta.acc[bIdx];
    vBi[validCount] = bIdx;
    vHv[validCount] = hv;
    vHk[validCount] = hv / 2;
    vReadCp[validCount]  = static_cast<int64_t>(rSlot) * 4 + (acc - 1);
    vWriteCp[validCount] = static_cast<int64_t>(wSlot) * 4;
    ++validCount;
    if (i < sA) {
      ++validSplitA;
    }
  }
  if (zeroStorePending) {
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
  }

  // Phase 0 (overlapped with AIC Wave 1 QKV+BA): preload ALL owned groups' convW (cast->FP32) + convState
  // into kUbH0+kUbH1 (128 KiB free until Stage 3!) so Stage 1 needs ZERO cold HBM reads & ZERO convStateOut
  // write stalls before kFlagAivQkReady -> cuts AIC Stage-1 wait from ~18 us down to 0 us!
  constexpr int32_t kPreloadMaxGrp = 6;
  const int32_t totalGroups = B * NK;
  const int32_t gStart = (coreIdx * totalGroups) / coreNum;
  const int32_t gEnd   = ((coreIdx + 1) * totalGroups) / coreNum;
  const int32_t nGrp   = gEnd - gStart;
  const bool useFastPreload = (nGrp > 0 && nGrp <= kPreloadMaxGrp);

  int32_t gBi[kPreloadMaxGrp], gHk[kPreloadMaxGrp], gWSlot[kPreloadMaxGrp];
  uint8_t gValid[kPreloadMaxGrp];
  auto* pConvInAll    = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbH0 + 0);       // 6 * 7 * 512 bf16 = 43,008 B
  auto* pConvWAllFp32 = reinterpret_cast<__ubuf__ float*>(kUbH0 + 43008);        // 6 * 4 * 512 f32  = 49,152 B
  auto* pConvWAllBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbH0 + 92160);   // 6 * 4 * 512 bf16 = 24,576 B (Phase 0 only)
  constexpr int32_t kGrpInStride = 7 * 512;
  constexpr int32_t kGrpWStride  = 4 * 512;

  if (useFastPreload) {
    bool anyValidGrp = false;
    for (int32_t gi = 0; gi < nGrp; ++gi) {
      const int32_t g = gStart + gi;
      const int32_t bIdx = g / NK;
      const int32_t hk   = g % NK;
      const int32_t rSlot = meta.rConv[bIdx];
      const int32_t wSlot = meta.wConv[bIdx];
      gBi[gi] = bIdx;
      gHk[gi] = hk;
      gWSlot[gi] = wSlot;
      if (!meta.valid[bIdx]) {
        gValid[gi] = 0;
        continue;
      }
      gValid[gi] = 1;
      anyValidGrp = true;
      const int32_t acc = meta.acc[bIdx];
      const int32_t qOff = hk * kHeadDim;
      const int32_t kOff = (NK + hk) * kHeadDim;
      const int32_t vOff = (2 * NK + hk * 2) * kHeadDim;
      auto* cwDst = pConvWAllBf16 + gi * kGrpWStride;
      auto* ciDst = pConvInAll    + gi * kGrpInStride;
      copy_gm_to_ubuf(cwDst + 0,            convWGm + qOff, 0, 4, 8, convStrideBlk, ubStrideQ);
      copy_gm_to_ubuf(cwDst + kHeadDim,     convWGm + kOff, 0, 4, 8, convStrideBlk, ubStrideQ);
      copy_gm_to_ubuf(cwDst + 2 * kHeadDim, convWGm + vOff, 0, 4, lenVBlk, convVStrideBlk, ubStrideV);

      __gm__ bfloat16_t* csRead = convStateGm + static_cast<int64_t>(rSlot) * convStateStride +
                                  static_cast<int64_t>(acc - 1) * convDim;
      copy_gm_to_ubuf(ciDst + 0,            csRead + qOff, 0, 3, 8, convStrideBlk, ubStrideQ);
      copy_gm_to_ubuf(ciDst + kHeadDim,     csRead + kOff, 0, 3, 8, convStrideBlk, ubStrideQ);
      copy_gm_to_ubuf(ciDst + 2 * kHeadDim, csRead + vOff, 0, 3, lenVBlk, convVStrideBlk, ubStrideV);
    }
    if (anyValidGrp) {
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
      for (int32_t gi = 0; gi < nGrp; ++gi) {
        if (gValid[gi]) {
          vconv_bf162f32(pConvWAllFp32 + gi * kGrpWStride, pConvWAllBf16 + gi * kGrpWStride, wRep, 1, 1, 8, 4);
        }
      }
      pipe_barrier(PIPE_V);
    }
  }

  // Wait AIC Wave 1 (QKV + BA)
  CrossCoreWaitFlag(kFlagWave1AReady);

  // ==================== STAGE 1: CONV1D + SILU + NORM -> wsNormQk & wsConvV (during AIC Wave 2 Z!) ====================
  bool deferredCsMte3Pending = false;
  bool anyPreloadQkv = false;
  if (useFastPreload) {
    auto* qGrpFp32    = reinterpret_cast<__ubuf__ float*>(kUbQkRegion);
    auto* kGrpFp32    = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + 2048);
    auto* vGrpBf16    = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 4096);

    // Bank-Deconflicted Batched 4-token Conv1d UB layout (13 barriers vs 56!):
    //   convAcc     : kUbAcc +    0.. 8192 (%1024==512, Banks 16..23)
    //   convSiluTmp : kUbAcc + 8448..16640 (%1024==768, Banks 24..31; ends 148,224 <= 148,480 kUbDeltaH1)
    //   convRow0/1  : kUbBrcVec + 256..4352 (%1024==0,  Banks  0.. 7; ends 153,600 <= 153,856 kUbNormW)
    auto* convAcc     = reinterpret_cast<__ubuf__ float*>(kUbAcc);
    auto* convSiluTmp = reinterpret_cast<__ubuf__ float*>(kUbAcc + 8448);
    auto* convOut4    = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc + 8448);
    auto* convRow0    = reinterpret_cast<__ubuf__ float*>(kUbBrcVec + 256);
    auto* convRow1    = reinterpret_cast<__ubuf__ float*>(kUbBrcVec + 2304);
    const uint8_t all4Rep = static_cast<uint8_t>(4 * tRep);

    // Issue ALL L2-hot wsQkv loads in one burst (0 cold HBM reads!)
    for (int32_t gi = 0; gi < nGrp; ++gi) {
      if (!gValid[gi]) continue;
      anyPreloadQkv = true;
      const int32_t bIdx = gBi[gi];
      const int32_t hk   = gHk[gi];
      const int32_t qOff = hk * kHeadDim;
      const int32_t kOff = (NK + hk) * kHeadDim;
      const int32_t vOff = (2 * NK + hk * 2) * kHeadDim;
      __gm__ bfloat16_t* qkvBase = wsQkvGm + static_cast<int64_t>(bIdx) * 4 * convDim;
      auto* qkvDst = pConvInAll + gi * kGrpInStride + 3 * cRowElems;
      copy_gm_to_ubuf(qkvDst + 0,            qkvBase + qOff, 0, 4, 8, convStrideBlk, ubStrideQ);
      copy_gm_to_ubuf(qkvDst + kHeadDim,     qkvBase + kOff, 0, 4, 8, convStrideBlk, ubStrideQ);
      copy_gm_to_ubuf(qkvDst + 2 * kHeadDim, qkvBase + vOff, 0, 4, lenVBlk, convVStrideBlk, ubStrideV);
    }
    if (anyPreloadQkv) {
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    }

    bool qkStorePending = false;
    for (int32_t gi = 0; gi < nGrp; ++gi) {
      if (!gValid[gi]) continue;
      const int32_t g    = gStart + gi;
      const int32_t bIdx = gBi[gi];
      const int32_t hk   = gHk[gi];
      auto* convWFp32  = pConvWAllFp32 + gi * kGrpWStride;
      auto* convInBf16 = pConvInAll    + gi * kGrpInStride;

      if (qkStorePending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        qkStorePending = false;
      }

      // Batched 4-token Double-Buffered Conv1d + 4-token Vectorized SiLU
      vconv_bf162f32(convRow0, convInBf16 + 0 * cRowElems, tRep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);

      vmul(convAcc + 0 * cRowElems, convWFp32 + 0 * cRowElems, convRow0, tRep, 1, 1, 1, 8, 8, 8);
      vconv_bf162f32(convRow1, convInBf16 + 1 * cRowElems, tRep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);

      vmla(convAcc + 0 * cRowElems, convWFp32 + 1 * cRowElems, convRow1, tRep, 1, 1, 1, 8, 8, 8);
      vmul(convAcc + 1 * cRowElems, convWFp32 + 0 * cRowElems, convRow1, tRep, 1, 1, 1, 8, 8, 8);
      vconv_bf162f32(convRow0, convInBf16 + 2 * cRowElems, tRep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);

      vmla(convAcc + 0 * cRowElems, convWFp32 + 2 * cRowElems, convRow0, tRep, 1, 1, 1, 8, 8, 8);
      vmla(convAcc + 1 * cRowElems, convWFp32 + 1 * cRowElems, convRow0, tRep, 1, 1, 1, 8, 8, 8);
      vmul(convAcc + 2 * cRowElems, convWFp32 + 0 * cRowElems, convRow0, tRep, 1, 1, 1, 8, 8, 8);
      vconv_bf162f32(convRow1, convInBf16 + 3 * cRowElems, tRep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);

      vmla(convAcc + 0 * cRowElems, convWFp32 + 3 * cRowElems, convRow1, tRep, 1, 1, 1, 8, 8, 8);
      vmla(convAcc + 1 * cRowElems, convWFp32 + 2 * cRowElems, convRow1, tRep, 1, 1, 1, 8, 8, 8);
      vmla(convAcc + 2 * cRowElems, convWFp32 + 1 * cRowElems, convRow1, tRep, 1, 1, 1, 8, 8, 8);
      vmul(convAcc + 3 * cRowElems, convWFp32 + 0 * cRowElems, convRow1, tRep, 1, 1, 1, 8, 8, 8);
      vconv_bf162f32(convRow0, convInBf16 + 4 * cRowElems, tRep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);

      vmla(convAcc + 1 * cRowElems, convWFp32 + 3 * cRowElems, convRow0, tRep, 1, 1, 1, 8, 8, 8);
      vmla(convAcc + 2 * cRowElems, convWFp32 + 2 * cRowElems, convRow0, tRep, 1, 1, 1, 8, 8, 8);
      vmla(convAcc + 3 * cRowElems, convWFp32 + 1 * cRowElems, convRow0, tRep, 1, 1, 1, 8, 8, 8);
      vconv_bf162f32(convRow1, convInBf16 + 5 * cRowElems, tRep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);

      vmla(convAcc + 2 * cRowElems, convWFp32 + 3 * cRowElems, convRow1, tRep, 1, 1, 1, 8, 8, 8);
      vmla(convAcc + 3 * cRowElems, convWFp32 + 2 * cRowElems, convRow1, tRep, 1, 1, 1, 8, 8, 8);
      vconv_bf162f32(convRow0, convInBf16 + 6 * cRowElems, tRep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);

      vmla(convAcc + 3 * cRowElems, convWFp32 + 3 * cRowElems, convRow0, tRep, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);

      vmuls(convSiluTmp, convAcc, -1.0f, all4Rep, 1, 1, 8, 8);         pipe_barrier(PIPE_V);
      vexp(convSiluTmp, convSiluTmp, all4Rep, 1, 1, 8, 8);             pipe_barrier(PIPE_V);
      vadds(convSiluTmp, convSiluTmp, 1.0f, all4Rep, 1, 1, 8, 8);      pipe_barrier(PIPE_V);
      vdiv(convAcc, convAcc, convSiluTmp, all4Rep, 1, 1, 1, 8, 8, 8);  pipe_barrier(PIPE_V);
      vconv_f322bf16r(convOut4, convAcc, all4Rep, 1, 1, 4, 8);         pipe_barrier(PIPE_V);

      for (int32_t ct = 0; ct < 4; ++ct) {
        __ubuf__ bfloat16_t* cRow = convOut4 + ct * cRowElems;
        vconv_bf162f32(qGrpFp32 + ct * kHeadDim, cRow + 0,        2, 1, 1, 8, 4);
        vconv_bf162f32(kGrpFp32 + ct * kHeadDim, cRow + kHeadDim, 2, 1, 1, 8, 4);
        vor(reinterpret_cast<__ubuf__ uint16_t*>(vGrpBf16 + (0 * 4 + ct) * kHeadDim),
            reinterpret_cast<__ubuf__ uint16_t*>(cRow + 2 * kHeadDim),
            reinterpret_cast<__ubuf__ uint16_t*>(cRow + 2 * kHeadDim), 1, 1, 1, 1, 8, 8, 8);
        vor(reinterpret_cast<__ubuf__ uint16_t*>(vGrpBf16 + (1 * 4 + ct) * kHeadDim),
            reinterpret_cast<__ubuf__ uint16_t*>(cRow + 3 * kHeadDim),
            reinterpret_cast<__ubuf__ uint16_t*>(cRow + 3 * kHeadDim), 1, 1, 1, 1, 8, 8, 8);
      }
      pipe_barrier(PIPE_V);

      NormalizeQkRows<true>(4,  qGrpFp32, convAcc,
                            reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                            reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
      NormalizeQkRows<false>(4, kGrpFp32, convAcc,
                             reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                             reinterpret_cast<__ubuf__ float*>(kUbBrcRms));

      if constexpr (kIsBf16) {
        // Stage in kUbH0 + 92160 (disjoint from pConvInAll [0..43007] and pConvWAllFp32 [43008..92159]!)
        auto* qkStage = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbH0 + 92160);
        auto* tmpFp32 = reinterpret_cast<__ubuf__ float*>(kUbH0 + 100352);
        vconv_f322bf16r(qkStage +   0, kGrpFp32, 8, 1, 1, 4, 8);
        vconv_f322bf16r(qkStage + 512, qGrpFp32, 8, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
        vconv_bf162f32(tmpFp32 +   0, qkStage +   0, 8, 1, 1, 8, 4);
        vconv_bf162f32(tmpFp32 + 512, qkStage + 512, 8, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vsub(tmpFp32 +   0, kGrpFp32, tmpFp32 +   0, 8, 1, 1, 1, 8, 8, 8);
        vsub(tmpFp32 + 512, qGrpFp32, tmpFp32 + 512, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322bf16r(qkStage + 1024, tmpFp32 +   0, 8, 1, 1, 4, 8);
        vconv_f322bf16r(qkStage + 1536, tmpFp32 + 512, 8, 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        copy_ubuf_to_gm(wsNormQkGm + static_cast<int64_t>(g) * 2048, qkStage, 0, 1, 128, 0, 0);
      } else {
        auto* qkStageF = reinterpret_cast<__ubuf__ float*>(kUbH0 + 92160);
        vor(reinterpret_cast<__ubuf__ uint16_t*>(qkStageF + 0),
            reinterpret_cast<__ubuf__ uint16_t*>(kGrpFp32),
            reinterpret_cast<__ubuf__ uint16_t*>(kGrpFp32), 8, 1, 1, 1, 8, 8, 8);
        vor(reinterpret_cast<__ubuf__ uint16_t*>(qkStageF + 512),
            reinterpret_cast<__ubuf__ uint16_t*>(qGrpFp32),
            reinterpret_cast<__ubuf__ uint16_t*>(qGrpFp32), 8, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        copy_ubuf_to_gm(wsNormQkGm + static_cast<int64_t>(g) * 2048, qkStageF, 0, 1, 128, 0, 0);
      }
      copy_ubuf_to_gm(wsConvVGm + static_cast<int64_t>(bIdx * NV + hk * 2) * 512, vGrpBf16, 0, 1, 64, 0, 0);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
      qkStorePending = true;
    }
    if (qkStorePending) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    }
  } else {
    auto* qGrpFp32    = reinterpret_cast<__ubuf__ float*>(kUbQkRegion);
    auto* kGrpFp32    = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + 2048);
    auto* vGrpBf16    = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 4096);
    auto* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 6144);
    auto* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 10240);
    auto* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 17408);

    auto* convAcc     = reinterpret_cast<__ubuf__ float*>(kUbAcc);
    auto* convWFp32   = reinterpret_cast<__ubuf__ float*>(kUbAcc + 2048);
    auto* convInTmp   = reinterpret_cast<__ubuf__ float*>(kUbAcc + 10240);
    auto* convSiluTmp = reinterpret_cast<__ubuf__ float*>(kUbAcc + 12288);

    bool csStorePending = false;
    bool qkStorePending = false;
    for (int32_t g = gStart; g < gEnd; ++g) {
      const int32_t bIdx = g / NK;
      const int32_t hk   = g % NK;
      if (!meta.valid[bIdx]) {
        continue;
      }
      const int32_t rSlot = meta.rConv[bIdx];
      const int32_t wSlot = meta.wConv[bIdx];
      const int32_t acc = meta.acc[bIdx];
      const int32_t qOff = hk * kHeadDim;
      const int32_t kOff = (NK + hk) * kHeadDim;
      const int32_t vOff = (2 * NK + hk * 2) * kHeadDim;

      if (csStorePending) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
        csStorePending = false;
      }
      copy_gm_to_ubuf(convWBf16 + 0,            convWGm + qOff, 0, 4, 8, convStrideBlk, ubStrideQ);
      copy_gm_to_ubuf(convWBf16 + kHeadDim,     convWGm + kOff, 0, 4, 8, convStrideBlk, ubStrideQ);
      copy_gm_to_ubuf(convWBf16 + 2 * kHeadDim, convWGm + vOff, 0, 4, lenVBlk, convVStrideBlk, ubStrideV);

      __gm__ bfloat16_t* csRead = convStateGm + static_cast<int64_t>(rSlot) * convStateStride +
                                  static_cast<int64_t>(acc - 1) * convDim;
      copy_gm_to_ubuf(convInBf16 + 0,            csRead + qOff, 0, 3, 8, convStrideBlk, ubStrideQ);
      copy_gm_to_ubuf(convInBf16 + kHeadDim,     csRead + kOff, 0, 3, 8, convStrideBlk, ubStrideQ);
      copy_gm_to_ubuf(convInBf16 + 2 * kHeadDim, csRead + vOff, 0, 3, lenVBlk, convVStrideBlk, ubStrideV);

      __gm__ bfloat16_t* qkvBase = wsQkvGm + static_cast<int64_t>(bIdx) * 4 * convDim;
      __ubuf__ bfloat16_t* qkvDst = convInBf16 + 3 * cRowElems;
      copy_gm_to_ubuf(qkvDst + 0,            qkvBase + qOff, 0, 4, 8, convStrideBlk, ubStrideQ);
      copy_gm_to_ubuf(qkvDst + kHeadDim,     qkvBase + kOff, 0, 4, 8, convStrideBlk, ubStrideQ);
      copy_gm_to_ubuf(qkvDst + 2 * kHeadDim, qkvBase + vOff, 0, 4, lenVBlk, convVStrideBlk, ubStrideV);

      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4);

      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4);
      __gm__ bfloat16_t* csWrite = convStateOutGm + static_cast<int64_t>(wSlot) * convStateStride;
      __ubuf__ bfloat16_t* csSrc = convInBf16 + cRowElems;
      copy_ubuf_to_gm(csWrite + qOff, csSrc + 0,            0, 6, 8, ubStrideQ, convStrideBlk);
      copy_ubuf_to_gm(csWrite + kOff, csSrc + kHeadDim,     0, 6, 8, ubStrideQ, convStrideBlk);
      copy_ubuf_to_gm(csWrite + vOff, csSrc + 2 * kHeadDim, 0, 6, lenVBlk, ubStrideV, convVStrideBlk);
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
      csStorePending = true;

      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
      vconv_bf162f32(convWFp32, convWBf16, wRep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      if (qkStorePending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        qkStorePending = false;
      }

      for (int32_t ct = 0; ct < 4; ++ct) {
        vconv_bf162f32(convInTmp, convInBf16 + (ct + 0) * cRowElems, tRep, 1, 1, 8, 4); pipe_barrier(PIPE_V);
        vmul(convAcc, convWFp32 + 0 * cRowElems, convInTmp, tRep, 1, 1, 1, 8, 8, 8);   pipe_barrier(PIPE_V);
        vconv_bf162f32(convInTmp, convInBf16 + (ct + 1) * cRowElems, tRep, 1, 1, 8, 4); pipe_barrier(PIPE_V);
        vmla(convAcc, convWFp32 + 1 * cRowElems, convInTmp, tRep, 1, 1, 1, 8, 8, 8);   pipe_barrier(PIPE_V);
        vconv_bf162f32(convInTmp, convInBf16 + (ct + 2) * cRowElems, tRep, 1, 1, 8, 4); pipe_barrier(PIPE_V);
        vmla(convAcc, convWFp32 + 2 * cRowElems, convInTmp, tRep, 1, 1, 1, 8, 8, 8);   pipe_barrier(PIPE_V);
        vconv_bf162f32(convInTmp, convInBf16 + (ct + 3) * cRowElems, tRep, 1, 1, 8, 4); pipe_barrier(PIPE_V);
        vmla(convAcc, convWFp32 + 3 * cRowElems, convInTmp, tRep, 1, 1, 1, 8, 8, 8);   pipe_barrier(PIPE_V);

        vmuls(convSiluTmp, convAcc, -1.0f, tRep, 1, 1, 8, 8);           pipe_barrier(PIPE_V);
        vexp(convSiluTmp, convSiluTmp, tRep, 1, 1, 8, 8);               pipe_barrier(PIPE_V);
        vadds(convSiluTmp, convSiluTmp, 1.0f, tRep, 1, 1, 8, 8);        pipe_barrier(PIPE_V);
        vdiv(convAcc, convAcc, convSiluTmp, tRep, 1, 1, 1, 8, 8, 8);    pipe_barrier(PIPE_V);
        vconv_f322bf16r(convOutBf16, convAcc, tRep, 1, 1, 4, 8);        pipe_barrier(PIPE_V);

        vconv_bf162f32(qGrpFp32 + ct * kHeadDim, convOutBf16 + 0,        2, 1, 1, 8, 4);
        vconv_bf162f32(kGrpFp32 + ct * kHeadDim, convOutBf16 + kHeadDim, 2, 1, 1, 8, 4);
        vor(reinterpret_cast<__ubuf__ uint16_t*>(vGrpBf16 + (0 * 4 + ct) * kHeadDim),
            reinterpret_cast<__ubuf__ uint16_t*>(convOutBf16 + 2 * kHeadDim),
            reinterpret_cast<__ubuf__ uint16_t*>(convOutBf16 + 2 * kHeadDim), 1, 1, 1, 1, 8, 8, 8);
        vor(reinterpret_cast<__ubuf__ uint16_t*>(vGrpBf16 + (1 * 4 + ct) * kHeadDim),
            reinterpret_cast<__ubuf__ uint16_t*>(convOutBf16 + 3 * kHeadDim),
            reinterpret_cast<__ubuf__ uint16_t*>(convOutBf16 + 3 * kHeadDim), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
      }

      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);

      NormalizeQkRows<true>(4,  qGrpFp32, convAcc,
                            reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                            reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
      NormalizeQkRows<false>(4, kGrpFp32, convAcc,
                             reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                             reinterpret_cast<__ubuf__ float*>(kUbBrcRms));

      if constexpr (kIsBf16) {
        auto* qkStage = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbH0);
        auto* tmpFp32 = reinterpret_cast<__ubuf__ float*>(kUbH0 + 8192);
        vconv_f322bf16r(qkStage +   0, kGrpFp32, 8, 1, 1, 4, 8);
        vconv_f322bf16r(qkStage + 512, qGrpFp32, 8, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
        vconv_bf162f32(tmpFp32 +   0, qkStage +   0, 8, 1, 1, 8, 4);
        vconv_bf162f32(tmpFp32 + 512, qkStage + 512, 8, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vsub(tmpFp32 +   0, kGrpFp32, tmpFp32 +   0, 8, 1, 1, 1, 8, 8, 8);
        vsub(tmpFp32 + 512, qGrpFp32, tmpFp32 + 512, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322bf16r(qkStage + 1024, tmpFp32 +   0, 8, 1, 1, 4, 8);
        vconv_f322bf16r(qkStage + 1536, tmpFp32 + 512, 8, 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        copy_ubuf_to_gm(wsNormQkGm + static_cast<int64_t>(g) * 2048, qkStage, 0, 1, 128, 0, 0);
      } else {
        auto* qkStageF = reinterpret_cast<__ubuf__ float*>(kUbH0);
        vor(reinterpret_cast<__ubuf__ uint16_t*>(qkStageF + 0),
            reinterpret_cast<__ubuf__ uint16_t*>(kGrpFp32),
            reinterpret_cast<__ubuf__ uint16_t*>(kGrpFp32), 8, 1, 1, 1, 8, 8, 8);
        vor(reinterpret_cast<__ubuf__ uint16_t*>(qkStageF + 512),
            reinterpret_cast<__ubuf__ uint16_t*>(qGrpFp32),
            reinterpret_cast<__ubuf__ uint16_t*>(qGrpFp32), 8, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        copy_ubuf_to_gm(wsNormQkGm + static_cast<int64_t>(g) * 2048, qkStageF, 0, 1, 128, 0, 0);
      }
      copy_ubuf_to_gm(wsConvVGm + static_cast<int64_t>(bIdx * NV + hk * 2) * 512, vGrpBf16, 0, 1, 64, 0, 0);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
      qkStorePending = true;
    }
    if (csStorePending) {
      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
    }
    if (qkStorePending) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    }
  }

  // Global AIV sync + wake paired AIC for Stage 2 Cube (BOTH BF16 and FP32!)
  SyncAllAiv(kFlagAivSyncA);
  CrossCoreSetFlag<0x2, PIPE_MTE3>(kFlagAivQkReady);

  // Flush deferred convStateOut writes from pConvInAll (kUbH0+0..43007) hidden behind AIC Stage 2 MW0!
  if (useFastPreload && anyPreloadQkv) {
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4);
    for (int32_t gi = 0; gi < nGrp; ++gi) {
      if (!gValid[gi]) continue;
      const int32_t hk = gHk[gi];
      const int32_t qOff = hk * kHeadDim;
      const int32_t kOff = (NK + hk) * kHeadDim;
      const int32_t vOff = (2 * NK + hk * 2) * kHeadDim;
      __gm__ bfloat16_t* csWrite = convStateOutGm + static_cast<int64_t>(gWSlot[gi]) * convStateStride;
      auto* csSrc = pConvInAll + gi * kGrpInStride + cRowElems;
      copy_ubuf_to_gm(csWrite + qOff, csSrc + 0,            0, 6, 8, ubStrideQ, convStrideBlk);
      copy_ubuf_to_gm(csWrite + kOff, csSrc + kHeadDim,     0, 6, 8, ubStrideQ, convStrideBlk);
      copy_ubuf_to_gm(csWrite + vOff, csSrc + 2 * kHeadDim, 0, 6, lenVBlk, ubStrideV, convVStrideBlk);
    }
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
    deferredCsMte3Pending = true;
  }

  // Precompute ALL gates from L2-hot wsBa while AIC runs Stage 2 Cube MW0!
  float allDecay[kMaxHeads * 4];
  float allBeta[kMaxHeads * 4];
  if (validCount > 0) {
    PrecomputeGatesFromWsBa(validCount, 4, NV, baStride, vBi, vHv, wsBaGm, allDecay, allBeta);
  }

  // Wait Stage 2 Cube SubWave A (v26 Tail-Read-Aligned 2-Buffer CV Overlap):
  //   - B>=32 (Order B): sA=6 (first 6 heads/AIV ready; AIC finishes 10 pure-L1 jobs + Wave 2 Z in parallel)
  //   - B<=16 (Order A): sA=2 (first 2 heads/AIV ready; AIC finishes 6-7 pure-L1 jobs in parallel)
  //   - 17..31 (Order A): sA=16 (serialized)
  CrossCoreWaitFlag(kFlagCubeProjAReady);
  if (deferredCsMte3Pending) {
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
    deferredCsMte3Pending = false;
  }
  if (useFastPreload && anyPreloadQkv) {
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
  }

  if (validCount == 0) {
    CrossCoreWaitFlag(kFlagCubeProjBReady);
    if (useOrderB) {
      CrossCoreWaitFlag(kFlagWave2Ready);
    }
    pipe_barrier(PIPE_ALL);
    return;
  }

  bool subWaveBWaited = false;
  if (validSplitA == 0) {
    CrossCoreWaitFlag(kFlagCubeProjBReady);
    subWaveBWaited = true;
  }

  // ==================== STAGE 3: 4x4 GRAM + 4x RANK-1 (Order A: B=16, Order B: B=32) ====================
  __gm__ StateT* ssmInPtr   = ssmStateGm;
  __gm__ StateT* ssmOutNoL2 = TagNoL2Mtp(ssmStateOutGm);
  constexpr uint16_t kProjCopyBlk = kIsBf16 ? 256U : 128U;
  // Order B (B>=32): Defer ALL heads (<=11) so Stage 3 never stalls on AIC Wave 2 Z!
  // Order A (B< 32): Wave 2 Z is already L2-hot before Stage 3 -> stream Z-Norm inline behind RankOneOnly (0 epilogue tail)!
  const int32_t deferZHeads = (validCount <= 11) ? 11 : 9;
  int32_t defB[11], defHv[11];
  int32_t defCount = 0;

  auto* qGrpFp32   = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + 0);          // 2,048 B
  auto* kGrpFp32   = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + 2048);       // 2,048 B
  auto* vGrpFp32   = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + 4096);       // 2,048 B
  auto* deltaAll   = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + 6144);       // 2,048 B
  auto* projBuf    = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + 8192);       // 8,192 B (BF16) / 4,096 B (FP32)
  auto* qkLoadBuf  = reinterpret_cast<__ubuf__ StateT*>(kUbQkRegion + 16384);     // 4,096 B
  auto* vBf16Load  = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 20480); // 1,024 B
  auto* zCache     = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache);

  // Issue head 0 L2-hot aux loads AHEAD of H_0[0] (only load zCache upfront if not deferred!)
  bool zLoaded = (!useOrderB && deferZHeads == 0);
  {
    const int32_t b0 = vBi[0], hv0 = vHv[0], hk0 = vHk[0];
    copy_gm_to_ubuf(projBuf,
                    wsProjGm + static_cast<int64_t>(b0 * NV + hv0) * kProjStrideElems,
                    0, 1, kProjCopyBlk, 0, 0);
    copy_gm_to_ubuf(vBf16Load,
                    wsConvVGm + static_cast<int64_t>(b0 * NV + hv0) * 512,
                    0, 1, 32, 0, 0);
    if (zLoaded) {
      copy_gm_to_ubuf(zCache,
                      wsZGm + static_cast<int64_t>(b0) * 4 * vWidth + hv0 * kHeadDim,
                      0, 4, 8, zOutStrideBlk, 0);
    }
    copy_gm_to_ubuf(qkLoadBuf,
                    wsNormQkGm + static_cast<int64_t>(b0 * NK + hk0) * 2048,
                    0, 1, 128, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  }

  // Load first head's L2-hot H_0 (warmed in 192 MB L2 by AIC Stage 2!)
  LoadState16K<StateT>(reinterpret_cast<__ubuf__ float*>(kUbH0),
                       ssmInPtr + vReadCp[0] * ssmCpStride + static_cast<int64_t>(vHv[0]) * kSsmElems);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

  int32_t initBuf = 0;
  int32_t cachedQkGrp = -1;
  bool outStorePending = false;
  bool wave2Waited = !useOrderB;

  for (int32_t k = 0; k < validCount; ++k) {
    const int32_t bIdx = vBi[k];
    const int32_t hv   = vHv[k];
    const int32_t hk   = vHk[k];
    const int32_t qkGrp = bIdx * NK + hk;
    const bool needQk = (qkGrp != cachedQkGrp);
    const bool hasNext = (k + 1 < validCount);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    // Reconstruct exact FP32 k, q, v, and projections
    vconv_bf162f32(vGrpFp32, vBf16Load, 8, 1, 1, 8, 4);
    if (needQk) {
      if constexpr (kIsBf16) {
        auto* qkTmp = reinterpret_cast<__ubuf__ float*>(kUbAcc);
        vconv_bf162f32(kGrpFp32, qkLoadBuf +    0, 8, 1, 1, 8, 4);
        vconv_bf162f32(qGrpFp32, qkLoadBuf +  512, 8, 1, 1, 8, 4);
        vconv_bf162f32(qkTmp +   0, qkLoadBuf + 1024, 8, 1, 1, 8, 4);
        vconv_bf162f32(qkTmp + 512, qkLoadBuf + 1536, 8, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vadd(kGrpFp32, kGrpFp32, qkTmp +   0, 8, 1, 1, 1, 8, 8, 8);
        vadd(qGrpFp32, qGrpFp32, qkTmp + 512, 8, 1, 1, 1, 8, 8, 8);
      } else {
        vor(reinterpret_cast<__ubuf__ uint16_t*>(kGrpFp32),
            reinterpret_cast<__ubuf__ uint16_t*>(qkLoadBuf + 0),
            reinterpret_cast<__ubuf__ uint16_t*>(qkLoadBuf + 0), 8, 1, 1, 1, 8, 8, 8);
        vor(reinterpret_cast<__ubuf__ uint16_t*>(qGrpFp32),
            reinterpret_cast<__ubuf__ uint16_t*>(qkLoadBuf + 512),
            reinterpret_cast<__ubuf__ uint16_t*>(qkLoadBuf + 512), 8, 1, 1, 1, 8, 8, 8);
      }
      cachedQkGrp = qkGrp;
    }
    if constexpr (kIsBf16) {
      pipe_barrier(PIPE_V);
      vadd(projBuf, projBuf, projBuf + 1024, 16, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);

    // Solve exact 4x4 Gram -> deltaAll[0..3] & kUbRoCache[0..3]
    SolveMtp4GramAndRo(qGrpFp32, kGrpFp32, vGrpFp32,
                       projBuf, projBuf + 512,
                       allDecay + k * 4, allBeta + k * 4, deltaAll);

    if (k < deferZHeads) {
      // Stash roCache[0..3] (1 KB) into disjoint free UB slot (up to 11 slots!) for 1-shot Batched Z-Norm Epilogue!
      int32_t defAddr = 0;
      if (defCount < 3) {
        defAddr = kUbRoCache + 1024 + defCount * 1024;
      } else if (defCount < 6) {
        defAddr = kUbOutCache + 1024 + (defCount - 3) * 1024;
      } else if (defCount < 9) {
        defAddr = kUbZCache + 1024 + (defCount - 6) * 1024;
      } else if (defCount == 9) {
        defAddr = kUbOutCache;
      } else {
        defAddr = kUbZCache;
      }
      auto* dstRo = reinterpret_cast<__ubuf__ uint16_t*>(defAddr);
      auto* srcRo = reinterpret_cast<__ubuf__ uint16_t*>(kUbRoCache);
      vor(dstRo, srcRo, srcRo, 4, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      defB[defCount] = bIdx;
      defHv[defCount] = hv;
      ++defCount;

      if (hasNext) {
        if (!subWaveBWaited && (k + 1 >= validSplitA)) {
          CrossCoreWaitFlag(kFlagCubeProjBReady);
          subWaveBWaited = true;
        }
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        const int32_t nb  = vBi[k + 1];
        const int32_t nhv = vHv[k + 1];
        const int32_t nhk = vHk[k + 1];
        const int32_t nextQkGrp = nb * NK + nhk;
        copy_gm_to_ubuf(projBuf,
                        wsProjGm + static_cast<int64_t>(nb * NV + nhv) * kProjStrideElems,
                        0, 1, kProjCopyBlk, 0, 0);
        copy_gm_to_ubuf(vBf16Load,
                        wsConvVGm + static_cast<int64_t>(nb * NV + nhv) * 512,
                        0, 1, 32, 0, 0);
        if (nextQkGrp != cachedQkGrp) {
          copy_gm_to_ubuf(qkLoadBuf,
                          wsNormQkGm + static_cast<int64_t>(nextQkGrp) * 2048,
                          0, 1, 128, 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
      }
    } else {
      if (!wave2Waited) {
        CrossCoreWaitFlag(kFlagWave2Ready);
        wave2Waited = true;
      }
      if (!zLoaded) {
        copy_gm_to_ubuf(zCache,
                        wsZGm + static_cast<int64_t>(bIdx) * 4 * vWidth + hv * kHeadDim,
                        0, 4, 8, zOutStrideBlk, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        zLoaded = true;
      }
      if (outStorePending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        outStorePending = false;
      }
      BatchedRmsNormSiluMtp(4);

      if (hasNext) {
        if (!subWaveBWaited && (k + 1 >= validSplitA)) {
          CrossCoreWaitFlag(kFlagCubeProjBReady);
          subWaveBWaited = true;
        }
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        const int32_t nb  = vBi[k + 1];
        const int32_t nhv = vHv[k + 1];
        const int32_t nhk = vHk[k + 1];
        const int32_t nextQkGrp = nb * NK + nhk;
        copy_gm_to_ubuf(projBuf,
                        wsProjGm + static_cast<int64_t>(nb * NV + nhv) * kProjStrideElems,
                        0, 1, kProjCopyBlk, 0, 0);
        copy_gm_to_ubuf(vBf16Load,
                        wsConvVGm + static_cast<int64_t>(nb * NV + nhv) * 512,
                        0, 1, 32, 0, 0);
        copy_gm_to_ubuf(zCache,
                        wsZGm + static_cast<int64_t>(nb) * 4 * vWidth + nhv * kHeadDim,
                        0, 4, 8, zOutStrideBlk, 0);
        if (nextQkGrp != cachedQkGrp) {
          copy_gm_to_ubuf(qkLoadBuf,
                          wsNormQkGm + static_cast<int64_t>(nextQkGrp) * 2048,
                          0, 1, 128, 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
      }

      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * 4 * vWidth + hv * kHeadDim,
                      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache),
                      0, 4, 8, 0, zOutStrideBlk);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      outStorePending = true;
    }

    __gm__ StateT* nextHInitGm = hasNext
        ? (ssmInPtr + vReadCp[k + 1] * ssmCpStride + static_cast<int64_t>(vHv[k + 1]) * kSsmElems)
        : nullptr;
    initBuf = RunHeadRankOneOnly<StateT>(
        initBuf, (k > 0), hasNext, nextHInitGm,
        kGrpFp32, deltaAll, allDecay + k * 4,
        ssmOutNoL2 + vWriteCp[k] * ssmCpStride + static_cast<int64_t>(hv) * kSsmElems,
        ssmCpStride, true);
  }

  if (!subWaveBWaited) {
    CrossCoreWaitFlag(kFlagCubeProjBReady);
    subWaveBWaited = true;
  }
  if (!wave2Waited) {
    CrossCoreWaitFlag(kFlagWave2Ready);
    wave2Waited = true;
  }

  // Batched Vectorized Z-Norm Epilogue (1 MTE2 burst + 1-2 vectorized calls + 1 MTE3 burst -> ~0.6 us!)
  // Both kUbH0 & kUbH1 are 100% free here because RunHeadRankOneOnly<bfloat16_t> drained last-head MTE3!
  const event_t lastSsmEv = (initBuf == 0) ? EVENT_ID0 : EVENT_ID1;
  if (defCount > 0) {
    const int32_t hFreeBase = (initBuf == 0) ? kUbH1 : kUbH0;
    // Close PIPE_V WAR between last head's CastFp32ToState16K (reading hFreeBase) and epilogue vor(roBatch).
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    auto* zBatch   = reinterpret_cast<__ubuf__ bfloat16_t*>(hFreeBase + 0);
    auto* roBatch  = reinterpret_cast<__ubuf__ bfloat16_t*>(hFreeBase + 8192);
    auto* outBatch = reinterpret_cast<__ubuf__ bfloat16_t*>(hFreeBase + 16384);
    auto* work36K  = reinterpret_cast<__ubuf__ float*>(hFreeBase + 24576);
    for (int32_t off = 0; off < defCount; off += 6) {
      const int32_t cnt = ((defCount - off) < 6) ? (defCount - off) : 6;
      if (off > 0) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); }
      for (int32_t j = 0; j < cnt; ++j) {
        const int32_t d = off + j;
        copy_gm_to_ubuf(zBatch + j * 512,
                        wsZGm + static_cast<int64_t>(defB[d]) * 4 * vWidth + defHv[d] * kHeadDim,
                        0, 4, 8, zOutStrideBlk, 0);
      }
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
      for (int32_t j = 0; j < cnt; ++j) {
        const int32_t d = off + j;
        int32_t srcAddr = (d < 3) ? (kUbRoCache + 1024 + d * 1024)
                        : (d < 6) ? (kUbOutCache + 1024 + (d - 3) * 1024)
                        : (d < 9) ? (kUbZCache + 1024 + (d - 6) * 1024)
                        : (d == 9) ? kUbOutCache : kUbZCache;
        vor(reinterpret_cast<__ubuf__ uint16_t*>(roBatch + j * 512),
            reinterpret_cast<__ubuf__ uint16_t*>(srcAddr),
            reinterpret_cast<__ubuf__ uint16_t*>(srcAddr), 4, 1, 1, 1, 8, 8, 8);
      }
      pipe_barrier(PIPE_V);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
      if (outStorePending) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); outStorePending = false; }
      BatchedRmsNormSiluMtpBatch(cnt * 4, outBatch, roBatch, zBatch, work36K);
      if (off + 6 < defCount) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); }
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      for (int32_t j = 0; j < cnt; ++j) {
        const int32_t d = off + j;
        copy_ubuf_to_gm(outGm + static_cast<int64_t>(defB[d]) * 4 * vWidth + defHv[d] * kHeadDim,
                        outBatch + j * 512, 0, 4, 8, 0, zOutStrideBlk);
      }
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      outStorePending = true;
    }
  }
  if constexpr (kIsBf16) {
    wait_flag(PIPE_MTE3, PIPE_V, lastSsmEv);
  }
  if (outStorePending) {
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
  }
  pipe_barrier(PIPE_ALL);
}

}  // namespace mega_gdn_inproj_mtp_opt

#endif  // MEGA_GDN_INPROJ_MTP_DECODE_KERNEL_H_
