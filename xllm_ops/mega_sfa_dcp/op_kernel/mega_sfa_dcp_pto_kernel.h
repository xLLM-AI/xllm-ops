// Copyright 2026 The xLLM Authors. All Rights Reserved.
//
// Core PTO-ISA 9.1.0 (<pto/pto-inst.hpp>) device implementation for generalized
// MegaSfaDcp (Ascend 910C A3 / dav-2201, DCP W in {2, 4, 8, 16},
// H_total = W * H_local in {32, 64, 128}, D_nope = 512, D_rope = 64,
// page_size = 128, topk_width = 2048, 1 <= T <= 512).
//
// Key Architecture:
//   - 100% explicit intra-core (set_flag/wait_flag/pipe_barrier) and
//     cross-core (ffts_cross_core_sync/wait_flag_dev + SYNCALL) sync.
//   - Static non-overlapping SRAM byte offsets in Cube L1/L0A/L0B/L0C and
//     Vector UB verified by static_assert.
//   - Pure FP32 online softmax + UB-resident O_acc.
//   - Per-row self-contained FFTS mode=2 protocol (zero cross-row pending
//     tokens) and epoch ping-pong KFC shared memory windows.
//   - L1-resident KV reuse: each 128-token KV panel is loaded to Cube L1 once
//     for MM1 (Q @ K^T) and reused directly from L1 via LoadData2D(transpose)
//     for MM2 (P @ V), eliminating V GM reloads and LoadData3DV2.

#pragma once

#include <cmath>
#include <cstdint>
#include <pto/pto-inst.hpp>

namespace mega_sfa_dcp_pto {

// ============================================================================
// Fixed MLA / Hardware Constants & Workspace Geometry
// ============================================================================
static constexpr uint32_t kMaxGroups = 24;        // 24 AIC / 48 AIV per A3 die
static constexpr uint32_t kNumAiv = 48;           // 2 AIV per MIX group
static constexpr uint32_t kMaxDcpSize = 16;       // W in {2, 4, 8, 16}
static constexpr uint32_t kMaxRows = 512;         // 1 <= T <= 512
static constexpr uint32_t kMaxSplits = 8;         // splits in {1,2,3,4,6,8}
static constexpr uint32_t kTopK = 2048;           // Sparse Top-K width
static constexpr uint32_t kPageSize = 128;        // Physical KV page size
static constexpr uint32_t kPageShift = 7;         // log2(128)
static constexpr uint32_t kDimNope = 512;         // MLA latent KV dim
static constexpr uint32_t kDimRope = 64;          // MLA RoPE dim
static constexpr uint32_t kDimTotal = 576;        // 512 + 64
static constexpr uint32_t kPanelS = 128;          // KV panel width S_tile = 128
static constexpr uint32_t kCubeM = 64;            // Primary Cube M tile (64h)
static constexpr uint32_t kAivHeads = 32;         // Heads per AIV for M=64
static constexpr uint32_t kAlignBytes = 32;       // Required GM alignment
static constexpr uint64_t kKfcTailBytes = 524288ULL;  // 512 KiB tail signals
static constexpr uint64_t kQFlagOffset = 8192ULL;     // Q ready flags base

// Per-group L2-resident GM scratch (2-slot ping-pong for S_tile = 128, M = 64):
//   kv_panel[2] : 2 x (128*512 + 128*64) * 2B = 294,912 B (288 KB)
//   qk_score[2] : 2 x (64*128) * 4B           =  65,536 B ( 64 KB)
//   p_prob[2]   : 2 x (64*128) * 2B           =  32,768 B ( 32 KB)
//   pv_out[2]   : 2 x (64*512) * 4B           = 262,144 B (256 KB)
// Total per group = 655,360 B (640 KB); 24 groups = 15,728,640 B (15.0 MB).
static constexpr uint32_t kKvNopePanelElems = kPanelS * kDimNope;  // 65,536
static constexpr uint32_t kKvRopePanelElems = kPanelS * kDimRope;  //  8,192
static constexpr uint32_t kKvPanelBytes =
    (kKvNopePanelElems + kKvRopePanelElems) * sizeof(bfloat16_t);  // 147,456 B
static constexpr uint32_t kQkSlotElems = kCubeM * kPanelS;         // 8,192
static constexpr uint32_t kQkSlotBytes = kQkSlotElems * sizeof(float);  // 32KB
static constexpr uint32_t kProbSlotBytes =
    kQkSlotElems * sizeof(bfloat16_t);                              // 16 KB
static constexpr uint32_t kPvSlotElems = kCubeM * kDimNope;         // 32,768
static constexpr uint32_t kPvSlotBytes = kPvSlotElems * sizeof(float);  // 128KB

static constexpr uint32_t kGrpOffKv0 = 0u;
static constexpr uint32_t kGrpOffKv1 = kGrpOffKv0 + kKvPanelBytes;
static constexpr uint32_t kGrpOffQk0 = kGrpOffKv1 + kKvPanelBytes;
static constexpr uint32_t kGrpOffQk1 = kGrpOffQk0 + kQkSlotBytes;
static constexpr uint32_t kGrpOffP0 = kGrpOffQk1 + kQkSlotBytes;
static constexpr uint32_t kGrpOffP1 = kGrpOffP0 + kProbSlotBytes;
static constexpr uint32_t kGrpOffPv0 = kGrpOffP1 + kProbSlotBytes;
static constexpr uint32_t kGrpOffPv1 = kGrpOffPv0 + kPvSlotBytes;
static constexpr uint32_t kGroupWsBytes = kGrpOffPv1 + kPvSlotBytes;
static_assert(kGroupWsBytes == 655360u, "Per-group workspace must be 640 KB");

// Global workspace layout (well under 48 MB even with splits=8, T=512):
//   [0]              groups[24]         : 24 * 640 KB = 15,728,640 B
//   [kWsOffOwned]    owned_cnt[T]       : 512 * 4B (padded to 4 KB)
//   [kWsOffCompact]  compact_idx[T,2048]: 512 * 8 KB  =  4,194,304 B
//   [kWsOffSelfO]    self_o[T, H_loc,512]: up to 512 * 32 * 512 * 2B = 16 MB
//   [kWsOffPartO]    partial_o[S, T, H_tot, 512] fp32 (only when splits > 1;
//                    note T * splits <= 24 -> at most 24 * 128 * 512 * 4B = 6MB)
//   [kWsOffPartStat] partial_max/sum[S, T, H_tot] fp32 (<= 48 KB)
static constexpr uint64_t kWsOffGroups = 0ULL;
static constexpr uint64_t kWsOffOwned =
    static_cast<uint64_t>(kMaxGroups) * kGroupWsBytes;  // 15,728,640 B
// 1 exclusive 64-byte cache line per row (16 int32s/row) -> zero false sharing!
static constexpr uint32_t kOwnedRowStride = 16u;
static constexpr uint64_t kWsOwnedBytes =
    static_cast<uint64_t>(kMaxRows) * 64ULL;            // 32,768 B
static constexpr uint64_t kWsOffCompact = kWsOffOwned + kWsOwnedBytes;
static constexpr uint64_t kWsCompactBytes =
    static_cast<uint64_t>(kMaxRows) * kTopK * sizeof(int32_t);  // 4,194,304 B
static constexpr uint64_t kWsOffSelfO = kWsOffCompact + kWsCompactBytes;
// Max H_local = 32 (W=2, H_total=64) or 64 (W=2, H_total=128): reserve 16 MB
// for H_local <= 32, or compute exact dynamically on host.
static constexpr uint64_t kWsMaxHLocal = 64ULL;
static constexpr uint64_t kWsSelfOMaxBytes =
    static_cast<uint64_t>(kMaxRows) * kWsMaxHLocal * kDimNope *
    sizeof(bfloat16_t);  // 33,554,432 B (32 MiB)
static constexpr uint64_t kWsOffPartO = kWsOffSelfO + kWsSelfOMaxBytes;
// When splits > 1, we enforce T * splits <= 24, so S * T <= 24 rows of
// [H_total <= 128, 512] fp32 = 24 * 128 * 512 * 4B = 6,291,456 B (6 MiB).
static constexpr uint64_t kWsPartOMaxBytes =
    24ULL * 128ULL * kDimNope * sizeof(float);  // 6,291,456 B
static constexpr uint64_t kWsOffPartStat = kWsOffPartO + kWsPartOMaxBytes;
static constexpr uint64_t kWsPartStatBytes =
    24ULL * 128ULL * 2ULL * sizeof(float);  // 24,576 B -> pad to 64 KB
static constexpr uint64_t kTotalWorkspaceBytes =
    kWsOffPartStat + 65536ULL;  // ~57.1 MiB

// ============================================================================
// Explicit On-Chip SRAM Byte Offsets (Static, Non-Overlapping)
// ============================================================================
// Cube L1 (512 KB total):
//   qNopeL1[0..3] : 4 x [64, 128] bf16  =  65,536 B (0x00000 .. 0x0FFFF)
//   qRopeL1       : 1 x [64,  64] bf16  =   8,192 B (0x10000 .. 0x11FFF)
//   kvL1[0]       : 4x[128,128]+[128,64]= 147,456 B (0x12000 .. 0x35FFF)
//   kvL1[1]       : 4x[128,128]+[128,64]= 147,456 B (0x36000 .. 0x59FFF)
//   pL1[0]        : [64, 128] bf16      =  16,384 B (0x5A000 .. 0x5DFFF)
//   pL1[1]        : [64, 128] bf16      =  16,384 B (0x5E000 .. 0x61FFF)
static constexpr uint32_t kL1OffQNope = 0x00000u;
static constexpr uint32_t kL1QChunkBytes = kCubeM * 128u * sizeof(bfloat16_t);
static constexpr uint32_t kL1OffQRope = kL1OffQNope + 4u * kL1QChunkBytes;
static constexpr uint32_t kL1QRopeBytes = kCubeM * 64u * sizeof(bfloat16_t);
static constexpr uint32_t kL1OffKv0 = kL1OffQRope + kL1QRopeBytes;  // 0x12000
static constexpr uint32_t kL1KvChunkBytes = 128u * 128u * sizeof(bfloat16_t);
static constexpr uint32_t kL1KvRopeBytes = 128u * 64u * sizeof(bfloat16_t);
static constexpr uint32_t kL1KvSlotBytes =
    4u * kL1KvChunkBytes + kL1KvRopeBytes;  // 147,456 B (0x24000)
static constexpr uint32_t kL1OffKv1 = kL1OffKv0 + kL1KvSlotBytes;   // 0x36000
static constexpr uint32_t kL1OffP0 = kL1OffKv1 + kL1KvSlotBytes;    // 0x5A000
static constexpr uint32_t kL1PBytes = kCubeM * kPanelS * sizeof(bfloat16_t);
static constexpr uint32_t kL1OffP1 = kL1OffP0 + kL1PBytes;          // 0x5E000
static constexpr uint32_t kL1TotalBytes = kL1OffP1 + kL1PBytes;     // 0x62000
static_assert(kL1TotalBytes <= 512u * 1024u, "Cube L1 exceeds 512 KB");

// Cube L0A (64 KB total):
static constexpr uint32_t kL0AOff0 = 0x0000u;  // [64, 128] bf16 = 16 KB
static constexpr uint32_t kL0AOff1 = 0x4000u;  // [64, 128] bf16 = 16 KB
static constexpr uint32_t kL0AOffP = 0x8000u;  // [64, 128] bf16 = 16 KB (MM2 P)
static_assert(kL0AOffP + 16384u <= 64u * 1024u, "Cube L0A exceeds 64 KB");

// Cube L0B (64 KB total):
static constexpr uint32_t kL0BOff0 = 0x0000u;  // [128, 128] bf16 = 32 KB
static constexpr uint32_t kL0BOff1 = 0x8000u;  // [128, 128] bf16 = 32 KB
static_assert(kL0BOff1 + 32768u <= 64u * 1024u, "Cube L0B exceeds 64 KB");

// Cube L0C (128 KB total):
static constexpr uint32_t kL0COff0 = 0x00000u;  // [64, 128] fp32 = 32 KB
static constexpr uint32_t kL0COff1 = 0x08000u;  // [64, 128] fp32 = 32 KB
static_assert(kL0COff1 + 32768u <= 128u * 1024u, "Cube L0C exceeds 128 KB");

// Vector UB Phase 0 (192 KB total — Bulk All-Q Publish + CompactOwned):
//   CompactOwned layout: 0x00000 .. 0x0E4FF (57.25 KB)
//   Bulk Q ping-pong (disjoint from CompactOwned!):
//     qSendUb0 : 36 KB (0x10000 .. 0x18FFF) (or 72 KB single-buf if H_local=64)
//     qSendUb1 : 36 KB (0x19000 .. 0x21FFF)
static constexpr uint32_t kUbP0TopkIn = 0x00000u;
static constexpr uint32_t kUbP0Out = 0x02000u;
static constexpr uint32_t kUbP0Blk = 0x04000u;
static constexpr uint32_t kUbP0Off = 0x06000u;
static constexpr uint32_t kUbP0Local = 0x08000u;
static constexpr uint32_t kUbP0F32 = 0x0A000u;
static constexpr uint32_t kUbP0LimDiff = 0x0C000u;
static constexpr uint32_t kUbP0Mask0 = 0x0E000u;
static constexpr uint32_t kUbP0Mask1 = 0x0E100u;
static constexpr uint32_t kUbP0Mask2 = 0x0E200u;
static constexpr uint32_t kUbP0Mask3 = 0x0E300u;
static constexpr uint32_t kUbP0MaskVal = 0x0E400u;
static constexpr uint32_t kUbP0QSend0 = 0x10000u;
static constexpr uint32_t kUbP0QSend1 = 0x19000u;
static_assert(kUbP0MaskVal + 256u <= kUbP0QSend0,
              "Phase 0 CompactOwned overlaps QSend0");
static_assert(kUbP0QSend0 + 73728u <= 192u * 1024u,
              "Phase 0 UB exceeds 192 KB");

// Vector UB Phase 1 (192 KB total — Gather KV + Softmax + UB-Resident O_acc):
//   oAcc       : [32, 512] fp32  = 65,536 B (0x00000 .. 0x0FFFF)
//   pvTmp      : [16, 512] fp32  = 32,768 B (0x10000 .. 0x17FFF)
//                (also reused at epilogue as oBf16 [32, 512] bf16 = 32 KB)
//   qkUb       : [32, 128] fp32  = 16,384 B (0x18000 .. 0x1BFFF)
//   softTmp    : [32, 128] fp32  = 16,384 B (0x1C000 .. 0x1FFFF)
//                (also holds pBf16 [32, 128] bf16 = 8 KB at 0x1C000)
//   kvUb0      : [16, 512] bf16 (16 KB) + [16, 64] bf16 (2 KB) = 18 KB (0x20000)
//   kvUb1      : [16, 512] bf16 (16 KB) + [16, 64] bf16 (2 KB) = 18 KB (0x24800)
//   stateUb    : mOld/mNew/lOld/lNew/alpha/brc/lse/idx (12 KB at 0x29000)
static constexpr uint32_t kUbP1OAcc = 0x00000u;
static constexpr uint32_t kUbP1PvTmp = 0x10000u;
static constexpr uint32_t kUbP1OBf16 = 0x10000u;
static constexpr uint32_t kUbP1Qk = 0x18000u;
static constexpr uint32_t kUbP1SoftTmp = 0x1C000u;
static constexpr uint32_t kUbP1PBf16 = 0x1C000u;
static constexpr uint32_t kUbP1Kv0Nope = 0x20000u;
static constexpr uint32_t kUbP1Kv0Rope = 0x24000u;
static constexpr uint32_t kUbP1Kv1Nope = 0x24800u;
static constexpr uint32_t kUbP1Kv1Rope = 0x28800u;
static constexpr uint32_t kUbP1MOld = 0x29000u;    // 32 fp32 = 128 B
static constexpr uint32_t kUbP1MNew = 0x29100u;    // 32 fp32 = 128 B
static constexpr uint32_t kUbP1LOld = 0x29200u;    // 32 fp32 = 128 B
static constexpr uint32_t kUbP1LNew = 0x29300u;    // 32 fp32 = 128 B
static constexpr uint32_t kUbP1Alpha = 0x29400u;   // 32 fp32 = 128 B
static constexpr uint32_t kUbP1LCur = 0x29500u;    // 32 fp32 = 128 B
static constexpr uint32_t kUbP1Lse = 0x29600u;     // 64 fp32 = 256 B
static constexpr uint32_t kUbP1Brc = 0x29800u;     // [32, 8] fp32 = 1024 B
static constexpr uint32_t kUbP1Idx = 0x29C00u;     // 128 int32 = 512 B
static constexpr uint32_t kUbP1ZeroRow = 0x2A000u; // 512 bf16 = 1024 B
static constexpr uint32_t kUbP1Bt = 0x2A400u;      // up to 1024 int32 = 4 KB
static constexpr uint32_t kUbP1Total = 0x2B400u;   // 173 KB
static_assert(kUbP1Total <= 192u * 1024u, "Phase 1 UB exceeds 192 KB");
static constexpr uint32_t kBtCacheMax = 1024u;

// Vector UB Phase 2 (192 KB total — reduceSplits & Generalized LSE Combine):
// Supports up to r_tile = 16 for DCP 2 (H_local >= 16, W=2) and r_tile = 8/4
// for DCP 4/8/16!
//   oIn0      : 32 KB (0x00000)  (2x16h, 4x8h, or 8x4h bf16)
//   oIn1      : 32 KB (0x08000)
//   accFp32   : 32 KB (0x10000)  ([16, 512] fp32 max)
//   tmpFp32   : 32 KB (0x18000)  ([16, 512] fp32 max)
//   oOut0     : 16 KB (0x20000)  ([16, 512] bf16 max)
//   oOut1     : 16 KB (0x24000)  ([16, 512] bf16 max)
//   lseCache  :  4 KB (0x28000)  (up to 16 peers x 32 fp32)
//   expIn     :  1 KB (0x29000)
//   expOut    :  1 KB (0x29400)
//   vecSum    :  1 KB (0x29800)
//   vecMax    :  1 KB (0x29C00)
//   vecPivot  :  1 KB (0x2A000)
//   vecLseOut :  1 KB (0x2A400)
static constexpr uint32_t kUbP2In0 = 0x00000u;
static constexpr uint32_t kUbP2In1 = 0x08000u;
static constexpr uint32_t kUbP2Acc = 0x10000u;
static constexpr uint32_t kUbP2Tmp = 0x18000u;
static constexpr uint32_t kUbP2Out0 = 0x20000u;
static constexpr uint32_t kUbP2Out1 = 0x24000u;
static constexpr uint32_t kUbP2Lse = 0x28000u;
static constexpr uint32_t kUbP2ExpIn = 0x29000u;
static constexpr uint32_t kUbP2ExpOut = 0x29400u;
static constexpr uint32_t kUbP2Sum = 0x29800u;
static constexpr uint32_t kUbP2Max = 0x29C00u;
static constexpr uint32_t kUbP2Pivot = 0x2A000u;
static constexpr uint32_t kUbP2LseOut = 0x2A400u;
static constexpr uint32_t kUbP2Total = 0x2A800u;  // 170 KB
static_assert(kUbP2Total <= 192u * 1024u, "Phase 2 UB exceeds 192 KB");

// ============================================================================
// Explicit Cross-Core FFTS mode=2 Event IDs (Disjoint from SYNCALL 11..14)
// ============================================================================
static constexpr uint16_t kFftsV0ToC_KV = 0u;  // AIV0+1 MTE3 -> AIC KV ready
static constexpr uint16_t kFftsCToV0_KV = 1u;  // AIC MTE2 -> AIV0+1 KV free
static constexpr uint16_t kFftsCToV1_QK = 2u;  // AIC FIX  -> AIV0+1 QK ready
static constexpr uint16_t kFftsV1ToC_P = 3u;   // AIV0+1 MTE3 -> AIC P ready
static constexpr uint16_t kFftsCToV2_PV = 4u;  // AIC FIX  -> AIV0+1 PV ready
static constexpr uint16_t kFftsV2ToC_PV = 5u;  // AIV0+1 MTE2 -> AIC PV free

// Error codes returned by C host entrypoint
enum ErrorCode : int {
  kOk = 0,
  kErrNullPtr = 1,
  kErrInvalidDcp = 2,
  kErrInvalidHeads = 3,
  kErrInvalidRows = 4,
  kErrInvalidSplits = 5,
  kErrInvalidScale = 6,
  kErrMisalignedPtr = 7,
  kErrWindowTooSmall = 8,
  kErrFftsAddrFailed = 9,
};

// Kernel parameter struct passed by value (trivially copyable, zero GM chasing)
struct MegaDcpParams {
  uint64_t peer_win[kMaxDcpSize];  // IPC window base for ranks 0..dcp_size-1
  uint64_t win_size;               // Total KFC window bytes (>= 200 MiB)
  uint64_t half_win;               // Usable half window bytes (512B aligned)
  uint64_t usable_bytes;           // win_size - 512 KiB
  uint64_t o_region_bytes;         // 512B-aligned O shmem bytes per half
  uint64_t lse_region_bytes;       // 512B-aligned LSE shmem bytes per half
  uint32_t rows;                   // T in [1, 512]
  uint32_t blocks_per_row;         // block_table stride B
  uint32_t dcp_size;               // W in {2, 4, 8, 16}
  uint32_t dcp_shift;              // log2(W) in {1, 2, 3, 4}
  uint32_t dcp_rank;               // r in [0, W-1]
  uint32_t h_local;                // Local heads per rank
  uint32_t h_total;                // W * h_local in {32, 64, 128}
  uint32_t lse_stride;             // align8(h_local)
  uint32_t splits;                 // Split-KV shards in {1, 2, 3, 4, 6, 8}
  float scale;                     // Softmax scale
};

// ============================================================================
// Device Helpers (Explicit Sync, Cache Coherency, KFC Addressing)
// ============================================================================
#ifdef __CCE_AICORE__

AICORE inline void gm_dcci_line(__gm__ void* addr) {
  __asm__ __volatile__("" ::: "memory");
  dcci(addr, SINGLE_CACHE_LINE);
  __asm__ __volatile__("" ::: "memory");
}

AICORE inline int32_t gm_load_i32(__gm__ int32_t* addr) {
  return *reinterpret_cast<__gm__ volatile int32_t*>(addr);
}

AICORE inline void gm_store_i32(__gm__ int32_t* addr, int32_t val) {
  *reinterpret_cast<__gm__ volatile int32_t*>(addr) = val;
}

AICORE inline int64_t gm_load_i64(__gm__ int64_t* addr) {
  return *reinterpret_cast<__gm__ volatile int64_t*>(addr);
}

AICORE inline void gm_store_i64(__gm__ int64_t* addr, int64_t val) {
  *reinterpret_cast<__gm__ volatile int64_t*>(addr) = val;
}

AICORE inline int64_t kfc_read_next_epoch(const MegaDcpParams& p) {
  __gm__ int64_t* sync_base = reinterpret_cast<__gm__ int64_t*>(
      p.peer_win[p.dcp_rank] + p.usable_bytes +
      static_cast<uint64_t>(p.dcp_size) * 64ULL);
  gm_dcci_line(sync_base);
  return gm_load_i64(sync_base) + 1;
}

AICORE inline uint64_t kfc_half_base(const MegaDcpParams& p,
                                     uint32_t peer,
                                     int64_t epoch) {
  return p.peer_win[peer] + (static_cast<uint64_t>(epoch) & 1ULL) * p.half_win;
}

AICORE inline uint64_t kfc_q_base(const MegaDcpParams& p,
                                  uint32_t peer,
                                  int64_t epoch) {
  return kfc_half_base(p, peer, epoch) + p.o_region_bytes + p.lse_region_bytes;
}

AICORE inline uint64_t kfc_lse_base(const MegaDcpParams& p,
                                    uint32_t peer,
                                    int64_t epoch) {
  return kfc_half_base(p, peer, epoch) + p.o_region_bytes;
}

// Mode A (W in {2, 4}): Remote-only per-row Q ready flag (src != peer).
// Max offset at T=512, W=4: 8192 + 512 * 3 * 64 = 106,496 B < 524,288 B.
AICORE inline __gm__ int64_t* kfc_q_flag(const MegaDcpParams& p,
                                         uint32_t peer,
                                         uint32_t row,
                                         uint32_t src_rank) {
  const uint32_t slot = (src_rank < peer) ? src_rank : (src_rank - 1u);
  const uint64_t off =
      p.usable_bytes + kQFlagOffset +
      (static_cast<uint64_t>(row) * (p.dcp_size - 1u) + slot) * 64ULL;
  return reinterpret_cast<__gm__ int64_t*>(p.peer_win[peer] + off);
}

// Mode B (W in {8, 16}): Single per-rank bulk Q-all-ready flag (1024 B total).
// Eliminates O(T * W) per-row flags and 8/16-rank wave lockstep completely!
AICORE inline __gm__ int64_t* kfc_q_all_flag(const MegaDcpParams& p,
                                             uint32_t peer,
                                             uint32_t src_rank) {
  const uint64_t off =
      p.usable_bytes + kQFlagOffset + static_cast<uint64_t>(src_rank) * 64ULL;
  return reinterpret_cast<__gm__ int64_t*>(p.peer_win[peer] + off);
}

AICORE inline void sync_all_mix() {
  pto::SYNCALL_IMPL<pto::SyncCoreType::Mix>();
}

AICORE inline void sync_all_aiv() {
  pto::SYNCALL_IMPL<pto::SyncCoreType::AIVOnly>();
}

AICORE inline bool is_finite_f32(float v) {
  union {
    float f;
    uint32_t u;
  } cvt;
  cvt.f = v;
  return (cvt.u & 0x7F800000u) != 0x7F800000u;
}

AICORE inline float neg_inf_f32() {
  union {
    uint32_t u;
    float f;
  } cvt;
  cvt.u = 0xFF800000u;
  return cvt.f;
}

#endif  // __CCE_AICORE__

// ============================================================================
// CUBE STAGE (AIC): L1-Resident Q + L1-Resident KV Reuse for MM1 & MM2
// ============================================================================
#if defined(__DAV_C220_CUBE__)

// Fast LoadData2D(ifTranspose=false) for [128, 128] K^T (64 fractals)
AICORE inline void cube_load_l1_to_l0b_128x128_nt(uint32_t l0b_off,
                                                  uint32_t l1_off) {
  using __cce_scalar::addr_cal_mode_t;
  load_cbuf_to_cb(reinterpret_cast<__cb__ half*>(l0b_off),
                  reinterpret_cast<__cbuf__ half*>(l1_off),
                  0u,
                  64u,
                  1u,
                  0u,
                  0u,
                  false,
                  addr_cal_mode_t(0));
}

// Fast LoadData2D(ifTranspose=false) for [64, 128] K_rope^T (32 fractals)
AICORE inline void cube_load_l1_to_l0b_64x128_nt(uint32_t l0b_off,
                                                 uint32_t l1_off) {
  using __cce_scalar::addr_cal_mode_t;
  load_cbuf_to_cb(reinterpret_cast<__cb__ half*>(l0b_off),
                  reinterpret_cast<__cbuf__ half*>(l1_off),
                  0u,
                  32u,
                  1u,
                  0u,
                  0u,
                  false,
                  addr_cal_mode_t(0));
}

// Fast LoadData2D(ifTranspose=true) for reusing [128, 128] K_nope in L1
// as V[K=128, N=128] in L0B (zero GM reload, zero LoadData3DV2!).
AICORE inline void cube_load_l1_to_l0b_128x128_tr(uint32_t l0b_off,
                                                  uint32_t l1_off) {
  using __cce_scalar::addr_cal_mode_t;
  __cb__ half* dst = reinterpret_cast<__cb__ half*>(l0b_off);
  __cbuf__ half* src = reinterpret_cast<__cbuf__ half*>(l1_off);
  for (uint32_t r1 = 0u; r1 < 8u; ++r1) {
    load_cbuf_to_cb(dst + r1 * 8u * 256u,
                    src,
                    static_cast<uint16_t>(r1),
                    8u,
                    8u,
                    0u,
                    0u,
                    true,
                    addr_cal_mode_t(0));
  }
}

template <uint32_t MHeads>
AICORE inline void cube_load_q_block(__gm__ bfloat16_t* q_row_base,
                                     uint32_t m_start) {
  using namespace pto;
  // Single contiguous ND2NZ DMA loads Q_nope[MHeads,512] + Q_rope[MHeads,64]
  // directly into kL1OffQNope..kL1OffQRope+8KB in exact C0-column order!
  using TileQAll = Tile<TileType::Mat,
                        bfloat16_t,
                        MHeads,
                        kDimTotal,
                        BLayout::ColMajor,
                        MHeads,
                        kDimTotal,
                        SLayout::RowMajor,
                        512>;
  using GlobalQAll = GlobalTensor<bfloat16_t,
                                  Shape<1, 1, 1, MHeads, kDimTotal>,
                                  Stride<1, 1, 1, kDimTotal, 1>,
                                  Layout::ND>;

  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
  __gm__ bfloat16_t* q_ptr =
      q_row_base + static_cast<uint64_t>(m_start) * kDimTotal;
  TileQAll qMat;
  TASSIGN(qMat, kL1OffQNope);
  GlobalQAll qg(q_ptr);
  TLOAD(qMat, qg);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
}

// Load 128-token KV panel from L2 GM workspace into Cube L1[slot] in exact
// (d1, tok1, tok0, d0) layout so BOTH MM1 (nt) and MM2 (tr) hit L1 directly!
// Single contiguous 128KB ND2NZ DMA for all 4 K_nope chunks + 16KB for K_rope!
AICORE inline void cube_load_kv_panel(__gm__ bfloat16_t* kv_panel_gm,
                                      uint32_t slot) {
  using namespace pto;
  using TileK512 = Tile<TileType::Mat,
                        bfloat16_t,
                        kDimNope,
                        kPanelS,
                        BLayout::RowMajor,
                        kDimNope,
                        kPanelS,
                        SLayout::ColMajor,
                        512>;
  using TileK64 = Tile<TileType::Mat,
                       bfloat16_t,
                       kDimRope,
                       kPanelS,
                       BLayout::RowMajor,
                       kDimRope,
                       kPanelS,
                       SLayout::ColMajor,
                       512>;
  using GlobalKNope = GlobalTensor<bfloat16_t,
                                   Shape<1, 1, 1, kDimNope, kPanelS>,
                                   Stride<1, 1, 1, 1, kDimNope>,
                                   Layout::DN>;
  using GlobalKRope = GlobalTensor<bfloat16_t,
                                   Shape<1, 1, 1, kDimRope, kPanelS>,
                                   Stride<1, 1, 1, 1, kDimRope>,
                                   Layout::DN>;

  const uint32_t l1_base = (slot == 0u) ? kL1OffKv0 : kL1OffKv1;
  if (slot == 0u) {
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
  } else {
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
  }
  {
    TileK512 kMat;
    TASSIGN(kMat, l1_base);
    GlobalKNope kg(kv_panel_gm);
    TLOAD(kMat, kg);
  }
  {
    TileK64 krMat;
    TASSIGN(krMat, l1_base + 4u * kL1KvChunkBytes);
    GlobalKRope krg(kv_panel_gm + kKvNopePanelElems);
    TLOAD(krMat, krg);
  }
  // KV panel in GM is now fully copied into Cube L1; release GM slot to AIV!
  ffts_cross_core_sync(PIPE_MTE2, getFFTSMsg(FFTS_MODE_VAL, kFftsCToV0_KV));
  if (slot == 0u) {
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
  } else {
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
  }
}

// Compute MM1: S[MHeads, 128] = Q_nope[MHeads, 512] @ K_nope^T + Q_rope @ K_rope^T
// Software-pipelined MTE1 || M across all 5 K-chunks (4x128 nope + 64 rope)!
// Stores FP32 scores to qk_gm[slot] and signals kFftsCToV1_QK.
template <uint32_t MHeads>
AICORE inline void cube_compute_mm1(__gm__ float* qk_gm, uint32_t slot) {
  using namespace pto;
  using TileQ128 = Tile<TileType::Mat,
                        bfloat16_t,
                        MHeads,
                        128,
                        BLayout::ColMajor,
                        MHeads,
                        128,
                        SLayout::RowMajor,
                        512>;
  using TileQ64 = Tile<TileType::Mat,
                       bfloat16_t,
                       MHeads,
                       64,
                       BLayout::ColMajor,
                       MHeads,
                       64,
                       SLayout::RowMajor,
                       512>;
  using TileLeft128 = TileLeft<bfloat16_t, MHeads, 128, MHeads, 128>;
  using TileLeft64 = TileLeft<bfloat16_t, MHeads, 64, MHeads, 64>;
  using TileRight128 = TileRight<bfloat16_t, 128, kPanelS, 128, kPanelS>;
  using TileRight64 = TileRight<bfloat16_t, 64, kPanelS, 64, kPanelS>;
  using TileAccQK = TileAcc<float, MHeads, kPanelS, MHeads, kPanelS>;
  using GlobalQK = GlobalTensor<float,
                                Shape<1, 1, 1, MHeads, kPanelS>,
                                Stride<1, 1, 1, kPanelS, 1>,
                                Layout::ND>;

  const uint32_t l1_kv = (slot == 0u) ? kL1OffKv0 : kL1OffKv1;
  if (slot == 0u) {
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
  } else {
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
  }

  TileAccQK acc;
  TASSIGN(acc, kL0COff0);

  // Prologue: load K-chunk 0 into L0A[0] / L0B[0]
  {
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    TileQ128 qMat0;
    TASSIGN(qMat0, kL1OffQNope);
    TileLeft128 qLeft0;
    TASSIGN(qLeft0, kL0AOff0);
    TMOV(qLeft0, qMat0);
    cube_load_l1_to_l0b_128x128_nt(kL0BOff0, l1_kv);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
  }

  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);

  // Overlapped loop k = 0..3: prefetch k+1 (or rope at k=3) into L0A/L0B[nxt]
  // BEFORE waiting on current k's MTE1->M so MTE1 and M run concurrently!
  for (uint32_t k = 0u; k < 4u; ++k) {
    const uint32_t cur = k & 1u;
    const uint32_t nxt = cur ^ 1u;
    const uint32_t l0a_cur = (cur == 0u) ? kL0AOff0 : kL0AOff1;
    const uint32_t l0b_cur = (cur == 0u) ? kL0BOff0 : kL0BOff1;
    const uint32_t l0a_nxt = (nxt == 0u) ? kL0AOff0 : kL0AOff1;
    const uint32_t l0b_nxt = (nxt == 0u) ? kL0BOff0 : kL0BOff1;

    // Issue next chunk's MTE1 into opposite L0A/L0B buffer!
    if (nxt == 0u) {
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    } else {
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    }
    if (k < 3u) {
      TileQ128 qMatN;
      TASSIGN(qMatN, kL1OffQNope + (k + 1u) * kL1QChunkBytes);
      TileLeft128 qLeftN;
      TASSIGN(qLeftN, l0a_nxt);
      TMOV(qLeftN, qMatN);
      cube_load_l1_to_l0b_128x128_nt(l0b_nxt, l1_kv + (k + 1u) * kL1KvChunkBytes);
    } else {
      // k == 3 -> nxt == 0: prefetch RoPE [64, 64] x [64, 128] into L0A[0]/L0B[0]!
      TileQ64 qRopeMat;
      TASSIGN(qRopeMat, kL1OffQRope);
      TileLeft64 qRopeLeft;
      TASSIGN(qRopeLeft, l0a_nxt);
      TMOV(qRopeLeft, qRopeMat);
      cube_load_l1_to_l0b_64x128_nt(l0b_nxt, l1_kv + 4u * kL1KvChunkBytes);
    }
    if (nxt == 0u) {
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    } else {
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    }

    // Compute current chunk k on PIPE_M
    if (cur == 0u) {
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    } else {
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    }
    TileLeft128 qLeftC;
    TASSIGN(qLeftC, l0a_cur);
    TileRight128 kRightC;
    TASSIGN(kRightC, l0b_cur);
    if (k == 0u) {
      TMATMUL(acc, qLeftC, kRightC);
    } else {
      TMATMUL_ACC(acc, qLeftC, kRightC);
    }
    if (cur == 0u) {
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    } else {
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    }
  }

  // Epilogue: accumulate K_rope (prefetched into L0A[0]/L0B[0] during k=3!)
  {
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    TileLeft64 qRopeLeft;
    TASSIGN(qRopeLeft, kL0AOff0);
    TileRight64 kRopeRight;
    TASSIGN(kRopeRight, kL0BOff0);
    TMATMUL_ACC(acc, qRopeLeft, kRopeRight);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
  }

  set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  GlobalQK qkg(qk_gm);
  TSTORE(qkg, acc);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
  ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(FFTS_MODE_VAL, kFftsCToV1_QK));
}

// Compute MM2: PV[MHeads, 512] = P_bf16[MHeads, 128] @ V[128, 512]
// Reuses V directly from L1[slot] with 3-stage MTE1 || M || FIX overlap!
template <uint32_t MHeads>
AICORE inline void cube_compute_mm2(__gm__ bfloat16_t* p_gm,
                                    __gm__ float* pv_gm,
                                    uint32_t slot) {
  using namespace pto;
  using TileP = Tile<TileType::Mat,
                     bfloat16_t,
                     MHeads,
                     kPanelS,
                     BLayout::ColMajor,
                     MHeads,
                     kPanelS,
                     SLayout::RowMajor,
                     512>;
  using TileLeftP = TileLeft<bfloat16_t, MHeads, kPanelS, MHeads, kPanelS>;
  using TileRightV = TileRight<bfloat16_t, kPanelS, 128, kPanelS, 128>;
  using TileAccPV = TileAcc<float, MHeads, 128, MHeads, 128>;
  using GlobalP = GlobalTensor<bfloat16_t,
                               Shape<1, 1, 1, MHeads, kPanelS>,
                               Stride<1, 1, 1, kPanelS, 1>,
                               Layout::ND>;
  using GlobalPV = GlobalTensor<float,
                                Shape<1, 1, 1, MHeads, 128>,
                                Stride<1, 1, 1, kDimNope, 1>,
                                Layout::ND>;

  const uint32_t l1_p = (slot == 0u) ? kL1OffP0 : kL1OffP1;
  const uint32_t l1_kv = (slot == 0u) ? kL1OffKv0 : kL1OffKv1;

  // Load P_bf16 [MHeads, 128] into L1 -> pinned L0A (kL0AOffP)
  TileP pMat;
  TASSIGN(pMat, l1_p);
  GlobalP pg(p_gm);
  TLOAD(pMat, pg);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);

  TileLeftP pLeft;
  TASSIGN(pLeft, kL0AOffP);
  TMOV(pLeft, pMat);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);

  // Prologue: prefetch V tile n=0 into L0B[0]
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
  cube_load_l1_to_l0b_128x128_tr(kL0BOff0, l1_kv);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);

  // 3-stage overlapped loop across 4 N-tiles (128 cols each of D=512):
  //   MTE1 prefetches V[n+1] into L0B[nxt]
  //   M    computes   P @ V[n] into L0C[cur]
  //   FIX  stores     L0C[prev] -> pv_gm[(n-1)*128]
  for (uint32_t n = 0u; n < 4u; ++n) {
    const uint32_t cur = n & 1u;
    const uint32_t nxt = cur ^ 1u;
    const uint32_t l0b_cur = (cur == 0u) ? kL0BOff0 : kL0BOff1;
    const uint32_t l0b_nxt = (nxt == 0u) ? kL0BOff0 : kL0BOff1;
    const uint32_t l0c_cur = (cur == 0u) ? kL0COff0 : kL0COff1;
    const uint32_t l0c_prev = (nxt == 0u) ? kL0COff0 : kL0COff1;

    // 1) Prefetch V[n+1] into opposite L0B[nxt]
    if (n + 1u < 4u) {
      if (nxt == 0u) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
      } else {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
      }
      cube_load_l1_to_l0b_128x128_tr(l0b_nxt, l1_kv + (n + 1u) * kL1KvChunkBytes);
      if (nxt == 0u) {
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
      } else {
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
      }
    }

    // 2) Compute P @ V[n] into L0C[cur]
    if (cur == 0u) {
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    } else {
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    }
    TileRightV vRight;
    TASSIGN(vRight, l0b_cur);
    TileAccPV pvAcc;
    TASSIGN(pvAcc, l0c_cur);
    TMATMUL(pvAcc, pLeft, vRight);
    if (cur == 0u) {
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    } else {
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    }

    // 3) Store previous tile's L0C[prev] via FIX in parallel with M!
    if (n > 0u) {
      if (nxt == 0u) {
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      } else {
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
      }
      TileAccPV pvPrev;
      TASSIGN(pvPrev, l0c_prev);
      GlobalPV pvg(pv_gm + (n - 1u) * 128u);
      TSTORE(pvg, pvPrev);
      if (nxt == 0u) {
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
      } else {
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
      }
    }
  }

  // Epilogue: store final tile n=3 (in L0C[1])!
  {
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    TileAccPV pvLast;
    TASSIGN(pvLast, kL0COff1);
    GlobalPV pvg(pv_gm + 3u * 128u);
    TSTORE(pvg, pvLast);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
  }

  // Release L1 KV slot[slot] for reuse by next panel's cube_load_kv_panel!
  if (slot == 0u) {
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
  } else {
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
  }
  pipe_barrier(PIPE_M);
  ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(FFTS_MODE_VAL, kFftsCToV2_PV));
}

template <uint32_t MHeads>
AICORE inline void run_cube_mblock(__gm__ bfloat16_t* q_row_base,
                                   uint32_t m_start,
                                   __gm__ uint8_t* grp_ws,
                                   uint32_t n_panels,
                                   bool is_first_mblock) {
  __gm__ bfloat16_t* kv_gm[2] = {
      reinterpret_cast<__gm__ bfloat16_t*>(grp_ws + kGrpOffKv0),
      reinterpret_cast<__gm__ bfloat16_t*>(grp_ws + kGrpOffKv1)};
  __gm__ float* qk_gm[2] = {
      reinterpret_cast<__gm__ float*>(grp_ws + kGrpOffQk0),
      reinterpret_cast<__gm__ float*>(grp_ws + kGrpOffQk1)};
  __gm__ bfloat16_t* p_gm[2] = {
      reinterpret_cast<__gm__ bfloat16_t*>(grp_ws + kGrpOffP0),
      reinterpret_cast<__gm__ bfloat16_t*>(grp_ws + kGrpOffP1)};
  __gm__ float* pv_gm[2] = {
      reinterpret_cast<__gm__ float*>(grp_ws + kGrpOffPv0),
      reinterpret_cast<__gm__ float*>(grp_ws + kGrpOffPv1)};

  // Prologue: Wait for panel 0 KV (and Q ready on first m_block), load Q once!
  wait_flag_dev(kFftsV0ToC_KV);
  cube_load_q_block<MHeads>(q_row_base, m_start);
  cube_load_kv_panel(kv_gm[0], 0u);
  cube_compute_mm1<MHeads>(qk_gm[0], 0u);

  for (uint32_t p = 0u; p < n_panels; ++p) {
    const uint32_t cur = p & 1u;
    const uint32_t nxt = cur ^ 1u;
    if (p + 1u < n_panels) {
      // Overlap loading & MM1 of panel p+1 with AIV's Softmax of panel p!
      wait_flag_dev(kFftsV0ToC_KV);
      cube_load_kv_panel(kv_gm[nxt], nxt);
      cube_compute_mm1<MHeads>(qk_gm[nxt], nxt);
    }
    wait_flag_dev(kFftsV1ToC_P);
    if (p >= 2u) {
      wait_flag_dev(kFftsV2ToC_PV);
    }
    cube_compute_mm2<MHeads>(p_gm[cur], pv_gm[cur], cur);
  }

  // Drain remaining PV consumer tokens so cross-row FFTS state is 0!
  const uint32_t drain_pv = (n_panels < 2u) ? n_panels : 2u;
  for (uint32_t d = 0u; d < drain_pv; ++d) {
    wait_flag_dev(kFftsV2ToC_PV);
  }
  // Release L1 Q buffer for next row / next m_block!
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
  (void)is_first_mblock;
}

AICORE inline void run_cube_phase1(const MegaDcpParams& p,
                                   int64_t epoch,
                                   __gm__ uint8_t* ws_base) {
  const uint32_t blk = static_cast<uint32_t>(get_block_idx());
  const uint32_t g_rows = kMaxGroups / p.splits;
  const uint32_t active_groups =
      ((p.rows < g_rows) ? p.rows : g_rows) * p.splits;
  if (blk >= active_groups) {
    return;
  }

  // Initialize intra-core pipeline credits once for this AIC
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);

  const uint32_t shard = blk % p.splits;
  const uint32_t row_start = blk / p.splits;
  __gm__ int32_t* owned_gm =
      reinterpret_cast<__gm__ int32_t*>(ws_base + kWsOffOwned);
  __gm__ uint8_t* grp_ws =
      ws_base + kWsOffGroups + static_cast<uint64_t>(blk) * kGroupWsBytes;
  __gm__ bfloat16_t* q_shmem =
      reinterpret_cast<__gm__ bfloat16_t*>(kfc_q_base(p, p.dcp_rank, epoch));

  for (uint32_t row = row_start; row < p.rows; row += g_rows) {
    __gm__ int32_t* own_slot = owned_gm + row * kOwnedRowStride;
    gm_dcci_line(own_slot);
    const uint32_t owned = static_cast<uint32_t>(gm_load_i32(own_slot));
    const uint32_t begin = (owned * shard) / p.splits;
    const uint32_t end = (owned * (shard + 1u)) / p.splits;
    const uint32_t count = end - begin;
    if (count == 0u) {
      continue;
    }
    const uint32_t n_panels = (count + kPanelS - 1u) / kPanelS;
    __gm__ bfloat16_t* q_row =
        q_shmem + static_cast<uint64_t>(row) * p.h_total * kDimTotal;
    if (p.h_total == 64u) {
      run_cube_mblock<64>(q_row, 0u, grp_ws, n_panels, true);
    } else if (p.h_total == 32u) {
      run_cube_mblock<32>(q_row, 0u, grp_ws, n_panels, true);
    } else {
      // H_total == 128: two 64-head blocks
      run_cube_mblock<64>(q_row, 0u, grp_ws, n_panels, true);
      run_cube_mblock<64>(q_row, 64u, grp_ws, n_panels, false);
    }
  }

  // Drain intra-core credits cleanly
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
}

#endif  // __DAV_C220_CUBE__

// ============================================================================
// VECTOR STAGE (AIV): Phase 0 (Early Q + Compact), Phase 1 (Gather + Softmax
// + UB-Resident O_acc + Direct O/LSE Push), Phase 2 (SplitReduce + Sync +
// Generalized Vectorized LSE Combine)
// ============================================================================
#if defined(__DAV_C220_VEC__)

// Mode A (W in {2, 4}): Async split single-row Q publish (Part 1: issue DMA).
// Loads local Q[row] into ub_off and launches remote HCCS MTE3 DMA without
// stalling PIPE_S/PIPE_MTE2. Caller MUST pair with vec_publish_q_row_finish().
AICORE inline void vec_publish_q_row_issue(const MegaDcpParams& p,
                                           int64_t epoch,
                                           uint32_t row,
                                           __gm__ bfloat16_t* q_nope_gm,
                                           __gm__ bfloat16_t* q_rope_gm,
                                           uint32_t ub_off,
                                           uint32_t peer_begin,
                                           uint32_t peer_end) {
  if (peer_begin >= peer_end) {
    return;
  }
  __ubuf__ bfloat16_t* ub = reinterpret_cast<__ubuf__ bfloat16_t*>(ub_off);
  __gm__ bfloat16_t* src_nope =
      q_nope_gm + static_cast<uint64_t>(row) * p.h_local * kDimNope;
  __gm__ bfloat16_t* src_rope =
      q_rope_gm + static_cast<uint64_t>(row) * p.h_local * kDimRope;

  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);

  copy_gm_to_ubuf(
      ub, src_nope, 0u, static_cast<uint16_t>(p.h_local), 32u, 0u, 4u);
  copy_gm_to_ubuf(ub + kDimNope,
                  src_rope,
                  0u,
                  static_cast<uint16_t>(p.h_local),
                  4u,
                  0u,
                  32u);
  set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID6);
  wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID6);

  const uint64_t dst_elem_off =
      (static_cast<uint64_t>(row) * p.h_total +
       static_cast<uint64_t>(p.dcp_rank) * p.h_local) *
      kDimTotal;
  const uint16_t total_blks =
      static_cast<uint16_t>((p.h_local * kDimTotal * 2u) / 32u);

  for (uint32_t i = peer_begin; i < peer_end; ++i) {
    const uint32_t peer = (p.dcp_rank + i) & (p.dcp_size - 1u);
    __gm__ bfloat16_t* dst =
        reinterpret_cast<__gm__ bfloat16_t*>(kfc_q_base(p, peer, epoch)) +
        dst_elem_off;
    copy_ubuf_to_gm(dst, ub, 0u, 1u, total_blks, 0u, 0u);
  }
  set_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
}

// Mode A (W in {2, 4}): Async split single-row Q publish (Part 2: post flags).
AICORE inline void vec_publish_q_row_finish(const MegaDcpParams& p,
                                            int64_t epoch,
                                            uint32_t row,
                                            uint32_t peer_begin,
                                            uint32_t peer_end) {
  if (peer_begin >= peer_end) {
    return;
  }
  wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
  for (uint32_t i = peer_begin; i < peer_end; ++i) {
    const uint32_t peer = (p.dcp_rank + i) & (p.dcp_size - 1u);
    if (peer != p.dcp_rank) {
      __gm__ int64_t* flg = kfc_q_flag(p, peer, row, p.dcp_rank);
      gm_store_i64(flg, epoch);
      gm_dcci_line(flg);
    }
  }
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
}

AICORE inline void vec_publish_q_row_range(const MegaDcpParams& p,
                                           int64_t epoch,
                                           uint32_t row,
                                           __gm__ bfloat16_t* q_nope_gm,
                                           __gm__ bfloat16_t* q_rope_gm,
                                           uint32_t ub_off,
                                           uint32_t peer_begin,
                                           uint32_t peer_end) {
  vec_publish_q_row_issue(
      p, epoch, row, q_nope_gm, q_rope_gm, ub_off, peer_begin, peer_end);
  vec_publish_q_row_finish(p, epoch, row, peer_begin, peer_end);
}

// Mode A (W in {2, 4}) Phase 0a: Publish initial Q waves (1 wave for DCP=2,
// 2 waves for DCP=4 when T > g_rows to absorb 4-rank binomial variance).
AICORE inline uint32_t mode_a_lookahead_waves(const MegaDcpParams& p,
                                              uint32_t g_rows) {
  return (p.dcp_size == 4u && p.rows > g_rows) ? 2u : 1u;
}

AICORE inline void vec_phase0_early_q_publish(const MegaDcpParams& p,
                                              int64_t epoch,
                                              uint32_t vec_id,
                                              __gm__ bfloat16_t* q_nope_gm,
                                              __gm__ bfloat16_t* q_rope_gm) {
  const uint32_t g_rows = kMaxGroups / p.splits;
  const uint32_t lookahead = mode_a_lookahead_waves(p, g_rows);
  const uint32_t q_init =
      (p.rows < lookahead * g_rows) ? p.rows : (lookahead * g_rows);
  const uint32_t total_pairs = q_init * p.dcp_size;
  if (total_pairs <= kNumAiv * 2u) {
    for (uint32_t task = vec_id; task < total_pairs; task += kNumAiv) {
      const uint32_t row = task / p.dcp_size;
      const uint32_t peer_idx = task % p.dcp_size;
      vec_publish_q_row_range(p,
                              epoch,
                              row,
                              q_nope_gm,
                              q_rope_gm,
                              kUbP0QSend0,
                              peer_idx,
                              peer_idx + 1u);
    }
  } else {
    const uint32_t half_w = p.dcp_size / 2u;
    const uint32_t total_halves = q_init * 2u;
    for (uint32_t task = vec_id; task < total_halves; task += kNumAiv) {
      const uint32_t row = task / 2u;
      const uint32_t h = task & 1u;
      vec_publish_q_row_range(p,
                              epoch,
                              row,
                              q_nope_gm,
                              q_rope_gm,
                              kUbP0QSend0,
                              h == 0u ? 0u : half_w,
                              h == 0u ? half_w : p.dcp_size);
    }
  }
}

// Mode B (W in {8, 16}) Phase 0a: Bulk Multi-Row Q AllGather across `n_workers`
// AIVs with double-buffered 36 KB ping-pong and rotated peer order!
AICORE inline void vec_phase0_bulk_q_publish(const MegaDcpParams& p,
                                             int64_t epoch,
                                             uint32_t worker_id,
                                             uint32_t n_workers,
                                             __gm__ bfloat16_t* q_nope_gm,
                                             __gm__ bfloat16_t* q_rope_gm) {
  const bool double_buf = (p.h_local <= 32u);
  const uint32_t max_chunk_rows = double_buf ? (32u / p.h_local) : 1u;
  const uint32_t chunk_rows =
      (p.rows < max_chunk_rows) ? p.rows : max_chunk_rows;
  const uint32_t n_chunks = (p.rows + chunk_rows - 1u) / chunk_rows;

  uint32_t p_splits = 1u;
  while (p_splits < p.dcp_size && n_chunks * p_splits < n_workers) {
    p_splits <<= 1u;
  }
  const uint32_t peers_per_split = p.dcp_size / p_splits;
  const uint32_t total_tasks = n_chunks * p_splits;

  __ubuf__ bfloat16_t* ub_buf[2] = {
      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbP0QSend0),
      reinterpret_cast<__ubuf__ bfloat16_t*>(
          double_buf ? kUbP0QSend1 : kUbP0QSend0)};

  const uint16_t row_blks =
      static_cast<uint16_t>((p.h_local * kDimTotal * 2u) / 32u);
  const uint16_t dst_stride =
      static_cast<uint16_t>(((p.h_total - p.h_local) * kDimTotal * 2u) / 32u);
  const uint64_t rank_head_off =
      static_cast<uint64_t>(p.dcp_rank) * p.h_local * kDimTotal;

  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  if (double_buf) {
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  }

  uint32_t pp = 0u;
  for (uint32_t task = worker_id; task < total_tasks; task += n_workers) {
    const uint32_t chunk = task / p_splits;
    const uint32_t ps = task % p_splits;
    const uint32_t row0 = chunk * chunk_rows;
    const uint32_t n_rows =
        (row0 + chunk_rows <= p.rows) ? chunk_rows : (p.rows - row0);
    const uint16_t tot_heads = static_cast<uint16_t>(n_rows * p.h_local);
    const uint32_t peer_begin = ps * peers_per_split;
    const uint32_t peer_end = peer_begin + peers_per_split;

    if (pp == 0u) {
      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    } else {
      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }

    __gm__ bfloat16_t* src_nope =
        q_nope_gm + static_cast<uint64_t>(row0) * p.h_local * kDimNope;
    __gm__ bfloat16_t* src_rope =
        q_rope_gm + static_cast<uint64_t>(row0) * p.h_local * kDimRope;
    copy_gm_to_ubuf(ub_buf[pp], src_nope, 0u, tot_heads, 32u, 0u, 4u);
    copy_gm_to_ubuf(
        ub_buf[pp] + kDimNope, src_rope, 0u, tot_heads, 4u, 0u, 32u);

    if (pp == 0u) {
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    } else {
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    }

    const uint64_t dst_elem_off =
        static_cast<uint64_t>(row0) * p.h_total * kDimTotal + rank_head_off;
    for (uint32_t i = peer_begin; i < peer_end; ++i) {
      const uint32_t peer = (p.dcp_rank + chunk + i) & (p.dcp_size - 1u);
      __gm__ bfloat16_t* dst =
          reinterpret_cast<__gm__ bfloat16_t*>(kfc_q_base(p, peer, epoch)) +
          dst_elem_off;
      copy_ubuf_to_gm(dst,
                      ub_buf[pp],
                      0u,
                      static_cast<uint16_t>(n_rows),
                      row_blks,
                      0u,
                      dst_stride);
    }

    if (pp == 0u) {
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    } else {
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }
    if (double_buf) {
      pp ^= 1u;
    }
  }

  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  if (double_buf) {
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  }
  // Ensure all local MTE3 Q writes complete before sync_all_aiv() posts flags!
  set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

// Phase 0b: Vectorized CompactOwned with exact int32 seq_kv bounds filtering!
// Keeps all x in topk[row] with:
//   x >= 0 && ((x / 128) % W == rank) && localIdx(x) < seq_kv[row]
// Writes exact count to owned_cnt[row] and dense local indices to compact_idx.
AICORE inline void vec_phase0_compact_owned(const MegaDcpParams& p,
                                            uint32_t vec_id,
                                            __gm__ int32_t* topk_gm,
                                            __gm__ int32_t* seq_kv_gm,
                                            __gm__ uint8_t* ws_base) {
  __ubuf__ int32_t* ub_in = reinterpret_cast<__ubuf__ int32_t*>(kUbP0TopkIn);
  __ubuf__ int32_t* ub_out = reinterpret_cast<__ubuf__ int32_t*>(kUbP0Out);
  __ubuf__ int32_t* ub_blk = reinterpret_cast<__ubuf__ int32_t*>(kUbP0Blk);
  __ubuf__ int32_t* ub_off = reinterpret_cast<__ubuf__ int32_t*>(kUbP0Off);
  __ubuf__ int32_t* ub_loc = reinterpret_cast<__ubuf__ int32_t*>(kUbP0Local);
  __ubuf__ float* ub_f32 = reinterpret_cast<__ubuf__ float*>(kUbP0F32);
  __ubuf__ int32_t* ub_diff = reinterpret_cast<__ubuf__ int32_t*>(kUbP0LimDiff);
  __ubuf__ uint16_t* m_ge0 = reinterpret_cast<__ubuf__ uint16_t*>(kUbP0Mask0);
  __ubuf__ uint16_t* m_lo = reinterpret_cast<__ubuf__ uint16_t*>(kUbP0Mask1);
  __ubuf__ uint16_t* m_hi = reinterpret_cast<__ubuf__ uint16_t*>(kUbP0Mask2);
  __ubuf__ uint16_t* m_lim = reinterpret_cast<__ubuf__ uint16_t*>(kUbP0Mask3);
  __ubuf__ uint16_t* m_val = reinterpret_cast<__ubuf__ uint16_t*>(kUbP0MaskVal);

  __gm__ int32_t* owned_gm =
      reinterpret_cast<__gm__ int32_t*>(ws_base + kWsOffOwned);
  __gm__ int32_t* compact_gm =
      reinterpret_cast<__gm__ int32_t*>(ws_base + kWsOffCompact);

  const int32_t block_shift = static_cast<int32_t>(kPageShift + p.dcp_shift);
  const int32_t block_span = static_cast<int32_t>(kPageSize * p.dcp_size);
  const int32_t block_skip = static_cast<int32_t>(block_span - kPageSize);
  const int32_t rank_lo = static_cast<int32_t>(p.dcp_rank * kPageSize);
  float f_lo = static_cast<float>(rank_lo);
  float f_hi = static_cast<float>(rank_lo + static_cast<int32_t>(kPageSize));

  // 2048 int32/fp32 = 32 repeats of 64 elements (256B/repeat)
  constexpr uint8_t kRpt32 = 32u;
  // 2048 bits = 128 uint16_t = 1 repeat of 128 uint16_t (256B)
  set_mask_norm();
  set_vector_mask(-1, -1);

  for (uint32_t row = vec_id; row < p.rows; row += kNumAiv) {
    gm_dcci_line(seq_kv_gm + row);
    const int32_t lim = gm_load_i32(seq_kv_gm + row);
    __gm__ int32_t* own_slot = owned_gm + row * kOwnedRowStride;
    if (lim <= 0) {
      gm_store_i32(own_slot, 0);
      gm_dcci_line(own_slot);
      continue;
    }

    const uint64_t row_off = static_cast<uint64_t>(row) * kTopK;
    copy_gm_to_ubuf(ub_in, topk_gm + row_off, 0u, 1u, 256u, 0u, 0u);
    vector_dup(ub_out, -1, kRpt32, 1u, 1u, 8u, 8u);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    // 1) Exact int32 arithmetic: blk = in >> block_shift
    vshr(ub_blk, ub_in, block_shift, kRpt32, 1u, 1u, 8u, 8u, false);
    // Cast in -> f32 solely to test sign (>= 0.0f is exact for all int32!)
    vconv_s322f32(ub_f32, ub_in, kRpt32, 1u, 1u, 8u, 8u);
    pipe_barrier(PIPE_V);

    // 2) off = in - blk * block_span; loc = in - blk * block_skip - rank_lo
    vmuls(ub_off, ub_blk, block_span, kRpt32, 1u, 1u, 8u, 8u);
    vmuls(ub_loc, ub_blk, block_skip, kRpt32, 1u, 1u, 8u, 8u);
    vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t*>(m_ge0),
              ub_f32,
              0.0f,
              kRpt32,
              1u,
              1u,
              8u,
              8u);
    pipe_barrier(PIPE_V);

    vsub(ub_off, ub_in, ub_off, kRpt32, 1u, 1u, 1u, 8u, 8u, 8u);
    vsub(ub_loc, ub_in, ub_loc, kRpt32, 1u, 1u, 1u, 8u, 8u, 8u);
    pipe_barrier(PIPE_V);

    vconv_s322f32(ub_f32, ub_off, kRpt32, 1u, 1u, 8u, 8u);
    vadds(ub_loc, ub_loc, -rank_lo, kRpt32, 1u, 1u, 8u, 8u);
    pipe_barrier(PIPE_V);

    // 3) Check off in [rank_lo, rank_lo + 128) (off <= 2047, exact in fp32)
    vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t*>(m_lo),
              ub_f32,
              f_lo,
              kRpt32,
              1u,
              1u,
              8u,
              8u);
    vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t*>(m_hi),
              ub_f32,
              f_hi,
              kRpt32,
              1u,
              1u,
              8u,
              8u);
    // 4) Exact int32 check: loc < lim  <=>  (loc - lim) < 0 (exact for all int32
    //    when loc >= 0 && lim > 0; cast sign bit via f32 < 0.0f!)
    vadds(ub_diff, ub_loc, -lim, kRpt32, 1u, 1u, 8u, 8u);
    pipe_barrier(PIPE_V);
    vconv_s322f32(ub_f32, ub_diff, kRpt32, 1u, 1u, 8u, 8u);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t*>(m_lim),
              ub_f32,
              0.0f,
              kRpt32,
              1u,
              1u,
              8u,
              8u);
    pipe_barrier(PIPE_V);

    // 5) Combine 4 bitmasks (128 uint16_t = 1 repeat)
    vand(m_val, m_ge0, m_lo, 1u, 1u, 1u, 1u, 8u, 8u, 8u);
    pipe_barrier(PIPE_V);
    vand(m_val, m_val, m_hi, 1u, 1u, 1u, 1u, 8u, 8u, 8u);
    pipe_barrier(PIPE_V);
    vand(m_val, m_val, m_lim, 1u, 1u, 1u, 1u, 8u, 8u, 8u);
    pipe_barrier(PIPE_V);

    // 6) Compact valid local indices using hardware vreducev2!
    set_mask_count();
    set_vector_mask(0, kTopK);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ub_out),
              reinterpret_cast<__ubuf__ uint32_t*>(ub_loc),
              reinterpret_cast<__ubuf__ uint32_t*>(m_val),
              1u,
              1u,
              0u,
              8u,
              8u);
    set_mask_norm();
    set_vector_mask(-1, -1);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    const uint32_t cnt = static_cast<uint32_t>(get_rsvd_cnt());

    gm_store_i32(own_slot, static_cast<int32_t>(cnt));
    gm_dcci_line(own_slot);

    if (cnt > 0u) {
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      const uint16_t store_blks = static_cast<uint16_t>((cnt + 7u) / 8u);
      copy_ubuf_to_gm(compact_gm + row_off, ub_out, 0u, 1u, store_blks, 0u, 0u);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    }
    // Loop-carried WAR barrier: ensure PIPE_V finished reading ub_in before
    // next row's copy_gm_to_ubuf(ub_in, ...).
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  }
}

// Gather up to 128 tokens of K_nope + K_rope for one panel into kv_panel_gm.
// AIV0 gathers [0..63], AIV1 gathers [64..127], with UB-cached block_table,
// contiguous run coalescing, AND 2-token strided pair coalescing!
// Tail rows [len..127] are zero-filled so Cube sees clean static [128, 576].
AICORE inline void vec_gather_kv_panel(const MegaDcpParams& p,
                                       uint32_t sub,
                                       uint32_t row,
                                       uint32_t panel_begin,
                                       uint32_t panel_len,
                                       bool bt_cached,
                                       __gm__ int32_t* compact_row_gm,
                                       __gm__ int32_t* block_table_gm,
                                       __gm__ bfloat16_t* kv_gm,
                                       __gm__ bfloat16_t* k_rope_gm,
                                       __gm__ bfloat16_t* kv_panel_gm) {
  const uint32_t half_s = kPanelS / 2u;  // 64 tokens per AIV
  const uint32_t my_start = (sub == 0u) ? 0u : half_s;
  const uint32_t my_end = my_start + half_s;

  // Load this AIV's 64 indices (256 B = 8 blocks) into UB
  __ubuf__ int32_t* idx_ub = reinterpret_cast<__ubuf__ int32_t*>(kUbP1Idx);
  __ubuf__ int32_t* bt_ub = reinterpret_cast<__ubuf__ int32_t*>(kUbP1Bt);
  const uint32_t valid_end = (panel_len < my_end) ? panel_len : my_end;
  const uint32_t valid_cnt =
      (valid_end > my_start) ? (valid_end - my_start) : 0u;

  if (valid_cnt > 0u) {
    const uint16_t idx_blks = static_cast<uint16_t>((valid_cnt + 7u) / 8u);
    copy_gm_to_ubuf(idx_ub,
                    compact_row_gm + panel_begin + my_start,
                    0u,
                    1u,
                    idx_blks,
                    0u,
                    0u);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
  }

  __ubuf__ bfloat16_t* ub_nope[2] = {
      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbP1Kv0Nope),
      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbP1Kv1Nope)};
  __ubuf__ bfloat16_t* ub_rope[2] = {
      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbP1Kv0Rope),
      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbP1Kv1Rope)};
  __gm__ int32_t* bt_row =
      block_table_gm + static_cast<uint64_t>(row) * p.blocks_per_row;
  __gm__ bfloat16_t* dst_nope_base = kv_panel_gm;
  __gm__ bfloat16_t* dst_rope_base = kv_panel_gm + kKvNopePanelElems;

  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

  uint32_t pp = 0u;
  uint32_t pos = 0u;
  while (pos < valid_cnt) {
    const uint32_t chunk = ((valid_cnt - pos) < 16u) ? (valid_cnt - pos) : 16u;
    if (pp == 0u) {
      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    } else {
      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }

    // Coalesce consecutive tokens on same page, or pair-stride 2 tokens!
    uint32_t i = 0u;
    while (i < chunk) {
      const uint32_t loc0 = static_cast<uint32_t>(idx_ub[pos + i]);
      const uint32_t page0 = loc0 >> kPageShift;
      const uint32_t off0 = loc0 & (kPageSize - 1u);
      const int32_t phys_blk0 =
          bt_cached ? bt_ub[page0] : bt_row[page0];
      uint32_t run = 1u;
      while (i + run < chunk) {
        const uint32_t loc_n = static_cast<uint32_t>(idx_ub[pos + i + run]);
        if (loc_n == loc0 + run && ((loc_n >> kPageShift) == page0)) {
          ++run;
        } else {
          break;
        }
      }
      const uint64_t phys_tok0 =
          static_cast<uint64_t>(phys_blk0) * kPageSize + off0;

      copy_gm_to_ubuf(ub_nope[pp] + i * kDimNope,
                      kv_gm + phys_tok0 * kDimNope,
                      0u,
                      1u,
                      static_cast<uint16_t>(run * 32u),
                      0u,
                      0u);
      copy_gm_to_ubuf(ub_rope[pp] + i * kDimRope,
                      k_rope_gm + phys_tok0 * kDimRope,
                      0u,
                      1u,
                      static_cast<uint16_t>(run * 4u),
                      0u,
                      0u);
      i += run;
    }

    if (pp == 0u) {
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    } else {
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    }
    copy_ubuf_to_gm(dst_nope_base + (my_start + pos) * kDimNope,
                    ub_nope[pp],
                    0u,
                    1u,
                    static_cast<uint16_t>(chunk * 32u),
                    0u,
                    0u);
    copy_ubuf_to_gm(dst_rope_base + (my_start + pos) * kDimRope,
                    ub_rope[pp],
                    0u,
                    1u,
                    static_cast<uint16_t>(chunk * 4u),
                    0u,
                    0u);
    if (pp == 0u) {
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    } else {
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }
    pp ^= 1u;
    pos += chunk;
  }

  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

  // Zero-fill any tail rows in [my_start + valid_cnt .. my_end) using pre-zeroed
  // kUbP1ZeroRow (initialized once per row -> zero PIPE_V stall per panel!).
  if (valid_cnt < half_s) {
    __ubuf__ bfloat16_t* z_ub =
        reinterpret_cast<__ubuf__ bfloat16_t*>(kUbP1ZeroRow);
    for (uint32_t r = my_start + valid_cnt; r < my_end; ++r) {
      copy_ubuf_to_gm(dst_nope_base + r * kDimNope, z_ub, 0u, 1u, 32u, 0u, 0u);
      copy_ubuf_to_gm(dst_rope_base + r * kDimRope, z_ub, 0u, 1u, 4u, 0u, 0u);
    }
  }
}

// Mode A (W in {2, 4}): Wait for all remote peers' Q flags for `row` (split
// across AIV0 & AIV1!).
AICORE inline void vec_wait_q_row(const MegaDcpParams& p,
                                  int64_t epoch,
                                  uint32_t row,
                                  uint32_t sub) {
  for (uint32_t r = sub; r < p.dcp_size; r += 2u) {
    if (r == p.dcp_rank) {
      continue;
    }
    __gm__ int64_t* flg = kfc_q_flag(p, p.dcp_rank, row, r);
    do {
      gm_dcci_line(flg);
    } while (gm_load_i64(flg) != epoch);
  }
}

// Mode B (W in {8, 16}): Wait ONCE per AIV for all remote peers' bulk
// Q-all-ready flags (split across AIV0 & AIV1!).
AICORE inline void vec_wait_q_all(const MegaDcpParams& p,
                                  int64_t epoch,
                                  uint32_t sub) {
  for (uint32_t r = sub; r < p.dcp_size; r += 2u) {
    if (r == p.dcp_rank) {
      continue;
    }
    __gm__ int64_t* flg = kfc_q_all_flag(p, p.dcp_rank, r);
    do {
      gm_dcci_line(flg);
    } while (gm_load_i64(flg) != epoch);
  }
}

// Write empty-shard outputs (count == 0) directly to peers or partial stats.
template <uint32_t AivH>
AICORE inline void vec_emit_empty(const MegaDcpParams& p,
                                  int64_t epoch,
                                  uint32_t row,
                                  uint32_t shard,
                                  uint32_t head_start,
                                  __gm__ uint8_t* ws_base) {
  const float ninf = neg_inf_f32();
  if (p.splits > 1u) {
    // Only write m = -inf, l = 0; reduceSplits skips l == 0 without reading O!
    const uint64_t stat_idx =
        static_cast<uint64_t>(shard * p.rows + row) * p.h_total + head_start;
    __gm__ float* part_max =
        reinterpret_cast<__gm__ float*>(ws_base + kWsOffPartStat);
    __gm__ float* part_sum = part_max + static_cast<uint64_t>(p.splits) *
                                            p.rows * p.h_total;
    __ubuf__ float* ub_m = reinterpret_cast<__ubuf__ float*>(kUbP1MNew);
    __ubuf__ float* ub_l = reinterpret_cast<__ubuf__ float*>(kUbP1LNew);
    set_mask_norm();
    set_vector_mask(-1, -1);
    for (uint32_t i = 0u; i < AivH; ++i) {
      ub_m[i] = ninf;
      ub_l[i] = 0.0f;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    const uint16_t blks = static_cast<uint16_t>(AivH / 8u);
    copy_ubuf_to_gm(part_max + stat_idx, ub_m, 0u, 1u, blks, 0u, 0u);
    copy_ubuf_to_gm(part_sum + stat_idx, ub_l, 0u, 1u, blks, 0u, 0u);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    return;
  }

  // splits == 1: write O = 0 and LSE = -inf directly to owner peers!
  __ubuf__ uint16_t* z_ub = reinterpret_cast<__ubuf__ uint16_t*>(kUbP1OBf16);
  __ubuf__ float* lse_ub = reinterpret_cast<__ubuf__ float*>(kUbP1Lse);
  set_mask_norm();
  set_vector_mask(-1, -1);
  // Zero AivH * 512 bf16 (up to 32 * 512 = 16384 bf16 = 128 repeats of 128 u16)
  vector_dup(z_ub, static_cast<uint16_t>(0u), static_cast<uint8_t>(AivH * 4u),
             1u, 1u, 8u, 8u);
  for (uint32_t i = 0u; i < p.lse_stride; ++i) {
    lse_ub[i] = ninf;
  }
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);

  const uint64_t rank_o_elems =
      static_cast<uint64_t>(p.rows) * p.h_local * kDimNope;
  const uint64_t rank_lse_elems =
      static_cast<uint64_t>(p.rows) * p.lse_stride;
  const uint16_t lse_blks = static_cast<uint16_t>(p.lse_stride / 8u);
  __gm__ bfloat16_t* self_o_gm =
      reinterpret_cast<__gm__ bfloat16_t*>(ws_base + kWsOffSelfO);

  const uint32_t head_end = head_start + AivH;
  uint32_t h = head_start;
  while (h < head_end) {
    const uint32_t owner = h / p.h_local;
    const uint32_t lh = h % p.h_local;
    const uint32_t remain_owner = p.h_local - lh;
    const uint32_t remain_aiv = head_end - h;
    const uint32_t seg =
        (remain_owner < remain_aiv) ? remain_owner : remain_aiv;
    const uint16_t o_blks = static_cast<uint16_t>(seg * 32u);

    if (owner == p.dcp_rank) {
      copy_ubuf_to_gm(
          self_o_gm + (static_cast<uint64_t>(row) * p.h_local + lh) * kDimNope,
          reinterpret_cast<__ubuf__ bfloat16_t*>(z_ub),
          0u,
          1u,
          o_blks,
          0u,
          0u);
    } else {
      __gm__ bfloat16_t* peer_o =
          reinterpret_cast<__gm__ bfloat16_t*>(kfc_half_base(p, owner, epoch));
      copy_ubuf_to_gm(
          peer_o + static_cast<uint64_t>(p.dcp_rank) * rank_o_elems +
              (static_cast<uint64_t>(row) * p.h_local + lh) * kDimNope,
          reinterpret_cast<__ubuf__ bfloat16_t*>(z_ub),
          0u,
          1u,
          o_blks,
          0u,
          0u);
    }

    // Write LSE slice once per owner (when lh == 0 or sub-segment)
    __gm__ float* peer_lse =
        reinterpret_cast<__gm__ float*>(kfc_lse_base(p, owner, epoch));
    const uint64_t lse_off =
        static_cast<uint64_t>(p.dcp_rank) * rank_lse_elems +
        static_cast<uint64_t>(row) * p.lse_stride + lh;
    const uint16_t seg_lse_blks =
        (seg >= p.h_local) ? lse_blks : static_cast<uint16_t>(seg / 8u);
    copy_ubuf_to_gm(peer_lse + lse_off, lse_ub, 0u, 1u, seg_lse_blks, 0u, 0u);
    h += seg;
  }

  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}

// 1-2 instruction vectorized tail column masking for QK/P [AivH, 128] FP32!
// Replaces 32 * (128 - len) scalar UB stores + PIPE_V<->PIPE_S stalls.
template <uint32_t AivH>
AICORE inline void vec_mask_qk_tail(__ubuf__ float* qk_ptr,
                                    uint32_t len,
                                    float fill_val) {
  set_mask_norm();
  if (len < 64u) {
    const uint64_t mask0 = (~0ULL) << len;
    set_vector_mask(0ULL, mask0);
    vector_dup(qk_ptr, fill_val, static_cast<uint8_t>(AivH), 1u, 1u, 16u, 16u);
    set_vector_mask(0ULL, ~0ULL);
    vector_dup(
        qk_ptr + 64u, fill_val, static_cast<uint8_t>(AivH), 1u, 1u, 16u, 16u);
  } else {
    const uint64_t mask1 = (~0ULL) << (len - 64u);
    set_vector_mask(0ULL, mask1);
    vector_dup(
        qk_ptr + 64u, fill_val, static_cast<uint8_t>(AivH), 1u, 1u, 16u, 16u);
  }
  set_vector_mask(-1, -1);
  pipe_barrier(PIPE_V);
}

AICORE inline void vec_drain_epilogue_mte3(bool& ep_mte3_pending) {
  if (ep_mte3_pending) {
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID5);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
    ep_mte3_pending = false;
  }
}

// Run one M-block (AivH = 32 for M=64, or AivH = 16 for M=32) of pure FP32
// online softmax + UB-resident O_acc + async cross-row peer O & LSE push!
template <uint32_t AivH>
AICORE inline void run_vec_mblock(const MegaDcpParams& p,
                                  int64_t epoch,
                                  uint32_t sub,
                                  uint32_t row,
                                  uint32_t shard,
                                  uint32_t head_start,
                                  uint32_t begin,
                                  uint32_t count,
                                  uint32_t n_panels,
                                  bool use_bulk_q,
                                  bool wait_q_on_p0,
                                  bool finish_q_pub,
                                  uint32_t q_pub_row,
                                  uint32_t q_pub_begin,
                                  uint32_t q_pub_end,
                                  bool defer_ep_mte3,
                                  bool& ep_mte3_pending,
                                  __gm__ int32_t* compact_row_gm,
                                  __gm__ int32_t* block_table_gm,
                                  __gm__ bfloat16_t* kv_gm,
                                  __gm__ bfloat16_t* k_rope_gm,
                                  __gm__ uint8_t* grp_ws,
                                  __gm__ uint8_t* ws_base) {
  using namespace pto;
  using TileQK = Tile<TileType::Vec,
                      float,
                      AivH,
                      kPanelS,
                      BLayout::RowMajor,
                      AivH,
                      kPanelS,
                      SLayout::NoneBox,
                      512,
                      PadValue::Null>;
  using TilePBf16 = Tile<TileType::Vec,
                         bfloat16_t,
                         AivH,
                         kPanelS,
                         BLayout::RowMajor,
                         AivH,
                         kPanelS,
                         SLayout::NoneBox,
                         512,
                         PadValue::Null>;
  using TileCol = Tile<TileType::Vec,
                       float,
                       AivH,
                       1,
                       BLayout::ColMajor,
                       AivH,
                       1,
                       SLayout::NoneBox,
                       512,
                       PadValue::Null>;
  using TileRow1D = Tile<TileType::Vec,
                         float,
                         1,
                         AivH,
                         BLayout::RowMajor,
                         1,
                         AivH,
                         SLayout::NoneBox,
                         512,
                         PadValue::Null>;
  using TileBrc = Tile<TileType::Vec,
                       float,
                       AivH,
                       8,
                       BLayout::RowMajor,
                       AivH,
                       8,
                       SLayout::NoneBox,
                       512,
                       PadValue::Null>;
  using TileOFull = Tile<TileType::Vec,
                         float,
                         AivH,
                         kDimNope,
                         BLayout::RowMajor,
                         AivH,
                         kDimNope,
                         SLayout::NoneBox,
                         512,
                         PadValue::Null>;
  using TileOBf16 = Tile<TileType::Vec,
                         bfloat16_t,
                         AivH,
                         kDimNope,
                         BLayout::RowMajor,
                         AivH,
                         kDimNope,
                         SLayout::NoneBox,
                         512,
                         PadValue::Null>;
  using GlobalQKSub = GlobalTensor<float,
                                   Shape<1, 1, 1, AivH, kPanelS>,
                                   Stride<1, 1, 1, kPanelS, 1>,
                                   Layout::ND>;
  using GlobalPSub = GlobalTensor<bfloat16_t,
                                  Shape<1, 1, 1, AivH, kPanelS>,
                                  Stride<1, 1, 1, kPanelS, 1>,
                                  Layout::ND>;

  TileQK qkTile, tmpTile;
  TilePBf16 pBf16Tile;
  TileCol mOldCol, mNewCol, lOldCol, lNewCol, alphaCol, lCurCol;
  TileRow1D mOldVec, mNewVec, lOldVec, lNewVec, alphaVec, lCurVec;
  TileBrc brcTile;
  TileOFull oAccTile;
  TileOBf16 oBf16Tile;

  TASSIGN(qkTile, kUbP1Qk);
  TASSIGN(tmpTile, kUbP1SoftTmp);
  TASSIGN(pBf16Tile, kUbP1PBf16);
  TASSIGN(mOldCol, kUbP1MOld);
  TASSIGN(mNewCol, kUbP1MNew);
  TASSIGN(lOldCol, kUbP1LOld);
  TASSIGN(lNewCol, kUbP1LNew);
  TASSIGN(alphaCol, kUbP1Alpha);
  TASSIGN(lCurCol, kUbP1LCur);
  TASSIGN(mOldVec, kUbP1MOld);
  TASSIGN(mNewVec, kUbP1MNew);
  TASSIGN(lOldVec, kUbP1LOld);
  TASSIGN(lNewVec, kUbP1LNew);
  TASSIGN(alphaVec, kUbP1Alpha);
  TASSIGN(lCurVec, kUbP1LCur);
  TASSIGN(brcTile, kUbP1Brc);
  TASSIGN(oAccTile, kUbP1OAcc);
  TASSIGN(oBf16Tile, kUbP1OBf16);

  __gm__ bfloat16_t* kv_panel_gm[2] = {
      reinterpret_cast<__gm__ bfloat16_t*>(grp_ws + kGrpOffKv0),
      reinterpret_cast<__gm__ bfloat16_t*>(grp_ws + kGrpOffKv1)};
  __gm__ float* qk_gm[2] = {
      reinterpret_cast<__gm__ float*>(grp_ws + kGrpOffQk0) + sub * AivH * kPanelS,
      reinterpret_cast<__gm__ float*>(grp_ws + kGrpOffQk1) + sub * AivH * kPanelS};
  __gm__ bfloat16_t* p_gm[2] = {
      reinterpret_cast<__gm__ bfloat16_t*>(grp_ws + kGrpOffP0) +
          sub * AivH * kPanelS,
      reinterpret_cast<__gm__ bfloat16_t*>(grp_ws + kGrpOffP1) +
          sub * AivH * kPanelS};
  __gm__ float* pv_gm[2] = {
      reinterpret_cast<__gm__ float*>(grp_ws + kGrpOffPv0) +
          sub * AivH * kDimNope,
      reinterpret_cast<__gm__ float*>(grp_ws + kGrpOffPv1) +
          sub * AivH * kDimNope};

  // Cache entire row's block_table into UB once per row (up to 1024 pages =
  // 256K..2M context!) to eliminate scalar GM page-table cache misses.
  const bool bt_cached = (p.blocks_per_row <= kBtCacheMax);
  if (bt_cached) {
    __ubuf__ int32_t* bt_ub = reinterpret_cast<__ubuf__ int32_t*>(kUbP1Bt);
    const uint16_t bt_blks =
        static_cast<uint16_t>((p.blocks_per_row + 7u) / 8u);
    copy_gm_to_ubuf(
        bt_ub,
        block_table_gm + static_cast<uint64_t>(row) * p.blocks_per_row,
        0u,
        1u,
        bt_blks,
        0u,
        0u);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
  }

  // Prologue: Gather panel 0 (overlaps with inbound remote Q flight, outbound
  // next-wave Q publish in Mode A, AND previous row's async O+LSE HCCS push!).
  {
    const uint32_t len0 = (count < kPanelS) ? count : kPanelS;
    vec_gather_kv_panel(p,
                        sub,
                        row,
                        begin,
                        len0,
                        bt_cached,
                        compact_row_gm,
                        block_table_gm,
                        kv_gm,
                        k_rope_gm,
                        kv_panel_gm[0]);
    if (finish_q_pub) {
      vec_publish_q_row_finish(p, epoch, q_pub_row, q_pub_begin, q_pub_end);
    }
    if (wait_q_on_p0) {
      if (use_bulk_q) {
        vec_wait_q_all(p, epoch, sub);
      } else {
        vec_wait_q_row(p, epoch, row, sub);
      }
    }
    ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(FFTS_MODE_VAL, kFftsV0ToC_KV));
  }
  // Prefetch panel 1 immediately into slot 1 while Cube runs MM1(0)!
  if (n_panels > 1u) {
    const uint32_t rem1 = count - kPanelS;
    const uint32_t len1 = (rem1 < kPanelS) ? rem1 : kPanelS;
    vec_gather_kv_panel(p,
                        sub,
                        row,
                        begin + kPanelS,
                        len1,
                        bt_cached,
                        compact_row_gm,
                        block_table_gm,
                        kv_gm,
                        k_rope_gm,
                        kv_panel_gm[1]);
    ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(FFTS_MODE_VAL, kFftsV0ToC_KV));
  }

  const float ninf = neg_inf_f32();
  __ubuf__ float* qk_ptr = reinterpret_cast<__ubuf__ float*>(kUbP1Qk);
  __ubuf__ float* o_acc_ptr = reinterpret_cast<__ubuf__ float*>(kUbP1OAcc);
  __ubuf__ float* pv_tmp_ptr = reinterpret_cast<__ubuf__ float*>(kUbP1PvTmp);

  for (uint32_t panel = 0u; panel < n_panels; ++panel) {
    const uint32_t cur = panel & 1u;
    const uint32_t panel_off = panel * kPanelS;
    const uint32_t rem = count - panel_off;
    const uint32_t len = (rem < kPanelS) ? rem : kPanelS;

    // 1) Wait for MM1(panel) -> load QK[AivH, 128] FP32
    wait_flag_dev(kFftsCToV1_QK);
    GlobalQKSub qkg(qk_gm[cur]);
    TLOAD(qkTile, qkg);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    // 2) Pure textbook FP32 Online Softmax!
    TMULS(qkTile, qkTile, p.scale);
    pipe_barrier(PIPE_V);

    if (len < kPanelS) {
      // Exact vectorized masking of invalid tail columns [len .. 127] to -inf
      vec_mask_qk_tail<AivH>(qk_ptr, len, ninf);
    }

    // m_cur = rowmax(S)
    TROWMAX(mNewCol, qkTile, tmpTile);
    pipe_barrier(PIPE_V);

    if (panel > 0u) {
      TMAX(mNewVec, mOldVec, mNewVec);
      pipe_barrier(PIPE_V);
      TSUB(alphaVec, mOldVec, mNewVec);
      pipe_barrier(PIPE_V);
      TEXP(alphaVec, alphaVec);
      pipe_barrier(PIPE_V);
    }

    // P = exp(S - m_new)
    TROWEXPAND(brcTile, mNewCol);
    pipe_barrier(PIPE_V);
    TROWEXPANDSUB(qkTile, qkTile, brcTile);
    pipe_barrier(PIPE_V);
    TEXP(qkTile, qkTile);
    pipe_barrier(PIPE_V);

    if (len < kPanelS) {
      // Guarantee exact 0.0 on masked tail columns (1-2 vector instructions!)
      vec_mask_qk_tail<AivH>(qk_ptr, len, 0.0f);
    }

    // Drain previous row's async epilogue MTE3 (which read kUbP1OBf16 &
    // kUbP1LCur/Lse) right before first write to kUbP1LCur! By now Gather(0) +
    // Gather(1) + MM1(0) have completely hidden the remote HCCS O+LSE push!
    if (panel == 0u) {
      vec_drain_epilogue_mte3(ep_mte3_pending);
    }

    // l_cur = rowsum(P); l_new = alpha * l_old + l_cur
    TROWSUM(lCurCol, qkTile, tmpTile);
    pipe_barrier(PIPE_V);
    if (panel == 0u) {
      TADDS(lNewVec, lCurVec, 0.0f);
    } else {
      TMUL(lOldVec, alphaVec, lOldVec);
      pipe_barrier(PIPE_V);
      TADD(lNewVec, lOldVec, lCurVec);
    }
    pipe_barrier(PIPE_V);

    // Save updated m_old, l_old for next panel
    TADDS(mOldVec, mNewVec, 0.0f);
    TADDS(lOldVec, lNewVec, 0.0f);

    // Cast P -> BF16 (round-to-nearest-even) & store to p_gm[cur], signal Cube!
    TCVT(pBf16Tile, qkTile, RoundMode::CAST_RINT);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    GlobalPSub pg(p_gm[cur]);
    TSTORE(pg, pBf16Tile);
    ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(FFTS_MODE_VAL, kFftsV1ToC_P));
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);

    // 3) Launch O_acc rescale on PIPE_V IMMEDIATELY so it overlaps in parallel
    //    with Gather(panel + 2) on PIPE_MTE2/MTE3 (disjoint UB regions)!
    if (panel > 0u) {
      TROWEXPAND(brcTile, alphaCol);
      pipe_barrier(PIPE_V);
      TROWEXPANDMUL(oAccTile, oAccTile, brcTile);
      pipe_barrier(PIPE_V);
    }

    // 4) While Cube computes MM2(panel) & PIPE_V rescales O_acc, prefetch
    //    Gather(panel + 2) into slot cur!
    if (panel + 2u < n_panels) {
      wait_flag_dev(kFftsCToV0_KV);
      const uint32_t off2 = (panel + 2u) * kPanelS;
      const uint32_t rem2 = count - off2;
      const uint32_t len2 = (rem2 < kPanelS) ? rem2 : kPanelS;
      vec_gather_kv_panel(p,
                          sub,
                          row,
                          begin + off2,
                          len2,
                          bt_cached,
                          compact_row_gm,
                          block_table_gm,
                          kv_gm,
                          k_rope_gm,
                          kv_panel_gm[cur]);
      ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(FFTS_MODE_VAL, kFftsV0ToC_KV));
    }

    // 5) Wait for MM2(panel) -> load PV[AivH, 512] with 2x16KB ping-pong!
    wait_flag_dev(kFftsCToV2_PV);
    if (panel == 0u) {
      // Load directly into oAcc (zero intermediate copy!)
      copy_gm_to_ubuf(o_acc_ptr,
                      pv_gm[cur],
                      0u,
                      1u,
                      static_cast<uint16_t>(AivH * 64u),
                      0u,
                      0u);
      ffts_cross_core_sync(PIPE_MTE2, getFFTSMsg(FFTS_MODE_VAL, kFftsV2ToC_PV));
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    } else {
      // Ping-pong 2 x [8, 512] fp32 (2 x 16 KB inside kUbP1PvTmp = 32 KB)
      // so MTE2 loads slice h+1 while PIPE_V executes vadd on slice h!
      constexpr uint32_t kSliceRows = 8u;
      constexpr uint32_t kSlices = AivH / kSliceRows;
      __ubuf__ float* pv_buf[2] = {pv_tmp_ptr,
                                   pv_tmp_ptr + kSliceRows * kDimNope};
      set_mask_norm();
      set_vector_mask(-1, -1);

      // Prologue: load slice 0
      copy_gm_to_ubuf(pv_buf[0],
                      pv_gm[cur],
                      0u,
                      1u,
                      static_cast<uint16_t>(kSliceRows * 64u),
                      0u,
                      0u);
      if (kSlices == 1u) {
        ffts_cross_core_sync(PIPE_MTE2,
                             getFFTSMsg(FFTS_MODE_VAL, kFftsV2ToC_PV));
      }
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);

      for (uint32_t h = 0u; h < kSlices; ++h) {
        const uint32_t bcur = h & 1u;
        const uint32_t bnxt = bcur ^ 1u;
        if (h + 1u < kSlices) {
          if (bnxt == 0u) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
          } else {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
          }
          copy_gm_to_ubuf(pv_buf[bnxt],
                          pv_gm[cur] + (h + 1u) * kSliceRows * kDimNope,
                          0u,
                          1u,
                          static_cast<uint16_t>(kSliceRows * 64u),
                          0u,
                          0u);
          if (h + 2u == kSlices) {
            ffts_cross_core_sync(PIPE_MTE2,
                                 getFFTSMsg(FFTS_MODE_VAL, kFftsV2ToC_PV));
          }
          if (bnxt == 0u) {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
          } else {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
          }
        }
        if (bcur == 0u) {
          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        } else {
          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        }
        vadd(o_acc_ptr + h * kSliceRows * kDimNope,
             o_acc_ptr + h * kSliceRows * kDimNope,
             pv_buf[bcur],
             static_cast<uint8_t>(kSliceRows * 8u),
             1u,
             1u,
             1u,
             8u,
             8u,
             8u);
        if (bcur == 0u) {
          set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        } else {
          set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
        }
      }
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
      pipe_barrier(PIPE_V);
    }
  }

  // Drain remaining KV-free tokens so cross-row FFTS state is 0!
  const uint32_t drain_kv = (n_panels < 2u) ? n_panels : 2u;
  for (uint32_t d = 0u; d < drain_kv; ++d) {
    wait_flag_dev(kFftsCToV0_KV);
  }

  // ========================================================================
  // Epilogue: Normalize O = O_acc * (1/l), compute LSE = m + ln(l), and emit!
  // Compute exact FP32 inv_l = 1.0f / l_new on AivH <= 32 floats (1 repeat),
  // then fast TROWEXPANDMUL instead of 256 slow vdiv repeats!
  // ========================================================================
  {
    // alphaVec = 1.0f / lNewVec (exact IEEE FP32 division on AivH <= 32 elems)
    TEXPANDS(lCurVec, 1.0f);
    pipe_barrier(PIPE_V);
    TDIV(alphaVec, lCurVec, lNewVec);
    pipe_barrier(PIPE_V);
    TROWEXPAND(brcTile, alphaCol);
    pipe_barrier(PIPE_V);
    TROWEXPANDMUL(oAccTile, oAccTile, brcTile);
    pipe_barrier(PIPE_V);
  }

  if (p.splits > 1u) {
    // Store FP32 normalized partial O and (m, l) for reduceSplits!
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    const uint64_t row_idx = static_cast<uint64_t>(shard * p.rows + row);
    __gm__ float* part_o =
        reinterpret_cast<__gm__ float*>(ws_base + kWsOffPartO) +
        (row_idx * p.h_total + head_start) * kDimNope;
    __gm__ float* part_max =
        reinterpret_cast<__gm__ float*>(ws_base + kWsOffPartStat) +
        row_idx * p.h_total + head_start;
    __gm__ float* part_sum =
        reinterpret_cast<__gm__ float*>(ws_base + kWsOffPartStat) +
        static_cast<uint64_t>(p.splits) * p.rows * p.h_total +
        row_idx * p.h_total + head_start;

    copy_ubuf_to_gm(part_o,
                    o_acc_ptr,
                    0u,
                    1u,
                    static_cast<uint16_t>(AivH * 64u),
                    0u,
                    0u);
    copy_ubuf_to_gm(part_max,
                    reinterpret_cast<__ubuf__ float*>(kUbP1MNew),
                    0u,
                    1u,
                    static_cast<uint16_t>(AivH / 8u),
                    0u,
                    0u);
    copy_ubuf_to_gm(part_sum,
                    reinterpret_cast<__ubuf__ float*>(kUbP1LNew),
                    0u,
                    1u,
                    static_cast<uint16_t>(AivH / 8u),
                    0u,
                    0u);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    return;
  }

  // splits == 1: FUSED direct peer O (BF16) + LSE (FP32) push!
  // Compute LSE = m_new + ln(l_new) in UB!
  TLOG(lCurVec, lNewVec);
  pipe_barrier(PIPE_V);
  TADD(lCurVec, mNewVec, lCurVec);
  // Cast O_acc -> BF16 (round-to-nearest-even)
  TCVT(oBf16Tile, oAccTile, RoundMode::CAST_RINT);
  pipe_barrier(PIPE_V);

  __ubuf__ bfloat16_t* o_bf16_ptr =
      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbP1OBf16);
  __ubuf__ float* lse_src_ptr = reinterpret_cast<__ubuf__ float*>(kUbP1LCur);
  __ubuf__ float* lse_pad_ptr = reinterpret_cast<__ubuf__ float*>(kUbP1Lse);

  // For H_local == 4 (DCP 16), pre-pack all AivH/4 <= 8 padded 8-float LSE
  // lines ONCE before the owner loop so all 8 peer O+LSE writes stream
  // back-to-back over HCCS with ZERO MTE3->S stalls inside the loop!
  const bool need_lse_pad = (p.h_local < 8u);
  if (need_lse_pad) {
    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
    const uint32_t n_groups = AivH / p.h_local;
    for (uint32_t g = 0u; g < n_groups; ++g) {
      for (uint32_t i = 0u; i < p.h_local; ++i) {
        lse_pad_ptr[g * 8u + i] = lse_src_ptr[g * p.h_local + i];
      }
      for (uint32_t i = p.h_local; i < 8u; ++i) {
        lse_pad_ptr[g * 8u + i] = ninf;
      }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
  }

  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);

  const uint64_t rank_o_elems =
      static_cast<uint64_t>(p.rows) * p.h_local * kDimNope;
  const uint64_t rank_lse_elems =
      static_cast<uint64_t>(p.rows) * p.lse_stride;
  __gm__ bfloat16_t* self_o_gm =
      reinterpret_cast<__gm__ bfloat16_t*>(ws_base + kWsOffSelfO);

  const uint32_t head_end = head_start + AivH;
  uint32_t h = head_start;
  uint32_t pad_grp = 0u;
  while (h < head_end) {
    const uint32_t owner = h / p.h_local;
    const uint32_t lh = h % p.h_local;
    const uint32_t remain_owner = p.h_local - lh;
    const uint32_t remain_aiv = head_end - h;
    const uint32_t seg =
        (remain_owner < remain_aiv) ? remain_owner : remain_aiv;
    const uint32_t local_off = h - head_start;
    const uint16_t o_blks = static_cast<uint16_t>(seg * 32u);

    if (owner == p.dcp_rank) {
      copy_ubuf_to_gm(
          self_o_gm + (static_cast<uint64_t>(row) * p.h_local + lh) * kDimNope,
          o_bf16_ptr + local_off * kDimNope,
          0u,
          1u,
          o_blks,
          0u,
          0u);
    } else {
      __gm__ bfloat16_t* peer_o =
          reinterpret_cast<__gm__ bfloat16_t*>(kfc_half_base(p, owner, epoch));
      copy_ubuf_to_gm(
          peer_o + static_cast<uint64_t>(p.dcp_rank) * rank_o_elems +
              (static_cast<uint64_t>(row) * p.h_local + lh) * kDimNope,
          o_bf16_ptr + local_off * kDimNope,
          0u,
          1u,
          o_blks,
          0u,
          0u);
    }

    // Write LSE to owner's KFC LSE region (32B aligned, zero stall!)
    __gm__ float* peer_lse =
        reinterpret_cast<__gm__ float*>(kfc_lse_base(p, owner, epoch));
    const uint64_t lse_dst_off =
        static_cast<uint64_t>(p.dcp_rank) * rank_lse_elems +
        static_cast<uint64_t>(row) * p.lse_stride + lh;
    if (!need_lse_pad) {
      copy_ubuf_to_gm(peer_lse + lse_dst_off,
                      lse_src_ptr + local_off,
                      0u,
                      1u,
                      static_cast<uint16_t>(seg / 8u),
                      0u,
                      0u);
    } else {
      copy_ubuf_to_gm(
          peer_lse + lse_dst_off, lse_pad_ptr + pad_grp * 8u, 0u, 1u, 1u, 0u, 0u);
      ++pad_grp;
    }
    h += seg;
  }

  if (defer_ep_mte3) {
    // Multi-row path: overlap remote HCCS O+LSE writes with next row's
    // Gather(0)+Gather(1)+MM1(0), draining right before kUbP1LCur/OBf16 reuse!
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID5);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
    ep_mte3_pending = true;
  } else {
    // Final row (or T <= 24 single-row path): single low-overhead wait!
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
  }
}

AICORE inline void run_vec_phase1(const MegaDcpParams& p,
                                  int64_t epoch,
                                  __gm__ bfloat16_t* q_nope_gm,
                                  __gm__ bfloat16_t* q_rope_gm,
                                  __gm__ bfloat16_t* kv_gm,
                                  __gm__ bfloat16_t* k_rope_gm,
                                  __gm__ int32_t* block_table_gm,
                                  __gm__ uint8_t* ws_base) {
  const uint32_t blk = static_cast<uint32_t>(get_block_idx());
  const uint32_t sub = static_cast<uint32_t>(get_subblockid());
  const uint32_t g_rows = kMaxGroups / p.splits;
  const uint32_t active_groups =
      ((p.rows < g_rows) ? p.rows : g_rows) * p.splits;
  if (blk >= active_groups) {
    return;
  }

  const uint32_t shard = blk % p.splits;
  const uint32_t row_start = blk / p.splits;
  const bool use_bulk_q = (p.dcp_size >= 8u);
  const uint32_t lookahead = mode_a_lookahead_waves(p, g_rows);
  const uint32_t half_w = p.dcp_size / 2u;

  __gm__ int32_t* owned_gm =
      reinterpret_cast<__gm__ int32_t*>(ws_base + kWsOffOwned);
  __gm__ int32_t* compact_gm =
      reinterpret_cast<__gm__ int32_t*>(ws_base + kWsOffCompact);
  __gm__ uint8_t* grp_ws =
      ws_base + kWsOffGroups + static_cast<uint64_t>(blk) * kGroupWsBytes;

  bool q_waited = false;
  bool ep_mte3_pending = false;

  // Pre-zero 1KB kUbP1ZeroRow ONCE per AIV for zero-overhead tail KV padding!
  {
    __ubuf__ uint16_t* z_ub = reinterpret_cast<__ubuf__ uint16_t*>(kUbP1ZeroRow);
    set_mask_norm();
    set_vector_mask(-1, -1);
    vector_dup(z_ub, static_cast<uint16_t>(0u), 4u, 1u, 1u, 8u, 8u);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  }

  for (uint32_t row = row_start; row < p.rows; row += g_rows) {
    __gm__ int32_t* own_slot = owned_gm + row * kOwnedRowStride;
    gm_dcci_line(own_slot);
    const uint32_t owned = static_cast<uint32_t>(gm_load_i32(own_slot));
    const uint32_t begin = (owned * shard) / p.splits;
    const uint32_t end = (owned * (shard + 1u)) / p.splits;
    const uint32_t count = end - begin;

    const bool has_next_row = (row + g_rows < p.rows);
    const uint32_t q_pub_row = row + lookahead * g_rows;
    const bool do_q_pub = (!use_bulk_q && shard == 0u && q_pub_row < p.rows);
    const uint32_t q_pub_begin = (sub == 0u) ? 0u : half_w;
    const uint32_t q_pub_end = (sub == 0u) ? half_w : p.dcp_size;

    if (count == 0u) {
      vec_drain_epilogue_mte3(ep_mte3_pending);
      if (do_q_pub) {
        vec_publish_q_row_range(p,
                                epoch,
                                q_pub_row,
                                q_nope_gm,
                                q_rope_gm,
                                kUbP1OAcc,
                                q_pub_begin,
                                q_pub_end);
      }
      if (p.h_total == 64u) {
        vec_emit_empty<32>(p, epoch, row, shard, sub * 32u, ws_base);
      } else if (p.h_total == 32u) {
        vec_emit_empty<16>(p, epoch, row, shard, sub * 16u, ws_base);
      } else {
        vec_emit_empty<32>(p, epoch, row, shard, sub * 32u, ws_base);
        vec_emit_empty<32>(p, epoch, row, shard, 64u + sub * 32u, ws_base);
      }
      continue;
    }

    if (do_q_pub) {
      // When H_local == 64 (H_total == 128, W == 2), Q_local is 72 KB and
      // extends 8 KB into kUbP1OBf16 (0x10000..0x11FFF), so drain prior
      // row's async epilogue MTE3 before loading Q! Zero cost for H_local<=32.
      if (p.h_local > 32u) {
        vec_drain_epilogue_mte3(ep_mte3_pending);
      }
      vec_publish_q_row_issue(p,
                              epoch,
                              q_pub_row,
                              q_nope_gm,
                              q_rope_gm,
                              kUbP1OAcc,
                              q_pub_begin,
                              q_pub_end);
    }

    const uint32_t n_panels = (count + kPanelS - 1u) / kPanelS;
    __gm__ int32_t* compact_row =
        compact_gm + static_cast<uint64_t>(row) * kTopK;
    const bool do_wait_q = use_bulk_q ? (!q_waited) : true;
    q_waited = true;

    if (p.h_total == 64u) {
      run_vec_mblock<32>(p,
                         epoch,
                         sub,
                         row,
                         shard,
                         sub * 32u,
                         begin,
                         count,
                         n_panels,
                         use_bulk_q,
                         do_wait_q,
                         do_q_pub,
                         q_pub_row,
                         q_pub_begin,
                         q_pub_end,
                         has_next_row,
                         ep_mte3_pending,
                         compact_row,
                         block_table_gm,
                         kv_gm,
                         k_rope_gm,
                         grp_ws,
                         ws_base);
    } else if (p.h_total == 32u) {
      run_vec_mblock<16>(p,
                         epoch,
                         sub,
                         row,
                         shard,
                         sub * 16u,
                         begin,
                         count,
                         n_panels,
                         use_bulk_q,
                         do_wait_q,
                         do_q_pub,
                         q_pub_row,
                         q_pub_begin,
                         q_pub_end,
                         has_next_row,
                         ep_mte3_pending,
                         compact_row,
                         block_table_gm,
                         kv_gm,
                         k_rope_gm,
                         grp_ws,
                         ws_base);
    } else {
      run_vec_mblock<32>(p,
                         epoch,
                         sub,
                         row,
                         shard,
                         sub * 32u,
                         begin,
                         count,
                         n_panels,
                         use_bulk_q,
                         do_wait_q,
                         do_q_pub,
                         q_pub_row,
                         q_pub_begin,
                         q_pub_end,
                         true,
                         ep_mte3_pending,
                         compact_row,
                         block_table_gm,
                         kv_gm,
                         k_rope_gm,
                         grp_ws,
                         ws_base);
      run_vec_mblock<32>(p,
                         epoch,
                         sub,
                         row,
                         shard,
                         64u + sub * 32u,
                         begin,
                         count,
                         n_panels,
                         use_bulk_q,
                         false,
                         false,
                         0u,
                         0u,
                         0u,
                         has_next_row,
                         ep_mte3_pending,
                         compact_row,
                         block_table_gm,
                         kv_gm,
                         k_rope_gm,
                         grp_ws,
                         ws_base);
    }
  }

  vec_drain_epilogue_mte3(ep_mte3_pending);
}

// ============================================================================
// Phase 2a: Fused Split-KV Reduction -> Direct Peer O (BF16) + LSE (FP32) Push
// (Only executed when p.splits > 1; eliminates Phase 1 of Post!)
// ============================================================================
AICORE inline void vec_phase2_reduce_splits(const MegaDcpParams& p,
                                            int64_t epoch,
                                            uint32_t vec_id,
                                            __gm__ uint8_t* ws_base) {
  const uint32_t h_tile = (p.h_local < 8u) ? p.h_local : 8u;  // 4 or 8
  const uint32_t tiles_per_row = p.h_total / h_tile;
  const uint32_t total_tasks = p.rows * tiles_per_row;
  const uint32_t tile_elems = h_tile * kDimNope;

  __gm__ float* part_o_base =
      reinterpret_cast<__gm__ float*>(ws_base + kWsOffPartO);
  __gm__ float* part_max_base =
      reinterpret_cast<__gm__ float*>(ws_base + kWsOffPartStat);
  __gm__ float* part_sum_base =
      part_max_base + static_cast<uint64_t>(p.splits) * p.rows * p.h_total;
  __gm__ bfloat16_t* self_o_gm =
      reinterpret_cast<__gm__ bfloat16_t*>(ws_base + kWsOffSelfO);

  __ubuf__ float* ub_maxs = reinterpret_cast<__ubuf__ float*>(kUbP2Max);
  __ubuf__ float* ub_sums = reinterpret_cast<__ubuf__ float*>(kUbP2Sum);
  __ubuf__ float* ub_exp_in = reinterpret_cast<__ubuf__ float*>(kUbP2ExpIn);
  __ubuf__ float* ub_exp_out = reinterpret_cast<__ubuf__ float*>(kUbP2ExpOut);
  __ubuf__ float* ub_pivot = reinterpret_cast<__ubuf__ float*>(kUbP2Pivot);
  __ubuf__ float* ub_lse_out = reinterpret_cast<__ubuf__ float*>(kUbP2LseOut);
  __ubuf__ float* ub_acc = reinterpret_cast<__ubuf__ float*>(kUbP2Acc);
  __ubuf__ float* ub_tmp = reinterpret_cast<__ubuf__ float*>(kUbP2Tmp);
  __ubuf__ bfloat16_t* ub_out = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbP2Out0);

  const uint64_t rank_o_elems =
      static_cast<uint64_t>(p.rows) * p.h_local * kDimNope;
  const uint64_t rank_lse_elems =
      static_cast<uint64_t>(p.rows) * p.lse_stride;
  const float ninf = neg_inf_f32();

  set_mask_norm();
  set_vector_mask(-1, -1);

  for (uint32_t task = vec_id; task < total_tasks; task += kNumAiv) {
    const uint32_t row = task / tiles_per_row;
    const uint32_t tile_in_row = task % tiles_per_row;
    const uint32_t head = tile_in_row * h_tile;
    const uint32_t owner = head / p.h_local;
    const uint32_t lh = head % p.h_local;

    // Load (max, sum) for all splits into UB via coherent MTE2 DMA
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    for (uint32_t s = 0u; s < p.splits; ++s) {
      const uint64_t row_stat_base =
          static_cast<uint64_t>(s * p.rows + row) * p.h_total;
      if (h_tile == 8u) {
        copy_gm_to_ubuf(ub_maxs + s * 8u, part_max_base + row_stat_base + head,
                        0u, 1u, 1u, 0u, 0u);
        copy_gm_to_ubuf(ub_sums + s * 8u, part_sum_base + row_stat_base + head,
                        0u, 1u, 1u, 0u, 0u);
      } else {
        // h_tile == 4 (DCP 16): load aligned 8-float chunk via MTE2 DMA
        const uint32_t aligned_head = head & ~7u;
        copy_gm_to_ubuf(ub_maxs + s * 8u,
                        part_max_base + row_stat_base + aligned_head, 0u, 1u,
                        1u, 0u, 0u);
        copy_gm_to_ubuf(ub_sums + s * 8u,
                        part_sum_base + row_stat_base + aligned_head, 0u, 1u,
                        1u, 0u, 0u);
      }
    }
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    if (h_tile == 4u) {
      const uint32_t sub4 = head & 7u;  // 0 or 4
      for (uint32_t s = 0u; s < p.splits; ++s) {
        if (sub4 != 0u) {
          for (uint32_t i = 0u; i < 4u; ++i) {
            ub_maxs[s * 8u + i] = ub_maxs[s * 8u + sub4 + i];
            ub_sums[s * 8u + i] = ub_sums[s * 8u + sub4 + i];
          }
        }
        for (uint32_t i = 4u; i < 8u; ++i) {
          ub_maxs[s * 8u + i] = ninf;
          ub_sums[s * 8u + i] = 0.0f;
        }
      }
    }

    float w_norm[kMaxSplits][8];
    float denom[8];
    for (uint32_t i = 0u; i < h_tile; ++i) {
      float mx = -3.402823466e38f;
      bool any = false;
      for (uint32_t s = 0u; s < p.splits; ++s) {
        const float sm = ub_sums[s * 8u + i];
        const float mv = ub_maxs[s * 8u + i];
        if (sm > 0.0f && is_finite_f32(mv) && (!any || mv > mx)) {
          mx = mv;
          any = true;
        }
      }
      ub_pivot[i] = any ? mx : ninf;
      for (uint32_t s = 0u; s < p.splits; ++s) {
        const float sm = ub_sums[s * 8u + i];
        const float mv = ub_maxs[s * 8u + i];
        ub_exp_in[s * 8u + i] =
            (any && sm > 0.0f && is_finite_f32(mv)) ? (mv - mx) : -120.0f;
      }
    }
    for (uint32_t i = h_tile; i < 8u; ++i) {
      ub_pivot[i] = ninf;
      for (uint32_t s = 0u; s < p.splits; ++s) {
        ub_exp_in[s * 8u + i] = -120.0f;
      }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    // Vectorized exp on p.splits * 8 <= 64 floats (1 repeat!)
    vexp(ub_exp_out, ub_exp_in, 1u, 1u, 1u, 8u, 8u);
    pipe_barrier(PIPE_V);
    vmul(ub_exp_out, ub_exp_out, ub_sums, 1u, 1u, 1u, 1u, 8u, 8u, 8u);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    for (uint32_t i = 0u; i < h_tile; ++i) {
      float dsum = 0.0f;
      for (uint32_t s = 0u; s < p.splits; ++s) {
        const float sm = ub_sums[s * 8u + i];
        dsum += (sm > 0.0f) ? ub_exp_out[s * 8u + i] : 0.0f;
      }
      denom[i] = dsum;
      const float inv_d = (dsum > 0.0f) ? (1.0f / dsum) : 0.0f;
      for (uint32_t s = 0u; s < p.splits; ++s) {
        const float sm = ub_sums[s * 8u + i];
        w_norm[s][i] = (sm > 0.0f && dsum > 0.0f)
                           ? (ub_exp_out[s * 8u + i] * inv_d)
                           : 0.0f;
      }
      ub_lse_out[i] = (dsum > 0.0f) ? dsum : 0.0f;
    }
    for (uint32_t i = h_tile; i < 8u; ++i) {
      ub_lse_out[i] = 0.0f;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    // LSE = pivot + ln(denom), or -inf when denom == 0
    vln(ub_lse_out, ub_lse_out, 1u, 1u, 1u, 8u, 8u);
    pipe_barrier(PIPE_V);
    vadd(ub_lse_out, ub_pivot, ub_lse_out, 1u, 1u, 1u, 1u, 8u, 8u, 8u);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    for (uint32_t i = 0u; i < 8u; ++i) {
      if (i >= h_tile || denom[i] <= 0.0f) {
        ub_lse_out[i] = ninf;
      }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);

    // Push LSE directly to owner peer's KFC LSE region!
    __gm__ float* peer_lse =
        reinterpret_cast<__gm__ float*>(kfc_lse_base(p, owner, epoch));
    const uint64_t lse_dst_off =
        static_cast<uint64_t>(p.dcp_rank) * rank_lse_elems +
        static_cast<uint64_t>(row) * p.lse_stride + lh;
    copy_ubuf_to_gm(peer_lse + lse_dst_off, ub_lse_out, 0u, 1u, 1u, 0u, 0u);

    // Weighted combine of FP32 partials
    vector_dup(ub_acc, 0.0f, static_cast<uint8_t>(tile_elems / 64u), 1u, 1u, 8u,
               8u);
    pipe_barrier(PIPE_V);

    for (uint32_t s = 0u; s < p.splits; ++s) {
      bool any_w = false;
      for (uint32_t i = 0u; i < h_tile; ++i) {
        if (w_norm[s][i] > 0.0f) {
          any_w = true;
          break;
        }
      }
      if (!any_w) {
        continue;
      }
      const uint64_t o_off =
          (static_cast<uint64_t>(s * p.rows + row) * p.h_total + head) *
          kDimNope;
      copy_gm_to_ubuf(ub_tmp,
                      part_o_base + o_off,
                      0u,
                      1u,
                      static_cast<uint16_t>(tile_elems / 8u),
                      0u,
                      0u);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      for (uint32_t i = 0u; i < h_tile; ++i) {
        if (w_norm[s][i] > 0.0f) {
          vaxpy(ub_acc + i * kDimNope,
                ub_tmp + i * kDimNope,
                w_norm[s][i],
                8u,
                1u,
                1u,
                8u,
                8u);
        }
      }
      pipe_barrier(PIPE_V);
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }

    // Cast combined FP32 -> BF16 & push directly to owner peer's KFC O!
    vconv_f322bf16a(ub_out,
                    ub_acc,
                    static_cast<uint8_t>(tile_elems / 64u),
                    1u,
                    1u,
                    4u,
                    8u);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    const uint16_t o_blks = static_cast<uint16_t>(h_tile * 32u);
    if (owner == p.dcp_rank) {
      copy_ubuf_to_gm(
          self_o_gm + (static_cast<uint64_t>(row) * p.h_local + lh) * kDimNope,
          ub_out,
          0u,
          1u,
          o_blks,
          0u,
          0u);
    } else {
      __gm__ bfloat16_t* peer_o =
          reinterpret_cast<__gm__ bfloat16_t*>(kfc_half_base(p, owner, epoch));
      copy_ubuf_to_gm(
          peer_o + static_cast<uint64_t>(p.dcp_rank) * rank_o_elems +
              (static_cast<uint64_t>(row) * p.h_local + lh) * kDimNope,
          ub_out,
          0u,
          1u,
          o_blks,
          0u,
          0u);
    }
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  }
}

// ============================================================================
// Phase 2b: Cross-Rank Barrier over KFC Tail Counters
// ============================================================================
AICORE inline void vec_cross_rank_sync(const MegaDcpParams& p,
                                       int64_t epoch,
                                       uint32_t vec_id) {
  // Phase 1: Post outbound signal to all peers (round-robin shifted by rank)
  for (uint32_t raw = vec_id; raw < p.dcp_size; raw += kNumAiv) {
    const uint32_t peer = (raw + p.dcp_rank) & (p.dcp_size - 1u);
    __gm__ int64_t* sig = reinterpret_cast<__gm__ int64_t*>(
        p.peer_win[peer] + p.usable_bytes +
        static_cast<uint64_t>(p.dcp_rank) * 64ULL);
    gm_store_i64(sig, epoch);
    gm_dcci_line(sig);
  }
  // Phase 2: Wait for inbound signals from all peers
  for (uint32_t raw = vec_id; raw < p.dcp_size; raw += kNumAiv) {
    const uint32_t peer = (raw + p.dcp_rank) & (p.dcp_size - 1u);
    __gm__ int64_t* sig = reinterpret_cast<__gm__ int64_t*>(
        p.peer_win[p.dcp_rank] + p.usable_bytes +
        static_cast<uint64_t>(peer) * 64ULL);
    do {
      gm_dcci_line(sig);
    } while (gm_load_i64(sig) < epoch);
  }
  if (vec_id == 0u) {
    __gm__ int64_t* sync_base = reinterpret_cast<__gm__ int64_t*>(
        p.peer_win[p.dcp_rank] + p.usable_bytes +
        static_cast<uint64_t>(p.dcp_size) * 64ULL);
    gm_store_i64(sync_base, epoch);
    gm_dcci_line(sync_base);
  }
  sync_all_aiv();
}

AICORE inline void vec_load_peer_slice(__ubuf__ bfloat16_t* dst_ub,
                                       uint32_t r,
                                       uint32_t dcp_rank,
                                       uint64_t rank_o_elems,
                                       uint64_t elem_off,
                                       uint16_t blks_bf16,
                                       __gm__ bfloat16_t* self_o,
                                       __gm__ bfloat16_t* shmem_o) {
  if (r == dcp_rank) {
    copy_gm_to_ubuf(dst_ub, self_o + elem_off, 0u, 1u, blks_bf16, 0u, 0u);
  } else {
    copy_gm_to_ubuf(dst_ub,
                    shmem_o + static_cast<uint64_t>(r) * rank_o_elems + elem_off,
                    0u,
                    1u,
                    blks_bf16,
                    0u,
                    0u);
  }
}

AICORE inline void vec_load_peer_batch(__ubuf__ bfloat16_t* dst_ub_base,
                                       uint32_t b_idx,
                                       uint32_t peer_batch,
                                       uint32_t dcp_size,
                                       uint32_t dcp_rank,
                                       uint64_t rank_o_elems,
                                       uint64_t tok_head_off,
                                       uint32_t tile_elems,
                                       uint16_t tile_blks_bf16,
                                       __gm__ bfloat16_t* self_o,
                                       __gm__ bfloat16_t* shmem_o) {
  const uint32_t r0 = b_idx * peer_batch;
  const uint32_t r1 =
      (r0 + peer_batch < dcp_size) ? (r0 + peer_batch) : dcp_size;
  for (uint32_t r = r0; r < r1; ++r) {
    vec_load_peer_slice(dst_ub_base + (r - r0) * tile_elems,
                        r,
                        dcp_rank,
                        rank_o_elems,
                        tok_head_off,
                        tile_blks_bf16,
                        self_o,
                        shmem_o);
  }
}

// ============================================================================
// Phase 2c: Generalized Hardware-Limit Vectorized LSE Combine (DCP 2/4/8/16)
// ============================================================================
// Adaptive task partitioning keeps ALL 48 AIVs saturated across every (W, T):
//   - Small T where T * H_local < 48 (e.g., DCP 16 T=4 -> 16 rows, DCP 8 T=4
//     -> 32 rows): splits D = 512 into D_chunks in {2, 4} (256 or 128 cols) so
//     all 48 AIVs run in parallel!
//   - Larger T: multi-head tiles R_tile = min(H_local, 8) (4h for DCP 16,
//     8h for DCP 2/4/8) with double-buffered MTE2 -> FP32 V -> MTE3 streaming!
AICORE inline void vec_phase2_lse_combine(const MegaDcpParams& p,
                                          int64_t epoch,
                                          uint32_t vec_id,
                                          __gm__ uint8_t* ws_base,
                                          __gm__ bfloat16_t* merged_gm) {
  __gm__ bfloat16_t* shmem_o = reinterpret_cast<__gm__ bfloat16_t*>(
      kfc_half_base(p, p.dcp_rank, epoch));
  __gm__ float* shmem_lse =
      reinterpret_cast<__gm__ float*>(kfc_lse_base(p, p.dcp_rank, epoch));
  __gm__ bfloat16_t* self_o =
      reinterpret_cast<__gm__ bfloat16_t*>(ws_base + kWsOffSelfO);

  const uint64_t rank_o_elems =
      static_cast<uint64_t>(p.rows) * p.h_local * kDimNope;
  const uint64_t rank_lse_elems =
      static_cast<uint64_t>(p.rows) * p.lse_stride;

  __ubuf__ bfloat16_t* ub_in[2] = {
      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbP2In0),
      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbP2In1)};
  __ubuf__ float* ub_acc = reinterpret_cast<__ubuf__ float*>(kUbP2Acc);
  __ubuf__ float* ub_tmp = reinterpret_cast<__ubuf__ float*>(kUbP2Tmp);
  __ubuf__ bfloat16_t* ub_out[2] = {
      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbP2Out0),
      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbP2Out1)};
  __ubuf__ float* ub_lse = reinterpret_cast<__ubuf__ float*>(kUbP2Lse);
  __ubuf__ float* ub_exp_in = reinterpret_cast<__ubuf__ float*>(kUbP2ExpIn);
  __ubuf__ float* ub_exp_out = reinterpret_cast<__ubuf__ float*>(kUbP2ExpOut);

  set_mask_norm();
  set_vector_mask(-1, -1);

  const uint32_t total_rows = p.rows * p.h_local;

  // Path A: Small total_rows (< 48) -> split D = 512 across AIVs for max
  // parallelism (critical for DCP 16 T=4..8 and DCP 8 T=4!).
  if (total_rows < kNumAiv) {
    const uint32_t d_chunks = (total_rows <= 16u) ? 4u : 2u;  // 128 or 256 cols
    const uint32_t d_len = kDimNope / d_chunks;
    const uint32_t total_tasks = total_rows * d_chunks;
    const uint16_t d_blks_bf16 = static_cast<uint16_t>((d_len * 2u) / 32u);
    const uint8_t d_rpts_f32 = static_cast<uint8_t>(d_len / 64u);

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    uint32_t out_pp = 0u;

    for (uint32_t task = vec_id; task < total_tasks; task += kNumAiv) {
      const uint32_t row_idx = task / d_chunks;
      const uint32_t d_idx = task % d_chunks;
      const uint32_t t = row_idx / p.h_local;
      const uint32_t lh = row_idx % p.h_local;
      const uint32_t d_off = d_idx * d_len;

      // Batch-load all W peers' LSE for token t (each peer is lse_stride floats)
      set_flag(PIPE_S, PIPE_MTE2, EVENT_ID3);
      wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID3);
      const uint16_t lse_blks = static_cast<uint16_t>(p.lse_stride / 8u);
      for (uint32_t r = 0u; r < p.dcp_size; ++r) {
        copy_gm_to_ubuf(
            ub_lse + r * p.lse_stride,
            shmem_lse + r * rank_lse_elems +
                static_cast<uint64_t>(t) * p.lse_stride,
            0u,
            1u,
            lse_blks,
            0u,
            0u);
      }
      set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
      wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

      float lse_max = -3.402823466e38f;
      bool any_valid = false;
      bool valids[kMaxDcpSize];
      float lses[kMaxDcpSize];
      for (uint32_t r = 0u; r < p.dcp_size; ++r) {
        const float v = ub_lse[r * p.lse_stride + lh];
        lses[r] = v;
        const bool ok = is_finite_f32(v);
        valids[r] = ok;
        if (ok && (!any_valid || v > lse_max)) {
          lse_max = v;
          any_valid = true;
        }
      }

      uint32_t valid_ranks[kMaxDcpSize];
      float valid_scales[kMaxDcpSize];
      uint32_t n_valid = 0u;
      if (any_valid) {
        for (uint32_t r = 0u; r < 64u; ++r) {
          ub_exp_in[r] =
              (r < p.dcp_size && valids[r]) ? (lses[r] - lse_max) : -120.0f;
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
        vexp(ub_exp_out, ub_exp_in, 1u, 1u, 1u, 8u, 8u);
        set_flag(PIPE_V, PIPE_S, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID3);

        float w_sum = 0.0f;
        for (uint32_t r = 0u; r < p.dcp_size; ++r) {
          if (valids[r]) {
            w_sum += ub_exp_out[r];
          }
        }
        if (w_sum > 0.0f) {
          const float inv_sum = 1.0f / w_sum;
          for (uint32_t r = 0u; r < p.dcp_size; ++r) {
            if (valids[r]) {
              const float sc = ub_exp_out[r] * inv_sum;
              if (sc > 0.0f) {
                valid_ranks[n_valid] = r;
                valid_scales[n_valid] = sc;
                ++n_valid;
              }
            }
          }
        }
      }

      if (n_valid > 0u) {
        // Software-pipelined double-buffered peer loads
        const uint64_t elem_off =
            static_cast<uint64_t>(row_idx) * kDimNope + d_off;
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        vec_load_peer_slice(ub_in[0],
                            valid_ranks[0],
                            p.dcp_rank,
                            rank_o_elems,
                            elem_off,
                            d_blks_bf16,
                            self_o,
                            shmem_o);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        for (uint32_t i = 0u; i < n_valid; ++i) {
          const uint32_t cur = i & 1u;
          const uint32_t nxt = cur ^ 1u;
          if (i + 1u < n_valid) {
            if (nxt == 0u) {
              wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            } else {
              wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            }
            vec_load_peer_slice(ub_in[nxt],
                                valid_ranks[i + 1u],
                                p.dcp_rank,
                                rank_o_elems,
                                elem_off,
                                d_blks_bf16,
                                self_o,
                                shmem_o);
            if (nxt == 0u) {
              set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            } else {
              set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            }
          }
          if (cur == 0u) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
          } else {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
          }
          vconv_bf162f32(ub_tmp, ub_in[cur], d_rpts_f32, 1u, 1u, 8u, 4u);
          if (cur == 0u) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
          } else {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
          }
          pipe_barrier(PIPE_V);
          if (i == 0u) {
            vmuls(ub_acc, ub_tmp, valid_scales[0], d_rpts_f32, 1u, 1u, 8u, 8u);
          } else {
            vaxpy(ub_acc, ub_tmp, valid_scales[i], d_rpts_f32, 1u, 1u, 8u, 8u);
          }
          pipe_barrier(PIPE_V);
        }
      } else {
        vector_dup(ub_acc, 0.0f, d_rpts_f32, 1u, 1u, 8u, 8u);
        pipe_barrier(PIPE_V);
      }

      if (out_pp == 0u) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
      } else {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
      }
      vconv_f322bf16a(ub_out[out_pp], ub_acc, d_rpts_f32, 1u, 1u, 4u, 8u);
      if (out_pp == 0u) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
      } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
      }
      copy_ubuf_to_gm(
          merged_gm + static_cast<uint64_t>(row_idx) * kDimNope + d_off,
          ub_out[out_pp],
          0u,
          1u,
          d_blks_bf16,
          0u,
          0u);
      if (out_pp == 0u) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
      } else {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
      }
      out_pp ^= 1u;
    }

    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    return;
  }

  // Path B: Generalized Multi-Head Tiled Combine for ALL DCP in {2, 4, 8, 16}!
  // r_tile = 16 for DCP 2 (H_local>=16, W=2, halves tile count & doubles burst
  // size!), 8 for DCP 4/8 (H_local>=8), and 4 for DCP 16 (H_local=4).
  const uint32_t r_tile =
      (p.dcp_size == 2u && p.h_local >= 16u && total_rows >= kNumAiv * 16u)
          ? 16u
          : ((p.h_local < 8u) ? p.h_local : 8u);
  const uint32_t r_tile_stride = (r_tile < 8u) ? 8u : r_tile;
  const uint32_t tiles_per_tok = p.h_local / r_tile;
  const uint32_t total_tiles = p.rows * tiles_per_tok;
  const uint32_t tile_elems = r_tile * kDimNope;
  const uint16_t tile_blks_bf16 = static_cast<uint16_t>(r_tile * 32u);
  const uint8_t tile_rpts_f32 = static_cast<uint8_t>(r_tile * 8u);
  const uint32_t max_peers_per_buf = 32u / r_tile;  // 2 for 16, 4 for 8, 8 for 4
  const uint32_t peer_batch =
      (p.dcp_size < max_peers_per_buf) ? p.dcp_size : max_peers_per_buf;

  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);

  uint32_t pp = 0u;
  uint32_t out_pp = 0u;

  for (uint32_t tile = vec_id; tile < total_tiles; tile += kNumAiv) {
    const uint32_t t = tile / tiles_per_tok;
    const uint32_t lh = (tile % tiles_per_tok) * r_tile;

    // 1) Batch-load all W peers' LSE AND overlap peer O batch 0 DMA behind LSE
    //    weight calculation (hides MTE2 latency completely!).
    const uint64_t tok_head_off =
        (static_cast<uint64_t>(t) * p.h_local + lh) * kDimNope;
    const uint32_t n_batches = (p.dcp_size + peer_batch - 1u) / peer_batch;

    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID3);
    const uint16_t lse_blks =
        static_cast<uint16_t>((r_tile < 8u) ? 1u : (r_tile / 8u));
    for (uint32_t r = 0u; r < p.dcp_size; ++r) {
      copy_gm_to_ubuf(
          ub_lse + r * r_tile_stride,
          shmem_lse + static_cast<uint64_t>(r) * rank_lse_elems +
              static_cast<uint64_t>(t) * p.lse_stride + lh,
          0u,
          1u,
          lse_blks,
          0u,
          0u);
    }
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

    // Issue batch 0 of peer O IMMEDIATELY on MTE2 while PIPE_S/PIPE_V compute
    // softmax weights!
    if (pp == 0u) {
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    } else {
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    }
    vec_load_peer_batch(ub_in[pp],
                        0u,
                        peer_batch,
                        p.dcp_size,
                        p.dcp_rank,
                        rank_o_elems,
                        tok_head_off,
                        tile_elems,
                        tile_blks_bf16,
                        self_o,
                        shmem_o);
    if (pp == 0u) {
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    } else {
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    // Now wait for LSE DMA (already done!) and compute normalized weights
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

    float weights[kMaxDcpSize][16];
    for (uint32_t h = 0u; h < r_tile; ++h) {
      float mx = -3.402823466e38f;
      bool any = false;
      for (uint32_t r = 0u; r < p.dcp_size; ++r) {
        const float v = ub_lse[r * r_tile_stride + h];
        if (is_finite_f32(v) && (!any || v > mx)) {
          mx = v;
          any = true;
        }
      }
      for (uint32_t r = 0u; r < p.dcp_size; ++r) {
        const float v = ub_lse[r * r_tile_stride + h];
        ub_exp_in[r * r_tile_stride + h] =
            (any && is_finite_f32(v)) ? (v - mx) : -120.0f;
      }
    }
    for (uint32_t h = r_tile; h < r_tile_stride; ++h) {
      for (uint32_t r = 0u; r < p.dcp_size; ++r) {
        ub_exp_in[r * r_tile_stride + h] = -120.0f;
      }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);

    // W * r_tile_stride floats <= 128 floats (1 or 2 repeats)
    const uint8_t exp_rpts =
        static_cast<uint8_t>((p.dcp_size * r_tile_stride + 63u) / 64u);
    vexp(ub_exp_out, ub_exp_in, exp_rpts, 1u, 1u, 8u, 8u);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);

    for (uint32_t h = 0u; h < r_tile; ++h) {
      float wsum = 0.0f;
      for (uint32_t r = 0u; r < p.dcp_size; ++r) {
        if (is_finite_f32(ub_lse[r * r_tile_stride + h])) {
          wsum += ub_exp_out[r * r_tile_stride + h];
        }
      }
      const float inv = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
      for (uint32_t r = 0u; r < p.dcp_size; ++r) {
        weights[r][h] = (is_finite_f32(ub_lse[r * r_tile_stride + h]) && wsum > 0.0f)
                            ? (ub_exp_out[r * r_tile_stride + h] * inv)
                            : 0.0f;
      }
    }

    // 3) Stream remaining peer batches with ping-pong MTE2 <-> V!
    for (uint32_t b = 0u; b < n_batches; ++b) {
      const uint32_t cur = pp;
      const uint32_t nxt = cur ^ 1u;
      if (b + 1u < n_batches) {
        if (nxt == 0u) {
          wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        } else {
          wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        }
        vec_load_peer_batch(ub_in[nxt],
                            b + 1u,
                            peer_batch,
                            p.dcp_size,
                            p.dcp_rank,
                            rank_o_elems,
                            tok_head_off,
                            tile_elems,
                            tile_blks_bf16,
                            self_o,
                            shmem_o);
        if (nxt == 0u) {
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        } else {
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
      }
      if (cur == 0u) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      } else {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
      }

      const uint32_t r0 = b * peer_batch;
      const uint32_t r1 =
          (r0 + peer_batch < p.dcp_size) ? (r0 + peer_batch) : p.dcp_size;
      for (uint32_t r = r0; r < r1; ++r) {
        vconv_bf162f32(ub_tmp,
                       ub_in[cur] + (r - r0) * tile_elems,
                       tile_rpts_f32,
                       1u,
                       1u,
                       8u,
                       4u);
        pipe_barrier(PIPE_V);
        for (uint32_t h = 0u; h < r_tile; ++h) {
          float w = weights[r][h];
          if (r == 0u) {
            if (w > 0.0f) {
              vmuls(ub_acc + h * kDimNope, ub_tmp + h * kDimNope, w, 8u, 1u, 1u,
                    8u, 8u);
            } else {
              vector_dup(ub_acc + h * kDimNope, 0.0f, 8u, 1u, 1u, 8u, 8u);
            }
          } else if (w > 0.0f) {
            vaxpy(ub_acc + h * kDimNope, ub_tmp + h * kDimNope, w, 8u, 1u, 1u,
                  8u, 8u);
          }
        }
        pipe_barrier(PIPE_V);
      }

      if (cur == 0u) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      } else {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
      }
      pp = nxt;
    }

    // 4) Cast FP32 -> BF16 & store to merged[t, lh..lh+r_tile-1, 512]
    if (out_pp == 0u) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    } else {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    }
    vconv_f322bf16a(ub_out[out_pp], ub_acc, tile_rpts_f32, 1u, 1u, 4u, 8u);
    if (out_pp == 0u) {
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    } else {
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    }
    copy_ubuf_to_gm(merged_gm + tok_head_off,
                    ub_out[out_pp],
                    0u,
                    1u,
                    tile_blks_bf16,
                    0u,
                    0u);
    if (out_pp == 0u) {
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    } else {
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    }
    out_pp ^= 1u;
  }

  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
}

#endif  // __DAV_C220_VEC__


#ifdef __CCE_AICORE__
// ============================================================================
// Unified Device Pipeline Entrypoint (Phase 0 -> Phase 1 -> Phase 2)
// ============================================================================
AICORE inline void run_mega_sfa_dcp_device(
    __gm__ bfloat16_t* q_nope_gm,
    __gm__ bfloat16_t* q_rope_gm,
    __gm__ int32_t* topk_gm,
    __gm__ bfloat16_t* kv_gm,
    __gm__ bfloat16_t* k_rope_gm,
    __gm__ int32_t* block_table_gm,
    __gm__ int32_t* seq_kv_gm,
    __gm__ bfloat16_t* merged_gm,
    __gm__ uint8_t* ws_base,
    const MegaDcpParams& params) {
  const int64_t epoch = kfc_read_next_epoch(params);

  // Phase 0: Dual-Mode Q Delivery + Vectorized CompactOwned (AIV only)
  //   - Mode A (W in {2, 4}): Wave-pipelined Q (1-wave lookahead for DCP=2,
  //     2-wave lookahead for DCP=4) so Q AllGather overlaps 100% with Phase 1.
  //   - Mode B (W in {8, 16}): Bulk 36KB-burst Phase 0 Q AllGather + single
  //     q_all_ready flag per peer (eliminates 8/16-rank wave lockstep).
#if defined(__DAV_C220_VEC__)
  const uint32_t vec_id =
      static_cast<uint32_t>(get_block_idx() * 2 + get_subblockid());
  if (params.dcp_size >= 8u) {
    vec_phase0_bulk_q_publish(
        params, epoch, vec_id, kNumAiv, q_nope_gm, q_rope_gm);
    sync_all_aiv();
    if (vec_id < params.dcp_size && vec_id != params.dcp_rank) {
      __gm__ int64_t* flg = kfc_q_all_flag(params, vec_id, params.dcp_rank);
      gm_store_i64(flg, epoch);
      gm_dcci_line(flg);
    }
    vec_phase0_compact_owned(params, vec_id, topk_gm, seq_kv_gm, ws_base);
  } else {
    vec_phase0_early_q_publish(params, epoch, vec_id, q_nope_gm, q_rope_gm);
    vec_phase0_compact_owned(params, vec_id, topk_gm, seq_kv_gm, ws_base);
  }
#endif
  sync_all_mix();

  // Phase 1: L1-Resident KV-Reusing FlashAttention + Async Direct O/LSE Push
#if defined(__DAV_C220_CUBE__)
  run_cube_phase1(params, epoch, ws_base);
#elif defined(__DAV_C220_VEC__)
  run_vec_phase1(params,
                 epoch,
                 q_nope_gm,
                 q_rope_gm,
                 kv_gm,
                 k_rope_gm,
                 block_table_gm,
                 ws_base);
  sync_all_aiv();

  // Phase 2: Optional Split-KV Reduction -> Cross-Rank Sync -> LSE Combine
  if (params.splits > 1u) {
    vec_phase2_reduce_splits(params, epoch, vec_id, ws_base);
    sync_all_aiv();
  }
  vec_cross_rank_sync(params, epoch, vec_id);
  vec_phase2_lse_combine(params, epoch, vec_id, ws_base, merged_gm);
  pipe_barrier(PIPE_ALL);
#endif
}
#endif  // __CCE_AICORE__

}  // namespace mega_sfa_dcp_pto
