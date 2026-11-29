/**
 * CrossAttention kernel shared constants and helpers (constants shared by host /
 * device; no device-only types).
 */
#ifndef CROSS_ATTENTION_COMMON_H
#define CROSS_ATTENTION_COMMON_H

#include <cstdint>
#include "cross_attention_tiling.h"

// ---- Geometry constants ----
constexpr uint32_t CA_HEAD_DIM = 128;
constexpr uint32_t CA_KV_TILE = 128;
constexpr uint32_t CA_C0 = 16;          // 32B / sizeof(bf16|fp16)
constexpr uint32_t CA_BLOCK_CUBE = 16;  // fractal row count of one cube block
// Max q rows per task (one task = one K/V panel reuse). Must be a multiple of
// CA_BLOCK_CUBE: the cube side does Mmad / Fixpipe in 16-row fractal blocks and
// the K/V panel is loaded once and reused by all blocks.
// R=128 was tried: fixed overhead amortizes better, but for q=64 b=8 the task
// count drops 128->64 and the 28-core makespan becomes 3 x 128-row tasks instead
// of 5 x 64-row tasks; the load imbalance costs ~4%, so 64 stays.
constexpr uint32_t CA_MAX_R = 64;
constexpr uint32_t CA_R_BLOCKS = CA_MAX_R / CA_BLOCK_CUBE;

// ---- M2: CV direct path (no GM staging) + online softmax ----
// S is computed in the AIC L0C and Fixpiped straight into each of the two AIV
// sub UBs; the AIV softmax result P goes UB -> L1 (cube A1 window) directly;
// each beat's PV result leaves L0C per beat into the UB PV ring, and the AIV
// side maintains O_run = O_run * dm + PV (dm = exp(gm_old - gm_new), gm is the
// per-row running max). O is no longer accumulated across beats in L0C because
// the L0C accumulator cannot scale per row by dm -- the inherent cost of the
// online numerical scheme.
// Hence each AIV sub handles half of the R rows, split on 16-row alignment
// (Fixpipe mSize must be in fractal rows; P in L1 is also written in 16-row NZ
// blocks).
constexpr uint32_t CA_UB_ROWS = CA_MAX_R / 2; // 32: max rows handled by one sub

// ---- Ring depths (only cross-core handshake rings kept) ----
// S ring = QK issue-ahead depth of AIC over AIV; P ring = softmax lead of AIV
// over AIC PV.
constexpr uint32_t CA_S_RING = 4;
// QK issue-ahead depth on the AIC side. Measured optimum equals the S ring
// depth: deepening to 8 beats steals CUBE issue slots from PV (kv=700
// 29.5 -> 32.3 µs).
constexpr uint32_t CA_QK_LEAD = CA_S_RING;
// P ring of 4 beats = one S-ring block: while AIC issue-aheads QK, AIV can run
// softmax over a whole block back-to-back; by the time PV starts all P are
// ready, so PV never waits on P_READY.
constexpr uint32_t CA_P_RING = 4;

// ---- L1 K/V panel ring slots ----
// Only 160 KB of the 512 KB L1 was used and K/V had a single slot each, so MTE2
// had to wait for the previous beat's MTE1 read before loading the next panel,
// serializing GM latency into the QK/PV chain. K/V now get multiple slots with
// copies issued ahead:
//   K: 4 slots = one S-ring block, prefetched as a whole; by the time QK runs,
//      MTE2 has already fetched the remaining beats' K panels.
//   V: 2 slots, consumed one beat at a time by PV, rolling prefetch 2 beats ahead.
// Event ids are limited to 8 per type: K 4 slots + V 2 slots + Q 1 + P return 1
// fill the budget exactly (see the id table in the kernel).
// V shrank from 3 to 2 slots to free id 3 on MTE1_MTE2 / MTE2_MTE1 for the P
// GM->L1 return path; 2 beats (~2.8 µs) still cover one L1 panel of GM latency.
constexpr uint32_t CA_K_L1_SLOTS = 4;
constexpr uint32_t CA_V_L1_SLOTS = 2;

// ---- Online softmax: PV ring ----
// Each beat's PV leaves L0C per beat into the AIV UB ring slot; the AIV folds
// O_run = O_run * dm + PV one beat behind (dm per row in the CA_UB_DM ring slot,
// paired with the same-numbered PV slot).
// Ring depth 2: this beat's fixpipe overlaps the AIV's current-beat softmax; the
// tail consumption at task end is in CrossAttentionAiv::RunTask OUpdateBeat
// epilogue.
constexpr uint32_t CA_PV_RING = 2;
constexpr uint32_t CA_PV_SLOT_BYTES = CA_UB_ROWS * CA_HEAD_DIM * sizeof(float); // 16 KB per sub
constexpr uint32_t CA_DM_SLOTS = 2;
constexpr uint32_t CA_DM_SLOT_BYTES = CA_UB_ROWS * 64 * sizeof(float); // 8 KB: 64 floats per row, laid out like CA_UB_ROWM

// ---- Numeric constants ----
constexpr float CA_MINV = -3.4e38f;
constexpr float CA_BIGV = 3.0e38f;
// Upper clamp span for P. Under the online scheme gm is the per-row running max,
// so after subtraction the exp argument of valid columns is always <= 0 and this
// clamp is only a guard (scalar/mask abnormal paths), no longer a truncator.
// Invalid columns are forced to CA_MINV.
// Window still taken from the 16-bit representable range:
//   fp16: [2^-24, 65504] => window [-16.6, +11.09], take 10 (exp=22026);
//   bf16: window about [-92, +88], keep 60 (exp=1.1e26).
// Affects only P clamping, not any address or ring layout.
constexpr float CA_SOFT_CLAMP_FP16 = 10.0f;
constexpr float CA_SOFT_CLAMP_BF16 = 60.0f;

// ---- Cross-core flag ids ----
// AIC and the paired AIVs handshake over mode 4 (intra block, AIC-AIV event
// registers), ids split per sub: each id has exactly one producer and one
// consumer. Note the mode only selects the signaling channel; ordering is
// guaranteed by the flag's own count semantics plus explicit reverse
// dependencies on each pipe (see comments in the kernel).
constexpr uint16_t CA_FLAG_SUB_STRIDE = 16; // same as official matmul: sub0 uses 0..15, sub1 uses 16..31
constexpr uint16_t CA_FLAG_S_READY = 0;     // AIC -> AIV(sub): S ring slot written into that sub's UB
constexpr uint16_t CA_FLAG_P_READY = 1;     // AIV(sub) -> AIC: P written into the L1 A1 ring slot
constexpr uint16_t CA_FLAG_PV_READY = 2;    // AIC -> AIV(sub): this beat's PV Fixpiped into that sub's UB ring slot
constexpr uint16_t CA_FLAG_PV_FREE = 3;     // AIV(sub) -> AIC: this beat's PV merged into O_run, slot reusable
// AIV has read the S ring slot into UB; AIC may overwrite it (credit return for
// the QK issue-ahead window)
constexpr uint16_t CA_FLAG_S_FREE = 4;      // AIV(sub) -> AIC
// AIC has copied the P L1 ring slot into L0A; AIV may overwrite it
constexpr uint16_t CA_FLAG_P_FREE = 5;      // AIC -> AIV(sub)

// ---- Static L1 addresses (bytes, LocalTensor bufferOffset semantics) ----
// QK and PV use separate L1/L0 buffer sets: the two chains only serialize
// within a beat, never across beats; otherwise PV(i) and QK(i+CA_S_RING) would
// contend for the same L1/L0 and the issue-ahead gain would be eaten.
constexpr uint32_t CA_A1_ADDR_Q = 0;              // Q  [R x 128] 16 KB
constexpr uint32_t CA_K_SLOT_BYTES = CA_KV_TILE * CA_HEAD_DIM * 2; // 32 KB
constexpr uint32_t CA_B1_ADDR_Q = 32 * 1024;      // K  CA_K_L1_SLOTS x 32 KB slots (32 ~ 160 KB)
constexpr uint32_t CA_A1_ADDR_P = 160 * 1024;     // P  CA_P_RING slots, each the full R rows of a task (160 ~ 224 KB)
constexpr uint32_t CA_P_SLOT_BYTES = CA_MAX_R * CA_HEAD_DIM * 2; // 16 KB (T; each sub writes its own rows)
constexpr uint32_t CA_V_SLOT_BYTES = CA_KV_TILE * CA_HEAD_DIM * 2; // 32 KB
constexpr uint32_t CA_B1_ADDR_P = 256 * 1024;     // V  CA_V_L1_SLOTS x 32 KB slots (256 ~ 352 KB)
// L1 usage: Q 16 + K 128 + P 64 + V 64 (static map ends at 320 KB, of 512 KB).
// L0 double buffering: L0B is only 64 KB, so the QK K panel and PV V panel
// share one pair of 32 KB slots, alternating by global beat parity (AIC-side
// slot counter), letting the next beat's L1->L0 copy overlap the current Mmad.
// L0A 64 KB: Q panel 16 KB loaded once per task; P panel 2 x 16 KB slots.
constexpr uint32_t CA_A2_ADDR_Q = 0;              // Q  [R x 128] 16 KB (loaded once per task)
constexpr uint32_t CA_A2_ADDR_P = 32 * 1024;      // P  2 x 16 KB slots
constexpr uint32_t CA_A2_P_SLOT_BYTES = CA_MAX_R * CA_HEAD_DIM * 2; // 16 KB
constexpr uint32_t CA_B2_SLOT_BYTES = 32 * 1024;  // [128 x 128] T = 32 KB, 2 slots
constexpr uint32_t CA_CO1_ADDR_Q = 0;             // L0C: S [R x 128] fp32 = 32 KB, parity double buffer
constexpr uint32_t CA_CO1_S_SLOT_BYTES = CA_MAX_R * CA_HEAD_DIM * sizeof(float); // 32 KB
constexpr uint32_t CA_CO1_ADDR_P = 64 * 1024;     // L0C: PV [R x 128] fp32 = 32 KB, parity double buffer
                                                  // (online: this beat's Mmad only waits for the previous
                                                  // beat's fixpipe readout; no cross-beat accumulation)
constexpr uint32_t CA_CO1_P_SLOT_BYTES = CA_CO1_S_SLOT_BYTES; // 32 KB
// L0C usage: S 2 x 32 + PV 2 x 32 = 128 KB.

// A1 / L0A window elements: 64 rows x 128 deep
constexpr uint32_t CA_A_ELEMS = CA_MAX_R * CA_HEAD_DIM;
// B1 / L0B window elements: 128 x 128
constexpr uint32_t CA_B_ELEMS = CA_KV_TILE * CA_HEAD_DIM;

// ---- AIV-side UB layout (byte offsets; both subs use the same offsets, their
// physical UB regions are independent) ----
// Explicit byte offsets throughout, no TPipe / InitBuffer: the Fixpipe UB
// destination address and the regbase __local_mem__ pointers are computed
// directly from offsets, sharing constants with the AIC side.
constexpr uint32_t CA_S_SLOT_BYTES = CA_UB_ROWS * CA_HEAD_DIM * sizeof(float); // 16 KB
constexpr uint32_t CA_UB_S = 0;                                        // S ring: CA_S_RING x 16 KB
constexpr uint32_t CA_UB_P = CA_UB_S + CA_S_RING * CA_S_SLOT_BYTES;    // P: 2 x 8 KB (T) double slot
// P UB double slot: P is the AIV's last vector write of a beat, immediately
// followed by an MTE3 move to GM. With one slot the next beat's vector work
// must wait for that MTE3 readout, serializing V and MTE3; with two slots the
// next beat's vector work overlaps the previous MTE3, turning the per-beat
// chain from V+MTE3 into max(V, MTE3).
constexpr uint32_t CA_P_UB_SLOTS = 2;
constexpr uint32_t CA_UB_P_SLOT_BYTES = CA_UB_ROWS * CA_HEAD_DIM * 2;
constexpr uint32_t CA_UB_P_BYTES = CA_P_UB_SLOTS * CA_UB_P_SLOT_BYTES;
constexpr uint32_t CA_UB_O = CA_UB_P + CA_UB_P_BYTES;                  // O_run: online accumulator: 16 KB (fp32)
constexpr uint32_t CA_UB_O_BYTES = CA_UB_ROWS * CA_HEAD_DIM * sizeof(float);
// The old CA_UB_LACC (element-wise l accumulation per beat) is removed: under
// the online scheme l is maintained per row (lsum = lsum * dm + rowsum) and
// stored in CA_UB_LSUM; no ReduceRows at task end.
constexpr uint32_t CA_UB_OUT = CA_UB_O + CA_UB_O_BYTES;                // output staging: 8 KB (T; region still 16 KB wide)
constexpr uint32_t CA_UB_MASK = CA_UB_OUT + CA_UB_P_BYTES;             // clamp mask row: 2 x 512 B
constexpr uint32_t CA_UB_SCAL = CA_UB_MASK + 1024;                     // scalar area: 1024 B
constexpr uint32_t CA_UB_LSUM = CA_UB_SCAL + 1024;                     // row sums: CA_UB_ROWS x 64 float
constexpr uint32_t CA_UB_ML = CA_UB_LSUM + CA_UB_ROWS * 64 * sizeof(float); // merge: m/l area (2*R per sub)
// The merge accumulator is used only in the kSeg>1 epilogue, sized to this
// sub's CA_UB_ROWS rows
constexpr uint32_t CA_UB_MRG = CA_UB_ML + 2048;
constexpr uint32_t CA_UB_MRG_BYTES = CA_UB_ROWS * CA_HEAD_DIM * sizeof(float);
// Per-row running max gm for online softmax, folded once per beat. Stored as 64
// floats per row so it can be read back with DIST_BRC_B32 broadcast, same row
// layout as CA_UB_LSUM. New sections append at the tail; existing addresses
// stay fixed.
constexpr uint32_t CA_UB_ROWM = CA_UB_MRG + CA_UB_MRG_BYTES;
constexpr uint32_t CA_UB_ROWM_BYTES = CA_UB_ROWS * 64 * sizeof(float);
constexpr uint32_t CA_UB_ROWM_ELEMS = CA_UB_ROWS * 64; // 64 floats per row (column 0 valid, broadcast read)
// Online-softmax sections (appended at the tail):
//   MASKB: max-pass mask row (CA_BIGV on valid columns, CA_MINV on invalid),
//          built alongside the clamp mask
//   PV ring: Fixpipe landing area for the per-beat AIC L0C->UB write,
//          CA_PV_RING x 16 KB slots
//   DM ring: per-row dm=exp(gm_old-gm_new), CA_DM_SLOTS x 8 KB slots (row
//          layout as CA_UB_ROWM), paired with the same-numbered PV slot
constexpr uint32_t CA_UB_MASKB = CA_UB_ROWM + CA_UB_ROWM_BYTES;
constexpr uint32_t CA_UB_PV = CA_UB_MASKB + 1024;
constexpr uint32_t CA_UB_DM = CA_UB_PV + CA_PV_RING * CA_PV_SLOT_BYTES;
constexpr uint32_t CA_UB_TOTAL = CA_UB_DM + CA_DM_SLOTS * CA_DM_SLOT_BYTES; // about 213 KB < 256 KB

__aicore__ inline uint32_t CaCeilDiv(uint32_t a, uint32_t b)
{
    return (a + b - 1u) / b;
}

__aicore__ inline uint32_t CaAlignUp(uint32_t v, uint32_t a)
{
    return CaCeilDiv(v, a) * a;
}

// ---- Sub row split (the AIC Fixpipe mSize and the AIV UB row range must
// match exactly) ----
__aicore__ inline uint32_t CaSubHalf(uint32_t rows)
{
    return CaAlignUp((rows + 1u) >> 1, CA_BLOCK_CUBE);
}

__aicore__ inline uint32_t CaSubBegin(uint32_t rows, uint32_t sub)
{
    if (sub == 0u) {
        return 0u;
    }
    const uint32_t half = CaSubHalf(rows);
    return half < rows ? half : rows;
}

__aicore__ inline uint32_t CaSubRows(uint32_t rows, uint32_t sub)
{
    const uint32_t begin = CaSubBegin(rows, sub);
    if (begin >= rows) {
        return 0u;
    }
    const uint32_t half = CaSubHalf(rows);
    const uint32_t remain = rows - begin;
    return remain < half ? remain : half;
}

#endif // CROSS_ATTENTION_COMMON_H
