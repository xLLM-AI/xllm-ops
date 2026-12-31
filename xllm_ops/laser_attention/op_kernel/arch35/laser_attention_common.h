/**
 * LaserAttention arch35 (Ascend950) kernel shared constants. Shared by host
 * and device; no device-only types. Modeled on cross_attention's arch35
 * scheme (CV direct path + FA2 online softmax), simplified for laser to a
 * fixed 128-row q tile.
 *
 * Synchronous AIC/AIV beat scheduling: LA_QK_LEAD = 0 and LA_S_RING = 1.
 * Mode-4 cross-core flags are event registers (not counting semaphores): any
 * QK issue-ahead makes the AIC set S_READY / PV_READY for a later beat before
 * the AIV has consumed the current one, so repeated sets to the same flag id
 * collapse into one event and the AIV reads stale PV / S UB slots. The rings
 * P(L1)=4 / K=3 / V=2 / P(UB)=2 / PV=2 / dm=2 remain for MTE overlap; L0B
 * uses one shared 2 x 32 KB parity slot pair, L0C is fully used (S and PV
 * each 2 x 64 KB parity slots), and dm/gm/lsum rows use one 32 B unit per row.
 */
#ifndef LASER_ATTENTION_ARCH35_COMMON_H
#define LASER_ATTENTION_ARCH35_COMMON_H

#include <cstdint>
#include "laser_attention_tiling.h"

namespace ops {
namespace laser_attention {
namespace arch35 {

// ---- Geometry constants ----
constexpr uint32_t LA_HEAD_DIM = 128;
constexpr uint32_t LA_KV_TILE = 128;
constexpr uint32_t LA_C0 = 16;          // 32B / sizeof(bf16|fp16)
constexpr uint32_t LA_BLOCK_CUBE = 16;  // fractal row count of one cube block
// One task is always a full 128-row q tile (host tiling enforces qSeqlen >= 128
// for uniform BNSD and qSeqlen % 256 == 0 for mixed; tail rows are truncated as
// on A3), split across the two AIV subs on 64 rows.
constexpr uint32_t LA_R = 128;
constexpr uint32_t LA_SUB_ROWS = 64;    // rows handled by one AIV sub
constexpr uint32_t LA_R_BLOCKS = LA_R / LA_BLOCK_CUBE;
constexpr uint32_t LA_KV_BLOCKS = LA_KV_TILE / LA_BLOCK_CUBE;

// ---- Ring depths ----
constexpr uint32_t LA_K_L1_SLOTS = 3;   // K panels prefetched 3 beats ahead
constexpr uint32_t LA_V_L1_SLOTS = 2;   // V panels prefetched 2 beats ahead
constexpr uint32_t LA_QK_LEAD = 0;      // no QK issue-ahead: mode-4 flags are event registers
constexpr uint32_t LA_S_RING = 1;       // S UB slot follows QK lead (1)
constexpr uint32_t LA_P_RING = 4;       // P L1 slots (softmax leads PV)
constexpr uint32_t LA_P_UB_SLOTS = 2;   // P UB slots (MTE3 overlaps next softmax)
constexpr uint32_t LA_PV_RING = 2;      // PV UB slots
constexpr uint32_t LA_S_PARITY = 2;     // L0C S slots (2 x 64 KB, beat parity)
constexpr uint32_t LA_PV_PARITY = 2;    // L0C PV slots (2 x 64 KB, pSeq parity)
constexpr uint32_t LA_B2_PARITY = 2;    // L0B QK/PV shared slots (2 x 32 KB)
constexpr uint32_t LA_DM_SLOTS = 2;     // dm(pseq) is read by OUpdateBeat(pseq-1) after SoftmaxRows(pseq)

// ---- Cross-core flag ids (mode 4 intra block, ids split per sub) ----
// Both sides reference each sub through the same two literal expressions
// (base and base + LA_FLAG_SUB_STRIDE) so every flag has one Set site and
// one Wait site per sub.
constexpr uint16_t LA_FLAG_SUB_STRIDE = 16; // sub0 uses 0..15, sub1 uses 16..31
constexpr uint16_t LA_FLAG_S_READY = 0;     // AIC -> AIV(sub): S beat Fixpiped into UB
constexpr uint16_t LA_FLAG_P_READY = 1;     // AIV(sub) -> AIC: P written into L1 slot
constexpr uint16_t LA_FLAG_PV_READY = 2;    // AIC -> AIV(sub): PV beat Fixpiped into UB
constexpr uint16_t LA_FLAG_PV_FREE = 3;     // AIV(sub) -> AIC: PV merged into O_run
constexpr uint16_t LA_FLAG_S_FREE = 4;      // AIV(sub) -> AIC: S UB slot drained
constexpr uint16_t LA_FLAG_P_FREE = 5;      // AIC -> AIV(sub): P L1 slot copied to L0A

// ---- Static L1 addresses (bytes) ----
// Q 32 KB + K 3x32 + P 4x32 + V 2x32 = 320 KB of the 512 KB L1.
constexpr uint32_t LA_L1_ADDR_Q = 0;
constexpr uint32_t LA_L1_ADDR_K = 32 * 1024;      // 3 slots x 32 KB
constexpr uint32_t LA_L1_ADDR_P = 128 * 1024;     // 4 slots x 32 KB
constexpr uint32_t LA_L1_ADDR_V = 256 * 1024;     // 2 slots x 32 KB
constexpr uint32_t LA_PANEL_BYTES = LA_R * LA_HEAD_DIM * 2;   // 32 KB
constexpr uint32_t LA_P_SLOT_BYTES = LA_PANEL_BYTES;
constexpr uint32_t LA_L1_END = 320 * 1024;

// ---- Static L0 addresses ----
// L0A 64 KB: Q panel 32 KB + P panel 32 KB (single P slot, one credit pair).
constexpr uint32_t LA_A2_ADDR_Q = 0;
constexpr uint32_t LA_A2_ADDR_P = 32 * 1024;
// L0B 64 KB: two 32 KB parity slots shared by the QK (K) and PV (V) B panels;
// the slot of beat b is b & 1, addressed as base + slot * LA_B2_SLOT_BYTES.
constexpr uint32_t LA_B2_QK = 0;                  // slot 0 base
constexpr uint32_t LA_B2_PV = 32 * 1024;          // slot 1 base
constexpr uint32_t LA_B2_SLOT_BYTES = 32 * 1024;
// L0C 256 KB fully used: S parity slots @0/64 KB, PV parity slots @128/192 KB.
constexpr uint32_t LA_CO1_S = 0;                  // S slot parity base
constexpr uint32_t LA_CO1_PV = 128 * 1024;        // PV slot parity base
constexpr uint32_t LA_CO1_BYTES = LA_R * LA_HEAD_DIM * sizeof(float);  // 64 KB

constexpr uint32_t LA_A_ELEMS = LA_R * LA_HEAD_DIM;  // 16384
constexpr uint32_t LA_B_ELEMS = LA_KV_TILE * LA_HEAD_DIM;

// ---- AIV-side UB layout (byte offsets; both subs share offsets) ----
// 32K S + 32K P + 32K O + 64K PV + 2x2K dm + 2K gm + 2K lsum + 2x1K mask = 170 KB.
constexpr uint32_t LA_S_SLOT_BYTES = LA_SUB_ROWS * LA_HEAD_DIM * sizeof(float); // 32 KB
constexpr uint32_t LA_UB_S = 0;                       // S ring: 1 x 32 KB
constexpr uint32_t LA_UB_P = LA_UB_S + LA_S_RING * LA_S_SLOT_BYTES;  // P: 2 x 16 KB
constexpr uint32_t LA_P_UB_SLOT_BYTES = LA_SUB_ROWS * LA_HEAD_DIM * 2; // 16 KB
constexpr uint32_t LA_UB_O = LA_UB_P + LA_P_UB_SLOTS * LA_P_UB_SLOT_BYTES; // O_run: 32 KB
constexpr uint32_t LA_O_BYTES = LA_SUB_ROWS * LA_HEAD_DIM * sizeof(float);
constexpr uint32_t LA_UB_PV = LA_UB_O + LA_O_BYTES;   // PV ring: 2 x 32 KB
constexpr uint32_t LA_PV_SLOT_BYTES = LA_SUB_ROWS * LA_HEAD_DIM * sizeof(float);
constexpr uint32_t LA_UB_DM = LA_UB_PV + LA_PV_RING * LA_PV_SLOT_BYTES; // dm: 2 KB
constexpr uint32_t LA_DM_ROW_FLOATS = 8;              // one 32B BRC unit per row (col 0 valid)
constexpr uint32_t LA_DM_BYTES = LA_SUB_ROWS * LA_DM_ROW_FLOATS * sizeof(float); // 2 KB
constexpr uint32_t LA_UB_ROWM = LA_UB_DM + LA_DM_SLOTS * LA_DM_BYTES;  // gm: 2 KB
constexpr uint32_t LA_UB_LSUM = LA_UB_ROWM + LA_DM_BYTES;              // lsum: 2 KB
constexpr uint32_t LA_UB_MASK = LA_UB_LSUM + LA_DM_BYTES;              // P clamp mask: 1 KB
constexpr uint32_t LA_UB_MASKB = LA_UB_MASK + 1024;                    // max-pass mask: 1 KB
constexpr uint32_t LA_UB_TOTAL = LA_UB_MASKB + 1024;  // 170 KB < 248 KB (npu_arch_3510)

// ---- Numeric constants ----
constexpr float LA_MINV = -3.4e38f;
constexpr float LA_BIGV = 3.0e38f;
// Upper clamp span for P: valid columns are already shifted by the running max
// (exp argument <= 0); this only guards abnormal paths. fp16 exp window
// [-16.6, +11.09] -> 10; bf16 -> 60.
constexpr float LA_SOFT_CLAMP_FP16 = 10.0f;
constexpr float LA_SOFT_CLAMP_BF16 = 60.0f;

__aicore__ inline uint32_t LaCeilDiv(uint32_t a, uint32_t b)
{
    return (a + b - 1u) / b;
}

}  // namespace arch35
}  // namespace laser_attention
}  // namespace ops

#endif  // LASER_ATTENTION_ARCH35_COMMON_H
