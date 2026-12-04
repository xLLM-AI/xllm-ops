/**
 * LaserAttention arch35 (Ascend950) kernel shared constants. Shared by host
 * and device; no device-only types. Modeled on cross_attention's arch35
 * scheme (CV direct path + FA2 online softmax), simplified for laser to a
 * fixed 128-row q tile and a shallow serial beat pipeline (single K/V L1
 * slots prefetched one beat ahead, depth-2 handshake rings).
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
// One task is always a full 128-row q tile (host tiling enforces
// qSeqlen % 128 == 0), split across the two AIV subs on 64 rows.
constexpr uint32_t LA_R = 128;
constexpr uint32_t LA_SUB_ROWS = 64;    // rows handled by one AIV sub
constexpr uint32_t LA_R_BLOCKS = LA_R / LA_BLOCK_CUBE;
constexpr uint32_t LA_KV_BLOCKS = LA_KV_TILE / LA_BLOCK_CUBE;

// ---- Ring depths ----
constexpr uint32_t LA_K_L1_SLOTS = 1;   // single K panel slot, prefetched 1 beat ahead
constexpr uint32_t LA_V_L1_SLOTS = 1;
constexpr uint32_t LA_S_RING = 2;       // S UB slots (QK leads softmax by 1 beat)
constexpr uint32_t LA_P_RING = 2;       // P L1 slots (softmax leads PV)
constexpr uint32_t LA_P_UB_SLOTS = 2;   // P UB slots (MTE3 overlaps next softmax)
constexpr uint32_t LA_PV_RING = 2;      // PV UB slots
constexpr uint32_t LA_DM_SLOTS = 1;     // dm written/read on the V pipe only: in-order

// ---- Cross-core flag ids (mode 4 intra block, ids split per sub) ----
constexpr uint16_t LA_FLAG_SUB_STRIDE = 16; // sub0 uses 0..15, sub1 uses 16..31
constexpr uint16_t LA_FLAG_S_READY = 0;     // AIC -> AIV(sub): S beat Fixpiped into UB
constexpr uint16_t LA_FLAG_P_READY = 1;     // AIV(sub) -> AIC: P written into L1 slot
constexpr uint16_t LA_FLAG_PV_READY = 2;    // AIC -> AIV(sub): PV beat Fixpiped into UB
constexpr uint16_t LA_FLAG_PV_FREE = 3;     // AIV(sub) -> AIC: PV merged into O_run
constexpr uint16_t LA_FLAG_S_FREE = 4;      // AIV(sub) -> AIC: S UB slot drained
constexpr uint16_t LA_FLAG_P_FREE = 5;      // AIC -> AIV(sub): P L1 slot copied to L0A

// ---- Static L1 addresses (bytes) ----
// Q 32 KB + K 32 + P 2x32 + V 32 = 128 KB of the 512 KB L1.
constexpr uint32_t LA_L1_ADDR_Q = 0;
constexpr uint32_t LA_L1_ADDR_K = 32 * 1024;
constexpr uint32_t LA_L1_ADDR_P = 64 * 1024;    // 2 slots x 32 KB
constexpr uint32_t LA_L1_ADDR_V = 128 * 1024;
constexpr uint32_t LA_PANEL_BYTES = LA_R * LA_HEAD_DIM * 2;   // 32 KB
constexpr uint32_t LA_P_SLOT_BYTES = LA_PANEL_BYTES;
constexpr uint32_t LA_L1_END = 160 * 1024;

// ---- Static L0 addresses ----
// L0A 64 KB: Q panel 32 KB + P panel 32 KB (single P slot, one credit pair).
constexpr uint32_t LA_A2_ADDR_Q = 0;
constexpr uint32_t LA_A2_ADDR_P = 32 * 1024;
// L0B 64 KB: one 32 KB slot for the QK B panel (K), one for the PV B panel (V).
constexpr uint32_t LA_B2_QK = 0;
constexpr uint32_t LA_B2_PV = 32 * 1024;
constexpr uint32_t LA_B2_SLOT_BYTES = 32 * 1024;
// L0C: S 64 KB @0, PV 64 KB @64 KB (of 256 KB).
constexpr uint32_t LA_CO1_S = 0;
constexpr uint32_t LA_CO1_PV = 64 * 1024;
constexpr uint32_t LA_CO1_BYTES = LA_R * LA_HEAD_DIM * sizeof(float);  // 64 KB

constexpr uint32_t LA_A_ELEMS = LA_R * LA_HEAD_DIM;  // 16384
constexpr uint32_t LA_B_ELEMS = LA_KV_TILE * LA_HEAD_DIM;

// ---- AIV-side UB layout (byte offsets; both subs share offsets) ----
constexpr uint32_t LA_S_SLOT_BYTES = LA_SUB_ROWS * LA_HEAD_DIM * sizeof(float); // 32 KB
constexpr uint32_t LA_UB_S = 0;                       // S ring: 2 x 32 KB
constexpr uint32_t LA_UB_P = LA_UB_S + LA_S_RING * LA_S_SLOT_BYTES;  // P: 2 x 16 KB
constexpr uint32_t LA_P_UB_SLOT_BYTES = LA_SUB_ROWS * LA_HEAD_DIM * 2; // 16 KB
constexpr uint32_t LA_UB_O = LA_UB_P + LA_P_UB_SLOTS * LA_P_UB_SLOT_BYTES; // O_run: 32 KB
constexpr uint32_t LA_O_BYTES = LA_SUB_ROWS * LA_HEAD_DIM * sizeof(float);
constexpr uint32_t LA_UB_PV = LA_UB_O + LA_O_BYTES;   // PV ring: 2 x 32 KB
constexpr uint32_t LA_PV_SLOT_BYTES = LA_SUB_ROWS * LA_HEAD_DIM * sizeof(float);
constexpr uint32_t LA_UB_DM = LA_UB_PV + LA_PV_RING * LA_PV_SLOT_BYTES; // dm: 16 KB
constexpr uint32_t LA_DM_ROW_FLOATS = 64;             // broadcast row layout (col 0 valid)
constexpr uint32_t LA_DM_BYTES = LA_SUB_ROWS * LA_DM_ROW_FLOATS * sizeof(float); // 16 KB
constexpr uint32_t LA_UB_ROWM = LA_UB_DM + LA_DM_SLOTS * LA_DM_BYTES;  // gm: 16 KB
constexpr uint32_t LA_UB_LSUM = LA_UB_ROWM + LA_DM_BYTES;              // lsum: 16 KB
constexpr uint32_t LA_UB_MASK = LA_UB_LSUM + LA_DM_BYTES;              // P clamp mask: 1 KB
constexpr uint32_t LA_UB_MASKB = LA_UB_MASK + 1024;                    // max-pass mask: 1 KB
constexpr uint32_t LA_UB_TOTAL = LA_UB_MASKB + 1024;  // 242 KB < 248 KB (npu_arch_3510)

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
