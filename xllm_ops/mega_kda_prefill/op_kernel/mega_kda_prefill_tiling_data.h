/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once
#include <cstdint>
#ifdef __CCE_AICORE__
#define KDA_HOST_DEVICE __aicore__
#else
#define KDA_HOST_DEVICE
#endif

namespace kda_prefill {
constexpr int64_t kHeadDim = 128;
constexpr int64_t kChunkSize = 128;
constexpr int64_t kA5ChunkSize = 64;
constexpr int64_t kAscend910bSmallChunkSize = 64;
constexpr int64_t kStreamWindowTokens = 8192;

KDA_HOST_DEVICE inline int64_t a5_stream_window_tokens(int64_t heads) {
  // Target 32,768 token-heads (~100 MiB window tensors) while staying a
  // multiple of kA5ChunkSize (64) and within [512, kStreamWindowTokens].
  // Note: for H > 64 (up to H=128), the 512-token floor yields up to 65,536
  // token-heads (~200.25 MiB window tensors, excluding state and per-core WS).
  constexpr int64_t kTargetTokHeads = 32768;
  int64_t w = (heads > 0) ? (kTargetTokHeads / heads) : kStreamWindowTokens;
  w = (w / kA5ChunkSize) * kA5ChunkSize;
  if (w < 512) w = 512;
  if (w > kStreamWindowTokens) w = kStreamWindowTokens;
  return w;
}

KDA_HOST_DEVICE inline int64_t a2a3_stream_window_tokens(int64_t heads) {
  // Keep per-window A2/A3 workspace <= ~128 MiB (inside 910B3 192 MiB L2)
  // while keeping H <= 8 at full kStreamWindowTokens (8192).
  constexpr int64_t kTargetTokHeads = 65536;
  int64_t w = (heads > 0) ? (kTargetTokHeads / heads) : kStreamWindowTokens;
  w = (w / kAscend910bSmallChunkSize) * kAscend910bSmallChunkSize;
  if (w < 512) w = 512;
  if (w > kStreamWindowTokens) w = kStreamWindowTokens;
  return w;
}
constexpr int64_t kQkvParts = 3;
constexpr int64_t kConvTaps = 4;
constexpr int64_t kConvHistory = kConvTaps - 1;
constexpr uint64_t kBf16Bytes = sizeof(uint16_t);
constexpr uint64_t kFloatBytes = sizeof(float);
constexpr uint64_t kWorkspaceAlignment = 512;
constexpr uint64_t kStateElements = kHeadDim * kHeadDim;
constexpr uint64_t kChunkMatrixElements = kChunkSize * kChunkSize;
constexpr uint64_t kChunkKeyElements = kChunkSize * kHeadDim;
constexpr uint64_t kChunkValueElements = kChunkSize * kHeadDim;
// ChunkH: WS_WS[C,V], WS_K[C,K], WS_V[C,V], WS_S/WS_KV[K,V].
constexpr uint64_t kChunkHWorkspaceElements =
    2 * kChunkValueElements + kChunkKeyElements + 2 * kStateElements;
// Shared A5 C=64 per-core scratch holds max(KktInv=2*57344=114688, WY=32768, ChunkH=49152) FP32 elements/core.
constexpr uint64_t kA5StageWsElementsPerCore = 7ULL * kStateElements;
// Shared A2/A3 C=64 per-core scratch holds max(KKT=2*88KiB=176KiB, WY=64KiB, ChunkHO=160KiB).
constexpr uint64_t kA2A3OptStageWsPerCoreBytes = 176ULL * 1024ULL;
constexpr uint64_t kChunkOWorkspaceElements =
    2 * kChunkKeyElements + 3 * kChunkValueElements + kStateElements +
    kChunkMatrixElements;
constexpr uint64_t kMaskMatrices = 2;
enum class Input : uint32_t {
  QKV,
  GATE,
  BETA,
  A_LOG,
  GATE_BIAS,
  CONV_WEIGHT,
  CONV_BIAS,
  CONV_STATE_IN,
  SSM_STATE_IN,
  CU_SEQLENS,
  CONV_READ_INDICES,
  CONV_WRITE_INDICES,
  SSM_READ_INDICES,
  SSM_WRITE_INDICES,
  INPUT_COUNT
};
enum class Attr : uint32_t { CONV_OUTPUT_SLOTS, SSM_OUTPUT_SLOTS, FFTS_ADDR };
struct TilingData {
  int64_t batch;
  int64_t tokens;
  int64_t heads;
  int64_t conv_input_slots;
  int64_t conv_output_slots;
  int64_t ssm_input_slots;
  int64_t ssm_output_slots;
  uint64_t blocks;
  uint64_t ffts_addr;
};
static_assert(sizeof(TilingData) == 72, "MegaKdaPrefill tiling ABI changed");

// Shared host/device layout. Every buffer starts on a DMA-safe boundary.
class Workspace final {
 public:
  uint64_t q;
  uint64_t k;
  uint64_t beta;
  uint64_t g;
  uint64_t value;
  uint64_t lower;
  uint64_t inverse;
  uint64_t aqk;
  uint64_t u;
  uint64_t w;
  uint64_t corrected;
  uint64_t output;
  uint64_t snapshots;
  uint64_t initial;
  uint64_t final;
  uint64_t wy_a;
  uint64_t wy_k;
  uint64_t h_ws;
  uint64_t o_ws;
  uint64_t k_rest;
  uint64_t q_eff;
  uint64_t masks;
  uint64_t eye;
  uint64_t bytes;
  KDA_HOST_DEVICE static inline uint64_t align(uint64_t n) {
    return (n + kWorkspaceAlignment - 1) / kWorkspaceAlignment *
           kWorkspaceAlignment;
  }
  KDA_HOST_DEVICE explicit inline Workspace(const TilingData& t,
                                           int64_t chunk_size = kAscend910bSmallChunkSize,
                                           bool is_a5 = false)
      : bytes(0) {
    if (!is_a5) {
      // Compact BF16 + stage-aliased + L2-fit dynamic streaming window for A2/A3.
      const int64_t a2a3_win = a2a3_stream_window_tokens(t.heads);
      const int64_t win_tokens =
          (t.batch == 1 && t.tokens > a2a3_win) ? a2a3_win : t.tokens;
      const uint64_t n =
          static_cast<uint64_t>(win_tokens) * static_cast<uint64_t>(t.heads);
      const uint64_t chunks = static_cast<uint64_t>(
          (win_tokens + chunk_size - 1) / chunk_size + t.batch - 1);
      const uint64_t ch = chunks * static_cast<uint64_t>(t.heads);
      const uint64_t state = static_cast<uint64_t>(t.batch) *
                             static_cast<uint64_t>(t.heads) * kStateElements *
                             kFloatBytes;
      const uint64_t chunk_mat_f32 =
          ch * static_cast<uint64_t>(kAscend910bSmallChunkSize) *
          static_cast<uint64_t>(kAscend910bSmallChunkSize) * kFloatBytes;
      const uint64_t chunk_mat_bf16 =
          ch * static_cast<uint64_t>(kAscend910bSmallChunkSize) *
          static_cast<uint64_t>(kAscend910bSmallChunkSize) * kBf16Bytes;
      const uint64_t chunk_kv_bf16 =
          ch * static_cast<uint64_t>(kAscend910bSmallChunkSize) * kHeadDim *
          kBf16Bytes;

      q = take(n * kHeadDim * kBf16Bytes);
      k = take(chunk_kv_bf16);
      beta = take(n * kFloatBytes);
      g = take(n * kHeadDim * kFloatBytes);
      aqk = take(chunk_mat_bf16);
      initial = take(state);
      final = take(state);

      // Arena 1: value (Prepare..WY) <-> q_eff (WY..Fused ChunkH+O)
      value = take(chunk_kv_bf16);
      corrected = value;
      // Arena 2: lower (KKT..Inverse) <-> w (WY..Fused ChunkH+O)
      const uint64_t arena2 =
          chunk_mat_f32 > chunk_kv_bf16 ? chunk_mat_f32 : chunk_kv_bf16;
      lower = take(arena2);
      w = lower;
      // Arena 3: inverse (Inverse..WY; no ChunkO S snapshots!)
      inverse = take(chunk_mat_bf16);
      snapshots = inverse;
      // Arena 4: u (WY..Fused ChunkH+O)
      u = take(chunk_kv_bf16);

      h_ws = take(t.blocks * kA2A3OptStageWsPerCoreBytes);
      wy_a = h_ws;
      wy_k = h_ws;
      o_ws = h_ws;
      k_rest = 0;
      q_eff = 0;
      output = 0;
      masks = 0;
      eye = 0;
      return;
    }
    // A5 (chunk_size == 64): Fused KKT+Inverse (zero lower GM), Fused ChunkH+ChunkO
    // (zero S/V snapshot GM), exact FP16/BF16 sizing + dynamic L2-resident streaming window.
    const int64_t a5_c = kA5ChunkSize;
    const int64_t a5_win = a5_stream_window_tokens(t.heads);
    const int64_t win_tokens =
        (t.batch == 1 && t.tokens > a5_win) ? a5_win : t.tokens;
    const uint64_t n =
        static_cast<uint64_t>(win_tokens) * static_cast<uint64_t>(t.heads);
    const uint64_t state = static_cast<uint64_t>(t.batch) *
                           static_cast<uint64_t>(t.heads) * kStateElements *
                           kFloatBytes;
    const uint64_t tok_bf16 = n * kHeadDim * kBf16Bytes;
    const uint64_t tok_f32 = n * kHeadDim * kFloatBytes;
    const uint64_t mat_fp16 = n * static_cast<uint64_t>(a5_c) * kBf16Bytes;
    const uint64_t mat_f32 = n * static_cast<uint64_t>(a5_c) * kFloatBytes;

    // Persistent across the window
    q = take(tok_bf16);
    k = take(tok_bf16);
    beta = take(n * kFloatBytes);
    g = take(tok_f32);
    aqk = take(mat_fp16);
    initial = take(state);
    final = take(state);

    // Arena 1: value (BF16 in Prepare..WY)
    value = take(tok_bf16);
    corrected = value;
    // Arena 2: w (FP16 in WY..ChunkH+O)
    w = take(tok_bf16);
    lower = w;
    // Arena 3: inverse/A2 (FP32 in KktInv..WY; no ChunkO S snapshots!)
    inverse = take(mat_f32);
    snapshots = inverse;
    // Arena 4: u (FP32 in WY..ChunkH+O)
    u = take(tok_f32);
    // Arena 5: k_rest (2-plane FP16 hi+lo in WY..ChunkH+O = tok_f32 bytes)
    k_rest = take(tok_f32);
    // Arena 6: q_eff_scaled (FP16 in WY..ChunkH+O)
    q_eff = take(tok_bf16);

    // Arena 7: shared per-core stage scratch (disjoint across Rendezvous barriers).
    const uint64_t stage_ws =
        t.blocks * kA5StageWsElementsPerCore * kFloatBytes;
    h_ws = take(stage_ws);
    o_ws = h_ws;
    wy_a = h_ws;
    wy_k = h_ws + t.blocks * 2ULL * static_cast<uint64_t>(a5_c) * kHeadDim * kFloatBytes;
    output = 0;
    masks = 0;
    eye = 0;
  }

 private:
  KDA_HOST_DEVICE inline uint64_t take(uint64_t n) {
    const uint64_t p = bytes;
    bytes += align(n);
    return p;
  }
};
}  // namespace kda_prefill
#undef KDA_HOST_DEVICE
