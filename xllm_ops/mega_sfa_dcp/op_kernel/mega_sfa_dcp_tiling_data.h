/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

#include <cstdint>

namespace mega_sfa_dcp_tiling {

constexpr uint32_t kMaxGroups = 24u;
constexpr uint32_t kNumAiv = 48u;
constexpr uint32_t kMaxDcpSize = 16u;
constexpr uint32_t kMaxRows = 512u;
constexpr uint32_t kMaxSplits = 8u;
constexpr uint32_t kTopK = 2048u;
constexpr uint32_t kPageSize = 128u;
constexpr uint32_t kDimNope = 512u;
constexpr uint32_t kDimRope = 64u;
constexpr uint32_t kDimTotal = kDimNope + kDimRope;
constexpr uint32_t kMaxHLocal = 64u;
constexpr uint64_t kKfcTailBytes = 524288ULL;

// Must match mega_sfa_dcp_pto::kTotalWorkspaceBytes in mega_sfa_dcp_pto_kernel.h.
constexpr uint64_t kGroupWsBytes = 655360ULL;
constexpr uint64_t kWsOwnedBytes = static_cast<uint64_t>(kMaxRows) * 64ULL;
constexpr uint64_t kWsCompactBytes =
    static_cast<uint64_t>(kMaxRows) * kTopK * sizeof(int32_t);
constexpr uint64_t kWsSelfOMaxBytes =
    static_cast<uint64_t>(kMaxRows) * kMaxHLocal * kDimNope * 2ULL;
constexpr uint64_t kWsPartOMaxBytes = 24ULL * 128ULL * kDimNope * 4ULL;
constexpr uint64_t kTotalWorkspaceBytes =
    static_cast<uint64_t>(kMaxGroups) * kGroupWsBytes + kWsOwnedBytes +
    kWsCompactBytes + kWsSelfOMaxBytes + kWsPartOMaxBytes + 65536ULL;

constexpr uint32_t ChooseDefaultSplits(uint32_t dcp_size, uint32_t rows) {
  if (dcp_size == 2u) {
    return (rows <= 4u) ? 3u : 1u;
  }
  if (dcp_size == 4u) {
    return (rows <= 2u) ? 2u : 1u;
  }
  return 1u;
}

constexpr bool IsValidDcpSize(int64_t dcp_size) {
  return dcp_size == 2 || dcp_size == 4 || dcp_size == 8 || dcp_size == 16;
}

constexpr bool IsValidTotalHeads(int64_t h_total) {
  return h_total == 32 || h_total == 64 || h_total == 128;
}

constexpr bool IsValidSplits(uint32_t splits) {
  return splits == 1u || splits == 2u || splits == 3u || splits == 4u ||
         splits == 6u || splits == 8u;
}

enum class Input : uint32_t {
  CONTEXT = 0,
  QL_NOPE = 1,
  Q_PE = 2,
  TOPK_INDICES = 3,
  KV = 4,
  KEY_ROPE = 5,
  BLOCK_TABLE = 6,
  ACTUAL_SEQ_Q = 7,
  ACTUAL_SEQ_KV = 8,
  INPUT_COUNT = 9,
};

enum class Attr : uint32_t {
  SCALE = 0,
  DCP_RANK = 1,
  DCP_SIZE = 2,
  SPLITS = 3,
};

}  // namespace mega_sfa_dcp_tiling

// Fixed-layout POD tiling struct passed from op_host to op_kernel.
struct MegaSfaDcpTilingData {
  uint32_t rows;
  uint32_t blocks_per_row;
  uint32_t dcp_size;
  uint32_t dcp_rank;
  uint32_t h_local;
  uint32_t splits;
  float scale;
  uint32_t reserved;
};
static_assert(sizeof(MegaSfaDcpTilingData) == 32,
              "MegaSfaDcpTilingData ABI must remain 32 bytes");
