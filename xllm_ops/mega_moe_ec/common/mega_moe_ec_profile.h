/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 供框架与算子按同一规则校验请求、选择专家分块并计算 SHMEM 窗口偏移。
#pragma once

#include <cstdint>

namespace mega_moe_ec {

// Model dimensions define the compiled GEMMs. Token counts, expert ownership
// and scratch offsets are derived from the live request.
constexpr uint32_t kExperts = 48;
constexpr uint32_t kHidden = 6144;
constexpr uint32_t kIntermediate = 4096;
constexpr uint32_t kBlock = 16;
constexpr uint32_t kGateWidth = kBlock;
constexpr uint32_t kSlotAlignment = 32 / sizeof(float);
constexpr uint32_t kMaxRows =
    (UINT32_MAX / kHidden / kSlotAlignment) * kSlotAlignment;
constexpr uint32_t kNarrowSharedWidth = 8192;
constexpr uint32_t kMaxSharedWidth = 16384;
constexpr uint32_t kSharedPad = 256;
constexpr uint64_t kRowBytes = uint64_t(kHidden) * 2;

struct Request {
  uint32_t epSize, experts, hidden, intermediate, width;
  uint32_t validTokens, firstCapacity, capacity;
  float routedScale;
};
struct Layout {
  uint32_t rows, slotStride, slotAlignment;
  uint64_t windowBytes;
};
static_assert(sizeof(Request) == 36 && sizeof(Layout) == 24);

struct Schedule {
  uint32_t rows, sharedRows, head, overlap;
  Layout layout;
  uint64_t input, packed, act, shared, gate, weight, up;
};

constexpr bool SupportsEp(uint32_t epSize) {
  return epSize && kExperts % epSize == 0;
}

constexpr bool SupportsWidth(uint32_t width) {
  return width == kNarrowSharedWidth || width == kMaxSharedWidth;
}

constexpr bool SupportsModel(const Request& r) {
  return SupportsEp(r.epSize) && r.experts == kExperts && r.hidden == kHidden &&
         r.intermediate == kIntermediate && SupportsWidth(r.width);
}

constexpr uint64_t AlignScratch(uint64_t bytes) {
  constexpr uint64_t alignment = 4ULL << 20;
  return (bytes + alignment - 1) / alignment * alignment;
}

constexpr uint64_t Larger(uint64_t a, uint64_t b) { return a > b ? a : b; }

// The session and registered tiling share this plan. Limit only the
// indices that must fit a 32-bit tensor offset or an exact FP32 slot ID.
inline bool SelectSchedule(const Request& r, Schedule& p) {
  if (!SupportsModel(r) || !r.validTokens ||
      r.validTokens > kMaxRows * r.epSize || !r.firstCapacity ||
      r.firstCapacity > r.capacity || r.capacity > r.validTokens ||
      !__builtin_isfinite(r.routedScale))
    return false;
  const uint32_t local = kExperts / r.epSize;
  if (uint64_t(local) * r.capacity > (1U << 24)) return false;
  const uint32_t rows = (r.validTokens + r.epSize - 1) / r.epSize;
  const uint32_t stride =
      (rows + kSlotAlignment - 1) / kSlotAlignment * kSlotAlignment;
  const bool narrow = r.width == kNarrowSharedWidth;
  p.rows = narrow ? 5376 : 7936;
  p.sharedRows = narrow ? 5376 : 4096;
  p.head = narrow ? 1536 : 768;
  p.overlap = 2;
  if (p.rows > r.capacity) p.rows = r.capacity;
  if (p.sharedRows > rows) p.sharedRows = rows;
  if (p.head > r.firstCapacity) p.head = r.firstCapacity;

  // Scores, FP32 owner slots and routed results reuse the base of the
  // window at separate stream fences. Published X must survive all three.
  const uint64_t bank = uint64_t(local) * r.capacity * kRowBytes;
  const uint64_t scores = uint64_t(rows) * kExperts * 2;
  const uint64_t slots = uint64_t(stride) * kExperts * sizeof(float);
  const uint64_t shard = rows * kRowBytes;
  const uint64_t pitch = narrow ? r.width : r.width + kSharedPad;
  const uint64_t actSlot =
      Larger(p.rows * kIntermediate, p.sharedRows * pitch) * 2;
  const uint64_t upSlot =
      Larger(p.rows * kIntermediate, p.sharedRows * r.width) * 4;
  p.input = AlignScratch(Larger(bank, Larger(scores, slots)));
  p.packed = AlignScratch(p.input + shard);
  p.act = AlignScratch(p.packed + 2 * p.rows * kRowBytes);
  p.shared = AlignScratch(p.act + 2 * actSlot);
  p.gate = AlignScratch(p.shared + shard);
  p.weight = AlignScratch(p.gate + uint64_t(rows) * kGateWidth * 2);
  // Pack the wide shared W2 only for ND. Reserve the same layout for NZ.
  p.up = AlignScratch(p.weight + (narrow ? 0 : pitch * kRowBytes));
  p.layout = {rows, stride, kSlotAlignment, AlignScratch(p.up + 2 * upSlot)};
  return true;
}
}  // namespace mega_moe_ec
