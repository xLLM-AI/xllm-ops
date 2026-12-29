/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cstdint>

#include "kernel_operator.h"
#if CATLASS_ARCH == 3510
#include "adv_api/hccl/hccl.h"
#endif

// Shared-memory window access for the all-to-all fused into QkvProjectionRmsnormRopeGateAlltoall.
// Every rank writes the heads it produces for a peer straight into that peer's HCCL window; the
// peer copies them out into its output tensors. The window is reused chunk by chunk, so each chunk
// ends with a "data arrived" handshake and a "consumed" handshake before the slots are overwritten.
//
// Layout of a window: [data tokens][consumed tokens][chunk slots, one per source rank]
//                     [... free ...][the last 4 KB are left to the MC2 operators that share the
//                     communicator's window (AlltoallGateMatmul keeps its flags there)].
//
// Every handshake is made of tokens that are written by DMA into the reader's own window and read
// from there. One block's flag store cannot announce data that the other blocks are still writing
// on their own DMA pipes. And a flag in the writer's window cannot be polled by the peer either:
// scalar loads of remote memory stay stale within a kernel. So every Vector block writes its
// token through the same MTE3 pipe as its data, into every peer's window, and a peer reads a
// source's chunk only once all of that source's tokens have arrived.
// A token block carries the call's tag, the chunk and the token kind in its last 32 bytes; a wait
// reads only those and compares both the tag and the chunk, so a token left behind by another call
// or another chunk, or one that is still being written, is never taken for the current one.
// The context layout is that of mc2's window_communicator.h (route B).
namespace qkva2a {

#if CATLASS_ARCH == 3510
using HcclOpResParam = AscendC::HcclCombineOpParam;
#else
// A3 V2 context: the local window is localWindowsIn; the window of
// remote rank r is remoteRes[r].nextDevicePtr->windowsIn, with remoteRes at
// rWinStart bytes past the context.
struct RankRelation {
  uint32_t remoteUsrRankId;
  uint32_t remoteWorldRank;
  uint64_t windowsIn;
  uint64_t windowsOut;
  uint64_t windowsExp;
};
struct RemoteResPtr {
  RankRelation* nextHostPtr;
  RankRelation* nextDevicePtr;
};
struct HcclOpResParam {
  uint64_t workSpace;
  uint64_t workSpaceSize;
  uint32_t rankId;
  uint32_t rankNum;
  uint64_t winSize;
  uint64_t localWindowsIn;
  uint64_t localWindowsOut;
  char hcomId[128];
  uint64_t winExpSize;
  uint64_t localWindowsExp;
  uint32_t rWinStart;
};
#endif

constexpr int32_t kMaxRanks = 16;      // the tiling accepts 2, 4, 8 or 16 ranks
#if CATLASS_ARCH == 3510
constexpr int32_t kVectorBlocks = 2 * qkvrg::kMaxA5Blocks;
#else
constexpr int32_t kVectorBlocks = 2 * qkvrg::kBlocks;
#endif
// Tokens: one block per Vector block of every rank, in two areas of every window. A rank's
// blocks announce, into every peer's window, "my data of the chunk is in your window" (data) and
// "I have copied your data of the chunk out" (consumed).
// A token block has the shape of a data segment and is written with the same copy descriptor
// (kTokenRows rows of 256 bytes) on the same pipe, right behind the data it announces: no smaller
// write sits between the two whose delivery order would have to be relied on. A token counts only
// once its last row has arrived.
// The identity of a token, (tag, chunk, kind), lives in the last 32 bytes of its block, the terminal
// marker, and nowhere else: the tag in the last four words and the chunk and the kind in the four
// words before them. The tag is compared as it is and not mixed with the chunk into one word: 31
// bits of tag and 6 bits of chunk cannot be told apart in one 32-bit word, and a value mixed from
// both in one word is the same for different (tag, chunk) pairs.
// The marker is read as a whole and only at the end of the block, where a write that is still in
// flight has not arrived yet. Checking the tag at the start of the block instead would let a
// half-written token pass: the start of a block lands before its end, and after a call with one
// chunk the end of the previous token already carries the chunk and the kind of the next call's
// first chunk.
constexpr uint32_t kTokenRows = 32;
constexpr uint32_t kTokenRowBlocks = 8;  // 32-byte blocks per row: 256 bytes, as a data row
constexpr uint32_t kTokenWords =
    kTokenRows * kTokenRowBlocks * (32 / sizeof(int32_t));  // int32 words per token block
constexpr uint32_t kTokenCodeWords = 4;  // words of the terminal marker that carry the chunk and the kind
constexpr uint32_t kTokenTagWords = 4;   // words of the terminal marker, behind them, that carry the tag
constexpr uint32_t kTokenTailWords = kTokenCodeWords + kTokenTagWords;  // the marker, in int32 words
constexpr uint64_t kTokenAreaBlocks = static_cast<uint64_t>(kMaxRanks) * kVectorBlocks;
constexpr uint64_t kTokenAreaBytes = kTokenAreaBlocks * kTokenWords * sizeof(int32_t);
enum class TokenKind : int32_t { kData = 0, kConsumed = 1 };
// The last 4 KB of every window are not used: AlltoallGateMatmul keeps its flags there when it
// shares a communicator with this operator.
constexpr uint64_t kFlagAreaBytes = 4096;
// Phase markers of the Vector blocks (diagnostics): one word per block, then their spin counts.
constexpr uint32_t kProgressBase = 256;
// A token check is one DMA per spin. A rank may start the operator arbitrarily late (its host
// was busy), so a wait never gives up: proceeding without the tokens would read slots that are
// still being written. Waits longer than this many spins are only counted (diagnostics).
constexpr uint32_t kLongWaitSpins = 400000;

class Window {
 public:
  // Every vector block resolves its peer windows before publishing any data.
  __aicore__ inline bool Init(int32_t tag) {
    index_ = AscendC::GetBlockIdx();
    count_ = AscendC::GetBlockNum() * 2;  // MIX_AIC_1_2: both vector sub-blocks of every cube
    auto context = AscendC::GetHcclContext<AscendC::HCCL_GROUP_ID_0>();
    if (context == nullptr) {
      return false;
    }
    context_ = reinterpret_cast<uintptr_t>(context);
    auto* param = reinterpret_cast<__gm__ HcclOpResParam*>(context);
    rank_ = static_cast<int32_t>(param->rankId);
    ranks_ = static_cast<int32_t>(param->rankNum);
    if (rank_ < 0 || ranks_ <= 1 || ranks_ > kMaxRanks || count_ <= 0 || count_ > kVectorBlocks) {
      return false;
    }
    window_size_ = param->winSize;
    flag_base_ = window_size_ > kFlagAreaBytes ? window_size_ - kFlagAreaBytes : 0;
#if CATLASS_ARCH == 3510
    if (rank_ >= ranks_) {
      return false;
    }
    // A5 AIV full mesh exposes the local and peer windows in rank order.
    for (int32_t r = 0; r < ranks_; ++r) {
      if (param->windowsIn[r] == 0) {
        return false;
      }
      remote_[r] = reinterpret_cast<__gm__ bfloat16_t*>(param->windowsIn[r]);
    }
    own_ = remote_[rank_];
#else
    own_ = reinterpret_cast<__gm__ bfloat16_t*>(param->localWindowsIn);
    auto* remote_res = reinterpret_cast<__gm__ RemoteResPtr*>(
        reinterpret_cast<uintptr_t>(param) + param->rWinStart);
    for (int32_t r = 0; r < ranks_; ++r) {
      if (r == rank_) {
        remote_[r] = own_;
        continue;
      }
      // Entries beyond the valid range can hold garbage: keep plausible device addresses only.
      auto* relation = remote_res[r].nextDevicePtr;
      const bool plausible =
          relation != nullptr && (reinterpret_cast<uintptr_t>(relation) >> 40) == 0x12ULL;
      remote_[r] = plausible ? reinterpret_cast<__gm__ bfloat16_t*>(relation->windowsIn) : nullptr;
    }
#endif
    if (own_ == nullptr || flag_base_ <= 2 * kTokenAreaBytes) {
      return false;
    }
    tag_ = tag;
    return true;
  }

  // What the second half of a token block says: which chunk and which kind it belongs to. Every
  // (chunk, kind) pair has its own value, the kind in bit 0 and the chunk above it.
  __aicore__ inline int32_t TokenCode(TokenKind kind, int32_t chunk) const {
    return static_cast<int32_t>(chunk) * 2 + static_cast<int32_t>(kind);
  }

  // After the MTE3 pipe of this block has drained, publishes the block's token of chunk `chunk`
  // into every peer's window. The token is a copy of the same form as the data segments, queued
  // behind the block's data on the same pipe. `token` is one token block of UB: its last 32 bytes
  // are the marker of this token, the rest of the block carries the tag as well.
  __aicore__ inline void PublishTokens(TokenKind kind, int32_t chunk,
                                       const AscendC::LocalTensor<int32_t>& token) {
    AscendC::Duplicate(token, tag_, kTokenWords);
    AscendC::Duplicate(token[kTokenWords - kTokenTailWords], TokenCode(kind, chunk), kTokenCodeWords);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID6);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID6);
    const AscendC::DataCopyParams copy{static_cast<uint16_t>(kTokenRows),
                                       static_cast<uint16_t>(kTokenRowBlocks), 0, 0};
    for (int32_t r = 0; r < ranks_; ++r) {
      if (r == rank_ || remote_[r] == nullptr) {
        continue;
      }
      AscendC::GlobalTensor<int32_t> tokens;
      tokens.SetGlobalBuffer(TokenBlock(r, kind, rank_, index_));
      AscendC::DataCopy(tokens, token, copy);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID6);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID6);
  }

  // Passes once the tokens of kind `kind` of every peer's every Vector block for chunk `chunk`
  // are in this rank's window. For data tokens that means every peer's data for the chunk has
  // arrived; for consumed tokens that every peer is done with this rank's data of the chunk.
  // A token counts only when its last row is there, i.e. when the whole block has arrived, and
  // only when that row is the marker of this call, this chunk and this kind. The marker is read
  // on its own; nothing is read from the start of the block, which lands before its end and
  // could already be the new token while the end is still the previous one.
  // The blocks split the peers; `tokens` is one 32-byte UB marker per active block.
  __aicore__ inline void WaitTokens(TokenKind kind, int32_t chunk,
                                    const AscendC::LocalTensor<int32_t>& tokens) {
    AscendC::SyncAll<true>();
    const int32_t code = TokenCode(kind, chunk);
    AscendC::GlobalTensor<int32_t> own;
    own.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(own_));
    for (int32_t peer = index_; peer < ranks_ - 1; peer += count_) {
      // Peers are enumerated without this rank.
      const int32_t source = peer >= rank_ ? peer + 1 : peer;
      const uint64_t first =
          (static_cast<uint64_t>(kind) * kTokenAreaBlocks + source * kVectorBlocks) * kTokenWords;
      // The last 32 bytes of every token block, its terminal marker: one strided copy reads the
      // markers of all active blocks of the source at once.
      const AscendC::DataCopyParams markers{
          static_cast<uint16_t>(ActiveBlocks()), 1,
          static_cast<uint16_t>((kTokenWords - kTokenTailWords) * sizeof(int32_t) / 32), 0};
      uint32_t spins = 0;
      while (true) {
        AscendC::DataCopy(tokens, own[first + kTokenWords - kTokenTailWords], markers);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID6);
        bool complete = true;
        for (int32_t b = 0; b < ActiveBlocks() && complete; ++b) {
          for (int32_t i = 0; i < static_cast<int32_t>(kTokenCodeWords); ++i) {
            complete = complete && tokens.GetValue(b * kTokenTailWords + i) == code;
          }
          for (int32_t i = 0; i < static_cast<int32_t>(kTokenTagWords); ++i) {
            complete = complete &&
                       tokens.GetValue(b * kTokenTailWords + kTokenCodeWords + i) == tag_;
          }
          if (!complete) {
            seen_value_ = tokens.GetValue(b * kTokenTailWords + kTokenCodeWords);
          }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID6);
        if (complete) {
          break;
        }
        ++spins;
        if (progress_ != nullptr && (spins & 1023U) == 0) {
          Store(progress_ + kVectorBlocks, static_cast<int32_t>(spins));
        }
        if (bounded_ && spins > kLongWaitSpins) {
          // Diagnostics only (kDbgBoundedWait): record the tag that was expected and the one seen.
          given_up_ += 1;
          seen_expected_ = tag_;
          seen_info_ = (static_cast<int32_t>(kind) << 8) | chunk;
          seen_source_ = source;
          break;
        }
      }
      max_spins_ = spins > max_spins_ ? spins : max_spins_;
      long_waits_ += spins > kLongWaitSpins ? 1 : 0;
    }
    AscendC::SyncAll<true>();
  }

  // Whether the tokens of kind `kind` of chunk `chunk` of one source are in this rank's window:
  // the check that WaitTokens repeats, done once, without any synchronization. `peer` counts the
  // sources without this rank; `tokens` is one 32-byte UB marker per active block.
  // Without the per-chunk handshake a block goes on announcing later chunks into the same token
  // block, so a token of a later chunk of the same kind also counts: the source is then at least
  // as far as chunk `chunk`.
  __aicore__ inline bool TokensIn(TokenKind kind, int32_t chunk, int32_t peer,
                                  const AscendC::LocalTensor<int32_t>& tokens) {
    const int32_t code = TokenCode(kind, chunk);
    const int32_t source = peer >= rank_ ? peer + 1 : peer;
    const uint64_t first =
        (static_cast<uint64_t>(kind) * kTokenAreaBlocks + source * kVectorBlocks) * kTokenWords;
    const AscendC::DataCopyParams markers{
        static_cast<uint16_t>(ActiveBlocks()), 1,
        static_cast<uint16_t>((kTokenWords - kTokenTailWords) * sizeof(int32_t) / 32), 0};
    AscendC::GlobalTensor<int32_t> own;
    own.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(own_));
    AscendC::DataCopy(tokens, own[first + kTokenWords - kTokenTailWords], markers);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID6);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID6);
    bool complete = true;
    for (int32_t b = 0; b < ActiveBlocks() && complete; ++b) {
      for (int32_t i = 0; i < static_cast<int32_t>(kTokenCodeWords); ++i) {
        const int32_t word = tokens.GetValue(b * kTokenTailWords + i);
        complete = complete && (word & 1) == (code & 1) && word >= code;
      }
      for (int32_t i = 0; i < static_cast<int32_t>(kTokenTagWords); ++i) {
        complete = complete && tokens.GetValue(b * kTokenTailWords + kTokenCodeWords + i) == tag_;
      }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID6);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID6);
    return complete;
  }

  // Diagnostics of this block's waits: how many were long, the largest spin count, and for a
  // bounded wait (kDbgBoundedWait) the last wait that was given up.
  __aicore__ inline void set_bounded(bool bounded) { bounded_ = bounded; }

  // Diagnostics (kDbgProgress): this block's phase marker and spin count live at words
  // kProgressBase + index and + 48 of `debug`, where the host can read them while the kernel is
  // still running (the gate head is reserved for diagnostics).
  __aicore__ inline void set_progress(GM_ADDR debug) {
    progress_ = reinterpret_cast<__gm__ int32_t*>(debug) + kProgressBase + index_;
  }
  // Phase of this block: `phase` in the high nibble, the chunk in the low one.
  __aicore__ inline void Mark(int32_t phase, int32_t chunk) {
    if (progress_ != nullptr) {
      Store(progress_, (phase << 4) | chunk);
    }
  }

  // Stores this call's tag and the wait diagnostics of block 0 into `debug` as int32 words
  // (diagnostics only; the gate head is reserved when the context dump is on).
  __aicore__ inline void DumpCallInfo(GM_ADDR debug) {
    __gm__ int32_t* words = reinterpret_cast<__gm__ int32_t*>(debug);
    Store(&words[12], tag_);
    Store(&words[13], long_waits_);
    Store(&words[14], max_spins_);
    Store(&words[15], given_up_);
    Store(&words[16], seen_expected_);
    Store(&words[17], seen_value_);
    Store(&words[18], seen_info_);
    Store(&words[19], seen_source_);
  }

  // Window of `rank` without the token areas: the chunk slots start here.
  __aicore__ inline __gm__ bfloat16_t* DataWindow(int32_t rank) const {
    return remote_[rank] + 2 * kTokenAreaBytes / sizeof(bfloat16_t);
  }
  // Usable bytes for chunk slots: the window without its two token areas and its last 4 KB.
  __aicore__ inline uint64_t capacity() const { return flag_base_ - 2 * kTokenAreaBytes; }
  __aicore__ inline int32_t rank() const { return rank_; }
  __aicore__ inline int32_t ranks() const { return ranks_; }
  __aicore__ inline int32_t index() const { return index_; }
  // Window offsets use the maximum block count. Only launched blocks post markers.
  __aicore__ inline int32_t ActiveBlocks() const {
#if CATLASS_ARCH == 3510
    return count_;
#else
    return kVectorBlocks;
#endif
  }

  __aicore__ inline int32_t count() const { return count_; }

  // Writes the context fields into `debug` as int32 words (block 0 only, diagnostics only).
  __aicore__ inline void DumpContext(GM_ADDR debug) {
    __gm__ int32_t* words = reinterpret_cast<__gm__ int32_t*>(debug);
    Store(&words[0], 0x51325641);
    Store(&words[1], rank_);
    Store(&words[2], ranks_);
    Store(&words[3], static_cast<int32_t>(window_size_ & 0xFFFFFFFFU));
    Store(&words[4], static_cast<int32_t>(window_size_ >> 32));
    Store(&words[5], static_cast<int32_t>(reinterpret_cast<uintptr_t>(own_) & 0xFFFFFFFFU));
    Store(&words[6], static_cast<int32_t>(reinterpret_cast<uintptr_t>(own_) >> 32));
    Store(&words[10], static_cast<int32_t>(flag_base_ & 0xFFFFFFFFU));
    Store(&words[11], static_cast<int32_t>(flag_base_ >> 32));
    int32_t plausible = 0;
    for (int32_t r = 0; r < ranks_; ++r) {
      const uintptr_t address = reinterpret_cast<uintptr_t>(remote_[r]);
      Store(&words[32 + 2 * r], static_cast<int32_t>(address & 0xFFFFFFFFU));
      Store(&words[33 + 2 * r], static_cast<int32_t>(address >> 32));
      plausible += remote_[r] != nullptr ? 1 : 0;
    }
    Store(&words[31], plausible);
    // The raw context words (up to rWinStart) and the first remote entries follow at words 64 / 128.
    const __gm__ int32_t* raw = reinterpret_cast<__gm__ int32_t*>(context_);
    for (int32_t i = 0; i < 48; ++i) {
      Store(&words[64 + i], raw[i]);
    }
#if CATLASS_ARCH != 3510
    const uint32_t remote_start =
        reinterpret_cast<__gm__ HcclOpResParam*>(context_)->rWinStart;
    if (remote_start < (1U << 20)) {
      const __gm__ int32_t* remote_res =
          reinterpret_cast<__gm__ int32_t*>(context_ + remote_start);
      for (int32_t i = 0; i < 16; ++i) {
        Store(&words[128 + i], remote_res[i]);
      }
    }
#endif
  }

  // Token block of Vector block `block` of rank `source`, as written into the `kind` area of
  // rank `rank`'s window.
  __aicore__ inline __gm__ int32_t* TokenBlock(int32_t rank, TokenKind kind, int32_t source,
                                               int32_t block) const {
    return reinterpret_cast<__gm__ int32_t*>(remote_[rank]) +
           (static_cast<uint64_t>(kind) * kTokenAreaBlocks + source * kVectorBlocks + block) *
               kTokenWords;
  }

  // Invalidates the cached copy of a line so the next scalar load fetches from memory.
  __aicore__ inline void DcciLine(__gm__ int32_t* address) {
    AscendC::GlobalTensor<uint8_t> line;
    line.SetGlobalBuffer(reinterpret_cast<GM_ADDR>(address));
    AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                      AscendC::DcciDst::CACHELINE_OUT>(line);
  }

  __aicore__ inline void Store(__gm__ int32_t* address, int32_t value) {
    *address = value;
    DcciLine(address);
  }

  __gm__ bfloat16_t* remote_[kMaxRanks] = {nullptr};
  uintptr_t context_ = 0;
  __gm__ bfloat16_t* own_ = nullptr;
  uint64_t window_size_ = 0;
  uint64_t flag_base_ = 0;
  int32_t rank_ = -1;
  int32_t ranks_ = 0;
  int32_t index_ = 0;
  int32_t count_ = 1;
  int32_t tag_ = 0;
  // Wait diagnostics (see kLongWaitSpins).
  bool bounded_ = false;
  __gm__ int32_t* progress_ = nullptr;
  int32_t long_waits_ = 0;
  int32_t max_spins_ = 0;
  int32_t given_up_ = 0;
  int32_t seen_expected_ = 0;
  int32_t seen_value_ = 0;
  int32_t seen_info_ = -1;  // kind << 8 | chunk
  int32_t seen_source_ = -1;
};

}  // namespace qkva2a
