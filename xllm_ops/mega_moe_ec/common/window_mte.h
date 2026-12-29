// Copyright 2026 The xLLM Authors. All Rights Reserved.
// Peer table stores rank, world size and HCCL input bases. Reserve the first
// 4096 bytes of each window for the arrival word and local epoch counter.
// BF16, one contiguous row per transfer. The caller owns UB slots and events.
#pragma once
#include "kernel_operator.h"

namespace {
struct WindowGet {
  GM_ADDR table;

  __aicore__ inline uint64_t word(uint32_t i) const {
    return reinterpret_cast<__gm__ uint64_t*>(table)[i];
  }
  __aicore__ inline uint32_t rank() const { return word(0); }
  __aicore__ inline uint32_t world() const { return word(1); }
  __aicore__ inline GM_ADDR peerBase(uint32_t peer) const {
    return reinterpret_cast<GM_ADDR>(word(2 + peer));
  }

  __aicore__ inline void read(AscendC::LocalTensor<bfloat16_t> buf,
                              AscendC::GlobalTensor<bfloat16_t> src,
                              uint32_t peer, uint32_t n) const {
    const uint64_t offset = reinterpret_cast<uint64_t>(src.GetPhyAddr()) -
                            word(2 + rank());
    AscendC::GlobalTensor<bfloat16_t> remote;
    remote.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(peerBase(peer) + offset));
    AscendC::DataCopyExtParams cp(1, n * 2, 0, 0, 0);
    AscendC::DataCopyPadExtParams<bfloat16_t> pad{};
    AscendC::DataCopyPad(buf, remote, cp, pad);
  }

  __aicore__ inline void copy(AscendC::GlobalTensor<bfloat16_t> dst,
                             AscendC::GlobalTensor<bfloat16_t> src,
                             uint32_t n, AscendC::LocalTensor<bfloat16_t> buf,
                             uint32_t event, uint32_t peer) const {
    read(buf, src, peer, n);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(event);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(event);
    AscendC::DataCopyExtParams cp(1, n * 2, 0, 0, 0);
    AscendC::DataCopyPad(dst, buf, cp);
  }
};

// One writer per cache line.
__aicore__ inline void refreshLine(__gm__ uint32_t* ptr) {
  AscendC::GlobalTensor<uint8_t> line;
  line.SetGlobalBuffer(reinterpret_cast<GM_ADDR>(ptr));
  // Compiler fences only. The peer may change memory between polls.
  __asm__ __volatile__("" ::: "memory");
  AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                    AscendC::DcciDst::CACHELINE_OUT>(line);
  __asm__ __volatile__("" ::: "memory");
}

__aicore__ inline void windowBarrier(GM_ADDR table) {
  const WindowGet peers{table};
  const uint32_t rank = peers.rank();
  auto counter = reinterpret_cast<__gm__ uint32_t*>(peers.peerBase(rank) + 512);
  refreshLine(counter);
  const uint32_t epoch = *counter + 1u;
  AscendC::SyncAll<true>();
  const uint32_t i = AscendC::GetBlockIdx();
  if (i < peers.world()) {
    auto flag = reinterpret_cast<__gm__ uint32_t*>(peers.peerBase(i));
    if (i == rank) {
      *flag = epoch;
      refreshLine(flag);
    } else {
      // A faster peer can publish the following round before this core observes
      // the previous arrival. It cannot finish that round without us.
      while (true) {
        refreshLine(flag);
        const uint32_t seen = *flag;
        if (seen == epoch || seen == epoch + 1u) break;
      }
    }
  }
  if (i == 0) {
    *counter = epoch;
    refreshLine(counter);
  }
  AscendC::SyncAll<true>();
}
} // namespace
