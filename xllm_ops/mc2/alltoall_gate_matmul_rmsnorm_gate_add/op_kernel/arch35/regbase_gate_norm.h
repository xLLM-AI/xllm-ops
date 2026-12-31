// Copyright (c) 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0

#ifndef XLLM_MC2_ARCH35_REGBASE_GATE_NORM_H
#define XLLM_MC2_ARCH35_REGBASE_GATE_NORM_H

#include "../mc2_rmsnorm_gate_add_epilogue.h"
#include "vf_gate_norm.h"

namespace XLLM {
using namespace AscendC;

__aicore__ inline GlobalTensor<Bf> Global(GM_ADDR addr) {
  GlobalTensor<Bf> tensor;
  tensor.SetGlobalBuffer(reinterpret_cast<__gm__ Bf*>(addr));
  return tensor;
}

// A slot may be overwritten by MTE2 only after its previous MTE3 store.
__aicore__ inline void BeginVector(event_t slot) {
  SetFlag<HardEvent::MTE2_V>(slot);
  WaitFlag<HardEvent::MTE2_V>(slot);
}

__aicore__ inline void BeginStore(event_t slot) {
  SetFlag<HardEvent::V_MTE3>(slot);
  WaitFlag<HardEvent::V_MTE3>(slot);
}

__aicore__ inline void RunGate(TPipe& pipe,
                               GM_ADDR recv,
                               GM_ADDR gated,
                               GM_ADDR gate,
                               uint32_t total,
                               uint32_t first,
                               uint32_t rows,
                               bool packed) {
  constexpr uint32_t batch = 16;
  constexpr uint32_t slots = 3;
  constexpr uint32_t span = batch * (kShard + kAllHeads);
  constexpr uint32_t nzSpan = (batch + 1) * kShard;
  pipe.Reset();
  TBuf<QuePosition::VECCALC> buf;
  pipe.InitBuffer(buf, slots * (span + nzSpan) * sizeof(Bf));
  auto data = buf.Get<Bf>();
  auto src = Global(recv);
  auto coeff = Global(gate);
  auto dst = Global(gated);
  uint32_t step = 0;
  constexpr uint32_t ranks = kWidth / kShard;
  const uint32_t tasks = ((rows + batch - 1) / batch) * ranks;
  for (uint32_t i = GetBlockIdx(); i < tasks; i += GetBlockNum() * 2, ++step) {
    const uint32_t peer = i % ranks;
    const uint32_t pos = (i / ranks) * batch;
    const uint32_t count = rows - pos < batch ? rows - pos : batch;
    const uint32_t row = first + pos;
    const event_t slot = static_cast<event_t>(step % slots);
    auto block = data[slot * span];
    auto scales = block[batch * kShard];
    if (step >= slots) {
      WaitFlag<HardEvent::MTE3_MTE2>(slot);
    }
    DataCopy(block, src[(peer * total + row) * kShard], count * kShard);
    DataCopy(scales, coeff[row * kAllHeads], count * kAllHeads);
    BeginVector(slot);
    GateBlock(reinterpret_cast<__ubuf__ Bf*>(block.GetPhyAddr()),
              reinterpret_cast<__ubuf__ Bf*>(scales.GetPhyAddr()),
              static_cast<uint16_t>(count),
              peer * kHeads);
    if (packed) {
      auto nz = data[slots * span + slot * nzSpan];
      GateToNZ(reinterpret_cast<__ubuf__ Bf*>(block.GetPhyAddr()),
               reinterpret_cast<__ubuf__ Bf*>(nz.GetPhyAddr()));
      BeginStore(slot);
      // Each Cube reads [K/16, 256, 16] from a single 256-row panel.
      const uint32_t panel = first + pos / kPanel * kPanel;
      const uint32_t base = panel * kWidth + peer * kShard * kPanel +
                            (pos % kPanel) * 16;
      DataCopyParams copy{kShard / 16, batch, 1, kPanel - batch};
      DataCopy(dst[base], nz, copy);
      SetFlag<HardEvent::MTE3_MTE2>(slot);
      continue;
    }
    BeginStore(slot);
    // Write the peer slice into the final row pitch, fusing the transpose.
    DataCopyParams copy{static_cast<uint16_t>(count),
                        static_cast<uint16_t>(kShard / 16),
                        0,
                        static_cast<uint16_t>((kWidth - kShard) / 16)};
    DataCopy(dst[row * kWidth + peer * kShard], block, copy);
    SetFlag<HardEvent::MTE3_MTE2>(slot);
  }
  for (uint32_t s = 0; s < slots && s < step; ++s) {
    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
  }
  PipeBarrier<PIPE_ALL>();
  pipe.Reset();
}

__aicore__ inline void GateByHead(
    TPipe& pipe, const AlltoallGateMatmulRmsnormGateAddTilingDataA5& data,
    GM_ADDR recv, GM_ADDR gated, GM_ADDR gate, uint32_t first, uint32_t rows) {
  pipe.Reset();
  TBuf<QuePosition::VECCALC> buf;
  pipe.InitBuffer(buf, (kHead + 16) * sizeof(Bf));
  auto x = buf.Get<Bf>();
  auto factor = x[kHead];
  auto src = Global(recv);
  auto dst = Global(gated);
  auto coeff = Global(gate);
  const uint32_t heads = data.shard / kHead;
  const uint32_t totalHeads = heads * data.ranks;
  const uint64_t tasks = static_cast<uint64_t>(rows) * totalHeads;
  for (uint64_t i = GetBlockIdx(); i < tasks; i += GetBlockNum() * 2) {
    const uint64_t row = first + i / totalHeads;
    const uint32_t head = i % totalHeads;
    const uint64_t index = row * totalHeads + head;
    const uint64_t peer = head / heads;
    DataCopy(x, src[(peer * data.rows + row) * data.shard + (head % heads) * kHead],
             kHead);
    DataCopyExtParams one{1, sizeof(Bf), 0, 0, 0};
    DataCopyPad(factor, coeff[index], one, DataCopyPadExtParams<Bf>{});
    BeginVector(EVENT_ID0);
    GateHead(reinterpret_cast<__ubuf__ Bf*>(x.GetPhyAddr()),
             reinterpret_cast<__ubuf__ Bf*>(factor.GetPhyAddr()));
    BeginStore(EVENT_ID0);
    DataCopy(dst[index * kHead], x, kHead);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  }
  PipeBarrier<PIPE_ALL>();
  pipe.Reset();
}

__aicore__ inline void RunNorm(
    TPipe& pipe,
    const MC2KernelTemplate::Mc2NormEpilogueContext& ep,
    uint32_t first,
    uint32_t rows) {
  constexpr uint32_t span = 6 * kWidth;
  constexpr uint32_t slots = 2;
  pipe.Reset();
  TBuf<QuePosition::VECCALC> buf;
  pipe.InitBuffer(buf, (slots * span + 2 * kWidth) * sizeof(Bf));
  auto data = buf.Get<Bf>();
  auto weights = data[slots * span];
  auto y = Global(ep.yAddr);
  auto residual = Global(ep.residualAddr);
  auto gate = Global(ep.gateTableAddr);
  auto scale = Global(ep.scaleAddr);
  auto shift = Global(ep.shiftAddr);
  auto h = Global(ep.hAddr);
  auto ffn = Global(ep.ffnInAddr);
  auto* ids = reinterpret_cast<__gm__ int64_t*>(ep.idsAddr);
  DataCopy(weights, Global(ep.normWeightAddr), kWidth);
  DataCopy(weights[kWidth], Global(ep.nextWeightAddr), kWidth);
  uint32_t step = 0;
  for (uint32_t i = GetBlockIdx(); i < rows; i += GetBlockNum() * 2, ++step) {
    const uint32_t row = first + i;
    const uint32_t offset = row * kWidth;
    const int64_t id = ids[row];
    const uint64_t table =
        id >= 0 && id < ep.tableRows ? static_cast<uint64_t>(id) * kWidth : 0;
    const event_t slot = static_cast<event_t>(step % slots);
    if (step >= slots) {
      WaitFlag<HardEvent::MTE3_MTE2>(slot);
    }
    auto x = data[slot * span];
    DataCopy(x, y[offset], kWidth);
    DataCopy(x[kWidth], residual[offset], kWidth);
    DataCopy(x[2 * kWidth], gate[table], kWidth);
    DataCopy(x[3 * kWidth], scale[table], kWidth);
    DataCopy(x[4 * kWidth], shift[table], kWidth);
    BeginVector(slot);
    NormRow(reinterpret_cast<__ubuf__ Bf*>(x.GetPhyAddr()),
            reinterpret_cast<__ubuf__ Bf*>(weights.GetPhyAddr()),
            ep.epsilon);
    BeginStore(slot);
    DataCopy(h[offset], x[5 * kWidth], kWidth);
    DataCopy(ffn[offset], x, kWidth);
    SetFlag<HardEvent::MTE3_MTE2>(slot);
  }
  for (uint32_t s = 0; s < slots && s < step; ++s) {
    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
  }
  PipeBarrier<PIPE_ALL>();
  pipe.Reset();
}
}  // namespace XLLM
#endif
