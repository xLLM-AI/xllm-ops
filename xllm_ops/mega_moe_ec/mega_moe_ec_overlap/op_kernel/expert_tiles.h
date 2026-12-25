/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

namespace {
// Independent D and A cursors. The four transfer slots use MTE3<->MTE2
// only. The two activation slots use V<->MTE2 and V<->MTE3 only.
CATLASS_DEVICE void overlapDispatchActivate(const EcArgs& p,
                                            const ExpertStripe& dispatch,
                                            GM_ADDR packed, GM_ADDR input,
                                            GM_ADDR output, uint32_t rows) {
  using namespace AscendC;
  constexpr uint32_t base = 48 * 1024;
  static_assert(4 * kExpertRowBytes == base);
  constexpr uint32_t depth = 4;
  GlobalTensor<bfloat16_t> tokens, packedOut;
  GlobalTensor<int32_t> ids;
  tokens.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.published));
  packedOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packed));
  ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.ids));
  LocalTensor<bfloat16_t> buf(TPosition::VECIN, 0, depth * modelDim);
  layout::RowMajor row(1, modelDim);
  const uint32_t hostBase = ec3HostBase(p);
  Ec3Get get;
  for (uint32_t i = 0; i < depth; ++i) SetFlag<HardEvent::MTE3_MTE2>(i);
  uint32_t slot = 0;
  constexpr uint32_t tileWidth = ::mega_moe_ec::kIntermediate,
                     bytes = tileWidth * 2;
  GlobalTensor<bfloat16_t> src, dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
  LocalTensor<bfloat16_t> inputs(TPosition::VECIN, base, 4 * tileWidth);
  LocalTensor<bfloat16_t> outputs(TPosition::VECOUT, base + 4 * bytes,
                                  2 * tileWidth);
  LocalTensor<float> gate(TPosition::VECCALC, base + 6 * bytes, tileWidth);
  LocalTensor<float> up(TPosition::VECCALC, base + 8 * bytes, tileWidth);
  LocalTensor<float> denom(TPosition::VECCALC, base + 10 * bytes, tileWidth);

  for (uint32_t j = 0; j < 2; ++j) {
    SetFlag<HardEvent::V_MTE2>(j);
    SetFlag<HardEvent::MTE3_V>(j);
  }
  uint32_t j = 0;
  uint32_t d = GetBlockIdx(), i = GetBlockIdx();
  while (d < dispatch.count || i < rows) {
    if (d < dispatch.count) {
      const uint32_t token = ids.GetValue(dispatch.offset + d);
      if (token < p.ep * p.rows) {
        const uint32_t worldPeer = hostBase + token / p.rows;
        WaitFlag<HardEvent::MTE3_MTE2>(slot);
        get(packedOut[d * modelDim], row, tokens[(token % p.rows) * modelDim],
            row, MatrixCoord(1, modelDim), buf[slot * modelDim], slot,
            worldPeer);
        SetFlag<HardEvent::MTE3_MTE2>(slot);
        slot = (slot + 1) % depth;
      }
      d += p.workers;
    }
    if (i >= rows) continue;
    auto a = inputs[j * 2 * tileWidth];
    auto b = inputs[(j * 2 + 1) * tileWidth];
    auto out = outputs[j * tileWidth];
    const uint64_t offset = uint64_t(i) * tileWidth * 2;
    WaitFlag<HardEvent::V_MTE2>(j);
    DataCopy(a, src[offset], tileWidth);
    DataCopy(b, src[offset + tileWidth], tileWidth);
    SetFlag<HardEvent::MTE2_V>(j);
    WaitFlag<HardEvent::MTE2_V>(j);
    Cast(gate, a, RoundMode::CAST_NONE, tileWidth);
    Cast(up, b, RoundMode::CAST_NONE, tileWidth);
    SetFlag<HardEvent::V_MTE2>(j);
    PipeBarrier<PIPE_V>();
    Muls(denom, gate, -1.0f, tileWidth);
    PipeBarrier<PIPE_V>();
    Exp(denom, denom, tileWidth);
    PipeBarrier<PIPE_V>();
    Adds(denom, denom, 1.0f, tileWidth);
    PipeBarrier<PIPE_V>();
    Div(gate, gate, denom, tileWidth);
    PipeBarrier<PIPE_V>();
    Mul(gate, gate, up, tileWidth);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE3_V>(j);
    Cast(out, gate, RoundMode::CAST_RINT, tileWidth);
    SetFlag<HardEvent::V_MTE3>(j);
    WaitFlag<HardEvent::V_MTE3>(j);
    DataCopy(dst[uint64_t(i) * tileWidth], out, tileWidth);
    SetFlag<HardEvent::MTE3_V>(j);
    PipeBarrier<PIPE_V>();
    j ^= 1;
    i += p.workers;
  }
  for (uint32_t slot = 0; slot < 2; ++slot) {
    WaitFlag<HardEvent::V_MTE2>(slot);
    WaitFlag<HardEvent::MTE3_V>(slot);
  }
  for (uint32_t k = 0; k < depth; ++k) WaitFlag<HardEvent::MTE3_MTE2>(k);
  PipeBarrier<PIPE_ALL>();
}

}  // namespace
