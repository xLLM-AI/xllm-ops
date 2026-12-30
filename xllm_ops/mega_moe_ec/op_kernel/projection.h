/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 分块流水执行跨卡取数、两层投影和 SwiGLU，再将加权路由结果与共享专家输出合并。

#pragma once

// clang-format off
#include "mega_moe_ec_common.h"
#if CATLASS_ARCH == 3510
#include "arch35/reg_flow.h"
#endif
// clang-format on

namespace {
constexpr uint32_t kExpertRowBytes = modelDim * sizeof(bfloat16_t);
constexpr uint32_t kRoutedFc1Width = 2 * ec_dims::kIntermediate;

// Shared and routed FFNs use different tile widths with the same event order.
template <uint32_t tileWidth>
CATLASS_DEVICE void swigluTiles(GM_ADDR input,
                                GM_ADDR output,
                                uint32_t rows,
                                uint32_t width,
                                uint32_t workers) {
  using namespace AscendC;
  constexpr uint32_t bytes = tileWidth * 2;
  GlobalTensor<bfloat16_t> src, dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
  LocalTensor<bfloat16_t> inputs(TPosition::VECIN, 0, 4 * tileWidth);
  LocalTensor<bfloat16_t> outputs(TPosition::VECOUT, 4 * bytes, 2 * tileWidth);
#if CATLASS_ARCH != 3510
  LocalTensor<float> gate(TPosition::VECCALC, 6 * bytes, tileWidth);
  LocalTensor<float> up(TPosition::VECCALC, 8 * bytes, tileWidth);
  LocalTensor<float> denom(TPosition::VECCALC, 10 * bytes, tileWidth);
#endif
  const uint32_t cols = width / tileWidth;
  for (uint32_t j = 0; j < 2; ++j) {
    SetFlag<HardEvent::V_MTE2>(j);
    SetFlag<HardEvent::MTE3_V>(j);
  }
  uint32_t j = 0;
  for (uint32_t i = GetBlockIdx(); i < rows * cols; i += workers) {
    auto a = inputs[j * 2 * tileWidth];
    auto b = inputs[(j * 2 + 1) * tileWidth];
    auto out = outputs[j * tileWidth];
    const uint64_t offset =
        uint64_t(i / cols) * width * 2 + i % cols * tileWidth;
    WaitFlag<HardEvent::V_MTE2>(j);
    DataCopy(a, src[offset], tileWidth);
    DataCopy(b, src[offset + width], tileWidth);
    SetFlag<HardEvent::MTE2_V>(j);
    WaitFlag<HardEvent::MTE2_V>(j);
#if CATLASS_ARCH == 3510
    WaitFlag<HardEvent::MTE3_V>(j);
    ec950::swigluRow<tileWidth>(a, b, out);
    SetFlag<HardEvent::V_MTE2>(j);
#else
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
#endif
    SetFlag<HardEvent::V_MTE3>(j);
    WaitFlag<HardEvent::V_MTE3>(j);
    DataCopy(dst[uint64_t(i) * tileWidth], out, tileWidth);
    SetFlag<HardEvent::MTE3_V>(j);
    PipeBarrier<PIPE_V>();
    j ^= 1;
  }
  for (uint32_t slot = 0; slot < 2; ++slot) {
    WaitFlag<HardEvent::V_MTE2>(slot);
    WaitFlag<HardEvent::MTE3_V>(slot);
  }
  PipeBarrier<PIPE_ALL>();
}

struct ExpertStripe {
  uint32_t expert, offset, count;
};

#if CATLASS_ARCH != 3510
using TileResource = Arch::Resource<Arch::AtlasA2>;
// Keep the original non-shuffled accumulation order for the shared gate.
CATLASS_DEVICE void projectGate(TileResource& res,
                                GM_ADDR x,
                                GM_ADDR w,
                                GM_ADDR y,
                                uint32_t localRows) {
  using Mmad = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>,
                                      GemmShape<128, 256, 256>,
                                      GemmShape<128, 256, 64>,
                                      Row,
                                      Weight,
                                      Row>;
  Mmad block(res);
  AscendC::GlobalTensor<bfloat16_t> a, b, c;
  a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
  b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w));
  c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y));
  constexpr uint32_t columns = ec_dims::kGateWidth;
  auto la = layout::RowMajor(localRows, modelDim);
  auto lb = weightLayout(modelDim, columns);
  auto lc = layout::RowMajor(localRows, columns);
  for (uint32_t row = AscendC::GetBlockIdx() * 128; row < localRows;
       row += 128 * AscendC::GetBlockNum()) {
    auto m = localRows - row < 128 ? localRows - row : 128;
    block(a[row * modelDim],
          la,
          b,
          lb,
          c[row * columns],
          lc,
          GemmCoord(m, columns, modelDim));
  }
  AscendC::PipeBarrier<PIPE_ALL>();
}
#endif

}
