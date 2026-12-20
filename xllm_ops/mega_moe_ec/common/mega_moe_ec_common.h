/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 为各核提供 CATLASS 的 ND、NZ 权重布局和支持目标行间距的 BF16 拷贝。

#pragma once

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include <cstdint>
#include <type_traits>

#include "mega_moe_ec_profile.h"
// clang-format off
// The CANN-generated OPP wrapper calls matmul::clearWorkspace on A3.
#include "lib/matmul_intf.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"

// clang-format on

namespace {
using namespace Catlass;
using Row = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
// xLLM packs W[N,K] as [N/16,K/16,16_k,16_n]. For logical B[K,N]
// the BF16 offset is (n/16)*K*16 + k*16 + n%16, CATLASS layout::zN.
// The tiling key specializes all weight accesses, including the shared gate.
template <bool Nz>
using WeightLayout = std::conditional_t<Nz, layout::zN, layout::ColumnMajor>;

template <bool Nz>
CATLASS_HOST_DEVICE WeightLayout<Nz> weightLayout(uint32_t k,
                                                  uint32_t n,
                                                  uint32_t pad = 0) {
  if constexpr (Nz) {
    return layout::zN::MakeLayout<bfloat16_t>(k, n);
  } else {
    return layout::ColumnMajor(k, n, k + pad);
  }
}

template <bool Nz>
using Weight = Gemm::GemmType<bfloat16_t, WeightLayout<Nz>>;

constexpr uint32_t modelDim = mega_moe_ec::kHidden;
constexpr uint64_t w2Bytes =
    uint64_t(mega_moe_ec::kIntermediate) * mega_moe_ec::kRowBytes;

template <uint32_t chunk>
CATLASS_DEVICE void copyRowsWithPitch(GM_ADDR weight,
                                      GM_ADDR packedWeight,
                                      uint32_t rows,
                                      uint32_t width,
                                      uint32_t pitch,
                                      uint32_t workers) {
  using namespace AscendC;
  constexpr uint32_t depth = 4;
  GlobalTensor<bfloat16_t> src, dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packedWeight));
  LocalTensor<bfloat16_t> buf(TPosition::VECIN, 0, depth * chunk);
  for (uint32_t j = 0; j < depth; ++j) SetFlag<HardEvent::MTE3_MTE2>(j);
  uint32_t j = 0;
  for (uint32_t row = GetBlockIdx(); row < rows; row += workers) {
    for (uint32_t col = 0; col < width; col += chunk) {
      WaitFlag<HardEvent::MTE3_MTE2>(j);
      DataCopy(buf[j * chunk], src[row * width + col], chunk);
      SetFlag<HardEvent::MTE2_MTE3>(j);
      WaitFlag<HardEvent::MTE2_MTE3>(j);
      DataCopy(dst[row * pitch + col], buf[j * chunk], chunk);
      SetFlag<HardEvent::MTE3_MTE2>(j);
      j = (j + 1) % depth;
    }
  }
  for (uint32_t slot = 0; slot < depth; ++slot)
    WaitFlag<HardEvent::MTE3_MTE2>(slot);
  PipeBarrier<PIPE_ALL>();
}
}  // namespace
