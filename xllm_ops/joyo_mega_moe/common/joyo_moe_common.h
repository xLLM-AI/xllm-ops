/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include <cstdint>

#include "joyo_moe_profile.h"
// clang-format off
#ifndef JOYO_DIRECT_LAUNCH
// The CANN-generated OPP wrapper calls matmul::clearWorkspace on A3.
#include "lib/matmul_intf.h"
#endif
#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catccos/catccos.hpp"
#include "catccos/arch/shmem_comm.hpp"
#include "catccos/comm/tile/tile_remote_copy.hpp"
#include "catccos/comm/tile/tile_remote_copy_shmem_to_local_ub.hpp"

// clang-format on

namespace {
using namespace Catlass;
using Row = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
// xLLM packs W[N,K] as [N/16,K/16,16_k,16_n]. For logical B[K,N]
// the BF16 offset is (n/16)*K*16 + k*16 + n%16, CATLASS layout::zN.
// Every projection shares this build-time choice, including both narrow gates.
#if JOYO_WEIGHT_NZ
constexpr bool weightNz = true;
using WeightLayout = layout::zN;
CATLASS_HOST_DEVICE WeightLayout weightLayout(uint32_t k,
                                              uint32_t n,
                                              uint32_t = 0) {
  return WeightLayout::MakeLayout<bfloat16_t>(k, n);
}
#else
constexpr bool weightNz = false;
using WeightLayout = layout::ColumnMajor;
CATLASS_HOST_DEVICE WeightLayout weightLayout(uint32_t k,
                                              uint32_t n,
                                              uint32_t pad = 0) {
  return WeightLayout(k, n, k + pad);
}
#endif
using Weight = Gemm::GemmType<bfloat16_t, WeightLayout>;
constexpr int32_t weightKStride = weightNz ? joyo::kBlock : 1;
using Mmad = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>,
                                    GemmShape<128, 256, 256>,
                                    GemmShape<128, 256, 64>,
                                    Row,
                                    Weight,
                                    Row>;

// Published inputs start after the maximum output bank for each expert.
constexpr uint32_t localRows = joyo::kRows, modelDim = joyo::kHidden;
constexpr uint64_t packedBytes = uint64_t(joyo::kMaxCapacity) * modelDim * 2;
constexpr uint64_t w2Bytes = uint64_t(joyo::kIntermediate) * modelDim * 2;
constexpr uint64_t tileHeap = joyo::kWindowBytes;
constexpr uint32_t sharedPad = weightNz ? 0 : 256;
static_assert(joyo::kLocalExperts * packedBytes +
                  uint64_t(localRows) * modelDim * 2 <=
              tileHeap);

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
