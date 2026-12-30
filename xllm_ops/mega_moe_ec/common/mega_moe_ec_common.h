/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include <cstdint>

#ifndef CATLASS_ARCH
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#define CATLASS_ARCH 3510
#else
#define CATLASS_ARCH 2201
#endif
#endif

#include "mega_moe_ec_dims.h"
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
using Weight = Gemm::GemmType<bfloat16_t, layout::zN>;

CATLASS_HOST_DEVICE layout::zN weightLayout(uint32_t k, uint32_t n) {
  return layout::zN::MakeLayout<bfloat16_t>(k, n);
}

constexpr uint32_t modelDim = ec_dims::kHidden;
constexpr uint64_t w2Bytes =
    uint64_t(ec_dims::kIntermediate) * ec_dims::kRowBytes;

}  // namespace
