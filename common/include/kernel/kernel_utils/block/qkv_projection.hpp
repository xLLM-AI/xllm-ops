/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#ifndef CATLASS_ARCH
#if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || \
    (defined(__CCE_AICORE__) && __CCE_AICORE__ == 310)
#define CATLASS_ARCH 3510
#else
#define CATLASS_ARCH 2201
#endif
#endif

#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#if CATLASS_ARCH == 3510
#include "kernel_utils/block/qkv_projection_a5.hpp"
#endif

// Device-only aliases shared by the local and AllToAll projection kernels.
namespace qkvrg {
#if CATLASS_ARCH == 3510
using ArchTag = Catlass::Arch::Ascend950;
constexpr int32_t kTileM = kA5TileM;
constexpr int32_t kMaxCubeBlocks = kMaxA5Blocks;
template <int32_t M, int32_t N, int32_t K, bool WeightNz>
using ProjectionBlock = QkvProjectionA5<M, N, K, WeightNz>;
#else
using ArchTag = Catlass::Arch::AtlasA2;
constexpr int32_t kTileM = kA3TileM;
constexpr int32_t kMaxCubeBlocks = kBlocks;
using ProjectionA =
    Catlass::Gemm::GemmType<bfloat16_t, Catlass::layout::RowMajor>;
using ProjectionB =
    Catlass::Gemm::GemmType<bfloat16_t, Catlass::layout::ColumnMajor>;
using ProjectionC = ProjectionA;
template <int32_t M, int32_t N, int32_t K, bool WeightNz>
using ProjectionBlock =
    Catlass::Gemm::Block::BlockMmad<Catlass::Gemm::MmadAtlasA2Pingpong<true>,
                                    Catlass::GemmShape<M, N, K>,
                                    Catlass::GemmShape<M, N, 64>,
                                    ProjectionA,
                                    ProjectionB,
                                    ProjectionC>;
#endif
}  // namespace qkvrg
