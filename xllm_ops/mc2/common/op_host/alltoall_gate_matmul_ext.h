/**
 * Copyright (c) 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0
 */

/*!
 * \file alltoall_gate_matmul_ext.h
 * \brief Index constants of the gate extension that AlltoallGateMatmul and
 *        AlltoallGateMatmulRmsnormGateAdd add to the AlltoAllMatmul operator of ops-transformer.
 *
 * The operators use the tiling utilities of ops-transformer unchanged. Their optional input and
 * their two attributes are appended after the inputs and attributes of the upstream operator, so
 * the upstream indices keep their meaning.
 */

#ifndef ALLTOALL_GATE_MATMUL_EXT_H
#define ALLTOALL_GATE_MATMUL_EXT_H

#include "mc2/matmul_allto_all/op_host/op_tiling/common/matmul_allto_all_util_tiling.h"

namespace MC2Tiling {

// input index: the optional input gate comes after the inputs of the upstream operator (index 8),
// at the position it has in the operator prototypes and in the kernel parameter lists.
constexpr size_t INPUT_GATE_INDEX = 8;

// attribute indices: attributes can only be appended at the end, so that the upstream indices
// stay unchanged.
constexpr size_t ALLTOALLMATMUL_ATTR_HEADS_PER_RANK_INDEX = 14; // heads held by this rank (H_local)
constexpr size_t ALLTOALLMATMUL_ATTR_HEAD_DIM_INDEX = 15;       // dimension of one head (D)

} // namespace MC2Tiling

#endif // ALLTOALL_GATE_MATMUL_EXT_H
