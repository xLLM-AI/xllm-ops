/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cstddef>
#include <initializer_list>
#include <limits>

#include "exe_graph/runtime/shape.h"
#include "../op_kernel/qkv_projection_rmsnorm_rope_gate_common.h"

namespace qkvrg {
struct HeadGeometry {
    int32_t qHeads;
    int32_t kvHeads;
};

inline bool Matches(const gert::Shape& shape, std::initializer_list<int64_t> dims, bool dynamic)
{
    if (shape.GetDimNum() != dims.size()) {
        return false;
    }
    std::size_t index = 0;
    for (const auto expected : dims) {
        const auto actual = shape.GetDim(index++);
        if (actual != expected && !(dynamic && (actual == -1 || expected == -1))) {
            return false;
        }
    }
    return true;
}

inline bool DecodeHeads(int64_t columns, bool dynamic, HeadGeometry& heads)
{
    if (dynamic && columns == -1) {
        heads = {-1, -1};
        return true;
    }
    if (columns <= 0) {
        return false;
    }

    // The weight packs full 128-column heads, then one gate value per Q
    // head. The gates fit in one tile, so the remainder encodes Q heads.
    const auto qHeads = columns % kHeadDim;
    const auto kvColumnsInHeads = columns / kHeadDim - qHeads;
    const auto kvHeads = kvColumnsInHeads / 2;
    // Each output row stride is encoded in 32-byte blocks in a uint16_t.
    constexpr int64_t maxKvHeads = std::numeric_limits<uint16_t>::max() / (kHeadDim * 2 / 32) + 1;
    if (qHeads == 0 || kvHeads <= 0 || kvColumnsInHeads % 2 != 0 || kvHeads > maxKvHeads) {
        return false;
    }
    heads = {static_cast<int32_t>(qHeads), static_cast<int32_t>(kvHeads)};
    return true;
}

// A5 nZ copies encode the gap between K slabs in a 16-bit count of
// 32-byte blocks. Each slab stores one block per padded BF16 column.
inline bool FitsNzStride(int64_t columns) {
  return columns > 0 &&
         columns <= (std::numeric_limits<uint16_t>::max() / 16) * 16;
}

inline bool CheckShapes(const gert::Shape& x, const gert::Shape& weight, const gert::Shape& qGamma,
                        const gert::Shape& kGamma, const gert::Shape& rope, bool dynamic, HeadGeometry& heads)
{
    if (x.GetDimNum() != 3 || weight.GetDimNum() != 2) {
        return false;
    }
    const auto rows = x.GetDim(1);
    if (!(rows > 0 && rows <= std::numeric_limits<int32_t>::max()) && !(dynamic && rows == -1)) {
        return false;
    }
    const auto columns = weight.GetDim(0);
    return Matches(x, {1, rows, kHiddenSize}, dynamic)
        && Matches(weight, {columns, kHiddenSize}, dynamic)
        && Matches(qGamma, {kHeadDim}, dynamic)
        && Matches(kGamma, {kHeadDim}, dynamic)
        && Matches(rope, {rows, kHeadDim}, dynamic)
        && DecodeHeads(columns, dynamic, heads);
}
}  // namespace qkvrg
