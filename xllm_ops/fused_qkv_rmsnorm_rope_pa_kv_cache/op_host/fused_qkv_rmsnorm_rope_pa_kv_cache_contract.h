/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cstddef>
#include <initializer_list>
#include <limits>

#include "exe_graph/runtime/shape.h"
#include "../op_kernel/fused_qkv_rmsnorm_rope_pa_kv_cache_common.h"

namespace fqrr {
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

// The weight packs full 128-column heads: (qHeads + 2*kvHeads) * 128 columns.
// No gate columns in this variant.
inline bool DecodeHeads(int64_t columns, bool dynamic, HeadGeometry& heads)
{
    if (dynamic && columns == -1) {
        heads = {-1, -1};
        return true;
    }
    if (columns <= 0 || columns % kHeadDim != 0) {
        return false;
    }
    const auto totalHeads = columns / kHeadDim;
    if (totalHeads < 3) {
        return false;
    }
    // qHeads and kvHeads are passed via attributes; columns must be
    // consistent: columns == (qHeads + 2*kvHeads) * 128.
    // DecodeHeads only validates divisibility here; caller checks heads.
    heads = {-1, -1};
    return true;
}

inline bool CheckShapes(const gert::Shape& x, const gert::Shape& weight,
                        const gert::Shape& qGamma, const gert::Shape& kGamma,
                        const gert::Shape& cosSinCache, const gert::Shape& positions,
                        bool dynamic, HeadGeometry& heads)
{
    if (x.GetDimNum() != 3 || weight.GetDimNum() != 2) {
        return false;
    }
    const auto rows = x.GetDim(1);
    if (!(rows > 0 && rows <= std::numeric_limits<int32_t>::max()) && !(dynamic && rows == -1)) {
        return false;
    }
    const auto columns = weight.GetDim(0);
    // hiddenSize is dynamic (weight[1]); qGamma/kGamma are [headDim];
    // cosSinCache is [max_pos, ropeDim*2]; positions is [rows].
    return Matches(x, {1, rows, weight.GetDim(1)}, dynamic)
        && Matches(weight, {columns, weight.GetDim(1)}, dynamic)
        && Matches(qGamma, {kHeadDim}, dynamic)
        && Matches(kGamma, {kHeadDim}, dynamic)
        && cosSinCache.GetDimNum() == 2
        && (dynamic || (cosSinCache.GetDim(1) > 0 && cosSinCache.GetDim(1) <= kHeadDim * 2
                        && cosSinCache.GetDim(1) % 2 == 0))
        && Matches(positions, {rows}, dynamic)
        && DecodeHeads(columns, dynamic, heads);
}
}  // namespace fqrr