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

// x is [batch, seq, hidden]; rows is the flattened token count batch * seq.
inline bool ResolveRows(const gert::Shape& x, bool dynamic, int64_t& rows)
{
    if (x.GetDimNum() != 3) {
        return false;
    }
    const auto batch = x.GetDim(0);
    const auto seq = x.GetDim(1);
    const auto limit = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (dynamic && (batch == -1 || seq == -1)) {
        if ((batch != -1 && (batch <= 0 || batch > limit))
            || (seq != -1 && (seq <= 0 || seq > limit))) {
            return false;
        }
        rows = -1;
        return true;
    }
    if (batch <= 0 || seq <= 0 || batch > limit || seq > limit || batch > limit / seq) {
        return false;
    }
    rows = batch * seq;
    return true;
}

inline bool CheckShapes(const gert::Shape& x, const gert::Shape& weight,
                        const gert::Shape& qGamma, const gert::Shape& kGamma,
                        const gert::Shape& cosSinCache, const gert::Shape& positions,
                        bool dynamic, HeadGeometry& heads)
{
    if (weight.GetDimNum() != 2) {
        return false;
    }
    int64_t rows = 0;
    if (!ResolveRows(x, dynamic, rows)) {
        return false;
    }
    const auto batch = x.GetDim(0);
    const auto seq = x.GetDim(1);
    const auto columns = weight.GetDim(0);
    // hiddenSize is dynamic (weight[1]); qGamma/kGamma are [headDim];
    // cosSinCache is [max_pos, ropeDim*2]; positions is [rows] or [batch, seq].
    return Matches(x, {batch, seq, weight.GetDim(1)}, dynamic)
        && Matches(weight, {columns, weight.GetDim(1)}, dynamic)
        && Matches(qGamma, {kHeadDim}, dynamic)
        && Matches(kGamma, {kHeadDim}, dynamic)
        && cosSinCache.GetDimNum() == 2
        && (dynamic || (cosSinCache.GetDim(1) > 0 && cosSinCache.GetDim(1) <= kHeadDim * 2
                        && cosSinCache.GetDim(1) % 2 == 0))
        && (Matches(positions, {rows}, dynamic)
            || Matches(positions, {batch, seq}, dynamic))
        && DecodeHeads(columns, dynamic, heads);
}
}  // namespace fqrr