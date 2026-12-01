/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cstddef>
#include <initializer_list>
#include <limits>

#include "exe_graph/runtime/shape.h"
#include "../op_kernel/qkv_projection_rmsnorm_rope_gate_common.h"

namespace qkvrg {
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

inline bool CheckShapes(const gert::Shape& x, const gert::Shape& weight, const gert::Shape& qGamma,
                        const gert::Shape& kGamma, const gert::Shape& rope, bool dynamic)
{
    if (x.GetDimNum() != 3) {
        return false;
    }
    const auto rows = x.GetDim(1);
    if (!(rows > 0 && rows <= std::numeric_limits<int32_t>::max()) && !(dynamic && rows == -1)) {
        return false;
    }
    return Matches(x, {1, rows, kHiddenSize}, dynamic)
        && Matches(weight, {kColumns, kHiddenSize}, dynamic)
        && Matches(qGamma, {kHeadDim}, dynamic)
        && Matches(kGamma, {kHeadDim}, dynamic)
        && Matches(rope, {rows, kHeadDim}, dynamic);
}
}  // namespace qkvrg
