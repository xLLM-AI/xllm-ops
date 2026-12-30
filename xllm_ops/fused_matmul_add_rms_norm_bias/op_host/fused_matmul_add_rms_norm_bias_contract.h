/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cstddef>
#include <initializer_list>
#include <limits>

#include "exe_graph/runtime/shape.h"
#include "../op_kernel/fused_matmul_add_rms_norm_bias_common.h"

namespace fmarb {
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

// x is [rows, hidden] (2D) or [batch, seq, hidden] (3D); rows is the flattened
// token count (batch * seq for 3D).
inline bool ResolveShape(const gert::Shape& x, bool dynamic, int64_t& rows, int64_t& hidden)
{
    const auto rank = x.GetDimNum();
    if (rank != 2 && rank != 3) {
        return false;
    }
    const auto limit = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (rank == 2) {
        const auto r = x.GetDim(0);
        const auto h = x.GetDim(1);
        if (dynamic && (r == -1 || h == -1)) {
            if ((r != -1 && (r <= 0 || r > limit))
                || (h != -1 && (h <= 0 || h > limit))) {
                return false;
            }
            rows = r;
            hidden = h;
            return true;
        }
        if (r <= 0 || r > limit || h <= 0 || h > limit) {
            return false;
        }
        rows = r;
        hidden = h;
        return true;
    }
    const auto batch = x.GetDim(0);
    const auto seq = x.GetDim(1);
    const auto h = x.GetDim(2);
    if (dynamic && (batch == -1 || seq == -1 || h == -1)) {
        if ((batch != -1 && (batch <= 0 || batch > limit))
            || (seq != -1 && (seq <= 0 || seq > limit))
            || (h != -1 && (h <= 0 || h > limit))) {
            return false;
        }
        if (batch == -1 || seq == -1) {
            rows = -1;
        } else if (batch > limit / seq) {
            return false;
        } else {
            rows = batch * seq;
        }
        hidden = h;
        return true;
    }
    if (batch <= 0 || seq <= 0 || h <= 0 || batch > limit || seq > limit
        || h > limit || batch > limit / seq) {
        return false;
    }
    rows = batch * seq;
    hidden = h;
    return true;
}

// Shapes:
//   x        [rows, hidden] or [batch, seq, hidden]
//   weight   [columns, hidden]
//   residual [rows, columns] or [batch, seq, columns] (matches x rank/leading dims)
//   gamma    [columns]
//   beta     [columns] (optional, may be null)
inline bool CheckShapes(const gert::Shape& x, const gert::Shape& weight,
                        const gert::Shape& residual, const gert::Shape& gamma,
                        const gert::Shape* beta, bool dynamic)
{
    if (weight.GetDimNum() != 2 || gamma.GetDimNum() != 1) {
        return false;
    }
    int64_t rows = 0;
    int64_t hidden = 0;
    if (!ResolveShape(x, dynamic, rows, hidden)) {
        return false;
    }
    const auto columns = weight.GetDim(0);
    if (!(columns > 0 && columns <= kMaxColumns) && !(dynamic && columns == -1)) {
        return false;
    }
    const bool residualOk = x.GetDimNum() == 2
        ? Matches(residual, {rows, columns}, dynamic)
        : Matches(residual, {x.GetDim(0), x.GetDim(1), columns}, dynamic);
    if (!Matches(weight, {columns, hidden}, dynamic)
        || !residualOk
        || !Matches(gamma, {columns}, dynamic)) {
        return false;
    }
    if (beta != nullptr && !Matches(*beta, {columns}, dynamic)) {
        return false;
    }
    return true;
}
}  // namespace fmarb
