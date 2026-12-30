/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <limits>

#include "../op_kernel/qkv_part_rmsnorm_rope_common.h"
#include "exe_graph/runtime/shape.h"

namespace qkvpart {
inline bool CheckShapes(const gert::Shape& x,
                        const gert::Shape& weight,
                        const gert::Shape& gamma,
                        const gert::Shape& rope,
                        int64_t part,
                        bool dynamic) {
  if (part < kPartQ || part > kPartGate) {
    return false;
  }
  if (x.GetDimNum() != 3 || weight.GetDimNum() != 2) {
    return false;
  }
  const auto rows = x.GetDim(1);
  const auto nCols = weight.GetDim(0);
  const bool rowsOk =
      (rows > 0 && rows <= std::numeric_limits<int32_t>::max()) ||
      (dynamic && rows == -1);
  const bool colsOk =
      (nCols > 0 && nCols <= std::numeric_limits<int32_t>::max()) ||
      (dynamic && nCols == -1);
  if (!rowsOk || !colsOk) {
    return false;
  }
  const auto hidden = x.GetDim(2);
  const bool hiddenOk =
      (hidden > 0 && hidden % kTileK == 0 && hidden <= kHiddenSize) ||
      (dynamic && hidden == -1);
  const bool xOk = x.GetDim(0) == 1 && hiddenOk;
  const bool wOk = weight.GetDim(1) == hidden ||
                   (dynamic && (weight.GetDim(1) == -1 || hidden == -1));
  const bool gammaOk =
      gamma.GetDimNum() == 1 &&
      (gamma.GetDim(0) == kHeadDim || (dynamic && gamma.GetDim(0) == -1));
  const bool ropeOk =
      rope.GetDimNum() == 2 &&
      (rope.GetDim(0) == rows ||
       (dynamic && (rope.GetDim(0) == -1 || rows == -1))) &&
      (rope.GetDim(1) == kHeadDim || (dynamic && rope.GetDim(1) == -1));
  if (!xOk || !wOk || !gammaOk || !ropeOk) {
    return false;
  }
  if (dynamic && nCols == -1) {
    return true;
  }
  if (part == kPartGate) {
    return nCols > 0 && nCols <= kTileN;
  }
  return nCols % kHeadDim == 0 && nCols / kHeadDim <= kMaxHeads;
}
}  // namespace qkvpart
