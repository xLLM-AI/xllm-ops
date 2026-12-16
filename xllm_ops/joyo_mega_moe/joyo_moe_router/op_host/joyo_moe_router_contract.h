/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

#include <cstdint>

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"

namespace ops::joyo_router {

constexpr int64_t kRanks = 16;
constexpr int64_t kRows = 15620;
constexpr int64_t kHidden = 6144;
constexpr int64_t kExperts = 48;

inline bool Matches(const gert::Shape& shape,
                    int64_t rows,
                    int64_t cols,
                    bool dynamic = false) {
  return shape.GetDimNum() == 2 &&
         (shape.GetDim(0) == rows || (dynamic && shape.GetDim(0) == -1)) &&
         (shape.GetDim(1) == cols || (dynamic && shape.GetDim(1) == -1));
}

}  // namespace ops::joyo_router
