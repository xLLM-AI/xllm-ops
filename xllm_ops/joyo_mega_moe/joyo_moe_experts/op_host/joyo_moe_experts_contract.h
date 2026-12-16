/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

#include <cstddef>
#include <cstdint>

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"

namespace ops::joyo_moe_experts {

constexpr size_t kWindow = 0;
constexpr size_t kSharedW2 = 6;
constexpr int64_t kRows = 15620;
constexpr int64_t kHidden = 6144;
constexpr int64_t kWindowBytes = 3LL << 30;

// Shape, layout and type describe the *physical* inputs to the ND OPP kernel.
// The direct launch also supports CATLASS zN weights in a separate binary.
constexpr ge::DataType kTypes[] = {ge::DT_UINT8,
                                   ge::DT_BF16,
                                   ge::DT_INT32,
                                   ge::DT_BF16,
                                   ge::DT_BF16,
                                   ge::DT_BF16,
                                   ge::DT_BF16,
                                   ge::DT_BF16,
                                   ge::DT_INT32,
                                   ge::DT_FLOAT,
                                   ge::DT_FLOAT};
constexpr size_t kNumInputs = sizeof(kTypes) / sizeof(kTypes[0]);

inline bool Matches(const gert::Shape& shape,
                    bool dynamic,
                    int64_t dim0,
                    int64_t dim1 = 0,
                    int64_t dim2 = 0) {
  const size_t rank = dim2 != 0 ? 3U : (dim1 != 0 ? 2U : 1U);
  if (shape.GetDimNum() != rank) {
    return false;
  }
  const int64_t expected[] = {dim0, dim1, dim2};
  for (size_t i = 0; i < rank; ++i) {
    if (shape.GetDim(i) != expected[i] && !(dynamic && shape.GetDim(i) == -1)) {
      return false;
    }
  }
  return true;
}

inline bool CheckShapes(const gert::Shape* const* inputs, bool dynamic) {
  for (size_t i = 0; i < kNumInputs; ++i) {
    if (inputs[i] == nullptr) {
      return false;
    }
  }
  const auto shared = [&](int64_t width) {
    return Matches(*inputs[5], dynamic, 2 * width, kHidden) &&
           Matches(*inputs[kSharedW2], dynamic, kHidden, width);
  };
  return Matches(*inputs[kWindow], dynamic, kWindowBytes) &&
         Matches(*inputs[1], dynamic, kRows, kHidden) &&
         Matches(*inputs[2], dynamic, 3, 31239) &&
         Matches(*inputs[3], dynamic, 3, 8192, kHidden) &&
         Matches(*inputs[4], dynamic, 3, kHidden, 4096) &&
         (shared(8192) || shared(16384)) &&
         Matches(*inputs[7], dynamic, 16, kHidden) &&
         Matches(*inputs[8], dynamic, kRows, 48) &&
         Matches(*inputs[9], dynamic, kRows, 48) &&
         Matches(*inputs[10], dynamic, 1, 249908);
}

}  // namespace ops::joyo_moe_experts
