/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

#include <cstddef>
#include <cstdint>

#include "../../common/joyo_moe_profile.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"

namespace ops::joyo_moe_experts {

constexpr size_t kWindow = 0;
constexpr size_t kIds = 2;
constexpr size_t kSharedW2 = 6;
constexpr size_t kBias = 10;
using ::joyo::kHidden;
using ::joyo::kRows;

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

// Inference may leave either dimension unknown. At tiling time both must
// resolve and fit the compiled profile before conversion to uint32_t.
inline bool MatchesMatrix(const gert::Shape& shape,
                          bool dynamic,
                          int64_t rows,
                          int64_t minCols,
                          int64_t maxCols) {
  if (shape.GetDimNum() != 2) return false;
  const int64_t cols = shape.GetDim(1);
  return (shape.GetDim(0) == rows || (dynamic && shape.GetDim(0) == -1)) &&
         ((cols >= minCols && cols <= maxCols) || (dynamic && cols == -1));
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
  return Matches(*inputs[kWindow], dynamic, ::joyo::kWindowBytes) &&
         Matches(*inputs[1], dynamic, kRows, kHidden) &&
         MatchesMatrix(*inputs[kIds],
                       dynamic,
                       ::joyo::kLocalExperts,
                       2,
                       ::joyo::kMaxCapacity) &&
         Matches(*inputs[3],
                 dynamic,
                 ::joyo::kLocalExperts,
                 2 * ::joyo::kIntermediate,
                 kHidden) &&
         Matches(*inputs[4],
                 dynamic,
                 ::joyo::kLocalExperts,
                 kHidden,
                 ::joyo::kIntermediate) &&
         (shared(::joyo::kNarrowSharedWidth) ||
          shared(::joyo::kMaxSharedWidth)) &&
         Matches(*inputs[7], dynamic, ::joyo::kGateWidth, kHidden) &&
         Matches(*inputs[8], dynamic, kRows, ::joyo::kExperts) &&
         Matches(*inputs[9], dynamic, kRows, ::joyo::kExperts) &&
         MatchesMatrix(*inputs[kBias],
                       dynamic,
                       1,
                       ::joyo::kPaddedTokens - ::joyo::kEpSize + 1,
                       ::joyo::kPaddedTokens);
}

}  // namespace ops::joyo_moe_experts
