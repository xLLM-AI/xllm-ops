/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 校验专家权重、路由索引、槽位和缩放系数的类型及各维度之间的约束。

#pragma once

#include <cstddef>
#include <cstdint>

#include "../../common/mega_moe_ec_profile.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"

namespace ops::mega_moe_ec_experts {

constexpr size_t kWindow = 0;
constexpr size_t kIds = 2;
constexpr size_t kSharedW2 = 6;
constexpr size_t kBias = 10;
using ::mega_moe_ec::kHidden;

// Both keys use the same logical ND tensor descriptors. For weight_nz=1
// the caller supplies prepacked zN bytes with the same element count.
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
    if (shape.GetDim(i) != expected[i] &&
        !(dynamic && (shape.GetDim(i) == -1 ||
                      (expected[i] == -1 && shape.GetDim(i) > 0)))) {
      return false;
    }
  }
  return true;
}

inline bool Positive(int64_t value, uint64_t limit, bool dynamic) {
  return (dynamic && value == -1) || (value > 0 && uint64_t(value) <= limit);
}

// An unresolved dimension may be -1 during inference. Require concrete,
// consistent dimensions before tiling or computing any window byte offset.
inline bool CheckShapes(const gert::Shape* const* inputs, bool dynamic) {
  for (size_t i = 0; i < kNumInputs; ++i) {
    if (!inputs[i]) return false;
  }
  if (inputs[kWindow]->GetDimNum() != 1 || inputs[1]->GetDimNum() != 2 ||
      inputs[kIds]->GetDimNum() != 2 || inputs[kBias]->GetDimNum() != 2)
    return false;
  const auto rows = inputs[1]->GetDim(0);
  const auto local = inputs[kIds]->GetDim(0);
  const auto capacity = inputs[kIds]->GetDim(1);
  const auto valid = inputs[kBias]->GetDim(1);
  if (!Positive(inputs[kWindow]->GetDim(0), INT64_MAX, dynamic) ||
      !Positive(rows, ::mega_moe_ec::kMaxRows, dynamic) ||
      !Positive(local, ::mega_moe_ec::kExperts, dynamic) ||
      !Positive(capacity, UINT32_MAX, dynamic) ||
      !Positive(valid, UINT32_MAX, dynamic) ||
      (local > 0 && ::mega_moe_ec::kExperts % local != 0) ||
      (valid > 0 && capacity > valid))
    return false;
  if (local > 0 && valid > 0 && rows > 0) {
    const auto ep = ::mega_moe_ec::kExperts / local;
    if ((valid + ep - 1) / ep != rows) return false;
  }
  const auto shared = [&](int64_t width) {
    return Matches(*inputs[5], dynamic, 2 * width, kHidden) &&
           Matches(*inputs[kSharedW2], dynamic, kHidden, width);
  };
  return Matches(*inputs[1], dynamic, rows, kHidden) &&
         Matches(*inputs[3],
                 dynamic,
                 local,
                 2 * ::mega_moe_ec::kIntermediate,
                 kHidden) &&
         Matches(*inputs[4],
                 dynamic,
                 local,
                 kHidden,
                 ::mega_moe_ec::kIntermediate) &&
         (shared(::mega_moe_ec::kNarrowSharedWidth) ||
          shared(::mega_moe_ec::kMaxSharedWidth)) &&
         Matches(*inputs[7], dynamic, ::mega_moe_ec::kGateWidth, kHidden) &&
         Matches(*inputs[8], dynamic, rows, ::mega_moe_ec::kExperts) &&
         Matches(*inputs[9], dynamic, rows, ::mega_moe_ec::kExperts) &&
         Matches(*inputs[kBias], dynamic, 1, valid);
}

}  // namespace ops::mega_moe_ec_experts
