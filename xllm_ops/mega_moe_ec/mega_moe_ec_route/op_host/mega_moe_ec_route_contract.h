/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 统一校验融合路由的输入形状及 EP 约束，推导专家侧和 token 所有者侧输出。

#pragma once

#include <cstddef>
#include <cstdint>

#include "../../common/mega_moe_ec_profile.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"

namespace ops::mega_moe_ec_route {

namespace ec = ::mega_moe_ec;
constexpr ge::DataType kInputs[] = {ge::DT_UINT8,
                                    ge::DT_BF16,
                                    ge::DT_BF16,
                                    ge::DT_FLOAT,
                                    ge::DT_INT64};
constexpr ge::DataType kOutputs[] = {ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT};
constexpr size_t kNumInputs = sizeof(kInputs) / sizeof(kInputs[0]);
constexpr size_t kNumOutputs = sizeof(kOutputs) / sizeof(kOutputs[0]);

struct Geometry {
  int64_t ep;
  int64_t rows;
  int64_t tokens;
  int64_t capacity;

  int64_t OutputRows(size_t index) const {
    return index == 0 ? ec::kExperts / ep : rows;
  }
  int64_t OutputCols(size_t index) const {
    return index == 0 ? capacity : ec::kExperts;
  }
};

inline bool Matches(const gert::Shape& shape,
                    int64_t rows,
                    int64_t cols,
                    bool dynamic) {
  return shape.GetDimNum() == 2 &&
         (shape.GetDim(0) == rows || (dynamic && shape.GetDim(0) == -1)) &&
         (shape.GetDim(1) == cols || (dynamic && shape.GetDim(1) == -1));
}

inline bool Resolve(const gert::Shape* const* inputs,
                    const gert::RuntimeAttrs* attrs,
                    bool dynamic,
                    Geometry& g) {
  const auto* ep =
      attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(1);
  if (ep == nullptr || *ep <= 0 || *ep > ec::kExperts ||
      ec::kExperts % *ep != 0) {
    return false;
  }
  for (size_t i = 0; i < kNumInputs; ++i) {
    if (inputs[i] == nullptr) return false;
  }
  if (inputs[0]->GetDimNum() != 1 || inputs[1]->GetDimNum() != 2 ||
      inputs[3]->GetDimNum() != 2 || inputs[4]->GetDimNum() != 1) {
    return false;
  }
  g = {*ep, inputs[1]->GetDim(0), inputs[3]->GetDim(1), inputs[4]->GetDim(0)};
  // Only shape inference may receive unresolved dimensions. Bound the
  // signed values before converting any dimension to a device index.
  const auto valid = [dynamic](int64_t value, int64_t limit) {
    return (dynamic && value == -1) || (value > 0 && value <= limit);
  };
  return valid(inputs[0]->GetDim(0), INT64_MAX) &&
         valid(g.rows, ec::kMaxRows) && valid(g.tokens, g.ep * ec::kMaxRows) &&
         valid(g.capacity, (1LL << 24) / (ec::kExperts / g.ep)) &&
         (g.tokens == -1 || g.capacity <= g.tokens) &&
         (g.tokens == -1 || g.rows == -1 ||
          g.rows == (g.tokens + g.ep - 1) / g.ep) &&
         Matches(*inputs[1], g.rows, ec::kHidden, dynamic) &&
         Matches(*inputs[2], ec::kExperts, ec::kHidden, dynamic) &&
         Matches(*inputs[3], 1, g.tokens, dynamic);
}

}  // namespace ops::mega_moe_ec_route
