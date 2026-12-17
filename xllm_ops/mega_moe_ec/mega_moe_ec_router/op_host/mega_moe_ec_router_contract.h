/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 校验路由输入和权重的矩阵维度，限制行数以避免设备端索引溢出。

#pragma once

#include <cstdint>

#include "../../common/mega_moe_ec_profile.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"

namespace ops::mega_moe_ec_router {

// Propagate an unknown M only during inference. Tiling needs a concrete
// row count whose product with the hidden dimension fits device indexing.
inline int64_t InputRows(const gert::Shape& shape) {
  if (shape.GetDimNum() != 2) return 0;
  const int64_t rows = shape.GetDim(0);
  return rows == -1 || (rows > 0 && rows <= ::mega_moe_ec::kMaxRows) ? rows : 0;
}

inline bool Matches(const gert::Shape& shape,
                    int64_t rows,
                    int64_t cols,
                    bool dynamic = false) {
  return shape.GetDimNum() == 2 &&
         (shape.GetDim(0) == rows || (dynamic && shape.GetDim(0) == -1)) &&
         (shape.GetDim(1) == cols || (dynamic && shape.GetDim(1) == -1));
}

}  // namespace ops::mega_moe_ec_router
