/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

#include <cstdint>

#include "../../common/joyo_moe_profile.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"

namespace ops::joyo_router {

inline bool Matches(const gert::Shape& shape,
                    int64_t rows,
                    int64_t cols,
                    bool dynamic = false) {
  return shape.GetDimNum() == 2 &&
         (shape.GetDim(0) == rows || (dynamic && shape.GetDim(0) == -1)) &&
         (shape.GetDim(1) == cols || (dynamic && shape.GetDim(1) == -1));
}

}  // namespace ops::joyo_router
