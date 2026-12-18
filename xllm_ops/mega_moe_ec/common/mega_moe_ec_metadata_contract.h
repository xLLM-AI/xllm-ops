/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 统一校验分数和槽位的形状、类型与 EP 规模，推导输出维度和传输长度。

#pragma once

#include <cstdint>

#include "mega_moe_ec_profile.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"

namespace ops::mega_moe_ec_metadata {

// The same input contract is used by shape inference and concrete tiling.
// extent is a score shard's row count or one padded owner slice of slots.
struct Geometry {
  int64_t epSize;
  int64_t extent;
  int64_t outputRows;
  int64_t outputCols;

  bool MatchesOutput(const gert::Shape& shape) const {
    return shape.GetDimNum() == 2 &&
           (shape.GetDim(0) == outputRows || shape.GetDim(0) == -1) &&
           (shape.GetDim(1) == outputCols || shape.GetDim(1) == -1);
  }
};

struct Contract {
  const char* name;
  ge::DataType dtype;
  bool slots;

  bool Resolve(const gert::Shape& input,
               const gert::RuntimeAttrs* attrs,
               bool dynamic,
               Geometry& geometry) const {
    if (input.GetDimNum() != 2) return false;
    const int64_t rows = input.GetDim(0), cols = input.GetDim(1);
    constexpr int64_t experts = ::mega_moe_ec::kExperts;
    if (!slots) {
      // Scores are concatenated in rank order.
      const auto* ep =
          attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(1);
      if (ep == nullptr || *ep <= 0 || *ep > experts ||
          !::mega_moe_ec::SupportsEp(static_cast<uint32_t>(*ep)) ||
          (cols != experts && !(dynamic && cols == -1)) ||
          ((rows <= 0 || rows > ::mega_moe_ec::kMaxRows) &&
           !(dynamic && rows == -1))) {
        return false;
      }
      geometry = {*ep, rows, rows == -1 ? -1 : rows * *ep, experts};
      return true;
    }

    // Each local expert publishes one aligned slice for every token owner.
    if (!(dynamic && cols == -1) &&
        (cols <= 0 || cols > experts * ::mega_moe_ec::kMaxRows ||
         cols % ::mega_moe_ec::kSlotAlignment != 0))
      return false;
    if (dynamic && rows == -1) {
      geometry = {-1, -1, experts, -1};
      return true;
    }
    if (rows <= 0 || rows > experts || experts % rows != 0) return false;
    const int64_t ep = experts / rows;
    if (!::mega_moe_ec::SupportsEp(static_cast<uint32_t>(ep))) return false;
    if (dynamic && cols == -1) {
      geometry = {ep, -1, experts, -1};
      return true;
    }
    if (cols % ep != 0 || cols / ep > ::mega_moe_ec::kMaxRows ||
        (cols / ep) % ::mega_moe_ec::kSlotAlignment != 0)
      return false;
    geometry = {ep, cols / ep, experts, cols / ep};
    return true;
  }

  ge::graphStatus InferShape(gert::InferShapeContext* context) const {
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* input = context->GetInputShape(0);
    auto* result = context->GetOutputShape(0);
    Geometry geometry{};
    if (input == nullptr || result == nullptr ||
        !Resolve(*input, context->GetAttrs(), true, geometry)) {
      return ge::GRAPH_FAILED;
    }
    result->SetDimNum(2);
    result->SetDim(0, geometry.outputRows);
    result->SetDim(1, geometry.outputCols);
    return ge::GRAPH_SUCCESS;
  }

  ge::graphStatus InferDataType(gert::InferDataTypeContext* context) const {
    if (context == nullptr || context->GetInputDataType(0) != dtype) {
      return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, dtype);
    return ge::GRAPH_SUCCESS;
  }
};

constexpr Contract kSlots{"MegaMoeEcSlots", ge::DT_FLOAT, true};
constexpr Contract kScores{"MegaMoeEcScores", ge::DT_BF16, false};

}  // namespace ops::mega_moe_ec_metadata
