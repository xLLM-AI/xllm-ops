/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

#include <cstdint>

#include "joyo_moe_profile.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"

namespace ops::joyo_metadata {

// Both exchanges have one published matrix and one gathered matrix.
struct Contract {
  const char* name;
  ge::DataType dtype;
  int64_t inputRows;
  int64_t inputCols;
  int64_t outputRows;
  int64_t outputCols;

  bool Matches(const gert::Shape& shape,
               bool output,
               bool dynamic = false) const {
    const int64_t rows = output ? outputRows : inputRows;
    const int64_t cols = output ? outputCols : inputCols;
    return shape.GetDimNum() == 2 &&
           (shape.GetDim(0) == rows || (dynamic && shape.GetDim(0) == -1)) &&
           (shape.GetDim(1) == cols || (dynamic && shape.GetDim(1) == -1));
  }

  ge::graphStatus InferShape(gert::InferShapeContext* context) const {
    if (context == nullptr) {
      return ge::GRAPH_FAILED;
    }
    const auto* input = context->GetInputShape(0);
    auto* result = context->GetOutputShape(0);
    if (input == nullptr || result == nullptr ||
        !Matches(*input, false, true)) {
      return ge::GRAPH_FAILED;
    }
    result->SetDimNum(2);
    result->SetDim(0, outputRows);
    result->SetDim(1, outputCols);
    return ge::GRAPH_SUCCESS;
  }

  ge::graphStatus InferDataType(gert::InferDataTypeContext* context) const {
    if (context == nullptr || context->GetInputDataType(0) != dtype) {
      return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, dtype);
    return ge::GRAPH_SUCCESS;
  }

  bool CheckTensor(gert::TilingContext* context, bool output) const {
    const auto* desc =
        output ? context->GetOutputDesc(0) : context->GetInputDesc(0);
    const auto* shape =
        output ? context->GetOutputShape(0) : context->GetInputShape(0);
    return desc != nullptr && desc->GetDataType() == dtype &&
           desc->GetStorageFormat() == ge::FORMAT_ND && shape != nullptr &&
           Matches(shape->GetStorageShape(), output, output) &&
           Matches(shape->GetOriginShape(), output, output);
  }
};

constexpr Contract kSlots{"JoyoMoeSlots",
                          ge::DT_FLOAT,
                          ::joyo::kLocalExperts,
                          ::joyo::kPaddedTokens,
                          ::joyo::kExperts,
                          ::joyo::kSlotStride};
constexpr Contract kScores{"JoyoMoeScores",
                           ge::DT_BF16,
                           ::joyo::kRows,
                           ::joyo::kExperts,
                           ::joyo::kPaddedTokens,
                           ::joyo::kExperts};

}  // namespace ops::joyo_metadata
