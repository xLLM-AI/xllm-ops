/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

#include <algorithm>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace ecr_statistics {

constexpr size_t kInputProb = 0;
constexpr size_t kInputTauVal = 1;
constexpr size_t kInputTauIdx = 2;
constexpr size_t kInputCount = 3;
constexpr size_t kOutputSums = 0;
constexpr size_t kOutputCnts = 1;
constexpr size_t kOutputCount = 2;
constexpr size_t kAttrSeqLengths = 0;
constexpr int64_t kMaxExpertCount = 64;
constexpr uint32_t kMaxSequenceCount = 32;
constexpr int64_t kMaxSequenceLength = 2097152;
constexpr uint32_t kTokenTile = 512;

struct Contract {
  int64_t e = -1;
  int64_t s = -1;
  uint32_t b = 1;
  uint32_t total_tasks = 0;
  uint32_t seq_base[kMaxSequenceCount] = {};
  uint32_t seq_len[kMaxSequenceCount] = {};
  uint32_t task_base[kMaxSequenceCount] = {};
  // First failed contract check, formatted for the tiling error log.
  char error[256] = {};
};

inline ge::DataType InputType(size_t index) {
  return index == kInputTauIdx ? ge::DT_INT32 : ge::DT_FLOAT;
}

inline ge::DataType OutputType(size_t index) {
  (void)index;
  return ge::DT_FLOAT;
}

inline bool UnknownRank(const gert::Shape& shape) {
  return shape.GetDimNum() == 1 && shape.GetDim(0) == -2;
}

// `first`/`second` may be -1 to accept any extent on that axis.
inline bool Matches(const gert::Shape& shape,
                    int64_t first,
                    int64_t second,
                    bool vector,
                    bool dynamic) {
  if (UnknownRank(shape)) {
    return dynamic;
  }
  if (shape.GetDimNum() != (vector ? 1U : 2U)) {
    return false;
  }
  const int64_t expected[2] = {first, second};
  for (size_t i = 0; i < shape.GetDimNum(); ++i) {
    const int64_t dim = shape.GetDim(i);
    if (dim < -1 || (!dynamic && dim < 0)) {
      return false;
    }
    if (dim >= 0 && expected[i] >= 0 && dim != expected[i]) {
      return false;
    }
  }
  return true;
}

inline std::string ShapeText(const gert::Shape& shape) {
  std::string text = "[";
  for (size_t i = 0; i < shape.GetDimNum(); ++i) {
    if (i != 0) {
      text += ", ";
    }
    text += std::to_string(shape.GetDim(i));
  }
  text += "]";
  return text;
}

inline bool Fail(Contract& contract, const char* format, ...) {
  va_list args;
  va_start(args, format);
  std::vsnprintf(contract.error, sizeof(contract.error), format, args);
  va_end(args);
  return false;
}

template <typename Context>
inline bool BuildContract(Context* ctx,
                          const gert::Shape& prob,
                          const gert::Shape* tau_val,
                          const gert::Shape* tau_idx,
                          bool dynamic,
                          Contract& contract) {
  if (ctx == nullptr || tau_val == nullptr || tau_idx == nullptr) {
    return Fail(contract, "tiling context or threshold tensor shape is null");
  }
  if (UnknownRank(prob)) {
    if (!dynamic) {
      return Fail(contract,
                  "input 'prob' has unknown rank; tiling requires a concrete "
                  "[E, S] shape");
    }
  } else {
    if (prob.GetDimNum() != 2) {
      return Fail(contract, "input 'prob' must be 2-D [E, S], got %s",
                  ShapeText(prob).c_str());
    }
    contract.e = prob.GetDim(0);
    contract.s = prob.GetDim(1);
    if (contract.e < -1 || contract.s < -1) {
      return Fail(contract, "input 'prob' has invalid dims %s",
                  ShapeText(prob).c_str());
    }
    if (contract.e == 0 || contract.e > kMaxExpertCount) {
      return Fail(contract,
                  "input 'prob' dim0 (expert count E) must be in [1, %lld], "
                  "got %lld",
                  static_cast<long long>(kMaxExpertCount),
                  static_cast<long long>(contract.e));
    }
    if (contract.s > INT32_MAX) {
      return Fail(contract,
                  "input 'prob' dim1 (token count S) must be in [0, %lld], "
                  "got %lld",
                  static_cast<long long>(INT32_MAX),
                  static_cast<long long>(contract.s));
    }
    if (!dynamic && (contract.e < 1 || contract.s < 0)) {
      return Fail(contract,
                  "input 'prob' dims must be concrete at tiling, got %s",
                  ShapeText(prob).c_str());
    }
  }

  const auto* attrs = ctx->GetAttrs();
  const auto* lengths =
      attrs == nullptr ? nullptr : attrs->GetListInt(kAttrSeqLengths);
  const size_t count = lengths == nullptr ? 0 : lengths->GetSize();
  if (count > kMaxSequenceCount) {
    return Fail(contract,
                "attr 'seq_lengths' has %zu entries, at most %u are supported",
                count, static_cast<unsigned>(kMaxSequenceCount));
  }

  contract.b = count > 1 ? static_cast<uint32_t>(count) : 1U;
  if (!Matches(*tau_val, contract.e, static_cast<int64_t>(contract.b), false,
               dynamic)) {
    return Fail(contract, "input 'tau_val' must be [E=%lld, B=%u], got %s",
                static_cast<long long>(contract.e),
                static_cast<unsigned>(contract.b),
                ShapeText(*tau_val).c_str());
  }
  if (!Matches(*tau_idx, contract.e, static_cast<int64_t>(contract.b), false,
               dynamic)) {
    return Fail(contract, "input 'tau_idx' must be [E=%lld, B=%u], got %s",
                static_cast<long long>(contract.e),
                static_cast<unsigned>(contract.b),
                ShapeText(*tau_idx).c_str());
  }
  if (count <= 1 && contract.s < 0) {
    return dynamic;
  }
  const int64_t* values = count > 1 ? lengths->GetData() : nullptr;
  if (count > 1 && values == nullptr) {
    return Fail(contract, "attr 'seq_lengths' data is null");
  }
  uint64_t base = 0;
  uint64_t tasks = 0;
  for (uint32_t sample = 0; sample < contract.b; ++sample) {
    const int64_t len = count > 1 ? values[sample] : contract.s;
    if (len < 0) {
      return Fail(contract,
                  "attr 'seq_lengths[%u]' must be non-negative, got %lld",
                  static_cast<unsigned>(sample),
                  static_cast<long long>(len));
    }
    if (len > kMaxSequenceLength) {
      return Fail(contract,
                  "attr 'seq_lengths[%u]'=%lld exceeds the supported maximum "
                  "%lld",
                  static_cast<unsigned>(sample), static_cast<long long>(len),
                  static_cast<long long>(kMaxSequenceLength));
    }
    const uint64_t tiles =
        (static_cast<uint64_t>(len) + kTokenTile - 1) / kTokenTile;
    contract.seq_base[sample] = static_cast<uint32_t>(base);
    contract.seq_len[sample] = static_cast<uint32_t>(len);
    contract.task_base[sample] = static_cast<uint32_t>(tasks);
    base += static_cast<uint64_t>(len);
    tasks += tiles;
    if (base > INT32_MAX) {
      return Fail(contract,
                  "sum of seq_lengths exceeds the supported maximum %lld",
                  static_cast<long long>(INT32_MAX));
    }
    if (tasks > UINT32_MAX) {
      return Fail(contract, "derived task count exceeds the supported maximum");
    }
  }
  if (contract.s >= 0 && base != static_cast<uint64_t>(contract.s)) {
    return Fail(contract,
                "sum of seq_lengths (%llu) must equal input 'prob' dim1 "
                "(S=%lld)",
                static_cast<unsigned long long>(base),
                static_cast<long long>(contract.s));
  }
  contract.total_tasks = static_cast<uint32_t>(tasks);
  return true;
}

}  // namespace ecr_statistics
}  // namespace ops
