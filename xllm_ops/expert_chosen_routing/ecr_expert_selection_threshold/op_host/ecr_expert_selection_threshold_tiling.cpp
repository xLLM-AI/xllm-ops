/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "ecr_expert_selection_threshold_tiling.h"

#include <algorithm>
#include <cstdint>
#include <string>

#include "ecr_expert_selection_threshold_contract.h"
#include "err/ops_err.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

constexpr const char* kOpName = "EcrExpertSelectionThreshold";

const char* DtypeName(ge::DataType type) {
  if (type == ge::DT_FLOAT) {
    return "float32";
  }
  if (type == ge::DT_INT32) {
    return "int32";
  }
  return "unsupported";
}

ge::graphStatus CheckTensor(gert::TilingContext* context,
                            size_t index,
                            bool is_output,
                            const char* name,
                            ge::DataType expected_dtype,
                            int64_t first,
                            int64_t second,
                            bool vector) {
  const auto* desc =
      is_output ? context->GetOutputDesc(index) : context->GetInputDesc(index);
  const auto* shape =
      is_output ? context->GetOutputShape(index) : context->GetInputShape(index);
  const char* kind = is_output ? "output" : "input";
  if (desc == nullptr || shape == nullptr) {
    OP_LOGE(kOpName, "%s '%s' desc or shape is null", kind, name);
    return ge::GRAPH_FAILED;
  }
  if (desc->GetDataType() != expected_dtype) {
    OP_LOGE(kOpName,
            "%s '%s' dtype must be %s, got %s (%d); only float32/int32 are "
            "supported",
            kind, name, DtypeName(expected_dtype),
            DtypeName(desc->GetDataType()),
            static_cast<int32_t>(desc->GetDataType()));
    return ge::GRAPH_FAILED;
  }
  if (desc->GetStorageFormat() != ge::FORMAT_ND) {
    OP_LOGE(kOpName, "%s '%s' format must be ND, got %d", kind, name,
            static_cast<int32_t>(desc->GetStorageFormat()));
    return ge::GRAPH_FAILED;
  }
  const gert::Shape& actual = shape->GetOriginShape();
  // Outputs may still be partially dynamic here; inputs must be concrete.
  if (!ops::ecr_threshold::Matches(actual, first, second, vector, is_output)) {
    const std::string expected =
        vector ? "[" + std::to_string(first) + "]"
               : "[" + std::to_string(first) + ", " + std::to_string(second) +
                     "]";
    OP_LOGE(kOpName, "%s '%s' shape mismatch: expected %s, got %s", kind, name,
            expected.c_str(),
            ops::ecr_threshold::ShapeText(actual).c_str());
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckTensors(gert::TilingContext* context,
                             const ops::ecr_threshold::Contract& contract) {
  if (CheckTensor(context, ops::ecr_threshold::kInputProb, false, "prob",
                  ops::ecr_threshold::InputType(
                      ops::ecr_threshold::kInputProb),
                  contract.e, contract.s, false) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  const struct {
    const char* name;
    ge::DataType dtype;
  } outputs[] = {
      {"tau_val", ge::DT_FLOAT},
      {"tau_idx", ge::DT_INT32},
      {"n_gt", ge::DT_INT32},
  };
  for (size_t i = 0; i < ops::ecr_threshold::kOutputCount; ++i) {
    if (CheckTensor(context, i, true, outputs[i].name, outputs[i].dtype,
                    contract.e, static_cast<int64_t>(contract.b),
                    false) != ge::GRAPH_SUCCESS) {
      return ge::GRAPH_FAILED;
    }
  }
  return ge::GRAPH_SUCCESS;
}

}  // namespace

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
  if (context == nullptr || context->GetPlatformInfo() == nullptr) {
    OP_LOGE(kOpName, "tiling context or platform info is null");
    return ge::GRAPH_FAILED;
  }
  const auto* prob_shape =
      context->GetInputShape(ops::ecr_threshold::kInputProb);
  if (prob_shape == nullptr) {
    OP_LOGE(kOpName, "input 'prob' shape is null");
    return ge::GRAPH_FAILED;
  }
  ops::ecr_threshold::Contract contract;
  if (!ops::ecr_threshold::BuildContract(
          context, prob_shape->GetOriginShape(), false, contract)) {
    OP_LOGE(kOpName, "unsupported input: %s",
            contract.error[0] == '\0' ? "unknown contract error"
                                      : contract.error);
    return ge::GRAPH_FAILED;
  }
  if (CheckTensors(context, contract) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  EcrExpertSelectionThresholdTilingData tiling;
  tiling.set_s(static_cast<uint32_t>(contract.s));
  tiling.set_e(static_cast<uint32_t>(contract.e));
  tiling.set_b(contract.b);
  tiling.set_seq_base(contract.seq_base);
  tiling.set_seq_len(contract.seq_len);
  tiling.set_seq_k(contract.seq_k);

  auto* raw_tiling = context->GetRawTilingData();
  if (raw_tiling == nullptr || raw_tiling->GetData() == nullptr ||
      raw_tiling->GetCapacity() < tiling.GetDataSize()) {
    OP_LOGE(kOpName, "raw tiling buffer is null or too small");
    return ge::GRAPH_FAILED;
  }
  tiling.SaveToBuffer(raw_tiling->GetData(), raw_tiling->GetCapacity());
  raw_tiling->SetDataSize(tiling.GetDataSize());

  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  const int64_t tasks = contract.e * static_cast<int64_t>(contract.b);
  const int64_t cores = static_cast<int64_t>(platform.GetCoreNumAiv());
  const int64_t block_dim =
      std::max<int64_t>(1, std::min<int64_t>(cores, tasks));
  context->SetBlockDim(static_cast<uint32_t>(block_dim));
  context->SetTilingKey(0);

  size_t* workspace = context->GetWorkspaceSizes(1);
  if (workspace == nullptr) {
    OP_LOGE(kOpName, "workspace size buffer is null");
    return ge::GRAPH_FAILED;
  }
  workspace[0] = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(EcrExpertSelectionThreshold).Tiling(TilingFunc);
}  // namespace optiling
