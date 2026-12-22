/* Copyright 2026 The xLLM Authors.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
https://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software distributed
under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
CONDITIONS OF ANY KIND, either express or implied.
*/
// Shape and dtype inference of AlltoallGateMatmul and AlltoallGateMatmulRmsnormGateAdd. The aclnn
// path never calls them (the caller passes every output tensor), so they are checked here against
// the prototype library of the installed operator package. No NPU is used.
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "base/context_builder/op_infer_shape_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"

namespace {

constexpr const char* kBaseOp = "AlltoallGateMatmul";
constexpr const char* kTailOp = "AlltoallGateMatmulRmsnormGateAdd";
constexpr size_t kBaseInputs = 9;   // x1, x2, bias, x1_scale, x2_scale, comm_scale, x1_offset, x2_offset, gate
constexpr size_t kBaseOutputs = 2;  // y, all2all_out
constexpr size_t kTailInputs = 16;  // the inputs of the base operator, then residual .. ids
constexpr size_t kTailOutputs = 4;  // y, all2all_out, h, ffn_in
constexpr int64_t kWorldSize = 16;
// x1_quant_mode / x2_quant_mode of the one quantized case the dtype inference accepts.
constexpr int64_t kPerTokenQuantMode = 7;
constexpr int64_t kPerChannelQuantMode = 2;

// The dtype inference functions of the operator package: the prototype library named by
// XLLM_OPS_PROTO_LIBRARY, or the installed package when the variable is not set.
const gert::OpImplKernelRegistry::OpImplFunctionsV2* LoadFunctions(gert::OpImplSpaceRegistryV2& registry,
                                                                   const char* op_type) {
  static bool loaded = false;
  if (!loaded) {
    const char* override_library = std::getenv("XLLM_OPS_PROTO_LIBRARY");
    const std::string library =
        override_library != nullptr ? override_library : XLLM_OPS_PROTO_LIBRARY;
    assert(std::filesystem::is_regular_file(library));
    const gert::OppSoDesc package({ge::AscendString(library.c_str())}, ge::AscendString("infer_test"));
    assert(registry.AddSoToRegistry(package) == ge::GRAPH_SUCCESS);
    loaded = true;
  }
  const auto* functions = registry.GetOpImpl(op_type);
  assert(functions != nullptr);
  assert(functions->infer_shape != nullptr);
  assert(functions->infer_datatype != nullptr);
  return functions;
}

// Appends the attributes of both prototypes in prototype order. The normalization operator has one
// more, epsilon, which neither inference reads. `y_dtype` is DT_UNDEFINED when it is left at its
// default.
template <typename Builder>
void AppendAttrs(Builder& builder, int64_t y_dtype, int64_t x1_quant_mode, int64_t x2_quant_mode,
                 bool all2all_out_flag) {
  const int64_t undefined = static_cast<int64_t>(ge::DT_UNDEFINED);
  builder.AppendAttr(ge::AscendString("group"))   // 0
      .AppendAttr(kWorldSize)                     // 1 world_size
      .AppendAttr(std::vector<int64_t>{-2, -1})   // 2 all2all_axes
      .AppendAttr(y_dtype)                        // 3
      .AppendAttr(x1_quant_mode)                  // 4
      .AppendAttr(x2_quant_mode)                  // 5
      .AppendAttr(int64_t{0})                     // 6 comm_quant_mode
      .AppendAttr(undefined)                      // 7 x1_quant_dtype
      .AppendAttr(undefined)                      // 8 comm_quant_dtype
      .AppendAttr(false)                          // 9 transpose_x1
      .AppendAttr(false)                          // 10 transpose_x2
      .AppendAttr(int64_t{0})                     // 11 group_size
      .AppendAttr(ge::AscendString("ai_cpu"))     // 12 comm_mode
      .AppendAttr(all2all_out_flag)               // 13 alltoall_out_flag
      .AppendAttr(int64_t{0})                     // 14 heads_per_rank
      .AppendAttr(int64_t{0});                    // 15 head_dim
}

// Runs the dtype inference with every input of dtype `x1_dtype`. Returns the status and, when it is
// GRAPH_SUCCESS, the inferred dtype of every output.
std::pair<ge::graphStatus, std::vector<ge::DataType>> InferDtypes(
    const gert::OpImplKernelRegistry::OpImplFunctionsV2* functions, const char* op_type, size_t input_count,
    size_t output_count, ge::DataType x1_dtype, int64_t y_dtype, int64_t x1_quant_mode,
    int64_t x2_quant_mode) {
  gert::OpInferDataTypeContextBuilder builder;
  builder.OpType(ge::AscendString(op_type))
      .OpName(ge::AscendString("infer_test"))
      .IONum(input_count, output_count);
  for (size_t index = 0; index < input_count; ++index) {
    builder.InputTensorDesc(index, x1_dtype, ge::FORMAT_ND, ge::FORMAT_ND);
  }
  for (size_t index = 0; index < output_count; ++index) {
    builder.OutputTensorDesc(index, ge::FORMAT_ND, ge::FORMAT_ND);
  }
  AppendAttrs(builder, y_dtype, x1_quant_mode, x2_quant_mode, true);
  auto holder = builder.Build();
  auto* context = holder.GetContext();
  assert(context != nullptr);
  const ge::graphStatus status = functions->infer_datatype(context);
  std::vector<ge::DataType> outputs;
  if (status == ge::GRAPH_SUCCESS) {
    for (size_t index = 0; index < output_count; ++index) {
      outputs.push_back(context->GetOutputDataType(index));
    }
  }
  return {status, outputs};
}

// Runs the shape inference for x1 of [64, 128] on every rank and x2 of [128 * 16, 256], i.e. the
// usual all-to-all matmul with k1 = k2 / world_size. Returns the status and, when it is
// GRAPH_SUCCESS, the inferred shape of every output.
std::pair<ge::graphStatus, std::vector<gert::Shape>> InferShapes(
    const gert::OpImplKernelRegistry::OpImplFunctionsV2* functions, const char* op_type, size_t input_count,
    size_t output_count, bool all2all_out_flag) {
  std::vector<gert::Tensor> inputs(input_count);
  std::vector<gert::Tensor*> input_pointers;
  const std::vector<gert::Shape> shapes = {gert::Shape({64, 128}), gert::Shape({128 * kWorldSize, 256})};
  for (size_t index = 0; index < input_count; ++index) {
    inputs[index].SetDataType(ge::DT_BF16);
    inputs[index].SetOriginFormat(ge::FORMAT_ND);
    inputs[index].SetStorageFormat(ge::FORMAT_ND);
    const gert::Shape& shape = index < shapes.size() ? shapes[index] : gert::Shape({});
    inputs[index].MutableOriginShape() = shape;
    inputs[index].MutableStorageShape() = shape;
    input_pointers.push_back(&inputs[index]);
  }
  gert::OpInferShapeContextBuilder builder;
  builder.OpType(ge::AscendString(op_type))
      .OpName(ge::AscendString("infer_test"))
      .IONum(input_count, output_count)
      .InputTensors(input_pointers);
  for (size_t index = 0; index < output_count; ++index) {
    builder.OutputTensorDesc(index, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND);
  }
  AppendAttrs(builder, static_cast<int64_t>(ge::DT_UNDEFINED), 0, 0, all2all_out_flag);
  auto holder = builder.Build();
  auto* context = holder.GetContext();
  assert(context != nullptr);
  const ge::graphStatus status = functions->infer_shape(context);
  std::vector<gert::Shape> outputs;
  if (status == ge::GRAPH_SUCCESS) {
    for (size_t index = 0; index < output_count; ++index) {
      const gert::Shape* shape = context->GetOutputShape(index);
      assert(shape != nullptr);
      outputs.push_back(*shape);
    }
  }
  return {status, outputs};
}

}  // namespace

int main() {
  gert::OpImplSpaceRegistryV2 registry;
  const auto* base = LoadFunctions(registry, kBaseOp);
  const auto* tail = LoadFunctions(registry, kTailOp);
  const int64_t undefined = static_cast<int64_t>(ge::DT_UNDEFINED);

  // Default attributes without quantization: every output takes the dtype of x1.
  for (ge::DataType x1 : {ge::DT_BF16, ge::DT_FLOAT16}) {
    auto base_result = InferDtypes(base, kBaseOp, kBaseInputs, kBaseOutputs, x1, undefined, 0, 0);
    assert(base_result.first == ge::GRAPH_SUCCESS);
    assert(base_result.second == std::vector<ge::DataType>({x1, x1}));
    auto tail_result = InferDtypes(tail, kTailOp, kTailInputs, kTailOutputs, x1, undefined, 0, 0);
    assert(tail_result.first == ge::GRAPH_SUCCESS);
    assert(tail_result.second == std::vector<ge::DataType>({x1, x1, x1, x1}));
  }

  // An explicit y_dtype is used for y; the other outputs keep the dtype of x1.
  auto base_result = InferDtypes(base, kBaseOp, kBaseInputs, kBaseOutputs, ge::DT_BF16,
                                 static_cast<int64_t>(ge::DT_FLOAT16), 0, 0);
  assert(base_result.first == ge::GRAPH_SUCCESS);
  assert(base_result.second == std::vector<ge::DataType>({ge::DT_FLOAT16, ge::DT_BF16}));
  auto tail_result = InferDtypes(tail, kTailOp, kTailInputs, kTailOutputs, ge::DT_BF16,
                                 static_cast<int64_t>(ge::DT_FLOAT16), 0, 0);
  assert(tail_result.first == ge::GRAPH_SUCCESS);
  assert(tail_result.second ==
         std::vector<ge::DataType>({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16}));

  // With quantization the dtype of y cannot be inferred and has to be given.
  assert(InferDtypes(base, kBaseOp, kBaseInputs, kBaseOutputs, ge::DT_BF16, undefined, kPerTokenQuantMode,
                     kPerChannelQuantMode)
             .first != ge::GRAPH_SUCCESS);
  assert(InferDtypes(tail, kTailOp, kTailInputs, kTailOutputs, ge::DT_BF16, undefined, kPerTokenQuantMode,
                     kPerChannelQuantMode)
             .first != ge::GRAPH_SUCCESS);

  // Shapes: every rank gets the rows of x1 divided by the rank count; with the output flag set,
  // all2all_out is the all-to-all of x1, [64 / 16, 128 * 16].
  const gert::Shape y({4, 256});
  const gert::Shape all2all_out({4, 128 * kWorldSize});
  for (bool flag : {true, false}) {
    auto base_shapes = InferShapes(base, kBaseOp, kBaseInputs, kBaseOutputs, flag);
    assert(base_shapes.first == ge::GRAPH_SUCCESS);
    assert(base_shapes.second.at(0) == y);
    assert((base_shapes.second.at(1) == all2all_out) == flag);
    auto tail_shapes = InferShapes(tail, kTailOp, kTailInputs, kTailOutputs, flag);
    assert(tail_shapes.first == ge::GRAPH_SUCCESS);
    assert(tail_shapes.second.at(0) == y);
    assert((tail_shapes.second.at(1) == all2all_out) == flag);
    // h and ffn_in have the shape of y.
    assert(tail_shapes.second.at(2) == y);
    assert(tail_shapes.second.at(3) == y);
  }

  std::cout << "alltoall_gate_matmul_infer_test passed" << std::endl;
  return 0;
}
