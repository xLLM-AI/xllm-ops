/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm-ops/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <torch/extension.h>

namespace {

// Keep both operations on the calling stream. Construct the view here so a
// same-shape mapping.set_() takes effect on the next invocation.
at::Tensor finish(const at::Tensor& mapping,
                  const at::Tensor& indices,
                  const at::Tensor& padding) {
  const bool single = mapping.dim() == 1;
  const auto table = single ? mapping.view({1, mapping.size(0)}) : mapping;
  auto output = at::index_select(table, 1, indices);
  output.masked_fill_(padding.view({1, -1}), -1);
  return single ? output.squeeze(0) : output;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) { module.def("finish", &finish); }
