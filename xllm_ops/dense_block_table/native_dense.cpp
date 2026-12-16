/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <torch/extension.h>

#include <cstdint>

namespace {

// Dispatch all large-table operations together on the input device.
torch::Tensor run_dense(const torch::Tensor& x, const torch::Tensor& mapping) {
  const int64_t blocks = mapping.size(/*dim=*/-1);
  const int64_t layers = mapping.dim() == 1 ? 1 : mapping.size(/*dim=*/0);
  const torch::Tensor flat = x.reshape({-1});
  const torch::Tensor indices = flat.clamp_min(/*min=*/0).to(torch::kInt64);
  torch::Tensor result = torch::index_select(
      mapping.reshape({layers, blocks}), /*dim=*/1, indices);
  result.masked_fill_(flat.reshape({1, -1}).lt(/*other=*/0), /*value=*/-1);

  if (mapping.dim() == 1) {
    return result.reshape(x.sizes());
  }
  return result.reshape({layers, x.size(/*dim=*/0), x.size(/*dim=*/1)});
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &run_dense); }
