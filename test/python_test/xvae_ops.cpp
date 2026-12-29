/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xvae_ops.h"

#include "pytorch_npu_helper.hpp"

namespace {
using Tensor = at::Tensor;
using Optional = std::optional<Tensor>;

// Present the physical channels to ACLNN while retaining the original tensor
// for torch's dense reference calculation.
struct Tile {
  const Tensor* tensor;
  bool history = false;
};

aclTensor* ConvertType(const Tile& view) {
  if (!view.tensor) return nullptr;
  static const auto create = GET_OP_API_FUNC(aclCreateTensor);
  TORCH_CHECK(create, "aclCreateTensor is required");
  const Tensor& x = *view.tensor;
  TORCH_CHECK(x.dim() == 5 && x.scalar_type() == at::kBFloat16 &&
              x.is_contiguous());
  const auto t = x.size(2), c = (x.size(1) + 15) / 16, h = x.size(3),
             w = x.size(4);
  const int64_t plane = c * h * w * 16;
  TORCH_CHECK(!view.history || t >= 2);
  const int64_t dims[] = {view.history ? 2 : t, c, h, w, 16};
  const int64_t strides[] = {plane, h * w * 16, w * 16, 16, 1};
  auto* ptr = x.data_ptr<at::BFloat16>() + (view.history ? (t - 2) * plane : 0);
  return create(dims, 5, ACL_BF16, strides, 0, ACL_FORMAT_ND, dims, 5, ptr);
}
}  // namespace

void register_xvae_ops(pybind11::module_& m) {
  m.def("xvae_conv_nd",
        [](const Tensor& x,
           const Tensor& weight,
           const Tensor& bias,
           const Tensor& y) {
          EXEC_NPU_CMD(aclnnXvaeConvNd, x, weight, bias, y);
        });
  m.def("xvae_join_history",
        [](const Tensor& x,
           const Tensor& top,
           const Tensor& bottom,
           const Tensor& past,
           const Tensor& y) {
          EXEC_NPU_CMD(aclnnXvaeJoinHistory, x, top, bottom, past, y);
        });
  m.def("xvae_pack_rgb_nd",
        [](const Tensor& x, const Tensor& indices, const Tensor& y) {
          EXEC_NPU_CMD(aclnnXvaePackRgbNd, x, indices, y);
        });
  m.def("xvae_rms_norm_silu",
        [](const Tensor& x, const Tensor& gamma, const Tensor& y) {
          EXEC_NPU_CMD(aclnnXvaeRmsNormSilu, x, gamma, y);
        });
  m.def("xvae_conv",
        [](const Tensor& x,
           const Tensor& weight,
           const Tensor& bias,
           const Tensor& y) {
          TORCH_CHECK(x.dim() == 5);
          const auto frames = x.size(2) - 2;
          TORCH_CHECK(frames == 24 || frames == 8 || frames == 1,
                      "Invalid input length");
          TORCH_CHECK(
              y.sizes() ==
                  at::IntArrayRef(
                      {1, x.size(1), frames, x.size(3) - 2, x.size(4) - 2}),
              "Invalid output shape");
          TORCH_CHECK(bias.dim() == 1 && bias.numel() == x.size(1),
                      "Invalid bias shape");
          const Tile x_view{&x};
          const Tile y_view{&y};
          EXEC_NPU_CMD(aclnnXvaeConv, x_view, weight, bias, y_view);
        });
  m.def("xvae_residual_add",
        [](const Tensor& x, const Tensor& residual, const Tensor& out) {
          const Tile x_view{&x};
          const Tile residual_view{&residual};
          const Tile out_view{&out};
          EXEC_NPU_CMD(aclnnXvaeResidualAdd, x_view, residual_view, out_view);
        });
  m.def("xvae_pack_rgb",
        [](const Tensor& x, const Tensor& index, const Tensor& out) {
          const Tile x_view{&x};
          EXEC_NPU_CMD(aclnnXvaePackRgb, x_view, index, out);
        });
  m.def("xvae_residual_halo",
        [](const Tensor& x,
           const Tensor& gamma,
           const Optional& skip,
           const Optional& old,
           int64_t radius,
           const Tensor& y,
           const Tensor& saved,
           const Tensor& lr,
           const Tensor& tb) {
          const Tile x_view{&x};
          const Tile skip_view{skip ? &*skip : nullptr};
          const Tile old_view{old ? &*old : nullptr, true};
          const Tile y_view{&y};
          const Tile saved_view{&saved};
          EXEC_NPU_CMD(aclnnXvaeResidualHalo,
                       x_view,
                       gamma,
                       skip_view,
                       old_view,
                       radius,
                       y_view,
                       saved_view,
                       lr,
                       tb);
        });
  m.def("xvae_fill_halo",
        [](const Tensor& y,
           const Tensor& left,
           const Tensor& right,
           const Tensor& top,
           const Tensor& bottom,
           int64_t radius) {
          const Tile y_view{&y};
          EXEC_NPU_CMD(
              aclnnXvaeFillHalo, y_view, left, right, top, bottom, radius);
        });
  m.def("xvae_masked_norm",
        [](const Tensor& x,
           const Tensor& gamma,
           const Optional& mask,
           const Optional& old,
           const Tensor& y) {
          const Tile x_view{&x};
          const Tile old_view{old ? &*old : nullptr, true};
          const Tile y_view{&y};
          EXEC_NPU_CMD(
              aclnnXvaeMaskedNorm, x_view, gamma, mask, old_view, y_view);
        });
  m.def("xvae_repeat_rows",
        [](const Tensor& x, const Tensor& index, const Tensor& y) {
          const Tile y_view{&y};
          EXEC_NPU_CMD(aclnnXvaeRepeatRows, x, index, y_view);
        });
  m.def("xvae_phase_add",
        [](const Tensor& x,
           const Tensor& conv,
           const Tensor& index,
           int64_t rate,
           const Tensor& y) {
          const Tile x_view{&x};
          const Tile conv_view{&conv};
          const Tile y_view{&y};
          EXEC_NPU_CMD(
              aclnnXvaePhaseAdd, x_view, conv_view, index, rate, y_view);
        });
}
