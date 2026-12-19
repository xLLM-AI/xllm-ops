// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <optional>

#include "acl/acl.h"

const void* xvae_tile(int c, int h, int w);
namespace {
int prepare_history(uint8_t* dst,
                    const uint8_t* history,
                    size_t bytes,
                    aclrtStream stream) {
  if (!history) return aclrtMemsetAsync(dst, bytes, 0, bytes, stream);
  return aclrtMemcpyAsync(
      dst, bytes, history, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
}

extern "C" void launch_norm(void*,
                            uint8_t*,
                            uint8_t*,
                            uint8_t*,
                            uint8_t*,
                            int,
                            int,
                            int,
                            int,
                            int);
void enqueue_norm(uint8_t* x,
                  uint8_t* y,
                  uint8_t* gamma,
                  uint8_t* mask,
                  uint8_t* hist,
                  int c,
                  int t,
                  int hw) {
  // Both output and history are allocated on the calling PyTorch stream.
  auto s = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApi("PackedXvaeNorm", [=]() -> int {
    const int status = prepare_history(y, hist, size_t(c) * hw * 4, s);
    if (status != 0) return status;
    launch_norm(s, x, y, gamma, mask, c, t, hw, 1, 2);
    return 0;
  });
}

extern "C" void launch_rim(void*,
                           uint8_t*,
                           uint8_t*,
                           uint8_t*,
                           uint8_t*,
                           uint8_t*,
                           uint8_t*,
                           uint8_t*,
                           int,
                           int,
                           int,
                           int,
                           int);
extern "C" void launch_fill(void*,
                            uint8_t*,
                            uint8_t*,
                            uint8_t*,
                            uint8_t*,
                            uint8_t*,
                            int,
                            int,
                            int,
                            int,
                            int);
void enqueue_rim(uint8_t* x,
                 uint8_t* y,
                 uint8_t* prev,
                 uint8_t* saved,
                 uint8_t* gamma,
                 uint8_t* lr,
                 uint8_t* tb,
                 uint8_t* hist,
                 int c,
                 int t,
                 int h,
                 int w,
                 int r) {
  auto s = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApi("PackedRim", [=]() -> int {
    size_t bytes = 4 * size_t(c) * (w + 2 * r) * (h + 2 * r);
    const int status = prepare_history(y, hist, bytes, s);
    if (status != 0) return status;
    launch_rim(s, x, y, prev, saved, gamma, lr, tb, c, t, h, w, r);
    return 0;
  });
}
void enqueue_fill(uint8_t* y,
                  uint8_t* l,
                  uint8_t* a,
                  uint8_t* u,
                  uint8_t* b,
                  int c,
                  int t,
                  int h,
                  int w,
                  int r) {
  auto s = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApi("PackedFill", [=]() -> int {
    launch_fill(s, y, l, a, u, b, c, t, h, w, r);
    return 0;
  });
}

extern "C" void launch_merge(void*, uint8_t*, uint8_t*, uint8_t*, int);
void enqueue_merge(uint8_t* x, uint8_t* y, uint8_t* z, int n) {
  auto s = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApi("XvaeMergePlanes", [=]() -> int {
    launch_merge(s, x, y, z, n);
    return 0;
  });
}

extern "C" void
launch_repeat(void*, uint8_t*, uint8_t*, uint8_t*, int, int, int, int);
extern "C" void launch_phase(void*,
                             uint8_t*,
                             uint8_t*,
                             uint8_t*,
                             uint8_t*,
                             int,
                             int,
                             int,
                             int,
                             int);
void enqueue_repeat(uint8_t* x,
                    uint8_t* y,
                    uint8_t* i,
                    int c,
                    int t,
                    int h,
                    int w) {
  auto s = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApi("XvaeRepeatRows", [=]() -> int {
    launch_repeat(s, x, y, i, c, t, h, w);
    return 0;
  });
}
void enqueue_phase(uint8_t* x,
                   uint8_t* y,
                   uint8_t* z,
                   uint8_t* i,
                   int c,
                   int t,
                   int h,
                   int w,
                   int r) {
  auto s = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApi("XvaePhaseAdd", [=]() -> int {
    launch_phase(s, x, y, z, i, c, t, h, w, r);
    return 0;
  });
}
void enqueue_slice(uint8_t* x, uint8_t* y, int64_t n) {
  auto s = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApi("XvaePlaneCopy", [=]() -> int {
    return int(aclrtMemcpyAsync(y, n, x, n, ACL_MEMCPY_DEVICE_TO_DEVICE, s));
  });
}

extern "C" void launch_paint(void*, uint8_t*, uint8_t*, uint8_t*, int, int);
void enqueue_paint(uint8_t* x, uint8_t* y, uint8_t* idx, int t, int w) {
  auto s = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApi("XvaePackedPixels", [=]() -> int {
    launch_paint(s, x, y, idx, t, w);
    return 0;
  });
}

extern "C" void
launch_ppact(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, const void*, int);
void enqueue_ppact(uint8_t* x,
                   uint8_t* w,
                   uint8_t* b,
                   uint8_t* y,
                   const void* tile) {
  auto s = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApi("XvaePackedConv24", [=]() -> int {
    launch_ppact(s, x, w, b, y, tile, 24);
    return 0;
  });
}

using Tensor = at::Tensor;
using Maybe = std::optional<Tensor>;
using namespace at_npu::native::custom_ops;

uint8_t* ptr(const Tensor& x,
             int64_t n,
             at::ScalarType dt = at::kBFloat16,
             int format = -1) {
  TORCH_CHECK(x.device().type() == at::kPrivateUse1 &&
                  x.device().index() == c10_npu::current_device() &&
                  x.scalar_type() == dt && x.is_contiguous() && x.numel() == n,
              "Expected a contiguous tensor on the current NPU with ",
              n,
              " elements of type ",
              dt);
  if (format >= 0)
    TORCH_CHECK(get_npu_format(x) == format && !x.storage_offset(),
                "Unexpected NPU format");
  return reinterpret_cast<uint8_t*>(x.data_ptr());
}

uint8_t* history(const Maybe& old, int64_t plane) {
  if (!old) return nullptr;
  TORCH_CHECK(old->dim() == 5 && old->size(2) >= 2,
              "Expected two frames of history");
  return ptr(*old, old->size(2) * plane, at::kBFloat16, 32) +
         (old->size(2) - 2) * plane * 2;
}

bool valid_grid(int h, int w, int scale) {
  // RGB and halo kernels specialize the width. Height is a runtime stride.
  return (w == 15 * scale || w == 30 * scale) && h % scale == 0 &&
         h >= 8 * scale && h <= 34 * scale;
}

bool geometry(int c, int h, int w, int r) {
  return (r == 1 || r == 2) && ((c == 640 && valid_grid(h, w, 2) && r == 1) ||
                                (c == 320 && valid_grid(h, w, 4)) ||
                                (c == 160 && valid_grid(h, w, 8)));
}

void residual_halo(const Tensor& x,
                   const Tensor& y,
                   const Maybe& skip,
                   const Tensor& saved,
                   const Tensor& gamma,
                   const Tensor& lr,
                   const Tensor& tb,
                   const Maybe& old,
                   int r) {
  TORCH_CHECK(
      x.dim() == 5 && x.size(0) == 1 && x.size(2) > 0 && x.size(2) <= 24,
      "Invalid residual slice");
  const int c = x.size(1), t = x.size(2), h = x.size(3), w = x.size(4);
  TORCH_CHECK(geometry(c, h, w, r), "Unsupported residual geometry");
  const int64_t n = int64_t(c) * h * w * t,
                plane = c * (h + 2 * r) * (w + 2 * r);
  enqueue_rim(ptr(x, n, at::kBFloat16, 32),
              ptr(y, (t + 2) * plane, at::kBFloat16, 32),
              skip ? ptr(*skip, n, at::kBFloat16, 32) : nullptr,
              ptr(saved, n, at::kBFloat16, 32),
              ptr(gamma, c * 8, at::kFloat),
              ptr(lr, 2 * t * c * h * r),
              ptr(tb, 2 * t * c * w * r),
              history(old, plane),
              c,
              t,
              h,
              w,
              r);
}

void fill_halo(const Tensor& y,
               const Tensor& l,
               const Tensor& right,
               const Tensor& top,
               const Tensor& bot,
               int r) {
  TORCH_CHECK(
      y.dim() == 5 && y.size(2) > 2 && y.size(2) <= 26 && (r == 1 || r == 2),
      "Invalid halo");
  const int c = y.size(1), t = y.size(2) - 2, h = y.size(3) - 2 * r,
            w = y.size(4) - 2 * r;
  TORCH_CHECK(geometry(c, h, w, r), "Invalid halo geometry");
  const int side = t * c * h * r, row = t * c * r * (w + 2 * r);
  enqueue_fill(
      ptr(y, (t + 2) * c * (h + 2 * r) * (w + 2 * r), at::kBFloat16, 32),
      ptr(l, side),
      ptr(right, side),
      ptr(top, row),
      ptr(bot, row),
      c,
      t,
      h,
      w,
      r);
}

void masked_norm(const Tensor& x,
                 const Tensor& out,
                 const Tensor& scale,
                 const Maybe& mask,
                 const Maybe& old) {
  TORCH_CHECK(x.dim() == 5 && x.size(2) > 0 && x.size(2) <= 24,
              "Invalid norm slice");
  const int c = x.size(1), t = x.size(2), h = x.size(3), w = x.size(4);
  TORCH_CHECK((c == 160 && valid_grid(h - 2, w - 2, 8)) ||
                  (c == 320 && valid_grid(h - 2, w - 2, 4)),
              "Invalid input shape");
  int hw = h * w;
  enqueue_norm(ptr(x, c * t * hw, at::kBFloat16, 32),
               ptr(out, c * (t + 2) * hw, at::kBFloat16, 32),
               ptr(scale, c * 8, at::kFloat),
               mask ? ptr(*mask, hw, at::kFloat) : nullptr,
               history(old, c * hw),
               c,
               t,
               hw);
}

void repeat_rows(const Tensor& x, const Tensor& y, const Tensor& index) {
  TORCH_CHECK(
      x.dim() == 5 && x.size(4) == 16 && x.size(0) > 0 && x.size(0) <= 49,
      "Invalid packed input");
  const int c = x.size(1) * 16, t = x.size(0), h = x.size(2), w = x.size(3);
  TORCH_CHECK((c == 1280 && valid_grid(h - 2, w - 2, 1)) ||
                  (c == 640 && valid_grid(h - 2, w - 2, 2)) ||
                  (c == 320 && valid_grid(h - 2, w - 2, 4)),
              "Invalid row shape");
  enqueue_repeat(ptr(x, c * t * h * w),
                 ptr(y, 4 * c * t * h * w, at::kBFloat16, 32),
                 ptr(index, 4 * w * 16, at::kInt),
                 c,
                 t,
                 h,
                 w);
}

void phase_add(const Tensor& x,
               const Tensor& y,
               const Tensor& out,
               const Tensor& index,
               int c,
               int t,
               int h,
               int w,
               int r) {
  TORCH_CHECK(t > 0 && t <= 26 &&
                  ((c == 1280 && valid_grid(h, w, 1) && r == 2) ||
                   (c == 640 && valid_grid(h, w, 2) && r == 2) ||
                   (c == 320 && valid_grid(h, w, 4) && r == 1)),
              "Invalid phase shape");
  const int frames = (t - 1) * r + 1;
  enqueue_phase(
      ptr(x, c * t * h * w),
      ptr(y, c / 2 * frames * (2 * h + 2) * (2 * w + 2), at::kBFloat16, 32),
      ptr(out, c / 2 * frames * 4 * h * w, at::kBFloat16, 32),
      ptr(index, 2 * r * 4 * w * 16, at::kInt),
      c,
      t,
      h,
      w,
      r);
}

void pack_rgb(const Tensor& x, const Tensor& y, const Tensor& index) {
  TORCH_CHECK(x.dim() == 5 && x.size(2) > 0 && x.size(2) <= 24 &&
                  x.size(1) == 12 && valid_grid(x.size(3), x.size(4), 8),
              "Invalid RGB patch shape");
  const int rows = x.size(2) * x.size(3);
  const int width = x.size(4);
  enqueue_paint(ptr(x, rows * 12 * width, at::kBFloat16, 32),
                ptr(y, rows * 12 * width, at::kByte),
                ptr(index, 12 * width, at::kInt),
                rows,
                width);
}

void copy_planes(const Tensor& from,
                 int64_t start,
                 const Tensor& to,
                 int64_t offset,
                 int64_t count) {
  TORCH_CHECK(start >= 0 && offset >= 0 && count > 0 && count <= INT32_MAX &&
                  start <= from.numel() - count && offset <= to.numel() - count,
              "Invalid plane range");
  enqueue_slice(ptr(from, from.numel()) + start * 2,
                ptr(to, to.numel()) + offset * 2,
                count * 2);
}

void residual_add(const Tensor& x,
                  const Tensor& y,
                  const Tensor& out,
                  int64_t offset) {
  const auto n = x.numel();
  TORCH_CHECK(x.sizes() == y.sizes() && n > 0 && n <= INT32_MAX &&
                  n % 16 == 0 && offset >= 0 && offset <= out.numel() - n,
              "Invalid residual range");
  enqueue_merge(ptr(x, n, at::kBFloat16, 32),
                ptr(y, n, at::kBFloat16, 32),
                ptr(out, out.numel()) + offset * 2,
                n);
}

void conv24(const Tensor& x,
            const Tensor& w,
            const Tensor& b,
            const Tensor& y) {
  TORCH_CHECK(x.dim() == 5 && x.size(0) == 1 && x.size(2) == 26,
              "Expected 24 frames and two history planes");
  const int c = x.size(1), h = x.size(3), width = x.size(4);
  const int scale = c == 160 ? 8 : 4;
  TORCH_CHECK((c == 160 || c == 320) && (valid_grid(h - 2, width - 2, scale) ||
                                         valid_grid(h - 4, width - 4, scale)),
              "Unsupported packed convolution geometry");
  TORCH_CHECK(w.sizes() == at::IntArrayRef({c, c, 3, 3, 3}) &&
                  b.sizes() == at::IntArrayRef({c}) &&
                  y.sizes() == at::IntArrayRef({1, c, 24, h - 2, width - 2}),
              "Invalid packed convolution weight, bias or output shape");
  auto tile = xvae_tile(c, h, width);
  enqueue_ppact(ptr(x, 26 * c * h * width, at::kBFloat16, 32),
                ptr(w, c * c * 27, at::kBFloat16, 33),
                ptr(b, c, at::kFloat),
                ptr(y, 24 * c * (h - 2) * (width - 2), at::kBFloat16, 32),
                tile);
}
}  // namespace

PYBIND11_MODULE(xllm_xvae_a3, m) {
  m.def("supports_tile", [](int h, int w) { return valid_grid(h, w, 1); });
  m.attr("supports_4x8") = true;
  m.attr("supports_multihost_rows") = true;
  m.def("residual_halo", &residual_halo);
  m.def("fill_halo", &fill_halo);
  m.def("masked_norm", &masked_norm);
  m.def("repeat_rows", &repeat_rows);
  m.def("phase_add", &phase_add);
  m.def("pack_rgb", &pack_rgb);
  m.def("copy_planes", &copy_planes);
  m.def("residual_add", &residual_add);
  m.def("conv24", &conv24);
}
