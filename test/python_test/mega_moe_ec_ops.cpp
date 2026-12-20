/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Test-only bindings for one distributed ACLNN call per symmetric window.
// Populate the input directly so no test needs an upstream EC kernel.
#include <shmem.h>

#include <array>
#include <cstring>
#include <tuple>

#include "mega_moe_ec_profile.h"
#include "pytorch_npu_helper.hpp"

namespace {
namespace ec = mega_moe_ec;
using at::Tensor;

Tensor unique_id(bool root) {
  aclshmemx_uniqueid_t id{};
  if (root) {
    TORCH_CHECK(aclshmemx_get_uniqueid(&id) == 0, "SHMEM unique ID failed");
  }
  auto uid = at::empty({static_cast<int64_t>(sizeof(id))}, at::kByte);
  std::memcpy(uid.data_ptr(), &id, sizeof(id));
  return uid;
}

// EXEC_NPU_CMD releases these descriptors after launch. In particular, the
// helper's default NCL format for 3-D weights would break the ND contract.
aclTensor* nd_view(void* data, aclDataType dtype, at::IntArrayRef shape) {
  static const auto create = GET_OP_API_FUNC(aclCreateTensor);
  std::array<int64_t, 3> strides{1, 1, 1};
  TORCH_CHECK(create && shape.size() <= strides.size(), "Invalid ND view");
  for (size_t i = shape.size(); i > 1; --i) {
    strides[i - 2] = strides[i - 1] * shape[i - 1];
  }
  auto* view = create(shape.data(),
                      shape.size(),
                      dtype,
                      strides.data(),
                      0,
                      ACL_FORMAT_ND,
                      shape.data(),
                      shape.size(),
                      data);
  TORCH_CHECK(view, "Failed to create EC test tensor");
  return view;
}

class Window {
 public:
  Window(const Tensor& uid, int rank, int ep, size_t bytes)
      : stream_(c10_npu::getCurrentNPUStream().stream(false)), bytes_(bytes) {
    aclshmemx_uniqueid_t id{};
    TORCH_CHECK(uid.device().is_cpu() && uid.scalar_type() == at::kByte &&
                    uid.is_contiguous() && uid.numel() == sizeof(id),
                "Invalid SHMEM unique ID");
    std::memcpy(&id, uid.data_ptr(), sizeof(id));
    aclshmemx_init_attr_t attr{};
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
    constexpr size_t reserve = 64ULL << 20;
    // Metadata shards can end mid-page. Round only the heap reservation,
    // keeping the published data and the ACLNN descriptor at their real size.
    TORCH_CHECK(
        aclshmemx_set_attr_uniqueid_args(
            rank, ep, ec::AlignScratch(bytes) + reserve, &id, &attr) == 0,
        "Failed to configure SHMEM for EC test");
    const auto status =
        aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr);
    TORCH_CHECK(status == 0, "Failed to initialize SHMEM, status ", status);
    base_ = static_cast<uint8_t*>(aclshmem_malloc(bytes));
    if (!base_) {
      aclshmem_finalize();
      TORCH_CHECK(false, "Failed to allocate EC window of ", bytes, " bytes");
    }
  }

  Window(const Window&) = delete;
  Window& operator=(const Window&) = delete;

  ~Window() {
    aclrtSynchronizeStream(stream_);
    aclshmem_free(base_);
    aclshmem_finalize();
  }

  void publish(const Tensor& src, size_t offset = 0) const {
    TORCH_CHECK(src.is_contiguous() && src.device().is_privateuseone() &&
                    offset <= bytes_ && src.nbytes() <= bytes_ - offset,
                "Invalid EC window input");
    TORCH_CHECK(aclrtMemcpyAsync(base_ + offset,
                                 bytes_ - offset,
                                 src.data_ptr(),
                                 src.nbytes(),
                                 ACL_MEMCPY_DEVICE_TO_DEVICE,
                                 stream_) == ACL_SUCCESS,
                "Failed to populate EC window");
    aclshmemx_barrier_all_on_stream(stream_);
  }

  void finish() const {
    // A peer may still be reading our input when our local kernel finishes.
    aclshmemx_barrier_all_on_stream(stream_);
    TORCH_CHECK(aclrtSynchronizeStream(stream_) == ACL_SUCCESS,
                "Distributed EC test kernel failed");
  }

  void read_published(Tensor& dst, size_t offset) const {
    TORCH_CHECK(dst.is_contiguous() && dst.device().is_privateuseone() &&
                    offset <= bytes_ && dst.nbytes() <= bytes_ - offset,
                "Invalid EC window output");
    TORCH_CHECK(aclrtMemcpyAsync(dst.data_ptr(),
                                 dst.nbytes(),
                                 base_ + offset,
                                 dst.nbytes(),
                                 ACL_MEMCPY_DEVICE_TO_DEVICE,
                                 stream_) == ACL_SUCCESS,
                "Failed to read published EC tokens");
  }

  uint8_t* data() const { return base_; }

 private:
  aclrtStream stream_;
  size_t bytes_;
  uint8_t* base_;
};

std::tuple<Tensor, Tensor, Tensor, Tensor> route(const Tensor& uid,
                                                 int rank,
                                                 int64_t ep,
                                                 const Tensor& x,
                                                 const Tensor& weight,
                                                 const Tensor& offsets,
                                                 const Tensor& columns,
                                                 int64_t weight_nz) {
  const auto capacity = static_cast<uint32_t>(columns.numel());
  const ec::Request request{static_cast<uint32_t>(ep),
                            ec::kExperts,
                            ec::kHidden,
                            ec::kIntermediate,
                            ec::kNarrowSharedWidth,
                            static_cast<uint32_t>(offsets.size(1)),
                            capacity,
                            capacity,
                            1.0f};
  ec::Schedule plan{};
  TORCH_CHECK(ec::SelectSchedule(request, plan) &&
                  x.size(0) == plan.layout.rows && x.size(1) == ec::kHidden &&
                  x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
              "Invalid Route test geometry");
  // Allocate only the routing prefix. Route must publish X itself before
  // the caller reads it back, without any help from Router or Experts.
  const int64_t bytes = plan.input + x.nbytes();
  Window window(uid, rank, ep, bytes);
  auto ids = at::empty({ec::kExperts / ep, columns.numel()},
                       x.options().dtype(at::kInt));
  auto slots = at::empty({x.size(0), ec::kExperts}, ids.options());
  auto scales = at::empty(slots.sizes(), x.options().dtype(at::kFloat));
  auto published = at::empty_like(x);
  auto* base = nd_view(window.data(), ACL_UINT8, {bytes});
  const int64_t sync = shmemx_get_ffts_config();
  EXEC_NPU_CMD(aclnnMegaMoeEcRoute,
               base,
               x,
               weight,
               offsets,
               columns,
               sync,
               ep,
               weight_nz,
               ids,
               slots,
               scales);
  window.read_published(published, plan.input);
  window.finish();
  return {ids, slots, scales, published};
}

Tensor scores(const Tensor& uid, int rank, int64_t ep, const Tensor& shard) {
  // Validate storage before constructing raw descriptors. Shape validation
  // belongs to ACLNN so the negative cases exercise the installed operators.
  TORCH_CHECK(shard.dim() == 2 && shard.scalar_type() == at::kBFloat16 &&
                  ec::SupportsEp(ep),
              "Expected a BF16 score matrix and a supported EP size");
  auto out = at::empty({ep * shard.size(0), ec::kExperts}, shard.options());
  Window window(uid, rank, ep, shard.nbytes());
  window.publish(shard);
  auto* local = nd_view(window.data(), ACL_BF16, shard.sizes());
  const int64_t sync = shmemx_get_ffts_config();
  EXEC_NPU_CMD(aclnnMegaMoeEcScores, local, sync, ep, out);
  window.finish();
  return out;
}

Tensor slots(const Tensor& uid, int rank, int ep, const Tensor& table) {
  TORCH_CHECK(table.dim() == 2 && table.scalar_type() == at::kFloat &&
                  ec::SupportsEp(ep) && table.size(0) == ec::kExperts / ep,
              "Expected an FP32 slot matrix for the local experts");
  auto out = at::empty({ec::kExperts, table.size(1) / ep}, table.options());
  Window window(uid, rank, ep, table.nbytes());
  window.publish(table);
  auto* local = nd_view(window.data(), ACL_FLOAT, table.sizes());
  const int64_t sync = shmemx_get_ffts_config();
  EXEC_NPU_CMD(aclnnMegaMoeEcSlots, local, sync, out);
  window.finish();
  return out;
}

Tensor experts(const Tensor& uid,
               int rank,
               uint32_t ep,
               const Tensor& x,
               const Tensor& ids,
               const Tensor& w1,
               const Tensor& w2,
               const Tensor& sw1,
               const Tensor& sw2,
               const Tensor& gate,
               const Tensor& positions,
               const Tensor& scales,
               const Tensor& offsets,
               int64_t first_capacity,
               double scale,
               int64_t weight_nz) {
  const ec::Request request{ep,
                            ec::kExperts,
                            ec::kHidden,
                            ec::kIntermediate,
                            static_cast<uint32_t>(sw2.size(1)),
                            static_cast<uint32_t>(offsets.size(1)),
                            static_cast<uint32_t>(first_capacity),
                            static_cast<uint32_t>(ids.size(1)),
                            static_cast<float>(scale)};
  ec::Schedule plan{};
  TORCH_CHECK(w1.scalar_type() == at::kBFloat16 && w1.is_contiguous() &&
                  w2.scalar_type() == at::kBFloat16 && w2.is_contiguous() &&
                  ec::SelectSchedule(request, plan) &&
                  ids.size(0) == ec::kExperts / ep &&
                  x.size(0) == plan.layout.rows,
              "Invalid Experts test geometry");
  auto out = at::empty_like(x);
  Window window(uid, rank, ep, plan.layout.windowBytes);
  window.publish(x, plan.input);
  auto* base = nd_view(window.data(),
                       ACL_UINT8,
                       {static_cast<int64_t>(plan.layout.windowBytes)});
  auto* up = nd_view(w1.data_ptr(), ACL_BF16, w1.sizes());
  auto* down = nd_view(w2.data_ptr(), ACL_BF16, w2.sizes());
  const int64_t sync = shmemx_get_ffts_config();
  EXEC_NPU_CMD(aclnnMegaMoeEcExperts,
               base,
               x,
               ids,
               up,
               down,
               sw1,
               sw2,
               gate,
               positions,
               scales,
               offsets,
               sync,
               first_capacity,
               scale,
               weight_nz,
               out);
  window.finish();
  return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("unique_id", &unique_id);
  m.def("mega_moe_ec_route_npu", &route);
  m.def("mega_moe_ec_scores_npu", &scores);
  m.def("mega_moe_ec_slots_npu", &slots);
  m.def("mega_moe_ec_experts_npu", &experts);
}
