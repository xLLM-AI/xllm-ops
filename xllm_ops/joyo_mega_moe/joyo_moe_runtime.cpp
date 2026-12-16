/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

// One host library owns the window and the stream-ordered launches. Each
// operator also builds independently with its registered CANN tiling contract.
#define JOYO_DIRECT_LAUNCH 1
#define K_MAX_SHAPE_DIM 0

#include <algorithm>

#include "acl/acl.h"
#include "tiling/platform/platform_ascendc.h"
// clang-format off
#include "joyo_moe_common.h"
#include "shmem_init.h"
#include "joyo_moe_router/op_kernel/joyo_moe_router.cpp"
#include "joyo_moe_scores/op_kernel/joyo_moe_scores.cpp"
#include "joyo_moe_slots/op_kernel/joyo_moe_slots.cpp"
#include "joyo_moe_experts/op_kernel/joyo_moe_experts.cpp"
// clang-format on

namespace {
uint8_t* window = nullptr;
joyo::Request request{};
joyo::Schedule schedule{};
}  // namespace

// Inspect before dispatch. The public pointer ABI cannot encode a weight
// layout.
extern "C" int joyo_weight_nz() { return weightNz ? 1 : 0; }

extern "C" int joyo_shmem_unique_id_size() {
  return sizeof(aclshmemx_uniqueid_t);
}
extern "C" int joyo_create_shmem_unique_id(aclshmemx_uniqueid_t* uid) {
  return aclshmemx_get_uniqueid(uid);
}

// Query model geometry before weights are loaded, then plan each request
// before any collective operation or SHMEM allocation.
extern "C" int joyo_moe_supports_model(const joyo::Request* args) {
  return args && joyo::SupportsModel(*args);
}

extern "C" int joyo_moe_plan(const joyo::Request* args, joyo::Layout* layout) {
  joyo::Schedule plan{};
  if (!args || !layout || !joyo::SelectSchedule(*args, plan)) return 0;
  *layout = {joyo::kRows, joyo::kSlotStride, joyo::kSlotAlignment};
  return 1;
}

extern "C" int joyo_init_shmem_window(int rank,
                                      const joyo::Request* args,
                                      aclshmemx_uniqueid_t* groupId) {
  if (window || !args || !groupId || rank < 0 ||
      uint32_t(rank) >= args->epSize || !joyo::SelectSchedule(*args, schedule))
    return -1;
  request = *args;
  aclshmemx_init_attr_t attr{};
  const int64_t heap = tileHeap + (64ULL << 20);
  attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
  int rc = aclshmemx_set_attr_uniqueid_args(
      rank, args->epSize, heap, groupId, &attr);
  if (rc) return rc;
  rc = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr);
  if (rc) {
    return rc;
  }
  window = static_cast<uint8_t*>(shmem_malloc(tileHeap));
  if (window) return 0;
  shmem_finalize();
  return -2;
}

extern "C" int joyo_release_shmem_window() {
  if (!window) {
    return -1;
  }
  shmem_free(window);
  window = nullptr;
  return shmem_finalize();
}

extern "C" int joyo_moe_publish(void* stream,
                                uint8_t* x,
                                uint8_t* router,
                                uint8_t* scores) {
  if (!window || !x || !router || !scores) return -1;
  auto cores =
      platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
  joyo_project_router_and_publish_tokens<<<cores, nullptr, stream>>>(
      x, router, window, window + joyo::kLocalExperts * packedBytes, cores * 2);
  aclshmemx_barrier_all_on_stream(stream);
  joyo_moe_scores<<<cores, nullptr, stream>>>(
      window, scores, shmemx_get_ffts_config(), cores * 2);
  aclshmemx_barrier_all_on_stream(stream);
  return 0;
}

extern "C" int joyo_moe_exchange_slots(void* stream,
                                       uint8_t* input,
                                       uint8_t* output) {
  constexpr uint64_t bytes =
      joyo::kLocalExperts * joyo::kPaddedTokens * sizeof(float);
  if (!window || !input || !output) return -1;
  int rc = aclrtMemcpyAsync(
      window, tileHeap, input, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
  if (rc) return rc;
  aclshmemx_barrier_all_on_stream(stream);
  auto cores =
      platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
  joyo_moe_slots<<<cores, nullptr, stream>>>(
      window, output, shmemx_get_ffts_config(), cores * 2);
  aclshmemx_barrier_all_on_stream(stream);
  return 0;
}

#include "joyo_moe_experts/op_host/joyo_moe_experts_launch.h"
