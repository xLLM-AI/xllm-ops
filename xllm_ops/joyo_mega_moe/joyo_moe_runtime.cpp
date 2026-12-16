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

extern "C" int joyo_init_shmem_window(int rank,
                                      int size,
                                      const char* endpoint,
                                      aclshmemx_uniqueid_t* groupId) {
  if (window || size != 16 || rank < 0 || rank >= size) return -1;
  aclshmemx_init_attr_t attr{};
  aclshmemx_uniqueid_t uid{};
  const int64_t heap = tileHeap + (64ULL << 20);
  attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
  int rc = groupId ? aclshmemx_set_attr_uniqueid_args(
                         rank, size, heap, groupId, &attr)
                   : set_attr(rank, size, heap, endpoint, &attr, &uid);
  if (rc) {
    return rc;
  }
  rc = aclshmemx_init_attr(
      groupId ? ACLSHMEMX_INIT_WITH_UNIQUEID : ACLSHMEMX_INIT_WITH_DEFAULT,
      &attr);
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

extern "C" int joyo_route_and_publish_ep16_tile(void* stream,
                                                uint8_t* x,
                                                uint8_t* router,
                                                uint8_t* scores,
                                                uint32_t rank) {
  if (!window || rank >= 16 || !x || !router || !scores) return -1;
  auto cores =
      platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
  joyo_project_router_and_publish_tokens<<<cores, nullptr, stream>>>(
      x, router, window, window + 3 * packedBytes, rank, cores * 2);
  aclshmemx_barrier_all_on_stream(stream);
  joyo_moe_scores<<<cores, nullptr, stream>>>(
      window, scores, shmemx_get_ffts_config(), cores * 2);
  aclshmemx_barrier_all_on_stream(stream);
  return 0;
}

extern "C" int joyo_exchange_ep16_router_metadata(void* stream,
                                                  uint8_t* input,
                                                  uint8_t* output,
                                                  uint32_t slots) {
  // Only slot exchange is launched from the host. The score exchange is
  // ordered immediately after the router projection in the combined entry.
  constexpr uint64_t bytes = 3ULL * 249920 * 4;
  if (!window || slots != 1 || !input || !output) return -1;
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
