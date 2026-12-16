/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

// Host-side session for the four generated ACLNN operators. The application
// owns stream ordering and synchronizes before releasing its single window.
#include <dlfcn.h>

#include <cstdint>
#include <initializer_list>

#include "acl/acl.h"
#include "aclnn_mega_moe_ec_experts.h"
#include "aclnn_mega_moe_ec_router.h"
#include "aclnn_mega_moe_ec_scores.h"
#include "aclnn_mega_moe_ec_slots.h"
#include "mega_moe_ec_profile.h"
#include "shmem.h"

namespace {
using namespace mega_moe_ec;

// Other operators in libcust_opapi.so must remain usable without SHMEM.
struct Shmem {
  void* handle = dlopen("libshmem.so", RTLD_NOW | RTLD_LOCAL);

  template <typename Func>
  Func Load(const char* name) const {
    return handle ? reinterpret_cast<Func>(dlsym(handle, name)) : nullptr;
  }

  decltype(&aclshmemx_get_uniqueid) uniqueId =
      Load<decltype(uniqueId)>("aclshmemx_get_uniqueid");
  decltype(&aclshmemx_set_attr_uniqueid_args) setArgs =
      Load<decltype(setArgs)>("aclshmemx_set_attr_uniqueid_args");
  decltype(&aclshmemx_init_attr) init =
      Load<decltype(init)>("aclshmemx_init_attr");
  decltype(&aclshmem_malloc) allocate =
      Load<decltype(allocate)>("aclshmem_malloc");
  decltype(&aclshmem_free) release = Load<decltype(release)>("aclshmem_free");
  decltype(&aclshmem_finalize) finalize =
      Load<decltype(finalize)>("aclshmem_finalize");
  decltype(&aclshmemx_barrier_all_on_stream) barrier =
      Load<decltype(barrier)>("aclshmemx_barrier_all_on_stream");
  decltype(&shmemx_get_ffts_config) sync =
      Load<decltype(sync)>("util_get_ffts_config");

  bool Available() const {
    return uniqueId && setArgs && init && allocate && release && finalize &&
           barrier && sync;
  }
};

const Shmem& Comm() {
  static const Shmem api;
  return api;
}

struct Session {
  uint8_t* window = nullptr;
  Request request{};
  Schedule plan{};
  int64_t weightNz = 0;
  void* workspace = nullptr;
  uint64_t workspaceSize = 0;
};
Session session;

// A descriptor is a view of the original allocation. In particular, an
// independently allocated contiguous copy would break symmetric addressing.
class Tensor final {
 public:
  Tensor(void* data, aclDataType type, std::initializer_list<int64_t> shape) {
    if (!data || shape.size() > 3) return;
    int64_t strides[3] = {1, 1, 1};
    for (size_t i = shape.size(); i > 1; --i) {
      strides[i - 2] = strides[i - 1] * shape.begin()[i - 1];
    }
    value_ = aclCreateTensor(shape.begin(),
                             shape.size(),
                             type,
                             strides,
                             0,
                             ACL_FORMAT_ND,
                             shape.begin(),
                             shape.size(),
                             data);
  }
  Tensor(const Tensor&) = delete;
  Tensor& operator=(const Tensor&) = delete;
  ~Tensor() {
    if (value_) aclDestroyTensor(value_);
  }
  operator const aclTensor*() const { return value_; }

 private:
  aclTensor* value_ = nullptr;
};

template <class Query, class Launch, class... Args>
int Run(aclrtStream stream, Query query, Launch launch, const Args&... args) {
  uint64_t bytes = 0;
  aclOpExecutor* executor = nullptr;
  int rc = query(args..., &bytes, &executor);
  if (rc) return rc;
  // The kernels use the symmetric window for scratch. Retain any additional
  // workspace requested by ACLNN across calls on this stream.
  if (bytes > session.workspaceSize) {
    void* memory = nullptr;
    rc = aclrtMalloc(&memory, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (rc) return rc;
    if (session.workspace) {
      rc = aclrtFree(session.workspace);
      if (rc) {
        aclrtFree(memory);
        return rc;
      }
    }
    session.workspace = memory;
    session.workspaceSize = bytes;
  }
  return launch(session.workspace, bytes, executor, stream);
}
}  // namespace

extern "C" {
#pragma GCC visibility push(default)

int mega_moe_ec_supports_model(const Request* args) {
  return args && SupportsModel(*args);
}

int mega_moe_ec_plan(const Request* args, Layout* layout) {
  Schedule plan{};
  if (!args || !layout || !SelectSchedule(*args, plan)) return 0;
  *layout = plan.layout;
  return 1;
}

int mega_moe_ec_shmem_unique_id_size() { return sizeof(aclshmemx_uniqueid_t); }

int mega_moe_ec_create_shmem_unique_id(aclshmemx_uniqueid_t* uid) {
  return uid && Comm().Available() ? Comm().uniqueId(uid) : -1;
}

int mega_moe_ec_init_shmem_window(int rank,
                                  const Request* args,
                                  aclshmemx_uniqueid_t* uid,
                                  int weightNz) {
  if (session.window || !args || !uid || rank < 0 ||
      static_cast<uint32_t>(rank) >= args->epSize ||
      (weightNz != 0 && weightNz != 1) ||
      !SelectSchedule(*args, session.plan) || !Comm().Available())
    return -1;
  const auto& comm = Comm();
  const uint64_t bytes = session.plan.layout.windowBytes;
  aclshmemx_init_attr_t attr{};
  attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
  int rc = comm.setArgs(rank, args->epSize, bytes + (64ULL << 20), uid, &attr);
  if (rc) return rc;
  rc = comm.init(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr);
  if (rc) return rc;
  session.window = static_cast<uint8_t*>(comm.allocate(bytes));
  if (!session.window) {
    comm.finalize();
    return -2;
  }
  session.request = *args;
  session.weightNz = weightNz;
  return 0;
}

int mega_moe_ec_release_shmem_window() {
  if (!session.window) return -1;
  int rc = session.workspace ? aclrtFree(session.workspace) : 0;
  Comm().release(session.window);
  session = {};
  int status = Comm().finalize();
  return rc ? rc : status;
}

int mega_moe_ec_publish(aclrtStream stream,
                        void* x,
                        void* router,
                        void* scores) {
  if (!session.window || !x || !router || !scores) return -1;
  const int64_t rows = session.plan.layout.rows;
  const int64_t ep = session.request.epSize;
  const Tensor local(session.window, ACL_BF16, {rows, kExperts});
  int rc = Run(
      stream,
      aclnnMegaMoeEcRouterGetWorkspaceSize,
      aclnnMegaMoeEcRouter,
      Tensor(x, ACL_BF16, {rows, kHidden}),
      Tensor(router, ACL_BF16, {kExperts, kHidden}),
      session.weightNz,
      local,
      Tensor(session.window + session.plan.input, ACL_BF16, {rows, kHidden}));
  if (rc) return rc;
  Comm().barrier(stream);
  rc = Run(stream,
           aclnnMegaMoeEcScoresGetWorkspaceSize,
           aclnnMegaMoeEcScores,
           local,
           Comm().sync(),
           ep,
           Tensor(scores, ACL_BF16, {ep * rows, kExperts}));
  if (!rc) Comm().barrier(stream);
  return rc;
}

int mega_moe_ec_exchange_slots(aclrtStream stream, void* input, void* output) {
  const int64_t stride = session.plan.layout.slotStride;
  const uint64_t bytes = stride * kExperts * sizeof(float);
  if (!session.window || !input || !output || bytes > session.plan.input)
    return -1;
  const int64_t ep = session.request.epSize;
  int rc = aclrtMemcpyAsync(session.window,
                            session.plan.input,
                            input,
                            bytes,
                            ACL_MEMCPY_DEVICE_TO_DEVICE,
                            stream);
  if (rc) return rc;
  Comm().barrier(stream);
  rc = Run(stream,
           aclnnMegaMoeEcSlotsGetWorkspaceSize,
           aclnnMegaMoeEcSlots,
           Tensor(session.window, ACL_FLOAT, {kExperts / ep, ep * stride}),
           Comm().sync(),
           Tensor(output, ACL_FLOAT, {kExperts, stride}));
  if (!rc) Comm().barrier(stream);
  return rc;
}

int mega_moe_ec_forward(aclrtStream stream,
                        void* x,
                        void* ids,
                        void* w1,
                        void* w2,
                        void* sw1,
                        void* sw2,
                        void* gate,
                        void* slots,
                        void* scales,
                        void* offsets,
                        void* output) {
  if (!session.window || !x || !ids || !w1 || !w2 || !sw1 || !sw2 || !gate ||
      !slots || !scales || !offsets || !output)
    return -1;
  const auto& r = session.request;
  const auto& layout = session.plan.layout;
  const int64_t local = kExperts / r.epSize;
  return Run(stream,
             aclnnMegaMoeEcExpertsGetWorkspaceSize,
             aclnnMegaMoeEcExperts,
             Tensor(session.window,
                    ACL_UINT8,
                    {static_cast<int64_t>(layout.windowBytes)}),
             Tensor(x, ACL_BF16, {layout.rows, kHidden}),
             Tensor(ids, ACL_INT32, {local, r.capacity}),
             Tensor(w1, ACL_BF16, {local, 2 * kIntermediate, kHidden}),
             Tensor(w2, ACL_BF16, {local, kHidden, kIntermediate}),
             Tensor(sw1, ACL_BF16, {2 * r.width, kHidden}),
             Tensor(sw2, ACL_BF16, {kHidden, r.width}),
             Tensor(gate, ACL_BF16, {kGateWidth, kHidden}),
             Tensor(slots, ACL_INT32, {layout.rows, kExperts}),
             Tensor(scales, ACL_FLOAT, {layout.rows, kExperts}),
             Tensor(offsets, ACL_FLOAT, {1, r.validTokens}),
             Comm().sync(),
             r.firstCapacity,
             r.routedScale,
             session.weightNz,
             Tensor(output, ACL_BF16, {layout.rows, kHidden}));
}
#pragma GCC visibility pop
}  // extern "C"
