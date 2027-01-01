// Copyright (c) 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0

#pragma once

#include <dlfcn.h>
#include "hccl/hccl.h"

namespace XLLM {
inline bool GroupSize(const char* group, uint32_t& ranks) {
  // The framework owns the communicator. Keep its library loaded across launches.
  static void* const lib = dlopen("libhccl_fwk.so", RTLD_NOW | RTLD_LOCAL);
  if (!lib) {
    return false;
  }
  using Lookup = HcclResult (*)(const char*, HcclComm*);
  static const auto lookup =
      reinterpret_cast<Lookup>(dlsym(lib, "HcomGetCommHandleByGroup"));
  static const auto size = reinterpret_cast<decltype(&HcclGetRankSize)>(
      dlsym(lib, "HcclGetRankSize"));
  HcclComm comm = nullptr;
  return lookup && size && lookup(group, &comm) == HCCL_SUCCESS && comm &&
         size(comm, &ranks) == HCCL_SUCCESS;
}
}  // namespace XLLM
