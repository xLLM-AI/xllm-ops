/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

#include <acl/acl.h>

#include <cstdint>
#include <vector>

#include "aclnnop/aclnn_segment_aware_ragged_attention.h"

namespace {
constexpr int64_t kPageSize = 128;

aclTensor* Tensor(void* data,
                  const std::vector<int64_t>& shape,
                  aclDataType dtype) {
  std::vector<int64_t> strides(shape.size(), 1);
  for (int axis = static_cast<int>(shape.size()) - 2; axis >= 0; --axis) {
    strides[axis] = strides[axis + 1] * shape[axis + 1];
  }
  return aclCreateTensor(shape.data(),
                         shape.size(),
                         dtype,
                         strides.data(),
                         0,
                         ACL_FORMAT_ND,
                         shape.data(),
                         shape.size(),
                         data);
}
}  // namespace

extern "C" int RunAccuracyCase(void* const* buffers,
                               const int64_t* geometry,
                               aclrtStream stream) {
  const int64_t tokens = geometry[0], heads = geometry[1],
                kvHeads = geometry[2], dim = geometry[3];
  const int64_t batch = geometry[4], segments = geometry[5],
                pages = geometry[6], maxBlocks = geometry[7];
  const std::vector<int64_t> queryShape{tokens, heads, dim};
  const std::vector<int64_t> kvShape{tokens, kvHeads, dim};
  const std::vector<int64_t> cacheShape{pages, kPageSize, kvHeads, dim};
  aclTensor* tensors[] = {
      Tensor(buffers[0], queryShape, ACL_BF16),
      Tensor(buffers[1], kvShape, ACL_BF16),
      Tensor(buffers[2], kvShape, ACL_BF16),
      Tensor(buffers[3], {batch + 1}, ACL_INT32),
      Tensor(buffers[4], {batch, segments + 1}, ACL_INT32),
      Tensor(buffers[5], {segments}, ACL_INT32),
      Tensor(buffers[6], {batch}, ACL_INT32),
      Tensor(buffers[7], cacheShape, ACL_BF16),
      Tensor(buffers[8], cacheShape, ACL_BF16),
      Tensor(buffers[9], {batch, maxBlocks}, ACL_INT32),
      Tensor(buffers[10], {1}, ACL_FLOAT),
      Tensor(buffers[11], queryShape, ACL_BF16),
  };

  int status = ACL_SUCCESS;
  for (const auto* tensor : tensors) {
    if (tensor == nullptr) {
      status = ACL_ERROR_INVALID_PARAM;
      break;
    }
  }
  uint64_t workspaceBytes = 0;
  aclOpExecutor* executor = nullptr;
  if (status == ACL_SUCCESS) {
    status = aclnnSegmentAwareRaggedAttentionGetWorkspaceSize(tensors[0],
                                                              tensors[1],
                                                              tensors[2],
                                                              tensors[3],
                                                              tensors[4],
                                                              tensors[5],
                                                              tensors[6],
                                                              tensors[7],
                                                              tensors[8],
                                                              tensors[9],
                                                              tensors[10],
                                                              tensors[11],
                                                              &workspaceBytes,
                                                              &executor);
  }
  void* workspace = nullptr;
  if (status == ACL_SUCCESS && workspaceBytes > 0) {
    status = aclrtMalloc(&workspace, workspaceBytes, ACL_MEM_MALLOC_HUGE_FIRST);
  }
  if (status == ACL_SUCCESS) {
    status = aclnnSegmentAwareRaggedAttention(
        workspace, workspaceBytes, executor, stream);
  }
  if (status == ACL_SUCCESS) {
    status = aclrtSynchronizeStream(stream);
  }
  if (workspace != nullptr) {
    aclrtFree(workspace);
  }
  for (auto* tensor : tensors) {
    if (tensor != nullptr) {
      aclDestroyTensor(tensor);
    }
  }
  return status;
}
