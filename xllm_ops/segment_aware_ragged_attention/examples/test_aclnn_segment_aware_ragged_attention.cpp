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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "aclnnop/aclnn_segment_aware_ragged_attention.h"

namespace {
constexpr int64_t kHeads = 8;
constexpr int64_t kPageSize = 128;
void Check(int status) {
  if (status != 0) {
    const char* message = aclGetRecentErrMsg();
    std::fprintf(stderr,
                 "ACL status %d: %s\n",
                 status,
                 message == nullptr ? "" : message);
    throw std::runtime_error("ACLNN example failed");
  }
}

class Resources {
 public:
  ~Resources() {
    if (stream != nullptr) {
      aclrtSynchronizeStream(stream);
    }
    for (const auto& buffer : buffers_) {
      if (buffer.tensor != nullptr) {
        aclDestroyTensor(buffer.tensor);
      }
      aclrtFree(buffer.data);
    }
    if (workspace != nullptr) {
      aclrtFree(workspace);
    }
    if (stream != nullptr) {
      aclrtDestroyStream(stream);
    }
    if (deviceSet_) {
      aclrtResetDevice(device_);
    }
    if (initialized_) {
      aclFinalize();
    }
  }

  void Init(int device) {
    Check(aclInit(nullptr));
    initialized_ = true;
    Check(aclrtSetDevice(device));
    device_ = device;
    deviceSet_ = true;
    Check(aclrtCreateStream(&stream));
  }

  template <typename T>
  aclTensor* Tensor(const std::vector<T>& host,
                    const std::vector<int64_t>& shape,
                    aclDataType type) {
    void* data = nullptr;
    const size_t bytes = host.size() * sizeof(T);
    Check(aclrtMalloc(&data, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    buffers_.push_back({data, nullptr});
    Check(aclrtMemcpy(
        data, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    std::vector<int64_t> strides(shape.size(), 1);
    for (int index = static_cast<int>(shape.size()) - 2; index >= 0; --index) {
      strides[index] = strides[index + 1] * shape[index + 1];
    }
    auto* tensor = aclCreateTensor(shape.data(),
                                   shape.size(),
                                   type,
                                   strides.data(),
                                   0,
                                   ACL_FORMAT_ND,
                                   shape.data(),
                                   shape.size(),
                                   data);
    buffers_.back().tensor = tensor;
    if (tensor == nullptr) {
      throw std::runtime_error("aclCreateTensor failed");
    }
    return tensor;
  }

  void ReadLast(std::vector<uint16_t>& output) const {
    const size_t bytes = output.size() * sizeof(uint16_t);
    Check(aclrtMemcpy(output.data(),
                      bytes,
                      buffers_.back().data,
                      bytes,
                      ACL_MEMCPY_DEVICE_TO_HOST));
  }

  void Run(aclOpExecutor* executor, uint64_t bytes) {
    if (bytes > capacity_) {
      if (workspace != nullptr) {
        Check(aclrtFree(workspace));
        workspace = nullptr;
      }
      Check(aclrtMalloc(&workspace, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
      capacity_ = bytes;
    }
    Check(aclnnSegmentAwareRaggedAttention(workspace, bytes, executor, stream));
    Check(aclrtSynchronizeStream(stream));
  }

 private:
  struct Buffer {
    void* data;
    aclTensor* tensor;
  };
  std::vector<Buffer> buffers_;
  aclrtStream stream = nullptr;
  void* workspace = nullptr;
  uint64_t capacity_ = 0;
  bool initialized_ = false;
  bool deviceSet_ = false;
  int device_ = 0;
};

// All values supplied to this conversion are exactly representable in BF16.
uint16_t Bf16(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return static_cast<uint16_t>(bits >> 16);
}

float Float(uint16_t value) {
  const uint32_t bits = static_cast<uint32_t>(value) << 16;
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

struct Geometry {
  int64_t dim;
  int64_t kvHeads;
  int64_t pages;
  std::vector<int32_t> starts, offsets, prefix, table;
  std::vector<int32_t> rules{0, 1, 2, 2};
};

struct Inputs {
  std::vector<uint16_t> q, k, v, kc, vc;
};

Inputs MakeInputs(const Geometry& g) {
  const auto total = g.starts.back();
  Inputs in{
      std::vector<uint16_t>(total * kHeads * g.dim),
      std::vector<uint16_t>(total * g.kvHeads * g.dim),
      std::vector<uint16_t>(total * g.kvHeads * g.dim),
      std::vector<uint16_t>(g.pages * kPageSize * g.kvHeads * g.dim),
      std::vector<uint16_t>(g.pages * kPageSize * g.kvHeads * g.dim),
  };
  for (int64_t token = 0; token < total; ++token) {
    for (int64_t head = 0; head < kHeads; ++head) {
      in.q[(token * kHeads + head) * g.dim] =
          Bf16(0.25f * ((token + 2 * head) % 7 - 3));
    }
    for (int64_t head = 0; head < g.kvHeads; ++head) {
      const auto base = (token * g.kvHeads + head) * g.dim;
      in.k[base] = Bf16(0.25f * ((3 * token + head) % 9 - 4));
      for (int64_t d = 0; d < g.dim; ++d) {
        in.v[base + d] = Bf16(0.0625f * ((5 * token + 2 * head + d) % 13 - 6));
      }
    }
  }
  for (int64_t page = 0; page < g.pages; ++page) {
    for (int64_t token = 0; token < kPageSize; ++token) {
      for (int64_t head = 0; head < g.kvHeads; ++head) {
        const auto base =
            ((page * kPageSize + token) * g.kvHeads + head) * g.dim;
        in.kc[base] = Bf16(0.25f * ((token + page + head) % 9 - 4));
        for (int64_t d = 0; d < g.dim; ++d) {
          in.vc[base + d] =
              Bf16(0.0625f * ((token + 3 * d + 2 * head) % 7 + 2 * page));
        }
      }
    }
  }
  return in;
}

void Verify(const char* name,
            const Geometry& g,
            const Inputs& in,
            float scale,
            const std::vector<uint16_t>& out) {
  const auto segments = g.rules.size();
  const auto maxBlocks = g.table.size() / g.prefix.size();
  for (size_t b = 0; b < g.prefix.size(); ++b) {
    const auto first = g.starts[b];
    const auto cached = g.prefix[b];
    const auto offsets = g.offsets.begin() + b * (segments + 1);
    for (int64_t q = first; q < g.starts[b + 1]; ++q) {
      const auto row = cached + q - first;
      const auto segment =
          std::upper_bound(offsets, offsets + segments + 1, row) - offsets - 1;
      const int rule = g.rules[segment];
      const auto end = rule == 0 ? row + 1 : offsets[segment + (rule == 1)];
      const auto visible = end + (rule == 2);
      for (int64_t head = 0; head < kHeads; ++head) {
        const auto queryBase = (q * kHeads + head) * g.dim;
        const auto kvHead = head / (kHeads / g.kvHeads);
        std::vector<double> scores(visible);
        std::vector<const uint16_t*> values(visible);
        for (int64_t i = 0; i < visible; ++i) {
          const auto col = i < end ? i : row;
          const bool hit = col < cached;
          const int64_t token =
              hit ? g.table[b * maxBlocks + col / kPageSize] * kPageSize +
                        col % kPageSize
                  : first + col - cached;
          const auto kvBase = (token * g.kvHeads + kvHead) * g.dim;
          const auto& keys = hit ? in.kc : in.k;
          values[i] = (hit ? in.vc : in.v).data() + kvBase;
          double dot = 0.0;
          for (int64_t d = 0; d < g.dim; ++d) {
            dot += static_cast<double>(Float(in.q[queryBase + d])) *
                   Float(keys[kvBase + d]);
          }
          scores[i] = dot * scale;
        }
        const double maximum = *std::max_element(scores.begin(), scores.end());
        double sum = 0.0;
        for (double& score : scores) {
          score = std::exp(score - maximum);
          sum += score;
        }
        const double tolerance = rule == 2 ? 5e-3 : 1e-2;
        for (int64_t d = 0; d < g.dim; ++d) {
          double expected = 0.0;
          for (int64_t i = 0; i < visible; ++i) {
            expected += scores[i] * Float(values[i][d]);
          }
          expected /= sum;
          const double actual = Float(out[queryBase + d]);
          if (!(std::abs(actual - expected) < tolerance)) {
            std::fprintf(
                stderr,
                "%s: q=%lld head=%lld dim=%lld, actual=%g expected=%g\n",
                name,
                static_cast<long long>(q),
                static_cast<long long>(head),
                static_cast<long long>(d),
                actual,
                expected);
            throw std::runtime_error(
                "Attention output differs from the CPU reference");
          }
        }
      }
    }
  }
}

void RunCase(Resources& resources,
             const char* name,
             const Geometry& g,
             const Inputs& in,
             float scale,
             bool scalar) {
  const int64_t total = g.starts.back();
  const int64_t batch = g.prefix.size();
  const int64_t segments = g.rules.size();
  const int64_t maxBlocks = g.table.size() / g.prefix.size();
  const std::vector<int64_t> qShape{total, kHeads, g.dim};
  const std::vector<int64_t> kvShape{total, g.kvHeads, g.dim};
  const std::vector<int64_t> cacheShape{g.pages, kPageSize, g.kvHeads, g.dim};
  auto* query = resources.Tensor(in.q, qShape, ACL_BF16);
  auto* key = resources.Tensor(in.k, kvShape, ACL_BF16);
  auto* value = resources.Tensor(in.v, kvShape, ACL_BF16);
  auto* starts = resources.Tensor(g.starts, {batch + 1}, ACL_INT32);
  auto* offsets = resources.Tensor(g.offsets, {batch, segments + 1}, ACL_INT32);
  auto* rules = resources.Tensor(g.rules, {segments}, ACL_INT32);
  auto* prefix = resources.Tensor(g.prefix, {batch}, ACL_INT32);
  auto* keyCache = resources.Tensor(in.kc, cacheShape, ACL_BF16);
  auto* valueCache = resources.Tensor(in.vc, cacheShape, ACL_BF16);
  auto* table = resources.Tensor(g.table, {batch, maxBlocks}, ACL_INT32);
  auto* scaleTensor = resources.Tensor<float>(
      {scale},
      scalar ? std::vector<int64_t>{} : std::vector<int64_t>{1},
      ACL_FLOAT);
  std::vector<uint16_t> out(in.q.size(), 0x7fc0);
  auto* output = resources.Tensor(out, qShape, ACL_BF16);
  uint64_t workspaceBytes = 0;
  aclOpExecutor* executor = nullptr;
  Check(aclnnSegmentAwareRaggedAttentionGetWorkspaceSize(query,
                                                         key,
                                                         value,
                                                         starts,
                                                         offsets,
                                                         rules,
                                                         prefix,
                                                         keyCache,
                                                         valueCache,
                                                         table,
                                                         scaleTensor,
                                                         output,
                                                         &workspaceBytes,
                                                         &executor));
  resources.Run(executor, workspaceBytes);
  resources.ReadLast(out);
  Verify(name, g, in, scale, out);
  std::printf("SegmentAwareRaggedAttention: PASS (%s)\n", name);
}
}  // namespace

int main(int argc, char** argv) {
  Resources resources;
  try {
    resources.Init(argc > 1 ? std::atoi(argv[1]) : 0);
    const Geometry contiguous{32, 8, 1, {0, 8}, {0, 2, 4, 6, 8}, {0}, {-1}};
    RunCase(resources,
            "rule 0/1/2, scalar scale",
            contiguous,
            MakeInputs(contiguous),
            1.0f / std::sqrt(32.0f),
            true);
    const Geometry paged{64,
                         2,
                         2,
                         {0, 21, 49},
                         {0, 128, 136, 140, 149, 0, 12, 20, 23, 28},
                         {128, 0},
                         {1, -1}};
    RunCase(resources,
            "paged GQA4, heterogeneous batch",
            paged,
            MakeInputs(paged),
            0.125f,
            false);

    const Geometry largeScale{
        128, 8, 1, {0, 152}, {0, 128, 136, 140, 152}, {0}, {-1}};
    Inputs in = MakeInputs(largeScale);
    std::fill(in.q.begin(), in.q.end(), 0);
    std::fill(in.k.begin(), in.k.end(), 0);
    std::fill(in.v.begin(), in.v.end(), 0);
    in.q[136 * kHeads * largeScale.dim] = Bf16(2.0f);
    in.q[137 * kHeads * largeScale.dim] = Bf16(0x1p-126f);
    in.k.front() = Bf16(2.0f);
    in.v.front() = Bf16(1.0f);
    RunCase(resources,
            "large positive finite scale",
            largeScale,
            in,
            0x1p127f,
            false);
    in.k.front() = Bf16(-2.0f);
    RunCase(resources,
            "large negative finite scale",
            largeScale,
            in,
            -0x1p127f,
            true);

    const Geometry singleCausal{32, 8, 1, {0, 131}, {0, 131}, {0}, {-1}, {0}};
    RunCase(resources,
            "single causal segment, small stream",
            singleCausal,
            MakeInputs(singleCausal),
            1.0f / std::sqrt(32.0f),
            true);
    const Geometry singleInteraction{
        128, 4, 1, {0, 137, 266}, {0, 137, 0, 129}, {0, 0}, {-1, -1}, {1}};
    RunCase(resources,
            "single interaction segment, batched complex stream",
            singleInteraction,
            MakeInputs(singleInteraction),
            1.0f / std::sqrt(128.0f),
            false);
    const Geometry singleDiagonal{
        64, 2, 1, {0, 135, 264}, {0, 135, 0, 129}, {0, 0}, {-1, -1}, {2}};
    RunCase(resources,
            "single diagonal segment, batched paired",
            singleDiagonal,
            MakeInputs(singleDiagonal),
            0.125f,
            false);

    const Geometry prefixEpoch{128,
                               2,
                               4,
                               {0, 197},
                               {0, 512, 549, 575, 611, 657, 709},
                               {512},
                               {2, 0, 3, 1},
                               {0, 1, 2, 2, 2, 2}};
    RunCase(resources,
            "tiling key 3, paged prefix epoch",
            prefixEpoch,
            MakeInputs(prefixEpoch),
            1.0f / std::sqrt(128.0f),
            false);
    const Geometry complexStream{128,
                                 4,
                                 1,
                                 {0, 153, 300},
                                 {0, 129, 144, 150, 153, 0, 130, 140, 142, 147},
                                 {0, 0},
                                 {-1, -1}};
    RunCase(resources,
            "tiling key 4, heterogeneous complex stream",
            complexStream,
            MakeInputs(complexStream),
            1.0f / std::sqrt(128.0f),
            false);
    const Geometry pairedEpoch{128,
                               2,
                               1,
                               {0, 373},
                               {0, 128, 145, 205, 264, 321, 373},
                               {0},
                               {-1},
                               {0, 1, 2, 2, 2, 2}};
    RunCase(resources,
            "tiling key 5, paired epoch",
            pairedEpoch,
            MakeInputs(pairedEpoch),
            1.0f / std::sqrt(128.0f),
            false);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
