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

#include "segment_aware_ragged_attention_tiling.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

#ifndef SARA_CORE_LIMIT
#define SARA_CORE_LIMIT 0
#endif

namespace {
constexpr char kOpName[] = "SegmentAwareRaggedAttention";
constexpr uint32_t kBlock = 128;
constexpr uint32_t kStages = 32;
constexpr uint32_t kCrossInterval = 4;
constexpr uint64_t kSystemWorkspace = 16ULL * 1024ULL * 1024ULL;
constexpr uint32_t kQuery = 0;
constexpr uint32_t kKey = 1;
constexpr uint32_t kValue = 2;
constexpr uint32_t kQueryStarts = 3;
constexpr uint32_t kOffsets = 4;
constexpr uint32_t kRules = 5;
constexpr uint32_t kPrefix = 6;
constexpr uint32_t kKeyCache = 7;
constexpr uint32_t kValueCache = 8;
constexpr uint32_t kBlockTable = 9;
constexpr uint32_t kScale = 10;
constexpr const char* kInputNames[] = {"query",
                                       "key",
                                       "value",
                                       "q_seq_starts",
                                       "segment_offsets",
                                       "segment_rules",
                                       "prefix_lens",
                                       "key_cache",
                                       "value_cache",
                                       "block_table",
                                       "sm_scale"};

bool CheckRank(const gert::Shape& shape, uint32_t index, size_t expected) {
  if (shape.GetDimNum() == expected) {
    return true;
  }
  OP_LOGE(kOpName,
          "%s rank is %zu, expected %zu",
          kInputNames[index],
          shape.GetDimNum(),
          expected);
  return false;
}

bool CheckDim(const gert::Shape& shape,
              uint32_t index,
              size_t axis,
              int64_t expected) {
  const int64_t actual = shape.GetDim(axis);
  if (actual == expected) {
    return true;
  }
  OP_LOGE(kOpName,
          "%s dimension %zu is %ld, expected %ld",
          kInputNames[index],
          axis,
          actual,
          expected);
  return false;
}

bool CheckBf16(const gert::CompileTimeTensorDesc& desc, uint32_t index) {
  if (desc.GetDataType() == ge::DT_BF16) {
    return true;
  }
  OP_LOGE(kOpName,
          "%s dtype is %d, expected BF16",
          kInputNames[index],
          static_cast<int>(desc.GetDataType()));
  return false;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
  const gert::StorageShape* shapes[kScale + 1];
  for (uint32_t index = 0; index <= kScale; ++index) {
    shapes[index] = context->GetInputShape(index);
    if (shapes[index] == nullptr) {
      OP_LOGE(kOpName, "Missing input shape for %s", kInputNames[index]);
      return ge::GRAPH_FAILED;
    }
  }
  const auto* queryDesc = context->GetInputDesc(kQuery);
  const auto* keyDesc = context->GetInputDesc(kKey);
  if (queryDesc == nullptr || keyDesc == nullptr) {
    OP_LOGE(kOpName,
            "Missing dtype descriptor for %s",
            queryDesc == nullptr ? "query" : "key");
    return ge::GRAPH_FAILED;
  }
  auto* platformInfo = context->GetPlatformInfo();
  if (platformInfo == nullptr) {
    OP_LOGE(kOpName, "Missing platform information; Ascend 950 is required");
    return ge::GRAPH_FAILED;
  }

  const auto& query = shapes[kQuery]->GetStorageShape();
  const auto& key = shapes[kKey]->GetStorageShape();
  const auto& value = shapes[kValue]->GetStorageShape();
  const auto& queryStarts = shapes[kQueryStarts]->GetStorageShape();
  const auto& offsets = shapes[kOffsets]->GetStorageShape();
  const auto& rules = shapes[kRules]->GetStorageShape();
  const auto& prefix = shapes[kPrefix]->GetStorageShape();
  const auto& keyCache = shapes[kKeyCache]->GetStorageShape();
  const auto& valueCache = shapes[kValueCache]->GetStorageShape();
  const auto& blockTable = shapes[kBlockTable]->GetStorageShape();
  const auto& scale = shapes[kScale]->GetStorageShape();

  constexpr size_t ranks[] = {3, 3, 3, 1, 2, 1, 1, 4, 4, 2};
  for (uint32_t index = 0; index < kScale; ++index) {
    if (!CheckRank(shapes[index]->GetStorageShape(), index, ranks[index])) {
      return ge::GRAPH_FAILED;
    }
  }
  if (scale.GetDimNum() > 1 ||
      (scale.GetDimNum() == 1 && scale.GetDim(0) != 1)) {
    OP_LOGE(kOpName,
            "sm_scale rank is %zu, first dimension is %ld, expected a scalar "
            "or [1]",
            scale.GetDimNum(),
            scale.GetDimNum() == 0 ? 0 : scale.GetDim(0));
    return ge::GRAPH_FAILED;
  }

  const int64_t totalQ = query.GetDim(0);
  const int64_t numQHeads = query.GetDim(1);
  const int64_t numKVHeads = key.GetDim(1);
  const int64_t headDim = query.GetDim(2);
  if (totalQ <= 0 || totalQ > std::numeric_limits<int32_t>::max()) {
    OP_LOGE(kOpName,
            "query token count is %ld, expected a value in [1, %d]",
            totalQ,
            std::numeric_limits<int32_t>::max());
    return ge::GRAPH_FAILED;
  }
  if (numQHeads != 8 || numKVHeads <= 0 || numQHeads % numKVHeads != 0) {
    OP_LOGE(kOpName,
            "query and key head counts are %ld and %ld, expected 8 and one of "
            "{1, 2, 4, 8}",
            numQHeads,
            numKVHeads);
    return ge::GRAPH_FAILED;
  }
  if (headDim != 32 && headDim != 64 && headDim != 128) {
    OP_LOGE(kOpName,
            "query head_dim is %ld, expected one of {32, 64, 128}",
            headDim);
    return ge::GRAPH_FAILED;
  }
  if (!CheckBf16(*queryDesc, kQuery) || !CheckBf16(*keyDesc, kKey)) {
    return ge::GRAPH_FAILED;
  }

  const int64_t requests = offsets.GetDim(0);
  const int64_t offsetColumns = offsets.GetDim(1);
  if (requests < 1 || offsetColumns < 2) {
    OP_LOGE(kOpName,
            "segment_offsets shape is [%ld, %ld], expected at least one "
            "request and two boundaries",
            requests,
            offsetColumns);
    return ge::GRAPH_FAILED;
  }
  if (blockTable.GetDim(1) <= 0 || keyCache.GetDim(0) <= 0) {
    OP_LOGE(kOpName,
            "block_table width is %ld and key_cache page count is %ld, both "
            "must be positive",
            blockTable.GetDim(1),
            keyCache.GetDim(0));
    return ge::GRAPH_FAILED;
  }

  if (!CheckDim(key, kKey, 0, totalQ) || !CheckDim(key, kKey, 2, headDim) ||
      !CheckDim(value, kValue, 0, totalQ) ||
      !CheckDim(value, kValue, 1, numKVHeads) ||
      !CheckDim(value, kValue, 2, headDim)) {
    return ge::GRAPH_FAILED;
  }
  if (!CheckDim(queryStarts, kQueryStarts, 0, requests + 1) ||
      !CheckDim(rules, kRules, 0, offsetColumns - 1) ||
      !CheckDim(prefix, kPrefix, 0, requests) ||
      !CheckDim(blockTable, kBlockTable, 0, requests)) {
    return ge::GRAPH_FAILED;
  }
  if (!CheckDim(keyCache, kKeyCache, 1, kBlock) ||
      !CheckDim(keyCache, kKeyCache, 2, numKVHeads) ||
      !CheckDim(keyCache, kKeyCache, 3, headDim) ||
      !CheckDim(valueCache, kValueCache, 0, keyCache.GetDim(0)) ||
      !CheckDim(valueCache, kValueCache, 1, kBlock) ||
      !CheckDim(valueCache, kValueCache, 2, numKVHeads) ||
      !CheckDim(valueCache, kValueCache, 3, headDim)) {
    return ge::GRAPH_FAILED;
  }

  platform_ascendc::PlatformAscendC platform(platformInfo);
  const auto socVersion = platform.GetSocVersion();
  if (socVersion != platform_ascendc::SocVersion::ASCEND950) {
    OP_LOGE(kOpName,
            "Platform SoC version is %d, expected Ascend 950",
            static_cast<int>(socVersion));
    return ge::GRAPH_FAILED;
  }
  const uint32_t physicalCoreNum = std::max(1U, platform.GetCoreNumAic());
  const uint32_t usedCoreNum =
      SARA_CORE_LIMIT == 0
          ? physicalCoreNum
          : std::min(physicalCoreNum, static_cast<uint32_t>(SARA_CORE_LIMIT));
  const uint32_t batch = static_cast<uint32_t>(offsets.GetDim(0));
  const uint32_t maxSegs = static_cast<uint32_t>(offsets.GetDim(1) - 1);
  const uint32_t maxBlocks = static_cast<uint32_t>(blockTable.GetDim(1));

  SegmentAwareRaggedAttentionTilingData tiling;
  tiling.set_batch(batch);
  tiling.set_totalQ(static_cast<uint32_t>(query.GetDim(0)));
  tiling.set_numKVHeads(static_cast<uint32_t>(numKVHeads));
  tiling.set_headDim(static_cast<uint32_t>(headDim));
  tiling.set_maxBlocks(maxBlocks);
  tiling.set_maxSegs(maxSegs);
  tiling.set_numStages(kStages);
  tiling.set_usedCoreNum(usedCoreNum);
  tiling.set_kvGroup(static_cast<uint32_t>(numQHeads / numKVHeads));
  tiling.set_crossInterval(kCrossInterval);

  constexpr uint64_t scoreTileElements = uint64_t{kBlock} * kBlock;
  const uint64_t bf16ScoreBytes = scoreTileElements * 2 * sizeof(uint16_t);
  const uint64_t fp32ScoreBytes = scoreTileElements * sizeof(float);
  const uint64_t outputBytes = uint64_t{kBlock} * headDim * sizeof(uint16_t);
  const uint64_t perCoreBytes = static_cast<uint64_t>(kStages) *
                                (bf16ScoreBytes + outputBytes + fp32ScoreBytes);
  const uint64_t workspaceBytes =
      kSystemWorkspace + static_cast<uint64_t>(usedCoreNum) * perCoreBytes +
      ScoreGuardWorkspaceBytes(usedCoreNum);

  context->SetBlockDim(usedCoreNum);
  // Separate compilation keeps the prefix scalar planning and flag state
  // outside the ordinary stream kernel. Data-dependent checks stay on device.
  const bool prefixEpochShape =
      headDim == 128 && batch == 1 && (maxBlocks == 4 || maxBlocks == 8) &&
      maxSegs >= 6 && maxSegs <= 30 && query.GetDim(0) <= 7168;
  const bool complexStreamShape = headDim == 128 && (batch > 1 || maxSegs > 64);
  const int64_t pairedQueryTiles = (query.GetDim(0) + kBlock - 1) / kBlock;
  const bool pairedEpochShape =
      headDim == 128 && batch == 1 && maxSegs >= 4 && maxSegs <= 30 &&
      query.GetDim(0) <= 8192 &&
      (maxSegs >= 6 ||
       (pairedQueryTiles >= static_cast<int64_t>(usedCoreNum) - 2 &&
        pairedQueryTiles <= usedCoreNum));
  context->SetTilingKey(prefixEpochShape     ? 3
                        : complexStreamShape ? 4
                        : pairedEpochShape   ? 5
                                             : 2);
  auto* workspaceSizes = context->GetWorkspaceSizes(1);
  auto* rawTilingData = context->GetRawTilingData();
  if (workspaceSizes == nullptr || rawTilingData == nullptr ||
      rawTilingData->GetData() == nullptr) {
    OP_LOGE(kOpName,
            "Missing %s buffer",
            workspaceSizes == nullptr ? "workspace size" : "tiling data");
    return ge::GRAPH_FAILED;
  }
  if (rawTilingData->GetCapacity() < tiling.GetDataSize()) {
    OP_LOGE(kOpName,
            "Tiling data buffer has %zu bytes, expected at least %zu",
            rawTilingData->GetCapacity(),
            static_cast<size_t>(tiling.GetDataSize()));
    return ge::GRAPH_FAILED;
  }
  workspaceSizes[0] = workspaceBytes;
  tiling.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
  rawTilingData->SetDataSize(tiling.GetDataSize());
  return ge::GRAPH_SUCCESS;
}

struct SegmentAwareRaggedAttentionCompileInfo {};

static ge::graphStatus TilingParseForSegmentAwareRaggedAttention(
    gert::TilingParseContext*) {
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SegmentAwareRaggedAttention)
    .Tiling(TilingFunc)
    .TilingParse<SegmentAwareRaggedAttentionCompileInfo>(
        TilingParseForSegmentAwareRaggedAttention);
}  // namespace optiling
