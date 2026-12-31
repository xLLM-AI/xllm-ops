/* Copyright 2025 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://gitcode.com/xLLM-AI/xllm_ops/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "x_attention_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <iostream>

#define OP_LOGE(nodeName, fmt, ...) \
  printf(fmt, ##__VA_ARGS__);       \
  printf("\n")


namespace optiling {

enum InputIndex {
    QUERY = 0,
    SHARED_KEY_BLOCK,
    SHARED_VALUE_BLOCK,
    UNSHARED_KEY_BLOCK,
    UNSHARED_VALUE_BLOCK,
    UNSHARED_BLOCK_TABLE,
    SHARED_KV_LENS,
    DECODE_STEP,
    SHARED_BLOCK_TABLE,
};

constexpr int32_t NUM2 = 2;
constexpr int32_t NUM3 = 3;
constexpr int32_t NUM4 = 4;
constexpr int32_t UNSHARED_Q_TILE = 128;
constexpr int32_t Q_S_BLOCK_TILE = 128;
constexpr int32_t BLOCK_SIZE = 128;
constexpr int32_t FLOAT_BLOCK_SIZE = 8;
constexpr int32_t SCALE_VALUE_ATTR_INDEX = 0;

#if defined(CATLASS_ARCH) && (CATLASS_ARCH == 3510)
// ============================================================================
// A5(Ascend950/DAV_3510) tiling implementation
// ============================================================================
constexpr int32_t UNSHARED_KV_TILE = 128;
constexpr int32_t COMBINE_MAX_ROW_NUM_PER_LOOP = 64;
constexpr int32_t SHARED_KV_TILE = 128;

class TilingXAttentionFunc {
  public:
    explicit TilingXAttentionFunc(gert::TilingContext* tiling_context)
        : tiling_context_(tiling_context) {}
    ge::graphStatus RunTiling();
  private:
    uint64_t GetTilingKey() const;
  private:
    XAttentionTilingData tiling_data_;
    gert::TilingContext* tiling_context_ = nullptr;
    uint32_t sharedBlockDim = 0;
    uint32_t unsharedBlockDim = 0;
    uint32_t cubeCoreNum;
    uint32_t vecCoreNum;
    uint64_t ubSize;
    bool isSharedPaged{false};
    bool isUnsharedPaged{false};
    uint32_t inputDtype{0};
    ge::graphStatus ParseInputShapeAndAttrs();
    ge::graphStatus FillBasicTilingData();
    ge::graphStatus FillBasicTilingData4NewKind();
    void FillSharedSplitCoreTilingData();
    void FillUnsharedSplitCoreTilingData();
    void FillCombineScaleTilingData();
    void BalanceAicore();
    void SetWorkspaces();
};


void TilingXAttentionFunc::BalanceAicore()
{
  sharedBlockDim = cubeCoreNum / 2;
  unsharedBlockDim = cubeCoreNum - sharedBlockDim;

  auto beamSize = tiling_data_.baseInfo.get_beamSize();
  auto kvHeads = tiling_data_.baseInfo.get_kvHeads();
  auto groupSize = tiling_data_.baseInfo.get_groupSize();
  auto batchSize = tiling_data_.baseInfo.get_batchSize();
  auto maxDecodeStep = tiling_data_.baseInfo.get_maxDecodeStep();
  if (beamSize == 0 || kvHeads == 0 || groupSize == 0 || batchSize == 0 || maxDecodeStep == 0) {
    return;
  }

  uint32_t perBatchHeadTaskNum = (beamSize + Q_S_BLOCK_TILE - 1) / Q_S_BLOCK_TILE;
  uint32_t sharedTaskNum = perBatchHeadTaskNum * tiling_data_.baseInfo.get_qHeads() * batchSize;
  uint32_t totalGroupCount = beamSize * kvHeads;
  uint32_t maxGroupCountPerLoop = std::min(UNSHARED_Q_TILE / groupSize, UNSHARED_KV_TILE / maxDecodeStep);
  while (maxGroupCountPerLoop > 1 && (totalGroupCount % maxGroupCountPerLoop != 0)) {
    --maxGroupCountPerLoop;
  }
  if (maxGroupCountPerLoop == 0) {
    return;
  }
  uint32_t perBatchTaskNum = totalGroupCount / maxGroupCountPerLoop;
  uint32_t unsharedTaskNum = perBatchTaskNum * batchSize;

  int32_t avgSharedKv = isSharedPaged
                            ? static_cast<int32_t>(tiling_data_.sharedInfo.get_maxBlocksPerBatch() *
                                                   tiling_data_.sharedInfo.get_blockSize())
                            : tiling_data_.baseInfo.get_sharedKvTokens() / static_cast<int32_t>(batchSize);
  if (avgSharedKv <= 0) {
    avgSharedKv = SHARED_KV_TILE;
  }
  // Shared tasks are KV-streaming bound, so their cost scales with the average
  // KV length per task. Unshared tasks have a fixed per-task pipeline overhead
  // plus a cost proportional to the tile work (blockQ * blockKv).
  constexpr uint64_t SHARED_COST_SCALE = 1024;
  constexpr uint64_t UNSHARED_FIXED_COST = 80000;
  constexpr uint64_t UNSHARED_WORK_WEIGHT = 8;
  uint64_t sharedTaskCost = static_cast<uint64_t>(avgSharedKv) * SHARED_COST_SCALE;
  uint64_t unsharedBlockQ = static_cast<uint64_t>(maxGroupCountPerLoop) * groupSize;
  uint64_t unsharedBlockKv = static_cast<uint64_t>(maxGroupCountPerLoop) * maxDecodeStep;
  uint64_t unsharedTaskCost =
      UNSHARED_FIXED_COST + unsharedBlockQ * unsharedBlockKv * UNSHARED_WORK_WEIGHT;

  uint64_t bestTime = ~0ULL;
  uint64_t bestSum = ~0ULL;
  uint32_t bestShared = cubeCoreNum / 2;
  for (uint32_t s = 1; s < cubeCoreNum; ++s) {
    uint32_t u = cubeCoreNum - s;
    uint64_t sharedPerCoreTaskNum = (sharedTaskNum + s - 1) / s;
    uint64_t unsharedPerCoreTaskNum = (unsharedTaskNum + u - 1) / u;
    uint64_t sharedTime = sharedPerCoreTaskNum * sharedTaskCost;
    uint64_t unsharedTime = unsharedPerCoreTaskNum * unsharedTaskCost;
    uint64_t curTime = std::max(sharedTime, unsharedTime);
    uint64_t curSum = sharedTime + unsharedTime;
    if (curTime < bestTime || (curTime == bestTime && curSum < bestSum)) {
      bestTime = curTime;
      bestSum = curSum;
      bestShared = s;
    }
  }
  sharedBlockDim = bestShared;
  unsharedBlockDim = cubeCoreNum - sharedBlockDim;
  return;
}

void TilingXAttentionFunc::FillUnsharedSplitCoreTilingData()
{
  auto kvBatchStride = tiling_data_.baseInfo.get_beamSize() *
                       tiling_data_.baseInfo.get_kvHeads() *
                       tiling_data_.baseInfo.get_maxDecodeStep() *
                       tiling_data_.baseInfo.get_headDim();
  tiling_data_.unsharedInfo.set_kvBatchStride(kvBatchStride);

  tiling_data_.unsharedInfo.set_usedCoreNum(unsharedBlockDim);
  auto groupSize = tiling_data_.baseInfo.get_groupSize();
  uint32_t totalGroupCount = tiling_data_.baseInfo.get_beamSize() * tiling_data_.baseInfo.get_kvHeads();
  uint32_t maxGroupCountPerLoop = std::min(UNSHARED_Q_TILE / groupSize, UNSHARED_KV_TILE / tiling_data_.baseInfo.get_maxDecodeStep());
  while (maxGroupCountPerLoop > 1 && (totalGroupCount % maxGroupCountPerLoop != 0)) {
    --maxGroupCountPerLoop;
  }
  tiling_data_.unsharedInfo.set_groupCountPerLoop(maxGroupCountPerLoop);
  uint32_t perBatchTaskNum = totalGroupCount / maxGroupCountPerLoop;
  uint32_t totalTaskNum = perBatchTaskNum * tiling_data_.baseInfo.get_batchSize();
  uint32_t perCoreTaskNum = (totalTaskNum + unsharedBlockDim - 1) / unsharedBlockDim;
  tiling_data_.unsharedInfo.set_perBatchTaskNum(perBatchTaskNum);
  tiling_data_.unsharedInfo.set_perCoreTaskNum(perCoreTaskNum);
  tiling_data_.unsharedInfo.set_totalTaskNum(totalTaskNum);
}

void TilingXAttentionFunc::SetWorkspaces()
{
  auto platform_info =
      platform_ascendc::PlatformAscendC(tiling_context_->GetPlatformInfo());
  size_t systemWorkspaceSize = static_cast<size_t>(platform_info.GetLibApiWorkSpaceSize());
  size_t userWorkspaceSize = 0;

  auto totalTokensQ = tiling_data_.baseInfo.get_totalTokensQ();
  auto qHeads = tiling_data_.baseInfo.get_qHeads();
  auto headDim = tiling_data_.baseInfo.get_headDim();
  uint64_t qOSize = totalTokensQ * qHeads * headDim * sizeof(float);
  uint64_t sumMaxSize = totalTokensQ * qHeads * sizeof(float);
  uint64_t sharedWorkspaceSize = qOSize + sumMaxSize * 2;
  userWorkspaceSize = sharedWorkspaceSize * 2;
  tiling_data_.set_qOSize(qOSize);
  tiling_data_.set_sumMaxSize(sumMaxSize);
  tiling_data_.set_sharedWorkspaceSize(sharedWorkspaceSize);

  size_t* workspace = tiling_context_->GetWorkspaceSizes(1);
  workspace[0] = systemWorkspaceSize + userWorkspaceSize;
}

void TilingXAttentionFunc::FillCombineScaleTilingData()
{
  auto totalTokensQ = tiling_data_.baseInfo.get_totalTokensQ();
  auto headDim = tiling_data_.baseInfo.get_headDim();
  auto qHeads = tiling_data_.baseInfo.get_qHeads();
  int32_t rowNum = totalTokensQ * qHeads;
  int32_t bufferNum = 2;
  // sharedMax、sharedSum、unsharedMax、unsharedSum
  uint64_t maxReduceUbSize = COMBINE_MAX_ROW_NUM_PER_LOOP * sizeof(float) * (bufferNum * 4 + 3);
  uint64_t remainUbSize = ubSize - maxReduceUbSize;
  int32_t rowPerLoop = remainUbSize / (sizeof(float) * 3 * headDim * bufferNum);
  if (rowPerLoop > COMBINE_MAX_ROW_NUM_PER_LOOP) {
    rowPerLoop = COMBINE_MAX_ROW_NUM_PER_LOOP;
  }

  int32_t totalTaskNum = (rowNum + rowPerLoop - 1) / rowPerLoop;
  int32_t combineUsedCoreNum;
  int32_t combineFormerCoreNum;
  int32_t combineFormerTaskNum;
  int32_t combineTailTaskNum;

  if (totalTaskNum <= vecCoreNum) {
    combineUsedCoreNum = totalTaskNum;
    combineFormerCoreNum = 0;
    combineFormerTaskNum = 1;
    combineTailTaskNum = 1;
  } else {
    combineUsedCoreNum = vecCoreNum;
    int32_t taskNumPerCore = totalTaskNum / combineUsedCoreNum;
    int32_t taskNumTailPerCore = totalTaskNum % combineUsedCoreNum;
    combineFormerCoreNum = taskNumTailPerCore;
    combineFormerTaskNum = taskNumPerCore + 1;
    combineTailTaskNum = taskNumPerCore;
  }

  tiling_data_.combineInfo.set_rowPerLoop(rowPerLoop);
  tiling_data_.combineInfo.set_rowNum(rowNum);
  tiling_data_.combineInfo.set_totalTaskNum(totalTaskNum);
  tiling_data_.combineInfo.set_formerCoreNum(combineFormerCoreNum);
  tiling_data_.combineInfo.set_formerTaskNum(combineFormerTaskNum);
  tiling_data_.combineInfo.set_tailTaskNum(combineTailTaskNum);
  tiling_data_.combineInfo.set_usedCoreNum(combineUsedCoreNum);
}

void TilingXAttentionFunc::FillSharedSplitCoreTilingData()
{
  tiling_data_.sharedInfo.set_usedCoreNum(sharedBlockDim);
  auto beamSize = tiling_data_.baseInfo.get_beamSize();
  auto qHeads = tiling_data_.baseInfo.get_qHeads();
  auto batchSize = tiling_data_.baseInfo.get_batchSize();
  int32_t perBatchHeadTaskNum = (beamSize + Q_S_BLOCK_TILE - 1) / Q_S_BLOCK_TILE;
  int32_t totalTaskNum = perBatchHeadTaskNum * qHeads * batchSize;
  int32_t perCoreTaskNum = (totalTaskNum + sharedBlockDim - 1) / sharedBlockDim;
  tiling_data_.sharedInfo.set_totalTaskNum(totalTaskNum);
  tiling_data_.sharedInfo.set_perBatchHeadTaskNum(perBatchHeadTaskNum);
  tiling_data_.sharedInfo.set_perCoreTaskNum(perCoreTaskNum);
}

ge::graphStatus TilingXAttentionFunc::FillBasicTilingData()
{
  auto queryShape = tiling_context_->GetInputShape(QUERY)->GetStorageShape();
  auto sharedKeyBlockShape = tiling_context_->GetInputShape(SHARED_KEY_BLOCK)->GetStorageShape();
  auto unsharedKeyBlockShape = tiling_context_->GetInputShape(UNSHARED_KEY_BLOCK)->GetStorageShape();
  auto sharedKvLenShape = tiling_context_->GetInputShape(SHARED_KV_LENS)->GetStorageShape();
  auto sharedBlockTableShape = tiling_context_->GetOptionalInputShape(SHARED_BLOCK_TABLE)->GetStorageShape();

  if (queryShape.GetDimNum() != NUM3 || sharedKeyBlockShape.GetDimNum() != NUM4 ||
      unsharedKeyBlockShape.GetDimNum() != NUM4 || sharedBlockTableShape.GetDimNum() != NUM2 ||
      sharedKvLenShape.GetDimNum() != 1) {
    OP_LOGE(tiling_context_->GetNodeName(), "unexpected shape rank for shared paged layout.");
    return ge::GRAPH_FAILED;
  }

  int32_t totalTokensQ = queryShape.GetDim(0);
  int32_t qHeads = queryShape.GetDim(1);
  int32_t headDim = queryShape.GetDim(2);
  int32_t batchSize = sharedKvLenShape.GetDim(0);
  int32_t numSharedBlocks = sharedKeyBlockShape.GetDim(0);
  int32_t blockSize = sharedKeyBlockShape.GetDim(1);
  int32_t kvHeads = sharedKeyBlockShape.GetDim(2);
  int32_t sharedHeadDim = sharedKeyBlockShape.GetDim(3);
  int32_t maxBlocksPerBatch = sharedBlockTableShape.GetDim(1);
  int32_t maxDecodeStep = unsharedKeyBlockShape.GetDim(2);
  int32_t beamSize = batchSize > 0 ? totalTokensQ / batchSize : 0;

  if (blockSize < SHARED_KV_TILE || blockSize % SHARED_KV_TILE != 0) {
    OP_LOGE(tiling_context_->GetNodeName(),
            "shared paged block_size must be a positive multiple of %d, but got %d.",
            SHARED_KV_TILE, blockSize);
    return ge::GRAPH_FAILED;
  }

  bool invalidShape = batchSize <= 0 || beamSize <= 0 || totalTokensQ != batchSize * beamSize ||
                      qHeads <= 0 || kvHeads <= 0 || qHeads % kvHeads != 0 ||
                      sharedHeadDim != headDim || numSharedBlocks <= 0 ||
                      maxBlocksPerBatch <= 0 || sharedBlockTableShape.GetDim(0) != batchSize ||
                      unsharedKeyBlockShape.GetDim(0) != totalTokensQ ||
                      unsharedKeyBlockShape.GetDim(1) != kvHeads ||
                      unsharedKeyBlockShape.GetDim(3) != headDim;
  if (invalidShape) {
    OP_LOGE(tiling_context_->GetNodeName(), "inconsistent shapes for shared paged layout.");
    return ge::GRAPH_FAILED;
  }
  int32_t groupSize = qHeads / kvHeads;

  float scaleValue = static_cast<float>(1.0 / std::sqrt(1.0 * headDim));
  auto attrs = tiling_context_->GetAttrs();
  if (attrs != nullptr) {
    const auto* attr_scale_value = attrs->GetAttrPointer<float>(SCALE_VALUE_ATTR_INDEX);
    if (attr_scale_value != nullptr && *attr_scale_value > 0.0f) {
      scaleValue = *attr_scale_value;
    }
  }

  tiling_data_.baseInfo.set_batchSize(batchSize);
  tiling_data_.baseInfo.set_beamSize(beamSize);
  tiling_data_.baseInfo.set_qHeads(qHeads);
  tiling_data_.baseInfo.set_kvHeads(kvHeads);
  tiling_data_.baseInfo.set_groupSize(groupSize);
  tiling_data_.baseInfo.set_headDim(headDim);
  tiling_data_.baseInfo.set_scaleValue(scaleValue);
  tiling_data_.baseInfo.set_totalTokensQ(totalTokensQ);
  tiling_data_.baseInfo.set_sharedKvTokens(numSharedBlocks * blockSize);
  tiling_data_.baseInfo.set_maxDecodeStep(maxDecodeStep);
  tiling_data_.sharedInfo.set_blockSize(blockSize);
  tiling_data_.sharedInfo.set_maxBlocksPerBatch(maxBlocksPerBatch);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingXAttentionFunc::FillBasicTilingData4NewKind()
{
  auto queryShape = tiling_context_->GetInputShape(QUERY)->GetStorageShape();
  auto sharedKeyBlockShape = tiling_context_->GetInputShape(SHARED_KEY_BLOCK)->GetStorageShape();
  auto unsharedKeyBlockShape = tiling_context_->GetInputShape(UNSHARED_KEY_BLOCK)->GetStorageShape();
  auto unsharedBlockTableShape = tiling_context_->GetOptionalInputShape(UNSHARED_BLOCK_TABLE)->GetStorageShape();
  auto sharedKvLenShape = tiling_context_->GetInputShape(SHARED_KV_LENS)->GetStorageShape();

  if (queryShape.GetDimNum() != NUM3 || sharedKeyBlockShape.GetDimNum() != NUM3 ||
      unsharedKeyBlockShape.GetDimNum() != 5 ||
      (unsharedBlockTableShape.GetDimNum() != 1 && unsharedBlockTableShape.GetDimNum() != NUM2) ||
      sharedKvLenShape.GetDimNum() != 1) {
    OP_LOGE(tiling_context_->GetNodeName(), "unexpected shape rank for unshared paged layout.");
    return ge::GRAPH_FAILED;
  }

  int32_t totalTokensQ = queryShape.GetDim(0);
  int32_t qHeads = queryShape.GetDim(1);
  int32_t headDim = queryShape.GetDim(2);
  int32_t batchSize = sharedKvLenShape.GetDim(0);
  int32_t beamSize = unsharedKeyBlockShape.GetDim(1);
  int32_t kvHeads = sharedKeyBlockShape.GetDim(1);
  int32_t sharedKvTokens = sharedKeyBlockShape.GetDim(0);
  int32_t maxDecodeStep = unsharedKeyBlockShape.GetDim(3);

  bool validUnsharedBlockTableShape =
      (unsharedBlockTableShape.GetDimNum() == 1 && unsharedBlockTableShape.GetDim(0) == batchSize) ||
      (unsharedBlockTableShape.GetDimNum() == NUM2 && unsharedBlockTableShape.GetDim(0) == batchSize &&
       unsharedBlockTableShape.GetDim(1) == 1);
  bool invalidShape = batchSize <= 0 || beamSize <= 0 || totalTokensQ != batchSize * beamSize ||
                      qHeads <= 0 || kvHeads <= 0 || qHeads % kvHeads != 0 ||
                      sharedKeyBlockShape.GetDim(2) != headDim ||
                      !validUnsharedBlockTableShape ||
                      unsharedKeyBlockShape.GetDim(2) != kvHeads ||
                      unsharedKeyBlockShape.GetDim(4) != headDim;
  if (invalidShape) {
    OP_LOGE(tiling_context_->GetNodeName(), "inconsistent shapes for unshared paged layout.");
    return ge::GRAPH_FAILED;
  }

  float scaleValue = static_cast<float>(1.0 / std::sqrt(1.0 * headDim));
  auto attrs = tiling_context_->GetAttrs();
  if (attrs != nullptr) {
    const auto* attr_scale_value = attrs->GetAttrPointer<float>(SCALE_VALUE_ATTR_INDEX);
    if (attr_scale_value != nullptr && *attr_scale_value > 0.0f) {
      scaleValue = *attr_scale_value;
    }
  }

  tiling_data_.baseInfo.set_batchSize(batchSize);
  tiling_data_.baseInfo.set_beamSize(beamSize);
  tiling_data_.baseInfo.set_qHeads(qHeads);
  tiling_data_.baseInfo.set_kvHeads(kvHeads);
  tiling_data_.baseInfo.set_groupSize(qHeads / kvHeads);
  tiling_data_.baseInfo.set_headDim(headDim);
  tiling_data_.baseInfo.set_scaleValue(scaleValue);
  tiling_data_.baseInfo.set_totalTokensQ(totalTokensQ);
  tiling_data_.baseInfo.set_sharedKvTokens(sharedKvTokens);
  tiling_data_.baseInfo.set_maxDecodeStep(maxDecodeStep);
  tiling_data_.sharedInfo.set_blockSize(0);
  tiling_data_.sharedInfo.set_maxBlocksPerBatch(0);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingXAttentionFunc::ParseInputShapeAndAttrs()
{
  auto dType = tiling_context_->GetInputTensor(QUERY)->GetDataType();
  if (dType == ge::DT_FLOAT16) {
    inputDtype = 0;
  } else if (dType == ge::DT_BF16) {
    inputDtype = 1;
  } else {
    OP_LOGE(tiling_context_->GetNodeName(), "xAttention supports only fp16 and bf16.");
    return ge::GRAPH_FAILED;
  }

  isSharedPaged = tiling_context_->GetOptionalInputShape(InputIndex::SHARED_BLOCK_TABLE) != nullptr;
  isUnsharedPaged = tiling_context_->GetOptionalInputShape(InputIndex::UNSHARED_BLOCK_TABLE) != nullptr;
  if (isSharedPaged && !isUnsharedPaged) {
    return FillBasicTilingData();
  }
  if (!isSharedPaged && isUnsharedPaged) {
    return FillBasicTilingData4NewKind();
  }
  OP_LOGE(tiling_context_->GetNodeName(),
          "unexpected input combination between shared_block_table and unshared_block_table.");
  return ge::GRAPH_FAILED;
}

uint64_t TilingXAttentionFunc::GetTilingKey() const
{
  return (uint64_t(isSharedPaged) << 3) |
         (uint64_t(isUnsharedPaged) << 2) |
         (uint64_t(inputDtype) << 1);
}

ge::graphStatus TilingXAttentionFunc::RunTiling()
{
  // Get platform hardware information
  auto platformInfo =
      platform_ascendc::PlatformAscendC(tiling_context_->GetPlatformInfo());
  cubeCoreNum = platformInfo.GetCoreNumAic();
  vecCoreNum = platformInfo.GetCoreNumAiv();
  platformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

  tiling_data_.sharedInfo.set_fusedMode(0);

  auto ret = ParseInputShapeAndAttrs();
  if (ret != ge::GRAPH_SUCCESS) {
    OP_LOGE(tiling_context_->GetNodeName(), "fill basic tiling failed.");
    return ge::GRAPH_FAILED;
  }

  BalanceAicore();
  FillSharedSplitCoreTilingData();
  FillUnsharedSplitCoreTilingData();
  FillCombineScaleTilingData();
  SetWorkspaces();

  if (!isSharedPaged && isUnsharedPaged) {
    int32_t groupSize = tiling_data_.baseInfo.get_groupSize();
    int32_t headDim = tiling_data_.baseInfo.get_headDim();
    int32_t maxDecodeStep = tiling_data_.baseInfo.get_maxDecodeStep();
    int32_t beamSize = tiling_data_.baseInfo.get_beamSize();
    if (headDim == 128 && (groupSize == 2 || groupSize == 4) &&
        maxDecodeStep > 0 && maxDecodeStep <= 16) {
      int32_t tt = 128 / groupSize;
      if (beamSize >= tt && beamSize % tt == 0) {
        int64_t totalTasks = static_cast<int64_t>(tiling_data_.baseInfo.get_batchSize()) *
                             tiling_data_.baseInfo.get_kvHeads() * (beamSize / tt);
        if (totalTasks > 0 && totalTasks % static_cast<int64_t>(cubeCoreNum) == 0) {
          tiling_data_.sharedInfo.set_fusedMode(1);
          tiling_data_.sharedInfo.set_usedCoreNum(static_cast<int32_t>(cubeCoreNum));
        }
      }
    }
  }

  // Save tilingData
  tiling_data_.SaveToBuffer(tiling_context_->GetRawTilingData()->GetData(),
                            tiling_context_->GetRawTilingData()->GetCapacity());
  tiling_context_->GetRawTilingData()->SetDataSize(tiling_data_.GetDataSize());
  tiling_context_->SetBlockDim(cubeCoreNum);
  tiling_context_->SetTilingKey(GetTilingKey());

  return ge::GRAPH_SUCCESS;
}

#else
// ============================================================================
// A3(AtlasA2/A3) tiling implementation
// ============================================================================
constexpr int32_t UNSHARED_KV_TILE = 256;
constexpr uint32_t Q_S_BLOCK_TILE_A3 = 128;
constexpr int32_t WORKSPACE_BLOCK_SIZE_DB = 128 * 128 * 4; // row * col * blockStackNum
constexpr int32_t UNSHARED_WORKSPACE_BLOCK_SIZE_DB = 128 * 256;   // unshared no pinpong

class TilingXAttentionFunc {
  public:
    explicit TilingXAttentionFunc(gert::TilingContext* tiling_context)
        : tiling_context_(tiling_context) {}
    ge::graphStatus RunTiling();
  private:
    uint64_t GetTilingKey() const;
  private:
    XAttentionTilingData tiling_data_;
    gert::TilingContext* tiling_context_ = nullptr;
    uint32_t sharedBlockDim = 0;
    uint32_t unsharedBlockDim = 0;
    uint32_t cubeCoreNum;
    uint32_t vecCoreNum;
    bool isSharedPaged{false};
    bool isUnsharedPaged{false};
    uint32_t inputDtype{0};
    ge::graphStatus ParseInputShapeAndAttrs();
    ge::graphStatus FillBasicTilingData();
    ge::graphStatus FillBasicTilingData4NewKind();
    void FillSharedSplitCoreTilingData();
    void FillUnsharedSplitCoreTilingData();
    void FillCombineScaleTilingData();
    void BalanceAicore();
    void SetWorkspaces();
    uint32_t GetQNBlockTile(int64_t qSeqlen, uint32_t groupSize);
};


ge::graphStatus TilingXAttentionFunc::FillBasicTilingData4NewKind()
{
  auto queryShape = tiling_context_->GetInputShape(QUERY)->GetStorageShape();
  // shared [total_num_tokens, kv_head, head_dim]
  auto sharedKeyBlockShape = tiling_context_->GetInputShape(SHARED_KEY_BLOCK)->GetStorageShape();
  // unshared [max_request_num, beamsize, kv_head, max_decode_step, head_dim]
  // unshared_blk_tb [bs, request_idx]
  auto unsharedKeyBlockShape = tiling_context_->GetInputShape(UNSHARED_KEY_BLOCK)->GetStorageShape();
  auto unsharedBlockTableShape = tiling_context_->GetOptionalInputShape(UNSHARED_BLOCK_TABLE)->GetStorageShape();

  int32_t numTokens = queryShape.GetDim(0);
  int32_t qHeadNum = queryShape.GetDim(1);
  int32_t embeddingSize = queryShape.GetDim(2);
  int32_t batch = unsharedBlockTableShape.GetDim(0);
  int32_t kvHeadNum = sharedKeyBlockShape.GetDim(1);
  int32_t maxDecodeStep = unsharedKeyBlockShape.GetDim(NUM3);
  int32_t beamSize = numTokens / batch;

  float scaleValue = static_cast<float>(1.0 / std::sqrt(1.0 * embeddingSize));
  auto attrs = tiling_context_->GetAttrs();
  if (attrs != nullptr) {
    const auto* attr_scale_value = attrs->GetAttrPointer<float>(SCALE_VALUE_ATTR_INDEX);
    if (attr_scale_value != nullptr && *attr_scale_value > 0.0f) {
      scaleValue = *attr_scale_value;
    }
  }

  // set tiling data
  tiling_data_.set_batch(batch);
  tiling_data_.set_numHeads(qHeadNum);
  tiling_data_.set_kvHeads(kvHeadNum);
  tiling_data_.set_embeddingSize(embeddingSize);
  tiling_data_.set_beamSize(beamSize);
  tiling_data_.set_scaleValue(scaleValue);
  tiling_data_.set_maskType(0);
  tiling_data_.set_blockSize(BLOCK_SIZE);
  tiling_data_.set_numTokens(numTokens);
  tiling_data_.set_maxDecodeStep(maxDecodeStep);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingXAttentionFunc::ParseInputShapeAndAttrs()
{
    auto dType = tiling_context_->GetInputTensor(InputIndex::QUERY)->GetDataType();
    if (dType == ge::DT_FLOAT16) {
        inputDtype = 0;
    } else if (dType == ge::DT_BF16) {
        inputDtype = 1;
    }
    auto sharedBlockTableShapePtr = tiling_context_->GetOptionalInputShape(InputIndex::SHARED_BLOCK_TABLE);
    auto unsharedBlockTableShapePtr = tiling_context_->GetOptionalInputShape(InputIndex::UNSHARED_BLOCK_TABLE);
    isSharedPaged = (sharedBlockTableShapePtr != nullptr);
    isUnsharedPaged = (unsharedBlockTableShapePtr != nullptr);
    if (isSharedPaged && !isUnsharedPaged) {
        return FillBasicTilingData();
    } else if (!isSharedPaged && isUnsharedPaged) {
        return FillBasicTilingData4NewKind();
    }
    OP_LOGE(tiling_context_->GetNodeName(), "unexpected input combination between shared_block_table and unshared_block_table.");
    return ge::GRAPH_FAILED;
}

void TilingXAttentionFunc::BalanceAicore()
{
  // Support dynamic calculation based on the amount of computation in the future.
  sharedBlockDim = 12;
  unsharedBlockDim = cubeCoreNum - sharedBlockDim;
  return;
}

uint32_t TilingXAttentionFunc::GetQNBlockTile(int64_t qSeqlen, uint32_t groupSize)
{
    uint32_t qRowNumCeil = 128;
    // A trick is used to ensure the qN tile is a even number,
    // thus most tasks have balanced workload between two vec cores,
    // and each vec core possess no more than 64 rows when all-rounded row num is no larger than 128,
    // aiding the coding of rescale block
    uint32_t qNBlockTile = (qRowNumCeil / qSeqlen) / 2 * 2;
    qNBlockTile = std::min(qNBlockTile, groupSize);
    qNBlockTile = std::max(qNBlockTile, static_cast<uint32_t>(1));
    // The current shared x_attention kernel has accuracy error on qNBlockTile != 1.
    // Limit the qNBlockTile parameter to 1 to ensure correct kernel results until the issue is fixed.
    qNBlockTile = 1;
    return qNBlockTile;
}


void TilingXAttentionFunc::FillUnsharedSplitCoreTilingData()
{
  tiling_data_.set_unsharedCoreNum(unsharedBlockDim);
  tiling_data_.set_groupSize(tiling_data_.get_numHeads() / tiling_data_.get_kvHeads());
  uint32_t totalGroupCount = tiling_data_.get_beamSize() * tiling_data_.get_kvHeads();
  // for no PA scenario, calculation can cross batch
  if (!isUnsharedPaged) {
    totalGroupCount *= tiling_data_.get_batch();
  }
  uint32_t maxGroupCountPerLoop = std::min(UNSHARED_Q_TILE / tiling_data_.get_groupSize(),
                                           UNSHARED_KV_TILE / tiling_data_.get_maxDecodeStep());
  // ensure each task handles same group count
  while (maxGroupCountPerLoop > 1 &&
         (totalGroupCount % maxGroupCountPerLoop != 0 || maxGroupCountPerLoop % FLOAT_BLOCK_SIZE != 0))
      --maxGroupCountPerLoop;
  tiling_data_.set_unshareGroupCountPerLoop(maxGroupCountPerLoop);
  uint32_t totalTaskNum = totalGroupCount / maxGroupCountPerLoop;
  if (isUnsharedPaged) {
    tiling_data_.set_unsharedLoopCountPerBatch(totalTaskNum);
    totalTaskNum *= tiling_data_.get_batch();
  }
  uint32_t unsharedFullCoreNum = unsharedBlockDim;
  uint32_t unsharedTaskNumHead = totalTaskNum / unsharedBlockDim;
  uint32_t unsharedTaskNumTail = unsharedTaskNumHead;
  uint32_t remainTask = totalTaskNum % unsharedBlockDim;
  if (remainTask != 0) {
    unsharedFullCoreNum = remainTask;
    unsharedTaskNumHead += 1;
  }
  tiling_data_.set_unsharedFullCoreNum(unsharedFullCoreNum);
  tiling_data_.set_unsharedTaskNumHead(unsharedTaskNumHead);
  tiling_data_.set_unsharedTaskNumTail(unsharedTaskNumTail);

}


void TilingXAttentionFunc::SetWorkspaces()
{
  auto platform_info =
      platform_ascendc::PlatformAscendC(tiling_context_->GetPlatformInfo());
  size_t systemWorkspaceSize = static_cast<size_t>(platform_info.GetLibApiWorkSpaceSize());
  size_t userWorkspaceSize = 0;

  uint64_t qoSize = tiling_data_.get_numTokens()
                    * tiling_data_.get_numHeads()
                    * tiling_data_.get_embeddingSize()
                    * sizeof(int16_t);
  // Attention occupied space
  // TODO: Only apply for one temporary space, affecting preload function, long sequence scenario needs extra processing
  uint64_t mm1OutSize = (sharedBlockDim * WORKSPACE_BLOCK_SIZE_DB +
                         unsharedBlockDim * UNSHARED_WORKSPACE_BLOCK_SIZE_DB) * NUM3 * sizeof(float);;
  uint64_t smOnlineOutSize = (sharedBlockDim * WORKSPACE_BLOCK_SIZE_DB +
                              unsharedBlockDim * UNSHARED_WORKSPACE_BLOCK_SIZE_DB) * NUM3 * sizeof(int16_t);
  uint64_t mm2OutSize = sharedBlockDim * WORKSPACE_BLOCK_SIZE_DB * NUM3 * sizeof(float);
  // oUpdate currently not used
  uint64_t updateSize = 0; // sharedBlockDim * WORKSPACE_BLOCK_SIZE_DB * NUM3 * sizeof(float);
  tiling_data_.set_mm1OutSize(mm1OutSize);
  tiling_data_.set_smOnlineOutSize(smOnlineOutSize);
  tiling_data_.set_mm2OutSize(mm2OutSize);
  tiling_data_.set_updateSize(updateSize);

  // combine required output occupied space
  uint64_t sumMaxSize = tiling_data_.get_numTokens() * tiling_data_.get_numHeads() * sizeof(float) * NUM2;
  uint64_t attnOutSize = qoSize * 2;
  uint64_t combineWorkspaceSize = sumMaxSize * FLOAT_BLOCK_SIZE + attnOutSize;
  uint64_t unsharedcombineWorkspaceSize = sumMaxSize + attnOutSize;
  tiling_data_.set_sharedWorkspaceSize(combineWorkspaceSize); // new line

  userWorkspaceSize = mm1OutSize + smOnlineOutSize + mm2OutSize + updateSize + combineWorkspaceSize +
                      unsharedcombineWorkspaceSize;
  size_t* workspace = tiling_context_->GetWorkspaceSizes(1);
  workspace[0] = systemWorkspaceSize + userWorkspaceSize;
}

void TilingXAttentionFunc::FillCombineScaleTilingData()
{
  uint32_t rowNum = tiling_data_.get_batch() *
                    tiling_data_.get_beamSize() *
                    tiling_data_.get_numHeads();
  uint32_t columnSize = tiling_data_.get_embeddingSize();

  uint32_t rowNumPerCore = rowNum / cubeCoreNum;  // number of rows per core
  uint32_t rowNumTailPerCore = rowNum % cubeCoreNum;  // remaining rows, need to be allocated to the first few cores
  tiling_data_.set_combineFormerCoreNum(rowNumTailPerCore);
  tiling_data_.set_combineFormerRowNum(rowNumPerCore + 1);
  tiling_data_.set_combineTailRowNum(rowNumPerCore);
  tiling_data_.set_combineCoreNum(cubeCoreNum);
}

void TilingXAttentionFunc::FillSharedSplitCoreTilingData()
{
  uint32_t totalTaskNum = 0;
  uint32_t groupSize = tiling_data_.get_numHeads() / tiling_data_.get_kvHeads();
  int64_t qSeqlen = tiling_data_.get_beamSize();
  uint32_t curQNBlockTile = GetQNBlockTile(qSeqlen, groupSize);
  uint32_t qNBlockNumPerGroup = (groupSize + curQNBlockTile - 1) / curQNBlockTile;
  uint32_t curQNBlockNum = qNBlockNumPerGroup * tiling_data_.get_kvHeads();
  uint32_t curQSBlockTile = Q_S_BLOCK_TILE_A3;
  uint32_t curQSBlockNum = (qSeqlen + curQSBlockTile - 1) / curQSBlockTile;
  uint32_t curTaskNum = curQNBlockNum * curQSBlockNum;
  uint32_t firstSharedBatchTaskNum = curTaskNum;
  totalTaskNum = curTaskNum * tiling_data_.get_batch();
  tiling_data_.set_firstSharedBatchTaskNum(firstSharedBatchTaskNum);
  tiling_data_.set_sharedTotalTaskNum(totalTaskNum);
  tiling_data_.set_sharedCoreNum(sharedBlockDim);
}


ge::graphStatus TilingXAttentionFunc::FillBasicTilingData()
{
  auto queryShape = tiling_context_->GetInputShape(QUERY)->GetStorageShape();
  auto sharedKeyBlockShape = tiling_context_->GetInputShape(SHARED_KEY_BLOCK)->GetStorageShape();
  auto unsharedKeyBlockShape = tiling_context_->GetInputShape(UNSHARED_KEY_BLOCK)->GetStorageShape();
  auto sharedBlockTableShape = tiling_context_->GetOptionalInputShape(SHARED_BLOCK_TABLE)->GetStorageShape();

  int32_t numTokens = queryShape.GetDim(0);
  int32_t qHeadNum = queryShape.GetDim(1);
  int32_t embeddingSize = queryShape.GetDim(2);
  int32_t batch = sharedBlockTableShape.GetDim(0);
  int32_t maxNumBlocksPerBatch = sharedBlockTableShape.GetDim(1);
  int32_t blockNum = sharedKeyBlockShape.GetDim(0);
  int32_t blockSize = sharedKeyBlockShape.GetDim(1);
  int32_t kvHeadNum = sharedKeyBlockShape.GetDim(2);
  int32_t maxDecodeStep = unsharedKeyBlockShape.GetDim(2);
  int32_t beamSize = numTokens / batch;

  float scaleValue = static_cast<float>(1.0 / std::sqrt(1.0 * embeddingSize));
  auto attrs = tiling_context_->GetAttrs();
  if (attrs != nullptr) {
    const auto* attr_scale_value = attrs->GetAttrPointer<float>(SCALE_VALUE_ATTR_INDEX);
    if (attr_scale_value != nullptr && *attr_scale_value > 0.0f) {
      scaleValue = *attr_scale_value;
    }
  }

  // 设置tiling信息
  tiling_data_.set_batch(batch);
  tiling_data_.set_numHeads(qHeadNum);
  tiling_data_.set_kvHeads(kvHeadNum);
  tiling_data_.set_embeddingSize(embeddingSize);
  tiling_data_.set_beamSize(beamSize);
  tiling_data_.set_scaleValue(scaleValue);
  tiling_data_.set_maskType(0);
  tiling_data_.set_numTokens(numTokens);
  tiling_data_.set_numBlocks(blockNum);
  tiling_data_.set_blockSize(blockSize);
  tiling_data_.set_maxNumBlocksPerBatch(maxNumBlocksPerBatch);
  tiling_data_.set_maxDecodeStep(maxDecodeStep);
  return ge::GRAPH_SUCCESS;
}

uint64_t TilingXAttentionFunc::GetTilingKey() const {
    uint64_t resKey = 0;
    resKey = uint32_t(isSharedPaged << NUM3) + uint32_t(isUnsharedPaged << NUM2) + (inputDtype << 1);
    // shared continous unshared paged  key: bf16(6) fp16(4) 0 1 (0/1)
    // shared paged unshared continous key: bf16(10) fp16(8) 1 0 (0/1)
    return resKey;
}

ge::graphStatus TilingXAttentionFunc::RunTiling()
{
  // Get platform hardware information
  auto platform_info =
      platform_ascendc::PlatformAscendC(tiling_context_->GetPlatformInfo());
  cubeCoreNum = platform_info.GetCoreNumAic();
  vecCoreNum = platform_info.GetCoreNumAiv();

  BalanceAicore();
  auto ret = ParseInputShapeAndAttrs();
  if (ret != ge::GRAPH_SUCCESS) {
    OP_LOGE(tiling_context_->GetNodeName(), "fill basic tiling failed.");
    return ge::GRAPH_FAILED;
  }

  FillSharedSplitCoreTilingData();
  FillUnsharedSplitCoreTilingData();
  FillCombineScaleTilingData();
  SetWorkspaces();

  // Save tilingData
  tiling_data_.SaveToBuffer(tiling_context_->GetRawTilingData()->GetData(),
                            tiling_context_->GetRawTilingData()->GetCapacity());
  tiling_context_->GetRawTilingData()->SetDataSize(tiling_data_.GetDataSize());
  tiling_context_->SetBlockDim(cubeCoreNum);

  tiling_context_->SetTilingKey(GetTilingKey());

  return ge::GRAPH_SUCCESS;
}
#endif


static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
  TilingXAttentionFunc tilingObject(context);
  auto ret = tilingObject.RunTiling();

  if (ret != ge::GRAPH_SUCCESS) {
    OP_LOGE(context->GetNodeName(), "xAttention tiling failed.");
    return ge::GRAPH_FAILED;
  }

  return ge::GRAPH_SUCCESS;
}
// --------------------------Tiling函数及TilingPrepare函数注册--------
IMPL_OP_OPTILING(XAttention)
    .Tiling(TilingFunc);
}
