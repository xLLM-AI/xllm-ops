/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

/*!
 * \file grouped_matmul_weight_nz_qwen_tiling.cpp
 * \brief Host tiling for GroupedMatmulWeightNzQwen.
 *
 * 支持域：x/weight/y 全 bf16、weight 为 FRACTAL_NZ、无 bias / 无量化 /
 * 无 per-token scale，split_item=2（y 为整块 [M, N]，按 group_list 行偏移写）。
 * 域内形状分成两类，分别用两个 tiling key 选到各自的独立 kernel binary：
 *   - qwen kernel 覆盖（N 是 16 的倍数、总 M 不超过 5*baseM）：TILING_KEY_QWEN；
 *   - 其余形状：TILING_KEY_BASELINE，走基线 kernel，保证不会有劣化。
 */
#include "grouped_matmul_weight_nz_qwen_tiling.h"

#include <graph/utils/type_utils.h>

#include <algorithm>
#include <cstdio>

#include "register/op_impl_registry.h"

using namespace ge;
using namespace GroupedMatmulWeightNzQwenTiling;

#define OP_LOGE(nodeName, fmt, ...) \
  printf(fmt, ##__VA_ARGS__);       \
  printf("\n")

namespace {
template <typename T>
static inline auto AlignUp(T a, T base) -> T {
  if (base == 0) {
    return 0;
  }
  return (a + base - 1) / base * base;
}

template <typename T>
static inline auto Ceil(T a, T base) -> T {
  if (base == 0) {
    return a;
  }
  return (a + base - 1) / base;
}

// 可选 attr：缺省时返回默认值
template <typename T>
static T ReadAttr(gert::TilingContext* context, size_t idx, T defVal) {
  const T* ptr = context->GetAttrs() == nullptr
                     ? nullptr
                     : context->GetAttrs()->GetAttrPointer<T>(idx);
  return ptr == nullptr ? defVal : *ptr;
}
}  // namespace

namespace optiling {

//  x          bf16 [M, K]                 ND
//  weight     bf16 [E, N/16, K/16, 16, 16] FRACTAL_NZ
//  group_list int64 [G]                   cumsum(0) 或 count(1)
//  y          bf16 [M, N]                 ND
static bool CheckSupported(gert::TilingContext* context) {
  auto xTensor = context->GetInputTensor(X_INDEX);
  auto wTensor = context->GetInputTensor(WEIGHT_INDEX);
  auto glTensor = context->GetInputTensor(GROUPLIST_INDEX);
  auto xDesc = context->GetInputDesc(X_INDEX);
  auto wDesc = context->GetInputDesc(WEIGHT_INDEX);
  auto glDesc = context->GetInputDesc(GROUPLIST_INDEX);
  if (xTensor == nullptr || wTensor == nullptr || glTensor == nullptr ||
      xDesc == nullptr || wDesc == nullptr || glDesc == nullptr) {
    OP_LOGE(context->GetNodeName(), "GMM_WNZ_QWEN: x/weight/group_list is null\n");
    return false;
  }
  if (xDesc->GetDataType() != ge::DT_BF16 ||
      wDesc->GetDataType() != ge::DT_BF16 ||
      glDesc->GetDataType() != ge::DT_INT64) {
    OP_LOGE(context->GetNodeName(),
            "GMM_WNZ_QWEN: dtype must be (x, weight)=bf16, group_list=int64\n");
    return false;
  }
  const int64_t splitItem =
      ReadAttr<int64_t>(context, ATTR_SPLIT_ITEM, SPLIT_ITEM_NON_CONTIGUOUS);
  const int64_t groupType =
      ReadAttr<int64_t>(context, ATTR_GROUP_TYPE, GROUP_TYPE_SPLIT_M);
  const int64_t groupListType =
      ReadAttr<int64_t>(context, ATTR_GROUP_LIST_TYPE, GROUP_LIST_TYPE_CUMSUM);
  const int64_t actType = ReadAttr<int64_t>(context, ATTR_ACT_TYPE, 0);
  if (splitItem != SPLIT_ITEM_NON_CONTIGUOUS || groupType != GROUP_TYPE_SPLIT_M ||
      (groupListType != GROUP_LIST_TYPE_CUMSUM &&
       groupListType != GROUP_LIST_TYPE_COUNT) ||
      actType != 0) {
    OP_LOGE(context->GetNodeName(),
            "GMM_WNZ_QWEN: unsupported attrs splitItem=%ld groupType=%ld "
            "groupListType=%ld actType=%ld\n",
            splitItem, groupType, groupListType, actType);
    return false;
  }
  const gert::Shape& xShape = xTensor->GetStorageShape();
  if (xShape.GetDimNum() != 2 || xShape.GetDim(DIM_0) <= 0 ||
      xShape.GetDim(DIM_1) <= 0) {
    OP_LOGE(context->GetNodeName(),
            "GMM_WNZ_QWEN: x must be 2-D [M>0, K>0], got %zu dims\n",
            xShape.GetDimNum());
    return false;
  }
  if (wDesc->GetFormat().GetStorageFormat() != ge::FORMAT_FRACTAL_NZ) {
    OP_LOGE(context->GetNodeName(),
            "GMM_WNZ_QWEN: weight format must be FRACTAL_NZ, got %d\n",
            static_cast<int32_t>(wDesc->GetFormat().GetStorageFormat()));
    return false;
  }
  const gert::Shape& wShape = wTensor->GetStorageShape();
  const size_t wDimNum = wShape.GetDimNum();
  if (wDimNum == static_cast<size_t>(NZ_WEIGHT_DIM_LIMIT)) {
    if (wShape.GetDim(DIM_0) <= 0 || wShape.GetDim(DIM_1) <= 0 ||
        wShape.GetDim(DIM_2) <= 0 || wShape.GetDim(DIM_3) != NZ_ALIGN_ELE ||
        wShape.GetDim(DIM_4) != NZ_ALIGN_ELE) {
      OP_LOGE(context->GetNodeName(),
              "GMM_WNZ_QWEN: weight must be NZ [E, N/16, K/16, 16, 16]\n");
      return false;
    }
  } else if (wDimNum == static_cast<size_t>(ND_WEIGHT_DIM_LIMIT)) {
    if (wShape.GetDim(DIM_0) <= 0 || wShape.GetDim(DIM_1) <= 0 ||
        wShape.GetDim(DIM_2) <= 0) {
      OP_LOGE(context->GetNodeName(),
              "GMM_WNZ_QWEN: weight must be [E, K, N]\n");
      return false;
    }
  } else {
    OP_LOGE(context->GetNodeName(),
            "GMM_WNZ_QWEN: weight shape must have 3 or %ld dims, got %zu\n",
            NZ_WEIGHT_DIM_LIMIT, wDimNum);
    return false;
  }
  const gert::Shape& glShape = glTensor->GetStorageShape();
  if (glShape.GetDimNum() != static_cast<size_t>(GROUP_LIST_CUMSUM_DIM_LIMIT) ||
      glShape.GetDim(DIM_0) <= 0) {
    OP_LOGE(context->GetNodeName(),
            "GMM_WNZ_QWEN: group_list must be 1-D [G>0] for cumsum/count\n");
    return false;
  }
  if (glShape.GetDim(DIM_0) > wShape.GetDim(DIM_0)) {
    OP_LOGE(context->GetNodeName(),
            "GMM_WNZ_QWEN: group_list rows (%ld) exceed weight expert dim "
            "(%ld)\n",
            glShape.GetDim(DIM_0), wShape.GetDim(DIM_0));
    return false;
  }
  return true;
}

graphStatus TilingGMMWeightNzQwen(gert::TilingContext* context) {
  auto compileInfoPtr = context->GetCompileInfo<GMMQwenCompileInfo>();
  if (compileInfoPtr == nullptr || !CheckSupported(context)) {
    return ge::GRAPH_FAILED;
  }
  auto xTensor = context->GetInputTensor(X_INDEX);
  auto wTensor = context->GetInputTensor(WEIGHT_INDEX);
  auto groupListTensor = context->GetInputTensor(GROUPLIST_INDEX);
  const gert::Shape& xShape = xTensor->GetStorageShape();
  const gert::Shape& wShape = wTensor->GetStorageShape();
  const int64_t m = xShape.GetDim(DIM_0);
  const int64_t k = xShape.GetDim(DIM_1);
  // NZ: [E, N/16, K/16, 16, 16]；部分调用链上 weight 只暴露逻辑 [E, K, N]
  const bool weightNz =
      wShape.GetDimNum() == static_cast<size_t>(NZ_WEIGHT_DIM_LIMIT);
  const int64_t n = weightNz ? wShape.GetDim(DIM_1) * wShape.GetDim(DIM_4)
                             : wShape.GetDim(DIM_2);
  const int64_t groupNum = groupListTensor->GetStorageShape().GetDim(DIM_0);
  const int64_t weightK = weightNz ? wShape.GetDim(DIM_2) * NZ_ALIGN_ELE
                                   : wShape.GetDim(DIM_1);
  const int64_t groupListType =
      ReadAttr<int64_t>(context, ATTR_GROUP_LIST_TYPE, GROUP_LIST_TYPE_CUMSUM);
  if (weightK != k) {
    OP_LOGE(context->GetNodeName(),
            "GMM_WNZ_QWEN: weight K (%ld) does not match x K (%ld)\n", weightK,
            k);
    return ge::GRAPH_FAILED;
  }
  if (k % NZ_ALIGN_ELE != 0 || k >= K_LIMIT) {
    OP_LOGE(context->GetNodeName(),
            "GMM_WNZ_QWEN: K (%ld) must be a positive multiple of %ld and "
            "lower than %ld\n",
            k, NZ_ALIGN_ELE, K_LIMIT);
    return ge::GRAPH_FAILED;
  }
  if (n <= 0) {
    OP_LOGE(context->GetNodeName(), "GMM_WNZ_QWEN: N (%ld) must be positive\n",
            n);
    return ge::GRAPH_FAILED;
  }
  auto yShapePtr = context->GetOutputShape(0);
  if (yShapePtr != nullptr) {
    const gert::Shape& yShape = yShapePtr->GetStorageShape();
    if (yShape.GetDimNum() != 2 ||
        (yShape.GetDim(DIM_0) >= 0 && yShape.GetDim(DIM_0) != m) ||
        (yShape.GetDim(DIM_1) >= 0 && yShape.GetDim(DIM_1) != n)) {
      OP_LOGE(context->GetNodeName(),
              "GMM_WNZ_QWEN: y must be [M, N] = [%ld, %ld]\n", m, n);
      return ge::GRAPH_FAILED;
    }
  }

  const int64_t maxCore =
      std::max<int64_t>(1, static_cast<int64_t>(compileInfoPtr->aicNum_));
  // host 看不到 group_list 分布，用 G 与 M 估一个激活专家上界
  int64_t estActive = std::min<int64_t>(groupNum, m);
  if (estActive < 1) {
    estActive = 1;
  }
  const int64_t estRows = (m + estActive - 1) / estActive;
  const int64_t estBdM = (estRows + BASEM - 1) / BASEM;

  // qwen kernel 的覆盖范围：N 按 16 对齐（NZ 的专家步长是 AlignUp16(K)*AlignUp16(N)，
  // 非 16 对齐时步长算不准），且单专家 m 分块不超过 5 块（blockDimM <= 5 时基线的
  // block 映射与本 kernel 的简单映射等价）；N 的尾块由 kernel 按 curN 自然处理
  const bool useQwen = (n % NZ_ALIGN_ELE == 0) && (n <= N_LIMIT) &&
                       (m <= QWEN_MAX_TOTAL_M);

  int64_t blockN = BLOCKN_MIN;
  if (useQwen) {
    // 单次 IterateAll 有固定 scalar 开销，先让每核的 task 数（波次）最少，
    // 波次相同时才取更窄的列宽以减少单核搬运量。
    int64_t bestWaves = -1;
    for (int64_t cand : {BLOCKN_MIN, BASEN}) {
      if (cand > n) {
        continue;
      }
      int64_t tasks = estActive * estBdM * ((n + cand - 1) / cand);
      int64_t waves = (tasks + maxCore - 1) / maxCore;
      if (bestWaves < 0 || waves < bestWaves) {
        bestWaves = waves;
        blockN = cand;
      }
    }
  }
  // 回落基线 kernel 时按 n 取列宽：n 不超过 256 时整条 N 一步算完（单波次），
  // 否则用 256 列宽
  const int64_t baseN =
      useQwen ? blockN : std::min<int64_t>(AlignUp(n, NZ_ALIGN_ELE), BASEN);
  // blockDim 按真实 task 数给，空转的 block 一样占核
  const int64_t realTasks =
      estActive * estBdM * ((n + baseN - 1) / baseN);
  const int64_t coreNum =
      std::min<int64_t>(maxCore, std::max<int64_t>(1, realTasks));

  // 微切分沿用 moe_grouped_matmul: baseK 由 L0B 双缓冲反推，baseM 由 L0A/L0C 反推。
  auto ascendcPlatform =
      platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  using namespace matmul_tiling;

  uint64_t l1Size = 0;
  uint64_t l0aSize = 0;
  uint64_t l0bSize = 0;
  uint64_t l0cSize = 0;
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0aSize);
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0bSize);
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize);

  int64_t baseK = static_cast<int64_t>((l0bSize / DOUBLE_BUFFER) /
                                       (baseN * BF16_DTYPE_SIZE));
  baseK = baseK / NZ_ALIGN_ELE * NZ_ALIGN_ELE;
  const int64_t maxBaseK = k / NZ_ALIGN_ELE * NZ_ALIGN_ELE;
  if (baseK > maxBaseK) {
    baseK = maxBaseK;
  }
  if (baseK < NZ_ALIGN_ELE) {
    baseK = NZ_ALIGN_ELE;
  }
  int64_t baseM = static_cast<int64_t>((l0aSize / DOUBLE_BUFFER) /
                                       (baseK * BF16_DTYPE_SIZE));
  const int64_t maxBaseM =
      static_cast<int64_t>(l0cSize / (baseN * FP32_DTYPE_SIZE));
  if (baseM > maxBaseM) {
    baseM = maxBaseM;
  }
  baseM = baseM > m ? AlignUp(m, NZ_ALIGN_ELE)
                    : baseM / NZ_ALIGN_ELE * NZ_ALIGN_ELE;
  if (baseM > BASEM) {
    baseM = BASEM;
  }
  if (baseM < NZ_ALIGN_ELE) {
    baseM = NZ_ALIGN_ELE;
  }

  uint64_t l1aSize = l1Size > L1_PARTA_SIZE ? l1Size - L1_PARTA_SIZE
                                            : l1Size / DOUBLE_BUFFER;
  if (baseM > baseN) {
    l1aSize = std::min<uint64_t>(L1_PARTA_SIZE, l1Size);
  }
  const uint64_t l1bSize = l1Size - l1aSize;
  uint32_t stepKa = static_cast<uint32_t>(
      (l1aSize / DOUBLE_BUFFER) / (baseM * baseK * BF16_DTYPE_SIZE));
  uint32_t stepKb = static_cast<uint32_t>(
      (l1bSize / DOUBLE_BUFFER) / (baseN * baseK * BF16_DTYPE_SIZE));
  stepKa = stepKa < 1 ? 1 : stepKa;
  stepKb = stepKb < 1 ? 1 : stepKb;
  if (stepKa > stepKb) {
    stepKa = stepKa / stepKb * stepKb;
  } else if (stepKa < stepKb) {
    stepKb = stepKb / stepKa * stepKa;
  }
  const uint32_t maxStep = static_cast<uint32_t>(Ceil(k, baseK));
  stepKa = std::min(stepKa, maxStep);
  stepKb = std::min(stepKb, maxStep);

  PlatformInfo platformInfo;
  platformInfo.socVersion = ascendcPlatform.GetSocVersion();
  platformInfo.l1Size = l1Size;
  platformInfo.l0CSize = l0cSize;
  platformInfo.ubSize = compileInfoPtr->ubSize_;
  platformInfo.l0ASize = l0aSize;
  platformInfo.l0BSize = l0bSize;

  GMMTilingData tilingData;
  tilingData.qwenParams.set_groupNum(static_cast<uint32_t>(groupNum));
  tilingData.qwenParams.set_coreNum(static_cast<uint32_t>(coreNum));
  tilingData.qwenParams.set_K(static_cast<uint32_t>(k));
  tilingData.qwenParams.set_N(static_cast<uint32_t>(n));
  tilingData.qwenParams.set_M(static_cast<uint32_t>(m));
  tilingData.qwenParams.set_baseM(static_cast<uint32_t>(baseM));
  tilingData.qwenParams.set_blockN(static_cast<uint32_t>(baseN));
  tilingData.qwenParams.set_groupListType(
      static_cast<uint32_t>(groupListType));

  // 基线 kernel 的 group 语义：singleWeight/singleX/singleY 表示 x/weight/y 都是
  // 整块 tensor，按 group_list 的行偏移切分。
  tilingData.gmmBaseParams.set_groupNum(static_cast<uint32_t>(groupNum));
  tilingData.gmmBaseParams.set_coreNum(static_cast<uint32_t>(coreNum));
  tilingData.gmmBaseParams.set_activeType(0);
  tilingData.gmmBaseParams.set_ubBaseK(0);
  tilingData.gmmBaseParams.set_ubBaseN(0);
  tilingData.gmmBaseParams.set_ubCalSize(0);
  tilingData.gmmBaseParams.set_ubRestBytes(0);
  tilingData.gmmBaseParams.set_groupType(static_cast<int32_t>(GROUP_TYPE_SPLIT_M));
  tilingData.gmmBaseParams.set_groupListType(
      static_cast<uint32_t>(groupListType));
  tilingData.gmmBaseParams.set_singleWeight(1);
  tilingData.gmmBaseParams.set_singleX(1);
  tilingData.gmmBaseParams.set_singleY(1);
  tilingData.gmmBaseParams.set_singleN(0);
  tilingData.gmmBaseParams.set_quantParam(0);
  tilingData.gmmBaseParams.set_m(static_cast<uint32_t>(m));
  tilingData.gmmBaseParams.set_k(static_cast<uint64_t>(k));
  tilingData.gmmBaseParams.set_n(static_cast<uint64_t>(n));
  tilingData.gmmBaseParams.set_hasBias(0);
  tilingData.gmmBaseParams.set_workspaceSize(0);
  tilingData.gmmBaseParams.set_totalInGroup(0);
  tilingData.gmmBaseParams.set_vBaseM(0);
  tilingData.gmmBaseParams.set_parallNum(0);
  tilingData.gmmBaseParams.set_quantGroupNum(0);
  tilingData.gmmBaseParams.set_isPreTiling(0);
  tilingData.gmmBaseParams.set_withOffset(0);
  tilingData.gmmBaseParams.set_isOutputDisableL2Cache(0);
  tilingData.gmmBaseParams.set_isA4W4Optimize(0);
  tilingData.gmmBaseParams.set_isSingleTensor(1);
  tilingData.gmmBaseParams.set_isA8W4MSDPreNZ(0);
  // singleWeight/singleX/singleY 全为 1 时基线只读 list[0]，其余位置填同一份值
  int32_t mList[GMM_ARRAY_LEN] = {0};
  int32_t kList[GMM_ARRAY_LEN] = {0};
  int32_t nList[GMM_ARRAY_LEN] = {0};
  for (int64_t i = 0; i < GMM_ARRAY_LEN; ++i) {
    kList[i] = static_cast<int32_t>(k);
    nList[i] = static_cast<int32_t>(n);
  }
  tilingData.gmmArray.set_mList(mList);
  tilingData.gmmArray.set_kList(kList);
  tilingData.gmmArray.set_nList(nList);

  MultiCoreMatmulTiling tiling(platformInfo);
  tiling.SetAType(TPosition::GM, CubeFormat::ND,
                  matmul_tiling::DataType::DT_BF16);
  tiling.SetBType(TPosition::GM, CubeFormat::NZ,
                  matmul_tiling::DataType::DT_BF16);
  // 直接出 bf16, fixpipe 内部完成 fp32 累加结果的截断
  tiling.SetCType(TPosition::GM, CubeFormat::ND,
                  matmul_tiling::DataType::DT_BF16);
  tiling.SetBias(false);
  tiling.SetShape(baseM, baseN, k);
  tiling.SetFixSplit(baseM, baseN, baseK);
  tiling.SetOrgShape(m, n, k);
  tiling.SetBufferSpace(l1Size, l0cSize, compileInfoPtr->ubSize_);
  if (tiling.GetTiling(tilingData.mmTilingData) == -1) {
    OP_LOGE(context->GetNodeName(),
            "grouped_matmul_weight_nz_qwen_tiling, get tiling failed");
    return ge::GRAPH_FAILED;
  }
  tilingData.mmTilingData.set_shareMode(0);
  tilingData.mmTilingData.set_dbL0C(1);
  tilingData.mmTilingData.set_baseM(baseM);
  tilingData.mmTilingData.set_baseN(baseN);
  tilingData.mmTilingData.set_baseK(baseK);
  tilingData.mmTilingData.set_stepKa(stepKa);
  tilingData.mmTilingData.set_depthA1(stepKa * DOUBLE_BUFFER);
  tilingData.mmTilingData.set_stepKb(stepKb);
  tilingData.mmTilingData.set_depthB1(stepKb * DOUBLE_BUFFER);
  tilingData.mmTilingData.set_stepM(1);
  tilingData.mmTilingData.set_stepN(1);
  tilingData.mmTilingData.set_usedCoreNum(static_cast<uint32_t>(coreNum));

  auto workspaceSizes = context->GetWorkspaceSizes(1);
  workspaceSizes[0] = SYS_WORKSPACE_SIZE;

  // 选 kernel：两个 key 各自编成一份独立 binary，kernel 侧不再做运行时分派
  context->SetTilingKey(useQwen ? TILING_KEY_QWEN : TILING_KEY_BASELINE);
  // 两条 kernel 都用了 WaitPreTaskEnd/SetNextTaskStart，统一走 batch 调度，
  // 回落时也不会多出一次启动同步的开销
  context->SetScheduleMode(BATCH_MODE_SCHEDULE);
  tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(),
                          context->GetRawTilingData()->GetCapacity());
  context->SetBlockDim(static_cast<uint32_t>(coreNum));
  context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
  return GRAPH_SUCCESS;
}

graphStatus TilingPrepareForGMMWeightNzQwen(gert::TilingParseContext* context) {
  fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
  auto compileInfoPtr = context->GetCompiledInfo<GMMQwenCompileInfo>();
  auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
  compileInfoPtr->aicNum_ = ascendcPlatform.GetCoreNumAic();
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB,
                                 compileInfoPtr->ubSize_);
  return GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GroupedMatmulWeightNzQwen)
    .Tiling(TilingGMMWeightNzQwen)
    .TilingParse<GMMQwenCompileInfo>(TilingPrepareForGMMWeightNzQwen);
}  // namespace optiling
