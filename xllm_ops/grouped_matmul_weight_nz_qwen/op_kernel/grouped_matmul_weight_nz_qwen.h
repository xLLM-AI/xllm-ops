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
 * \file grouped_matmul_weight_nz_qwen.h
 * \brief BF16 grouped matmul, pure cube (no epilogue).
 *
 * 切分：按 (expert, mIdx, nIdx) 做 task，y 直接以 bf16 落盘。
 * 与 moe_grouped_matmul_swiglu 共用同一套 task 遍历与微切分，唯一的区别是
 * 没有 gate/up 配对、没有 vector 段，因此 kernel type 是 AIC-only。
 * group_list 支持 cumsum(0) 与 count(1) 两种语义，专家号即行号。
 */
#ifndef GROUPED_MATMUL_WEIGHT_NZ_QWEN_H
#define GROUPED_MATMUL_WEIGHT_NZ_QWEN_H

#include "grouped_matmul_weight_nz_qwen_utils.h"

namespace GROUPED_MATMUL_WEIGHT_NZ_QWEN {
/** @brief internal computation class */
template <class mmType>
class GMMQwenCompute {
 public:
  using AT = typename mmType::AT::T;
  using BT = typename mmType::BT::T;
  constexpr static bool transposeX = mmType::AT::isTrans;
  constexpr static bool transposeW = mmType::BT::isTrans;

  __aicore__ inline explicit GMMQwenCompute(typename mmType::MT& mm_)
      : mm(mm_) {}

  __aicore__ inline void Init(
      GM_ADDR x,
      GM_ADDR weight,
      GM_ADDR groupList,
      GM_ADDR y,
      const GMMQwenExtParams* __restrict gmmParamsIN,
      const TCubeTiling* __restrict mmTilingDataIN,
      TPipe* tPipeIN);

  __aicore__ inline void Process();

 private:
  __aicore__ inline void TaskLoop();
  __aicore__ inline void SetMNConfig(int32_t splitValue);
  __aicore__ inline void ComputeTileShape();
  __aicore__ inline void MMCompute();
  __aicore__ inline uint64_t GetWOffset(uint32_t col, uint32_t k);

 private:
  typename mmType::MT& mm;
  const GMMQwenExtParams* __restrict gmmParams = nullptr;
  const TCubeTiling* __restrict mmTilingData = nullptr;
  GlobalTensor<bfloat16_t> xGM;
  GlobalTensor<bfloat16_t> weightGM;
  GlobalTensor<int64_t> groupListGM;
  GlobalTensor<bfloat16_t> yGM;
  uint32_t blockIdx = 0;
  uint32_t coreNum = 0;
  int64_t outLen = 0;  // N
  GM_ADDR xTensorPtr = nullptr;
  GM_ADDR weightTensorPtr = nullptr;
  MNConfig mn;
};

template <class mmType>
__aicore__ inline void GMMQwenCompute<mmType>::Init(
    GM_ADDR x,
    GM_ADDR weight,
    GM_ADDR groupList,
    GM_ADDR y,
    const GMMQwenExtParams* __restrict gmmParamsIn,
    const TCubeTiling* __restrict mmTilingDataIN,
    TPipe* tPipeIN) {
  (void)tPipeIN;
  blockIdx = GetBlockIdx();
  mmTilingData = mmTilingDataIN;
  gmmParams = gmmParamsIn;
  xTensorPtr = x;
  weightTensorPtr = weight;
  coreNum = gmmParams->coreNum;
  outLen = static_cast<int64_t>(gmmParams->N);
  groupListGM.SetGlobalBuffer((__gm__ int64_t*)groupList, gmmParams->groupNum);
  yGM.SetGlobalBuffer((__gm__ bfloat16_t*)y,
                      static_cast<int64_t>(gmmParams->M) * outLen);
}

template <class mmType>
__aicore__ inline void GMMQwenCompute<mmType>::Process() { TaskLoop(); }

template <class mmType>
__aicore__ inline void GMMQwenCompute<mmType>::TaskLoop() {
  uint32_t count = 0;
  int32_t preOffset = 0;
  for (uint32_t groupIdx = 0; groupIdx < gmmParams->groupNum; ++groupIdx) {
    const int32_t raw = static_cast<int32_t>(groupListGM.GetValue(groupIdx));
    // groupListType: 0 = cumsum（差值即该专家行数），1 = 直接给行数
    const int32_t splitValue =
        gmmParams->groupListType == 0 ? raw - preOffset : raw;
    preOffset = raw;
    // 偏移累加的是上一个专家占据的行（首轮 mn.m == 0）
    mn.rowBase += mn.m;
    mn.xBaseOffset += mn.m * mn.k;
    SetMNConfig(splitValue);
    if (mn.m <= 0) {
      continue;
    }
    mn.wBaseOffset = AlignUp<16>(mn.k) * AlignUp<16>(static_cast<int64_t>(groupIdx) * mn.n);
    mn.blockDimM = Ceil(mn.m, mn.baseM);
    mn.blockDimN = Ceil(mn.n, mn.blockN);

    uint32_t curCount = count + static_cast<uint32_t>(mn.blockDimM * mn.blockDimN);
    uint32_t curBlock = blockIdx >= count ? blockIdx : blockIdx + coreNum;
    while (curBlock < curCount) {
      mn.mIdx = static_cast<int64_t>(curBlock - count) / mn.blockDimN;
      mn.nIdx = static_cast<int64_t>(curBlock - count) % mn.blockDimN;
      ComputeTileShape();
      MMCompute();
      curBlock += coreNum;
    }
    count = curCount % coreNum;
  }
}

template <class mmType>
__aicore__ inline void GMMQwenCompute<mmType>::SetMNConfig(
    int32_t splitValue) {
  mn.m = static_cast<int64_t>(splitValue);
  mn.k = static_cast<int64_t>(gmmParams->K);
  mn.n = outLen;
  mn.blockN = static_cast<int64_t>(gmmParams->blockN);
  mn.baseM = static_cast<int64_t>(gmmParams->baseM);
  mn.singleM = mn.baseM;
}

template <class mmType>
__aicore__ inline void GMMQwenCompute<mmType>::ComputeTileShape() {
  mn.curM = mn.mIdx < mn.blockDimM - 1 ? mn.singleM
                                       : mn.m - mn.mIdx * mn.singleM;
  mn.colOffset = mn.nIdx * mn.blockN;
  mn.curN = mn.nIdx < mn.blockDimN - 1 ? mn.blockN : mn.n - mn.colOffset;
}

template <class mmType>
__aicore__ inline uint64_t GMMQwenCompute<mmType>::GetWOffset(
    uint32_t col,
    uint32_t k) {
  uint64_t wOffset = 0;
  if constexpr (mmType::BT::format == CubeFormat::NZ) {
    wOffset = static_cast<uint64_t>(col) * AlignUp<16>(k);
  } else {
    wOffset = col;
  }
  return wOffset;
}

template <class mmType>
__aicore__ inline void GMMQwenCompute<mmType>::MMCompute() {
  const uint64_t xOffset =
      static_cast<uint64_t>(mn.mIdx * mn.singleM * mn.k);
  const uint64_t outBase =
      static_cast<uint64_t>(mn.rowBase + mn.mIdx * mn.singleM) * mn.n +
      static_cast<uint64_t>(mn.colOffset);
  xGM.SetGlobalBuffer((__gm__ bfloat16_t*)xTensorPtr + mn.xBaseOffset);
  weightGM.SetGlobalBuffer(
      (__gm__ bfloat16_t*)weightTensorPtr + mn.wBaseOffset +
      GetWOffset(static_cast<uint32_t>(mn.colOffset), static_cast<uint32_t>(mn.k)));
  // blockDimM == 1 时每个权重 tile 只被读一次，进 L2 只会挤掉别的东西
  if (mn.blockDimM == 1) {
    weightGM.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
  }

  mm.SetOrgShape(mn.m, mn.n, mn.k);
  mm.SetSingleShape(mn.curM, mn.curN, mn.k);
  mm.SetTensorA(xGM[xOffset], transposeX);
  mm.SetTensorB(weightGM, transposeW);
  mm.template IterateAll<true>(yGM[outBase], 0);
}

}  // namespace GROUPED_MATMUL_WEIGHT_NZ_QWEN
#endif
