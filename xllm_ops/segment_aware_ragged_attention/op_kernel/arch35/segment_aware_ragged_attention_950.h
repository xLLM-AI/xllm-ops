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

#include "../segment_aware_ragged_attention_tiling.h"
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "paired_mixed_kernel.h"
#include "prefix_epoch_kernel.h"
#include "stable_scale.h"
#include "stream950_kernel.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void segment_aware_ragged_attention(
    GM_ADDR query,
    GM_ADDR key,
    GM_ADDR value,
    GM_ADDR qSeqStarts,
    GM_ADDR segmentOffsets,
    GM_ADDR segmentRules,
    GM_ADDR prefixLens,
    GM_ADDR keyCache,
    GM_ADDR valueCache,
    GM_ADDR blockTable,
    GM_ADDR smScale,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  REGISTER_TILING_DEFAULT(optiling::SegmentAwareRaggedAttentionTilingData);
  GET_TILING_DATA_WITH_STRUCT(
      optiling::SegmentAwareRaggedAttentionTilingData, tilingData, tiling);
  constexpr float defaultScale = 0.0883883461356163f;
  GlobalTensor<uint32_t> scaleInput;
  scaleInput.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(smScale));
  const uint32_t scaleBits = scaleInput.GetValue(0);
  const uint32_t scaleMagnitude = scaleBits & 0x7fffffffU;
  const float scaleValue = __builtin_bit_cast(float, scaleBits);
  if (scaleMagnitude == 0) {
    SaraStableScale::RunZeroScale(value,
                                  qSeqStarts,
                                  segmentOffsets,
                                  segmentRules,
                                  prefixLens,
                                  valueCache,
                                  blockTable,
                                  output,
                                  tilingData);
    return;
  }
  GM_ADDR guard = GetUserWorkspace(workspace);
  GM_ADDR user =
      guard + optiling::ScoreGuardWorkspaceBytes(tilingData.usedCoreNum);
  if (scaleMagnitude < 0x00800000U ||
      scaleMagnitude >= SaraStableScale::kScaleThreshold) {
    SaraStableScale::Run(query,
                         key,
                         value,
                         qSeqStarts,
                         segmentOffsets,
                         segmentRules,
                         prefixLens,
                         keyCache,
                         valueCache,
                         blockTable,
                         output,
                         tilingData,
                         scaleBits);
    return;
  }
  int32_t scanRank = 0;
  int32_t earlyLanes = tilingData.usedCoreNum * 2;
  int32_t scanLanes = earlyLanes;
  if ASCEND_IS_AIV {
    scanRank = GetBlockIdx();
    if (scaleValue == defaultScale && tilingData.batch == 1 && tilingData.usedCoreNum >= 12) {
      bool lateOnLowCores = false;
      int32_t lateCores = 0;
      if ((TILING_KEY_IS(4) && tilingData.maxSegs < 512) ||
          (TILING_KEY_IS(2) && tilingData.headDim == 64)) {
        lateCores = tilingData.usedCoreNum / 2;
        lateOnLowCores = true;
      } else if (TILING_KEY_IS(2) && tilingData.headDim == 128 &&
                 tilingData.maxSegs <= 5) {
        lateCores = tilingData.usedCoreNum / 2 - 2;
        const int queryTiles = (tilingData.totalQ + 127) / 128;
        if ((queryTiles & 1) != 0 && tilingData.totalQ % 128 > 64) {
          lateOnLowCores = true;
        }
      }
      earlyLanes -= lateCores * 2;
      if (lateOnLowCores) {
        scanRank = tilingData.usedCoreNum * 2 - 1 - scanRank;
      }
    }
    if (TILING_KEY_IS(2) && scaleValue == defaultScale &&
        tilingData.batch == 1 && tilingData.headDim == 64 &&
        tilingData.usedCoreNum >= 12) {
      // The D64 stream assigns its partial final wave to low core IDs.
      // Leave those lanes free when the entire tail fits on a few cores.
      const int32_t queryTiles = (tilingData.totalQ + 127) / 128;
      const int32_t tailCores = (queryTiles * 8) % tilingData.usedCoreNum;
      if (tailCores <= tilingData.usedCoreNum / 4) scanLanes -= tailCores * 2;
    }
    if (TILING_KEY_IS(3) && scaleValue == defaultScale &&
        tilingData.usedCoreNum == 28 && (tilingData.totalQ + 127) / 128 == 15 &&
        tilingData.totalQ % 128 > 0 && tilingData.totalQ % 128 <= 16) {
      const int32_t core = scanRank / 2;
      const int32_t lane = scanRank % 2;
      // Leave the longest prefix groups free to compute. The remaining
      // lanes receive consecutive ranks covering all Q and K elements.
      scanLanes -= 12;
      if (core == 18 || core == 22 || core >= 24) {
        scanRank = scanLanes + lane;
      } else {
        scanRank = (core - (core > 18) - (core > 22)) * 2 + lane;
      }
      earlyLanes = scanLanes;
    }
    if (scanRank < earlyLanes || scanRank >= scanLanes) {
      SaraStableScale::ScanScoreInputs(query, key, prefixLens, keyCache,
          blockTable, guard, tilingData, scaleMagnitude, scanRank, earlyLanes, scanLanes);
    }
  }
  if (TILING_KEY_IS(2)) {
    KERNEL_TASK_TYPE(2, KERNEL_TYPE_MIX_AIC_1_2);
    constexpr uint64_t kStageElements = 128ULL * 128ULL;
    const uint64_t elements = static_cast<uint64_t>(tilingData.usedCoreNum) *
                              tilingData.numStages * kStageElements;
    const uint64_t outputBytes = static_cast<uint64_t>(tilingData.usedCoreNum) *
                                 tilingData.numStages * 128ULL *
                                 tilingData.headDim * sizeof(bfloat16_t);
    GM_ADDR scoreFp32 = user + elements * 2 * sizeof(bfloat16_t) + outputBytes;
    GlobalTensor<int> prefixDispatch;
    prefixDispatch.SetGlobalBuffer((__gm__ int*)prefixLens);
    const int prefixDispatchValue = prefixDispatch.GetValue(0);
    if (tilingData.headDim == 128 && tilingData.batch == 1 &&
        tilingData.maxSegs >= 6 && tilingData.maxSegs <= 30 &&
        (prefixDispatchValue == 512 || prefixDispatchValue == 1024)) {
      SegmentAttentionPrefixStream<128, false>(
          query,
          key,
          value,
          output,
          qSeqStarts,
          segmentOffsets,
          segmentRules,
          user,
          user + elements * sizeof(bfloat16_t),
          user + elements * 2 * sizeof(bfloat16_t),
          scoreFp32,
          keyCache,
          valueCache,
          blockTable,
          prefixLens,
          smScale,
          tilingData.numKVHeads,
          tilingData.kvGroup,
          tilingData.usedCoreNum,
          tilingData.numStages,
          tilingData.crossInterval,
          tilingData.totalQ,
          tilingData.batch,
          tilingData.maxSegs,
          tilingData.maxBlocks);
    } else if (tilingData.headDim == 128 && tilingData.batch == 1 &&
               tilingData.maxSegs >= 6 && tilingData.maxSegs <= 30 &&
               (prefixDispatchValue != 0 || scaleValue != defaultScale)) {
      SegmentAttentionPrefixStream<128, true>(
          query,
          key,
          value,
          output,
          qSeqStarts,
          segmentOffsets,
          segmentRules,
          user,
          user + elements * sizeof(bfloat16_t),
          user + elements * 2 * sizeof(bfloat16_t),
          scoreFp32,
          keyCache,
          valueCache,
          blockTable,
          prefixLens,
          smScale,
          tilingData.numKVHeads,
          tilingData.kvGroup,
          tilingData.usedCoreNum,
          tilingData.numStages,
          tilingData.crossInterval,
          tilingData.totalQ,
          tilingData.batch,
          tilingData.maxSegs,
          tilingData.maxBlocks);
    } else if (tilingData.headDim == 128) {
      if (scaleValue == defaultScale) {
        SegmentAttentionStream<128, true, 0, true, false, true, false, float, 48>(
            query,
            key,
            value,
            output,
            qSeqStarts,
            segmentOffsets,
            segmentRules,
            user,
            user + elements * sizeof(bfloat16_t),
            user + elements * 2 * sizeof(bfloat16_t),
            scoreFp32,
            keyCache,
            valueCache,
            blockTable,
            prefixLens,
            smScale,
            tilingData.numKVHeads,
            tilingData.kvGroup,
            tilingData.usedCoreNum,
            tilingData.numStages,
            tilingData.crossInterval,
            tilingData.totalQ,
            tilingData.batch,
            tilingData.maxSegs,
            tilingData.maxBlocks);
      } else {
        SegmentAttentionStream<128, false, 0, true>(
            query,
            key,
            value,
            output,
            qSeqStarts,
            segmentOffsets,
            segmentRules,
            user,
            user + elements * sizeof(bfloat16_t),
            user + elements * 2 * sizeof(bfloat16_t),
            scoreFp32,
            keyCache,
            valueCache,
            blockTable,
            prefixLens,
            smScale,
            tilingData.numKVHeads,
            tilingData.kvGroup,
            tilingData.usedCoreNum,
            tilingData.numStages,
            tilingData.crossInterval,
            tilingData.totalQ,
            tilingData.batch,
            tilingData.maxSegs,
            tilingData.maxBlocks);
      }
    } else if (tilingData.headDim == 64 && tilingData.batch == 1) {
      SegmentAttentionStreamSmall<64>(query,
                                      key,
                                      value,
                                      output,
                                      qSeqStarts,
                                      segmentOffsets,
                                      segmentRules,
                                      user,
                                      user + elements * sizeof(bfloat16_t),
                                      user + elements * 2 * sizeof(bfloat16_t),
                                      scoreFp32,
                                      keyCache,
                                      valueCache,
                                      blockTable,
                                      prefixLens,
                                      smScale,
                                      tilingData.numKVHeads,
                                      tilingData.kvGroup,
                                      tilingData.usedCoreNum,
                                      tilingData.numStages,
                                      tilingData.crossInterval,
                                      tilingData.totalQ,
                                      tilingData.batch,
                                      tilingData.maxSegs,
                                      tilingData.maxBlocks);
    } else if (tilingData.headDim == 32 && tilingData.batch == 1) {
      SegmentAttentionStreamSmall<32>(query,
                                      key,
                                      value,
                                      output,
                                      qSeqStarts,
                                      segmentOffsets,
                                      segmentRules,
                                      user,
                                      user + elements * sizeof(bfloat16_t),
                                      user + elements * 2 * sizeof(bfloat16_t),
                                      scoreFp32,
                                      keyCache,
                                      valueCache,
                                      blockTable,
                                      prefixLens,
                                      smScale,
                                      tilingData.numKVHeads,
                                      tilingData.kvGroup,
                                      tilingData.usedCoreNum,
                                      tilingData.numStages,
                                      tilingData.crossInterval,
                                      tilingData.totalQ,
                                      tilingData.batch,
                                      tilingData.maxSegs,
                                      tilingData.maxBlocks);
    } else if (tilingData.headDim == 64) {
      SegmentAttentionPaired<64>(query,
                                 key,
                                 value,
                                 output,
                                 qSeqStarts,
                                 segmentOffsets,
                                 segmentRules,
                                 user,
                                 user + elements * sizeof(bfloat16_t),
                                 user + elements * 2 * sizeof(bfloat16_t),
                                 scoreFp32,
                                 keyCache,
                                 valueCache,
                                 blockTable,
                                 prefixLens,
                                 smScale,
                                 tilingData.numKVHeads,
                                 tilingData.kvGroup,
                                 tilingData.usedCoreNum,
                                 tilingData.numStages,
                                 tilingData.crossInterval,
                                 tilingData.totalQ,
                                 tilingData.batch,
                                 tilingData.maxSegs,
                                 tilingData.maxBlocks);
    } else {
      SegmentAttentionPaired<32>(query,
                                 key,
                                 value,
                                 output,
                                 qSeqStarts,
                                 segmentOffsets,
                                 segmentRules,
                                 user,
                                 user + elements * sizeof(bfloat16_t),
                                 user + elements * 2 * sizeof(bfloat16_t),
                                 scoreFp32,
                                 keyCache,
                                 valueCache,
                                 blockTable,
                                 prefixLens,
                                 smScale,
                                 tilingData.numKVHeads,
                                 tilingData.kvGroup,
                                 tilingData.usedCoreNum,
                                 tilingData.numStages,
                                 tilingData.crossInterval,
                                 tilingData.totalQ,
                                 tilingData.batch,
                                 tilingData.maxSegs,
                                 tilingData.maxBlocks);
    }
  }
  // Complex mixed-row masks and batch prefetch compile separately from
  // the short, single-request stream to avoid extra scalar register pressure.
  if (TILING_KEY_IS(4)) {
    KERNEL_TASK_TYPE(4, KERNEL_TYPE_MIX_AIC_1_2);
    constexpr uint64_t kStageElements = 128ULL * 128ULL;
    const uint64_t elements = static_cast<uint64_t>(tilingData.usedCoreNum) *
                              tilingData.numStages * kStageElements;
    const uint64_t outputBytes = static_cast<uint64_t>(tilingData.usedCoreNum) *
                                 tilingData.numStages * 128ULL *
                                 tilingData.headDim * sizeof(bfloat16_t);
    GM_ADDR scoreFp32 = user + elements * 2 * sizeof(bfloat16_t) + outputBytes;
    if (scaleValue == defaultScale) {
      GlobalTensor<int> epochPrefix;
      epochPrefix.SetGlobalBuffer((__gm__ int*)prefixLens);
      if (tilingData.batch == 1 && tilingData.maxSegs >= 512 &&
          tilingData.totalQ <= 16384 && epochPrefix.GetValue(0) == 0) {
        SaraPrefixEpoch::SegmentAttentionStream<128, true, half, half, true>(
            query,
            key,
            value,
            output,
            qSeqStarts,
            segmentOffsets,
            segmentRules,
            user,
            user + elements * sizeof(bfloat16_t),
            user + elements * 2 * sizeof(bfloat16_t),
            scoreFp32,
            keyCache,
            valueCache,
            blockTable,
            prefixLens,
            smScale,
            tilingData.numKVHeads,
            tilingData.kvGroup,
            tilingData.usedCoreNum,
            tilingData.numStages,
            tilingData.crossInterval,
            tilingData.totalQ,
            tilingData.batch,
            tilingData.maxSegs,
            tilingData.maxBlocks);
      } else {
        SegmentAttentionStream<128,
                               true,
                               0,
                               false,
                               true,
                               true,
                               true,
                               float,
                               48,
                               1>(query,
                                  key,
                                  value,
                                  output,
                                  qSeqStarts,
                                  segmentOffsets,
                                  segmentRules,
                                  user,
                                  user + elements * sizeof(bfloat16_t),
                                  user + elements * 2 * sizeof(bfloat16_t),
                                  scoreFp32,
                                  keyCache,
                                  valueCache,
                                  blockTable,
                                  prefixLens,
                                  smScale,
                                  tilingData.numKVHeads,
                                  tilingData.kvGroup,
                                  tilingData.usedCoreNum,
                                  tilingData.numStages,
                                  tilingData.crossInterval,
                                  tilingData.totalQ,
                                  tilingData.batch,
                                  tilingData.maxSegs,
                                  tilingData.maxBlocks);
      }
    } else {
      SegmentAttentionStream<128, false, 0, false, true>(
          query,
          key,
          value,
          output,
          qSeqStarts,
          segmentOffsets,
          segmentRules,
          user,
          user + elements * sizeof(bfloat16_t),
          user + elements * 2 * sizeof(bfloat16_t),
          scoreFp32,
          keyCache,
          valueCache,
          blockTable,
          prefixLens,
          smScale,
          tilingData.numKVHeads,
          tilingData.kvGroup,
          tilingData.usedCoreNum,
          tilingData.numStages,
          tilingData.crossInterval,
          tilingData.totalQ,
          tilingData.batch,
          tilingData.maxSegs,
          tilingData.maxBlocks);
    }
  }
  // Compile paired KV-epoch planning independently from the ordinary stream.
  if (TILING_KEY_IS(5)) {
    KERNEL_TASK_TYPE(5, KERNEL_TYPE_MIX_AIC_1_2);
    constexpr uint64_t kStageElements = 128ULL * 128ULL;
    const uint64_t elements = static_cast<uint64_t>(tilingData.usedCoreNum) *
                              tilingData.numStages * kStageElements;
    const uint64_t outputBytes = static_cast<uint64_t>(tilingData.usedCoreNum) *
                                 tilingData.numStages * 128ULL *
                                 tilingData.headDim * sizeof(bfloat16_t);
    GM_ADDR scoreFp32 = user + elements * 2 * sizeof(bfloat16_t) + outputBytes;
    GlobalTensor<int> pairedPrefix;
    pairedPrefix.SetGlobalBuffer((__gm__ int*)prefixLens);
    if (pairedPrefix.GetValue(0) == 0 && scaleValue == defaultScale) {
      SaraPrefixEpoch::SegmentAttentionStream<128, true, half, half>(
          query,
          key,
          value,
          output,
          qSeqStarts,
          segmentOffsets,
          segmentRules,
          user,
          user + elements * sizeof(bfloat16_t),
          user + elements * 2 * sizeof(bfloat16_t),
          scoreFp32,
          keyCache,
          valueCache,
          blockTable,
          prefixLens,
          smScale,
          tilingData.numKVHeads,
          tilingData.kvGroup,
          tilingData.usedCoreNum,
          tilingData.numStages,
          tilingData.crossInterval,
          tilingData.totalQ,
          tilingData.batch,
          tilingData.maxSegs,
          tilingData.maxBlocks);
    } else {
      SegmentAttentionStream<128, false, 0, true>(
          query,
          key,
          value,
          output,
          qSeqStarts,
          segmentOffsets,
          segmentRules,
          user,
          user + elements * sizeof(bfloat16_t),
          user + elements * 2 * sizeof(bfloat16_t),
          scoreFp32,
          keyCache,
          valueCache,
          blockTable,
          prefixLens,
          smScale,
          tilingData.numKVHeads,
          tilingData.kvGroup,
          tilingData.usedCoreNum,
          tilingData.numStages,
          tilingData.crossInterval,
          tilingData.totalQ,
          tilingData.batch,
          tilingData.maxSegs,
          tilingData.maxBlocks);
    }
  }
  if (TILING_KEY_IS(3)) {
    KERNEL_TASK_TYPE(3, KERNEL_TYPE_MIX_AIC_1_2);
    constexpr uint64_t kStageElements = 128ULL * 128ULL;
    const uint64_t elements = static_cast<uint64_t>(tilingData.usedCoreNum) *
                              tilingData.numStages * kStageElements;
    const uint64_t outputBytes = static_cast<uint64_t>(tilingData.usedCoreNum) *
                                 tilingData.numStages * 128ULL *
                                 tilingData.headDim * sizeof(bfloat16_t);
    GM_ADDR scoreFp32 = user + elements * 2 * sizeof(bfloat16_t) + outputBytes;
    GlobalTensor<int> prefix;
    prefix.SetGlobalBuffer((__gm__ int*)prefixLens);
    const int matched = prefix.GetValue(0);
#define SARA_PREFIX_CALL(...)                           \
  __VA_ARGS__(query,                                    \
              key,                                      \
              value,                                    \
              output,                                   \
              qSeqStarts,                               \
              segmentOffsets,                           \
              segmentRules,                             \
              user,                                     \
              user + elements * sizeof(bfloat16_t),     \
              user + elements * 2 * sizeof(bfloat16_t), \
              scoreFp32,                                \
              keyCache,                                 \
              valueCache,                               \
              blockTable,                               \
              prefixLens,                               \
              smScale,                                  \
              tilingData.numKVHeads,                    \
              tilingData.kvGroup,                       \
              tilingData.usedCoreNum,                   \
              tilingData.numStages,                     \
              tilingData.crossInterval,                 \
              tilingData.totalQ,                        \
              tilingData.batch,                         \
              tilingData.maxSegs,                       \
              tilingData.maxBlocks)
    if ((matched == 512 || matched == 1024) && scaleValue == defaultScale) {
      const int qtiles = (tilingData.totalQ + 127) / 128;
      if (qtiles >= 7 && (qtiles & 1) && tilingData.totalQ % 128 > 0 &&
          tilingData.totalQ % 128 <= 16) {
        SARA_PREFIX_CALL(
            SaraPrefixEpoch::SegmentAttentionStream<128, true, half, half>);
      } else {
        SARA_PREFIX_CALL(SaraPrefixEpoch::SegmentAttentionStream<128>);
      }
    } else if (matched == 512 || matched == 1024) {
      SARA_PREFIX_CALL(SegmentAttentionPrefixStream<128, false>);
    } else {
      SARA_PREFIX_CALL(SegmentAttentionPrefixStream<128, true>);
    }
#undef SARA_PREFIX_CALL
  }
  // Publish the speculative result only after every writer finished. An
  // overflow risk on any shard triggers an exact replay of the output.
  if ASCEND_IS_AIV {
    if (scanRank >= earlyLanes && scanRank < scanLanes) {
      PipeBarrier<PIPE_ALL>();
      SaraStableScale::ScanScoreInputs(query, key, prefixLens, keyCache,
          blockTable, guard, tilingData, scaleMagnitude, scanRank, earlyLanes, scanLanes);
    }
    if (SaraStableScale::NeedsWideDot(guard, scanLanes)) {
      SyncAll<true>();
      SaraStableScale::Run(query,
                           key,
                           value,
                           qSeqStarts,
                           segmentOffsets,
                           segmentRules,
                           prefixLens,
                           keyCache,
                           valueCache,
                           blockTable,
                           output,
                           tilingData,
                           scaleBits);
    }
  }
}
