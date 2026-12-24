#include "mega_gdn_decode_tiling.h"

#include <algorithm>
#include <cstdint>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

// This implementation include depends on the complete CANN host declarations.
#include "mega_gdn_decode_tiling_a5.inc"

namespace optiling {

namespace {

constexpr int64_t kHeadDim = 128;
constexpr int64_t kConvStateLen = 3;
constexpr int64_t kMaxNumCacheSlots = 1024;
constexpr int64_t kMaxBatchSize = 32;
constexpr size_t kFlaSsmStateLayoutAttr = 0;

// Multi-concurrency kernel templates:
// A single Q/K group has 1..4 V heads. When cores would otherwise sit
// idle, split its V stripe; in the balanced multi-group cases a stripe
// can also span Q/K groups within one batch row.
constexpr uint64_t kSingleGroupFla[] = {101, 107, 108, 109};
constexpr uint64_t kKeySharedQkFla = 106;
constexpr uint64_t kKeySharedPairFla = 110;
constexpr uint64_t kKeyStripeFourFla = 115;
constexpr uint64_t kKeyStripeEightFla = 116;
constexpr uint64_t kKeySmallSingleNonFla = 111;
constexpr uint64_t kKeyUpfrontPureFla = 104;
constexpr uint64_t kKeyUpfrontPureNonFla = 114;
constexpr uint64_t kKeyUpfrontCoalescedFla = 102;
constexpr uint64_t kKeyUpfrontCoalescedNonFla = 112;
constexpr uint64_t kKeyMultiGrpStreamFla = 103;
constexpr uint64_t kKeyMultiGrpStreamNonFla = 113;
constexpr uint64_t kKeySplitIdxFla = 2001;
constexpr uint64_t kKeySplitIdxNonFla = 2011;

bool IsSupportedShape(int64_t numKHeads, int64_t numVHeads) {
  if (numKHeads < 1 || numKHeads > 16 || (numKHeads & (numKHeads - 1)) != 0 ||
      numVHeads % numKHeads != 0) {
    return false;
  }
  const int64_t vHeadsPerK = numVHeads / numKHeads;
  return vHeadsPerK >= 1 && vHeadsPerK <= 4;
}

ge::graphStatus GetShapeInfo(gert::TilingContext* context,
                             int64_t& batchSize,
                             int64_t& convTileCount,
                             int64_t& numVHeads,
                             int64_t& numKHeads,
                             bool& splitIndices) {
  const auto* qkvShape = context->GetInputShape(0);
  const auto* zShape = context->GetInputShape(1);
  const auto* convWeightShape = context->GetInputShape(4);
  const auto* convStateShape = context->GetInputShape(5);
  const auto* ssmStateShape = context->GetInputShape(8);
  const auto* readStateIndicesShape = context->GetInputShape(9);
  const auto* writeStateIndicesShape = context->GetInputShape(10);
  if (qkvShape == nullptr || zShape == nullptr || convWeightShape == nullptr ||
      convStateShape == nullptr || ssmStateShape == nullptr ||
      readStateIndicesShape == nullptr || writeStateIndicesShape == nullptr) {
    return ge::GRAPH_FAILED;
  }

  const gert::Shape& qkv = qkvShape->GetOriginShape();
  const gert::Shape& z = zShape->GetOriginShape();
  const gert::Shape& convWeight = convWeightShape->GetStorageShape();
  const gert::Shape& convState = convStateShape->GetStorageShape();
  const gert::Shape& ssmState = ssmStateShape->GetStorageShape();
  const gert::Shape& readStateIndices = readStateIndicesShape->GetStorageShape();
  const gert::Shape& writeStateIndices = writeStateIndicesShape->GetStorageShape();
  if (qkv.GetDimNum() != 2 || z.GetDimNum() != 3 ||
      convWeight.GetDimNum() != 2 || convState.GetDimNum() != 3 ||
      ssmState.GetDimNum() != 4) {
    return ge::GRAPH_FAILED;
  }

  batchSize = qkv.GetDim(0);
  splitIndices = readStateIndices.GetDimNum() == 2;
  const bool validIndices =
      splitIndices ? readStateIndices.GetDim(0) == batchSize &&
                         readStateIndices.GetDim(1) == 2 &&
                         writeStateIndices.GetDimNum() == 2 &&
                         writeStateIndices.GetDim(0) == batchSize &&
                         writeStateIndices.GetDim(1) == 2
                   : readStateIndices.GetDimNum() == 1 &&
                         writeStateIndices.GetDimNum() == 1 &&
                         readStateIndices.GetDim(0) == batchSize &&
                         writeStateIndices.GetDim(0) == batchSize;
  const int64_t convDim = qkv.GetDim(1);
  numVHeads = z.GetDim(1);
  const int64_t qkWidth = convDim - numVHeads * kHeadDim;
  if (batchSize < 1 || batchSize > kMaxBatchSize || convDim <= 0 ||
      convDim % kHeadDim != 0 || qkWidth <= 0 ||
      qkWidth % (2 * kHeadDim) != 0 || z.GetDim(0) != batchSize ||
      z.GetDim(2) != kHeadDim || convWeight.GetDim(0) != 4 ||
      convWeight.GetDim(1) != convDim || convState.GetDim(0) < 1 ||
      (!splitIndices && convState.GetDim(0) > kMaxNumCacheSlots) ||
      convState.GetDim(1) != kConvStateLen || convState.GetDim(2) != convDim ||
      ssmState.GetDim(0) < 1 ||
      (!splitIndices && ssmState.GetDim(0) != convState.GetDim(0)) ||
      ssmState.GetDim(1) != numVHeads || ssmState.GetDim(2) != kHeadDim ||
      ssmState.GetDim(3) != kHeadDim || !validIndices) {
    return ge::GRAPH_FAILED;
  }

  numKHeads = qkWidth / (2 * kHeadDim);
  if (!IsSupportedShape(numKHeads, numVHeads)) {
    return ge::GRAPH_FAILED;
  }
  convTileCount = convDim / kHeadDim;
  return ge::GRAPH_SUCCESS;
}

uint32_t CeilDivU32(uint32_t value, uint32_t divisor) {
  return divisor == 0 ? 0 : (value + divisor - 1) / divisor;
}

// Compute the smallest batch-aligned active core count (<= aivCoreNum) that
// keeps the same peak groups-per-core as using all aivCoreNum cores.
// Adapts automatically to any hardware AIV count (e.g. 48 on 910_93/910B1/B2,
// 40 on 910B3/B4): guarantees zero batch-boundary crossing so fast Upfront
// engines stay eligible when aivCoreNum does not divide batchSize (e.g. B=12,16
// on 40-AIV), and avoids redundant active cores when peak work is unchanged
// (e.g. B=8, NK=8 -> 32c instead of 48c/40c).
uint32_t ResolveUpfrontCoreNum(uint32_t batchSize, uint32_t numKHeads,
                               uint32_t aivCoreNum) {
  const uint32_t qkGroups = batchSize * numKHeads;
  if (qkGroups == 0 || aivCoreNum == 0) {
    return aivCoreNum;
  }
  if (qkGroups <= aivCoreNum) {
    return qkGroups;
  }
  const uint32_t maxGrpsAtFull = CeilDivU32(qkGroups, aivCoreNum);
  const uint32_t minCoresPerBatch = CeilDivU32(numKHeads, maxGrpsAtFull);
  const uint32_t alignedCores = batchSize * minCoresPerBatch;
  return (alignedCores <= aivCoreNum) ? alignedCores : aivCoreNum;
}

bool AllCoresSingleBatchUpfront(uint32_t B, uint32_t NK, uint32_t NV, uint32_t coreNum,
                                uint32_t maxGrp, uint32_t maxTiles, uint32_t maxHeads) {
  const uint32_t totalGroups = B * NK;
  const uint32_t ratio = NV / NK;
  const uint32_t tilesPerGrp = 2 + ratio;
  for (uint32_t c = 0; c < coreNum; ++c) {
    const uint32_t gs = (c * totalGroups) / coreNum;
    const uint32_t ge = ((c + 1) * totalGroups) / coreNum;
    if (ge <= gs) continue;
    const uint32_t cnt = ge - gs;
    if (cnt > maxGrp || cnt * tilesPerGrp > maxTiles || cnt * ratio > maxHeads) return false;
    if (gs / NK != (ge - 1) / NK) return false;
  }
  return true;
}

}  // namespace

static ge::graphStatus MegaGdnDecodeTiling(gert::TilingContext* context) {
  if (platform_ascendc::PlatformAscendC(context->GetPlatformInfo())
          .GetSocVersion() == platform_ascendc::SocVersion::ASCEND950) {
    for (size_t i = 0; i < 4; ++i) {
      if (context->InputIsView(i)) {
        return ge::GRAPH_FAILED;
      }
    }
    return gdn_a5_backend::optiling::MegaGdnDecodeTiling(context);
  }

  int64_t batchSize = 0;
  int64_t convTileCount = 0;
  int64_t numVHeads = 0;
  int64_t numKHeads = 0;
  bool splitIndices = false;
  if (GetShapeInfo(context, batchSize, convTileCount, numVHeads, numKHeads,
                   splitIndices) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  // Accept either four dense inputs or the matching row views of the
  // packed QKVZ and BA projections. Storage offsets are applied by ACLNN.
  const int64_t conv = convTileCount * kHeadDim;
  const int64_t value = numVHeads * kHeadDim;
  const int64_t pitches[] = {conv + value, conv + value, 2 * numVHeads, 2 * numVHeads};
  const int64_t dense[] = {conv, value, numVHeads, numVHeads};
  int packedCount = 0;
  for (size_t i = 0; i < 4; ++i) {
    if (!context->InputIsView(i)) {
      continue;
    }
    const auto* st = context->GetInputStride(i);
    const size_t rank = i == 1 ? 3 : 2;
    if (st == nullptr || st->GetDimNum() != rank || st->GetStride(rank - 1) != 1 ||
        (i == 1 && st->GetStride(1) != kHeadDim)) {
      return ge::GRAPH_FAILED;
    }
    if (batchSize == 1 || st->GetStride(0) == dense[i]) {
      continue;
    }
    if (st->GetStride(0) != pitches[i]) {
      return ge::GRAPH_FAILED;
    }
    ++packedCount;
  }
  if (packedCount != 0 && (packedCount != 4 || splitIndices)) {
    return ge::GRAPH_FAILED;
  }
  MegaGdnDecodeTilingData tiling;
  tiling.set_packed_projection(packedCount != 0);
  tiling.set_batch_size(batchSize);
  tiling.set_state_index_width(splitIndices ? 2 : 1);
  tiling.set_num_k_heads(numKHeads);
  tiling.set_num_v_heads(numVHeads);
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                      context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

  const auto* attrs = context->GetAttrs();
  const bool* flaSsmStateLayout =
      attrs == nullptr ? nullptr
                       : attrs->GetAttrPointer<bool>(kFlaSsmStateLayoutAttr);
  if (flaSsmStateLayout == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const bool isFla = *flaSsmStateLayout;

  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  const uint32_t aivCoreNum = platform.GetCoreNumAiv();
  if (aivCoreNum == 0) {
    return ge::GRAPH_FAILED;
  }
  const uint32_t totalHeads = static_cast<uint32_t>(batchSize * numVHeads);
  const uint32_t qkGroups = static_cast<uint32_t>(batchSize * numKHeads);
  const uint32_t convTasks = static_cast<uint32_t>(convTileCount);

  const auto* ssmDesc = context->GetInputDesc(8);
  const auto* ssmOutDesc = context->GetOutputDesc(2);
  if (ssmDesc == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const ge::DataType ssmDtype = ssmDesc->GetDataType();
  if (packedCount != 0 && ssmDtype != ge::DT_FLOAT) {
    return ge::GRAPH_FAILED;
  }
  if (ssmOutDesc != nullptr && ssmOutDesc->GetDataType() != ssmDtype) {
    return ge::GRAPH_FAILED;
  }
  uint64_t stateKeyOffset = 0;
  if (ssmDtype == ge::DT_FLOAT) {
    stateKeyOffset = 0;
  } else if (ssmDtype == ge::DT_FLOAT16) {
    stateKeyOffset = 10000;
  } else if (ssmDtype == ge::DT_BF16) {
    stateKeyOffset = 20000;
  } else {
    return ge::GRAPH_FAILED;
  }

  const uint32_t upfrontCoreNum = ResolveUpfrontCoreNum(
      static_cast<uint32_t>(batchSize), static_cast<uint32_t>(numKHeads),
      aivCoreNum);
  uint64_t tilingKey = 0;
  uint32_t blockDim = aivCoreNum;

  if (stateKeyOffset == 0) {
    if (splitIndices) {
      tilingKey = isFla ? kKeySplitIdxFla : kKeySplitIdxNonFla;
      blockDim = std::min(std::max(convTasks, totalHeads), aivCoreNum);
    } else if (isFla && numVHeads > numKHeads && totalHeads <= aivCoreNum / 2) {
      tilingKey = kKeySharedQkFla;
      blockDim = totalHeads;
    } else if (isFla && numVHeads == 4 * numKHeads && qkGroups <= aivCoreNum / 3) {
      tilingKey = kKeySharedPairFla;
      blockDim = 2 * qkGroups;
    } else if (isFla && numVHeads == 3 * numKHeads && aivCoreNum % batchSize == 0 &&
               (totalHeads == 4 * aivCoreNum || totalHeads == 8 * aivCoreNum)) {
      tilingKey = totalHeads == 4 * aivCoreNum ? kKeyStripeFourFla
                                               : kKeyStripeEightFla;
      blockDim = aivCoreNum;
    } else if (qkGroups <= aivCoreNum) {
      tilingKey = isFla ? kSingleGroupFla[numVHeads / numKHeads - 1]
                        : kKeySmallSingleNonFla;
      blockDim = qkGroups;
    } else if (AllCoresSingleBatchUpfront(static_cast<uint32_t>(batchSize),
                                          static_cast<uint32_t>(numKHeads),
                                          static_cast<uint32_t>(numVHeads),
                                          upfrontCoreNum, 3, 12, 8)) {
      // Primary zero-bubble pure-burst upfront engine (batch-aligned core count).
      tilingKey = isFla ? kKeyUpfrontPureFla : kKeyUpfrontPureNonFla;
      blockDim = upfrontCoreNum;
    } else if (AllCoresSingleBatchUpfront(static_cast<uint32_t>(batchSize),
                                          static_cast<uint32_t>(numKHeads),
                                          static_cast<uint32_t>(numVHeads),
                                          upfrontCoreNum, 4, 16, 16)) {
      // Upfront coalesced engine (batch-aligned core count).
      tilingKey = isFla ? kKeyUpfrontCoalescedFla : kKeyUpfrontCoalescedNonFla;
      blockDim = upfrontCoreNum;
    } else {
      tilingKey = isFla ? kKeyMultiGrpStreamFla : kKeyMultiGrpStreamNonFla;
      blockDim = aivCoreNum;
    }
  } else {
    // Low-precision (FP16 / BF16) ssm_state storage with FP32 UB recurrence:
    //   +104/+114 : 3-buffer (hFp32 64KB + in16 32KB + out16 32KB) zero-bubble upfront engine
    //   +103/+113 : 3-buffer multi-group streaming engine (large batch / TP=1 / B=32)
    //   +2001/+2011 : 3-buffer splitIndices engine (2D [B, 2] with -1 padding)
    if (splitIndices) {
      tilingKey = stateKeyOffset + (isFla ? kKeySplitIdxFla : kKeySplitIdxNonFla);
      blockDim = std::min(std::max(convTasks, totalHeads), aivCoreNum);
    } else if (qkGroups <= aivCoreNum) {
      tilingKey = stateKeyOffset + (isFla ? kKeyUpfrontPureFla : kKeyUpfrontPureNonFla);
      blockDim = qkGroups;
    } else if (AllCoresSingleBatchUpfront(static_cast<uint32_t>(batchSize),
                                          static_cast<uint32_t>(numKHeads),
                                          static_cast<uint32_t>(numVHeads),
                                          upfrontCoreNum, 3, 12, 8)) {
      tilingKey = stateKeyOffset + (isFla ? kKeyUpfrontPureFla : kKeyUpfrontPureNonFla);
      blockDim = upfrontCoreNum;
    } else {
      tilingKey = stateKeyOffset + (isFla ? kKeyMultiGrpStreamFla : kKeyMultiGrpStreamNonFla);
      blockDim = aivCoreNum;
    }
  }

  if (blockDim == 0) {
    return ge::GRAPH_FAILED;
  }
  context->SetTilingKey(tilingKey);
  context->SetBlockDim(blockDim);
  if (splitIndices || tilingKey == kKeySharedQkFla ||
      tilingKey == kKeySharedPairFla || tilingKey == kKeyStripeFourFla ||
      tilingKey == kKeyStripeEightFla) {
    if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
      return ge::GRAPH_FAILED;
    }
  }

  size_t* workspaceSizes = context->GetWorkspaceSizes(1);
  workspaceSizes[0] = platform.GetLibApiWorkSpaceSize();
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MegaGdnDecode).Tiling(MegaGdnDecodeTiling);

}  // namespace optiling
