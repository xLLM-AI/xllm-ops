/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "mega_gdn_inproj_nd_decode_tiling.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

namespace {

constexpr int64_t kHeadDim = 128;
constexpr int64_t kConvStateLen = 3;
constexpr int64_t kMaxNumCacheSlots = 4096;
constexpr int64_t kMaxBatchSize = 32;
constexpr int64_t kMaxHiddenSize = 65472;
constexpr size_t kFlaSsmStateLayoutAttr = 0;

constexpr uint64_t kKeyUpfrontPureFla = 104;
constexpr uint64_t kKeyUpfrontPureNonFla = 114;
constexpr uint64_t kKeyMultiGrpStreamFla = 103;
constexpr uint64_t kKeyMultiGrpStreamNonFla = 113;

inline uint64_t AlignUp512(uint64_t v) {
  return (v + 511ULL) & ~511ULL;
}

inline int64_t AlignUp16(int64_t v) {
  return (v + 15) & ~15;
}

inline uint32_t CeilDivU32(uint32_t value, uint32_t divisor) {
  return divisor == 0 ? 0 : (value + divisor - 1) / divisor;
}

bool IsSupportedShape(int64_t numKHeads, int64_t numVHeads) {
  if (numKHeads < 1 || numKHeads > 16 || (numKHeads & (numKHeads - 1)) != 0 ||
      numVHeads % numKHeads != 0) {
    return false;
  }
  const int64_t vHeadsPerK = numVHeads / numKHeads;
  return vHeadsPerK >= 1 && vHeadsPerK <= 4;
}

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

static ge::graphStatus MegaGdnInprojNdDecodeTiling(gert::TilingContext* context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }

  const auto* hiddenShape = context->GetInputShape(0);
  const auto* wQkvzShape = context->GetInputShape(1);
  const auto* wBaShape = context->GetInputShape(2);
  const auto* convWeightShape = context->GetInputShape(3);
  const auto* convStateShape = context->GetInputShape(4);
  const auto* aLogShape = context->GetInputShape(5);
  const auto* dtBiasShape = context->GetInputShape(6);
  const auto* ssmStateShape = context->GetInputShape(7);
  const auto* readIdxShape = context->GetInputShape(8);
  const auto* writeIdxShape = context->GetInputShape(9);
  const auto* normWeightShape = context->GetInputShape(10);
  const auto* wQkvzDesc = context->GetInputDesc(1);
  const auto* wBaDesc = context->GetInputDesc(2);
  const auto* ssmDesc = context->GetInputDesc(7);
  if (hiddenShape == nullptr || wQkvzShape == nullptr || wBaShape == nullptr ||
      convWeightShape == nullptr || convStateShape == nullptr || aLogShape == nullptr ||
      dtBiasShape == nullptr || ssmStateShape == nullptr || readIdxShape == nullptr ||
      writeIdxShape == nullptr || normWeightShape == nullptr || wQkvzDesc == nullptr ||
      wBaDesc == nullptr || ssmDesc == nullptr) {
    return ge::GRAPH_FAILED;
  }

  if (ge::GetPrimaryFormat(wQkvzDesc->GetStorageFormat()) != ge::FORMAT_ND ||
      ge::GetPrimaryFormat(wBaDesc->GetStorageFormat()) != ge::FORMAT_ND) {
    std::fprintf(stderr, "[MegaGdnInprojNdDecode] inProjQkvzWeight and inProjBaWeight must be ND\n");
    return ge::GRAPH_FAILED;
  }

  const gert::Shape& hidden = hiddenShape->GetStorageShape();
  const gert::Shape& wQkvz = wQkvzShape->GetStorageShape();
  const gert::Shape& wBa = wBaShape->GetStorageShape();
  const gert::Shape& convW = convWeightShape->GetStorageShape();
  const gert::Shape& convS = convStateShape->GetStorageShape();
  const gert::Shape& aLog = aLogShape->GetStorageShape();
  const gert::Shape& dtBias = dtBiasShape->GetStorageShape();
  const gert::Shape& ssmS = ssmStateShape->GetStorageShape();
  const gert::Shape& readI = readIdxShape->GetStorageShape();
  const gert::Shape& writeI = writeIdxShape->GetStorageShape();
  const gert::Shape& normW = normWeightShape->GetStorageShape();

  if (hidden.GetDimNum() != 2 || wQkvz.GetDimNum() != 2 || wBa.GetDimNum() != 2 ||
      convW.GetDimNum() != 2 || convS.GetDimNum() != 3 || aLog.GetDimNum() != 1 ||
      dtBias.GetDimNum() != 1 || ssmS.GetDimNum() != 4 || readI.GetDimNum() != 1 ||
      writeI.GetDimNum() != 1 || normW.GetDimNum() != 1) {
    return ge::GRAPH_FAILED;
  }

  const int64_t B = hidden.GetDim(0);
  const int64_t K = hidden.GetDim(1);
  const int64_t convDim = convW.GetDim(1);
  const int64_t NV = aLog.GetDim(0);
  if (NV < 1 || NV > 64 || convDim <= 0 || convDim > 12288 || (convDim % kHeadDim) != 0) {
    return ge::GRAPH_FAILED;
  }
  const int64_t qkWidth = convDim - NV * kHeadDim;
  if (B < 1 || B > kMaxBatchSize || K < 64 || K > kMaxHiddenSize || (K % 64) != 0 ||
      convW.GetDim(0) != 4 ||
      qkWidth <= 0 || (qkWidth % (2 * kHeadDim)) != 0 ||
      dtBias.GetDim(0) != NV || normW.GetDim(0) != kHeadDim ||
      convS.GetDim(0) < 1 || convS.GetDim(0) > kMaxNumCacheSlots ||
      convS.GetDim(1) != kConvStateLen || convS.GetDim(2) != convDim ||
      ssmS.GetDim(0) != convS.GetDim(0) || ssmS.GetDim(1) != NV ||
      ssmS.GetDim(2) != kHeadDim || ssmS.GetDim(3) != kHeadDim ||
      readI.GetDim(0) != B || writeI.GetDim(0) != B) {
    return ge::GRAPH_FAILED;
  }

  const int64_t NK = qkWidth / (2 * kHeadDim);
  if (!IsSupportedShape(NK, NV)) {
    return ge::GRAPH_FAILED;
  }

  const int64_t valueDim = NV * kHeadDim;
  const int64_t qkvzRows = convDim + valueDim;
  const int64_t baRows = 2 * NV;
  const int64_t nTotal = qkvzRows + baRows;
  if (wQkvz.GetDim(0) != qkvzRows || wQkvz.GetDim(1) != K ||
      wBa.GetDim(0) != baRows || wBa.GetDim(1) != K) {
    std::fprintf(stderr,
                 "[MegaGdnInprojNdDecode] weight shapes qkvz=[%lld,%lld] ba=[%lld,%lld] expected [%lld,%lld] & [%lld,%lld]\n",
                 static_cast<long long>(wQkvz.GetDim(0)), static_cast<long long>(wQkvz.GetDim(1)),
                 static_cast<long long>(wBa.GetDim(0)), static_cast<long long>(wBa.GetDim(1)),
                 static_cast<long long>(qkvzRows), static_cast<long long>(K),
                 static_cast<long long>(baRows), static_cast<long long>(K));
    return ge::GRAPH_FAILED;
  }

  const auto* attrs = context->GetAttrs();
  const bool* flaPtr = (attrs == nullptr) ? nullptr : attrs->GetAttrPointer<bool>(kFlaSsmStateLayoutAttr);
  const bool isFla = (flaPtr == nullptr) ? true : *flaPtr;

  const ge::DataType ssmDtype = ssmDesc->GetDataType();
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

  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  const uint32_t aicCoreNum = platform.GetCoreNumAic();
  const uint32_t aivCoreNum = platform.GetCoreNumAiv();
  if (aicCoreNum == 0 || aivCoreNum == 0 || aivCoreNum != 2 * aicCoreNum) {
    return ge::GRAPH_FAILED;
  }

  const bool isA5 = (platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950);

  uint32_t aivActiveCores = 0;
  uint64_t tilingKey = 0;
  const int64_t baStride = AlignUp16(2 * NV);
  const uint64_t wsQkvBytes = AlignUp512(static_cast<uint64_t>(B) * static_cast<uint64_t>(convDim) * 2ULL);
  const uint64_t wsZBytes   = AlignUp512(static_cast<uint64_t>(B) * static_cast<uint64_t>(valueDim) * 2ULL);
  const uint64_t wsBaBytes  = AlignUp512(static_cast<uint64_t>(B) * static_cast<uint64_t>(baStride) * 2ULL);
  const uint64_t wsZOff     = wsQkvBytes;
  const uint64_t wsBaOff    = wsQkvBytes + wsZBytes;
  uint64_t userWsBytes = wsBaOff + wsBaBytes;

  if (isA5) {
    if (aivCoreNum < 8U) {
      return ge::GRAPH_FAILED;
    }
    aivActiveCores = aivCoreNum;
    tilingKey = 50000ULL + stateKeyOffset + (isFla ? 1ULL : 2ULL);
    userWsBytes += wsQkvBytes;  // wsConvOut [B, convDim] bf16 right after wsBa
  } else {
    const uint32_t upfrontCoreNum = ResolveUpfrontCoreNum(
        static_cast<uint32_t>(B), static_cast<uint32_t>(NK), aivCoreNum);
    const bool canUpfrontPure = AllCoresSingleBatchUpfront(
        static_cast<uint32_t>(B), static_cast<uint32_t>(NK), static_cast<uint32_t>(NV),
        upfrontCoreNum, 3, 12, 8);

    aivActiveCores = canUpfrontPure ? upfrontCoreNum : aivCoreNum;
    if (!canUpfrontPure) {
      const uint64_t totalGrps = static_cast<uint64_t>(B) * static_cast<uint64_t>(NK);
      const uint64_t maxGrpsPerCore = (totalGrps + aivActiveCores - 1ULL) / aivActiveCores;
      const uint64_t maxHeadsPerCore = maxGrpsPerCore * static_cast<uint64_t>(NV / NK);
      if (maxHeadsPerCore > 64ULL) {
        return ge::GRAPH_FAILED;
      }
    }
    const uint64_t mBucketOffset = (B <= 16) ? 0ULL : 1000ULL;
    const uint64_t baseKey = canUpfrontPure
        ? (isFla ? kKeyUpfrontPureFla : kKeyUpfrontPureNonFla)
        : (isFla ? kKeyMultiGrpStreamFla : kKeyMultiGrpStreamNonFla);
    tilingKey = stateKeyOffset + mBucketOffset + baseKey;
  }

  MegaGdnInprojNdDecodeTilingData tiling;
  tiling.set_batch_size(B);
  tiling.set_hidden_size(K);
  tiling.set_num_k_heads(NK);
  tiling.set_num_v_heads(NV);
  tiling.set_n_total(nTotal);
  tiling.set_aic_core_num(aicCoreNum);
  tiling.set_aiv_active_cores(aivActiveCores);
  tiling.set_ws_z_offset(static_cast<int64_t>(wsZOff));
  tiling.set_ws_ba_offset(static_cast<int64_t>(wsBaOff));
  tiling.set_ba_stride(baStride);
  tiling.set_num_cache_slots(convS.GetDim(0));
  auto* rawTiling = context->GetRawTilingData();
  if (rawTiling == nullptr || rawTiling->GetData() == nullptr ||
      rawTiling->GetCapacity() < tiling.GetDataSize()) {
    return ge::GRAPH_FAILED;
  }
  tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
  rawTiling->SetDataSize(tiling.GetDataSize());

  size_t* workspaceSizes = context->GetWorkspaceSizes(1);
  if (workspaceSizes == nullptr) {
    return ge::GRAPH_FAILED;
  }
  workspaceSizes[0] = static_cast<size_t>(userWsBytes) +
                      static_cast<size_t>(platform.GetLibApiWorkSpaceSize());

  context->SetBlockDim(aicCoreNum);
  context->SetTilingKey(tilingKey);
  if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MegaGdnInprojNdDecode).Tiling(MegaGdnInprojNdDecodeTiling);

}  // namespace optiling
