/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "mega_gdn_inproj_nd_mtp_decode_tiling.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

constexpr int64_t kHeadDim = 128;
constexpr int64_t kMinSequenceLength = 2;
constexpr int64_t kMaxSequenceLength = 17;
constexpr int64_t kMaxBatchSize = 32;
constexpr int64_t kMaxHiddenSize = 65472;  // uint16_t ND2NZ srcDValue < 65536 and K % 64 == 0
constexpr int64_t kMaxNumCacheSlots = 4096;
constexpr int64_t kMaxInt32CacheSlots = 2147483647LL;
constexpr size_t kFlaSsmStateLayoutAttr = 0;

constexpr uint64_t kKeyFusedS4Fla     = 104;
constexpr uint64_t kKeyFusedS4NonFla  = 114;
constexpr uint64_t kKeyFusedDynFla    = 100;
constexpr uint64_t kKeyFusedDynNonFla = 110;
constexpr uint64_t kKeyBalS4Fla       = 204;
constexpr uint64_t kKeyBalS4NonFla    = 214;
constexpr uint64_t kKeyBalDynFla      = 200;
constexpr uint64_t kKeyBalDynNonFla   = 210;

inline uint64_t AlignUp512(uint64_t v) {
  return (v + 511ULL) & ~511ULL;
}

inline int64_t AlignUp16(int64_t v) {
  return (v + 15) & ~15;
}

bool IsSupportedHeadGeometry(int64_t numKHeads, int64_t numVHeads) {
  if (numKHeads < 1 || numKHeads > 16 || (numKHeads & (numKHeads - 1)) != 0 ||
      numVHeads % numKHeads != 0) {
    return false;
  }
  const int64_t ratio = numVHeads / numKHeads;
  return ratio >= 1 && ratio <= 4;
}

}  // namespace

static ge::graphStatus MegaGdnInprojNdMtpDecodeTiling(gert::TilingContext* context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  for (size_t i = 0; i < 12; ++i) {
    if (context->GetInputShape(i) == nullptr || context->GetInputDesc(i) == nullptr) {
      return ge::GRAPH_FAILED;
    }
  }

  const auto* wQkvzDesc = context->GetInputDesc(1);
  const auto* wBaDesc = context->GetInputDesc(2);
  if (ge::GetPrimaryFormat(wQkvzDesc->GetStorageFormat()) != ge::FORMAT_ND ||
      ge::GetPrimaryFormat(wBaDesc->GetStorageFormat()) != ge::FORMAT_ND) {
    std::fprintf(stderr, "[MegaGdnInprojNdMtpDecode] inProjQkvzWeight and inProjBaWeight must be ND\n");
    return ge::GRAPH_FAILED;
  }

  const gert::Shape& hidden = context->GetInputShape(0)->GetStorageShape();
  const gert::Shape& wQkvz = context->GetInputShape(1)->GetStorageShape();
  const gert::Shape& wBa = context->GetInputShape(2)->GetStorageShape();
  const gert::Shape& convW = context->GetInputShape(3)->GetStorageShape();
  const gert::Shape& convS = context->GetInputShape(4)->GetStorageShape();
  const gert::Shape& aLog = context->GetInputShape(5)->GetStorageShape();
  const gert::Shape& dtBias = context->GetInputShape(6)->GetStorageShape();
  const gert::Shape& ssmS = context->GetInputShape(7)->GetStorageShape();
  const gert::Shape& readI = context->GetInputShape(8)->GetStorageShape();
  const gert::Shape& writeI = context->GetInputShape(9)->GetStorageShape();
  const gert::Shape& acc = context->GetInputShape(10)->GetStorageShape();
  const gert::Shape& normW = context->GetInputShape(11)->GetStorageShape();

  if (hidden.GetDimNum() != 3 || wQkvz.GetDimNum() != 2 || wBa.GetDimNum() != 2 ||
      convW.GetDimNum() != 2 || convS.GetDimNum() != 3 || aLog.GetDimNum() != 1 ||
      dtBias.GetDimNum() != 1 || ssmS.GetDimNum() != 4 || acc.GetDimNum() != 1 ||
      normW.GetDimNum() != 1) {
    return ge::GRAPH_FAILED;
  }

  const int64_t B = hidden.GetDim(0);
  const int64_t S = hidden.GetDim(1);
  const int64_t K = hidden.GetDim(2);
  const int64_t convDim = convW.GetDim(1);
  const int64_t NV = aLog.GetDim(0);
  if (NV < 1 || NV > 64 || convDim <= 0 || convDim > 12288 || (convDim % kHeadDim) != 0) {
    return ge::GRAPH_FAILED;
  }
  const int64_t qkWidth = convDim - NV * kHeadDim;
  const int64_t siw = (readI.GetDimNum() == 2) ? 2 : 1;
  const bool splitIdx = (siw == 2);

  const bool idxOk = splitIdx
      ? (readI.GetDimNum() == 2 && readI.GetDim(0) == B && readI.GetDim(1) == 2 &&
         writeI.GetDimNum() == 2 && writeI.GetDim(0) == B && writeI.GetDim(1) == 2)
      : (readI.GetDimNum() == 1 && readI.GetDim(0) == B &&
         writeI.GetDimNum() == 1 && writeI.GetDim(0) == B);

  if (B < 1 || B > kMaxBatchSize || S < kMinSequenceLength || S > kMaxSequenceLength ||
      K < 64 || K > kMaxHiddenSize || (K % 64) != 0 || convW.GetDim(0) != 4 ||
      qkWidth <= 0 || (qkWidth % (2 * kHeadDim)) != 0 ||
      convS.GetDim(0) < 1 || convS.GetDim(0) > kMaxInt32CacheSlots ||
      (!splitIdx && convS.GetDim(0) > kMaxNumCacheSlots) ||
      convS.GetDim(1) != S + 2 || convS.GetDim(2) != convDim ||
      dtBias.GetDim(0) != NV || normW.GetDim(0) != kHeadDim ||
      ssmS.GetDim(0) < 1 || ssmS.GetDim(0) > kMaxInt32CacheSlots ||
      (!splitIdx && ssmS.GetDim(0) != convS.GetDim(0) * S) ||
      ssmS.GetDim(1) != NV || ssmS.GetDim(2) != kHeadDim || ssmS.GetDim(3) != kHeadDim ||
      !idxOk || acc.GetDim(0) != B) {
    return ge::GRAPH_FAILED;
  }

  const int64_t NK = qkWidth / (2 * kHeadDim);
  if (!IsSupportedHeadGeometry(NK, NV)) {
    return ge::GRAPH_FAILED;
  }

  const int64_t valueDim = NV * kHeadDim;
  const int64_t qkvzRows = convDim + valueDim;
  const int64_t baRows = 2 * NV;
  if (wQkvz.GetDim(0) != qkvzRows || wQkvz.GetDim(1) != K ||
      wBa.GetDim(0) != baRows || wBa.GetDim(1) != K) {
    std::fprintf(stderr,
                 "[MegaGdnInprojNdMtpDecode] weight shapes qkvz=[%lld,%lld] ba=[%lld,%lld] expected [%lld,%lld] & [%lld,%lld]\n",
                 static_cast<long long>(wQkvz.GetDim(0)), static_cast<long long>(wQkvz.GetDim(1)),
                 static_cast<long long>(wBa.GetDim(0)), static_cast<long long>(wBa.GetDim(1)),
                 static_cast<long long>(qkvzRows), static_cast<long long>(K),
                 static_cast<long long>(baRows), static_cast<long long>(K));
    return ge::GRAPH_FAILED;
  }

  const auto* attrs = context->GetAttrs();
  const bool* flaPtr = (attrs == nullptr) ? nullptr : attrs->GetAttrPointer<bool>(kFlaSsmStateLayoutAttr);
  const bool isFla = (flaPtr == nullptr) ? true : *flaPtr;

  const ge::DataType ssmDtype = context->GetInputDesc(7)->GetDataType();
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
  const int64_t M = B * S;
  const int64_t baStride = AlignUp16(2 * NV);
  const uint64_t wsQkvBytes = AlignUp512(static_cast<uint64_t>(M) * static_cast<uint64_t>(convDim) * 2ULL);
  const uint64_t wsZBytes   = AlignUp512(static_cast<uint64_t>(M) * static_cast<uint64_t>(valueDim) * 2ULL);
  const uint64_t wsBaBytes  = AlignUp512(static_cast<uint64_t>(M) * static_cast<uint64_t>(baStride) * 2ULL);
  const uint64_t wsZOff     = wsQkvBytes;
  const uint64_t wsBaOff    = wsZOff + wsZBytes;
  const uint64_t wsConvOutOff = wsBaOff + wsBaBytes;

  uint32_t aivActiveCores = 0;
  uint64_t tilingKey = 0;
  uint64_t userWsBytes = 0;

  if (isA5) {
    if (aivCoreNum < 8U) {
      return ge::GRAPH_FAILED;
    }
    aivActiveCores = aivCoreNum;
    tilingKey = 50000ULL + stateKeyOffset + (isFla ? 1ULL : 2ULL);
    userWsBytes = wsConvOutOff + wsQkvBytes;  // wsConvOut [M, convDim] bf16
  } else {
    const uint32_t qkGroups = static_cast<uint32_t>(B * NK);
    const uint32_t totalHeads = static_cast<uint32_t>(B * NV);
    const uint32_t ratio = static_cast<uint32_t>(NV / NK);

    const uint32_t grpCap = std::min(qkGroups, aivCoreNum);
    const uint32_t maxGrps = (qkGroups + grpCap - 1) / grpCap;
    const uint32_t grpBlocks = (qkGroups % maxGrps == 0) ? (qkGroups / maxGrps) : grpCap;
    const uint32_t maxHeadsGrp = maxGrps * ratio;

    const uint32_t balBlocks = std::min(totalHeads, aivCoreNum);
    const uint32_t maxHeadsBal = (totalHeads + balBlocks - 1) / balBlocks;

    const bool fp32EvenGrpPrefersNosync =
        (stateKeyOffset == 0) && (grpBlocks < grpCap) && (grpBlocks >= 32) &&
        (maxHeadsBal + 1 == maxHeadsGrp) && (maxHeadsGrp >= 4) && (maxHeadsGrp <= 6);
    const bool useHeadBalanced =
        splitIdx || ((maxHeadsBal < maxHeadsGrp) && !fp32EvenGrpPrefersNosync);
    const bool isS4 = (S == 4);

    uint64_t baseKey = 0;
    if (useHeadBalanced) {
      baseKey = (isS4 && !splitIdx) ? (isFla ? kKeyBalS4Fla : kKeyBalS4NonFla)
                                    : (isFla ? kKeyBalDynFla : kKeyBalDynNonFla);
      aivActiveCores = balBlocks;
    } else {
      baseKey = isS4 ? (isFla ? kKeyFusedS4Fla : kKeyFusedS4NonFla)
                     : (isFla ? kKeyFusedDynFla : kKeyFusedDynNonFla);
      aivActiveCores = grpBlocks;
    }

    tilingKey = stateKeyOffset + baseKey;

    const uint64_t wsConvOutBytes = useHeadBalanced ? wsQkvBytes : 512ULL;
    const uint64_t wsRoBytes      = useHeadBalanced ? wsZBytes : 0ULL;
    const bool needCubeWs =
        isS4 && isFla && !splitIdx && (B >= 16) && (B <= 32) && (NK == 8) && (NV == 16) &&
        (aicCoreNum == 24U) && (aivActiveCores == 48U) && (stateKeyOffset == 20000);
    const uint64_t wsConvVBytes  = needCubeWs
        ? AlignUp512(static_cast<uint64_t>(B) * 4ULL * static_cast<uint64_t>(valueDim) * 2ULL) : 0ULL;
    const uint64_t wsNormQkBytes = needCubeWs
        ? AlignUp512(static_cast<uint64_t>(B) * static_cast<uint64_t>(NK) * 16ULL * 128ULL * 2ULL) : 0ULL;
    const uint64_t wsProjBytes   = needCubeWs
        ? AlignUp512(static_cast<uint64_t>(B) * static_cast<uint64_t>(NV) * 16ULL * 128ULL * 4ULL) : 0ULL;
    const uint64_t wsCubeBytes   = wsConvVBytes + wsNormQkBytes + wsProjBytes;
    const uint64_t wsTailBytes   = std::max(wsConvOutBytes + wsRoBytes, wsCubeBytes);
    userWsBytes   = wsConvOutOff + wsTailBytes;
  }

  MegaGdnInprojNdMtpDecodeTilingData tiling;
  tiling.set_batch_size(B);
  tiling.set_sequence_length(S);
  tiling.set_hidden_size(K);
  tiling.set_num_k_heads(NK);
  tiling.set_num_v_heads(NV);
  tiling.set_state_index_width(siw);
  tiling.set_aic_core_num(aicCoreNum);
  tiling.set_aiv_active_cores(aivActiveCores);
  tiling.set_ws_z_offset(static_cast<int64_t>(wsZOff));
  tiling.set_ws_ba_offset(static_cast<int64_t>(wsBaOff));
  tiling.set_ws_conv_out_offset(static_cast<int64_t>(wsConvOutOff));
  tiling.set_ba_stride(baStride);
  tiling.set_conv_cache_slots(convS.GetDim(0));
  tiling.set_ssm_cache_slots(ssmS.GetDim(0));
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

  if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  context->SetBlockDim(aicCoreNum);
  context->SetTilingKey(tilingKey);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MegaGdnInprojNdMtpDecode).Tiling(MegaGdnInprojNdMtpDecodeTiling);

}  // namespace optiling
