/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#include "fused_gated_inject_group_rms_norm_tiling.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

namespace {

constexpr uint64_t kGateChunkSize = 512;
constexpr uint64_t kUbSafetyMarginBytes = 8 * 1024;
constexpr uint64_t kDefaultUbSizeBytes = 192 * 1024;
constexpr uint32_t kDefaultCoreNum = 48;

inline int64_t AlignUp(int64_t v, int64_t align) {
  return ((v + align - 1) / align) * align;
}

}  // namespace

static ge::graphStatus TilingFusedGatedInjectGroupRmsNorm(
    gert::TilingContext* context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }

  const auto* residualTensor = context->GetInputTensor(0);
  const auto* outputTensor = context->GetInputTensor(1);
  const auto* gateTensor = context->GetInputTensor(2);
  const auto* weightTensor = context->GetInputTensor(3);
  if (residualTensor == nullptr || outputTensor == nullptr ||
      gateTensor == nullptr || weightTensor == nullptr) {
    return ge::GRAPH_FAILED;
  }

  const gert::Shape& residualShape = residualTensor->GetOriginShape();
  const gert::Shape& outputShape = outputTensor->GetOriginShape();
  const gert::Shape& gateShape = gateTensor->GetOriginShape();
  const gert::Shape& weightShape = weightTensor->GetOriginShape();

  const size_t rank = residualShape.GetDimNum();
  if (rank < 2 || outputShape.GetDimNum() != rank ||
      gateShape.GetDimNum() != rank || weightShape.GetDimNum() != 1) {
    return ge::GRAPH_FAILED;
  }

  int64_t numTokens = 1;
  for (size_t i = 0; i + 1 < rank; ++i) {
    const int64_t d = residualShape.GetDim(i);
    if (d < 0 || d != outputShape.GetDim(i) || d != gateShape.GetDim(i)) {
      return ge::GRAPH_FAILED;
    }
    numTokens *= d;
  }

  const int64_t width = residualShape.GetDim(rank - 1);
  const int64_t groupSize = outputShape.GetDim(rank - 1);
  const int64_t numStreams = gateShape.GetDim(rank - 1);
  if (groupSize <= 0 || numStreams <= 0 || width != numStreams * groupSize ||
      weightShape.GetDim(0) != width) {
    return ge::GRAPH_FAILED;
  }

  const ge::DataType dtype = residualTensor->GetDataType();
  int64_t elemBytes = 0;
  if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
    elemBytes = 2;
  } else if (dtype == ge::DT_FLOAT) {
    elemBytes = 4;
  } else {
    return ge::GRAPH_FAILED;
  }
  if (outputTensor->GetDataType() != dtype ||
      gateTensor->GetDataType() != dtype ||
      weightTensor->GetDataType() != dtype) {
    return ge::GRAPH_FAILED;
  }

  float epsilon = 1e-6f;
  bool addGammaOffset = true;
  const gert::RuntimeAttrs* attrs = context->GetAttrs();
  if (attrs != nullptr) {
    if (const float* epsPtr = attrs->GetAttrPointer<float>(0);
        epsPtr != nullptr) {
      epsilon = *epsPtr;
    }
    if (const bool* offsetPtr = attrs->GetAttrPointer<bool>(1);
        offsetPtr != nullptr) {
      addGammaOffset = *offsetPtr;
    }
  }
  if (!(epsilon > 0.0f) || !std::isfinite(epsilon)) {
    return ge::GRAPH_FAILED;
  }

  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  uint32_t coreNum = platform.GetCoreNumAiv();
  if (coreNum == 0) {
    coreNum = kDefaultCoreNum;
  }
  uint64_t ubSize = 0;
  platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
  if (ubSize < 64 * 1024) {
    ubSize = kDefaultUbSizeBytes;
  }
  const uint64_t fixedUbBytes =
      kGateChunkSize * static_cast<uint64_t>(elemBytes) +
      kGateChunkSize * 4ULL + 2560ULL + kUbSafetyMarginBytes;
  const uint64_t availUb =
      (ubSize > fixedUbBytes) ? (ubSize - fixedUbBytes) : (16 * 1024ULL);

  const int64_t totalGroups = numTokens * numStreams;
  const int64_t alignedGroupSize = AlignUp(groupSize, 16);
  const uint32_t alignedRow =
      ((groupSize * elemBytes) % 32 == 0) ? 1U : 0U;

  FusedGatedInjectGroupRmsNormTilingData tiling;
  tiling.set_numTokens(numTokens);
  tiling.set_numStreams(numStreams);
  tiling.set_groupSize(groupSize);
  tiling.set_alignedGroupSize(alignedGroupSize);
  tiling.set_totalGroups(totalGroups);
  tiling.set_addGammaOffset(addGammaOffset ? 1U : 0U);
  tiling.set_alignedRow(alignedRow);
  tiling.set_epsilon(epsilon);
  tiling.set_invGroupSize(1.0f / static_cast<float>(groupSize));

  if (totalGroups == 0) {
    tiling.set_usedCores(1);
    tiling.set_baseGroupsPerCore(0);
    tiling.set_extraGroups(0);
    tiling.set_ubCols(alignedGroupSize);
    tiling.set_weightMode(WEIGHT_MODE_STREAM);
    context->SetBlockDim(1);
    context->SetTilingKey(TILING_KEY_SINGLE_PASS_SB);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t* workspaces = context->GetWorkspaceSizes(1);
    if (workspaces != nullptr) {
      workspaces[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
  }

  const uint32_t usedCores = static_cast<uint32_t>(
      std::min<int64_t>(static_cast<int64_t>(coreNum), totalGroups));
  const int64_t baseGroupsPerCore = totalGroups / usedCores;
  const int64_t extraGroups = totalGroups % usedCores;
  const int64_t maxGroupsPerCore =
      baseGroupsPerCore + (extraGroups > 0 ? 1 : 0);

  // Determine UB requirements for SinglePass (including outInQue_(1) for async output prefetch):
  // Working buffers:
  //   outFp32, rFp32, sqFp32 = 3 * alignedGroupSize * 4B
  //   resInQue(bufDepth), resOutQue(bufDepth), normOutQue(bufDepth), outInQue(1)
  //     = (3 * bufDepth + 1) * alignedGroupSize * elemBytes
  // Weight buffer:
  //   WEIGHT_MODE_PINNED_FP32: numStreams * alignedGroupSize * 4B
  //   WEIGHT_MODE_PINNED_RAW:  numStreams * alignedGroupSize * elemBytes
  //   WEIGHT_MODE_STREAM:      1 * alignedGroupSize * elemBytes
  const uint64_t fp32RowBytes = static_cast<uint64_t>(alignedGroupSize) * 4ULL;
  const uint64_t tRowBytes =
      static_cast<uint64_t>(alignedGroupSize) * static_cast<uint64_t>(elemBytes);
  const uint64_t baseDbBytes = 3ULL * fp32RowBytes + 7ULL * tRowBytes;
  const uint64_t baseSbBytes = 3ULL * fp32RowBytes + 4ULL * tRowBytes;
  const uint64_t pinFp32Bytes =
      static_cast<uint64_t>(numStreams) * fp32RowBytes;
  const uint64_t pinRawBytes = static_cast<uint64_t>(numStreams) * tRowBytes;
  const uint64_t streamWeightBytes = tRowBytes;

  // Pinning all S streams pays off only when a core reuses streams across >1 token.
  const bool wantPin = (maxGroupsPerCore > numStreams);

  uint64_t tilingKey = TILING_KEY_SPLIT_D;
  uint32_t weightMode = WEIGHT_MODE_STREAM;
  int64_t ubCols = alignedGroupSize;

  if (wantPin && baseDbBytes + pinFp32Bytes <= availUb) {
    tilingKey = TILING_KEY_SINGLE_PASS_DB;
    weightMode = WEIGHT_MODE_PINNED_FP32;
  } else if (wantPin && baseDbBytes + pinRawBytes <= availUb) {
    tilingKey = TILING_KEY_SINGLE_PASS_DB;
    weightMode = WEIGHT_MODE_PINNED_RAW;
  } else if (!wantPin && baseDbBytes + streamWeightBytes <= availUb) {
    tilingKey = TILING_KEY_SINGLE_PASS_DB;
    weightMode = WEIGHT_MODE_STREAM;
  } else if (wantPin && baseSbBytes + pinFp32Bytes <= availUb) {
    tilingKey = TILING_KEY_SINGLE_PASS_SB;
    weightMode = WEIGHT_MODE_PINNED_FP32;
  } else if (wantPin && baseSbBytes + pinRawBytes <= availUb) {
    tilingKey = TILING_KEY_SINGLE_PASS_SB;
    weightMode = WEIGHT_MODE_PINNED_RAW;
  } else if (baseDbBytes + streamWeightBytes <= availUb) {
    tilingKey = TILING_KEY_SINGLE_PASS_DB;
    weightMode = WEIGHT_MODE_STREAM;
  } else if (baseSbBytes + streamWeightBytes <= availUb) {
    tilingKey = TILING_KEY_SINGLE_PASS_SB;
    weightMode = WEIGHT_MODE_STREAM;
  } else {
    // Split-D two-pass streaming mode for arbitrarily large groupSize.
    // UB layout: 3 * ubCols * 4B (outFp32, rFp32, sqFp32)
    //          + 4 * ubCols * elemBytes (resIn, outIn/weightIn, resOut/normOut, aux)
    tilingKey = TILING_KEY_SPLIT_D;
    weightMode = WEIGHT_MODE_STREAM;
    const uint64_t bytesPerElem = 12ULL + 4ULL * static_cast<uint64_t>(elemBytes);
    int64_t maxCols = static_cast<int64_t>(availUb / bytesPerElem);
    maxCols = (maxCols / 64) * 64;
    if (maxCols < 64) {
      maxCols = 64;
    }
    ubCols = std::min<int64_t>(maxCols, 4096);
  }

  tiling.set_usedCores(usedCores);
  tiling.set_baseGroupsPerCore(baseGroupsPerCore);
  tiling.set_extraGroups(extraGroups);
  tiling.set_ubCols(ubCols);
  tiling.set_weightMode(weightMode);

  context->SetBlockDim(usedCores);
  context->SetTilingKey(tilingKey);
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                      context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

  size_t* workspaces = context->GetWorkspaceSizes(1);
  if (workspaces != nullptr) {
    workspaces[0] = 0;
  }
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedGatedInjectGroupRmsNorm)
    .Tiling(TilingFusedGatedInjectGroupRmsNorm);

}  // namespace optiling
