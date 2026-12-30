/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#include "fused_gdn_conv_qkv_gate_tiling.h"

#include <algorithm>
#include <cstdint>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

namespace {

constexpr uint32_t kDefaultCoreNum = 48;
constexpr uint64_t kDefaultUbSizeBytes = 192 * 1024;
constexpr int64_t kMaxGateChunkElems = 1024;
constexpr int64_t kUbSafetyMarginBytes = 8 * 1024;

inline int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }
inline int64_t AlignUp(int64_t a, int64_t align) {
  return ((a + align - 1) / align) * align;
}

}  // namespace

static ge::graphStatus TilingFusedGdnConvQkvGate(gert::TilingContext* context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto* qkvT = context->GetInputTensor(0);
  const auto* wT = context->GetInputTensor(1);
  const auto* cacheT = context->GetInputTensor(2);
  const auto* cuT = context->GetInputTensor(3);
  const auto* readIdxT = context->GetInputTensor(4);
  const auto* writeIdxT = context->GetInputTensor(5);
  const auto* initStateT = context->GetInputTensor(6);
  const auto* aT = context->GetInputTensor(7);
  const auto* bT = context->GetInputTensor(8);
  const auto* aLogT = context->GetInputTensor(9);
  const auto* dtBiasT = context->GetInputTensor(10);
  if (qkvT == nullptr || wT == nullptr || cacheT == nullptr || cuT == nullptr ||
      readIdxT == nullptr || writeIdxT == nullptr || initStateT == nullptr ||
      aT == nullptr || bT == nullptr || aLogT == nullptr ||
      dtBiasT == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const gert::RuntimeAttrs* attrs = context->GetAttrs();
  if (attrs == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const int64_t* keyDimP = attrs->GetAttrPointer<int64_t>(0);
  const int64_t* valDimP = attrs->GetAttrPointer<int64_t>(1);
  if (keyDimP == nullptr || valDimP == nullptr || *keyDimP <= 0 ||
      *valDimP <= 0) {
    return ge::GRAPH_FAILED;
  }
  const int64_t keyDim = *keyDimP;
  const int64_t valueDim = *valDimP;
  bool computeGate = true;
  if (const bool* p = attrs->GetAttrPointer<bool>(2); p != nullptr) {
    computeGate = *p;
  }
  int64_t cacheColOffset = 0;
  if (const int64_t* p = attrs->GetAttrPointer<int64_t>(3); p != nullptr) {
    cacheColOffset = *p;
  }

  const gert::Shape& qkvS = qkvT->GetOriginShape();
  const gert::Shape& wS = wT->GetOriginShape();
  const gert::Shape& cacheS = cacheT->GetOriginShape();
  const gert::Shape& cuS = cuT->GetOriginShape();
  const gert::Shape& readS = readIdxT->GetOriginShape();
  const gert::Shape& writeS = writeIdxT->GetOriginShape();
  const gert::Shape& initS = initStateT->GetOriginShape();
  const gert::Shape& aS = aT->GetOriginShape();
  const gert::Shape& bS = bT->GetOriginShape();
  const gert::Shape& aLogS = aLogT->GetOriginShape();
  const gert::Shape& dtBiasS = dtBiasT->GetOriginShape();

  if (qkvS.GetDimNum() != 2 || wS.GetDimNum() != 2 || cacheS.GetDimNum() != 3 ||
      cuS.GetDimNum() != 1 || readS.GetDimNum() != 1 ||
      writeS.GetDimNum() != 1 || initS.GetDimNum() != 1 ||
      aS.GetDimNum() != 2 || bS.GetDimNum() != 2 || aLogS.GetDimNum() != 1 ||
      dtBiasS.GetDimNum() != 1) {
    return ge::GRAPH_FAILED;
  }

  const int64_t numTokens = qkvS.GetDim(0);
  const int64_t convDim = qkvS.GetDim(1);
  const int64_t kernelSize = wS.GetDim(0);
  const int64_t numCacheSlots = cacheS.GetDim(0);
  const int64_t cacheHist = cacheS.GetDim(1);
  const int64_t cacheStride = cacheS.GetDim(2);
  const int64_t numSeqs = cuS.GetDim(0) - 1;
  const int64_t numValueHeads = aS.GetDim(1);

  const bool badCacheHist = (numTokens > 0 || numSeqs > 0)
                                ? (cacheHist < kernelSize - 1)
                                : (cacheHist < 0);
  if (numTokens < 0 || numSeqs < 0 || numCacheSlots < 0 ||
      2 * keyDim + valueDim != convDim ||
      wS.GetDim(1) != convDim || cacheColOffset < 0 ||
      cacheColOffset + convDim > cacheStride || kernelSize <= 0 ||
      kernelSize > 8 || badCacheHist ||
      readS.GetDim(0) != numSeqs || writeS.GetDim(0) != numSeqs ||
      initS.GetDim(0) != numSeqs || aS.GetDim(0) != numTokens ||
      bS.GetDim(0) != numTokens || bS.GetDim(1) != numValueHeads ||
      aLogS.GetDim(0) != numValueHeads || dtBiasS.GetDim(0) != numValueHeads ||
      numValueHeads < 0 || numValueHeads > kMaxGateChunkElems) {
    return ge::GRAPH_FAILED;
  }

  const ge::DataType dt = qkvT->GetDataType();
  if (dt != ge::DT_FLOAT16 && dt != ge::DT_BF16 && dt != ge::DT_FLOAT) {
    return ge::GRAPH_FAILED;
  }
  if (wT->GetDataType() != dt || cacheT->GetDataType() != dt ||
      cuT->GetDataType() != ge::DT_INT32 ||
      readIdxT->GetDataType() != ge::DT_INT32 ||
      writeIdxT->GetDataType() != ge::DT_INT32 ||
      initStateT->GetDataType() != ge::DT_BOOL ||
      aT->GetDataType() != dt || bT->GetDataType() != dt ||
      aLogT->GetDataType() != ge::DT_FLOAT ||
      dtBiasT->GetDataType() != ge::DT_FLOAT) {
    return ge::GRAPH_FAILED;
  }
  const int64_t elemBytes = (dt == ge::DT_FLOAT) ? 4 : 2;

  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  uint32_t coreNum = platform.GetCoreNumAiv();
  if (coreNum == 0) {
    coreNum = kDefaultCoreNum;
  }
  const int64_t cores = static_cast<int64_t>(coreNum);

  uint64_t ubSize = 0;
  platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
  if (ubSize < 64 * 1024) {
    ubSize = kDefaultUbSizeBytes;
  }

  int64_t ringCap = 1;
  while (ringCap < kernelSize) {
    ringCap <<= 1;
  }

  // Exact fixed UB overhead for scalar metadata + gate/beta buffers:
  //   metadata (128B) + negExpALog/dtBias (2*alignedHv*4B)
  //   + gateA/B/Tmp (3*1024*4B) + gateInT/OutT (2*1024*elemBytes)
  const int64_t alignedHv = AlignUp(std::max<int64_t>(numValueHeads, 1), 16);
  const int64_t fixedUbBytes =
      128 + 2 * alignedHv * 4 + 3 * kMaxGateChunkElems * 4 +
      2 * kMaxGateChunkElems * elemBytes + kUbSafetyMarginBytes;
  const int64_t availColUb =
      std::max<int64_t>(16 * 1024, static_cast<int64_t>(ubSize) - fixedUbBytes);

  // UB budget per col element:
  //   inQue(2*elem) + outQue(2*elem) + acc/tap/tmp(12B) + wTaps(K*4B) +
  //   ring(ringCap*elem) + zeroBuf(elem)
  const int64_t bytesPerCol =
      (5 + ringCap) * elemBytes + 12 + kernelSize * 4;
  int64_t maxColTile = (availColUb / bytesPerCol / 64) * 64;
  maxColTile = std::max<int64_t>(64, std::min<int64_t>(maxColTile, 2048));

  auto countColTiles = [&](int64_t ct) {
    return 2 * CeilDiv(keyDim, ct) + CeilDiv(valueDim, ct);
  };

  const int64_t avgSeqLen = (numSeqs > 0) ? (numTokens / numSeqs) : 0;
  int64_t colTile = std::min<int64_t>(
      std::min<int64_t>(maxColTile, 1024),
      std::max<int64_t>(keyDim, valueDim));
  int64_t totalColTiles = countColTiles(colTile);
  int64_t rowSplits = 1;

  if (numSeqs > 0) {
    if (avgSeqLen <= 8) {
      // Decode / MTP: pick the smallest 32-aligned colTile in [64, maxDecodeCol]
      // that keeps totalTasks = numSeqs * totalColTiles <= cores (exact 1 wave!).
      // If even maxDecodeCol exceeds cores, keep maxDecodeCol to minimize waves.
      const int64_t maxDecodeCol = std::min<int64_t>(
          maxColTile, AlignUp(std::max<int64_t>(keyDim, valueDim), 64));
      int64_t bestCol = maxDecodeCol;
      if (numSeqs * countColTiles(maxDecodeCol) <= cores) {
        for (int64_t ct = maxDecodeCol; ct >= 64; ct -= 32) {
          if (numSeqs * countColTiles(ct) <= cores) {
            bestCol = ct;
          } else {
            break;
          }
        }
      }
      colTile = bestCol;
      totalColTiles = countColTiles(colTile);
    } else {
      // Prefill / Varlen: preserve balanced colTile (<= 1024, 2 KB HBM bursts)
      // and split along sequence length to saturate all 48 cores in 1 wave.
      // Cache writeback is owned by split 0 (with safeChunk >= histLen), so
      // zero cross-core SyncAll and strictly 0 B workspace are required!
      const int64_t baseTasks = numSeqs * totalColTiles;
      if (baseTasks < cores) {
        const int64_t fitSplits = cores / baseTasks;
        if (fitSplits >= 2 && avgSeqLen >= 16 * fitSplits) {
          rowSplits = fitSplits;
        } else if (colTile > 512 &&
                   numSeqs * countColTiles(colTile / 2) <= cores) {
          colTile = colTile / 2;
          totalColTiles = countColTiles(colTile);
          const int64_t fit2 = cores / (numSeqs * totalColTiles);
          if (fit2 >= 2 && avgSeqLen >= 16 * fit2) {
            rowSplits = fit2;
          }
        } else if (avgSeqLen >= 32) {
          rowSplits = std::min<int64_t>(
              std::max<int64_t>(1, cores / baseTasks),
              std::max<int64_t>(1, avgSeqLen / 16));
        }
      }
    }
  }

  const int64_t qColTiles = CeilDiv(keyDim, colTile);
  const int64_t kColTiles = qColTiles;
  const int64_t vColTiles = CeilDiv(valueDim, colTile);
  totalColTiles = qColTiles + kColTiles + vColTiles;
  const int64_t totalTasks = numSeqs * totalColTiles * rowSplits;

  FusedGdnConvQkvGateTilingData tiling;
  tiling.set_numTokens(numTokens);
  tiling.set_convDim(convDim);
  tiling.set_keyDim(keyDim);
  tiling.set_valueDim(valueDim);
  tiling.set_kernelSize(kernelSize);
  tiling.set_numCacheSlots(numCacheSlots);
  tiling.set_cacheHist(cacheHist);
  tiling.set_cacheStride(cacheStride);
  tiling.set_cacheColOffset(cacheColOffset);
  tiling.set_numSeqs(numSeqs);
  tiling.set_numValueHeads(numValueHeads);
  tiling.set_colTile(colTile);
  tiling.set_qColTiles(qColTiles);
  tiling.set_kColTiles(kColTiles);
  tiling.set_vColTiles(vColTiles);
  tiling.set_totalColTiles(totalColTiles);
  tiling.set_rowSplits(rowSplits);
  tiling.set_totalTasks(totalTasks);
  tiling.set_ringCap(ringCap);
  tiling.set_computeGate(computeGate ? 1U : 0U);

  if (numTokens == 0 || totalTasks == 0) {
    tiling.set_usedCores(1);
    tiling.set_baseTasksPerCore(0);
    tiling.set_extraTasks(0);
    context->SetBlockDim(1);
  } else {
    const uint32_t usedCores = static_cast<uint32_t>(
        std::min<int64_t>(cores, totalTasks));
    tiling.set_usedCores(usedCores);
    tiling.set_baseTasksPerCore(totalTasks / usedCores);
    tiling.set_extraTasks(totalTasks % usedCores);
    context->SetBlockDim(usedCores);
  }

  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                      context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

  size_t* workspaces = context->GetWorkspaceSizes(1);
  if (workspaces != nullptr) {
    workspaces[0] = 0;
  }
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedGdnConvQkvGate).Tiling(TilingFusedGdnConvQkvGate);

}  // namespace optiling
