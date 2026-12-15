/* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "fused_gdn_conv_qkv_gate_tiling.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

constexpr uint32_t kMaxUbReserveBytes = 32U * 1024U;
constexpr uint32_t kAlignBytes = 256U;
constexpr int64_t kMaxKernelSize = 8;
constexpr int64_t kMaxGateRows = 64;

inline uint32_t AlignUp(uint32_t value, uint32_t align)
{
    return (value + align - 1U) / align * align;
}

inline int64_t CeilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

struct ConvLayout {
    uint32_t wRaw = 0;
    uint32_t wF = 0;
    uint32_t inRaw = 0;
    uint32_t inF = 0;
    uint32_t outF = 0;
    uint32_t outRaw = 0;
    uint32_t tmp0 = 0;
    uint32_t tmp1 = 0;
    uint32_t tmp2 = 0;
    uint32_t cacheRaw = 0;
    uint32_t zeroRaw = 0;
    uint32_t total = 0;
};

struct GateLayout {
    uint32_t aRaw = 0;
    uint32_t bRaw = 0;
    uint32_t aF = 0;
    uint32_t bF = 0;
    uint32_t dtPat = 0;
    uint32_t alogPat = 0;
    uint32_t tmp0 = 0;
    uint32_t tmp1 = 0;
    uint32_t alogHead = 0;
    uint32_t dtBiasHead = 0;
    uint32_t expAlogHead = 0;
    uint32_t total = 0;
};

ConvLayout ComputeConvLayout(uint32_t rawRowBytes, uint32_t floatRowBytes, uint32_t K, uint32_t hist,
                             uint32_t tokenChunk, uint32_t elemBytes)
{
    ConvLayout lay;
    uint32_t offset = 0;
    auto alloc = [&](uint32_t bytes) -> uint32_t {
        uint32_t start = offset;
        offset += AlignUp(bytes, kAlignBytes);
        return start;
    };
    const uint32_t rowsMax = tokenChunk + hist;
    lay.wRaw = alloc(K * rawRowBytes);
    lay.wF = alloc(K * floatRowBytes);
    lay.inRaw = alloc(rowsMax * rawRowBytes);
    lay.inF = alloc(rowsMax * floatRowBytes);
    lay.outF = alloc(tokenChunk * floatRowBytes);
    lay.outRaw = alloc(tokenChunk * rawRowBytes);
    lay.tmp0 = alloc(floatRowBytes);
    lay.tmp1 = alloc(floatRowBytes);
    lay.tmp2 = alloc(floatRowBytes);
    const uint32_t cacheRows = std::max<uint32_t>(1U, hist);
    lay.cacheRaw = alloc(cacheRows * rawRowBytes);
    lay.zeroRaw = alloc(rawRowBytes);
    (void)elemBytes;
    lay.total = offset;
    return lay;
}

GateLayout ComputeGateLayout(uint32_t gateRows, uint32_t Hv, uint32_t elemBytes)
{
    GateLayout lay;
    const uint32_t nElems = gateRows * Hv;
    const uint32_t npMax = AlignUp(nElems, 64U);
    const uint32_t rawBytes = AlignUp(npMax * elemBytes, kAlignBytes);
    const uint32_t floatBytes = AlignUp(npMax * sizeof(float), kAlignBytes);
    const uint32_t hvVec = AlignUp(Hv, 64U);
    const uint32_t headBytes = AlignUp(hvVec * sizeof(float), kAlignBytes);
    uint32_t offset = 0;
    auto alloc = [&](uint32_t bytes) -> uint32_t {
        uint32_t start = offset;
        offset += bytes;
        return start;
    };
    lay.aRaw = alloc(rawBytes);
    lay.bRaw = alloc(rawBytes);
    lay.aF = alloc(floatBytes);
    lay.bF = alloc(floatBytes);
    lay.dtPat = alloc(floatBytes);
    lay.alogPat = alloc(floatBytes);
    lay.tmp0 = alloc(floatBytes);
    lay.tmp1 = alloc(floatBytes);
    lay.alogHead = alloc(headBytes);
    lay.dtBiasHead = alloc(headBytes);
    lay.expAlogHead = alloc(headBytes);
    lay.total = offset;
    return lay;
}

struct TilingChoice {
    bool valid = false;
    int64_t channelTile = 0;
    int64_t tokenChunk = 0;
    int64_t qTiles = 0;
    int64_t kTiles = 0;
    int64_t vTiles = 0;
    int64_t totalChanTiles = 0;
    int64_t blockDim = 0;
    int64_t maxTileWidth = 0;
    int64_t maxTileVec = 0;
    int64_t rawRowBytes = 0;
    int64_t floatRowBytes = 0;
    int64_t gateRows = 1;
    int64_t poolBytes = 0;
    double score = std::numeric_limits<double>::max();
    ConvLayout conv;
    GateLayout gate;
};

double EstimateScore(int64_t T, int64_t B, int64_t D, int64_t hist, int64_t Nc, int64_t TT, int64_t coreNum)
{
    if (T <= 0 || B <= 0 || Nc <= 0 || TT <= 0) {
        return std::numeric_limits<double>::max();
    }
    const int64_t chunksEst = std::max<int64_t>(B, CeilDiv(T, TT));
    const int64_t items = Nc * chunksEst;
    const int64_t blocks = std::min<int64_t>(coreNum, std::max<int64_t>(1, items));
    const double maxItemsPerCore = static_cast<double>(CeilDiv(items, blocks));
    const double avgWidth = static_cast<double>(D) / static_cast<double>(Nc);
    const double avgChunkLen = static_cast<double>(T) / static_cast<double>(chunksEst);
    const double work = maxItemsPerCore * avgChunkLen * avgWidth;
    const double fixed = maxItemsPerCore * 256.0;
    const double halo = maxItemsPerCore * static_cast<double>(hist) * avgWidth * 0.15;
    return work + fixed + halo;
}

TilingChoice SelectTiling(int64_t T, int64_t B, int64_t D, int64_t kd, int64_t vd, int64_t Hv, int64_t K,
                          int64_t hist, uint32_t elemBytes, int64_t coreNum, uint64_t ubBytes)
{
    static const int64_t kChannelCandidates[] = {64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048};
    static const int64_t kTokenCandidates[] = {4, 8, 16, 32, 64};

    const uint32_t maxPool = static_cast<uint32_t>(
        ubBytes > kMaxUbReserveBytes ? (ubBytes - kMaxUbReserveBytes) : (ubBytes / 2U));
    const int64_t minTT = std::max<int64_t>(1, hist);
    const int64_t maxBranch = std::max(kd, vd);

    std::vector<int64_t> ttList;
    ttList.push_back(minTT);
    for (int64_t tt : kTokenCandidates) {
        if (tt >= minTT) {
            ttList.push_back(tt);
        }
    }
    std::sort(ttList.begin(), ttList.end());
    ttList.erase(std::unique(ttList.begin(), ttList.end()), ttList.end());

    TilingChoice best;
    for (int64_t CH : kChannelCandidates) {
        if (CH > 2048) {
            continue;
        }
        const int64_t qTiles = CeilDiv(kd, CH);
        const int64_t kTiles = CeilDiv(kd, CH);
        const int64_t vTiles = CeilDiv(vd, CH);
        const int64_t Nc = qTiles + kTiles + vTiles;
        const int64_t Cmax = std::min<int64_t>(CH, maxBranch);
        const int64_t Cvec = static_cast<int64_t>(AlignUp(static_cast<uint32_t>(Cmax), 64U));
        const int64_t rawRowBytes =
            static_cast<int64_t>(AlignUp(static_cast<uint32_t>(Cmax) * elemBytes, 32U));
        const int64_t floatRowBytes = Cvec * static_cast<int64_t>(sizeof(float));
        if (rawRowBytes > 0x7fffffffLL || floatRowBytes > 0x7fffffffLL) {
            continue;
        }
        for (int64_t TT : ttList) {
            const int64_t chunksEst = std::max<int64_t>(B, CeilDiv(T, TT));
            const int64_t itemsEst = Nc * chunksEst;
            const int64_t blocks = std::min<int64_t>(coreNum, std::max<int64_t>(1, itemsEst));
            const int64_t gateTarget =
                std::min<int64_t>(kMaxGateRows, std::max<int64_t>(1, CeilDiv(T, std::max<int64_t>(1, blocks))));

            ConvLayout conv = ComputeConvLayout(
                static_cast<uint32_t>(rawRowBytes), static_cast<uint32_t>(floatRowBytes),
                static_cast<uint32_t>(K), static_cast<uint32_t>(hist), static_cast<uint32_t>(TT), elemBytes);
            if (conv.total > maxPool) {
                continue;
            }

            // Choose the gate row chunk: prefer gateTarget rows, shrink to fit UB.
            int64_t gateRows = gateTarget;
            GateLayout gate;
            bool gateOk = false;
            for (int64_t gr = gateTarget; gr >= 1; --gr) {
                if (gr != gateTarget && gr != 32 && gr != 16 && gr != 8 && gr != 4 && gr != 2 && gr != 1) {
                    continue;
                }
                gate = ComputeGateLayout(static_cast<uint32_t>(gr), static_cast<uint32_t>(Hv), elemBytes);
                if (gate.total <= maxPool) {
                    gateRows = gr;
                    gateOk = true;
                    break;
                }
            }
            if (!gateOk) {
                continue;
            }

            const double score = EstimateScore(T, B, D, hist, Nc, TT, coreNum);
            const int64_t poolBytes = std::max<int64_t>(conv.total, gate.total);
            const bool better =
                !best.valid || score < best.score * 0.995 ||
                (std::fabs(score - best.score) <= best.score * 0.005 &&
                 (CH > best.channelTile || (CH == best.channelTile && TT < best.tokenChunk)));
            if (better) {
                best.valid = true;
                best.channelTile = CH;
                best.tokenChunk = TT;
                best.qTiles = qTiles;
                best.kTiles = kTiles;
                best.vTiles = vTiles;
                best.totalChanTiles = Nc;
                best.blockDim = blocks;
                best.maxTileWidth = Cmax;
                best.maxTileVec = Cvec;
                best.rawRowBytes = rawRowBytes;
                best.floatRowBytes = floatRowBytes;
                best.gateRows = gateRows;
                best.poolBytes = poolBytes;
                best.score = score;
                best.conv = conv;
                best.gate = gate;
            }
        }
    }
    return best;
}

inline uint32_t GetShapeDim(const gert::Shape& shape, size_t idx)
{
    return static_cast<uint32_t>(shape.GetDim(static_cast<int64_t>(idx)));
}

} // namespace

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr || context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 11; ++i) {
        if (context->GetInputShape(i) == nullptr || context->GetInputDesc(i) == nullptr) {
            return ge::GRAPH_FAILED;
        }
    }
    for (size_t i = 0; i < 6; ++i) {
        if (context->GetOutputShape(i) == nullptr) {
            return ge::GRAPH_FAILED;
        }
    }

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t* keyDimPtr = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* valueDimPtr = attrs->GetAttrPointer<int64_t>(1);
    const bool* computeGatePtr = attrs->GetAttrPointer<bool>(2);
    const int64_t* cacheColOffsetPtr = attrs->GetAttrPointer<int64_t>(3);
    if (keyDimPtr == nullptr || valueDimPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t keyDim = *keyDimPtr;
    const int64_t valueDim = *valueDimPtr;
    const bool computeGate = computeGatePtr != nullptr ? *computeGatePtr : true;
    const int64_t cacheColOffset = cacheColOffsetPtr != nullptr ? *cacheColOffsetPtr : 0;

    const gert::Shape& qkvShape = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape& weightShape = context->GetInputShape(1)->GetOriginShape();
    const gert::Shape& cacheShape = context->GetInputShape(2)->GetOriginShape();
    const gert::Shape& cuShape = context->GetInputShape(3)->GetOriginShape();
    const gert::Shape& aShape = context->GetInputShape(7)->GetOriginShape();
    const gert::Shape& alogShape = context->GetInputShape(9)->GetOriginShape();

    if (qkvShape.GetDimNum() != 2 || weightShape.GetDimNum() != 2 || cacheShape.GetDimNum() != 3 ||
        cuShape.GetDimNum() != 1 || aShape.GetDimNum() != 2 || alogShape.GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }
    if (keyDim <= 0 || valueDim <= 0 || keyDim > 65535 || valueDim > 65535) {
        return ge::GRAPH_FAILED;
    }
    const int64_t keyDimI64 = keyDim;
    const int64_t valueDimI64 = valueDim;
    const int64_t convDimI64 = 2 * keyDimI64 + valueDimI64;
    if (qkvShape.GetDim(1) != convDimI64 || weightShape.GetDim(1) != convDimI64) {
        return ge::GRAPH_FAILED;
    }
    const int64_t T = qkvShape.GetDim(0);
    const int64_t K = weightShape.GetDim(0);
    if (T < 0 || K < 1 || K > kMaxKernelSize) {
        return ge::GRAPH_FAILED;
    }
    const int64_t S = cacheShape.GetDim(0);
    const int64_t H = cacheShape.GetDim(1);
    const int64_t STRIDE = cacheShape.GetDim(2);
    const int64_t hist = K - 1;
    if (S < 0 || H < hist || STRIDE < 0 || cacheColOffset < 0 || cacheColOffset + convDimI64 > STRIDE) {
        return ge::GRAPH_FAILED;
    }
    const int64_t B = cuShape.GetDim(0) - 1;
    if (B < 0) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 4; i <= 6; ++i) {
        const gert::Shape& sh = context->GetInputShape(i)->GetOriginShape();
        if (sh.GetDimNum() != 1 || sh.GetDim(0) != B) {
            return ge::GRAPH_FAILED;
        }
    }
    const int64_t Hv = aShape.GetDim(1);
    if (Hv < 1 || Hv > 65535 || aShape.GetDim(0) != T || alogShape.GetDim(0) != Hv) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& bShape = context->GetInputShape(8)->GetOriginShape();
    const gert::Shape& dtBiasShape = context->GetInputShape(10)->GetOriginShape();
    if (bShape.GetDimNum() != 2 || bShape.GetDim(0) != T || bShape.GetDim(1) != Hv ||
        dtBiasShape.GetDimNum() != 1 || dtBiasShape.GetDim(0) != Hv) {
        return ge::GRAPH_FAILED;
    }

    const ge::DataType dtype = context->GetInputDesc(0)->GetDataType();
    uint32_t elemBytes = 0;
    if (dtype == ge::DT_BF16 || dtype == ge::DT_FLOAT16) {
        elemBytes = 2;
    } else if (dtype == ge::DT_FLOAT) {
        elemBytes = 4;
    } else {
        return ge::GRAPH_FAILED;
    }
    for (int idx : {0, 1, 2, 7, 8}) {
        if (context->GetInputDesc(idx)->GetDataType() != dtype) {
            return ge::GRAPH_FAILED;
        }
    }
    if (context->GetInputDesc(3)->GetDataType() != ge::DT_INT32 ||
        context->GetInputDesc(4)->GetDataType() != ge::DT_INT32 ||
        context->GetInputDesc(5)->GetDataType() != ge::DT_INT32 ||
        context->GetInputDesc(6)->GetDataType() != ge::DT_BOOL ||
        context->GetInputDesc(9)->GetDataType() != ge::DT_FLOAT ||
        context->GetInputDesc(10)->GetDataType() != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    int64_t coreNum = static_cast<int64_t>(platform.GetCoreNumAiv());
    if (coreNum <= 0) {
        coreNum = 1;
    }

    FusedGdnConvQkvGateTilingData tiling;
    tiling.set_numTokens(static_cast<uint32_t>(T));
    tiling.set_numSeqs(static_cast<uint32_t>(B));
    tiling.set_convDim(static_cast<uint32_t>(convDimI64));
    tiling.set_keyDim(static_cast<uint32_t>(keyDimI64));
    tiling.set_valueDim(static_cast<uint32_t>(valueDimI64));
    tiling.set_numValueHeads(static_cast<uint32_t>(Hv));
    tiling.set_kernelSize(static_cast<uint32_t>(K));
    tiling.set_hist(static_cast<uint32_t>(hist));
    tiling.set_cacheHist(static_cast<uint32_t>(H));
    tiling.set_cacheStride(static_cast<uint32_t>(STRIDE));
    tiling.set_cacheColOffset(static_cast<uint32_t>(cacheColOffset));
    tiling.set_numCacheSlots(static_cast<uint32_t>(S));
    tiling.set_computeGate(computeGate ? 1U : 0U);

    uint32_t blockDim = 1;
    if (T > 0 && B > 0) {
        TilingChoice choice = SelectTiling(T, B, convDimI64, keyDimI64, valueDimI64, Hv, K, hist, elemBytes,
                                           coreNum, ubBytes);
        if (!choice.valid) {
            return ge::GRAPH_FAILED;
        }
        blockDim = static_cast<uint32_t>(choice.blockDim);
        tiling.set_channelTile(static_cast<uint32_t>(choice.channelTile));
        tiling.set_tokenChunk(static_cast<uint32_t>(choice.tokenChunk));
        tiling.set_qTiles(static_cast<uint32_t>(choice.qTiles));
        tiling.set_kTiles(static_cast<uint32_t>(choice.kTiles));
        tiling.set_vTiles(static_cast<uint32_t>(choice.vTiles));
        tiling.set_totalChanTiles(static_cast<uint32_t>(choice.totalChanTiles));
        tiling.set_maxTileWidth(static_cast<uint32_t>(choice.maxTileWidth));
        tiling.set_maxTileVec(static_cast<uint32_t>(choice.maxTileVec));
        tiling.set_rawRowBytes(static_cast<uint32_t>(choice.rawRowBytes));
        tiling.set_floatRowBytes(static_cast<uint32_t>(choice.floatRowBytes));
        tiling.set_gateChunkRows(static_cast<uint32_t>(choice.gateRows));
        tiling.set_poolBytes(static_cast<uint32_t>(choice.poolBytes));
        tiling.set_offWRaw(choice.conv.wRaw);
        tiling.set_offWF(choice.conv.wF);
        tiling.set_offInRaw(choice.conv.inRaw);
        tiling.set_offInF(choice.conv.inF);
        tiling.set_offOutF(choice.conv.outF);
        tiling.set_offOutRaw(choice.conv.outRaw);
        tiling.set_offTmp0(choice.conv.tmp0);
        tiling.set_offTmp1(choice.conv.tmp1);
        tiling.set_offTmp2(choice.conv.tmp2);
        tiling.set_offCacheRaw(choice.conv.cacheRaw);
        tiling.set_offZeroRaw(choice.conv.zeroRaw);
        tiling.set_offGateARaw(choice.gate.aRaw);
        tiling.set_offGateBRaw(choice.gate.bRaw);
        tiling.set_offGateAF(choice.gate.aF);
        tiling.set_offGateBF(choice.gate.bF);
        tiling.set_offGateDtPat(choice.gate.dtPat);
        tiling.set_offGateAlogPat(choice.gate.alogPat);
        tiling.set_offGateTmp0(choice.gate.tmp0);
        tiling.set_offGateTmp1(choice.gate.tmp1);
        tiling.set_offGateAlogHead(choice.gate.alogHead);
        tiling.set_offGateDtBiasHead(choice.gate.dtBiasHead);
        tiling.set_offGateExpAlogHead(choice.gate.expAlogHead);
    } else {
        // Empty launch: keep tiling fields zero-valued and initialize the kernel's
        // early-return path without touching memory.
        tiling.set_channelTile(64);
        tiling.set_tokenChunk(1);
        tiling.set_qTiles(0);
        tiling.set_kTiles(0);
        tiling.set_vTiles(0);
        tiling.set_totalChanTiles(0);
        tiling.set_maxTileWidth(64);
        tiling.set_maxTileVec(64);
        tiling.set_rawRowBytes(64 * elemBytes);
        tiling.set_floatRowBytes(64 * 4);
        tiling.set_gateChunkRows(1);
        tiling.set_poolBytes(0);
    }

    tiling.set_blockDim(blockDim);
    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);
    auto* buffer = context->GetRawTilingData();
    if (buffer == nullptr || buffer->GetCapacity() < tiling.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(buffer->GetData(), buffer->GetCapacity());
    buffer->SetDataSize(tiling.GetDataSize());

    size_t* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedGdnConvQkvGate).Tiling(TilingFunc);
} // namespace optiling
