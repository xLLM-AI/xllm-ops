/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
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

#include "laser_attention_tiling.h"

#include <cstring>
#include <limits>

#include <string>
#include <cinttypes>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"


using namespace std;

namespace {
constexpr size_t CONST_ONES_SIZE = 16384 * 2;  // half
constexpr size_t CONST_ZERO_SIZE = 32 * 128 * 4; // float
constexpr size_t MAX_TOKEN = 2147483647;
const int ALIGNNUM = 16;
inline __attribute__((always_inline)) int32_t CeilDiv(int32_t num, int32_t div)
{
    if (div == 0) {
        return 0;
    }
    return (num + div - 1) / div;
}

inline __attribute__((always_inline)) int32_t Align(int32_t num, int32_t alignNum)
{
    if (alignNum != 0) {
        return (num + alignNum - 1) / alignNum * alignNum;
    } else {
        return num + alignNum - 1;
    }
}

}

namespace optiling {
class LaserAttentionTiling {
public:
    LaserAttentionTilingData tilingData;

    ge::graphStatus Tiling4LaserAttention(gert::TilingContext* context);

    ge::graphStatus TileRawBsnd(gert::TilingContext* context, const gert::Shape& qkvShape,
                                const gert::Shape& k, const gert::Shape& v, float scale,
                                int32_t headNum, int32_t preTokens, bool highPrecision);

    ge::graphStatus DoTiling(gert::TilingContext* context);

    ge::graphStatus CheckTiling(gert::TilingContext* context);
};

ge::graphStatus LaserAttentionTiling::DoTiling(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    const auto aicNum = ascendcPlatform.GetCoreNumAic();

    auto col_size = tilingData.get_kSeqLength();
    if (tilingData.get_sparseMode() == 1) {
        col_size = tilingData.get_windowLen();
    }

    int32_t coreNumPerGroup = 1;
    int32_t factor = 2;
    if (col_size <= 8 * 1024 / factor) {    // value is 8 * 1024
        coreNumPerGroup = 1;
    } else if (col_size > 8 * 1024 / factor && col_size <= 16 * 1024 / factor) {    // value is 8、16、1024
        coreNumPerGroup = 2;    // 2 is coreNumPerGroup
    } else if (col_size > 16 * 1024 / factor && col_size <= 32 * 1024 / factor) {    // value is 16、32、1024
        coreNumPerGroup = 4;    // 4 is coreNumPerGroup
    } else {
        if (aicNum == 20) {    // 20 is aicNum
            coreNumPerGroup = 4;    // 4 is coreNumPerGroup
        } else {
            coreNumPerGroup = 8;    // 8 is coreNumPerGroup
        }
    }

    tilingData.set_coreNumPerGroup(coreNumPerGroup);
    tilingData.set_coreGroupNum(aicNum / coreNumPerGroup);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LaserAttentionTiling::CheckTiling(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    if (tilingData.get_batchSize() == 0) {
        cout << context->GetNodeName() << "op [TilingData]: batchSize is 0. " << endl;
        return ge::GRAPH_FAILED;
    }

    if (tilingData.get_headNum() == 0) {
        cout << context->GetNodeName() << "op [TilingData]: headNum is 0. " << endl;
        return ge::GRAPH_FAILED;
    }

    if (tilingData.get_qSeqLength() == 0) {
        cout << context->GetNodeName() << "op [TilingData]: qSeqLength is 0. " << endl;
        return ge::GRAPH_FAILED;
    }

    if (tilingData.get_kSeqLength() == 0) {
        cout << context->GetNodeName() << "op [TilingData]: kSeqLength is 0. " << endl;
        return ge::GRAPH_FAILED;
    }

    if (tilingData.get_vSeqLength() == 0) {
        cout << context->GetNodeName() << "op [TilingData]: vSeqLength is 0. " << endl;
        return ge::GRAPH_FAILED;
    }

    // sparse场景下windowsLength需要是256的倍数
    if (tilingData.get_sparseMode() == 1 && (tilingData.get_windowLen() % 256 != 0)) {
        cout << context->GetNodeName() << "op [TilingData]: windowLen= " << tilingData.get_windowLen() << endl;
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LaserAttentionTiling::TileRawBsnd(
    gert::TilingContext* context, const gert::Shape& qkvShape,
    const gert::Shape& k, const gert::Shape& v, float scale,
    int32_t headNum, int32_t preTokens, bool highPrecision)
{
    const int64_t batch = qkvShape.GetDim(0);
    const int64_t rows = qkvShape.GetDim(1);
    const int64_t kvRows = k.GetDim(1);
    const int64_t heads = qkvShape.GetDim(2);
    const int64_t kvHeads = k.GetDim(2);
    const auto keep = context->GetAttrs()->GetAttrPointer<float>(3);
    const auto output = context->GetOutputShape(1);
    constexpr int64_t limit = std::numeric_limits<int32_t>::max();
    if (batch <= 0 || batch > limit || rows <= 0 || rows > limit - 255 ||
        kvRows <= 0 || kvRows > limit - 255 || heads <= 0 || heads != headNum ||
        kvHeads <= 0 || heads % kvHeads != 0 || k.GetDim(0) != batch ||
        qkvShape.GetDim(3) != 128 || k.GetDim(3) != 128 ||
        !keep || *keep != 1.0f || !output || preTokens != MAX_TOKEN ||
        context->GetOptionalInputShape(3) || context->GetOptionalInputShape(4) ||
        context->GetOptionalInputShape(5)) {
        return ge::GRAPH_FAILED;
    }
    const auto& out = output->GetStorageShape();
    if (out.GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }
    for (int32_t i = 0; i < 4; ++i) {
        if (k.GetDim(i) != v.GetDim(i) || qkvShape.GetDim(i) != out.GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }
    const int32_t sq = Align(rows, 256);
    const int32_t sk = Align(kvRows, 256);
    if (heads > limit / batch / sq || kvHeads > limit / batch / sk) {
        return ge::GRAPH_FAILED;
    }
    const auto stats = context->GetOutputShape(0);
    if (stats && stats->GetStorageShape().GetDimNum() != 0) {
        const auto& lse = stats->GetStorageShape();
        if (lse.GetDimNum() != 3 || lse.GetDim(0) != batch || lse.GetDim(1) != heads ||
            lse.GetDim(2) != sq) {
            return ge::GRAPH_FAILED;
        }
    }
    tilingData.set_batchSize(batch);
    tilingData.set_headNum(heads);
    tilingData.set_headDim(128);
    tilingData.set_seqSize(sq);
    tilingData.set_qSeqLength(sq);
    tilingData.set_kSeqLength(sk);
    tilingData.set_vSeqLength(sk);
    tilingData.set_headGroupSize(heads / kvHeads);
    tilingData.set_attenType(heads != kvHeads);
    tilingData.set_scale(scale * 65536.0f);
    tilingData.set_isTriangle(false);
    tilingData.set_sparseMode(0);
    tilingData.set_windowLen(sk - kvRows);
    tilingData.set_maskSeqLength(0);
    tilingData.set_isHighPrecision(highPrecision);
    tilingData.set_bsndOutputRows(rows);
    return DoTiling(context);
}

ge::graphStatus LaserAttentionTiling::Tiling4LaserAttention(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int32_t inputNum = static_cast<int32_t>(context->GetComputeNodeInputNum());
    if (inputNum < 3) { // 3 is the number of inputs
        return ge::GRAPH_FAILED;
    }
    const auto queryShape = context->GetInputShape(0);
    const auto keyShape = context->GetInputShape(1);
    const auto valueShape = context->GetInputShape(2);
    if (queryShape == nullptr || keyShape == nullptr || valueShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto pScale = context->GetAttrs()->GetAttrPointer<float>(0);
    const auto pHeadNum = context->GetAttrs()->GetAttrPointer<int32_t>(1);
    const auto pre_tokens = context->GetAttrs()->GetAttrPointer<int32_t>(4);
    const auto isHighPrecision = context->GetAttrs()->GetAttrPointer<bool>(6);
    if (pScale == nullptr || pHeadNum == nullptr || pre_tokens == nullptr || isHighPrecision == nullptr) {
        std::cerr << "LaserAttention: missing required tiling attributes" << std::endl;
        return ge::GRAPH_FAILED;
    }

    const auto qkvShape = queryShape->GetStorageShape(); // [batchSize, headNum, seqSize, headDim]
    if (qkvShape.GetDimNum() != 4 || keyShape->GetStorageShape().GetDimNum() != 4 ||
        valueShape->GetStorageShape().GetDimNum() != 4) {
        std::cerr << "LaserAttention: Q, K and V storage must have four dimensions" << std::endl;
        return ge::GRAPH_FAILED;
    }
    const char* layout = context->GetAttrs()->GetAttrPointer<char>(2);
    if (layout && std::strcmp(layout, "BSND") == 0) {
        return TileRawBsnd(context, qkvShape, keyShape->GetStorageShape(), valueShape->GetStorageShape(),
                           *pScale, *pHeadNum, *pre_tokens, *isHighPrecision);
    }
    tilingData.set_bsndOutputRows(0);
    int32_t batchSize = qkvShape.GetDim(0);
    int32_t headNum = *pHeadNum;
    int32_t seqSize = qkvShape.GetDim(2);
    int32_t headDim = qkvShape.GetDim(3);
    int32_t qSeqLength = queryShape->GetStorageShape().GetDim(2);
    int32_t kSeqLength = keyShape->GetStorageShape().GetDim(2);
    int32_t vSeqLength = valueShape->GetStorageShape().GetDim(2);

    int32_t maskSeqLength = 0;

    tilingData.set_batchSize(batchSize);
    tilingData.set_headNum(headNum);
    tilingData.set_seqSize(seqSize);
    tilingData.set_headDim(headDim);

    tilingData.set_qSeqLength(qSeqLength);
    tilingData.set_kSeqLength(kSeqLength);
    tilingData.set_vSeqLength(vSeqLength);
    tilingData.set_maskSeqLength(maskSeqLength);
    tilingData.set_scale(*pScale);

    bool isTriangle = false;
    tilingData.set_isTriangle(isTriangle);
    int32_t attenType = 0;
    int32_t sparseMode = 0;
    int32_t headGroupSize = 1;
    int32_t windowLen = 0;
    int32_t queryDim = queryShape->GetStorageShape().GetDim(1);
    int32_t keyDim = keyShape->GetStorageShape().GetDim(1);
    if (keyDim <= 0 || queryDim % keyDim != 0) {
        return ge::GRAPH_FAILED;
    }
    if (queryDim != keyDim) {
        attenType = 1;
        headGroupSize = queryDim / keyDim;
    }
    if (*pre_tokens == MAX_TOKEN) {
        windowLen = 0;
    } else {
        windowLen = *pre_tokens;
    }
    tilingData.set_attenType(attenType);
    tilingData.set_sparseMode(sparseMode);
    tilingData.set_headGroupSize(headGroupSize);
    tilingData.set_windowLen(windowLen);
    tilingData.set_isHighPrecision(*isHighPrecision);

    return DoTiling(context);
}

static ge::graphStatus LaserAttentionTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    LaserAttentionTiling tiling;
    if (tiling.Tiling4LaserAttention(context) != ge::GRAPH_SUCCESS ||
        tiling.CheckTiling(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // set block_dim & workspace
    const auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    const auto aicNum = ascendcPlatform.GetCoreNumAic();
    const auto launchCoreCount = aicNum == 25 ? 24 : aicNum;
    context->SetBlockDim(launchCoreCount);
    auto workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }

    size_t coreGrouNum = static_cast<size_t>(tiling.tilingData.get_coreGroupNum());
    size_t coreNumPerGroup = static_cast<size_t>(tiling.tilingData.get_coreNumPerGroup());
    size_t batchSize = static_cast<size_t>(tiling.tilingData.get_batchSize());
    size_t headNum = static_cast<size_t>(tiling.tilingData.get_headNum());
    size_t seqSize = static_cast<size_t>(tiling.tilingData.get_seqSize());
    size_t workspaceSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());

    auto groupNum = coreGrouNum * coreNumPerGroup;
    auto rowSumSize = batchSize * headNum * seqSize * sizeof(float);
    const auto query = context->GetInputDesc(0);
    const auto key = context->GetInputDesc(1);
    const auto value = context->GetInputDesc(2);
    if (query == nullptr || key == nullptr || value == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = query->GetDataType();
    const bool mixed = dtype == ge::DT_BF16 && value->GetDataType() == ge::DT_FLOAT16;
    const bool raw = tiling.tilingData.get_bsndOutputRows() > 0;
    const auto outDesc = context->GetOutputDesc(1);
    if (!outDesc || ((mixed || raw) != (outDesc->GetDataType() == ge::DT_BF16))) {
        return ge::GRAPH_FAILED;
    }
    const bool uniformBf16 = dtype == ge::DT_BF16 && !mixed && !raw;
    const size_t blocksPerCore = uniformBf16 ? 8 : 64;
    const size_t scoreBytes = uniformBf16
                                  ? sizeof(float) + sizeof(uint16_t)
                                  : sizeof(uint16_t);
    const size_t scoreWorkspace =
        groupNum * blocksPerCore * 128 * 128 * 2 * scoreBytes;
    workspaces[0] = scoreWorkspace + groupNum * 256 * 128 * 8 * 2 * 4 * 2 +
                    rowSumSize + workspaceSize;

    tiling.tilingData.set_compactMode(0);
    tiling.tilingData.set_sendPaddingRows(0);
    if (raw) {
        if (dtype != ge::DT_BF16 || key->GetDataType() != ge::DT_BF16 ||
            value->GetDataType() != ge::DT_BF16 || groupNum == 0 || groupNum != launchCoreCount) {
            return ge::GRAPH_FAILED;
        }
        const size_t qElements = batchSize * headNum * seqSize * 128;
        const size_t kvElements = batchSize * (headNum / tiling.tilingData.get_headGroupSize()) *
                                  tiling.tilingData.get_kSeqLength() * 128;
        const size_t queryScratch = headNum <= UINT16_MAX / 128 ? 0 : qElements;
        workspaces[0] += (queryScratch + 2 * kvElements) * sizeof(uint16_t) + qElements * sizeof(float);
        tiling.tilingData.set_compactMode(2);
        context->SetTilingKey(launchCoreCount == 24 ? 2 : 3);
    } else if (mixed) {
        const auto &qShape = context->GetInputShape(0)->GetStorageShape();
        const auto &kShape = context->GetInputShape(1)->GetStorageShape();
        const auto &vShape = context->GetInputShape(2)->GetStorageShape();
        const auto layout = context->GetAttrs()->GetAttrPointer<char>(2);
        const int32_t qRows = tiling.tilingData.get_qSeqLength();
        const int32_t kvRows = tiling.tilingData.get_kSeqLength();
        const int32_t headDim = tiling.tilingData.get_headDim();
        const int32_t tailMask = tiling.tilingData.get_windowLen();
        const bool packedBsnd = layout != nullptr && !std::strcmp(layout, "BNSD_V16_TO_BSND");
        const bool bsndOutput = packedBsnd || (layout != nullptr && !std::strcmp(layout, "BNSD_TO_BSND"));
        const bool prepacked = packedBsnd || (layout != nullptr && !std::strcmp(layout, "BNSD_V16"));
        const auto keepProb = context->GetAttrs()->GetAttrPointer<float>(3);
        constexpr int32_t rowAlignment = 256;
        constexpr auto maxTilingDim = std::numeric_limits<int32_t>::max();
        // The A3 op registration selects the mixed signature. The workspace
        // and both kernels must agree on the number of launched cores.
        if (groupNum == 0 || groupNum != launchCoreCount ||
            key->GetDataType() != ge::DT_BF16 || layout == nullptr ||
            (std::strcmp(layout, "BNSD") != 0 && !prepacked && !bsndOutput) ||
            keepProb == nullptr || *keepProb != 1.0f ||
            context->GetOptionalInputShape(3) != nullptr ||
            context->GetOptionalInputShape(4) != nullptr ||
            context->GetOptionalInputShape(5) != nullptr ||
            qShape.GetDim(0) <= 0 || qShape.GetDim(0) > maxTilingDim ||
            kShape.GetDim(0) != qShape.GetDim(0) || vShape.GetDim(0) != qShape.GetDim(0) ||
            qShape.GetDim(1) != headNum || kShape.GetDim(1) != vShape.GetDim(1) ||
            qShape.GetDim(3) != 128 || kShape.GetDim(3) != headDim || vShape.GetDim(3) != headDim ||
            qShape.GetDim(2) <= 0 || qShape.GetDim(2) > maxTilingDim ||
            kShape.GetDim(2) <= 0 || kShape.GetDim(2) > maxTilingDim ||
            vShape.GetDim(2) != kShape.GetDim(2) ||
            qRows % rowAlignment != 0 || kvRows % rowAlignment != 0 ||
            headNum > maxTilingDim / batchSize / qRows ||
            tailMask < 0 || tailMask >= rowAlignment) {
            std::cerr << "LaserAttention: invalid mixed BNSD tiling, batch=" << batchSize
                      << " heads=" << headNum << " Q=" << qRows << " KV=" << kvRows
                      << " D=" << headDim << " excluded=" << tailMask << std::endl;
            return ge::GRAPH_FAILED;
        }
        if ((prepacked || bsndOutput) && (headNum != 3 || kShape.GetDim(1) != 1)) {
            return ge::GRAPH_FAILED;
        }
        tiling.tilingData.set_compactMode(prepacked ? 2 : 1);
        if (bsndOutput) {
            const auto padding = context->GetAttrs()->GetAttrPointer<int32_t>(5);
            const auto output = context->GetOutputShape(1);
            if (output == nullptr || padding == nullptr || *padding < 0 || *padding > 15) {
                return ge::GRAPH_FAILED;
            }
            const auto &shape = output->GetStorageShape();
            // The mask describes KV padding. For rectangular attention only the
            // output descriptor tells us how many Q rows to write per batch.
            const int64_t stride = qShape.GetDim(0) * qShape.GetDim(1) * headDim;
            const bool flat = shape.GetDimNum() == 1 && shape.GetDim(0) % stride == 0;
            const bool bsnd = shape.GetDimNum() == 4 && shape.GetDim(0) == qShape.GetDim(0) &&
                shape.GetDim(2) == headNum && shape.GetDim(3) == headDim;
            if (!flat && !bsnd) {
                std::cerr << "LaserAttention: invalid prepared BSND output descriptor; dims="
                          << shape.GetDimNum() << ", Q=" << qRows << ", tail=" << tailMask
                          << ", padding=" << *padding << std::endl;
                return ge::GRAPH_FAILED;
            }
            const int64_t rows = flat ? shape.GetDim(0) / stride : shape.GetDim(1);
            const int64_t validRows = rows - *padding;
            if (validRows > qRows || validRows <= qRows - rowAlignment) {
                return ge::GRAPH_FAILED;
            }
            tiling.tilingData.set_bsndOutputRows(validRows);
            tiling.tilingData.set_sendPaddingRows(*padding);
        }
        // The mixed kernel stores PV accumulation in FP32 outside of its BF16 output.
        workspaces[0] += batchSize * headNum * qRows * headDim * sizeof(float);
        // Keep the compiled 24-core FAIRQUERY path and its fixed-size scratch.
        context->SetTilingKey(launchCoreCount == 24 ? 2 : 3);
    } else {
        context->SetTilingKey(dtype == ge::DT_BF16 ? 1 : 0);
    }

    tiling.tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForLaserAttention(gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}


IMPL_OP_OPTILING(LaserAttention)
    .Tiling(LaserAttentionTilingFunc)
    .TilingParse<LaserAttentionCompileInfo>(TilingPrepareForLaserAttention);

} // namespace optiling
