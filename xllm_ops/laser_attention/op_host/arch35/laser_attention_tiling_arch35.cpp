/**
 * Ascend950 (arch35) native CV tiling for LaserAttention.
 *
 * Capability envelope mirrors the three A2/A3 host-reachable layout
 * implementations (see docs/design_a5_arch35.md section 2.1):
 *   1. BNSD [B,N,S,D]: dense fp16 / bf16, uniform MHA or GQA
 *      (queryDim % keyDim == 0), plus the A3 "mixed" form
 *      (bf16 Q/K + fp16 V -> bf16 attention_out, compactMode=1);
 *   2. raw BSND [B,S,N,D]: bf16 Q/K/V -> bf16 [B,S,N,D] out
 *      (TileRawBsnd / LaserInput::Prepare on A3, compactMode=2);
 *   3. BNSD_V16: mixed BNSD Q/K with prepacked NZ V
 *      ([B,Nkv,kSeqlen/128,8,8,16,16] fp16), headNum==3, kvHeads==1
 *      (compactMode=2 on A3).
 * The A5 CV direct path consumes the original GM tensors without staging:
 *   - BSND is handled by stride-aware ND2NZ descriptors (srcDValue = N*128 /
 *     kvHeads*128) and stride-aware output stores; padded Q/KV rows are
 *     clamped to qValidRows / kValidRows and visibleCols = kValidRows.
 *   - BNSD_V16 V is read linearly (16384 halfs per 128x128 NZ tile).
 *   - FP32 S on A5 removes the A3 2^16 FP16 score compensation, so
 *     scaleValue is the plain attention scale for all three layouts.
 * A5 reproduces the A3 pre_tokens tail-mask formulas on BNSD / BNSD_V16.
 * Uniform BNSD accepts and ignores atten_mask / alibi_mask / drop_mask /
 * keep_prob; raw BSND and mixed (BNSD / BNSD_V16) reject them, matching A3.
 * The A5 tiling key is 3510; the kernel reads the POD in
 * op_kernel/arch35/laser_attention_tiling.h directly from GM.
 */
#include <cmath>
#include <cstring>
#include <limits>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../../op_kernel/arch35/laser_attention_tiling.h"
#include "../laser_attention_tiling.h"

namespace optiling {
namespace {

using NativeData = ops::laser_attention::arch35::LaserAttentionArch35TilingData;

constexpr int32_t kMaxToken = 2147483647;
constexpr uint32_t kQTileRows = 128;
constexpr uint32_t kKvTile = 128;

// A3 uses signed 32-bit shape/index arithmetic everywhere (limit = INT32_MAX).
// Keep the same upper bound on A5 so neither side accepts a shape that would
// wrap 32-bit offsets in the other implementation.
bool FitsIndex(int64_t value)
{
    return value > 0 && static_cast<uint64_t>(value) <=
                            static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
}

// A3 fp16/mixed tail-mask width in removed columns (VectorForward.h:1491-1521,
// fill half(-60000) on the last (256-w)%128 + optional 128 columns).
uint32_t InvFp16(uint32_t w)
{
    if (w == 0u) {
        return 0u;
    }
    const uint32_t tailLen = (256u - w) % 128u;
    return (w >= 128u ? 128u : 0u) + tailLen;
}

}  // namespace

ge::graphStatus TilingLaserAttentionAscend950(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* query = context->GetInputShape(0);
    const auto* key = context->GetInputShape(1);
    const auto* value = context->GetInputShape(2);
    if (query == nullptr || key == nullptr || value == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& q = query->GetStorageShape();
    const auto& k = key->GetStorageShape();
    const auto& v = value->GetStorageShape();
    if (q.GetDimNum() != 4 || k.GetDimNum() != 4 || v.GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 4; ++i) {
        if (!FitsIndex(q.GetDim(i)) || !FitsIndex(k.GetDim(i)) || !FitsIndex(v.GetDim(i))) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto* qDesc = context->GetInputDesc(0);
    const auto* kDesc = context->GetInputDesc(1);
    const auto* vDesc = context->GetInputDesc(2);
    const auto* outDesc = context->GetOutputDesc(1);
    if (qDesc == nullptr || kDesc == nullptr || vDesc == nullptr || outDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto qType = qDesc->GetDataType();
    const auto kType = kDesc->GetDataType();
    const auto vType = vDesc->GetDataType();
    const auto outType = outDesc->GetDataType();

    const auto* pScale = context->GetAttrs()->GetAttrPointer<float>(0);
    const auto* pHeadNum = context->GetAttrs()->GetAttrPointer<int32_t>(1);
    const auto* pLayout = context->GetAttrs()->GetAttrPointer<char>(2);
    const auto* pKeepProb = context->GetAttrs()->GetAttrPointer<float>(3);
    const auto* pPreTokens = context->GetAttrs()->GetAttrPointer<int32_t>(4);
    if (pScale == nullptr || pHeadNum == nullptr || pLayout == nullptr ||
        pKeepProb == nullptr || pPreTokens == nullptr || !std::isfinite(*pScale)) {
        return ge::GRAPH_FAILED;
    }
    const bool bnsd = std::strcmp(pLayout, "BNSD") == 0;
    const bool bsnd = std::strcmp(pLayout, "BSND") == 0;
    const bool bnsdV16 = std::strcmp(pLayout, "BNSD_V16") == 0;
    if (!bnsd && !bsnd && !bnsdV16) {
        return ge::GRAPH_FAILED;
    }

    const bool uniform = (qType == ge::DT_FLOAT16 || qType == ge::DT_BF16) &&
                         qType == kType && qType == vType;
    const bool mixed = qType == ge::DT_BF16 && kType == ge::DT_BF16 && vType == ge::DT_FLOAT16;
    const bool rawBf16 = qType == ge::DT_BF16 && kType == ge::DT_BF16 && vType == ge::DT_BF16;
    if (bsnd) {
        if (!rawBf16 || outType != ge::DT_BF16) {
            return ge::GRAPH_FAILED;
        }
    } else if (bnsdV16) {
        if (!mixed || outType != ge::DT_BF16) {
            return ge::GRAPH_FAILED;
        }
    } else if (!uniform && !mixed) {
        return ge::GRAPH_FAILED;
    }
    if (outType != (mixed || bsnd ? ge::DT_BF16 : ge::DT_FLOAT)) {
        return ge::GRAPH_FAILED;
    }

    const bool hasWindow = (*pPreTokens != kMaxToken);
    // A3 TileRawBsnd and both mixed layouts (BNSD / BNSD_V16) reject optional
    // masks and keep_prob != 1; uniform BNSD accepts and ignores them.
    if (bsnd || mixed) {
        if (context->GetOptionalInputShape(3) || context->GetOptionalInputShape(4) ||
            context->GetOptionalInputShape(5) || *pKeepProb != 1.0f) {
            return ge::GRAPH_FAILED;
        }
    }
    if (bsnd && hasWindow) {
        return ge::GRAPH_FAILED;  // A3 TileRawBsnd requires pre_tokens == MAX_TOKEN
    }

    uint32_t layoutMode = LA_LAYOUT_BNSD;
    uint64_t batch = 0;
    uint64_t headNum = 0;
    uint64_t kvHeads = 0;
    uint64_t qValidRows = 0;
    uint64_t kValidRows = 0;
    uint64_t headDim = 0;
    uint64_t qRowStride = 0;
    uint64_t kvRowStride = 0;
    uint64_t qSeqlen = 0;
    uint64_t kSeqlen = 0;
    uint32_t vTileNum = 0u;

    if (bsnd) {
        // Q [B,Sq,N,D], K/V [B,Skv,Nkv,D], out [B,Sq,N,D]; A3 aligns both
        // row axes to 256 and narrows LSE back to [B,N,Sq] in RegisterOps.
        batch = static_cast<uint64_t>(q.GetDim(0));
        qValidRows = static_cast<uint64_t>(q.GetDim(1));
        headNum = static_cast<uint64_t>(q.GetDim(2));
        headDim = static_cast<uint64_t>(q.GetDim(3));
        kValidRows = static_cast<uint64_t>(k.GetDim(1));
        kvHeads = static_cast<uint64_t>(k.GetDim(2));
        const auto* outShape = context->GetOutputShape(1);
        if (outShape == nullptr || outShape->GetStorageShape().GetDimNum() != 4) {
            return ge::GRAPH_FAILED;
        }
        const auto& out = outShape->GetStorageShape();
        if (k.GetDim(0) != v.GetDim(0) || k.GetDim(1) != v.GetDim(1) ||
            k.GetDim(2) != v.GetDim(2) || k.GetDim(3) != v.GetDim(3) ||
            k.GetDim(0) != static_cast<int64_t>(batch) ||
            headDim != 128u || k.GetDim(3) != 128 ||
            headNum != static_cast<uint64_t>(*pHeadNum) ||
            kvHeads == 0u || headNum % kvHeads != 0u ||
            qValidRows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max() - 255) ||
            kValidRows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max() - 255) ||
            qValidRows == 0u || kValidRows == 0u) {
            return ge::GRAPH_FAILED;
        }
        for (size_t i = 0; i < 4; ++i) {
            if (out.GetDim(i) != q.GetDim(i)) {
                return ge::GRAPH_FAILED;
            }
        }
        qSeqlen = (qValidRows + 255u) / 256u * 256u;
        kSeqlen = (kValidRows + 255u) / 256u * 256u;
        if (qSeqlen > std::numeric_limits<uint32_t>::max() ||
            kSeqlen > std::numeric_limits<uint32_t>::max()) {
            return ge::GRAPH_FAILED;
        }
        // A3 TileRawBsnd rejects |scale| > 65504 (its FP16 score path multiplies
        // by an FP16 scalar); keep the same interface contract on A5 even though
        // the A5 score path stays FP32 and needs no 2^16 compensation.
        if (std::abs(*pScale) > 65504.0f) {
            return ge::GRAPH_FAILED;
        }
        if (static_cast<uint64_t>(headNum) > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) /
                                               batch / qSeqlen ||
            kvHeads > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) / batch / kSeqlen) {
            return ge::GRAPH_FAILED;
        }
        qRowStride = headNum * headDim;
        kvRowStride = kvHeads * headDim;
        // Output MTE3 descriptor dstStride is uint16_t in 32 B blocks over
        // (headNum - 1) head gaps; ND2NZ srcDValue is uint64_t on arch35.
        if (qRowStride > std::numeric_limits<uint32_t>::max() ||
            kvRowStride > std::numeric_limits<uint32_t>::max() ||
            (headNum - 1u) * (headDim * sizeof(uint16_t) / 32u) > std::numeric_limits<uint16_t>::max()) {
            return ge::GRAPH_FAILED;
        }
        const auto* lseShape = context->GetOutputShape(0);
        if (lseShape != nullptr && lseShape->GetStorageShape().GetDimNum() != 0) {
            const auto& lse = lseShape->GetStorageShape();
            if (lse.GetDimNum() != 3 || lse.GetDim(0) != static_cast<int64_t>(batch) ||
                lse.GetDim(1) != static_cast<int64_t>(headNum) ||
                lse.GetDim(2) != static_cast<int64_t>(qSeqlen)) {
                return ge::GRAPH_FAILED;
            }
        }
        layoutMode = LA_LAYOUT_BSND;
    } else {
        // BNSD and BNSD_V16 share the Q/K tensor layout [B,N,S,D].
        batch = static_cast<uint64_t>(q.GetDim(0));
        headNum = static_cast<uint64_t>(q.GetDim(1));
        qValidRows = static_cast<uint64_t>(q.GetDim(2));
        headDim = static_cast<uint64_t>(q.GetDim(3));
        kValidRows = static_cast<uint64_t>(k.GetDim(2));
        kvHeads = static_cast<uint64_t>(k.GetDim(1));
        if (q.GetDim(0) != k.GetDim(0) || q.GetDim(0) != v.GetDim(0) ||
            q.GetDim(3) != k.GetDim(3) || k.GetDim(3) != v.GetDim(3) ||
            k.GetDim(2) != v.GetDim(2) || k.GetDim(1) != v.GetDim(1) ||
            headDim != 128u || headNum != static_cast<uint64_t>(*pHeadNum) ||
            kvHeads == 0u || headNum % kvHeads != 0u) {
            return ge::GRAPH_FAILED;
        }
        qSeqlen = qValidRows;
        kSeqlen = kValidRows;
        qRowStride = headDim;
        kvRowStride = headDim;
        if (mixed) {
            // A3 (#145) lifted the single-batch and 147456-row limits of the
            // mixed path; keep only the 256-row q/k alignment A3 still checks.
            if (qSeqlen % 256 != 0 || kSeqlen % 256 != 0) {
                return ge::GRAPH_FAILED;
            }
        } else if (qSeqlen < kQTileRows) {
            // A3 blockRows_ = qSeq / 128 truncates tail rows; A5 qTileNum uses
            // the same floor division, so non-multiples of 128 run the whole
            // blocks and leave the tail output untouched. Require >= 1 tile.
            return ge::GRAPH_FAILED;
        }
        if (bnsdV16) {
            // A3 prepacked BNSD_V16 mixed path: headNum == 3, kvHeads == 1,
            // V is stored as 128x128 NZ tiles ([S/16,D/16,16,16]).
            if (headNum != 3u || kvHeads != 1u) {
                return ge::GRAPH_FAILED;
            }
            vTileNum = static_cast<uint32_t>(kSeqlen / kKvTile);
            layoutMode = LA_LAYOUT_BNSD_V16;
        }
    }

    // pre_tokens -> A3 windowLen: INT32_MAX means no tail mask; otherwise the
    // A3 online shapes carry w in [0, 256).
    const uint32_t w = hasWindow ? static_cast<uint32_t>(*pPreTokens) : 0u;
    if (hasWindow && (*pPreTokens < 0 || *pPreTokens >= 256)) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t headGroupSize = headNum / kvHeads;
    if (!FitsIndex(static_cast<int64_t>(headGroupSize))) {
        return ge::GRAPH_FAILED;
    }

    // A3 consumes k columns in whole 128 blocks only; the BNSD tail mask
    // removes inv columns from the back. Raw BSND masks exactly the padded
    // rows beyond kValidRows (A3 windowLen = Align256(kValidRows) - kValidRows).
    const uint32_t cols128 = static_cast<uint32_t>(kSeqlen / kQTileRows) * kQTileRows;
    if (cols128 == 0u) {
        return ge::GRAPH_FAILED;  // A3 would leave rows with an empty softmax
    }
    uint32_t visibleCols = 0u;
    if (bsnd) {
        visibleCols = static_cast<uint32_t>(kValidRows);
    } else {
        const uint32_t inv = mixed || qType == ge::DT_FLOAT16 ? InvFp16(w) : w;
        if (inv >= cols128) {
            return ge::GRAPH_FAILED;  // no visible column: A3 output is undefined
        }
        visibleCols = cols128 - inv;
    }

    const auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    const uint32_t aicNum = static_cast<uint32_t>(ascendcPlatform.GetCoreNumAic());
    if (aicNum == 0) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t qTileNum = qSeqlen / kQTileRows;
    const uint64_t taskNum = batch * headNum * qTileNum;
    if (!FitsIndex(static_cast<int64_t>(taskNum))) {
        return ge::GRAPH_FAILED;
    }

    NativeData native;
    native.batch = static_cast<uint32_t>(batch);
    native.headNum = static_cast<uint32_t>(headNum);
    native.kvHeads = static_cast<uint32_t>(kvHeads);
    native.headGroupSize = static_cast<uint32_t>(headGroupSize);
    native.headDim = static_cast<uint32_t>(headDim);
    native.qSeqlen = static_cast<uint32_t>(qSeqlen);
    native.kSeqlen = static_cast<uint32_t>(kSeqlen);
    native.scaleValue = *pScale;
    native.qTileNum = static_cast<uint32_t>(qTileNum);
    native.kvTile = kKvTile;
    native.kvLoops = (visibleCols + kKvTile - 1u) / kKvTile;
    native.taskNum = static_cast<uint32_t>(taskNum);
    native.usedCoreNum = static_cast<uint32_t>(taskNum < aicNum ? taskNum : aicNum);
    native.visibleCols = visibleCols;
    native.dtype = qType == ge::DT_BF16 ? LA_DTYPE_BF16 : LA_DTYPE_FP16;
    native.vDtype = vType == ge::DT_BF16 ? LA_DTYPE_BF16 : LA_DTYPE_FP16;
    native.outDtype = mixed || bsnd ? LA_OUT_BF16 : LA_OUT_FP32;
    native.tilingVersion = LA_TILING_VERSION;
    native.reserved0 = 0;
    native.reserved1 = 0;
    native.layoutMode = layoutMode;
    native.qValidRows = static_cast<uint32_t>(qValidRows);
    native.kValidRows = static_cast<uint32_t>(kValidRows);
    native.qRowStride = static_cast<uint32_t>(qRowStride);
    native.kvRowStride = static_cast<uint32_t>(kvRowStride);
    native.vTileNum = vTileNum;
    native.userWsBytes = 0;  // CV direct path: no GM staging on A5

    LaserAttentionArch35TilingData serialized;
    serialized.set_batch(native.batch);
    serialized.set_headNum(native.headNum);
    serialized.set_kvHeads(native.kvHeads);
    serialized.set_headGroupSize(native.headGroupSize);
    serialized.set_headDim(native.headDim);
    serialized.set_qSeqlen(native.qSeqlen);
    serialized.set_kSeqlen(native.kSeqlen);
    serialized.set_scaleValue(native.scaleValue);
    serialized.set_qTileNum(native.qTileNum);
    serialized.set_kvTile(native.kvTile);
    serialized.set_kvLoops(native.kvLoops);
    serialized.set_taskNum(native.taskNum);
    serialized.set_usedCoreNum(native.usedCoreNum);
    serialized.set_visibleCols(native.visibleCols);
    serialized.set_dtype(native.dtype);
    serialized.set_vDtype(native.vDtype);
    serialized.set_outDtype(native.outDtype);
    serialized.set_tilingVersion(native.tilingVersion);
    serialized.set_reserved0(native.reserved0);
    serialized.set_reserved1(native.reserved1);
    serialized.set_layoutMode(native.layoutMode);
    serialized.set_qValidRows(native.qValidRows);
    serialized.set_kValidRows(native.kValidRows);
    serialized.set_qRowStride(native.qRowStride);
    serialized.set_kvRowStride(native.kvRowStride);
    serialized.set_vTileNum(native.vTileNum);
    serialized.set_userWsBytes(native.userWsBytes);

    auto* raw = context->GetRawTilingData();
    if (raw == nullptr || serialized.GetDataSize() != sizeof(native) ||
        raw->GetCapacity() < serialized.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    serialized.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(serialized.GetDataSize());
    context->SetBlockDim(native.usedCoreNum);
    context->SetTilingKey(3510);

    auto* workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize()) +
                    native.userWsBytes;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling
