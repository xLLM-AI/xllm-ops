/**
 * Ascend950 (arch35) native CV tiling for LaserAttention.
 *
 * Capability envelope mirrors what the A2/A3 host paths can actually produce
 * (see docs/design_a5_arch35.md section 6):
 *   - dense fp16 / bf16, uniform MHA or GQA (queryDim % keyDim == 0);
 *   - the A3 "mixed" form: bf16 Q/K + fp16 V -> bf16 attention_out, with the
 *     same A3 constraints (batch==1, q/kv rows %256, <=147456 rows);
 *   - pre_tokens tail masking with the A3 formulas (fp16/mixed remove
 *     (w>=128?128:0)+(256-w)%128 columns, bf16 removes exactly w columns);
 *   - atten_mask / alibi_mask / drop_mask / keep_prob are accepted and
 *     ignored, matching the A3 kernels, which never consume them on any
 *     host-reachable shape.
 * The A5 tiling key is 3510; the kernel reads the POD in
 * op_kernel/arch35/laser_attention_tiling.h directly from GM.
 */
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
constexpr int64_t kMaxMixedRows = 147456;

bool FitsU32(int64_t value)
{
    return value > 0 && static_cast<uint64_t>(value) <= std::numeric_limits<uint32_t>::max();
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
        if (!FitsU32(q.GetDim(i)) || !FitsU32(k.GetDim(i)) || !FitsU32(v.GetDim(i))) {
            return ge::GRAPH_FAILED;
        }
    }
    if (q.GetDim(3) != k.GetDim(3) || k.GetDim(3) != v.GetDim(3) ||
        k.GetDim(2) != v.GetDim(2) || k.GetDim(1) != v.GetDim(1)) {
        return ge::GRAPH_FAILED;
    }
    const auto* qDesc = context->GetInputDesc(0);
    const auto* kDesc = context->GetInputDesc(1);
    const auto* vDesc = context->GetInputDesc(2);
    if (qDesc == nullptr || kDesc == nullptr || vDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto qType = qDesc->GetDataType();
    const auto kType = kDesc->GetDataType();
    const auto vType = vDesc->GetDataType();
    // The two A3 shapes A5 replicates: all-same fp16/bf16, or bf16 Q/K +
    // fp16 V (mixed -> bf16 output). Anything else is unsupported.
    const bool uniform = (qType == ge::DT_FLOAT16 || qType == ge::DT_BF16) &&
                         qType == kType && qType == vType;
    const bool mixed = qType == ge::DT_BF16 && kType == ge::DT_BF16 && vType == ge::DT_FLOAT16;
    if (!uniform && !mixed) {
        return ge::GRAPH_FAILED;
    }

    const auto* pScale = context->GetAttrs()->GetAttrPointer<float>(0);
    const auto* pHeadNum = context->GetAttrs()->GetAttrPointer<int32_t>(1);
    const auto* pLayout = context->GetAttrs()->GetAttrPointer<char>(2);
    const auto* pKeepProb = context->GetAttrs()->GetAttrPointer<float>(3);
    const auto* pPreTokens = context->GetAttrs()->GetAttrPointer<int32_t>(4);
    if (pScale == nullptr || pHeadNum == nullptr || pLayout == nullptr ||
        pKeepProb == nullptr || pPreTokens == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (std::strcmp(pLayout, "BNSD") != 0 || *pHeadNum <= 0 ||
        static_cast<uint64_t>(*pHeadNum) != q.GetDim(1)) {
        return ge::GRAPH_FAILED;
    }
    // GQA per A3: queryDim % keyDim == 0, headGroupSize = queryDim / keyDim.
    if (k.GetDim(1) <= 0 || q.GetDim(1) % static_cast<uint64_t>(k.GetDim(1)) != 0) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t headGroupSize = q.GetDim(1) / static_cast<uint64_t>(k.GetDim(1));
    if (!FitsU32(static_cast<int64_t>(headGroupSize))) {
        return ge::GRAPH_FAILED;
    }

    // pre_tokens -> A3 windowLen: INT32_MAX means no tail mask; otherwise the
    // A3 online shapes carry w in [0, 256) (mixed check tiling.cpp:319; A5
    // applies the same envelope to the uniform shapes).
    const bool hasWindow = (*pPreTokens != kMaxToken);
    if (hasWindow && (*pPreTokens < 0 || *pPreTokens >= 256)) {
        return ge::GRAPH_FAILED;
    }
    // keep_prob is ignored on the A3 dense kernels but the A3 mixed path
    // enforces 1.0 (tiling.cpp:316); A5 mirrors that.
    if (mixed && *pKeepProb != 1.0f) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t batch = static_cast<uint64_t>(q.GetDim(0));
    const uint64_t headNum = static_cast<uint64_t>(q.GetDim(1));
    const uint64_t kvHeads = static_cast<uint64_t>(k.GetDim(1));
    const uint64_t qSeqlen = static_cast<uint64_t>(q.GetDim(2));
    const uint64_t kSeqlen = static_cast<uint64_t>(k.GetDim(2));
    const uint64_t headDim = static_cast<uint64_t>(q.GetDim(3));
    // A3 drops partial q blocks entirely (tail rows never written); A5 keeps
    // the stricter %128 contract on the uniform path and %256 on mixed.
    if (headDim != 128) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t w = hasWindow ? static_cast<uint32_t>(*pPreTokens) : 0u;
    if (mixed) {
        if (batch != 1 || qSeqlen % 256 != 0 || kSeqlen % 256 != 0 ||
            qSeqlen > static_cast<uint64_t>(kMaxMixedRows) ||
            kSeqlen > static_cast<uint64_t>(kMaxMixedRows)) {
            return ge::GRAPH_FAILED;
        }
    } else {
        if (qSeqlen % kQTileRows != 0) {
            return ge::GRAPH_FAILED;
        }
    }
    // A3 consumes k columns in whole 128 blocks only (blockCols = kSeq / 128);
    // the A3 tail mask then removes inv columns from the back.
    const uint32_t cols128 = static_cast<uint32_t>(kSeqlen / kQTileRows) * kQTileRows;
    if (cols128 == 0u) {
        return ge::GRAPH_FAILED;  // A3 would leave rows with an empty softmax
    }
    const uint32_t inv = mixed || qType == ge::DT_FLOAT16 ? InvFp16(w) : w;
    if (inv >= cols128) {
        return ge::GRAPH_FAILED;  // no visible column: A3 output is undefined
    }
    const uint32_t visibleCols = cols128 - inv;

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
    if (!FitsU32(static_cast<int64_t>(taskNum))) {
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
    native.outDtype = mixed ? LA_OUT_BF16 : LA_OUT_FP32;
    native.tilingVersion = LA_TILING_VERSION;
    native.reserved0 = 0;
    native.reserved1 = 0;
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
