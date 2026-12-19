#define CAUSAL_CONV1D_SKIP_TPL_REGISTRATION
#include <algorithm>
#include "register/op_impl_registry.h"
#include "tiling_base/error_log.h"
#include "../../causal_conv1d/op_host/causal_conv1d_tiling.h"
#include "../../causal_conv1d/op_host/causal_conv1d_tiling_utils.h"
#include "../../causal_conv1d/op_host/causal_conv1d_tiling_planner.h"
#include "../op_kernel/fused_gdn_conv_qkv_gate_tiling_data.h"

namespace optiling {

inline ge::graphStatus GetFusedGdnPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, uint32_t& coreNum)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        return ge::GRAPH_FAILED;
    }
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize == 0) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FusedGdnConvQkvGateTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape* qkvShape = context->GetInputShape(0);
    const gert::StorageShape* weightShape = context->GetInputShape(1);
    const gert::StorageShape* cacheShape = context->GetInputShape(2);
    const gert::StorageShape* cuShape = context->GetInputShape(3);
    const gert::StorageShape* aShape = context->GetInputShape(7);
    if (qkvShape == nullptr || weightShape == nullptr || cacheShape == nullptr || cuShape == nullptr ||
        aShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t* keyDim = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* valueDim = attrs->GetAttrPointer<int64_t>(1);
    const bool* computeGate = attrs->GetAttrPointer<bool>(2);
    const int64_t* cacheColOffset = attrs->GetAttrPointer<int64_t>(3);
    if (keyDim == nullptr || valueDim == nullptr || computeGate == nullptr || cacheColOffset == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const int64_t numTokens = qkvShape->GetShape().GetDim(0);
    const int64_t convDim = qkvShape->GetShape().GetDim(1);
    const int64_t kernelSize = weightShape->GetShape().GetDim(0);
    const int64_t numCacheSlots = cacheShape->GetShape().GetDim(0);
    const int64_t cacheHist = cacheShape->GetShape().GetDim(1);
    const int64_t cacheStride = cacheShape->GetShape().GetDim(2);
    const int64_t numSeqs = cuShape->GetShape().GetDim(0) - 1;
    const int64_t numValueHeads = aShape->GetShape().GetDim(1);
    if (numTokens < 0 || convDim <= 0 || kernelSize <= 0 || kernelSize > 8 || numSeqs < 0 ||
        numValueHeads <= 0 || *keyDim <= 0 || *valueDim <= 0 || *cacheColOffset < 0 ||
        2 * (*keyDim) + *valueDim != convDim ||
        *cacheColOffset + convDim > cacheStride || cacheHist < kernelSize - 1) {
        return ge::GRAPH_FAILED;
    }

    FusedGdnConvQkvGateTilingData data{};
    int64_t workspaceSize = 0;
    data.dim = convDim;
    data.kernelSize = kernelSize;
    data.hist = kernelSize - 1;
    data.numCacheSlots = numCacheSlots;
    data.cacheHist = cacheHist;
    data.cacheStride = cacheStride;
    data.cacheColOffset = *cacheColOffset;
    data.batch = numSeqs;
    data.numTokens = numTokens;
    data.keyDim = *keyDim;
    data.valueDim = *valueDim;
    data.numValueHeads = numValueHeads;
    data.computeGate = *computeGate ? 1 : 0;
    data.mode = 0;
    data.optRunMode = 0;
    data.optFnPlan = 0;

    const gert::CompileTimeTensorDesc* qkvDesc = context->GetInputDesc(0);
    const ge::DataType qkvDtype = (qkvDesc != nullptr) ? qkvDesc->GetDataType() : ge::DT_FLOAT;
    const bool fastDtype = (qkvDtype == ge::DT_BF16) || (qkvDtype == ge::DT_FLOAT16);
    const int64_t typicalSlots = (2 * numSeqs > 32) ? (2 * numSeqs) : 32;
    const bool fastShape = fastDtype && kernelSize == 4 && cacheHist == 3 && *computeGate &&
                           (convDim == 4096 || convDim == 8192) &&
                           ((*keyDim) % 32 == 0) && ((*valueDim) % 32 == 0) &&
                           (numValueHeads <= 64) && (numCacheSlots == typicalSlots) &&
                           numTokens > 0 && numSeqs > 0;
    if (fastShape) {
        uint64_t ubSize = 0;
        uint32_t coreNum = 0;
        if (GetFusedGdnPlatformInfo(context, ubSize, coreNum) == ge::GRAPH_SUCCESS) {
            CausalConv1dTilingData& ct = data.causal;
            ct.dim = convDim;
            ct.cuSeqlen = numTokens;
            ct.seqLen = 0;
            ct.inputMode = 0;
            ct.width = kernelSize;
            ct.stateLen = cacheHist;
            ct.numCacheLines = numCacheSlots;
            ct.batch = numSeqs;
            ct.activationMode = 1;
            ct.padSlotId = -1;
            ct.hasBias = 0;
            ct.packedQDim = *keyDim;
            ct.packedKDim = *keyDim;
            ct.packedVDim = *valueDim;
            ct.packedHeadDim = 0;
            ct.hasNumAcceptedTokens = 0;
            ct.hasCacheIndices = 1;
            ct.hasInitialStateMode = 1;
            ct.hasInitStateWorkspace = 0;
            ct.hasExplicitTokenSeqRanges = 0;
            ct.explicitTokenSeqRangeCount = 0;
            const bool useUpdate = (numTokens == numSeqs) || (numTokens == 4 * numSeqs);
            if (useUpdate) {
                causal_conv1d_host::DimTileChoice choice =
                    causal_conv1d_host::ChooseCanonicalUpdateBaseDimChoice(context, numSeqs, convDim, coreNum);
                if (choice.baseDim > 0 && choice.baseDimCnt > 0 && choice.gridSize > 0) {
                    ct.baseDim = choice.baseDim;
                    ct.baseDimCnt = choice.baseDimCnt;
                    const int64_t grid = choice.gridSize;
                    const int64_t cores = static_cast<int64_t>(coreNum);
                    data.blockDim = static_cast<uint32_t>((grid < cores) ? grid : cores);
                    data.baseDim = ct.baseDim;
                    data.baseDimCnt = ct.baseDimCnt;
                    data.optRunMode = CAUSAL_CONV1D_TPL_RUN_MODE_UPDATE;
                    data.optFnPlan = CAUSAL_CONV1D_TPL_FN_PLAN_INVALID;
                    data.mode = 1;
                }
            } else {
                causal_conv1d_host::FnHostPlan plan =
                    causal_conv1d_host::ChooseFnHostPlan(context, ct, ubSize, coreNum);
                if (plan.caseKind != causal_conv1d_host::FN_TILING_CASE_INVALID &&
                    plan.baseDimChoice.baseDim > 0 && plan.baseDimChoice.baseDimCnt > 0 &&
                    plan.tokenBlockChoice.enabled && plan.tokenBlockChoice.tokenBlockSize > 0 &&
                    plan.tokenBlockChoice.tokenBlockCnt > 0 && plan.tokenBlockChoice.gridSize > 0 &&
                    plan.tokenCoreMapping.blockDim > 0) {
                    ct.baseDim = plan.baseDimChoice.baseDim;
                    ct.baseDimCnt = plan.baseDimChoice.baseDimCnt;
                    ct.tokenBlockSize = plan.tokenBlockChoice.tokenBlockSize;
                    ct.tokenBlockCnt = plan.tokenBlockChoice.tokenBlockCnt;
                    const int64_t grid = plan.tokenBlockChoice.gridSize;
                    const int64_t mapped =
                        (plan.tokenCoreMapping.blockDim < grid) ? plan.tokenCoreMapping.blockDim : grid;
                    const int64_t cores = static_cast<int64_t>(coreNum);
                    data.blockDim = static_cast<uint32_t>((mapped < cores) ? mapped : cores);
                    data.baseDim = ct.baseDim;
                    data.baseDimCnt = ct.baseDimCnt;
                    data.optRunMode = CAUSAL_CONV1D_TPL_RUN_MODE_FN;
                    data.optFnPlan = (plan.executionPlan == FN_EXECUTION_PLAN_CUTBS)
                                         ? CAUSAL_CONV1D_TPL_FN_PLAN_CUTBS
                                         : CAUSAL_CONV1D_TPL_FN_PLAN_CUTBSD;
                    data.mode = 1;
                    ct.hasInitStateWorkspace = 1;
                    // SetFusedGdn/prefetch place the snapshot after
                    // GetBlockNum()*INIT_STATE_SYNCALL_NEED_SIZE*sizeof(int32_t) sync bytes.
                    workspaceSize = causal_conv1d_host::ASCENDC_RESERVED_WORKSPACE_SIZE +
                                    static_cast<int64_t>(data.blockDim) * 32 +
                                    numCacheSlots * cacheHist * cacheStride * static_cast<int64_t>(2);
                }
            }
        }
    }
    if (data.mode == 0) {
        data.baseDim = 512;
        data.baseDimCnt = (convDim + data.baseDim - 1) / data.baseDim;
        const int64_t grid = numSeqs * data.baseDimCnt;
        data.blockDim = (grid <= 0) ? 1 : ((grid < 64) ? grid : 64);
    }

    auto raw = context->GetRawTilingData();
    if (raw == nullptr) {
        return ge::GRAPH_FAILED;
    }
    raw->SetDataSize(sizeof(FusedGdnConvQkvGateTilingData));
    memcpy(raw->GetData(), &data, sizeof(FusedGdnConvQkvGateTilingData));
    context->SetBlockDim(data.blockDim);
    if (data.mode == 1 && data.optRunMode == CAUSAL_CONV1D_TPL_RUN_MODE_FN) {
        if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    context->GetWorkspaceSizes(1)[0] = static_cast<size_t>(workspaceSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedGdnConvQkvGate)
    .Tiling(FusedGdnConvQkvGateTilingFunc)
    .TilingParse<causal_conv1d_host::CausalConv1dCompileInfo>(TilingParseForCausalConv1d);

} // namespace optiling
