/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "register/op_impl_registry.h"
#include "tiling_base/error_log.h"

#include <cstdint>
#include <string>

namespace ops {

namespace {

constexpr int64_t kMaxConvKernelSize = 8;
constexpr int64_t kMaxNumValueHeads = 2048;

ge::graphStatus CheckRank(const gert::Shape &shape, size_t expectRank, const char *name)
{
    if (shape.GetDimNum() != expectRank) {
        OP_LOGE("FusedGdnConvQkvGate", "%s rank must be %zu, got %zu.", name, expectRank, shape.GetDimNum());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

}  // namespace

/**
 * Shape inference for FusedGdnConvQkvGate.
 *
 * Inputs:
 *   qkv:              [num_tokens, conv_dim]
 *   conv_weight:      [kernel_size, conv_dim]
 *   conv_cache:       [slots, cache_hist, cache_stride]
 *   cu_seqlens:       [num_seqs + 1]
 *   conv_read_indices/[num_seqs]
 *   conv_write_indices/[num_seqs]
 *   initial_state:    [num_seqs]
 *   a / b:            [num_tokens, num_value_heads]
 *   a_log / dt_bias:  [num_value_heads]
 * Outputs:
 *   q_out / k_out:    [num_tokens, key_dim]
 *   v_out:            [num_tokens, value_dim]
 *   g_out / beta_out: [num_tokens, num_value_heads]
 *   conv_cache_out:   same shape as conv_cache (in-place alias of conv_cache)
 */
static ge::graphStatus FusedGdnConvQkvGateInferShape(gert::InferShapeContext *context)
{
    const auto *qkvShape = context->GetInputShape(0);
    const auto *weightShape = context->GetInputShape(1);
    const auto *cacheShape = context->GetInputShape(2);
    const auto *cuShape = context->GetInputShape(3);
    const auto *riShape = context->GetInputShape(4);
    const auto *wiShape = context->GetInputShape(5);
    const auto *iniShape = context->GetInputShape(6);
    const auto *aShape = context->GetInputShape(7);
    const auto *bShape = context->GetInputShape(8);
    const auto *aLogShape = context->GetInputShape(9);
    const auto *dtBiasShape = context->GetInputShape(10);
    if (qkvShape == nullptr || weightShape == nullptr || cacheShape == nullptr || cuShape == nullptr ||
        riShape == nullptr || wiShape == nullptr || iniShape == nullptr || aShape == nullptr || bShape == nullptr ||
        aLogShape == nullptr || dtBiasShape == nullptr) {
        OP_LOGE("FusedGdnConvQkvGate", "Input shape is null.");
        return ge::GRAPH_FAILED;
    }

    const gert::Shape inQkvShape = *qkvShape;
    const gert::Shape inWeightShape = *weightShape;
    const gert::Shape inCacheShape = *cacheShape;
    const gert::Shape inCuShape = *cuShape;
    const gert::Shape inRiShape = *riShape;
    const gert::Shape inWiShape = *wiShape;
    const gert::Shape inIniShape = *iniShape;
    const gert::Shape inAShape = *aShape;
    const gert::Shape inBShape = *bShape;
    const gert::Shape inALogShape = *aLogShape;
    const gert::Shape inDtBiasShape = *dtBiasShape;

    const auto *attrs = context->GetAttrs();
    const int64_t *keyDimPtr = attrs != nullptr ? attrs->GetAttrPointer<int64_t>(0) : nullptr;
    const int64_t *valueDimPtr = attrs != nullptr ? attrs->GetAttrPointer<int64_t>(1) : nullptr;
    const int64_t *colOffsetPtr = attrs != nullptr ? attrs->GetAttrPointer<int64_t>(3) : nullptr;
    if (keyDimPtr == nullptr || valueDimPtr == nullptr) {
        OP_LOGE("FusedGdnConvQkvGate", "key_dim/value_dim attrs are required.");
        return ge::GRAPH_FAILED;
    }
    const int64_t keyDim = *keyDimPtr;
    const int64_t valueDim = *valueDimPtr;
    const int64_t cacheColOffset = colOffsetPtr != nullptr ? *colOffsetPtr : 0;
    if (keyDim < 1 || valueDim < 1) {
        OP_LOGE("FusedGdnConvQkvGate", "key_dim and value_dim must be positive, got %ld and %ld.", (long)keyDim,
            (long)valueDim);
        return ge::GRAPH_FAILED;
    }
    // Form 2*key_dim + value_dim only after proving the sum cannot overflow.
    if (keyDim > (INT64_MAX - valueDim) / 2) {
        OP_LOGE("FusedGdnConvQkvGate", "2*key_dim + value_dim overflows int64, key_dim=%ld, value_dim=%ld.",
            (long)keyDim, (long)valueDim);
        return ge::GRAPH_FAILED;
    }
    const int64_t convDim = 2 * keyDim + valueDim;

    if (CheckRank(inQkvShape, 2, "qkv") != ge::GRAPH_SUCCESS ||
        CheckRank(inWeightShape, 2, "conv_weight") != ge::GRAPH_SUCCESS ||
        CheckRank(inCacheShape, 3, "conv_cache") != ge::GRAPH_SUCCESS ||
        CheckRank(inCuShape, 1, "cu_seqlens") != ge::GRAPH_SUCCESS ||
        CheckRank(inRiShape, 1, "conv_read_indices") != ge::GRAPH_SUCCESS ||
        CheckRank(inWiShape, 1, "conv_write_indices") != ge::GRAPH_SUCCESS ||
        CheckRank(inIniShape, 1, "initial_state") != ge::GRAPH_SUCCESS ||
        CheckRank(inAShape, 2, "a") != ge::GRAPH_SUCCESS || CheckRank(inBShape, 2, "b") != ge::GRAPH_SUCCESS ||
        CheckRank(inALogShape, 1, "a_log") != ge::GRAPH_SUCCESS ||
        CheckRank(inDtBiasShape, 1, "dt_bias") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const int64_t numTokens = inQkvShape.GetDim(0);
    const int64_t numSeqs = inCuShape.GetDim(0) - 1;
    if (numSeqs < 0) {
        OP_LOGE("FusedGdnConvQkvGate", "cu_seqlens must have at least 1 element.");
        return ge::GRAPH_FAILED;
    }
    if (inWeightShape.GetDim(0) < 1 || inWeightShape.GetDim(0) > kMaxConvKernelSize) {
        OP_LOGE("FusedGdnConvQkvGate", "conv kernel size must be in [1, %ld], got %ld.",
            (long)kMaxConvKernelSize, (long)inWeightShape.GetDim(0));
        return ge::GRAPH_FAILED;
    }
    if (inWeightShape.GetDim(1) != convDim || inQkvShape.GetDim(1) != convDim) {
        OP_LOGE("FusedGdnConvQkvGate",
            "qkv/conv_weight last dim must equal 2*key_dim + value_dim = %ld, got qkv %ld, weight %ld.",
            (long)convDim, (long)inQkvShape.GetDim(1), (long)inWeightShape.GetDim(1));
        return ge::GRAPH_FAILED;
    }
    // kernel_size is already validated in [1, kMaxConvKernelSize], so the
    // subtraction form cannot underflow; the sum form could overflow.
    if (inWeightShape.GetDim(0) - 1 > inCacheShape.GetDim(1)) {
        OP_LOGE("FusedGdnConvQkvGate", "conv_cache dim1 (%ld) must be >= kernel_size - 1 (%ld).",
            (long)inCacheShape.GetDim(1), (long)(inWeightShape.GetDim(0) - 1));
        return ge::GRAPH_FAILED;
    }
    // cache_col_offset selects the cache column window; reject negative
    // offsets here, before any cache address math, and bound the window with
    // subtraction because the sum form can overflow int64.
    if (cacheColOffset < 0) {
        OP_LOGE("FusedGdnConvQkvGate", "cache_col_offset must be non-negative, got %ld.", (long)cacheColOffset);
        return ge::GRAPH_FAILED;
    }
    if (cacheColOffset > inCacheShape.GetDim(2) || convDim > inCacheShape.GetDim(2) - cacheColOffset) {
        OP_LOGE("FusedGdnConvQkvGate", "conv_cache dim2 (%ld) too small for cache_col_offset (%ld) + conv_dim (%ld).",
            (long)inCacheShape.GetDim(2), (long)cacheColOffset, (long)convDim);
        return ge::GRAPH_FAILED;
    }
    if (inRiShape.GetDim(0) != numSeqs || inWiShape.GetDim(0) != numSeqs || inIniShape.GetDim(0) != numSeqs) {
        OP_LOGE("FusedGdnConvQkvGate",
            "conv_read_indices/conv_write_indices/initial_state must have num_seqs = %ld elements.", (long)numSeqs);
        return ge::GRAPH_FAILED;
    }
    const int64_t numValueHeads = inAShape.GetDim(1);
    if (numValueHeads < 1 || numValueHeads > kMaxNumValueHeads) {
        OP_LOGE("FusedGdnConvQkvGate", "a.shape[1] (num_value_heads) must be in [1, %ld], got %ld.",
            (long)kMaxNumValueHeads, (long)numValueHeads);
        return ge::GRAPH_FAILED;
    }
    if (inAShape.GetDim(0) != numTokens || inBShape.GetDim(0) != numTokens || inBShape.GetDim(1) != numValueHeads) {
        OP_LOGE("FusedGdnConvQkvGate", "a/b must have shape [num_tokens, num_value_heads] = [%ld, %ld].",
            (long)numTokens, (long)numValueHeads);
        return ge::GRAPH_FAILED;
    }
    if (inALogShape.GetDim(0) != numValueHeads || inDtBiasShape.GetDim(0) != numValueHeads) {
        OP_LOGE("FusedGdnConvQkvGate", "a_log/dt_bias must have num_value_heads = %ld elements.",
            (long)numValueHeads);
        return ge::GRAPH_FAILED;
    }

    gert::Shape *qOut = context->GetOutputShape(0);
    gert::Shape *kOut = context->GetOutputShape(1);
    gert::Shape *vOut = context->GetOutputShape(2);
    gert::Shape *gOut = context->GetOutputShape(3);
    gert::Shape *betaOut = context->GetOutputShape(4);
    gert::Shape *cacheOut = context->GetOutputShape(5);
    if (qOut == nullptr || kOut == nullptr || vOut == nullptr || gOut == nullptr || betaOut == nullptr ||
        cacheOut == nullptr) {
        OP_LOGE("FusedGdnConvQkvGate", "Output shape is null.");
        return ge::GRAPH_FAILED;
    }

    qOut->SetDimNum(2);
    qOut->SetDim(0, numTokens);
    qOut->SetDim(1, keyDim);
    kOut->SetDimNum(2);
    kOut->SetDim(0, numTokens);
    kOut->SetDim(1, keyDim);
    vOut->SetDimNum(2);
    vOut->SetDim(0, numTokens);
    vOut->SetDim(1, valueDim);
    gOut->SetDimNum(2);
    gOut->SetDim(0, numTokens);
    gOut->SetDim(1, numValueHeads);
    betaOut->SetDimNum(2);
    betaOut->SetDim(0, numTokens);
    betaOut->SetDim(1, numValueHeads);
    *cacheOut = inCacheShape;

    return ge::GRAPH_SUCCESS;
}

// All six outputs share the qkv dtype (single-dtype kernel instantiation).
static ge::graphStatus FusedGdnConvQkvGateInferDType(gert::InferDataTypeContext *context)
{
    const auto *qkvDesc = context->GetInputDesc(0);
    if (qkvDesc == nullptr) {
        OP_LOGE("FusedGdnConvQkvGate", "qkv input desc is null.");
        return ge::GRAPH_FAILED;
    }
    const ge::DataType dtype = qkvDesc->GetDataType();
    for (uint32_t idx = 0; idx < 6; ++idx) {
        context->SetOutputDataType(idx, dtype);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedGdnConvQkvGate)
    .InferShape(FusedGdnConvQkvGateInferShape)
    .InferDataType(FusedGdnConvQkvGateInferDType);

}  // namespace ops
