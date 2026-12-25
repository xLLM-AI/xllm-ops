/**
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_gdn_conv_qkv_gate_tiling.cpp
 * \brief tiling：参数校验 -> 路径选择（LATENCY / GENERAL）-> UB 预算定列块与 token 块 -> tilingKey。
 *
 * 路径判据（host 只能看到 shape/attr，看不到 cu_seqlens 数值）：
 *   LATENCY : total_tokens <= 64 && num_seqs <= aiv_num
 *   GENERAL : 其余全部情形（Prefill / 变长混批 / 宽通道）
 * UB 预算（fp32 4B，取保守 192KB 量级，ubSize 由 CompileInfo 实测）：
 *   v0.1.1 首编校正：固定 UB 预算 = min(ubSize - 32KB, 160KB)，与 kernel ubBytes_=160KB 同口径。
 *   kernel 实耗 float 数 = (Tb + hist + 3) * C + (C + 1) / 2 + 4 * AlignUp64(Hv)（acc/row/wRow/prefix/typed/scratchT + gate）。
 *   GENERAL：tokens_per_block ∈ {8,16,32}（取能在 C>=512 下装下的最大值），列块 C 从 conv_dim 起按 64 递减直至装下；
 *   LATENCY：tokens_per_block 固定 8，列块同样递减直至装下；并校验 C >= num_value_heads 与 Tb >= hist。
 * tilingKey = kernel_size * 1000 + dtype_key * 100 + path * 10 + compute_gate（8*3*2*2 = 96 键）
 */
#include "fused_gdn_conv_qkv_gate_tiling.h"
#include "fused_gdn_conv_qkv_gate_error_log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <cstdint>

namespace optiling {
namespace {
constexpr const char* OP_NAME = "FusedGdnConvQkvGate";

constexpr uint32_t DTYPE_KEY_FP16 = 1;
constexpr uint32_t DTYPE_KEY_FP32 = 2;
constexpr uint32_t DTYPE_KEY_BF16 = 3;

constexpr uint32_t PATH_GENERAL = 0;
constexpr uint32_t PATH_LATENCY = 1;

constexpr uint32_t FP32_LANES = 64;
constexpr uint32_t UB_RESERVED = 32768;  // 系统/对齐/标量余量（字节）
constexpr uint32_t LATENCY_MAX_TOKENS = 64;
constexpr uint32_t LATENCY_SEQ_TILE = 8;
constexpr uint32_t GENERAL_MAX_BLOCK = 4096;
constexpr uint32_t MAX_KERNEL = 8;
constexpr uint32_t LATENCY_MAX_SEQ_TILE = 8;
constexpr uint32_t KERNEL_UB_BYTES = 160 * 1024;  // 与 kernel ubBytes_ 一致

constexpr size_t IN_QKV = 0, IN_W = 1, IN_CACHE = 2, IN_CU = 3, IN_RI = 4, IN_WI = 5, IN_INI = 6;
constexpr size_t IN_A = 7, IN_B = 8, IN_ALOG = 9, IN_DTB = 10;
constexpr size_t OUT_Q = 0, OUT_K = 1, OUT_V = 2, OUT_G = 3, OUT_BETA = 4, OUT_CACHE = 5;
constexpr size_t ATTR_KEY = 0, ATTR_VAL = 1, ATTR_GATE = 2, ATTR_OFF = 3;

inline uint64_t CeilDivU64(uint64_t x, uint64_t y)
{
    return y == 0 ? x : (x + y - 1) / y;
}

inline uint32_t AlignDown64(uint32_t x)
{
    return static_cast<uint32_t>((x / FP32_LANES) * FP32_LANES);
}

inline uint32_t AlignUp64(uint32_t x)
{
    return static_cast<uint32_t>(CeilDivU64(x, FP32_LANES) * FP32_LANES);
}

bool GetDtypeInfo(ge::DataType dt, uint32_t& dtypeKey, uint32_t& dtypeBytes)
{
    switch (dt) {
        case ge::DT_FLOAT16: dtypeKey = DTYPE_KEY_FP16; dtypeBytes = 2; return true;
        case ge::DT_FLOAT:   dtypeKey = DTYPE_KEY_FP32; dtypeBytes = 4; return true;
        case ge::DT_BF16:    dtypeKey = DTYPE_KEY_BF16; dtypeBytes = 2; return true;
        default: return false;
    }
}

bool ShapeIs2D(const gert::StorageShape* s) { return s != nullptr && s->GetStorageShape().GetDimNum() == 2; }

ge::graphStatus Fail(ge::graphStatus st, gert::TilingContext* context, const char* msg)
{
    OP_LOGE(OP_NAME, "%s", msg);
    return st;
}

ge::graphStatus Tiling4FusedGdnConvQkvGate(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    auto compileInfo = context->GetCompileInfo<FusedGdnConvQkvGateCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    const uint32_t aivNum = compileInfo->totalCoreNum;
    const uint64_t ubSize = compileInfo->totalUbSize;

    // ---------- 1. 取输入 ----------
    const gert::StorageShape* qkvS = context->GetInputShape(IN_QKV);
    const gert::StorageShape* wS = context->GetInputShape(IN_W);
    const gert::StorageShape* cacheS = context->GetInputShape(IN_CACHE);
    const gert::StorageShape* cuS = context->GetInputShape(IN_CU);
    const gert::StorageShape* riS = context->GetInputShape(IN_RI);
    const gert::StorageShape* wiS = context->GetInputShape(IN_WI);
    const gert::StorageShape* iniS = context->GetInputShape(IN_INI);
    const gert::StorageShape* aS = context->GetInputShape(IN_A);
    const gert::StorageShape* bS = context->GetInputShape(IN_B);
    const gert::StorageShape* alogS = context->GetInputShape(IN_ALOG);
    const gert::StorageShape* dtbS = context->GetInputShape(IN_DTB);
    OP_CHECK_NULL_WITH_CONTEXT(context, qkvS);
    OP_CHECK_NULL_WITH_CONTEXT(context, wS);
    OP_CHECK_NULL_WITH_CONTEXT(context, cacheS);
    OP_CHECK_NULL_WITH_CONTEXT(context, cuS);
    OP_CHECK_NULL_WITH_CONTEXT(context, aS);
    OP_CHECK_NULL_WITH_CONTEXT(context, alogS);

    // ---------- 2. 属性 / dtype 校验 ----------
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* keyDimP = attrs->GetAttrPointer<int64_t>(ATTR_KEY);
    const int64_t* valDimP = attrs->GetAttrPointer<int64_t>(ATTR_VAL);
    const bool* gateP = attrs->GetAttrPointer<bool>(ATTR_GATE);
    const int64_t* offP = attrs->GetAttrPointer<int64_t>(ATTR_OFF);
    OP_CHECK_NULL_WITH_CONTEXT(context, keyDimP);
    OP_CHECK_NULL_WITH_CONTEXT(context, valDimP);
    if (*keyDimP <= 0 || *valDimP <= 0) {
        return Fail(ge::GRAPH_FAILED, context, "key_dim/value_dim must be positive.");
    }
    const int64_t keyDim = *keyDimP;
    const int64_t valDim = *valDimP;
    const bool computeGate = (gateP == nullptr) ? true : *gateP;
    const int64_t colOffset = (offP == nullptr) ? 0 : *offP;

    uint32_t dtypeKey = 0, dtypeBytes = 0;
    const ge::DataType qkvDt = context->GetInputDesc(IN_QKV)->GetDataType();
    if (!GetDtypeInfo(qkvDt, dtypeKey, dtypeBytes)) {
        return Fail(ge::GRAPH_FAILED, context, "qkv dtype must be FLOAT16/FLOAT32/BFLOAT16.");
    }
    const ge::DataType i32 = ge::DT_INT32;
    if (context->GetInputDesc(IN_W)->GetDataType() != qkvDt || context->GetInputDesc(IN_CACHE)->GetDataType() != qkvDt ||
        context->GetInputDesc(IN_A)->GetDataType() != qkvDt || context->GetInputDesc(IN_B)->GetDataType() != qkvDt) {
        return Fail(ge::GRAPH_FAILED, context, "conv_weight/conv_cache/a/b dtype must equal qkv dtype.");
    }
    if (context->GetInputDesc(IN_CU)->GetDataType() != i32 || context->GetInputDesc(IN_RI)->GetDataType() != i32 ||
        context->GetInputDesc(IN_WI)->GetDataType() != i32 || context->GetInputDesc(IN_INI)->GetDataType() != ge::DT_BOOL ||
        context->GetInputDesc(IN_ALOG)->GetDataType() != ge::DT_FLOAT || context->GetInputDesc(IN_DTB)->GetDataType() != ge::DT_FLOAT) {
        return Fail(ge::GRAPH_FAILED, context, "cu_seqlens/indices/initial_state/a_log/dt_bias dtype mismatch.");
    }

    // ---------- 3. rank / shape 校验 ----------
    if (!ShapeIs2D(qkvS) || !ShapeIs2D(wS) || cacheS->GetStorageShape().GetDimNum() != 3 ||
        cuS->GetStorageShape().GetDimNum() != 1 || !ShapeIs2D(aS) || !ShapeIs2D(bS) ||
        alogS->GetStorageShape().GetDimNum() != 1 || dtbS->GetStorageShape().GetDimNum() != 1) {
        return Fail(ge::GRAPH_FAILED, context, "input rank mismatch (qkv/weight/a/b 2D; cache 3D; cu/alog/dtb 1D).");
    }
    const int64_t totalTokens = qkvS->GetStorageShape().GetDim(0);
    const int64_t convDim = qkvS->GetStorageShape().GetDim(1);
    const int64_t kernelSize = wS->GetStorageShape().GetDim(0);
    const int64_t cacheSlots = cacheS->GetStorageShape().GetDim(0);
    const int64_t cacheHist = cacheS->GetStorageShape().GetDim(1);
    const int64_t cacheStride = cacheS->GetStorageShape().GetDim(2);
    const int64_t numSeqs = cuS->GetStorageShape().GetDim(0) - 1;
    const int64_t numVHeads = aS->GetStorageShape().GetDim(1);

    if (convDim != 2 * keyDim + valDim || wS->GetStorageShape().GetDim(1) != convDim) {
        return Fail(ge::GRAPH_FAILED, context, "conv_dim != 2*key_dim + value_dim or conv_weight tail mismatch.");
    }
    if (kernelSize < 1 || kernelSize > MAX_KERNEL) {
        return Fail(ge::GRAPH_FAILED, context, "kernel_size must be in [1, 8].");
    }
    if (cacheHist < kernelSize - 1) {
        return Fail(ge::GRAPH_FAILED, context, "cache_hist must be >= kernel_size - 1.");
    }
    if (colOffset < 0 || colOffset + convDim > cacheStride) {
        return Fail(ge::GRAPH_FAILED, context, "cache_col_offset + conv_dim must be <= cache_stride.");
    }
    if (numSeqs < 0 || aS->GetStorageShape().GetDim(0) != totalTokens || bS->GetStorageShape().GetDim(0) != totalTokens ||
        bS->GetStorageShape().GetDim(1) != numVHeads || alogS->GetStorageShape().GetDim(0) != numVHeads ||
        dtbS->GetStorageShape().GetDim(0) != numVHeads ||
        riS->GetStorageShape().GetDim(0) != numSeqs || wiS->GetStorageShape().GetDim(0) != numSeqs ||
        iniS->GetStorageShape().GetDim(0) != numSeqs) {
        return Fail(ge::GRAPH_FAILED, context, "num_seqs/num_value_heads consistency check failed.");
    }

    // ---------- 4. 路径选择 ----------
    const bool empty = (totalTokens == 0 || numSeqs == 0);
    uint32_t path = PATH_GENERAL;
    // v0.2.1：LATENCY 只留给单 token/序列的 decode 形态；多 token 小批（MTP w4、varlen 短序列等）
    // 走 GENERAL 流式（核间按 (token 分片 x 列块) 并行，已过 66 例精度与 general 档性能），
    // 避免 v0.1 LATENCY 逐行逐 tap 串行搬载导致 mtp_b4_w4 / mtp_b16_w4 仅 13.77x / 17.81x。
    if (!empty && totalTokens <= LATENCY_MAX_TOKENS && numSeqs <= aivNum && totalTokens <= numSeqs) {
        path = PATH_LATENCY;
    }
    if (keyDim > GENERAL_MAX_BLOCK || valDim > GENERAL_MAX_BLOCK || convDim > 2 * GENERAL_MAX_BLOCK) {
        return Fail(ge::GRAPH_FAILED, context, "key_dim/value_dim exceed supported range.");
    }

    // ---------- 5. UB 预算：GENERAL 走 v0.2 流式（新公式）；LATENCY 保留 v0.1 公式 ----------
    const uint32_t K = static_cast<uint32_t>(kernelSize);
    const uint32_t hist = K - 1;
    const uint32_t cd = static_cast<uint32_t>(convDim);
    const uint32_t hvU = static_cast<uint32_t>(numVHeads);
    if (numVHeads <= 0 || numVHeads > GENERAL_MAX_BLOCK) {
        return Fail(ge::GRAPH_FAILED, context, "num_value_heads must be in [1, 4096].");
    }
    const uint64_t ubBudget64 = (ubSize > UB_RESERVED) ? (ubSize - UB_RESERVED) : 0;
    const uint32_t ubBudget = static_cast<uint32_t>((ubBudget64 < KERNEL_UB_BYTES) ? ubBudget64 : KERNEL_UB_BYTES);
    if (ubBudget / 4u < FP32_LANES * 8u) {
        return Fail(ge::GRAPH_FAILED, context, "UB size too small (Atlas 800T A3 AIV UB 192KB required).");
    }
    const uint32_t hvAlign = AlignUp64(hvU);
    const uint32_t ubFloats = ubBudget / 4u;
    const uint32_t db = dtypeBytes;
    const uint32_t gateBatch = (hvU <= 64u) ? 8u : 1u;
    auto Al256 = [](uint64_t x) -> uint64_t { return (x + 255ull) / 256ull * 256ull; };
    auto GenBytes = [K, hist, hvU, hvAlign, gateBatch, &Al256](uint32_t tt, uint32_t c, uint32_t dbytes) -> uint64_t {
        const uint64_t cc = c;
        uint64_t b = 0;
        b += Al256(static_cast<uint64_t>(tt + hist) * cc * dbytes);   // rawT
        b += Al256(static_cast<uint64_t>(K) * cc * dbytes);           // wRaw
        b += Al256(static_cast<uint64_t>(K) * cc * 4u);               // wF
        b += Al256(static_cast<uint64_t>(K) * cc * 4u);               // ring
        b += Al256(cc * 4u);                                          // tmp1
        b += Al256(cc * 4u);                                          // tmp2
        b += Al256(8ull * cc * dbytes);                               // outT
        b += Al256(static_cast<uint64_t>(gateBatch) * hvU * 4u);      // gA
        b += Al256(static_cast<uint64_t>(gateBatch) * hvU * 4u);      // gB
        b += Al256(static_cast<uint64_t>(gateBatch) * hvU * 4u);      // gC
        b += Al256(static_cast<uint64_t>(gateBatch) * hvU * 4u);      // dtb (tiled to gateBatch rows)
        b += Al256(static_cast<uint64_t>(gateBatch) * hvU * 4u);      // alog (tiled to gateBatch rows)
        return b;
    };
    uint32_t tokensPerBlock = 0;
    uint32_t colChunk = 0;
    if (path == PATH_LATENCY) {
        auto UbFloats = [hist, hvAlign](uint32_t tb, uint32_t c) -> uint64_t {
            return static_cast<uint64_t>(tb + hist + 3u) * c + static_cast<uint64_t>(c + 1u) / 2u + 4ull * hvAlign;
        };
        tokensPerBlock = LATENCY_SEQ_TILE;  // 单核按 <=8 token 分片处理整条序列
        colChunk = cd;
        while (UbFloats(tokensPerBlock, colChunk) > ubFloats) {
            if (colChunk <= FP32_LANES) {
                return Fail(ge::GRAPH_FAILED, context, "UB budget too small for LATENCY path (chunk=64).");
            }
            colChunk = AlignDown64(colChunk - FP32_LANES);
        }
        if (tokensPerBlock < hist) {
            return Fail(ge::GRAPH_FAILED, context, "tokens_per_block < hist (in-place prefix reader safety).");
        }
        if (colChunk < hvU) {
            return Fail(ge::GRAPH_FAILED, context, "col_chunk < num_value_heads (gate scratch reuse).");
        }
    } else {
        // v0.2 GENERAL：优先取能整除 key_dim/value_dim 的大列块（块边界落在 q/k/v 段内），
        // 再在 UB 预算内取最大的 token 分片（32/16/8）。
        const uint32_t kCands[6] = {2048u, 1024u, 512u, 256u, 128u, 64u};
        const uint32_t kTTs[3] = {32u, 16u, 8u};
        for (int pass = 0; pass < 2 && colChunk == 0; ++pass) {
            for (int ci = 0; ci < 6; ++ci) {
                const uint32_t c = kCands[ci];
                if (c > cd || c < hvU) {
                    continue;
                }
                if (pass == 0 && ((keyDim % static_cast<int64_t>(c)) != 0 || (valDim % static_cast<int64_t>(c)) != 0)) {
                    continue;
                }
                for (int ti = 0; ti < 3; ++ti) {
                    const uint32_t tt = kTTs[ti];
                    if (tt < hist) {
                        continue;
                    }
                    if (GenBytes(tt, c, db) <= static_cast<uint64_t>(ubBudget)) {
                        colChunk = c;
                        tokensPerBlock = tt;
                        break;
                    }
                }
                if (colChunk != 0) {
                    break;
                }
            }
        }
        if (colChunk == 0 || tokensPerBlock == 0) {
            return Fail(ge::GRAPH_FAILED, context, "UB budget too small for GENERAL path (v0.2 streaming).");
        }
        if (colChunk < hvU) {
            return Fail(ge::GRAPH_FAILED, context, "col_chunk < num_value_heads (gate scratch reuse).");
        }
    }

    // ---------- 6. 写 TilingData ----------
    FusedGdnConvQkvGateTilingData tiling;
    tiling.set_total_tokens(static_cast<uint32_t>(totalTokens));
    tiling.set_num_seqs(static_cast<uint32_t>(numSeqs));
    tiling.set_key_dim(static_cast<uint32_t>(keyDim));
    tiling.set_value_dim(static_cast<uint32_t>(valDim));
    tiling.set_conv_dim(cd);
    tiling.set_num_value_heads(static_cast<uint32_t>(numVHeads));
    tiling.set_kernel_size(K);
    tiling.set_hist(hist);
    tiling.set_cache_hist(static_cast<uint32_t>(cacheHist));
    tiling.set_cache_stride(static_cast<uint32_t>(cacheStride));
    tiling.set_col_offset(static_cast<uint32_t>(colOffset));
    tiling.set_num_cache_slots(static_cast<uint32_t>(cacheSlots));
    tiling.set_aiv_num(aivNum);
    tiling.set_path(path);
    tiling.set_col_chunk(colChunk);
    tiling.set_tokens_per_block(tokensPerBlock);
    tiling.set_dtype_key(dtypeKey);
    tiling.set_compute_gate(computeGate ? 1u : 0u);

    // ---------- 7. blockDim / tilingKey ----------
    uint32_t blockDim = 1;
    if (empty) {
        blockDim = 1;
    } else if (path == PATH_LATENCY) {
        blockDim = (static_cast<uint32_t>(numSeqs) < aivNum) ? static_cast<uint32_t>(numSeqs) : aivNum;
    } else {
        blockDim = aivNum;  // v0.2：核数固定 aivNum，核内按 (cursor % coreNum) 认领 (token 分片 x 列块) 任务
        if (blockDim == 0) { blockDim = 1; }
    }
    const uint64_t tilingKey = static_cast<uint64_t>(K) * 1000u + static_cast<uint64_t>(dtypeKey) * 100u +
                               static_cast<uint64_t>(path) * 10u + (computeGate ? 1u : 0u);

    context->SetBlockDim(blockDim);
    context->SetTilingKey(tilingKey);
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetRawTilingData());
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = 0;  // 零用户 HBM workspace

    OP_LOGI(OP_NAME,
            "tiling: T=%ld S=%ld kd=%ld vd=%ld cd=%u K=%u hist=%u ch=%u stride=%u off=%ld slots=%ld Hv=%ld "
            "path=%u C=%u Tb=%u dtypeKey=%u gate=%d blockDim=%u tilingKey=%lu ub=%lu",
            totalTokens, numSeqs, keyDim, valDim, cd, K, hist, cacheHist, cacheStride, colOffset,
            cacheSlots, numVHeads, path, colChunk, tokensPerBlock, dtypeKey, computeGate ? 1 : 0,
            blockDim, tilingKey, ubSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4FusedGdnConvQkvGate(gert::TilingParseContext* context)
{
    OP_LOGI(context, "TilingPrepare4FusedGdnConvQkvGate running.");
    auto compileInfo = context->GetCompiledInfo<FusedGdnConvQkvGateCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    compileInfo->vecCoreNum = compileInfo->totalCoreNum;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->totalUbSize);
    OP_LOGI(context, "Prepare: coreNum=%u vecCoreNum=%u ubSize=%lu", compileInfo->totalCoreNum,
            compileInfo->vecCoreNum, compileInfo->totalUbSize);
    return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_OPTILING(FusedGdnConvQkvGate)
    .Tiling(Tiling4FusedGdnConvQkvGate)
    .TilingParse<FusedGdnConvQkvGateCompileInfo>(TilingPrepare4FusedGdnConvQkvGate);
} // namespace optiling