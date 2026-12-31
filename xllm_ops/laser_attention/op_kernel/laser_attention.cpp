/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * MindIE is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */
#include "kernel_operator.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/laser_attention_fusion_helper.h"
#else
#include "lib/matmul_intf.h"
#include "CubeForward.h"
#include "VectorForward.h"
#endif

#if defined(ORIG_DTYPE_ATTENTION_OUT) && ORIG_DTYPE_ATTENTION_OUT == DT_BF16 && ORIG_DTYPE_VALUE == DT_BF16
#define LASER_ATTENTION_RAW_BSND
#define LASER_ATTENTION_MIXED_QK
#elif defined(ORIG_DTYPE_QUERY) && defined(ORIG_DTYPE_VALUE) && \
    ORIG_DTYPE_QUERY == DT_BF16 && ORIG_DTYPE_VALUE == DT_FLOAT16
#define LASER_ATTENTION_MIXED_QK
#endif

#include "CubeForward.h"
#include "VectorForward.h"
#ifdef LASER_ATTENTION_RAW_BSND
#include "prepare_bsnd.h"
#endif

using namespace AscendC;

extern "C" __global__ __aicore__ void laser_attention(
    __gm__ uint8_t * __restrict__ q_gm,
    __gm__ uint8_t * __restrict__ k_gm,
    __gm__ uint8_t * __restrict__ v_gm,
    __gm__ uint8_t * __restrict__ atten_mask_gm,
    __gm__ uint8_t *__restrict__ alibi_mask_gm, // ???
    __gm__ uint8_t * __restrict__ drop_mask_gm, // ？？？
    __gm__ uint8_t * __restrict__ softmax_log_max_sum_gm,
    __gm__ uint8_t * __restrict__ attention_out_gm,
    __gm__ uint8_t *__restrict__ workspace,
    __gm__ uint8_t *__restrict__ tiling_para_gm)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    // Ascend950 (arch35) native CV path; the A2/A3 body below is compiled
    // only for the legacy arch and stays byte-identical.
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (TILING_KEY_IS(3510)) {
        KERNEL_TASK_TYPE(3510, KERNEL_TYPE_MIX_AIC_1_2);
        AscendC::InitSocState();
        SetSysWorkspace(workspace);
        const auto* tilingDataPtr = reinterpret_cast<const __gm__
            ops::laser_attention::arch35::LaserAttentionArch35TilingData*>(tiling_para_gm);
        if ASCEND_IS_AIC {
            ops::laser_attention::arch35::CallLaserAttentionArch35Aic<DTYPE_QUERY, DTYPE_VALUE>(
                q_gm, k_gm, v_gm, tilingDataPtr);
        }
        if ASCEND_IS_AIV {
            ops::laser_attention::arch35::CallLaserAttentionArch35Aiv<DTYPE_VALUE, DTYPE_ATTENTION_OUT>(
                attention_out_gm, softmax_log_max_sum_gm, tilingDataPtr);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    return;
#else
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__)
    // Every supported tiling key synchronizes one Cube with two Vector cores.
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif
    GET_TILING_DATA(tiling_data_in, tiling_para_gm);
    const LaserAttentionTilingData* __restrict tiling_data = &tiling_data_in;
    SetSysWorkspace(workspace);
    __gm__ uint8_t* user = GetUserWorkspace(workspace);

    int32_t y = tiling_data->coreNumPerGroup;
    int32_t f = tiling_data->coreGroupNum;
    int32_t b = tiling_data->batchSize;
    int32_t n = tiling_data->headNum;
    int32_t s1 = tiling_data->qSeqLength;
    int32_t s2 = tiling_data->kSeqLength;
    int32_t d = tiling_data->headDim;
    int32_t g = tiling_data->headGroupSize;
    int32_t qkTriangle = tiling_data->isTriangle; // 需要换成bool值
    int32_t sparseMode = tiling_data->sparseMode; // sparseMode: 0:dense, 1:sparse
    int32_t windowLen = tiling_data->windowLen; // sparse场景下，滑动窗口的长度
    bool isHighPrecision = true;
    int32_t maskSeqLength = tiling_data->maskSeqLength; // attention mask 的 length
    float scale = tiling_data->scale;
    auto aicNum = y * f;

    // 尽量限制在192kb以下
    __gm__ float * __restrict__ gm_attention_out = (__gm__ float *__restrict__)attention_out_gm; // cube最后的输出
    __gm__ float* __restrict__ softmax_log_max_sum = (__gm__ float *__restrict__)softmax_log_max_sum_gm; // cube最后的输出

    // 第i个core的rowsum_diag地址 = 起始地址 + core_index * 128 *128* 2 * 2
    __gm__ float * __restrict__ gm_rowmax_diag = (__gm__ float *__restrict__)user;  // 128*128*2 * 2 * aicNum;
    __gm__ float * __restrict__ gm_rowsum_diag =
        (__gm__ float *__restrict__)(gm_rowmax_diag + 256 * 128 * 2 * MAX_SWITCH_TIME * aicNum);
    __gm__ uint8_t * __restrict__ score_gm =
        (__gm__ uint8_t *__restrict__)(gm_rowsum_diag + 256 * 128 * 2 * MAX_SWITCH_TIME* aicNum);

#ifdef LASER_ATTENTION_MIXED_QK
    if (!TILING_KEY_IS(2) && !TILING_KEY_IS(3)) {
        return;
    }
    auto compact = tiling_data->compactMode != 0;
    const bool pairedScores = g == 3 && d == 128 && s1 % 256 == 0 && !qkTriangle && !sparseMode;
    gm_attention_out = reinterpret_cast<__gm__ float *>(
        score_gm + static_cast<int64_t>(aicNum) * 128 * 128 * 32 * 2 * sizeof(float));

#ifdef LASER_ATTENTION_RAW_BSND
    const int32_t validRows = tiling_data->bsndOutputRows;
    const int32_t kvHeads = n / g;
    const int64_t qBytes = static_cast<int64_t>(b) * n * s1 * d * sizeof(uint16_t);
    const int64_t kvBytes = static_cast<int64_t>(b) * kvHeads * s2 * d * sizeof(uint16_t);
    // Leave the QK/PV workspace at the same addresses as the prepacked path.
    auto prepared = reinterpret_cast<__gm__ uint8_t*>(gm_attention_out) + 2 * qBytes;
    // One power-of-two correction on K preserves the QK product scale.
    const bool directQuery = n <= UINT16_MAX / 128;
    auto keys = directQuery ? prepared : prepared + qBytes;
#ifdef __DAV_C220_VEC__
    if (!directQuery) {
        LaserInput::Prepare<false>(q_gm, prepared, b, n, validRows, s1);
    }
    // The fallback already scales Q by 1/256 during preparation.
    const float keyScale = directQuery ? tiling_data->bsndQkScale : tiling_data->bsndQkScale * 256.0f;
    LaserInput::Prepare<false>(k_gm, keys, b, kvHeads, s2 - windowLen, s2, keyScale);
    LaserInput::Prepare<true>(v_gm, keys + kvBytes, b, kvHeads, s2 - windowLen, s2);
#endif
    AscendC::SyncAll<false>();
    if (!directQuery) {
        q_gm = prepared;
    }
    k_gm = keys;
    v_gm = keys + kvBytes;
#endif

#ifdef __DAV_C220_CUBE__
    CUBE_FORWARD_ONLINE::CubeForward<bfloat16_t, false, half, true> op;
    op.Init(q_gm, k_gm, v_gm, score_gm, score_gm, gm_attention_out, gm_rowsum_diag, gm_rowmax_diag, softmax_log_max_sum,
        y, f, b, n, s1, s2, d, g, qkTriangle, sparseMode, windowLen, attention_out_gm);
    if (compact) {
        op.EnableCompactDiagonal(pairedScores);
    }
    op.SetPackedValue(tiling_data->compactMode == 2);
#ifdef LASER_ATTENTION_RAW_BSND
    op.SetBsndOutput(validRows);
#endif
    op.Run();
#elif __DAV_C220_VEC__
    VectorForward<half, false, half> op;
    op.Init(q_gm, k_gm, v_gm, atten_mask_gm, score_gm, score_gm, gm_attention_out, softmax_log_max_sum, gm_rowsum_diag,
        gm_rowmax_diag, s1, s2, n, b, y, qkTriangle, 0, maskSeqLength, scale, windowLen, true);
    op.SetHighPrecision(true);
    if (compact) {
        op.EnableCompactDiagonal(pairedScores);
    }
#ifdef LASER_ATTENTION_RAW_BSND
    op.SetBsndOutput();
#endif
    op.Run();
#endif
#else
    // Keep scores and probabilities separate: QK is FP32; PV keeps the input
    // dtype.
    const int64_t scoreElements =
        int64_t(aicNum) * (TILING_KEY_IS(1) ? 8 : 64) * 128 * 128 * 2;
    __gm__ uint8_t* probability_gm =
        TILING_KEY_IS(1) ? score_gm + scoreElements * sizeof(float) : score_gm;

#ifdef __DAV_C220_CUBE__
    if (TILING_KEY_IS(1)) {
      CUBE_FORWARD_ONLINE::CubeForward<bfloat16_t, true, float> op;
      op.Init(q_gm,
              k_gm,
              v_gm,
              score_gm,
              probability_gm,
              gm_attention_out,
              gm_rowsum_diag,
              gm_rowmax_diag,
              softmax_log_max_sum,
              y,
              f,
              b,
              n,
              s1,
              s2,
              d,
              g,
              qkTriangle,
              sparseMode,
              windowLen);
      op.Run();
    } else if (TILING_KEY_IS(0)) {
      CUBE_FORWARD_ONLINE::CubeForward<half, false, half> op;
      op.Init(q_gm,
              k_gm,
              v_gm,
              score_gm,
              probability_gm,
              gm_attention_out,
              gm_rowsum_diag,
              gm_rowmax_diag,
              softmax_log_max_sum,
              y,
              f,
              b,
              n,
              s1,
              s2,
              d,
              g,
              qkTriangle,
              sparseMode,
              windowLen);
      op.Run();
    }
#elif __DAV_C220_VEC__
    if (TILING_KEY_IS(1)) {
      VectorForward<bfloat16_t, true, float> op;
      op.Init(q_gm,
              k_gm,
              v_gm,
              atten_mask_gm,
              score_gm,
              probability_gm,
              gm_attention_out,
              softmax_log_max_sum,
              gm_rowsum_diag,
              gm_rowmax_diag,
              s1,
              s2,
              n,
              b,
              y,
              qkTriangle,
              windowLen / BASE_BLOCK_SIDE_LEN,
              maskSeqLength,
              scale,
              windowLen);
      op.Run();
    } else if (TILING_KEY_IS(0)) {
      VectorForward<half, false, half> op;
      op.Init(q_gm,
              k_gm,
              v_gm,
              atten_mask_gm,
              score_gm,
              probability_gm,
              gm_attention_out,
              softmax_log_max_sum,
              gm_rowsum_diag,
              gm_rowmax_diag,
              s1,
              s2,
              n,
              b,
              y,
              qkTriangle,
              windowLen / BASE_BLOCK_SIDE_LEN,
              maskSeqLength,
              scale,
              windowLen);
      op.Run();
    }
#endif
#endif
#endif  // __NPU_ARCH__ == 3510
}
