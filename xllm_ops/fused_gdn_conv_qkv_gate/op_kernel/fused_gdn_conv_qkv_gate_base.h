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
 * \file fused_gdn_conv_qkv_gate_base.h
 * \brief 公共：dtype 特性、TilingData 视图、行级 DataCopyPad 封装、UB 预算辅助。
 *        v0.1.1（2026-12-18 首编校正）：LoadRowToF32/StoreF32AsRow 改为调用方传入独立 T 型 staging 区
 *        （scratchT_），消除与 fp32 目标的叠写；新增 ZeroTypedLocal（UB 内清零）。
 */
#ifndef FUSED_GDN_CONV_QKV_GATE_BASE_H_
#define FUSED_GDN_CONV_QKV_GATE_BASE_H_

#include "kernel_operator.h"

namespace FusedGdnConvQkvGateKernel {
using namespace AscendC;

constexpr uint32_t FP32_LANES = 64;      // 64 × 4B = 256B = 1 repeat
constexpr uint32_t LAT_TILE = 8;         // LATENCY 单次 token 分片上限
constexpr uint32_t MAX_K = 8;

template <typename T>
struct DtypeTraits {
    static constexpr bool isBf16 = false;
    static constexpr bool isFp16 = false;
};

template <>
struct DtypeTraits<bfloat16_t> {
    static constexpr bool isBf16 = true;
    static constexpr bool isFp16 = false;
};

template <>
struct DtypeTraits<half> {
    static constexpr bool isBf16 = false;
    static constexpr bool isFp16 = true;
};

template <>
struct DtypeTraits<float> {
    static constexpr bool isBf16 = false;
    static constexpr bool isFp16 = false;
};

// TilingData 镜像（与 op_host/fused_gdn_conv_qkv_gate_tiling.h 字段顺序严格一致）
struct TilingDataView {
    uint32_t total_tokens;
    uint32_t num_seqs;
    uint32_t key_dim;
    uint32_t value_dim;
    uint32_t conv_dim;
    uint32_t num_value_heads;
    uint32_t kernel_size;
    uint32_t hist;
    uint32_t cache_hist;
    uint32_t cache_stride;
    uint32_t col_offset;
    uint32_t num_cache_slots;
    uint32_t aiv_num;
    uint32_t path;
    uint32_t col_chunk;
    uint32_t tokens_per_block;
    uint32_t dtype_key;
    uint32_t compute_gate;
};

template <typename T>
class GateCopyRow {
public:
    __aicore__ inline GateCopyRow() {}

    // 从 GM 行首（任意地址/任意元素数，非 32B 对齐时由 DataCopyPad 硬件补齐）读 len 个 T 到 UB 的 scratch，
    // 随后 Cast 到 fp32（fp32 输入直接 DataCopyPad 到 dstF32）。
    // 首编校正：16bit 路径不再把 dstF32 前段重解释为 T（2B 读 / 4B 写同址存在覆写风险），
    // 改由调用方提供独立 T 型 staging 区 scratch（容量 >= len 个 T）。
    __aicore__ inline void LoadRowToF32(const LocalTensor<float>& dstF32, const GlobalTensor<T>& src, uint32_t len,
                                        const LocalTensor<T>& scratch)
    {
        if constexpr (DtypeTraits<T>::isBf16 || DtypeTraits<T>::isFp16) {
            DataCopyExtParams cp{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
            DataCopyPad(scratch, src, cp, pad);
            PipeBarrier<PIPE_ALL>();
            Cast(dstF32, scratch, RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();
        } else {
            DataCopyExtParams cp{1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            DataCopyPad(dstF32, src, cp, pad);
        }
    }

    // fp32 行 Cast 成 T（写入独立 scratch）后写回 GM（任意元素数）。
    __aicore__ inline void StoreF32AsRow(const GlobalTensor<T>& dst, const LocalTensor<float>& srcF32, uint32_t len,
                                         const LocalTensor<T>& scratch)
    {
        if constexpr (DtypeTraits<T>::isBf16 || DtypeTraits<T>::isFp16) {
            Cast(scratch, srcF32, RoundMode::CAST_RINT, len);
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams cp{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
            DataCopyPad(dst, scratch, cp);
        } else {
            DataCopyExtParams cp{1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
            DataCopyPad(dst, srcF32, cp);
        }
    }

    // dtype 原值行直拷（不经 fp32 往返）：GM -> UB(dtype) -> GM，用于 conv_cache_out 写回与清零。
    __aicore__ inline void CopyTypedRow(const GlobalTensor<T>& dst, const LocalTensor<T>& buf, uint32_t len)
    {
        DataCopyExtParams cp{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst, buf, cp);
    }

    __aicore__ inline void LoadTypedRow(const LocalTensor<T>& buf, const GlobalTensor<T>& src, uint32_t len)
    {
        DataCopyExtParams cp{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(buf, src, cp, pad);
    }

    // 在 UB 内把 buf 前 len 个 T 清零（不写 GM）。首编校正：新增，供零前缀写回/尾行清零复用。
    __aicore__ inline void ZeroTypedLocal(const LocalTensor<T>& buf, uint32_t len)
    {
        if constexpr (DtypeTraits<T>::isBf16) {
            Duplicate(buf.template ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), len);
        } else if constexpr (DtypeTraits<T>::isFp16) {
            Duplicate(buf.template ReinterpretCast<half>(), static_cast<half>(0), len);
        } else {
            Duplicate(buf, 0.0f, len);
        }
        PipeBarrier<PIPE_ALL>();
    }

    // 清零 dtype 行（写 cache 多余尾行）：在 UB 里 Duplicate 0 后写出。
    __aicore__ inline void ZeroTypedRow(const GlobalTensor<T>& dst, const LocalTensor<T>& buf, uint32_t len)
    {
        ZeroTypedLocal(buf, len);
        DataCopyExtParams cp{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst, buf, cp);
    }
};

// 设备侧块枚举器：按 (序列, 块内偏移) 枚举；各核扫描同一 cu_seqlens（GM INT32）得到一致的块编号。
struct BlockCursor {
    int32_t seqId;
    int32_t seqStart;
    int32_t seqEnd;
    int32_t tStart;
    int32_t tEnd;
    int32_t blockIdx;
    bool IsLastOfSeq() const { return tEnd >= seqEnd; }
    bool IsFirstOfSeq() const { return tStart == seqStart; }
};

} // namespace FusedGdnConvQkvGateKernel
#endif // FUSED_GDN_CONV_QKV_GATE_BASE_H_