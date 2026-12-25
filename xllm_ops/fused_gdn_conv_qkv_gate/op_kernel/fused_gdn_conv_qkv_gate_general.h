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
 * \file fused_gdn_conv_qkv_gate_general.h
 * \brief GENERAL 路径 v0.2（流式）：任务 = (序列内 token 分片 × 列块)，核间按 cursor % coreNum 认领。
 *        - 权重按列块整块 2D 搬入 UB 并 Cast 为 fp32 常驻；
 *        - 输入窗口 (hist + Tb) 行整块 2D 搬入 rawT，逐行 Cast 到 fp32 环形行缓冲（K 槽）做 K-tap 卷积；
 *        - SiLU 后每 8 行批量 Cast 到 outT 并一次 2D DataCopyPad 写出（块内跨 q/k/v 边界时自动拆段）；
 *        - 门控按 G 行批量向量化（ck==0 的片负责）；
 *        - conv_cache_out 由序列尾片的各列块各自写回本列切片（写回只用 rawT 尾 hist 行 + 清零尾行）；
 *        - 原地别名（readSlot==writeSlot）的序列退化为单核整条串行（先读前缀，最后写回），零 workspace。
 */
#ifndef FUSED_GDN_CONV_QKV_GATE_GENERAL_H_
#define FUSED_GDN_CONV_QKV_GATE_GENERAL_H_

#include "fused_gdn_conv_qkv_gate_kernel.h"

namespace FusedGdnConvQkvGateKernel {
using namespace AscendC;

template <typename T>
class KernelFusedGdnConvQkvGateGeneral : public KernelFusedGdnConvQkvGate<T> {
public:
    __aicore__ inline explicit KernelFusedGdnConvQkvGateGeneral(TPipe* pipe) : KernelFusedGdnConvQkvGate<T>(pipe) {}

    __aicore__ inline void Process()
    {
        const auto& tl = *this->tiling_;
        if (tl.total_tokens == 0 || tl.num_seqs == 0) {
            return;
        }
        const uint32_t coreIdx = GetBlockIdx();
        const uint32_t coreNum = GetBlockNum();
        const uint32_t C = tl.col_chunk;
        const uint32_t TT = tl.tokens_per_block;
        const uint32_t nChunks = (tl.conv_dim + C - 1u) / C;
        InitUbGen();
        uint32_t cursor = 0;
        for (uint32_t s = 0; s < tl.num_seqs; ++s) {
            const int32_t s0 = this->cuGm_.GetValue(s);
            const int32_t s1 = this->cuGm_.GetValue(s + 1);
            const int32_t L = s1 - s0;
            if (L <= 0) {
                continue;
            }
            const int32_t rSlot = this->riGm_.GetValue(s);
            const int32_t wSlot = this->wiGm_.GetValue(s);
            const bool ini = (this->iniGm_.GetValue(s) != 0);
            const int32_t rslot = (ini && rSlot >= 0) ? rSlot : -1;
            const bool aliased = (rslot >= 0 && rslot == wSlot);
            const uint32_t nTiles = (static_cast<uint32_t>(L) + TT - 1u) / TT;
            if (aliased) {
                if (cursor % coreNum == coreIdx) {
                    for (uint32_t ck = 0; ck < nChunks; ++ck) {
                        for (uint32_t ti = 0; ti < nTiles; ++ti) {
                            const int32_t t0 = s0 + static_cast<int32_t>(ti * TT);
                            const int32_t t1 = (t0 + static_cast<int32_t>(TT) < s1)
                                                   ? (t0 + static_cast<int32_t>(TT)) : s1;
                            ProcessTile(s0, s1, t0, t1, ck, rslot, wSlot);
                        }
                    }
                }
                ++cursor;
            } else {
                const uint32_t ntasks = nTiles * nChunks;
                for (uint32_t u = 0; u < ntasks; ++u, ++cursor) {
                    if (cursor % coreNum != coreIdx) {
                        continue;
                    }
                    const uint32_t ti = u / nChunks;
                    const uint32_t ck = u - ti * nChunks;
                    const int32_t t0 = s0 + static_cast<int32_t>(ti * TT);
                    const int32_t t1 = (t0 + static_cast<int32_t>(TT) < s1)
                                           ? (t0 + static_cast<int32_t>(TT)) : s1;
                    ProcessTile(s0, s1, t0, t1, ck, rslot, wSlot);
                }
            }
        }
    }

protected:
    __aicore__ inline uint32_t GateBatch() const
    {
        return (this->tiling_->num_value_heads <= 64u) ? 8u : 1u;
    }

    // 字节数 -> 向上取整到 256B（以 float 个数计：256B = 64 float）
    __aicore__ inline uint32_t Al64(uint32_t bytes) const
    {
        return ((bytes + 255u) / 256u) * 64u;
    }

    __aicore__ inline LocalTensor<T> AsT(const LocalTensor<float>& f)
    {
        if constexpr (IsSameType<T, float>::value) {
            return f;
        } else {
            return f.ReinterpretCast<T>();
        }
    }

    __aicore__ inline void ZeroLocalT(const LocalTensor<T>& buf, uint32_t n)
    {
        if constexpr (IsSameType<T, float>::value) {
            Duplicate(buf, 0.0f, n);
        } else {
            Duplicate(buf.template ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), n);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void InitUbGen()
    {
        const auto& tl = *this->tiling_;
        const uint32_t C = tl.col_chunk;
        const uint32_t K = tl.kernel_size;
        const uint32_t hist = tl.hist;
        const uint32_t TT = tl.tokens_per_block;
        const uint32_t Hv = tl.num_value_heads;
        const uint32_t G = GateBatch();
        const uint32_t db = static_cast<uint32_t>(sizeof(T));
        k_ = K;
        C_ = C;

        this->pipe_->InitBuffer(this->ub_, this->ubBytes_);
        LocalTensor<float> allF = this->ub_.template Get<float>();
        uint32_t off = 0;
        rawT_ = AsT(allF[off]); off += Al64((TT + hist) * C * db);
        wRaw_ = AsT(allF[off]); off += Al64(K * C * db);
        wF_ = allF[off]; off += Al64(K * C * 4u);
        ring_ = allF[off]; off += Al64(K * C * 4u);
        tmp1_ = allF[off]; off += Al64(C * 4u);
        tmp2_ = allF[off]; off += Al64(C * 4u);
        outT_ = AsT(allF[off]); off += Al64(8u * C * db);
        const uint32_t N = G * Hv;
        gA_ = allF[off]; off += Al64(N * 4u);
        gB_ = allF[off]; off += Al64(N * 4u);
        gC_ = allF[off]; off += Al64(N * 4u);
        dtb_ = allF[off]; off += Al64(N * 4u);
        alog_ = allF[off]; off += Al64(N * 4u);
        (void)off;

        // 预载 dt_bias / -exp(a_log)，并按 G 行复制成 N 长（整批向量运算，避免按 Hv 行偏移时地址不对齐）
        DataCopyExtParams cp{1, static_cast<uint32_t>(Hv * 4u), 0, 0, 0};
        DataCopyPadExtParams<float> padf{false, 0, 0, 0.0f};
        DataCopyPad(dtb_, this->dtbGm_, cp, padf);
        DataCopyPad(alog_, this->alogGm_, cp, padf);
        PipeBarrier<PIPE_ALL>();
        Exp(alog_, alog_, Hv);
        PipeBarrier<PIPE_V>();
        Muls(alog_, alog_, -1.0f, Hv);
        PipeBarrier<PIPE_ALL>();
        if (G > 1u) {
            for (uint32_t r = 1u; r < G; ++r) {
                for (uint32_t h = 0; h < Hv; ++h) {
                    dtb_.SetValue(r * Hv + h, dtb_.GetValue(h));
                    alog_.SetValue(r * Hv + h, alog_.GetValue(h));
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void LoadWeights(uint32_t c0, uint32_t cLen)
    {
        const auto& tl = *this->tiling_;
        const uint32_t cd = tl.conv_dim;
        const uint32_t K = tl.kernel_size;
        const uint32_t C = tl.col_chunk;
        const uint32_t db = static_cast<uint32_t>(sizeof(T));
        if constexpr (IsSameType<T, float>::value) {
            DataCopyExtParams cp{static_cast<uint16_t>(K), static_cast<uint32_t>(cLen * 4u),
                                 static_cast<uint32_t>((cd - cLen) * 4u), 0, 0};
            DataCopyPadExtParams<float> padf{false, 0, 0, 0.0f};
            DataCopyPad(wF_, this->wGm_[c0], cp, padf);
            PipeBarrier<PIPE_ALL>();
        } else {
            DataCopyExtParams cp{static_cast<uint16_t>(K), static_cast<uint32_t>(cLen * db),
                                 static_cast<uint32_t>((cd - cLen) * db), 0, 0};
            DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
            DataCopyPad(wRaw_, this->wGm_[c0], cp, pad);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t k = 0; k < K; ++k) {
                Cast(wF_[k * C], wRaw_[k * cLen], RoundMode::CAST_NONE, cLen);
            }
            PipeBarrier<PIPE_V>();
        }
    }

    // 把 (hist + Tb) 行输入窗口整块搬入 rawT_：
    //   首片：rows[0..hist) = 前缀（cache 读 or 零），rows[hist..hist+Tb) = qkv[seqStart..t1)
    //   其它：rows[0..hist+Tb) = qkv[t0-hist..t1)
    __aicore__ inline void LoadWindow(int32_t s0, int32_t t0, int32_t t1, uint32_t c0, uint32_t cLen,
                                      int32_t rslot, bool first)
    {
        const auto& tl = *this->tiling_;
        const uint32_t cd = tl.conv_dim;
        const uint32_t hist = tl.hist;
        const uint32_t db = static_cast<uint32_t>(sizeof(T));
        const uint32_t Tb = static_cast<uint32_t>(t1 - t0);
        DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
        if (first) {
            if (hist > 0) {
                if (rslot >= 0) {
                    const int64_t srcOff = static_cast<int64_t>(rslot) * tl.cache_hist * tl.cache_stride +
                                           tl.col_offset + c0;
                    DataCopyExtParams cp{static_cast<uint16_t>(hist), static_cast<uint32_t>(cLen * db),
                                         static_cast<uint32_t>((tl.cache_stride - cLen) * db), 0, 0};
                    DataCopyPad(rawT_, this->cacheGm_[srcOff], cp, pad);
                } else {
                    ZeroLocalT(rawT_, hist * cLen);
                }
            }
            {
                DataCopyExtParams cp{static_cast<uint16_t>(Tb), static_cast<uint32_t>(cLen * db),
                                     static_cast<uint32_t>((cd - cLen) * db), 0, 0};
                DataCopyPad(rawT_[hist * cLen], this->qkvGm_[static_cast<int64_t>(s0) * cd + c0], cp, pad);
            }
        } else {
            const uint32_t nRows = hist + Tb;
            DataCopyExtParams cp{static_cast<uint16_t>(nRows), static_cast<uint32_t>(cLen * db),
                                 static_cast<uint32_t>((cd - cLen) * db), 0, 0};
            DataCopyPad(rawT_, this->qkvGm_[static_cast<int64_t>(t0 - static_cast<int32_t>(hist)) * cd + c0], cp, pad);
        }
    }

    __aicore__ inline LocalTensor<float> RowF(uint32_t rowIdx, uint32_t cLen)
    {
        if constexpr (IsSameType<T, float>::value) {
            return rawT_[rowIdx * cLen];
        } else {
            return ring_[(rowIdx % k_) * C_];
        }
    }

    __aicore__ inline void WriteOutSeg(const GlobalTensor<T>& dst, uint32_t dstRow, int32_t tokStart,
                                       uint32_t dstCol, uint32_t srcOff, uint32_t nRows, uint32_t seg,
                                       uint32_t cLen)
    {
        const uint32_t db = static_cast<uint32_t>(sizeof(T));
        const uint32_t srcGapBytes = (cLen - seg) * db;
        const bool ok2d = (((srcOff * db) & 31u) == 0u) && ((srcGapBytes & 31u) == 0u) && (srcOff + seg <= cLen);
        if (ok2d) {
            DataCopyExtParams cp{static_cast<uint16_t>(nRows), static_cast<uint32_t>(seg * db),
                                 static_cast<uint32_t>(srcGapBytes >> 5),
                                 static_cast<uint32_t>((dstRow - seg) * db), 0};
            DataCopyPad(dst[static_cast<int64_t>(tokStart) * dstRow + dstCol], outT_[srcOff], cp);
        } else {
            for (uint32_t r = 0; r < nRows; ++r) {
                DataCopyExtParams cp{1, static_cast<uint32_t>(seg * db), 0, 0, 0};
                DataCopyPad(dst[static_cast<int64_t>(tokStart + static_cast<int32_t>(r)) * dstRow + dstCol],
                            outT_[r * cLen + srcOff], cp);
            }
        }
    }

    __aicore__ inline void FlushOut(int32_t tokStart, uint32_t nRows, uint32_t c0, uint32_t cLen)
    {
        const auto& tl = *this->tiling_;
        const uint32_t kd = tl.key_dim;
        const uint32_t kd2 = 2u * kd;
        const uint32_t vd = tl.value_dim;
        const uint32_t cd = tl.conv_dim;
        PipeBarrier<PIPE_ALL>();
        uint32_t off = 0;
        while (off < cLen) {
            const uint32_t col = c0 + off;
            if (col < kd) {
                const uint32_t seg = (kd - col < cLen - off) ? (kd - col) : (cLen - off);
                WriteOutSeg(this->qGm_, kd, tokStart, col, off, nRows, seg, cLen);
                off += seg;
            } else if (col < kd2) {
                const uint32_t seg = (kd2 - col < cLen - off) ? (kd2 - col) : (cLen - off);
                WriteOutSeg(this->kGm_, kd, tokStart, col - kd, off, nRows, seg, cLen);
                off += seg;
            } else {
                const uint32_t seg = (cd - col < cLen - off) ? (cd - col) : (cLen - off);
                WriteOutSeg(this->vGm_, vd, tokStart, col - kd2, off, nRows, seg, cLen);
                off += seg;
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void LoadFlatF32(const LocalTensor<float>& dstF, const GlobalTensor<T>& srcGm, uint32_t n)
    {
        const uint32_t db = static_cast<uint32_t>(sizeof(T));
        if constexpr (IsSameType<T, float>::value) {
            DataCopyExtParams cp{1, static_cast<uint32_t>(n * 4u), 0, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            DataCopyPad(dstF, srcGm, cp, pad);
            PipeBarrier<PIPE_ALL>();
        } else {
            DataCopyExtParams cp{1, static_cast<uint32_t>(n * db), 0, 0, 0};
            DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
            DataCopyPad(outT_, srcGm, cp, pad);
            PipeBarrier<PIPE_ALL>();
            Cast(dstF, outT_, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void StoreFlatF32(const GlobalTensor<T>& dstGm, const LocalTensor<float>& srcF, uint32_t n)
    {
        const uint32_t db = static_cast<uint32_t>(sizeof(T));
        if constexpr (IsSameType<T, float>::value) {
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams cp{1, static_cast<uint32_t>(n * 4u), 0, 0, 0};
            DataCopyPad(dstGm, srcF, cp);
            PipeBarrier<PIPE_ALL>();
        } else {
            Cast(outT_, srcF, RoundMode::CAST_RINT, n);
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams cp{1, static_cast<uint32_t>(n * db), 0, 0, 0};
            DataCopyPad(dstGm, outT_, cp);
            PipeBarrier<PIPE_ALL>();
        }
    }

    // 门控：g = -exp(a_log) * softplus(a + dt_bias)；beta = sigmoid(b)，按 G 行一批
    __aicore__ inline void DoGate(int32_t t0, uint32_t Tb)
    {
        const auto& tl = *this->tiling_;
        const uint32_t Hv = tl.num_value_heads;
        const uint32_t G = GateBatch();
        for (uint32_t r0 = 0; r0 < Tb; r0 += G) {
            const uint32_t g = (Tb - r0 < G) ? (Tb - r0) : G;
            const uint32_t N = g * Hv;
            const int64_t rowBase = static_cast<int64_t>(t0 + static_cast<int32_t>(r0)) * Hv;
            LoadFlatF32(gA_, this->aGm_[rowBase], N);
            Add(gA_, gA_, dtb_, N);
            PipeBarrier<PIPE_V>();
            Abs(gB_, gA_, N);
            PipeBarrier<PIPE_V>();
            Muls(gB_, gB_, -1.0f, N);
            PipeBarrier<PIPE_V>();
            Exp(gB_, gB_, N);
            PipeBarrier<PIPE_V>();
            Adds(gB_, gB_, 1.0f, N);
            PipeBarrier<PIPE_V>();
            Ln(gB_, gB_, N);
            PipeBarrier<PIPE_V>();
            Maxs(gC_, gA_, 0.0f, N);
            PipeBarrier<PIPE_V>();
            Add(gB_, gB_, gC_, N);
            PipeBarrier<PIPE_V>();
            Mul(gB_, gB_, alog_, N);
            PipeBarrier<PIPE_V>();
            StoreFlatF32(this->gGm_[rowBase], gB_, N);

            LoadFlatF32(gA_, this->bGm_[rowBase], N);
            Muls(gA_, gA_, -1.0f, N);
            PipeBarrier<PIPE_V>();
            Exp(gA_, gA_, N);
            PipeBarrier<PIPE_V>();
            Adds(gA_, gA_, 1.0f, N);
            PipeBarrier<PIPE_V>();
            Duplicate(gC_, 1.0f, N);
            PipeBarrier<PIPE_V>();
            Div(gB_, gC_, gA_, N);
            PipeBarrier<PIPE_V>();
            StoreFlatF32(this->betaGm_[rowBase], gB_, N);
        }
    }

    // 缓存写回本列切片：rows[0..hist) = rawT 尾 hist 行；rows[hist..cache_hist) = 0
    __aicore__ inline void WriteCacheSlice(uint32_t c0, uint32_t cLen, uint32_t Tb, int32_t wSlot)
    {
        const auto& tl = *this->tiling_;
        const uint32_t hist = tl.hist;
        const uint32_t ch = tl.cache_hist;
        const uint32_t stride = tl.cache_stride;
        const uint32_t db = static_cast<uint32_t>(sizeof(T));
        const int64_t slotBase = static_cast<int64_t>(wSlot) * ch * stride + tl.col_offset + c0;
        for (uint32_t h = 0; h < hist; ++h) {
            DataCopyExtParams cp{1, static_cast<uint32_t>(cLen * db), 0, 0, 0};
            DataCopyPad(this->cacheOutGm_[slotBase + static_cast<int64_t>(h) * stride],
                        rawT_[(Tb + h) * cLen], cp);
        }
        if (ch > hist) {
            LocalTensor<T> zbuf = AsT(tmp2_);
            ZeroLocalT(zbuf, cLen);
            for (uint32_t h = hist; h < ch; ++h) {
                DataCopyExtParams cp{1, static_cast<uint32_t>(cLen * db), 0, 0, 0};
                DataCopyPad(this->cacheOutGm_[slotBase + static_cast<int64_t>(h) * stride], zbuf, cp);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ProcessTile(int32_t s0, int32_t s1, int32_t t0, int32_t t1, uint32_t ck,
                                       int32_t rslot, int32_t wSlot)
    {
        const auto& tl = *this->tiling_;
        const uint32_t cd = tl.conv_dim;
        const uint32_t K = tl.kernel_size;
        const uint32_t hist = tl.hist;
        const uint32_t C = tl.col_chunk;
        const uint32_t c0 = ck * C;
        const uint32_t cLen = (c0 + C <= cd) ? C : (cd - c0);
        const uint32_t Tb = static_cast<uint32_t>(t1 - t0);
        const bool first = (t0 == s0);

        LoadWeights(c0, cLen);
        LoadWindow(s0, t0, t1, c0, cLen, rslot, first);
        PipeBarrier<PIPE_ALL>();

        if constexpr (!IsSameType<T, float>::value) {
            for (uint32_t r = 0; r < hist; ++r) {
                Cast(ring_[r * C], rawT_[r * cLen], RoundMode::CAST_NONE, cLen);
            }
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t i = 0; i < Tb; ++i) {
            const uint32_t wrow = i + hist;
            if constexpr (!IsSameType<T, float>::value) {
                Cast(ring_[(wrow % K) * C], rawT_[wrow * cLen], RoundMode::CAST_NONE, cLen);
                PipeBarrier<PIPE_V>();
            }
            Mul(tmp1_, RowF(i, cLen), wF_[0], cLen);
            PipeBarrier<PIPE_V>();
            for (uint32_t k = 1; k < K; ++k) {
                MulAddDst(tmp1_, RowF(i + k, cLen), wF_[k * C], cLen);
                PipeBarrier<PIPE_V>();
            }
            Muls(tmp2_, tmp1_, -1.0f, cLen);
            PipeBarrier<PIPE_V>();
            Exp(tmp2_, tmp2_, cLen);
            PipeBarrier<PIPE_V>();
            Adds(tmp2_, tmp2_, 1.0f, cLen);
            PipeBarrier<PIPE_V>();
            Div(tmp1_, tmp1_, tmp2_, cLen);
            PipeBarrier<PIPE_V>();
            const uint32_t orow = i & 7u;
            if constexpr (IsSameType<T, float>::value) {
                Adds(outT_[orow * cLen], tmp1_, 0.0f, cLen);
            } else {
                Cast(outT_[orow * cLen], tmp1_, RoundMode::CAST_RINT, cLen);
            }
            if (orow == 7u || i + 1u == Tb) {
                const uint32_t nRowsOut = orow + 1u;
                const int32_t tokStart = t0 + static_cast<int32_t>(i + 1u - nRowsOut);
                FlushOut(tokStart, nRowsOut, c0, cLen);
            }
        }
        if (ck == 0u && tl.compute_gate != 0u) {
            DoGate(t0, Tb);
        }
        if (t1 == s1 && wSlot >= 0) {
            WriteCacheSlice(c0, cLen, Tb, wSlot);
        }
    }

    LocalTensor<T> rawT_, wRaw_, outT_;
    LocalTensor<float> wF_, ring_, tmp1_, tmp2_, gA_, gB_, gC_, dtb_, alog_;
    uint32_t k_ = 0;
    uint32_t C_ = 0;
};

} // namespace FusedGdnConvQkvGateKernel
#endif // FUSED_GDN_CONV_QKV_GATE_GENERAL_H_