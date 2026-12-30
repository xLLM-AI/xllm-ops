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
 * \file fused_gdn_conv_qkv_gate_kernel.h
 * \brief GENERAL 路径：token 并行（块枚举）+ 行内列分块 C；含门控子程序与缓存写回。
 *
 * v0.1（骨架，正确性优先）：每个输出行、每个 tap 独立 LoadRowToF32 → Mul → Add（fp32 累加），
 *   逐步走通精度链路；v0.2 再启用行复用 / TQue 双缓冲 / 权重常驻（见设计文档 §6.4）。
 * 数值契约：全部累加与非线性在 fp32 域；输出一次 Cast；conv_cache_out 写回为 dtype 原值位透传。
 */
#ifndef FUSED_GDN_CONV_QKV_GATE_KERNEL_H_
#define FUSED_GDN_CONV_QKV_GATE_KERNEL_H_

#include "fused_gdn_conv_qkv_gate_base.h"

namespace FusedGdnConvQkvGateKernel {
using namespace AscendC;

template <typename T>
class KernelFusedGdnConvQkvGate {
public:
    __aicore__ inline KernelFusedGdnConvQkvGate(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR qkv, GM_ADDR convWeight, GM_ADDR convCache, GM_ADDR cuSeqlens,
                                GM_ADDR convReadIndices, GM_ADDR convWriteIndices, GM_ADDR initialState,
                                GM_ADDR a, GM_ADDR b, GM_ADDR aLog, GM_ADDR dtBias,
                                GM_ADDR qOut, GM_ADDR kOut, GM_ADDR vOut, GM_ADDR gOut, GM_ADDR betaOut,
                                GM_ADDR convCacheOut, GM_ADDR workspace, GM_ADDR tiling)
    {
        (void)workspace;
        tiling_ = (__gm__ const TilingDataView*)tiling;
        qkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qkv));
        wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(convWeight));
        cacheGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(convCache));
        cuGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cuSeqlens));
        riGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(convReadIndices));
        wiGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(convWriteIndices));
        iniGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(initialState));
        aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(a));
        bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(b));
        alogGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aLog));
        dtbGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dtBias));
        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qOut));
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kOut));
        vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vOut));
        gGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gOut));
        betaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(betaOut));
        cacheOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(convCacheOut));
    }

    __aicore__ inline void Process()
    {
        const uint32_t tokT = tiling_->total_tokens;
        const uint32_t S = tiling_->num_seqs;
        if (tokT == 0 || S == 0) {
            return;
        }
        const uint32_t coreIdx = GetBlockIdx();
        const uint32_t coreNum = GetBlockNum();
        const uint32_t tb = tiling_->tokens_per_block;

        // 第一遍：统计总块数（各核一致）
        uint32_t totalBlocks = 0;
        for (uint32_t s = 0; s < S; ++s) {
            int32_t s0 = cuGm_.GetValue(s);
            int32_t s1 = cuGm_.GetValue(s + 1);
            if (s1 > s0) {
                totalBlocks += static_cast<uint32_t>((s1 - s0 + static_cast<int32_t>(tb) - 1) / static_cast<int32_t>(tb));
            }
        }
        if (totalBlocks == 0) {
            return;
        }
        const uint32_t blkLo = coreIdx * totalBlocks / coreNum;
        const uint32_t blkHi = (coreIdx + 1) * totalBlocks / coreNum;
        if (blkLo >= blkHi) {
            return;
        }
        InitUb();
        // 第二遍：枚举块并处理落入 [blkLo, blkHi) 的块
        uint32_t gb = 0;
        for (uint32_t s = 0; s < S; ++s) {
            int32_t s0 = cuGm_.GetValue(s);
            int32_t s1 = cuGm_.GetValue(s + 1);
            int32_t len = s1 - s0;
            if (len <= 0) {
                continue;
            }
            for (int32_t t0 = s0; t0 < s1; t0 += static_cast<int32_t>(tb)) {
                if (gb >= blkLo && gb < blkHi) {
                    int32_t t1 = (t0 + static_cast<int32_t>(tb) < s1) ? (t0 + static_cast<int32_t>(tb)) : s1;
                    ProcessBlock(static_cast<int32_t>(s), s0, s1, t0, t1);
                }
                ++gb;
                if (gb >= blkHi) {
                    return;
                }
            }
        }
    }

protected:
    // UB 布局（fp32 元素池，静态切片；总预算 <= ubBytes_=160KB，由 host tiling 的 col_chunk/tokens_per_block 按同一公式保证）：
    //   accBuf   : Tb 行 × C
    //   rowBuf   : 1 行 × C（输入行 fp32；门控 beta 复用前 Hv 个 float，host 保证 C >= Hv）
    //   wRowBuf  : 1 行 × C（权重行 fp32；门控 gb 复用前 Hv 个 float）
    //   prefixBuf: hist 行 × C（仅首块且读缓存时需要）
    //   gateBuf  : 4 × AlignUp64(Hv)（x、t、aLog、dtBias 小向量）
    //   typedBuf : C 个 float 槽（承载 <= C 个 T 的输出/缓存行 raw 区）
    //   scratchT : (C+1)/2 个 float 槽（承载 C 个 T 的读 staging 区，首编校正）
    __aicore__ inline void InitUb()
    {
        const uint32_t C = tiling_->col_chunk;
        const uint32_t tb = tiling_->tokens_per_block;
        const uint32_t hist = tiling_->hist;
        accElems_ = tb * C;
        rowElems_ = C;
        wElems_ = C;
        prefElems_ = hist * C;
        hvAlign_ = (tiling_->num_value_heads + 63u) / 64u * 64u;
        scratchElems_ = (C + 1u) / 2u;  // 首编校正：T 型 staging 区（C 个 2B 元素占 C/2 个 float 槽）

        pipe_->InitBuffer(ub_, ubBytes_);  // 单一 UB 缓冲，手工切片（v0.1；v0.2 切 TQue 双缓冲）
        LocalTensor<float> all = ub_.Get<float>();
        uint32_t off = 0;
        accBuf_ = all[off]; off += accElems_;
        rowBuf_ = all[off]; off += rowElems_;
        wRowBuf_ = all[off]; off += wElems_;
        prefixBuf_ = all[off]; off += prefElems_;
        gateBuf_ = all[off]; off += 4 * hvAlign_;
        typedBuf_ = all[off]; off += C;             // float 槽位承载 T 型 raw 区（C 个 T <= 2C 字节 <= C 个 float）
        scratchT_ = all[off]; off += scratchElems_; // T 型 staging 区（LoadRowToF32/StoreF32AsRow 专用）
        (void)off;
        (void)gateBuf_;
    }

    __aicore__ inline void LoadRowF32(const LocalTensor<float>& dst, const GlobalTensor<T>& src, uint32_t len)
    {
        copier_.LoadRowToF32(dst, src, len, scratchT_.ReinterpretCast<T>());
    }

    __aicore__ inline void ProcessBlock(int32_t s, int32_t seqStart, int32_t seqEnd, int32_t tStart, int32_t tEnd)
    {
        const uint32_t cd = tiling_->conv_dim;
        const uint32_t K = tiling_->kernel_size;
        const uint32_t hist = tiling_->hist;
        const uint32_t C = tiling_->col_chunk;
        const int32_t Tb = tEnd - tStart;
        const int32_t readSlot = riGm_.GetValue(s);
        const int32_t writeSlot = wiGm_.GetValue(s);
        const uint8_t ini = iniGm_.GetValue(s);
        const int32_t rslot = (ini != 0 && readSlot >= 0) ? readSlot : -1;

        for (uint32_t c0 = 0; c0 < cd; c0 += C) {
            const uint32_t cLen = (c0 + C <= cd) ? C : (cd - c0);
            // 1) acc 清零
            Duplicate(accBuf_, 0.0f, static_cast<uint32_t>(Tb) * cLen);
            PipeBarrier<PIPE_ALL>();

            // 2) 前缀（仅当 hist>0 且 rslot>=0 且块起点 < 序列起点+hist，即首块需要前缀）
            const bool needPrefix = (hist > 0 && rslot >= 0 && (tStart - seqStart) < static_cast<int32_t>(hist));
            if (needPrefix) {
                for (uint32_t h = 0; h < hist; ++h) {
                    int32_t pLocal = (tStart - seqStart) + static_cast<int32_t>(h);
                    if (pLocal < static_cast<int32_t>(hist)) {
                        const int64_t gmOff = (static_cast<int64_t>(rslot) * tiling_->cache_hist + pLocal) *
                                              tiling_->cache_stride + tiling_->col_offset + c0;
                        LoadRowF32(prefixBuf_[h * C], cacheGm_[gmOff], cLen);
                    } else {
                        const int32_t tok = seqStart + (pLocal - static_cast<int32_t>(hist));
                        LoadRowF32(prefixBuf_[h * C], qkvGm_[static_cast<int64_t>(tok) * cd + c0], cLen);
                    }
                }
                PipeBarrier<PIPE_ALL>();
            }

            // 3) 逐行、逐 tap 乘加
            for (int32_t i = 0; i < Tb; ++i) {
                LocalTensor<float> accRow = accBuf_[i * cLen];
                for (uint32_t k = 0; k < K; ++k) {
                    const int32_t pLocal = (tStart - seqStart) + i + static_cast<int32_t>(k) - static_cast<int32_t>(hist);
                    if (pLocal < 0) {
                        // 来自前缀：pLocal 相对 full 的序号 = (tStart-seqStart)+i+k
                        if (rslot >= 0) {
                            const int32_t hIdx = (tStart - seqStart) + i + static_cast<int32_t>(k);
                            LoadRowF32(rowBuf_, cacheGm_[(static_cast<int64_t>(rslot) * tiling_->cache_hist + hIdx) *
                                                         tiling_->cache_stride + tiling_->col_offset + c0], cLen);
                        } else {
                            Duplicate(rowBuf_, 0.0f, cLen);
                            PipeBarrier<PIPE_V>();
                        }
                    } else {
                        // 修正（破卡通报04号 Bug1/Bug2）：pLocal>=0 即落在 seq 区，full 索引 = pLocal+hist，
                        // 永远不在 prefixBuf_（只装 full[0..hist-1]）里，必须一律从 qkv 读；
                        // 且禁止把 rowBuf_ 句柄重绑到 prefixBuf_（会污染后续 LoadRowF32 的落点）。
                        const int32_t tok = seqStart + pLocal;
                        LoadRowF32(rowBuf_, qkvGm_[static_cast<int64_t>(tok) * cd + c0], cLen);
                    }
                    LoadRowF32(wRowBuf_, wGm_[static_cast<int64_t>(k) * cd + c0], cLen);
                    PipeBarrier<PIPE_ALL>();
                    Mul(wRowBuf_, wRowBuf_, rowBuf_, cLen);  // wRow <- w * row
                    PipeBarrier<PIPE_V>();
                    Add(accRow, accRow, wRowBuf_, cLen);
                    PipeBarrier<PIPE_V>();
                }
                // 4) SiLU：acc <- acc * sigmoid(acc) = acc / (1 + exp(-acc))
                Muls(wRowBuf_, accRow, -1.0f, cLen);
                PipeBarrier<PIPE_V>();
                Exp(wRowBuf_, wRowBuf_, cLen);
                PipeBarrier<PIPE_V>();
                Adds(wRowBuf_, wRowBuf_, 1.0f, cLen);
                PipeBarrier<PIPE_V>();
                Div(accRow, accRow, wRowBuf_, cLen);
                PipeBarrier<PIPE_ALL>();
                // 5) 按列区间写出 q/k/v
                const int32_t gTok = tStart + i;
                WriteSplitRow(gTok, c0, cLen, accRow);
                // 5b) 门控（compute_gate=true 时每行一次；首编校正：仅在 c0==0 的列块写，避免按列块重复写/重复覆写 scratch）
                if (c0 == 0 && tiling_->compute_gate != 0) {
                    WriteGateRow(gTok);
                }
            }
        }
        // 6) 缓存写回（首编校正：真·原地别名 = rslot>=0 且 readSlot==writeSlot -> 首块核先读前缀后写；
        //    否则 -> 尾块核写。因 host 保证 tokens_per_block >= hist（Tb>=8, hist<=7），只有首块需要前缀。）
        if (writeSlot >= 0 && hist > 0) {
            const bool aliased = (rslot >= 0 && rslot == writeSlot);
            const bool isWriter = aliased ? (tStart == seqStart) : (tEnd == seqEnd);
            if (isWriter) {
                WriteBackCache(s, seqStart, seqEnd, writeSlot, rslot);
            }
        } else if (writeSlot >= 0 && hist == 0) {
            // K==1：无前缀/无尾行拷贝，仅按 golden 在 cache_hist>0 时把 [0:cache_hist) 对应列清零（尾块核执行一次）
            if (tEnd == seqEnd && tiling_->cache_hist > 0) {
                ZeroCacheTail(writeSlot, 0, tiling_->cache_hist);
            }
        }
    }

    // 单段写出：fp32 走 StoreF32AsRow(scratch)，16bit 走 Cast 到 typedBuf_ 后直拷（首编校正：去掉 GlobalTensor 指针取址写法）
    __aicore__ inline void WriteSeg(const GlobalTensor<T>& dst, uint32_t rowLen, int32_t gTok, uint32_t dstCol,
                                    const LocalTensor<float>& src, uint32_t seg)
    {
        if constexpr (DtypeTraits<T>::isBf16 || DtypeTraits<T>::isFp16) {
            LocalTensor<T> typed = typedBuf_.ReinterpretCast<T>();
            Cast(typed, src, RoundMode::CAST_RINT, seg);
            PipeBarrier<PIPE_ALL>();
            copier_.CopyTypedRow(dst[static_cast<int64_t>(gTok) * rowLen + dstCol], typed, seg);
        } else {
            copier_.StoreF32AsRow(dst[static_cast<int64_t>(gTok) * rowLen + dstCol], src, seg,
                                  scratchT_.ReinterpretCast<T>());
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void WriteSplitRow(int32_t gTok, uint32_t c0, uint32_t cLen, const LocalTensor<float>& convRow)
    {
        const uint32_t kd = tiling_->key_dim;
        const uint32_t kd2 = 2 * kd;
        const uint32_t vd = tiling_->value_dim;
        const uint32_t cd = tiling_->conv_dim;
        uint32_t offInRow = 0;
        while (offInRow < cLen) {
            const uint32_t col = c0 + offInRow;
            const uint32_t remain = cLen - offInRow;
            LocalTensor<float> src = convRow[offInRow];
            if (col < kd) {
                const uint32_t seg = (kd - col < remain) ? (kd - col) : remain;
                WriteSeg(qGm_, kd, gTok, col, src, seg);
                offInRow += seg;
            } else if (col < kd2) {
                const uint32_t seg = (kd2 - col < remain) ? (kd2 - col) : remain;
                WriteSeg(kGm_, kd, gTok, col - kd, src, seg);
                offInRow += seg;
            } else if (col < cd) {
                const uint32_t seg = (cd - col < remain) ? (cd - col) : remain;
                WriteSeg(vGm_, vd, gTok, col - kd2, src, seg);
                offInRow += seg;
            } else {
                break;
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    // 门控子程序：g = -exp(a_log) * softplus(a + dt_bias); beta = sigmoid(b)（fp32 域）
    __aicore__ inline void WriteGateRow(int32_t gTok)
    {
        const uint32_t Hv = tiling_->num_value_heads;
        const uint32_t Ha = hvAlign_;
        LocalTensor<float> xBuf = gateBuf_[0];
        LocalTensor<float> tBuf = gateBuf_[Ha];
        LocalTensor<float> logBuf = gateBuf_[2 * Ha];
        LocalTensor<float> dtBuf = gateBuf_[3 * Ha];
        // 首编校正：host tiling 显式校验 col_chunk >= num_value_heads（且 >=64），故 bb/gb 仅用前 Hv 个 float 安全
        LocalTensor<float> bb = rowBuf_;     // 复用 C 容量作为 b 的 fp32 行
        LocalTensor<float> gb = wRowBuf_;    // 复用作为 b 的 sigmoid 输出

        // a -> x = a + dt_bias
        LoadRowF32(xBuf, aGm_[static_cast<int64_t>(gTok) * Hv], Hv);
        DataCopyExtParams cp{1, static_cast<uint32_t>(Hv * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        DataCopyPad(dtBuf, dtbGm_, cp, pad);
        DataCopyPad(logBuf, alogGm_, cp, pad);
        PipeBarrier<PIPE_ALL>();
        Add(xBuf, xBuf, dtBuf, Hv);
        PipeBarrier<PIPE_V>();
        // softplus = max(x,0) + ln(1 + exp(-|x|))
        Abs(tBuf, xBuf, Hv);
        PipeBarrier<PIPE_V>();
        Muls(tBuf, tBuf, -1.0f, Hv);
        PipeBarrier<PIPE_V>();
        Exp(tBuf, tBuf, Hv);
        PipeBarrier<PIPE_V>();
        Adds(tBuf, tBuf, 1.0f, Hv);
        PipeBarrier<PIPE_V>();
        Ln(tBuf, tBuf, Hv);
        PipeBarrier<PIPE_V>();
        Maxs(xBuf, xBuf, 0.0f, Hv);
        PipeBarrier<PIPE_V>();
        Add(tBuf, tBuf, xBuf, Hv);          // tBuf = softplus
        PipeBarrier<PIPE_V>();
        Exp(logBuf, logBuf, Hv);
        PipeBarrier<PIPE_V>();
        Muls(logBuf, logBuf, -1.0f, Hv);
        PipeBarrier<PIPE_V>();
        Mul(tBuf, tBuf, logBuf, Hv);        // g = -exp(a_log) * softplus
        PipeBarrier<PIPE_ALL>();
        // 首编校正：删除未使用的 t16（Cast 目标统一为独立 typedBuf_，避免与 tBuf 叠写）
        if constexpr (DtypeTraits<T>::isBf16 || DtypeTraits<T>::isFp16) {
            Cast(typedBuf_.ReinterpretCast<T>(), tBuf, RoundMode::CAST_RINT, Hv);
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams outCp{1, static_cast<uint32_t>(Hv * sizeof(T)), 0, 0, 0};
            DataCopyPad(gGm_[static_cast<int64_t>(gTok) * Hv], typedBuf_.ReinterpretCast<T>(), outCp);
            PipeBarrier<PIPE_ALL>();
        } else {
            DataCopyExtParams outCp{1, static_cast<uint32_t>(Hv * sizeof(float)), 0, 0, 0};
            DataCopyPad(gGm_[static_cast<int64_t>(gTok) * Hv], tBuf, outCp);
            PipeBarrier<PIPE_ALL>();
        }
        // beta = sigmoid(b) = 1 / (1 + exp(-b))
        LoadRowF32(bb, bGm_[static_cast<int64_t>(gTok) * Hv], Hv);
        PipeBarrier<PIPE_ALL>();
        Muls(gb, bb, -1.0f, Hv);
        PipeBarrier<PIPE_V>();
        Exp(gb, gb, Hv);
        PipeBarrier<PIPE_V>();
        Adds(gb, gb, 1.0f, Hv);
        PipeBarrier<PIPE_V>();
        Duplicate(tBuf, 1.0f, Hv);
        PipeBarrier<PIPE_V>();
        Div(gb, tBuf, gb, Hv);
        PipeBarrier<PIPE_ALL>();
        if constexpr (DtypeTraits<T>::isBf16 || DtypeTraits<T>::isFp16) {
            Cast(typedBuf_.ReinterpretCast<T>(), gb, RoundMode::CAST_RINT, Hv);
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams outCp{1, static_cast<uint32_t>(Hv * sizeof(T)), 0, 0, 0};
            DataCopyPad(betaGm_[static_cast<int64_t>(gTok) * Hv], typedBuf_.ReinterpretCast<T>(), outCp);
            PipeBarrier<PIPE_ALL>();
        } else {
            DataCopyExtParams outCp{1, static_cast<uint32_t>(Hv * sizeof(float)), 0, 0, 0};
            DataCopyPad(betaGm_[static_cast<int64_t>(gTok) * Hv], gb, outCp);
            PipeBarrier<PIPE_ALL>();
        }
    }

    // 缓存写回：写行 = 序列尾 hist 行（qkv 原值；T_s<hist 时 prefix 尾 + qkv 整段），dtype 原值直拷；再清零 [hist:cache_hist)
    __aicore__ inline void WriteBackCache(int32_t s, int32_t seqStart, int32_t seqEnd, int32_t writeSlot, int32_t rslot)
    {
        (void)s;
        const uint32_t cd = tiling_->conv_dim;
        const uint32_t hist = tiling_->hist;
        const int32_t len = seqEnd - seqStart;
        const uint32_t C = tiling_->col_chunk;
        const int32_t wsrcStart = (len >= static_cast<int32_t>(hist)) ? (seqEnd - static_cast<int32_t>(hist)) : seqStart;
        LocalTensor<T> tbuf = typedBuf_.ReinterpretCast<T>();
        for (uint32_t c0 = 0; c0 < cd; c0 += C) {
            const uint32_t cLen = (c0 + C <= cd) ? C : (cd - c0);
            for (uint32_t h = 0; h < hist; ++h) {
                if (len >= static_cast<int32_t>(hist)) {
                    const int32_t tok = seqEnd - static_cast<int32_t>(hist) + static_cast<int32_t>(h);
                    copier_.LoadTypedRow(tbuf, qkvGm_[static_cast<int64_t>(tok) * cd + c0], cLen);
                } else {
                    // T_s < hist：尾部窗口 = prefix[T_s:hist] + qkv[seqStart:seqEnd]
                    const int32_t preRow = static_cast<int32_t>(h) - (static_cast<int32_t>(hist) - len);
                    if (preRow < 0) {
                        // full[-hist+h] = prefix[len + h]（首编校正：原写 pr=h 错位；零前缀改 UB 内清零后照常写出）
                        const int32_t pr = len + static_cast<int32_t>(h);
                        if (rslot >= 0) {
                            copier_.LoadTypedRow(tbuf, cacheGm_[(static_cast<int64_t>(rslot) * tiling_->cache_hist + pr) *
                                                                tiling_->cache_stride + tiling_->col_offset + c0], cLen);
                        } else {
                            copier_.ZeroTypedLocal(tbuf, cLen);
                        }
                    } else {
                        copier_.LoadTypedRow(tbuf, qkvGm_[static_cast<int64_t>(seqStart + preRow) * cd + c0], cLen);
                    }
                }
                PipeBarrier<PIPE_ALL>();
                copier_.CopyTypedRow(cacheOutGm_[(static_cast<int64_t>(writeSlot) * tiling_->cache_hist + h) *
                                                 tiling_->cache_stride + tiling_->col_offset + c0], tbuf, cLen);
                PipeBarrier<PIPE_ALL>();
            }
            if (tiling_->cache_hist > hist) {
                copier_.ZeroTypedLocal(tbuf, cLen);
                PipeBarrier<PIPE_ALL>();
                for (uint32_t h = hist; h < tiling_->cache_hist; ++h) {
                    copier_.CopyTypedRow(cacheOutGm_[(static_cast<int64_t>(writeSlot) * tiling_->cache_hist + h) *
                                                     tiling_->cache_stride + tiling_->col_offset + c0], tbuf, cLen);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
        (void)wsrcStart;
    }

    __aicore__ inline void ZeroCacheTail(int32_t writeSlot, uint32_t hBegin, uint32_t hEnd)
    {
        const uint32_t cd = tiling_->conv_dim;
        const uint32_t C = tiling_->col_chunk;
        LocalTensor<T> tbuf = typedBuf_.ReinterpretCast<T>();
        for (uint32_t c0 = 0; c0 < cd; c0 += C) {
            const uint32_t cLen = (c0 + C <= cd) ? C : (cd - c0);
            copier_.ZeroTypedLocal(tbuf, cLen);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t h = hBegin; h < hEnd; ++h) {
                copier_.CopyTypedRow(cacheOutGm_[(static_cast<int64_t>(writeSlot) * tiling_->cache_hist + h) *
                                                 tiling_->cache_stride + tiling_->col_offset + c0], tbuf, cLen);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

    TPipe* pipe_ = nullptr;
    __gm__ const TilingDataView* tiling_ = nullptr;
    GateCopyRow<T> copier_;
    TBuf<TPosition::VECCALC> ub_;
    static constexpr uint32_t ubBytes_ = 160 * 1024;  // v0.1 静态 UB 预算（<192KB）；host tiling 按同一预算公式切块并校核
    uint32_t accElems_ = 0, rowElems_ = 0, wElems_ = 0, prefElems_ = 0, hvAlign_ = 0, scratchElems_ = 0;
    LocalTensor<float> accBuf_, rowBuf_, wRowBuf_, prefixBuf_, gateBuf_, typedBuf_, scratchT_;

    GlobalTensor<T> qkvGm_, wGm_, cacheGm_, cacheOutGm_, aGm_, bGm_, qGm_, kGm_, vGm_, gGm_, betaGm_;
    GlobalTensor<int32_t> cuGm_, riGm_, wiGm_;
    GlobalTensor<uint8_t> iniGm_;
    GlobalTensor<float> alogGm_, dtbGm_;
};

} // namespace FusedGdnConvQkvGateKernel
#endif // FUSED_GDN_CONV_QKV_GATE_KERNEL_H_