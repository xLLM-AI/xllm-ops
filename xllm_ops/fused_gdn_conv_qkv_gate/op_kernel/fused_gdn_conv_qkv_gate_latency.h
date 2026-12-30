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
 * \file fused_gdn_conv_qkv_gate_latency.h
 * \brief LATENCY 路径（Decode / MTP 低延迟特化）：1 核整序列（按 <=8 token 分片链式衔接前缀）。
 *
 * 与 GENERAL 的差别只在调度：
 *   - 不做全局块枚举，coreIdx 直接对应序列 s = coreIdx, coreIdx + coreNum, ...；
 *   - 序列内按 LAT_TILE=8 分片，读前缀、卷积、SiLU、写出、写回缓存全部由同一核顺序完成，
 *     因此 read==write 原地别名天然“先读后写”，零跨核同步、零 workspace。
 * v0.1 复用 KernelFusedGdnConvQkvGate 的 ProcessBlock（正确性优先）；v0.2 的整行常驻/双缓冲见设计 §6.2/§6.4。
 */
#ifndef FUSED_GDN_CONV_QKV_GATE_LATENCY_H_
#define FUSED_GDN_CONV_QKV_GATE_LATENCY_H_

#include "fused_gdn_conv_qkv_gate_kernel.h"

namespace FusedGdnConvQkvGateKernel {
using namespace AscendC;

template <typename T>
class KernelFusedGdnConvQkvGateLatency : public KernelFusedGdnConvQkvGate<T> {
public:
    __aicore__ inline KernelFusedGdnConvQkvGateLatency(TPipe* pipe) : KernelFusedGdnConvQkvGate<T>(pipe) {}

    __aicore__ inline void Process()
    {
        const uint32_t tokT = this->tiling_->total_tokens;
        const uint32_t S = this->tiling_->num_seqs;
        if (tokT == 0 || S == 0) {
            return;
        }
        const uint32_t coreIdx = GetBlockIdx();
        const uint32_t coreNum = GetBlockNum();
        const uint32_t tb = this->tiling_->tokens_per_block;  // host 设 LATENCY_SEQ_TILE=8
        this->InitUb();
        for (uint32_t s = coreIdx; s < S; s += coreNum) {
            int32_t s0 = this->cuGm_.GetValue(s);
            int32_t s1 = this->cuGm_.GetValue(s + 1);
            if (s1 <= s0) {
                continue;
            }
            for (int32_t t0 = s0; t0 < s1; t0 += static_cast<int32_t>(tb)) {
                int32_t t1 = (t0 + static_cast<int32_t>(tb) < s1) ? (t0 + static_cast<int32_t>(tb)) : s1;
                this->ProcessBlock(static_cast<int32_t>(s), s0, s1, t0, t1);
            }
        }
    }
};

} // namespace FusedGdnConvQkvGateKernel
#endif // FUSED_GDN_CONV_QKV_GATE_LATENCY_H_