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
#ifndef __CUBEFORWARD_H__
#define __CUBEFORWARD_H__

#include <cstdint>
#include <limits>
#include <type_traits>
#include "matmul_const.h"
#include "query_balance.h"
#include "AddressMappingForwardOnline.h"

#ifdef __DAV_C220_CUBE__
namespace CUBE_FORWARD_ONLINE {

constexpr int32_t SIZE_16 = 16;
constexpr int32_t SIZE_32 = 32;
constexpr int32_t SIZE_256 = 256;
constexpr int32_t SIZE_128 = 128;


struct Addr_Matmul_Fp32 {
    __gm__ float *left;
    __gm__ float *right;
    __gm__ float *out;
};


template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE, bool MIXED_QK = false>
class CubeForward {
public:
    __aicore__ inline CubeForward(){};
    __aicore__ inline void Init(__gm__ uint8_t* __restrict__ gm_Q,
                                __gm__ uint8_t* __restrict__ gm_K,
                                __gm__ uint8_t* __restrict__ gm_V,
                                __gm__ uint8_t* __restrict__ gm_S,
                                __gm__ uint8_t* __restrict__ gm_P,
                                __gm__ float* __restrict__ gm_O,
                                __gm__ float* __restrict__ gm_rowsum_diag,
                                __gm__ float* __restrict__ gm_rowmax_diag,
                                __gm__ float* __restrict__ gm_rowsum,
                                int32_t Y,
                                int32_t F,
                                int32_t B,
                                int32_t N,
                                int32_t S1,
                                int32_t S2,
                                int32_t D,
                                int32_t nG,
                                int32_t qk_triangle,
                                int32_t sparseMode,
                                int32_t window_length,
                                __gm__ uint8_t* final_out = nullptr);
    bool packedValue_=false;
    __aicore__ inline void SetPackedValue(bool v){ packedValue_=v; }
    __aicore__ inline void SetBsndOutput(int32_t validRows, int32_t paddingRows)
    {
        bsndOutputRows_ = validRows;
        bsndBatchRows_ = validRows + paddingRows;
    }
    template<typename T>
    __aicore__ inline void linearTile(__cbuf__ T* dst,__gm__ T* src) {
        AscendC::GlobalTensor<T> gm;
        gm.SetGlobalBuffer(src,16384);
        AscendC::LocalTensor<T> l1(AscendC::TPosition::A1,
              static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst)),16384);
        AscendC::DataCopy(l1,gm,16384);
    }
    __aicore__ inline void Run();
    __aicore__ inline void EnableCompactDiagonal(bool pairedScores = false)
    {
        paired_scores_ = pairedScores;
        if (pairedScores) {
            // K and V are each exactly one 128x128 b16 tile per bank.
            l1_b_pong_ = l1_b_ping_ + 128*128;
        }
        compact_diagonal_ = true;
        address.EnableDenseRoundMapping();
    }
    __aicore__ inline void PresetFlag();
    __aicore__ inline void ClearFlag();

private:
    // CUBE1
    template <typename T_LEFT, typename T_RIGHT, typename T_OUTPUT>
    __aicore__ __inline__ void cube1_matmul_op(
        const Address::PhyAddrForwardCube1Online<T_LEFT, T_RIGHT, T_OUTPUT> *src, int64_t src_len);

#ifdef LASER_ATTENTION_RAW_BSND
    // Q addresses from the scheduler are logical [B, N, padded_S, D].
    // DMA reads the original BSND rows and emits the L0A tile order in L1.
    // srcDValue and srcNdMatrixStride are unsigned 16-bit fields. For a
    // large matrix stride use individual 16-row copies; only a row stride
    // that cannot be encoded needs the existing prepared-Q fallback.
    __aicore__ inline void LoadQuery(__cbuf__ TYPE* dst, __gm__ TYPE* logical,
                                     int rows, bool striped)
    {
        const int64_t r = (logical - gm_Q) / 128;
        const int64_t bh = r / S1;
        const int row = r - bh * S1;
        const int stride = N * 128;
        int valid = bsndOutputRows_ - row;
        if (valid < rows) {
            AscendC::LocalTensor<uint16_t> tile(AscendC::TPosition::A1,
                static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst)), rows * 128);
            AscendC::InitConstValue<uint16_t>(tile, {1, static_cast<uint16_t>(rows * 8), 0, 0});
            pipe_barrier(PIPE_MTE2);
            if (valid <= 0) return;
        } else {
            valid = rows;
        }
        auto src = gm_Q + ((bh / N * bsndOutputRows_ + row) * N + bh % N) * 128;
        if (!striped) {
            copy_gm_to_cbuf_multi_nd2nz_b16(dst, src, 0, 1, valid, 128, 0, stride, rows, 1, 0);
            return;
        }
        int start = 0;
        if (valid >= 16 && stride <= UINT16_MAX / 16) {
            copy_gm_to_cbuf_multi_nd2nz_b16(dst, src, 0, valid / 16, 16, 128, 16 * stride, stride, 16, 1, 2048);
            start = valid / 16 * 16;
        }
        for (; start < valid; start += 16) {
            const int count = valid - start < 16 ? valid - start : 16;
            copy_gm_to_cbuf_multi_nd2nz_b16(dst + start * 128, src + start * stride,
                                            0, 1, count, 128, 0, stride, 16, 1, 0);
        }
    }
#endif

    __aicore__ __inline__ bool UseQueryStripes(int32_t ky) const {
        return MIXED_QK && !IF_BF16 && compact_diagonal_ &&
               N == 3 && G == 1 && D == 128 && !qk_triangle && !sparseMode && ky == 2;
    }

    __aicore__ __inline__ void ComputeQueryPair(__cbuf__ TYPE *k, __gm__ WORKSPACE_TYPE *scores,
                                               int recycleK, bool firstKey) {
        auto l0b = ping_pong_flag_l0_b_ ? l0_b_pong_ : l0_b_ping_;
        const auto event = ping_pong_flag_l0_b_ + 2;
        wait_flag(PIPE_M, PIPE_MTE1, event);
        load_cbuf_to_cb(l0b, k, 0, 64, 1, 0, 0, false, inc);
        set_flag(PIPE_MTE1, PIPE_MTE2, recycleK);
        set_flag(PIPE_MTE1, PIPE_M, event);
        wait_flag(PIPE_MTE1, PIPE_M, event);
        // Start the upper query half as soon as K is in L0B. Overlap
        // the remaining Q load with those MADs on the first key tile.
        constexpr int panel = 64;
#pragma unroll
        for (int i = 0; i < 256; i += panel) {
            if (i == 128 && firstKey) {
                auto query = reinterpret_cast<__cbuf__ TYPE *>(192 * 1024);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                load_cbuf_to_ca(l0_a_ping_, query, 0, 64, 1, 0, 0, false, inc);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            }
            const int row = (i + 128) % 256;
            auto accum = l0_c_ping_ + row * 128;
            mad(accum, l0_a_ping_ + row * 128, l0b, panel, 128, 128, 3, 0, 0, 1);
            copy_matrix_cc_to_gm(scores + row * 128, accum, 0, 128, panel, 128, panel,
                                 3, F322F16, 0, false, true);
        }
        set_flag(PIPE_M, PIPE_MTE1, event);
        ping_pong_flag_l0_b_ = 1 - ping_pong_flag_l0_b_;
    }

    __aicore__ __inline__ void cube1_base_matmul(
        __cbuf__ TYPE* l1_a,
        __cbuf__ TYPE* l1_b,
        __gm__ WORKSPACE_TYPE* gm_out,
        int32_t ky,
        int32_t out_put_matrix_line_strid,
        bool upper_right_flag);

    __aicore__ __inline__ void StageDiagOperands(Addr_Matmul_Fp32 addr, int32_t slot);
    __aicore__ __inline__ void matmul_fp32(Addr_Matmul_Fp32 addr, int32_t ping_flag, bool copy_out, int32_t ky_idx);

    __aicore__ __inline__ void diag_matmul(__gm__ float *gm_base, __gm__ float *gm_diag, int32_t ky, bool copy_out);

    template <bool FIXED_PV = false, typename T_LEFT, typename T_RIGHT, typename T_OUTPUT>
    __aicore__ __inline__ void cube2_matmul_op(
        const Address::PhyAddrForwardCube2Online<T_LEFT, T_RIGHT, T_OUTPUT> *src, int64_t src_len,
        int64_t vcore_num_per_head, int64_t roundId);
    __aicore__ __inline__ void RunPv(int64_t round);
    // CUBE2

private:
    __gm__ TYPE *__restrict__  gm_Q; // gm_a_cube1;
    __gm__ TYPE *__restrict__  gm_K; // gm_b_cube1;
    using ValueType = std::conditional_t<MIXED_QK, half, TYPE>;
    __gm__ ValueType* __restrict__ gm_V;
    __gm__ ValueType* __restrict__ gm_P;
    __gm__ WORKSPACE_TYPE* __restrict__ gm_S;  // gm_c_cube1;
    __gm__ float *__restrict__ gm_O;
    __gm__ bfloat16_t *__restrict__ gm_final;
    int32_t bsndOutputRows_ = 0;
    int32_t bsndBatchRows_ = 0;
    __aicore__ inline int32_t OutputSequenceRow(Addr_Matmul_Fp32 addr, int32_t rowOffset)
    {
        return (addr.out - gm_O) / 128 % S1 + rowOffset;
    }
    __aicore__ inline bool TileHasOutput(Addr_Matmul_Fp32 addr, int32_t rowOffset)
    {
        return bsndOutputRows_ == 0 || OutputSequenceRow(addr, rowOffset) < bsndOutputRows_;
    }
    __aicore__ inline bool IsPartialOutputTile(Addr_Matmul_Fp32 addr, int32_t rowOffset, int32_t rows)
    {
        return bsndOutputRows_ > 0 && bsndOutputRows_ - OutputSequenceRow(addr, rowOffset) < rows;
    }
    __aicore__ inline void WriteBfloatOutput(Addr_Matmul_Fp32 addr, __cc__ float* tile,
                                            int32_t rowOffset, int32_t rows, int32_t flag)
    {
        const auto offset = addr.out - gm_O;
        if (bsndOutputRows_ == 0) {
            copy_matrix_cc_to_gm(gm_final + offset + rowOffset * 128, tile, 0,
                                 128, rows, 128, rows, flag, F322BF16, 0, false, true);
            return;
        }
        const auto flatHead = offset / (S1 * 128);
        const auto batch = flatHead < N ? 0 : flatHead / N;
        const auto head = flatHead - batch * N;
        const auto row = offset / 128 - flatHead * S1 + rowOffset;
        const auto available = bsndOutputRows_ - row;
        if (available > 0) {
            const int32_t valid = available < rows ? available : rows;
            if (flag == 0) {
                set_flag(PIPE_M, PIPE_FIX, EVENT_ID7);
                wait_flag(PIPE_M, PIPE_FIX, EVENT_ID7);
            }
            copy_matrix_cc_to_gm(gm_final + ((batch * bsndBatchRows_ + row) * N + head) * 128, tile, 0,
                                 128, valid, N * 128, rows, flag, F322BF16, 0, false, true);
            if (flag == 0) {
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
            }
        }
    }
    __gm__ TYPE *__restrict__ gm_ones;

    __gm__ float *__restrict__ rowsum_gm;
    __gm__ float *__restrict__ rowsum_diag;
    __gm__ float *__restrict__ rowmax_diag;
    // L1_base for CUBE1 + CUBE2
    __cbuf__ TYPE *l1_base_b_cube1 = reinterpret_cast<__cbuf__ TYPE *>((uintptr_t)(128 * 1024));  // 128 KB
    __cbuf__ TYPE *l1_base_a_cube2 = reinterpret_cast<__cbuf__ TYPE *>((uintptr_t)(256 * 1024));  // 26 KB
    __cbuf__ TYPE *l1_base_b_cube2 = reinterpret_cast<__cbuf__ TYPE *>((uintptr_t)(384 * 1024));  // 208 KB

    __cbuf__ TYPE *l1_a_ping_ = reinterpret_cast<__cbuf__ TYPE *>((uintptr_t)0);                    // 64 KB
    __cbuf__ TYPE *l1_a_pong_ = reinterpret_cast<__cbuf__ TYPE *>((uintptr_t)(64 * 1024));         // 64 KB
    __cbuf__ TYPE *l1_b_ping_ = reinterpret_cast<__cbuf__ TYPE *>((uintptr_t)128 * 1024);           // 64 KB
    __cbuf__ TYPE *l1_b_pong_ = reinterpret_cast<__cbuf__ TYPE *>((uintptr_t)(192 * 1024));         // 64 KB

    __cbuf__ float * l1_local_diag_ping_      = reinterpret_cast<__cbuf__ float *>(256 * 1024); // 64 KB
    __cbuf__ float * l1_local_diag_pong_      = reinterpret_cast<__cbuf__ float *>(320 * 1024); // 64 KB
    __cbuf__ float * l1_local_attention_ping_ = reinterpret_cast<__cbuf__ float *>(384 * 1024); // 64 KB
    __cbuf__ float * l1_local_attention_pong_ = reinterpret_cast<__cbuf__ float *>(448 * 1024); // 64 KB

    uint32_t l1_a_ping_pong_flag_ = 0;
    uint32_t l1_b_ping_pong_flag_ = 0;

    __ca__ TYPE *l0_a_ping_ = reinterpret_cast<__ca__ TYPE *>((uintptr_t)0);
    __ca__ TYPE *l0_a_pong_ = reinterpret_cast<__ca__ TYPE *>((uintptr_t)(32 * 1024));
    __cb__ TYPE *l0_b_ping_ = reinterpret_cast<__cb__ TYPE *>((uintptr_t)0);
    __cb__ TYPE *l0_b_pong_ = reinterpret_cast<__cb__ TYPE *>((uintptr_t)(32 * 1024));
    __cc__ float *l0_c_ping_ = reinterpret_cast<__cc__ float *>((uintptr_t)0);
    __cc__ float *l0_c_pong_ = reinterpret_cast<__cc__ float *>((uintptr_t)(64 * 1024));

    __ca__ float* l0a_diag = reinterpret_cast<__ca__ float *>((uintptr_t)0);
    __cb__ float* l0b_out = reinterpret_cast<__cb__ float *>((uintptr_t)0);
    __cc__ float* l0c_base = reinterpret_cast<__cc__ float *>((uintptr_t)0);

    uint32_t l0_a_ping_pong_flag_ = 0;
    uint32_t l0_b_ping_pong_flag_ = 0;
    uint32_t l0_c_ping_pong_flag_ = 0;

    uint32_t ping_pong_flag_l1_a_ = 0;
    uint32_t ping_pong_flag_l1_b_ = 0;
    uint32_t ping_pong_flag_l0_a_ = 0;
    uint32_t ping_pong_flag_l0_b_ = 0;
    uint32_t ping_pong_flag_l0_c_ = 0;
    // L0A L0B for CUBE1 + CUBE2   公用
    __ca__ TYPE *l0a_base = reinterpret_cast<__ca__ TYPE *>((uintptr_t)0);
    __cb__ TYPE *l0b_base = reinterpret_cast<__cb__ TYPE *>((uintptr_t)0);
    __cc__ float *l0c_buf = reinterpret_cast<__cc__ float *>((uintptr_t)0);

    // Y个core处理一个完整行，所有core分成 F 组， block_dim = F * Y
    int32_t Y;
    int32_t F;

    // Q K V shape : [B,N,S,D] 其中 D 固定为128
    int32_t B;
    int32_t N;
    int32_t S1;  // 256 - 128k (256的倍数) 方阵的行
    int32_t S2;  // 256 - 128k (256的倍数) 方阵的行
    int32_t D;
    int32_t nG;
    int32_t G;              // GQA 场景  k v shape [B,G,S,D]
    int32_t qk_triangle;    // GQA 场景  k v shape [B,G,S,D]
    int32_t sparseMode;     // sparseMode: 0:dense, 1:sparse
    int32_t window_length;  // sparse场景下，滑动窗口的长度

    int32_t H1;
    int32_t H2;
    int32_t L;  // 负责均衡
    int32_t W;
    int32_t Cols;
    int32_t Remain;

    int32_t cur_core_index;
    int32_t local_block_index;  // 组内 core id [0, Y-1], 组内第几个 0
    int32_t core_group_index;   // [0, F-1], 第几组

    int32_t row_per_batch;
    int32_t column_per_core;
    int32_t column_remain;

    bool panel_acc_ = false;
    // The two 16 KiB diagonal panels leave [288,384) KiB in L1 for
    // three V tiles. QK(r) prefetches V for PV(r-1). The final drain
    // and split sections use the ordinary load when the GM key differs.
    __gm__ ValueType* upcoming_ = nullptr;
    __gm__ ValueType* primed_ = nullptr;
    // Reuse the third V slot for the first tile after a section boundary.
    // The last drain can miss this prefetch, so match the actual GM address.
    __gm__ ValueType* nextSection_ = nullptr;
    __gm__ ValueType* stagedSection_ = nullptr;
    int32_t upcomingK_ = 0;
    int32_t primedK_ = 0;
    int kFirstV = 2;
    int kSecondV = 12;
    int kThirdV = 22;

    __aicore__ inline __cbuf__ ValueType* ValueSlot(int slot) {
        return reinterpret_cast<__cbuf__ ValueType*>((uintptr_t)((288 + slot * 32) * 1024));
    }
    __aicore__ inline void LoadValue(__cbuf__ ValueType* dst, __gm__ ValueType* src) {
        if (packedValue_) {
            linearTile(dst, src);
        } else {
            copy_gm_to_cbuf_multi_nd2nz_b16(dst, src, 0, 8, 16, 128, 2048, 128, 16, 1, 2048);
        }
    }
    __aicore__ inline void StageValue(int idx, int slot) {
        LoadValue(ValueSlot(slot), upcoming_ + idx * 16384);
    }

    // Two rounds can be in flight. Even/odd flags for QK are 2/7 and
    // 9/10 (second section). P uses 6/0 for its first 128 rows, 3/5 for
    // the first section and 4/1 for an optional second section.
    int scoreEvent_ = AIC2AIVFLAGID;
    __aicore__ inline void PublishScores(int64_t round) {
        ffts_cross_core_sync(PIPE_FIX, 1 | (2 << 4) | (scoreEvent_ << 8));
        scoreEvent_ = (round & 1) ? AIC2AIVFLAGID : 7;
    }
    int halfEvent_ = 6;
    bool pendingHalf_ = false;
    int doneEvent_ = AIV2AICFLAGID;
    __aicore__ inline void FinishP() {
        if (pendingHalf_) {
            wait_flag_dev(doneEvent_);
            doneEvent_ = 8 - doneEvent_;  // 3 <-> 5
            pendingHalf_ = false;
        }
    }
    __aicore__ inline void BeginP(bool next) {
        if (paired_scores_) {
            wait_flag_dev(halfEvent_);
            halfEvent_ = 6 - halfEvent_;
            pendingHalf_ = true;
        } else {
            wait_flag_dev(AIV2AICFLAGID);
            if (next) ffts_cross_core_sync(PIPE_FIX, 1 | (2 << 4) | (AIC2AIVFLAGID << 8));
        }
    }
    // Partial PV is written to GM before the next round's QK scores.
    // Fence that write alone so score writeback can overlap the rescale reads.
    bool partialPvPending_ = false;
    bool pvInL1_ = false;
    __gm__ float* partialPv_ = nullptr;
    __aicore__ inline void WaitPartialPv() {
        if (partialPvPending_) {
            wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID6);
            partialPvPending_ = false;
        }
    }
    __gm__ TYPE* cached_query_ = nullptr;
    bool paired_scores_ = false;
    static constexpr int stripe_ = 6;
    // Reserve a 5 KiB gap after each pair of half score tiles.
    // The two score banks use at most 64 pairs per core in total.
    static constexpr int pad_ = 2560;
    __gm__ uint32_t* table_ = nullptr;
    bool compact_diagonal_ = false;
    bool isHighPrecision = true;
    bool is_syn = false;
    int32_t last_idx = 0;

    // 注入前向寻址模块
    Address::AddressMappingForwardOnline<TYPE> address;
};


template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE, bool MIXED_QK>
template <bool FIXED_PV, typename T_LEFT, typename T_RIGHT, typename T_OUTPUT>
__aicore__ __inline__ void  CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE, MIXED_QK>::cube2_matmul_op(
    const Address::PhyAddrForwardCube2Online<T_LEFT, T_RIGHT, T_OUTPUT> *src,
    int64_t src_len, int64_t vcore_num_per_head, int64_t roundId) {
    panel_acc_ = FIXED_PV && paired_scores_;
    if (!panel_acc_) FinishP();
    const int pGroup=paired_scores_ ? ((Y*F)%24==0 ? stripe_ : 1) : 1;
    const auto vectorGroups = FIXED_PV ? 1 : vcore_num_per_head;
    int64_t l1_m = CUBE2_LENGTH_M;               // 128
    int64_t l1_k = CUBE2_LENGTH_K;               // 128
    int64_t l1_n = CUBE2_LENGTH_N;               // 128
    int64_t l0_k = BASE_BLOCK_LENGTH;            // 128
    int64_t l0_m = BASE_BLOCK_LENGTH;            // 128
    int64_t l0_n = BASE_BLOCK_LENGTH;            // 128
    int64_t l0_k_block_num = l0_k / BLOCK_SIZE;  // 16
    int64_t l0_n_block_num = l0_n / BLOCK_SIZE;  // 16

    int64_t SIZE_256 = 256;
    int64_t SIZE_128 = 128;
    int64_t SIZE_16 = 16;
    auto n_ = 128;
    auto n0_ = 128;
    auto m0_ = 128;
    auto k0_ = 128;

    for (int32_t idx = 0; idx < src_len; ++idx) {
        // 寻址的参数
        if (panel_acc_ && idx == 1) {
            wait_flag_dev((roundId & 1) ? 1 : 4);
        }
        auto left_start_addr = src[idx].left;
        if (pGroup>1) left_start_addr += static_cast<int64_t>(cur_core_index%pGroup)*(32768-(static_cast<int64_t>(Address::MixedDenseBlocksPerRound(S2))*16384))+(pGroup-1)*(left_start_addr-src[0].left);
        if (paired_scores_) left_start_addr += ((left_start_addr - gm_P) / 32768 - static_cast<int64_t>(Y*F)*64) * pad_;
        auto right_start_addr = src[idx].right;
        auto result_gm = src[idx].out;
        const int32_t Ky = FIXED_PV ? 2 : src[idx].ky;
        int32_t Kx = src[idx].kx;
        int32_t line_stride = paired_scores_ ? 128 * 128 : src[idx].lineStride;
        const bool upper_right = !FIXED_PV && src[idx].upperRight;
        bool lower_left = false;

        auto curr_rowmax = rowmax_diag + ((roundId % 2)* MAX_SWITCH_TIME+idx)*BASE_BLOCK_SIZE*Ky;
        auto curr_rowsum = rowsum_diag + ((roundId % 2)* MAX_SWITCH_TIME+idx)*BASE_BLOCK_SIZE*Ky;

        if constexpr (!IF_BF16) {
            if (panel_acc_ || src[idx].onStartSection) WaitPartialPv();
            pvInL1_ = pvInL1_ && partialPv_ == result_gm && panel_acc_ && !src[idx].onStartSection;
            if (!src[idx].onStartSection) {
                if (panel_acc_) {
                    // Dedicated L1 banks. Issue V/P loads before consuming the two banks.
                    StageDiagOperands({curr_rowmax, result_gm, result_gm}, 1);
                } else {
                    diag_matmul(result_gm, curr_rowmax, 2, false);
                }
            }
        }

        // 外循环按x方向遍历
        for (int32_t i = 0; i < Kx; i++) {
            bool l1_skip_flag = (upper_right && i == Kx - 1);
            bool last_k = (i >= Kx - 1);
            int l0_c_init_flag =
                (i == 0 && (IF_BF16 || src[idx].onStartSection)) ? 1 : 0;
            // pingpong设置
            auto l1_a_buf = reinterpret_cast<__cbuf__ T_LEFT *>(ping_pong_flag_l1_a_ ? l1_a_pong_ : l1_a_ping_);
            auto l1_b_buf = reinterpret_cast<__cbuf__ T_RIGHT *>(ping_pong_flag_l1_b_ ? l1_b_pong_ : l1_b_ping_);

            // 左矩阵按列的方向一次搬运
            if (!FIXED_PV || !panel_acc_ || i != 1) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_b_);
            if constexpr (FIXED_PV) {
                const int slot = i == kFirstV ? 0 : i == kSecondV ? 1 : i == kThirdV ? 2 : -1;
                if (i == 0 && stagedSection_ == right_start_addr) {
                    l1_b_buf = ValueSlot(2);
                } else if (slot >= 0 && !(slot == 2 && stagedSection_) && primed_ && i < primedK_ && primed_ == right_start_addr) {
                    l1_b_buf = ValueSlot(slot);
                } else {
                    LoadValue(l1_b_buf, right_start_addr + i * l1_k * n_);
                }
                set_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_b_);
            }
            }
            if (!FIXED_PV || !panel_acc_ || i != 1) wait_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_a_ + 2);

            if constexpr (FIXED_PV) {
                if (!panel_acc_ || i != 1) copy_gm_to_cbuf_multi_nd2nz_b16(l1_a_buf,
                    left_start_addr + i * (paired_scores_ ? (32768 + pad_) * pGroup : 16384), 0, 8, 16, 128, 2048, 128, 16, 1, 2048);
            } else {
            if (!l1_skip_flag) {
              copy_gm_to_cbuf_multi_nd2nz_b16(
                  l1_a_buf,
                  (left_start_addr +
                                 i * (paired_scores_ ? 2*pGroup : 1) * (IF_BF16 ? l1_k : l1_m * l1_k)),
                  0,                          // sid
                  vectorGroups,              // ndNum
                  l1_m / vectorGroups,       // nValue   实际拷贝的行数
                  l1_k,                       // dValue   实际拷贝的列数
                  128 / vectorGroups * 128 *
                      2,                         // srcNdMatrixStride, unused
                  (IF_BF16 ? Kx * l1_k : l1_k),  // srcDValue 大矩阵的列数
                  l1_m,                          // dstNzC0Stride 目标行数
                  1,  // dstNzNStride  目标行之间间隔（1为连续）
                  128 * BLOCK_SIZE /
                      vectorGroups  // dstNzMatrixStride, unused
              );
            }

            }
            if constexpr (FIXED_PV) {
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                if (panel_acc_ && i == 0 && Kx > 1) {
                    const int nextV = 1 - ping_pong_flag_l1_b_;
                    wait_flag(PIPE_MTE1, PIPE_MTE2, nextV);
                    auto v1 = reinterpret_cast<__cbuf__ T_RIGHT *>(nextV ? l1_b_pong_ : l1_b_ping_);
                    LoadValue(v1,right_start_addr + l1_k * n_);
                    set_flag(PIPE_MTE2, PIPE_MTE1, nextV);
                    const int nextP = 1 - ping_pong_flag_l1_a_;
                    wait_flag(PIPE_MTE1, PIPE_MTE2, nextP + 2);
                    auto p1 = reinterpret_cast<__cbuf__ T_LEFT *>(nextP ? l1_a_pong_ : l1_a_ping_);
                    copy_gm_to_cbuf_multi_nd2nz_b16(p1,
                        left_start_addr + (32768 + pad_) * pGroup, 0,8,16,128,2048,128,16,1,2048);
                }
                if (panel_acc_ && i == 0) {
                    if (!src[idx].onStartSection) {
                        // Only the second rescale needs the final AIV notification.
                        matmul_fp32({curr_rowmax, result_gm, result_gm}, 1, false, 0);
                        FinishP();
                        StageDiagOperands({curr_rowmax + BASE_BLOCK_SIZE, result_gm + BASE_BLOCK_SIZE,
                                           result_gm + BASE_BLOCK_SIZE}, 0);
                        pvInL1_ = false;
                    } else FinishP();
                }

            }
            if constexpr (FIXED_PV) {
                copy_gm_to_cbuf_multi_nd2nz_b16(l1_a_buf + 128 * 128,
                    left_start_addr + i * (paired_scores_ ? (32768 + pad_) * pGroup : 16384) + line_stride, 0, 8, 16, 128, 2048, 128, 16, 1, 2048);
            } else {
            copy_gm_to_cbuf_multi_nd2nz_b16(
                l1_a_buf + SIZE_128 * SIZE_128,
                (left_start_addr +
                               i * (paired_scores_ ? 2*pGroup : 1) * (IF_BF16 ? l1_k : l1_k * l1_m) +
                               line_stride),
                0,                          // sid
                vectorGroups,              // ndNum
                l1_m / vectorGroups,       // nValue   实际拷贝的行数
                l1_k,                       // dValue   实际拷贝的列数
                128 / vectorGroups * 128 *
                    2,  // srcNdMatrixStride, 拷贝两块之间间隔
                (IF_BF16 ? Kx * l1_k : l1_k),  // srcDValue 大矩阵的列数
                l1_m,                          // dstNzC0Stride 目标行数
                1,  // dstNzNStride  目标行之间间隔（1为连续）
                128 * BLOCK_SIZE /
                    vectorGroups  // dstNzMatrixStride, unused
            );

            }
            // 右矩阵搬运搬运一块
            if constexpr (!FIXED_PV) {
            copy_gm_to_cbuf_multi_nd2nz_b16(l1_b_buf,
                right_start_addr + i * l1_k * n_,
                0,     // sid
                1,     // ndNum
                l1_k,  // nValue   实际拷贝的行数
                l1_n,  // dValue   实际拷贝的列数
                0,     // srcNdMatrixStride, unused
                n_,    // srcDValue 大矩阵的列数
                l1_k,  // dstNzC0Stride 目标行数
                1,     // dstNzNStride  目标行之间间隔（1为连续）
                0      // dstNzMatrixStride, unused
            );
            set_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_b_);
            wait_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_b_);
            }
            set_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);
            if constexpr (FIXED_PV) {
                if (panel_acc_ && i == 0 && !src[idx].onStartSection) {

                    matmul_fp32({curr_rowmax + BASE_BLOCK_SIZE, result_gm + BASE_BLOCK_SIZE,
                                 result_gm + BASE_BLOCK_SIZE}, 0, false, 1);
                }
                wait_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_b_);
            } else {
            wait_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);
            }

            for (int32_t n_offset = 0; n_offset < l1_n; n_offset += SIZE_128) {
                auto l0_b_buf = reinterpret_cast<__cb__ T_RIGHT *>(ping_pong_flag_l0_b_ ? l0_b_pong_ : l0_b_ping_);
                // 右矩阵L0B常驻：
                wait_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_b_ + 2);
                if constexpr (FIXED_PV) {
                    load_cbuf_to_cb(l0_b_buf, l1_b_buf, 0, 64, 1, 0, 0, true, inc);
                } else {
                for (int nn = 0; nn < k0_ / SIZE_16; nn++) {
                    load_cbuf_to_cb(l0_b_buf + nn * n0_ * SIZE_16,
                        l1_b_buf + n_offset * l1_k + nn * SIZE_256,
                        0,               // baseIdx
                        n0_ / SIZE_16,   // repeat
                        l1_k / SIZE_16,  // srcStride  连续读为1
                        0,               // dstStride  连续写为0
                        0,               // sid
                        true,            // transpose
                        inc              // addr_cal_mode_t
                    );
                }
                }
                if constexpr (FIXED_PV) {
                    // V has reached L0B. P can still be arriving in L1.
            set_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_b_);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                } else {
                set_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_b_ + 2);
                wait_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_b_ + 2);
                }

                // 内循环按y方向遍历
                for (int32_t j = 0; j < Ky; j++) {
                    if constexpr (FIXED_PV) {
                        if (j == 1) {
                            wait_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);
                        }
                    }
                    bool l0_skip_flag = (l1_skip_flag && j == 0);
                    bool last_k = (i == Kx - 1 && j != 0) || (i == Kx - 1 && j == 0 && !upper_right) ||
                                  (upper_right && i == Kx - 2 && j == 0);  // 控制搬出的标志
                    auto l0_a_buf = reinterpret_cast<__ca__ T_LEFT *>(ping_pong_flag_l0_a_ ? l0_a_pong_ : l0_a_ping_);
                    auto l0_c_buf = j == 0 ? l0_c_pong_ : l0_c_ping_; // ping_pong_flag_l0_c_

                    // 左矩阵pingpong
                    wait_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_a_);
                    if (!l0_skip_flag) {
                        if constexpr (FIXED_PV) {
                            load_cbuf_to_ca(l0_a_buf, l1_a_buf + j * 128 * 128,
                                            0, 64, 1, 0, 0, false, inc);
                        } else {
                        for (int32_t jj = 0; jj < m0_ / SIZE_16; jj++) {
                            load_cbuf_to_ca(l0_a_buf + jj * k0_ * SIZE_16,
                                l1_a_buf + j * SIZE_128 * SIZE_128 + jj * SIZE_256,
                                0,               // baseIdx
                                k0_ / SIZE_16,   // repeat
                                l1_m / SIZE_16,  // srcStride
                                0,               // dstStride
                                0,               // sid
                                false,           // transpose
                                inc              // addr_cal_mode_t
                            );
                        }
                        }
                    }
                    set_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_a_);
                    // matmual
                    wait_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_a_);
                    if (panel_acc_) {
                        constexpr int panel = 32;
                        for (int row=0; row<128; row+=panel) {
                            auto accum=l0_c_buf+row*128;
                            mad(accum,l0_a_buf+row*128,l0_b_buf,
                                panel,128,128,last_k ? 3 : 2,0,0,l0_c_init_flag);
                            if (last_k) {
                                copy_matrix_cc_to_gm(result_gm+j*128*n_+n_offset+row*n_,
                                    accum,0,128,panel,n_,panel,3,NoQuant,0,false,true);
                            }
                        }
                    } else {
                    mad(l0_c_buf,
                        l0_a_buf,
                        l0_b_buf,
                        m0_,              // m
                        k0_,              // k
                        n0_,              // n
                        last_k ? 3 : 2,   // unitFlag
                        0,                // kDirectionAlign  fp32矩阵乘相关配置
                        0,                // cmatrixSource   l0c地址模式，默认1
                        l0_c_init_flag);  // cmatrixInitVal  1 l0c初始为0

                    if (last_k) {
                        // 无法判断那个核先算完，只能将GM初始为0，全部做atomic add
                        copy_matrix_cc_to_gm(
                            (IF_BF16 ? curr_rowmax : result_gm) +
                                j * SIZE_128 * n_ + n_offset,
                            l0_c_buf,
                            0,        // sid
                            n0_,      // NSize  结果矩阵的列
                            m0_,      // MSize  结果矩阵的行
                            n_,       // dstStride_dst_D  结果大矩阵的列
                            m0_,      // srcStride
                            3,        // UnitFlagMode
                            NoQuant,  // QuantPRE
                            0,        // ReLUPRE
                            false,    // channelSplit
                            true      // NZ2ND_EN
                        );
                        if constexpr (!FIXED_PV) {
                            set_flag(PIPE_M, PIPE_MTE2, EVENT_ID7);
                            wait_flag(PIPE_M, PIPE_MTE2, EVENT_ID7);
                        }
                    }
                    }
                    if constexpr (FIXED_PV) {
                        if (panel_acc_ && last_k && j == 0 && src[idx].onEndSection) {
                            set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
                            wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
                            // Rescale the first half from L1 while the last PV half drains.
                            StageDiagOperands({curr_rowsum, result_gm, result_gm}, 1);
                        }
                    }
                    set_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_a_);
                    ping_pong_flag_l0_a_ = 1 - ping_pong_flag_l0_a_;
                    ping_pong_flag_l0_c_ = 1 - ping_pong_flag_l0_c_;
                }
                set_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_b_ + 2);
                ping_pong_flag_l0_b_ = 1 - ping_pong_flag_l0_b_;
            }
            if constexpr (!FIXED_PV) {
            set_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_b_);
            }
            set_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_a_ + 2);

            ping_pong_flag_l1_a_ = 1 - ping_pong_flag_l1_a_;
            ping_pong_flag_l1_b_ = 1 - ping_pong_flag_l1_b_;
        }
        if constexpr (FIXED_PV) {
            // Either the QK prefetch or the rescale consumes this fence, never both.
            set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID6);
            partialPv_ = result_gm;
            partialPvPending_ = true;
        }
        if constexpr (!IF_BF16) {
            if (src[idx].onEndSection) {
                diag_matmul(src[idx].out, curr_rowsum, src[idx].ky, true);
            }
        }
        last_idx = src_len - 1;
    }
}


template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE, bool MIXED_QK>
__aicore__ __inline__ void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE, MIXED_QK>::StageDiagOperands(
    Addr_Matmul_Fp32 addr, int32_t slot)
{
    auto l1a_buf = slot ? l1_local_diag_ping_ : l1_local_diag_pong_;
    auto l1b_buf = slot ? l1_local_attention_ping_ : l1_local_attention_pong_;
    wait_flag(PIPE_MTE1, PIPE_MTE2, slot ? EVENT_ID4 : EVENT_ID5);
    // An 8x8 FP32 ND block is already one small-C0 NZ block in GM.
    constexpr uint16_t burst_blocks = DIAG_BLOCK_ELEMS * sizeof(float) / 32;
    constexpr uint16_t dst_gap = DIAG_TILE_ROWS * DIAG_C0 * sizeof(float) / 32;
    AscendC::GlobalTensor<float> packed;
    packed.SetGlobalBuffer(addr.left, DIAG_TILE_ROWS * DIAG_C0);
    AscendC::LocalTensor<float> diagonal(AscendC::TPosition::A1,
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(l1a_buf)), DIAG_TILE_ELEMS);
    if (panel_acc_) {
        // Four independent 32x32 diagonal panels instead of a dense 128x128 tile.
        for (int r = 0; r < 4; ++r) {
            AscendC::DataCopy(diagonal[r * 1024], packed[r * 256],
                AscendC::DataCopyParams{4, burst_blocks, 0, 32});
        }
    } else {
        AscendC::DataCopy(diagonal, packed,
            AscendC::DataCopyParams{DIAG_TILE_ROWS / DIAG_C0, burst_blocks, 0, dst_gap});
    }
    constexpr int R0 = 16;
    if (!pvInL1_) {
        copy_gm_to_cbuf_multi_nd2nz_b32s(l1b_buf, addr.right, 0, 128 / 16, R0, 128, R0 * 128, 128, R0, 1, R0 * 128);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, slot ? EVENT_ID4 : EVENT_ID5);
}

template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE, bool MIXED_QK>
__aicore__ __inline__ void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE, MIXED_QK>::matmul_fp32(
    Addr_Matmul_Fp32 addr, int32_t ping_flag, bool copy_out, int32_t ky_idx) {
    auto l0_c_buf = ky_idx == 0 ? l0_c_pong_ : l0_c_ping_;
    __cbuf__ float *l1a_buf = ping_flag ? l1_local_diag_ping_ : l1_local_diag_pong_;
    __cbuf__ float *l1b_buf = ping_flag ? l1_local_attention_ping_ : l1_local_attention_pong_;

    if (compact_diagonal_) {
        wait_flag(PIPE_MTE2, PIPE_MTE1, ping_flag ? EVENT_ID4 : EVENT_ID5);
    } else {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        copy_gm_to_cbuf_multi_nd2nz_b32s(l1a_buf, addr.left, 0, 1, 128, 128, 0, 128, 128, 1, 0);
        constexpr int R0 = 16;
        copy_gm_to_cbuf_multi_nd2nz_b32s(l1b_buf, addr.right, 0, 128 / 16, R0, 128, R0 * 128, 128, R0, 1, R0 * 128);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    }


    if (panel_acc_) {
        constexpr int tile = 32;
        constexpr int groups = 128 / tile;
        // Pipeline rescaling one 32-row panel at a time. Both halves use the same
        // L0 locations, so the second half waits only for the panel it overwrites.
        for (int g = 0; g < groups; ++g) {
            if (ky_idx == 1) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4 + g);
            else if (g == 0) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
            else if (g == 2) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
            for (int r = g * 2; r < (g + 1) * 2; ++r) {
                load_cbuf_to_cb_transpose(l0b_out + r * 2048, l1b_buf + r * 2048, 0, 8, 1, 0, inc, 7);
            }
            if (ky_idx == 0 && g == 0) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            auto a = l0a_diag + g * tile * tile;
            for (int m = 0; m < tile / 16; ++m) {
                load_cbuf_to_ca(a + m * 16 * tile, l1a_buf + g * 1024 + m * 128,
                                0, tile / 8, 2, 0, 0, false, inc);
            }
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
            // A fully padded panel needs no MAD or Fixpipe, but still returns its slot.
            if (!copy_out || TileHasOutput(addr, g * tile)) {
                auto block = l0_c_buf + g * tile * 128;
                const int32_t flag = copy_out ? (IsPartialOutputTile(addr, g * tile, tile) ? 0 : 3) : 2;
                mad(block, a, l0b_out + g * tile * 128, tile, tile, 128, flag, 0, 0, 1);
                if (copy_out) WriteBfloatOutput(addr, block, g * tile, tile, flag);
            }
            if (ky_idx == 0) {
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4 + g);
            } else if (g + 1 == groups / 2) {
                // The lower half of L0B is free. The diagonal uses only lower L0A.
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
            }
        }
        if (ky_idx == 1) {
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
            ping_pong_flag_l0_b_ = 0;
            ping_pong_flag_l0_a_ = 1;
        }
        set_flag(PIPE_MTE1, PIPE_MTE2, ping_flag ? EVENT_ID4 : EVENT_ID5);
        return;
    }
    int32_t ca_loops = 128 / 16;
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);

    for (int32_t row = 0; row < ca_loops; row++) {
        load_cbuf_to_ca(l0a_diag + row * 16 * 16 * 8, l1a_buf + row * 16 * 8, 0, 16, 8, 0, 0, false, inc);
    }

    for (int32_t row = 0; row < 8; row++) {
        load_cbuf_to_cb_transpose(l0b_out + row * 16 * 16 * 8, // dst,
            l1b_buf + row * 16 * 16 * 8, // src,
            0, // indexID,
            8, // repeat,
            1, // srcStride,
            0, // dstStride,
            inc, // addrmode,
            7 // dstFracStride
        );
    }
    if (compact_diagonal_) {
        set_flag(PIPE_MTE1, PIPE_MTE2, ping_flag ? EVENT_ID4 : EVENT_ID5);
    }
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);

    if (!copy_out || TileHasOutput(addr, 0)) {
        const int32_t flag = copy_out ? (IsPartialOutputTile(addr, 0, 128) ? 0 : 3) : 2;
        mad(l0_c_buf, l0a_diag, l0b_out, 128, 128, 128, flag, 0, 0,
            true // y == 0 ? true : false
        );

        if (copy_out) {
            if constexpr (MIXED_QK) {
                WriteBfloatOutput(addr, l0_c_buf, 0, 128, flag);
            } else {
                copy_matrix_cc_to_gm(addr.out, l0_c_buf, 0, 128, 128, 128, 128, 0b11, NoQuant, 0, false, true);
            }
        }
    }

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
}

template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE, bool MIXED_QK>
__aicore__ __inline__ void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE, MIXED_QK>::diag_matmul(
    __gm__ float *gm_base, __gm__ float *gm_diag, int32_t ky, bool copy_out) {
    int32_t ping_flag = 1;
    if (partialPvPending_) {
        WaitPartialPv();
    } else {
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
    }

    if (compact_diagonal_) {
        // Each operand pair has its own L1 bank. MTE2 can load the second
        // pair while MTE1/Cube consumes the first.
        if (!panel_acc_) StageDiagOperands({gm_diag, gm_base, gm_base}, 1);
        StageDiagOperands({gm_diag + BASE_BLOCK_SIZE, gm_base + BASE_BLOCK_SIZE,
            gm_base + BASE_BLOCK_SIZE}, 0);
    }
    for (int32_t y = 0; y < 2; y++) {
        Addr_Matmul_Fp32 addr;
        int32_t offset = y * BASE_BLOCK_SIZE;
        addr.left = gm_diag + offset;
        addr.right = gm_base + offset;
        addr.out = gm_base + offset;
        matmul_fp32(addr, ping_flag, copy_out, y);
        ping_flag = 1 - ping_flag;
    }
}

template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE, bool MIXED_QK>
template <typename T_LEFT, typename T_RIGHT, typename T_OUTPUT>
__aicore__ __inline__ void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE, MIXED_QK>::cube1_matmul_op(
    const Address::PhyAddrForwardCube1Online<T_LEFT, T_RIGHT, T_OUTPUT> *src, int64_t src_len)
{
    primed_ = nullptr;
    stagedSection_ = nullptr;
    if (paired_scores_ && upcoming_ && src_len > 0 && src[0].kx > 0) {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        primed_ = upcoming_;
        primedK_ = upcomingK_;
        stagedSection_ = nextSection_;
    }
    const int pGroup=paired_scores_ ? ((Y*F)%24==0 ? stripe_ : 1) : 1;
    for (int32_t idx = 0; idx < src_len; ++idx) {
        auto kx = src[idx].kx;
        auto ky = src[idx].ky;
        auto line_stride = src[idx].lineStride;
        int32_t m_loop = 1;   // 512/ 512 = 1
        int32_t n_loop = kx;  // 512/128 = 4
        auto l1_m_size_ = ky * 128;
        auto l1_k_size_ = 128;
        auto l1_n_size_ = 128;
        auto k_ = 128;
        auto n_ = 128;

        auto gm_a = src[idx].left;
        auto gm_b = src[idx].right;
        auto gm_c = src[idx].out;
        if (pGroup>1) gm_c += static_cast<int64_t>(cur_core_index%pGroup)*(32768-(static_cast<int64_t>(Address::MixedDenseBlocksPerRound(S2))*16384))+(pGroup-1)*(gm_c-src[0].out);
        if (paired_scores_) gm_c += ((gm_c - gm_S) / 32768 - static_cast<int64_t>(Y*F)*64) * pad_;
        bool upper_right = src[idx].upperRight;
        bool lower_left = src[idx].lowerLeft;

        for (int m_index = 0; m_index < m_loop; m_index++) {
            // Load A to L1
            auto l1_a = ping_pong_flag_l1_a_ ? l1_a_pong_ : l1_a_ping_;
            if (paired_scores_) {
                // Leave the packed Q pair in [192,256) KiB while PV uses [0,192).
                l1_a = reinterpret_cast<__cbuf__ TYPE *>(192 * 1024);
                if (cached_query_ != gm_a) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
#ifdef LASER_ATTENTION_RAW_BSND
                    if (N <= UINT16_MAX / 128) {
                        LoadQuery(l1_a, gm_a, 256, true);
                    } else
#endif
                    {
                        copy_gm_to_cbuf_multi_nd2nz_b16(l1_a,gm_a,0,16,16,128,2048,128,16,1,2048);
                    }
                    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                    cached_query_ = gm_a;
                }
            } else {
            wait_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_a_ + 2);
#ifdef LASER_ATTENTION_RAW_BSND
            if (N <= UINT16_MAX / 128) {
                LoadQuery(l1_a, gm_a, l1_m_size_, UseQueryStripes(ky));
            } else
#endif
            if (UseQueryStripes(ky)) {
                // Pack the whole 256-row Q pair once per section in L0A read order.
                copy_gm_to_cbuf_multi_nd2nz_b16(l1_a, gm_a, 0, 16, 16, 128,
                                                2048, 128, 16, 1, 2048);
            } else {
            copy_gm_to_cbuf_multi_nd2nz_b16(l1_a,
                gm_a,
                0,           // sid
                1,           // ndNum
                l1_m_size_,  // nValue   实际拷贝的行数 256
                l1_k_size_,  // dValue   实际拷贝的列数 128
                0,           // srcNdMatrixStride, unused
                l1_k_size_,  // srcDValue 大矩阵的列数
                l1_m_size_,  // dstNzC0Stride 目标行数
                1,           // dstNzNStride  目标行之间间隔（1为连续）
                0            // dstNzMatrixStride, unused
            );
            }
            set_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);
            wait_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);
            }

            if (paired_scores_) {
                // The previous PV consumes the two L0A halves separately.
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                load_cbuf_to_ca(l0_a_pong_, l1_a + 128 * 128, 0, 64, 1, 0, 0, false, inc);
            }
            // Stagger K reads across cores. Store each score at its original column
            // so the vector reduction still sees the same order.
            const int shift = paired_scores_ && n_loop > 0 ? cur_core_index % n_loop : 0;
            for (int n_index = 0; n_index < n_loop; n_index++) {
                int column = n_index + shift;
                if (column >= n_loop) column -= n_loop;
                bool upper_right_flag = (upper_right && n_index == n_loop - 1);
                auto l1_b = ping_pong_flag_l1_b_ ? l1_b_pong_ : l1_b_ping_;

                // Q resides at 192 KiB. Borrow both unused P banks for K.
                // Event IDs 2/3 track those same banks on the PV side.
                int recycleK = ping_pong_flag_l1_b_;
                if (paired_scores_) {
                    recycleK = n_index & 3;
                    if (recycleK == 2) l1_b = l1_a_ping_;
                    if (recycleK == 3) l1_b = l1_a_pong_;
                    if (recycleK == 0) l1_b = l1_b_ping_;
                    if (recycleK == 1) l1_b = l1_b_pong_;
                }
                wait_flag(PIPE_MTE1, PIPE_MTE2, recycleK);

                // Load B to L1
                copy_gm_to_cbuf_multi_nd2nz_b16(l1_b,
                    gm_b + column * l1_n_size_ * k_,
                    0,           // sid
                    1,           // ndNum
                    l1_k_size_,  // nValue   实际拷贝的行数
                    l1_n_size_,  // dValue   实际拷贝的列数
                    0,           // srcNdMatrixStride, unused
                    l1_n_size_,  // srcDValue 大矩阵的列数
                    l1_k_size_,  // dstNzC0Stride 目标行数
                    1,           // dstNzNStride  目标行之间间隔（1为连续）
                    0            // dstNzMatrixStride, unused
                );

                set_flag(PIPE_MTE2, PIPE_MTE1, recycleK);
                wait_flag(PIPE_MTE2, PIPE_MTE1, recycleK);

                // Stagger the V copies around the FP32 prefetch at the midpoint.
                if (idx == 0 && primed_) {
                    if (n_index == n_loop / 8) {
                        // Only overwriting V requires the previous PV consumer to finish.
                        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                        if (primedK_ > kFirstV) StageValue(kFirstV, 0);
                    }
                    if (n_index == n_loop * 3 / 8 && primedK_ > kSecondV) StageValue(kSecondV, 1);
                    if (n_index == n_loop * 6 / 8) {
                        if (stagedSection_) LoadValue(ValueSlot(2), stagedSection_);
                        else if (primedK_ > kThirdV) StageValue(kThirdV, 2);
                    }
                    // The first V prefetch already waited for all previous L1 reads
                    // (MTE1 -> MTE2, event 7). StageDiagOperands owns events 4/5.
                    if (partialPvPending_ && n_index == n_loop / 2) {
                        WaitPartialPv();
                        copy_gm_to_cbuf_multi_nd2nz_b32s(l1_local_attention_ping_, partialPv_, 0, 8, 16, 128, 2048, 128, 16, 1, 2048);
                        copy_gm_to_cbuf_multi_nd2nz_b32s(l1_local_attention_pong_, partialPv_ + BASE_BLOCK_SIZE, 0, 8, 16, 128, 2048, 128, 16, 1, 2048);
                        pvInL1_ = true;
                    }
                }
                if (paired_scores_) {
                    ComputeQueryPair(l1_b, gm_c + column * ((32768 + pad_) * pGroup), recycleK, n_index == 0);
                } else {
                    cube1_base_matmul(l1_a, l1_b, gm_c, ky, line_stride, upper_right_flag);
                    set_flag(PIPE_MTE1, PIPE_MTE2, recycleK);
                }
                ping_pong_flag_l1_b_ = 1 - ping_pong_flag_l1_b_;
                gm_c += paired_scores_ ? 0 : (IF_BF16 ? SIZE_128 : SIZE_128 * SIZE_128);
                // gm_b +=
            }

            if (paired_scores_ && idx == 0 && src_len == 2) {
                ffts_cross_core_sync(PIPE_FIX, 1 | (2 << 4) | (scoreEvent_ << 8));
                scoreEvent_ = scoreEvent_ == AIC2AIVFLAGID ? 9 : 10;
            }
            if (paired_scores_) {
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            } else {
                set_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_a_ + 2);
                ping_pong_flag_l1_a_ = 1 - ping_pong_flag_l1_a_;
            }
        }
    }
    if constexpr (MIXED_QK) {
        if (paired_scores_ && src_len) {
            upcoming_ = gm_V + (src[0].right - gm_K);
            upcomingK_ = src[0].kx;
            nextSection_ = src_len == 2 && src[1].kx > 0 ? gm_V + (src[1].right - gm_K) : nullptr;
        }
    }
}

template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE, bool MIXED_QK>
__aicore__ __inline__ void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE, MIXED_QK>::cube1_base_matmul(
    __cbuf__ TYPE *l1_a, __cbuf__ TYPE *l1_b,
    __gm__ WORKSPACE_TYPE *gm_out, int32_t ky, int32_t out_put_matrix_line_strid, bool upper_right_flag)
{
    auto l1_n_size_ = 128;
    auto l1_m_size_ = ky * 128;
    auto k0_ = 128;
    auto n0_ = 128;
    auto m0_ = 128;

    auto n_ = IF_BF16 ? out_put_matrix_line_strid / 128 : 128;

    for (int n_offset = 0; n_offset < l1_n_size_; n_offset += SIZE_128) {
        // Load b to L0
        auto l0_b = ping_pong_flag_l0_b_ ? l0_b_pong_ : l0_b_ping_;
        wait_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_b_ + 2);
        if (l1_n_size_ == SIZE_128) {
            load_cbuf_to_cb(l0_b,
                l1_b,
                0,                     // baseIdx
                k0_ * n0_ / SIZE_256,  // repeat
                1,                     // srcStride  连续读为1
                0,                     // dstStride  连续写为0
                0,                     // sid
                false,                 // transpose
                inc                    // addr_cal_mode_t
            );
        } else {
            for (int i = 0; i < k0_ / SIZE_16; i++) {
                load_cbuf_to_cb(l0_b + i * n0_ * SIZE_16,
                    l1_b + i * l1_n_size_ * SIZE_16 +
                        n_offset * SIZE_16,  // l1_b + i * l1_n_size_ * SIZE_16 + n_offset * SIZE_16
                    0,                       // baseIdx
                    n0_ / SIZE_16,           // repeat
                    1,                       // srcStride  连续读为1
                    0,                       // dstStride  连续写为0
                    0,                       // sid
                    false,                   // transpose
                    inc                      // addr_cal_mode_t
                );
            }
        }

        set_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_b_ + 2);
        wait_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_b_ + 2);

        for (int m_offset = 0; m_offset < l1_m_size_; m_offset += SIZE_128) {
            bool l0_skip_flag = (upper_right_flag && m_offset == 0);
            // Load a to L0
            auto l0_a = ping_pong_flag_l0_a_ ? l0_a_pong_ : l0_a_ping_;
            auto l0_c = ping_pong_flag_l0_c_ ? l0_c_pong_ : l0_c_ping_;

            wait_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_a_);
            if (!l0_skip_flag) {
                if (UseQueryStripes(ky)) {
                    load_cbuf_to_ca(l0_a, l1_a + m_offset * 128, 0, 64, 1, 0, 0, false, inc);
                } else {
                for (int32_t i = 0; i < m0_ / SIZE_16; i++) {
                    load_cbuf_to_ca(l0_a + i * k0_ * SIZE_16,
                        l1_a + m_offset * SIZE_16 + i * SIZE_256,  // l1_a + m_offset * SIZE_16 + i * SIZE_256
                        0,                                         // baseIdx
                        k0_ / SIZE_16,                             // repeat
                        l1_m_size_ / SIZE_16,                      // srcStride
                        0,                                         // dstStride
                        0,                                         // sid
                        false,                                     // transpose
                        inc                                        // addr_cal_mode_t
                    );
                }
                }
            }
            set_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_a_);

            wait_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_a_);
            if (!l0_skip_flag) {
                mad(l0_c,
                    l0_a,
                    l0_b,
                    m0_,  // m
                    k0_,  // k
                    n0_,  // n
                    3,    // unitFlag
                    0,    // kDirectionAlign  fp32矩阵乘相关配置
                    0,    // cmatrixSource   l0c地址模式，默认1
                    1);   // cmatrixInitVal  1 l0c初始为0
            }
            set_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_a_);

            auto out_offset = (m_offset / 128) * out_put_matrix_line_strid + n_offset;
            if (!l0_skip_flag) {
                copy_matrix_cc_to_gm(gm_out + out_offset,  // m_offset * n_ + n_offset
                    l0_c,
                    0,        // sid
                    n0_,      // NSize  结果矩阵的列
                    m0_,      // MSize  结果矩阵的行
                    n_,       // dstStride_dst_D  结果大矩阵的列
                    m0_,      // srcStride
                    3,        // UnitFlagMode
                    IF_BF16 ? NoQuant : F322F16,  // BF16 scores retain FP32.
                    0,        // ReLUPRE
                    false,    // channelSplit
                    true      // NZ2ND_EN
                );
            }
            ping_pong_flag_l0_c_ = 1 - ping_pong_flag_l0_c_;
            ping_pong_flag_l0_a_ = 1 - ping_pong_flag_l0_a_;
        }

        set_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_b_ + 2);
        ping_pong_flag_l0_b_ = 1 - ping_pong_flag_l0_b_;
    }
}

template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE, bool MIXED_QK>
__aicore__ __inline__ void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE, MIXED_QK>::RunPv(int64_t round)
{
    Address::PhyAddrForwardCube2Online<ValueType, ValueType, float> src[16];
    int64_t count = 0;
    address.addrMapping_cube2(gm_P, gm_V, gm_O, src, count, round);
    if constexpr (MIXED_QK) {
        // The dense mapper emits at most two sections of paired query tiles.
        if (compact_diagonal_ && (packedValue_ || paired_scores_ || (N == 3 && G == 1)) && D == 128 &&
            !qk_triangle && !sparseMode && (count == 1 || count == 2) &&
            src[0].ky == 2 && (count == 1 || src[1].ky == 2)) {
            cube2_matmul_op<true>(src, count, 1, round);
            return;
        }
    }
    cube2_matmul_op(src, count, 1, round);
}

template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE, bool MIXED_QK>
__aicore__ inline void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE, MIXED_QK>::Run() {
    set_padding(0);
    uint64_t config = 0x1;
    set_nd_para(config);

    uint64_t mode;
    uint64_t sync_config;
    is_syn = true;
    auto Z = address.get_total_rounds();
    const int sampleAt = QueryBalance::SampleRound(paired_scores_, S1, S2, Z, B, N);
    const int decideAt=sampleAt+sampleAt/6;
    uint64_t startTime=AscendC::GetSystemCycle();
    if (compact_diagonal_) {
        // These two L1 slots are exclusive to diagonal operands. Off-diagonal blocks
        // remain zero across all KV sections and both kinds of rescale.
        constexpr uint32_t start = 256 * 1024;
        AscendC::LocalTensor<float> slots(AscendC::TPosition::A1, start, 2 * DIAG_TILE_ELEMS);
        AscendC::InitConstValue<float>(slots, {2, DIAG_TILE_ELEMS * sizeof(float) / 32, 0, 0.0f});
    }
    if (paired_scores_) {
        // In the compact mapping only two sections per bank are live.
        // Keep max in slots 0/1,8/9, sum in 4/5,12/13 and mailbox in 15.
        // The released rowsum space absorbs score padding from the right.
        table_ = QueryBalance::Mailbox(rowmax_diag - cur_core_index * 16 * 32768);
        rowsum_diag = rowmax_diag + 4 * 32768;
        l1_local_diag_pong_ = l1_local_diag_ping_ + 4096;
    }
    PresetFlag();

    if (Z == 1) {
        for (int64_t roundId = 0; roundId < Z; roundId++) {
            if (address.is_running(roundId)) {
                Address::PhyAddrForwardCube1Online<TYPE, TYPE, WORKSPACE_TYPE> src[16];
                int64_t src_len = 0;
                address.addrMapping_cube1(gm_Q, gm_K, gm_S,  src, src_len, roundId);
                cube1_matmul_op(src, src_len);
            }
            if (is_syn) {
                mode = 2;
                sync_config = 1 | (mode << 4) | (scoreEvent_ << 8);
                ffts_cross_core_sync(PIPE_FIX, sync_config);

                BeginP(false);
            }

            if (address.is_running(roundId)) {
              RunPv(roundId);
            }
            FinishP();
            if constexpr (IF_BF16) {
              ffts_cross_core_sync(PIPE_FIX,
                                   1 | (2 << 4) | (CUBE_PV_READY_FLAG << 8));
            }
        }
    } else {

        for (int64_t roundId = 0; roundId < 2; roundId++) {

            if (address.is_running(roundId)) {
                Address::PhyAddrForwardCube1Online<TYPE, TYPE, WORKSPACE_TYPE> src[16];
                int64_t src_len = 0;
                address.addrMapping_cube1(gm_Q, gm_K, gm_S,  src, src_len, roundId);
                cube1_matmul_op(src, src_len);
            }
            if (paired_scores_) PublishScores(roundId);

            if (is_syn) {
                if (!paired_scores_ && roundId == 0) {
                    mode = 2;  // inner-group aic/aiv sync
                    sync_config = 1 | (mode << 4) | (AIC2AIVFLAGID << 8);
                    ffts_cross_core_sync(PIPE_FIX, sync_config);
                }
            }
        }
        // /**** cube2 + cube3 + cube1 ****/
        for (int64_t roundId = 2; roundId < Z; roundId++) {
            if(roundId==sampleAt){
              uint32_t dt=AscendC::GetSystemCycle()-startTime;
              AscendC::GlobalTensor<uint32_t> line;
              line.SetGlobalBuffer(table_+32*get_block_idx(),32);
              line.SetValue(0,dt);
              QueryBalance::Flush(line);
              pipe_barrier(PIPE_ALL);
              AscendC::CrossCoreSetFlag<0,PIPE_FIX>(8);
            }
            if(roundId==decideAt){
              AscendC::CrossCoreWaitFlag(8);
              QueryBalance::Distribute(table_, S1, address, B, N);
              Z=address.get_total_rounds();
            }


            if (is_syn) BeginP(true);
            if constexpr (IF_BF16) {
              // Reuse a PV slot only after the vector consumed it two rounds
              // ago.
              if (roundId > 3) {
                wait_flag_dev(VECTOR_OUTPUT_READY_FLAG);
              }
            }
            if (address.is_running(roundId - 2)) {
              RunPv(roundId - 2);
            }
            FinishP();
            if constexpr (IF_BF16) {
              ffts_cross_core_sync(PIPE_FIX,
                                   1 | (2 << 4) | (CUBE_PV_READY_FLAG << 8));
            }

            if (address.is_running(roundId)) {
                Address::PhyAddrForwardCube1Online<TYPE, TYPE, WORKSPACE_TYPE> src[16];
                int64_t src_len = 0;
                address.addrMapping_cube1(gm_Q, gm_K, gm_S,  src, src_len, roundId);
                cube1_matmul_op(src, src_len);
            }
            if (paired_scores_) PublishScores(roundId);
        }

        /**** (cube2 + cube3) * 2 ****/
        for (int64_t roundId = 0; roundId < 2; roundId++) {
            if (is_syn) BeginP(roundId == 0);
            if constexpr (IF_BF16) {
              if (roundId + Z > 3) {
                wait_flag_dev(VECTOR_OUTPUT_READY_FLAG);
              }
            }
            if (address.is_running(roundId + Z - 2)) {
              RunPv(roundId + Z - 2);
            }
            FinishP();
            if constexpr (IF_BF16) {
              ffts_cross_core_sync(PIPE_FIX,
                                   1 | (2 << 4) | (CUBE_PV_READY_FLAG << 8));
            }
        }
    }

    if constexpr (IF_BF16) {
      wait_flag_dev(VECTOR_OUTPUT_READY_FLAG);
      if (Z > 1) {
        wait_flag_dev(VECTOR_OUTPUT_READY_FLAG);
      }
    }
    WaitPartialPv();
    ClearFlag();
}

template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE, bool MIXED_QK>
__aicore__ inline void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE, MIXED_QK>::Init(__gm__ uint8_t *__restrict__ gm_Q,
        __gm__ uint8_t *__restrict__ gm_K,
        __gm__ uint8_t *__restrict__ gm_V, __gm__ uint8_t *__restrict__ gm_S,
        __gm__ uint8_t *__restrict__ gm_P, __gm__ float *__restrict__ gm_O,
        __gm__ float *__restrict__ gm_rowsum_diag, __gm__ float *__restrict__ gm_rowmax_diag,
        __gm__ float *__restrict__ gm_rowsum, int32_t Y, int32_t F, int32_t B,
        int32_t N, int32_t S1, int32_t S2, int32_t D, int32_t nG, int32_t qk_triangle, int32_t sparseMode,
        int32_t window_length, __gm__ uint8_t *final_out)
{
    this->gm_Q = (__gm__ TYPE *__restrict__)gm_Q;
    this->gm_K = (__gm__ TYPE *__restrict__)gm_K;
    this->gm_V = reinterpret_cast<__gm__ ValueType*>(gm_V);
    this->gm_S = (__gm__ WORKSPACE_TYPE *__restrict__)gm_S;
    this->gm_P = reinterpret_cast<__gm__ ValueType*>(gm_P);
    this->gm_O = gm_O;
    this->gm_final = reinterpret_cast<__gm__ bfloat16_t *>(final_out);

    this->Y = Y;
    if (this->Y == 0) {
        return;
    }
    this->F = F;
    this->B = B;
    this->N = N;
    this->S1 = S1;
    this->S2 = S2;
    this->D = D;
    this->nG = nG;
    if (this->nG == 0) {
        return;
    }
    this->G = N / nG;

    this->qk_triangle = qk_triangle;
    this->sparseMode = sparseMode;
    this->window_length = window_length;

    // 无mask
    if (qk_triangle == 0) {
        H1 = S1 / 128;
        H2 = S2 / 128;
        L = H1;  // 负责均衡
        column_per_core = H2 / Y;
        column_remain = H2 % Y;
    }
    // 有mask
    else {
        H1 = S1 / 128;
        H2 = S2 / 128;
        L = H1 / 2;  // 负责均衡
        column_per_core = (H2 + 1) / Y;
        column_remain = (H2 + 1) % Y;

        // sparse场景：行数、列数以及尾块需要重新设置 update
        if (this->sparseMode == 1) {
            H1 = S1 / 128;
            H2 = S2 / 128;
            W = this->window_length / 128;
            L = H1 - W / 2;
            column_per_core = (W + 1) / Y;
            column_remain = (W + 1) % Y;
        }
    }

    cur_core_index = get_block_idx();
    kThirdV += cur_core_index & 3;
    kSecondV += cur_core_index & 3;
    kFirstV += cur_core_index & 3;
    core_group_index = cur_core_index / Y;
    local_block_index = cur_core_index % Y;
    if (N < 0 || L < 0) {
        return;
    }
    if (N > std::numeric_limits<int32_t>::max() / L) {
        return;
    }
    row_per_batch = N * L;
    this->rowsum_gm = gm_rowsum;
    table_ = QueryBalance::Mailbox(reinterpret_cast<__gm__ float*>(gm_rowsum_diag));
    this->rowsum_diag = gm_rowsum_diag + cur_core_index * BASE_BLOCK_SIZE * 2 * MAX_SWITCH_TIME * 2;
    this->rowmax_diag = gm_rowmax_diag + cur_core_index * BASE_BLOCK_SIZE * 2 * MAX_SWITCH_TIME * 2;

    // 寻址模块的初始化
    address.init(this->B, this->N, this->S1, this->S2, 128,  this->G, this->qk_triangle,
        this->sparseMode, this->window_length);
    // 设置寻址模块核组信息
    const int32_t blocksPerRound = MIXED_QK ? Address::MixedDenseBlocksPerRound(S2) : (IF_BF16 ? 8 : 64);
    address.set_tiling(this->Y * this->F, cur_core_index, blocksPerRound, 2);
}

template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE, bool MIXED_QK>
__aicore__ inline void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE, MIXED_QK>::PresetFlag()
{
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    if (compact_diagonal_) {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
    }

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
}

template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE, bool MIXED_QK>
__aicore__ inline void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE, MIXED_QK>::ClearFlag()
{
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    if (compact_diagonal_) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
    }

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
}

} // namespace

#endif

#endif  // __CUBEFORWARD_H__
