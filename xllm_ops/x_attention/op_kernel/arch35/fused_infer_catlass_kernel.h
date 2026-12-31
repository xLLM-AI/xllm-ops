/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://gitcode.com/xLLM-AI/xllm_ops/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef X_ATTN_FUSED_FA_INFER_CATLASS_KERNEL_H
#define X_ATTN_FUSED_FA_INFER_CATLASS_KERNEL_H

#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "x_attention_common.h"
#include "kernel_operator.h"

using namespace Catlass;

// Fused shared + unshared decode attention kernel for A5 (Ascend950).
// Handles shared continuous KV (kvLen tokens) + unshared paged KV (decodeStep
// tokens per query token) in one kernel, finalizing directly to attn_out GM.
// Layout assumptions are fixed by host gating:
//   headDim == 128, groupSize in {2, 4}, maxDecodeStep in [1, 16],
//   beamSize % (128 / groupSize) == 0.
template <typename INPUT_T, typename KVLEN_T, int32_t GROUP_SIZE, int32_t GF = 1>
class FusedFaInferKernel {
    static_assert(GF == 1 || (GF == 2 && GROUP_SIZE == 4), "GF=2 requires GROUP_SIZE=4");

public:
    using ArchTag = Arch::Ascend950;
    using ElementP = INPUT_T;
    using ElementS = float;

    static constexpr int32_t HEAD_DIM = 128;
    static constexpr int32_t TT = 128 / GROUP_SIZE;
    static constexpr int32_t TP = (GF == 2 && GROUP_SIZE == 4) ? 8 : (16 / GROUP_SIZE);
    static constexpr int32_t M_UNSHARED = GROUP_SIZE * TP;
    static constexpr int32_t NU = TP * 16;
    static constexpr int32_t UNITS = (GF == 2 && GROUP_SIZE == 4) ? 4 : 8;
    static constexpr int32_t SHARED_M = 128;
    static constexpr int32_t SHARED_N = 256;
    static constexpr int32_t SHARED_K = 128;
    static constexpr int32_t SHARED_CHUNKS = SHARED_N / SHARED_K;
    static constexpr uint32_t SHARED_KV_BYTES = SHARED_N * HEAD_DIM * sizeof(ElementP);
    static constexpr uint32_t SHARED_P_BYTES = SHARED_M * SHARED_N * sizeof(ElementP);
    static constexpr uint32_t SHARED_S_BYTES = 64 * SHARED_N * sizeof(ElementS);
    static constexpr int32_t AIV_SHARED_ROWS = 64;
    static constexpr int32_t AIV_UNSHARED_ROWS = (GF == 2 && GROUP_SIZE == 4) ? 16 : 8;
    static constexpr uint32_t U_RING_SLOT_BYTES = AIV_UNSHARED_ROWS * sizeof(ElementS);
    static constexpr uint32_t UN_Q_BYTES = (GF == 2) ? 8192 : 4096;
    static constexpr uint32_t UN_K_BYTES = 32768;
    static constexpr uint32_t UN_P_BYTES = (GF == 2) ? 8192 : 4096;
    static constexpr uint8_t SYNC_MODE = 4;
    static constexpr uint16_t SYNC_QK_READY[2] = {0, 1};
    static constexpr uint16_t SYNC_SOFTMAX_READY[2] = {2, 3};
    static constexpr uint16_t SYNC_P_CONSUMED = 4;
    static constexpr uint16_t SYNC_QK_UB_RELEASE[2] = {5, 6};
    static constexpr uint16_t SYNC_PV_READY = 7;
    static constexpr uint16_t SYNC_PV_UB_RELEASE = 8;
    // Unshared double-buffered P / PV flags (counting semantics).
    static constexpr uint16_t SYNC_P_CONSUMED_U = 13;
    static constexpr uint16_t SYNC_PV_READY_U = 14;
    static constexpr uint16_t SYNC_PV_UB_RELEASE_U = 15;
    static constexpr int32_t UN_PV_SLOTS = (GF == 2) ? 2 : 1;
    // GF=2: shared S uses a single UB slot (single flag pair), unshared keeps double slots.
    static constexpr uint16_t SYNC_QK_READY_S = 0;
    static constexpr uint16_t SYNC_QK_UB_RELEASE_S = 5;
    static constexpr uint16_t S_READY_H[2] = {SYNC_QK_READY_S, 1};
    static constexpr uint16_t S_RELEASE_H[2] = {SYNC_QK_UB_RELEASE_S, 6};
    static constexpr uint32_t UB_S_HALF_FLOATS = (AIV_SHARED_ROWS / 2) * SHARED_N;
    static constexpr uint16_t SYNC_QK_READY_U[2] = {9, 10};
    static constexpr uint16_t SYNC_QK_UB_RELEASE_U[2] = {11, 12};
    static constexpr uint16_t QK_READY_U_FLAG[2] = {
        (GF == 2) ? SYNC_QK_READY_U[0] : SYNC_QK_READY[0],
        (GF == 2) ? SYNC_QK_READY_U[1] : SYNC_QK_READY[1]};
    static constexpr uint16_t QK_RELEASE_U_FLAG[2] = {
        (GF == 2) ? SYNC_QK_UB_RELEASE_U[0] : SYNC_QK_UB_RELEASE[0],
        (GF == 2) ? SYNC_QK_UB_RELEASE_U[1] : SYNC_QK_UB_RELEASE[1]};
    static constexpr float MIN_VALUE = -3e38f;
    static constexpr uint32_t REPEAT_STRIDE = 1;

    // L1 byte offsets (total 503,808B for GF=1; 507,904B for GF=2 <= 512KB)
    static constexpr uint32_t L1_Q = 0;
    static constexpr uint32_t L1_Q_STRIDE = 32768;
    static constexpr uint32_t L1_K_BASE = (GF == 2) ? 65536 : 32768;
    static constexpr uint32_t L1_K_STRIDE = 65536;
    static constexpr uint32_t L1_V_BASE = (GF == 2) ? 196608 : 163840;
    static constexpr uint32_t L1_V_STRIDE = 65536;
    static constexpr uint32_t L1_P = (GF == 2) ? 327680 : 294912;
    static constexpr uint32_t L1_QU_BASE = (GF == 2) ? 393216 : 360448;
    static constexpr uint32_t L1_QU_STRIDE = (GF == 2) ? 0 : 4096;
    static constexpr uint32_t L1_KU_BASE = (GF == 2) ? 401408 : 368640;
    static constexpr uint32_t L1_KU_STRIDE = (GF == 2) ? 0 : 32768;
    static constexpr uint32_t L1_VU_BASE = 434176;
    static constexpr uint32_t L1_VU_STRIDE = 32768;
    static constexpr uint32_t L1_PU = 499712;
    static constexpr uint32_t L1_PU_STRIDE = UN_P_BYTES;

    // L0 byte offsets
    static constexpr uint32_t L0A_Q = 0;
    static constexpr uint32_t L0A_P = 32768;
    static constexpr uint32_t L0C_SHARED_QK = 0;
    static constexpr uint32_t L0C_SHARED_PV = 131072;
    static constexpr uint32_t L0C_PV_ACC1 = (GF == 2) ? 196608 : 131072;
    static constexpr uint32_t L0C_UNSHARED_QK = (GF == 2) ? 65536 : 196608;
    static constexpr uint32_t L0C_UNSHARED_PV = (GF == 2) ? 73728 : 204800;

    // UB byte offsets (GF=1 total 251,840B; GF=2 total 240,256B)
    static constexpr uint32_t UB_S_SHARED = 0;
    static constexpr uint32_t UB_S_SHARED_STRIDE = (GF == 2) ? 0 : 65536;
    static constexpr uint32_t UB_S_UNSHARED = (GF == 2) ? 65536 : 131072;
    static constexpr uint32_t UB_S_UNSHARED_STRIDE = (GF == 2) ? 8192 : 4096;
    static constexpr uint32_t UB_PV_SHARED = (GF == 2) ? 81920 : 139264;
    static constexpr uint32_t UB_PV_UNSHARED = (GF == 2) ? 114688 : 172032;
    static constexpr uint32_t UB_PV_UNSHARED2 = 240384;
    static constexpr uint32_t UB_O_SHARED = (GF == 2) ? 122880 : 176128;
    static constexpr uint32_t UB_O_SHARED_STRIDE = 32768;
    static constexpr uint32_t UB_P = (GF == 2) ? 188416 : 208896;
    static constexpr uint32_t UB_MAX_STATE = (GF == 2) ? 221184 : 241664;
    static constexpr uint32_t UB_SUM_STATE = (GF == 2) ? 221696 : 241920;
    static constexpr uint32_t UB_NOW_MAX = (GF == 2) ? 222208 : 242176;
    static constexpr uint32_t UB_NOW_MAX2 = (GF == 2) ? 248576 : UB_NOW_MAX;
    static constexpr uint32_t UB_NOW_SUM = (GF == 2) ? 222464 : 242432;
    static constexpr uint32_t UB_NOW_SUM2 = 252160;
    static constexpr uint32_t UB_EXP_MAX_RING = (GF == 2) ? 222720 : 242688;
    static constexpr uint32_t UB_SNAP_MAX_RING = (GF == 2) ? 223488 : 243456;
    static constexpr uint32_t UB_SNAP_SUM_RING = (GF == 2) ? 224512 : 243968;
    static constexpr uint32_t UB_U_MAX_RING = (GF == 2) ? 225536 : 244480;
    static constexpr uint32_t UB_U_SUM_RING = (GF == 2) ? 225728 : 244576;
    static constexpr uint32_t UB_MASK = (GF == 2) ? 225920 : 244672;
    static constexpr uint32_t UB_OUT = (GF == 2) ? 227968 : 245696;
    static constexpr uint32_t UB_OUT_FLOAT = (GF == 2) ? 232064 : 247744;

    CATLASS_DEVICE FusedFaInferKernel(XAttentionTilingData* tilingData) : tilingData_(tilingData) {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(XAttnKernelCommonParams const& params) {
        Init(params);
        if ASCEND_IS_AIC {
            RunAic();
        }
        if ASCEND_IS_AIV {
            RunAiv();
        }
    }

private:
    Arch::Resource<ArchTag> resource;
    XAttentionTilingData* tilingData_;

    AscendC::GlobalTensor<INPUT_T> gQ_;
    AscendC::GlobalTensor<INPUT_T> gSharedK_;
    AscendC::GlobalTensor<INPUT_T> gSharedV_;
    AscendC::GlobalTensor<INPUT_T> gUnsharedK_;
    AscendC::GlobalTensor<INPUT_T> gUnsharedV_;
    AscendC::GlobalTensor<INPUT_T> gO_;
    AscendC::GlobalTensor<KVLEN_T> sharedKvLensGm_;
    AscendC::GlobalTensor<int32_t> unsharedBlockTableGm_;
    AscendC::GlobalTensor<KVLEN_T> decodeStepGm_;

    // L1 tensors
    AscendC::LocalTensor<ElementP> qL1T_[2];
    AscendC::LocalTensor<ElementP> kL1T_[2];
    AscendC::LocalTensor<ElementP> vL1T_[2];
    AscendC::LocalTensor<ElementP> pL1T_;
    AscendC::LocalTensor<ElementP> qUL1T_[2];
    AscendC::LocalTensor<ElementP> kUL1T_[2];
    AscendC::LocalTensor<ElementP> vUL1T_[2];
    AscendC::LocalTensor<ElementP> pUL1T_[2];

    // L0 tensors
    AscendC::LocalTensor<ElementP> qL0AT_;
    AscendC::LocalTensor<ElementP> pL0AT_;
    AscendC::LocalTensor<ElementP> kL0BT_;
    AscendC::LocalTensor<ElementP> kL0BT1_;
    AscendC::LocalTensor<ElementS> sL0CT_;
    AscendC::LocalTensor<ElementS> sL0CT1_;
    AscendC::LocalTensor<ElementS> pvSharedL0CT_;
    AscendC::LocalTensor<ElementS> pvSharedL0CT1_;
    AscendC::LocalTensor<ElementS> sUL0CT_;
    AscendC::LocalTensor<ElementS> pvUL0CT_;

    // UB tensors
    AscendC::LocalTensor<ElementS> sSharedT_[2];
    AscendC::LocalTensor<ElementS> sUnsharedT_[2];
    AscendC::LocalTensor<ElementS> pvSharedT_;
    AscendC::LocalTensor<ElementS> pvUnsharedT_[UN_PV_SLOTS];
    AscendC::LocalTensor<ElementS> oSharedT_[GF];
    AscendC::LocalTensor<ElementP> pT_;
    AscendC::LocalTensor<ElementS> maxStateT_[GF];
    AscendC::LocalTensor<ElementS> sumStateT_[GF];
    AscendC::LocalTensor<ElementS> nowMaxT_;
    AscendC::LocalTensor<ElementS> nowMax2T_;
    AscendC::LocalTensor<ElementS> nowSumT_;
    AscendC::LocalTensor<ElementS> nowSum2T_;
    AscendC::LocalTensor<ElementS> expMaxRingT_[3];
    AscendC::LocalTensor<ElementS> snapMaxRingT_[2 * GF];
    AscendC::LocalTensor<ElementS> snapSumRingT_[2 * GF];
    AscendC::LocalTensor<ElementS> uMaxRingT_[3];
    AscendC::LocalTensor<ElementS> uSumRingT_[3];
    AscendC::LocalTensor<uint8_t> maskT_;
    AscendC::LocalTensor<ElementP> outT_;
    AscendC::LocalTensor<ElementS> outFloatT_;

    // metadata
    int32_t batchSize_{0};
    int32_t beamSize_{0};
    int32_t qHeads_{0};
    int32_t kvHeads_{0};
    int32_t maxDecodeStep_{0};
    int32_t kvBatchStride_{0};
    int32_t tasksPerBatchHead_{0};
    int32_t totalTasks_{0};
    int32_t coreNum_{0};
    int32_t coreIdx_{0};
    int32_t subVecIdx_{0};
    float scaleValue_{1.0f};
    int32_t cachedKvBatchId_{-1};
    int32_t cachedKvLen_{0};
    int32_t cachedKvBatchOffset_{0};
    int32_t cachedBlockTableBatch_{-1};
    int32_t cachedBlockId_{0};
    int32_t decodeStep_{0};
    bool fastU_{false};

    CATLASS_DEVICE void Init(XAttnKernelCommonParams const& params) {
        gQ_.SetGlobalBuffer((__gm__ INPUT_T*)params.q);
        gSharedK_.SetGlobalBuffer((__gm__ INPUT_T*)params.sharedK);
        gSharedV_.SetGlobalBuffer((__gm__ INPUT_T*)params.sharedV);
        gUnsharedK_.SetGlobalBuffer((__gm__ INPUT_T*)params.unsharedK);
        gUnsharedV_.SetGlobalBuffer((__gm__ INPUT_T*)params.unsharedV);
        gO_.SetGlobalBuffer((__gm__ INPUT_T*)params.o);
        sharedKvLensGm_.SetGlobalBuffer((__gm__ KVLEN_T*)params.sharedKvLens);
        unsharedBlockTableGm_.SetGlobalBuffer((__gm__ int32_t*)params.unsharedBlockTable);
        decodeStepGm_.SetGlobalBuffer((__gm__ KVLEN_T*)params.decodeStep);

        batchSize_ = tilingData_->baseInfo.batchSize;
        beamSize_ = tilingData_->baseInfo.beamSize;
        qHeads_ = tilingData_->baseInfo.qHeads;
        kvHeads_ = tilingData_->baseInfo.kvHeads;
        maxDecodeStep_ = tilingData_->baseInfo.maxDecodeStep;
        kvBatchStride_ = tilingData_->unsharedInfo.kvBatchStride;
        scaleValue_ = tilingData_->baseInfo.scaleValue;
        coreNum_ = tilingData_->sharedInfo.usedCoreNum;
        coreIdx_ = AscendC::GetBlockIdx();
        subVecIdx_ = 0;
        if ASCEND_IS_AIV {
            coreIdx_ = coreIdx_ / 2;
            subVecIdx_ = AscendC::GetSubBlockIdx();
        }
        tasksPerBatchHead_ = beamSize_ / TT;
        totalTasks_ = batchSize_ * kvHeads_ * tasksPerBatchHead_;

        qL1T_[0] = resource.l1Buf.template GetBufferByByte<ElementP>(L1_Q);
        if constexpr (GF == 2) {
            qL1T_[1] = resource.l1Buf.template GetBufferByByte<ElementP>(L1_Q + L1_Q_STRIDE);
        }
        for (int32_t i = 0; i < 2; ++i) {
            kL1T_[i] = resource.l1Buf.template GetBufferByByte<ElementP>(L1_K_BASE + i * L1_K_STRIDE);
            vL1T_[i] = resource.l1Buf.template GetBufferByByte<ElementP>(L1_V_BASE + i * L1_V_STRIDE);
            qUL1T_[i] = resource.l1Buf.template GetBufferByByte<ElementP>(L1_QU_BASE + i * L1_QU_STRIDE);
            kUL1T_[i] = resource.l1Buf.template GetBufferByByte<ElementP>(L1_KU_BASE + i * L1_KU_STRIDE);
            vUL1T_[i] = resource.l1Buf.template GetBufferByByte<ElementP>(L1_VU_BASE + i * L1_VU_STRIDE);
        }
        pL1T_ = resource.l1Buf.template GetBufferByByte<ElementP>(L1_P);
        for (int32_t i = 0; i < 2; ++i) {
            pUL1T_[i] = resource.l1Buf.template GetBufferByByte<ElementP>(L1_PU + i * L1_PU_STRIDE);
        }

        qL0AT_ = resource.l0ABuf.template GetBufferByByte<ElementP>(L0A_Q);
        pL0AT_ = resource.l0ABuf.template GetBufferByByte<ElementP>(L0A_P);
        kL0BT_ = resource.l0BBuf.template GetBufferByByte<ElementP>(0);
        kL0BT1_ = resource.l0BBuf.template GetBufferByByte<ElementP>(32768);
        sL0CT_ = resource.l0CBuf.template GetBufferByByte<ElementS>(L0C_SHARED_QK);
        sL0CT1_ = resource.l0CBuf.template GetBufferByByte<ElementS>(L0C_SHARED_QK + 65536);
        pvSharedL0CT_ = resource.l0CBuf.template GetBufferByByte<ElementS>(L0C_SHARED_PV);
        pvSharedL0CT1_ = resource.l0CBuf.template GetBufferByByte<ElementS>(L0C_PV_ACC1);
        sUL0CT_ = resource.l0CBuf.template GetBufferByByte<ElementS>(L0C_UNSHARED_QK);
        pvUL0CT_ = resource.l0CBuf.template GetBufferByByte<ElementS>(L0C_UNSHARED_PV);

        for (int32_t i = 0; i < 2; ++i) {
            sSharedT_[i] =
                resource.ubBuf.template GetBufferByByte<ElementS>(UB_S_SHARED + i * UB_S_SHARED_STRIDE);
            sUnsharedT_[i] =
                resource.ubBuf.template GetBufferByByte<ElementS>(UB_S_UNSHARED + i * UB_S_UNSHARED_STRIDE);
        }
        for (int32_t i = 0; i < 2 * GF; ++i) {
            snapMaxRingT_[i] = resource.ubBuf.template GetBufferByByte<ElementS>(UB_SNAP_MAX_RING + i * 256);
            snapSumRingT_[i] = resource.ubBuf.template GetBufferByByte<ElementS>(UB_SNAP_SUM_RING + i * 256);
        }
        pvSharedT_ = resource.ubBuf.template GetBufferByByte<ElementS>(UB_PV_SHARED);
        pvUnsharedT_[0] = resource.ubBuf.template GetBufferByByte<ElementS>(UB_PV_UNSHARED);
        if constexpr (UN_PV_SLOTS == 2) {
            pvUnsharedT_[1] = resource.ubBuf.template GetBufferByByte<ElementS>(UB_PV_UNSHARED2);
        }
        for (int32_t i = 0; i < GF; ++i) {
            oSharedT_[i] = resource.ubBuf.template GetBufferByByte<ElementS>(UB_O_SHARED + i * UB_O_SHARED_STRIDE);
            maxStateT_[i] = resource.ubBuf.template GetBufferByByte<ElementS>(UB_MAX_STATE + i * 256);
            sumStateT_[i] = resource.ubBuf.template GetBufferByByte<ElementS>(UB_SUM_STATE + i * 256);
        }
        pT_ = resource.ubBuf.template GetBufferByByte<ElementP>(UB_P);
        nowMaxT_ = resource.ubBuf.template GetBufferByByte<ElementS>(UB_NOW_MAX);
        nowMax2T_ = resource.ubBuf.template GetBufferByByte<ElementS>(UB_NOW_MAX2);
        nowSumT_ = resource.ubBuf.template GetBufferByByte<ElementS>(UB_NOW_SUM);
        nowSum2T_ = resource.ubBuf.template GetBufferByByte<ElementS>(UB_NOW_SUM2);
        for (int32_t i = 0; i < 3; ++i) {
            expMaxRingT_[i] = resource.ubBuf.template GetBufferByByte<ElementS>(UB_EXP_MAX_RING + i * 256);
            uMaxRingT_[i] =
                resource.ubBuf.template GetBufferByByte<ElementS>(UB_U_MAX_RING + i * U_RING_SLOT_BYTES);
            uSumRingT_[i] =
                resource.ubBuf.template GetBufferByByte<ElementS>(UB_U_SUM_RING + i * U_RING_SLOT_BYTES);
        }
        maskT_ = resource.ubBuf.template GetBufferByByte<uint8_t>(UB_MASK);
        outT_ = resource.ubBuf.template GetBufferByByte<ElementP>(UB_OUT);
        outFloatT_ = resource.ubBuf.template GetBufferByByte<ElementS>(UB_OUT_FLOAT);
    }

    CATLASS_DEVICE int32_t GetKvLen(int32_t batchId) {
        if (batchId != cachedKvBatchId_) {
            int32_t newKvLen = sharedKvLensGm_.GetValue(batchId);
            if (cachedKvBatchId_ >= 0 && batchId == cachedKvBatchId_ + 1) {
                cachedKvBatchOffset_ += cachedKvLen_;
            } else {
                int32_t batchOffset = 0;
                for (int32_t b = 0; b < batchId; ++b) {
                    batchOffset += sharedKvLensGm_.GetValue(b);
                }
                cachedKvBatchOffset_ = batchOffset;
            }
            cachedKvBatchId_ = batchId;
            cachedKvLen_ = newKvLen;
        }
        return cachedKvLen_;
    }

    CATLASS_DEVICE int32_t GetBlockId(int32_t batchId) {
        if (batchId != cachedBlockTableBatch_) {
            cachedBlockId_ = unsharedBlockTableGm_.GetValue(batchId);
            cachedBlockTableBatch_ = batchId;
        }
        return cachedBlockId_;
    }

    struct UnitDesc {
        bool isShared = false;
        int32_t flatIdx = 0;
        int32_t taskSeq = 0;
        int32_t taskId = 0;
        int32_t batch = 0;
        int32_t kvHead = 0;
        int32_t tokenBlock = 0;
        int32_t taskTokenStart = 0;
        int32_t kvLen = 0;
        int32_t sharedUnits = 0;
        int32_t su = 0;
        int32_t uu = 0;
        int32_t validN = 0;
        int64_t kvBase = 0;
        int32_t blockId = 0;
        int32_t snapSlot = 0;
        int32_t slot = 0;
        int32_t blockInGroup = 0;
        bool isFirstShared = false;
        bool isLastShared = false;
        bool isFirstUnshared = false;
        bool initUnsharedOnly = false;
        int32_t kSlot = 0;
    };

    struct GroupDesc {
        int32_t taskId = 0;
        int32_t taskSeq = 0;
        int32_t batch = 0;
        int32_t kvHead = 0;
        int32_t tokenBlock = 0;
        int32_t taskTokenStart = 0;
        int32_t kvLen = 0;
        int32_t kvBatchOffset = 0;
        int32_t sharedUnits = 0;
        int32_t blockId = 0;
        int32_t unitIdx = 0;
        bool valid = false;
    };

    struct CursorState {
        int32_t taskId = 0;
        int32_t taskEnd = 0;
        int32_t taskSeq = 0;
        int32_t batch = 0;
        int32_t kvHead = 0;
        int32_t tokenBlock = 0;
        int32_t taskTokenStart = 0;
        int32_t kvLen = 0;
        int32_t kvBatchOffset = 0;
        int32_t sharedUnits = 0;
        int32_t blockId = 0;
        int32_t su = 0;
        int32_t uu = 0;
        int32_t blockInGroup = 0;
        bool phaseShared = false;
        bool done = true;
        GroupDesc gS;
        GroupDesc gU;
        int32_t phase = 3;
        int32_t sEmit = 0;
        int32_t uEmit = 0;
    };

    CATLASS_DEVICE void CursorLoadTask(CursorState& c, bool loadBlock) {
        c.tokenBlock = c.taskId % tasksPerBatchHead_;
        int32_t t1 = c.taskId / tasksPerBatchHead_;
        c.kvHead = t1 % kvHeads_;
        c.batch = t1 / kvHeads_;
        c.taskTokenStart = c.tokenBlock * TT;
        c.kvLen = GetKvLen(c.batch);
        c.kvBatchOffset = cachedKvBatchOffset_;
        c.sharedUnits = (c.kvLen + SHARED_N - 1) / SHARED_N;
        if (loadBlock) {
            c.blockId = GetBlockId(c.batch);
        } else {
            c.blockId = 0;
        }
        c.su = 0;
        c.uu = 0;
        c.blockInGroup = 0;
        c.phaseShared = (c.sharedUnits > 0);
    }

    CATLASS_DEVICE void GroupLoad(GroupDesc& g, int32_t taskId, int32_t taskSeq, bool loadBlock) {
        g.taskId = taskId;
        g.taskSeq = taskSeq;
        g.tokenBlock = taskId % tasksPerBatchHead_;
        int32_t t1 = taskId / tasksPerBatchHead_;
        g.kvHead = t1 % kvHeads_;
        g.batch = t1 / kvHeads_;
        g.taskTokenStart = g.tokenBlock * TT;
        g.kvLen = GetKvLen(g.batch);
        g.kvBatchOffset = cachedKvBatchOffset_;
        g.sharedUnits = (g.kvLen + SHARED_N - 1) / SHARED_N;
        g.blockId = loadBlock ? GetBlockId(g.batch) : 0;
        g.unitIdx = 0;
        g.valid = true;
    }

    CATLASS_DEVICE void GroupAdvance(const CursorState& c, GroupDesc& g, bool loadBlock) {
        int32_t next = g.taskId + GF;
        if (next < c.taskEnd) {
            GroupLoad(g, next, g.taskSeq + 1, loadBlock);
        } else {
            g.valid = false;
            g.unitIdx = 0;
        }
    }

    CATLASS_DEVICE void FillSharedDesc(UnitDesc& d, const GroupDesc& g, int32_t idx) {
        int32_t su = idx / GF;
        int32_t block = idx % GF;
        d.isShared = true;
        d.taskSeq = g.taskSeq;
        d.taskId = g.taskId + block;
        d.batch = g.batch;
        d.kvHead = g.kvHead;
        d.tokenBlock = g.tokenBlock + block;
        d.taskTokenStart = g.taskTokenStart + block * TT;
        d.kvLen = g.kvLen;
        d.sharedUnits = g.sharedUnits;
        d.blockId = g.blockId;
        d.blockInGroup = block;
        d.snapSlot = (g.taskSeq & 1) * GF + block;
        d.su = su;
        d.uu = 0;
        int32_t kvStart = su * SHARED_N;
        int32_t valid = g.kvLen - kvStart;
        if (valid > SHARED_N) {
            valid = SHARED_N;
        }
        d.validN = valid;
        d.kvBase = ((int64_t)(g.kvBatchOffset + kvStart) * kvHeads_ + g.kvHead) * HEAD_DIM;
        d.isFirstShared = (su == 0);
        d.isLastShared = (su == g.sharedUnits - 1);
        d.isFirstUnshared = false;
        d.initUnsharedOnly = false;
    }

    CATLASS_DEVICE void FillUnsharedDesc(UnitDesc& d, const GroupDesc& g, int32_t idx) {
        int32_t uu = idx % UNITS;
        int32_t block = idx / UNITS;
        d.isShared = false;
        d.taskSeq = g.taskSeq;
        d.taskId = g.taskId + block;
        d.batch = g.batch;
        d.kvHead = g.kvHead;
        d.tokenBlock = g.tokenBlock + block;
        d.taskTokenStart = g.taskTokenStart + block * TT;
        d.kvLen = g.kvLen;
        d.sharedUnits = g.sharedUnits;
        d.blockId = g.blockId;
        d.blockInGroup = block;
        d.snapSlot = (g.taskSeq & 1) * GF + block;
        d.su = 0;
        d.uu = uu;
        d.validN = decodeStep_;
        d.kvBase = 0;
        d.isFirstShared = false;
        d.isLastShared = false;
        d.isFirstUnshared = (uu == 0);
        d.initUnsharedOnly = (uu == 0 && g.sharedUnits == 0);
    }

    CATLASS_DEVICE void CursorInit(CursorState& c, bool loadBlock) {
        c.taskSeq = 0;
        if constexpr (GF == 1) {
            c.taskId = coreIdx_;
            c.taskEnd = totalTasks_;
            c.done = (c.taskId >= totalTasks_);
            if (!c.done) {
                CursorLoadTask(c, loadBlock);
            }
        } else {
            int32_t tasksPerCore = totalTasks_ / coreNum_;
            c.taskId = coreIdx_ * tasksPerCore;
            c.taskEnd = c.taskId + tasksPerCore;
            c.gS = GroupDesc();
            c.gU = GroupDesc();
            c.phase = 3;
            c.sEmit = 0;
            c.uEmit = 0;
            if (c.taskId < c.taskEnd) {
                GroupLoad(c.gS, c.taskId, 0, loadBlock);
                GroupLoad(c.gU, c.taskId, 0, loadBlock);
                c.phase = 0;
                c.done = false;
            } else {
                c.done = true;
            }
        }
    }

    CATLASS_DEVICE bool CursorNext(CursorState& c, UnitDesc& d, int32_t flatIdx, bool loadBlock) {
        if (c.done) {
            return false;
        }
        d.flatIdx = flatIdx;
        d.slot = 0;
        if constexpr (GF == 2) {
            const int32_t nu = UNITS * GF;
            if (c.phase == 0) {
                if (!c.gS.valid) {
                    c.phase = 2;
                } else if (c.gS.sharedUnits == 0) {
                    GroupAdvance(c, c.gS, loadBlock);
                    c.phase = 1;
                } else {
                    int32_t idx = c.gS.unitIdx++;
                    FillSharedDesc(d, c.gS, idx);
                    if (c.gS.unitIdx >= c.gS.sharedUnits * GF) {
                        GroupAdvance(c, c.gS, loadBlock);
                        c.phase = 1;
                    }
                    return true;
                }
            }
            if (c.phase == 1) {
                if (!c.gS.valid) {
                    c.phase = 2;
                } else {
                    int32_t ns = c.gS.sharedUnits * GF;
                    bool emitU = false;
                    if (ns == 0 || c.sEmit >= ns) {
                        emitU = true;
                    } else {
                        int32_t target = ((c.sEmit + 1) * nu) / ns;
                        emitU = (c.uEmit < target && c.uEmit < nu);
                    }
                    if (emitU) {
                        if (!c.gU.valid) {
                            c.phase = 2;
                        } else {
                            int32_t idx = c.gU.unitIdx++;
                            FillUnsharedDesc(d, c.gU, idx);
                            c.uEmit++;
                            if (c.uEmit >= nu && (ns == 0 || c.sEmit >= ns)) {
                                GroupAdvance(c, c.gU, loadBlock);
                                GroupAdvance(c, c.gS, loadBlock);
                                c.sEmit = 0;
                                c.uEmit = 0;
                            }
                            return true;
                        }
                    } else {
                        int32_t idx = c.gS.unitIdx++;
                        FillSharedDesc(d, c.gS, idx);
                        c.sEmit++;
                        if (c.sEmit >= ns && c.uEmit >= nu) {
                            GroupAdvance(c, c.gU, loadBlock);
                            GroupAdvance(c, c.gS, loadBlock);
                            c.sEmit = 0;
                            c.uEmit = 0;
                        }
                        return true;
                    }
                }
            }
            if (!c.gU.valid) {
                c.phase = 3;
                c.done = true;
                return false;
            }
            int32_t idx = c.gU.unitIdx++;
            FillUnsharedDesc(d, c.gU, idx);
            c.uEmit++;
            if (c.uEmit >= nu) {
                GroupAdvance(c, c.gU, loadBlock);
                c.uEmit = 0;
                c.phase = 3;
                c.done = true;
            }
            return true;
        }
        d.taskSeq = c.taskSeq;
        d.taskId = c.taskId;
        d.batch = c.batch;
        d.kvHead = c.kvHead;
        d.tokenBlock = c.tokenBlock;
        d.taskTokenStart = c.taskTokenStart;
        d.kvLen = c.kvLen;
        d.sharedUnits = c.sharedUnits;
        d.blockId = c.blockId;
        d.isShared = c.phaseShared;
        d.blockInGroup = 0;
        d.snapSlot = c.taskSeq & 1;
        if (c.phaseShared) {
            d.su = c.su;
            d.uu = 0;
            int32_t kvStart = c.su * SHARED_N;
            int32_t valid = c.kvLen - kvStart;
            if (valid > SHARED_N) {
                valid = SHARED_N;
            }
            d.validN = valid;
            d.kvBase = ((int64_t)(c.kvBatchOffset + kvStart) * kvHeads_ + c.kvHead) * HEAD_DIM;
            d.isFirstShared = (c.su == 0);
            d.isLastShared = (c.su == c.sharedUnits - 1);
            d.isFirstUnshared = false;
            d.initUnsharedOnly = false;
            c.su++;
            if (c.su >= c.sharedUnits) {
                c.phaseShared = false;
                c.uu = 0;
            }
        } else {
            d.su = 0;
            d.uu = c.uu;
            d.validN = decodeStep_;
            d.kvBase = 0;
            d.isFirstShared = false;
            d.isLastShared = false;
            d.isFirstUnshared = (c.uu == 0);
            d.initUnsharedOnly = (c.uu == 0 && c.sharedUnits == 0);
            c.uu++;
            if (c.uu >= UNITS) {
                c.taskId += coreNum_;
                c.taskSeq++;
                if (c.taskId < totalTasks_) {
                    CursorLoadTask(c, loadBlock);
                } else {
                    c.done = true;
                }
            }
        }
        return true;
    }

    CATLASS_DEVICE void InitL1Zero() {
        AscendC::InitConstValueParams<uint16_t> p;
        p.repeatTimes = 1;
        p.dstGap = 0;
        p.initValue = 0;
        p.blockNum = 32768 / 32;
        for (int32_t i = 0; i < GF; ++i) {
            AscendC::InitConstValue(qL1T_[i].template ReinterpretCast<uint16_t>(), p);
        }
        p.blockNum = SHARED_KV_BYTES / 32;
        for (int32_t i = 0; i < 2; ++i) {
            AscendC::InitConstValue(kL1T_[i].template ReinterpretCast<uint16_t>(), p);
            AscendC::InitConstValue(vL1T_[i].template ReinterpretCast<uint16_t>(), p);
        }
        p.blockNum = SHARED_P_BYTES / 32;
        AscendC::InitConstValue(pL1T_.template ReinterpretCast<uint16_t>(), p);
        p.blockNum = UN_Q_BYTES / 32;
        for (int32_t i = 0; i < 2; ++i) {
            AscendC::InitConstValue(qUL1T_[i].template ReinterpretCast<uint16_t>(), p);
        }
        p.blockNum = UN_P_BYTES / 32;
        for (int32_t i = 0; i < 2; ++i) {
            AscendC::InitConstValue(pUL1T_[i].template ReinterpretCast<uint16_t>(), p);
        }
        p.blockNum = UN_K_BYTES / 32;
        for (int32_t i = 0; i < 2; ++i) {
            AscendC::InitConstValue(kUL1T_[i].template ReinterpretCast<uint16_t>(), p);
            AscendC::InitConstValue(vUL1T_[i].template ReinterpretCast<uint16_t>(), p);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // ---------------------------------------------------------------------
    // AIC path
    // ---------------------------------------------------------------------
    CATLASS_DEVICE void PrefetchSharedQ(const UnitDesc& d) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        if constexpr (GF == 2) {
            for (int32_t b = 0; b < GF; ++b) {
                int64_t qOff =
                    ((int64_t)(d.batch * beamSize_ + d.taskTokenStart + b * TT) * qHeads_ +
                     (d.kvHead * GROUP_SIZE)) * HEAD_DIM;
                AscendC::Nd2NzParams nd;
                nd.ndNum = GROUP_SIZE / 2;
                nd.nValue = TT;
                nd.dValue = HEAD_DIM;
                nd.srcNdMatrixStride = 2 * HEAD_DIM;
                nd.srcDValue = qHeads_ * HEAD_DIM;
                nd.dstNzC0Stride = SHARED_M;
                nd.dstNzNStride = 1;
                nd.dstNzMatrixStride = TT * 16;
                AscendC::DataCopy(qL1T_[b], gQ_[qOff], nd);
                AscendC::DataCopy(qL1T_[b][(GROUP_SIZE / 2) * TT * 16],
                    gQ_[qOff + HEAD_DIM], nd);
            }
        } else {
            AscendC::Nd2NzParams nd;
            nd.ndNum = GROUP_SIZE;
            nd.nValue = TT;
            nd.dValue = HEAD_DIM;
            nd.srcNdMatrixStride = HEAD_DIM;
            nd.srcDValue = qHeads_ * HEAD_DIM;
            nd.dstNzC0Stride = SHARED_M;
            nd.dstNzNStride = 1;
            nd.dstNzMatrixStride = TT * 16;
            int64_t qOff = ((int64_t)(d.batch * beamSize_ + d.taskTokenStart) * qHeads_ +
                            (d.kvHead * GROUP_SIZE)) * HEAD_DIM;
            AscendC::DataCopy(qL1T_[0], gQ_[qOff], nd);
        }
    }

    CATLASS_DEVICE void PrefetchSharedK(const UnitDesc& d) {
        int32_t slot = d.slot;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot == 0 ? EVENT_ID0 : EVENT_ID1);
        AscendC::Nd2NzParams ndK;
        ndK.ndNum = 1;
        ndK.nValue = d.validN;
        ndK.dValue = HEAD_DIM;
        ndK.srcNdMatrixStride = 0;
        ndK.srcDValue = kvHeads_ * HEAD_DIM;
        ndK.dstNzC0Stride = SHARED_N;
        ndK.dstNzNStride = 1;
        ndK.dstNzMatrixStride = 0;
        AscendC::DataCopy(kL1T_[slot], gSharedK_[d.kvBase], ndK);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot == 0 ? EVENT_ID0 : EVENT_ID1);
    }

    CATLASS_DEVICE void PrefetchSharedV(const UnitDesc& d) {
        int32_t slot = d.slot;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot == 0 ? EVENT_ID2 : EVENT_ID3);
        AscendC::Nd2NzParams ndV;
        ndV.ndNum = 1;
        ndV.nValue = d.validN;
        ndV.dValue = HEAD_DIM;
        ndV.srcNdMatrixStride = 0;
        ndV.srcDValue = kvHeads_ * HEAD_DIM;
        ndV.dstNzC0Stride = SHARED_N;
        ndV.dstNzNStride = 1;
        ndV.dstNzMatrixStride = 0;
        AscendC::DataCopy(vL1T_[slot], gSharedV_[d.kvBase], ndV);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot == 0 ? EVENT_ID2 : EVENT_ID3);
    }

    CATLASS_DEVICE void PrefetchUnsharedQK(const UnitDesc& d) {
        int32_t slot = d.slot;
        int32_t nuEff = NU;
        if constexpr (GF == 2) {
            nuEff = (decodeStep_ <= 8) ? 64 : NU;
        }
        if constexpr (GF == 2) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot == 0 ? EVENT_ID0 : EVENT_ID1);
        }
        int32_t unitTokenStart = d.taskTokenStart + d.uu * TP;
        {
            AscendC::Nd2NzParams nd;
            nd.ndNum = GROUP_SIZE;
            nd.nValue = TP;
            nd.dValue = HEAD_DIM;
            nd.srcNdMatrixStride = HEAD_DIM;
            nd.srcDValue = qHeads_ * HEAD_DIM;
            nd.dstNzC0Stride = M_UNSHARED;
            nd.dstNzNStride = 1;
            nd.dstNzMatrixStride = TP * 16;
            int64_t qOff = ((int64_t)(d.batch * beamSize_ + unitTokenStart) * qHeads_ +
                            (d.kvHead * GROUP_SIZE)) * HEAD_DIM;
            AscendC::DataCopy(qUL1T_[slot], gQ_[qOff], nd);
        }
        {
            int64_t kvOff = (int64_t)d.blockId * kvBatchStride_ +
                            ((int64_t)(unitTokenStart * kvHeads_ + d.kvHead) * maxDecodeStep_) * HEAD_DIM;
            AscendC::Nd2NzParams ndK;
            ndK.ndNum = TP;
            ndK.nValue = decodeStep_;
            ndK.dValue = HEAD_DIM;
            ndK.srcNdMatrixStride = (uint64_t)kvHeads_ * maxDecodeStep_ * HEAD_DIM;
            ndK.srcDValue = HEAD_DIM;
            ndK.dstNzC0Stride = nuEff;
            ndK.dstNzNStride = 1;
            ndK.dstNzMatrixStride = (nuEff == NU) ? 256 : (decodeStep_ * 16);
            AscendC::DataCopy(kUL1T_[slot], gUnsharedK_[kvOff], ndK);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot == 0 ? EVENT_ID4 : EVENT_ID5);
    }

    CATLASS_DEVICE void PrefetchUnsharedV(const UnitDesc& d) {
        int32_t slot = d.slot;
        int32_t nuEff = NU;
        if constexpr (GF == 2) {
            nuEff = (decodeStep_ <= 8) ? 64 : NU;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot == 0 ? EVENT_ID5 : EVENT_ID6);
        int32_t unitTokenStart = d.taskTokenStart + d.uu * TP;
        int64_t kvOff = (int64_t)d.blockId * kvBatchStride_ +
                        ((int64_t)(unitTokenStart * kvHeads_ + d.kvHead) * maxDecodeStep_) * HEAD_DIM;
        AscendC::Nd2NzParams ndV;
        ndV.ndNum = TP;
        ndV.nValue = decodeStep_;
        ndV.dValue = HEAD_DIM;
        ndV.srcNdMatrixStride = (uint64_t)kvHeads_ * maxDecodeStep_ * HEAD_DIM;
        ndV.srcDValue = HEAD_DIM;
        ndV.dstNzC0Stride = nuEff;
        ndV.dstNzNStride = 1;
        ndV.dstNzMatrixStride = (nuEff == NU) ? 256 : (decodeStep_ * 16);
        AscendC::DataCopy(vUL1T_[slot], gUnsharedV_[kvOff], ndV);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot == 0 ? EVENT_ID6 : EVENT_ID7);
    }

    CATLASS_DEVICE void RunAic() {
        decodeStep_ = static_cast<int32_t>(decodeStepGm_.GetValue(0));
        if constexpr (GF == 2) {
            if (decodeStep_ <= 8) {
                fastU_ = true;
                qUL1T_[0] = resource.l1Buf.template GetBufferByByte<ElementP>(L1_QU_BASE);
                qUL1T_[1] = resource.l1Buf.template GetBufferByByte<ElementP>(516096);
                kUL1T_[0] = resource.l1Buf.template GetBufferByByte<ElementP>(L1_KU_BASE);
                kUL1T_[1] = resource.l1Buf.template GetBufferByByte<ElementP>(L1_KU_BASE + 16384);
                vUL1T_[0] = resource.l1Buf.template GetBufferByByte<ElementP>(L1_VU_BASE);
                vUL1T_[1] = resource.l1Buf.template GetBufferByByte<ElementP>(L1_VU_BASE + 16384);
            }
        }
        InitL1Zero();

        CursorState countCursor;
        CursorInit(countCursor, false);
        int32_t totalUnits = 0;
        UnitDesc tmpDesc;
        while (CursorNext(countCursor, tmpDesc, totalUnits, false)) {
            totalUnits++;
        }
        if (totalUnits == 0) {
            return;
        }

        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        if constexpr (GF == 2) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID4);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID5);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID6);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE1>(SYNC_P_CONSUMED);
        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE1>(16 + SYNC_P_CONSUMED);
        for (int32_t i = 0; i < 2; ++i) {
            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE1>(SYNC_P_CONSUMED_U);
            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE1>(16 + SYNC_P_CONSUMED_U);
        }

        CursorState cursor;
        CursorInit(cursor, true);
        UnitDesc ring[8];
        int32_t sharedSeq = 0;
        int32_t unsharedSeq = 0;
        int32_t produced = 0;
        for (int32_t i = 0; i < 2; ++i) {
            if (produced < totalUnits) {
                UnitDesc dNew;
                if (CursorNext(cursor, dNew, produced, true)) {
                    if (dNew.isShared) {
                        dNew.kSlot = sharedSeq & 1;
                        if constexpr (GF == 2) {
                            dNew.slot = dNew.su & 1;
                        } else {
                            dNew.slot = sharedSeq & 1;
                        }
                        sharedSeq++;
                    } else {
                        dNew.kSlot = unsharedSeq & 1;
                        dNew.slot = unsharedSeq & 1;
                        unsharedSeq++;
                    }
                    ring[produced & 7] = dNew;
                    produced++;
                }
            }
        }
        for (int32_t i = 0; i < 2; ++i) {
            if (i < totalUnits) {
                const UnitDesc& pf = ring[i];
                if (pf.isShared) {
                    if constexpr (GF == 2) {
                        if (pf.blockInGroup == 0) {
                            if (pf.isFirstShared) PrefetchSharedQ(pf);
                            PrefetchSharedK(pf);
                        }
                    } else {
                        if (pf.isFirstShared) PrefetchSharedQ(pf);
                        PrefetchSharedK(pf);
                    }
                } else {
                    if (fastU_ && i == 0) {
                        PrefetchUnsharedQK(pf);
                    }
                }
            }
        }

        for (int32_t t = 0; t < totalUnits + 2; ++t) {
            if (produced < totalUnits) {
                UnitDesc dNew;
                if (CursorNext(cursor, dNew, produced, true)) {
                    if (dNew.isShared) {
                        dNew.kSlot = sharedSeq & 1;
                        if constexpr (GF == 2) {
                            dNew.slot = dNew.su & 1;
                        } else {
                            dNew.slot = sharedSeq & 1;
                        }
                        sharedSeq++;
                    } else {
                        dNew.kSlot = unsharedSeq & 1;
                        dNew.slot = unsharedSeq & 1;
                        unsharedSeq++;
                    }
                    ring[produced & 7] = dNew;
                    produced++;
                }
            }
            bool hasNow = (t < totalUnits);

            // ---------------- MTE2 prefetch (GF2 early issue) ----------------
            // Issued before Stage C/A to give MTE2 a full iteration of lead time.
            // Only prefetches whose MTE1_MTE2 token is set by an earlier iteration
            // are placed here (same-iteration wait->set would deadlock).
            if constexpr (GF == 2) {
                // Lookahead-2: shared K for unit t+2 (non-first shared, block 0).
                if (t + 2 < totalUnits) {
                    const UnitDesc& pf = ring[(t + 2) & 7];
                    if (pf.isShared && pf.blockInGroup == 0 && !pf.isFirstShared) {
                        PrefetchSharedK(pf);
                    }
                }
                // Lookahead-1: packed unshared Q/K for unit t+1.
                if (fastU_ && t + 1 < totalUnits) {
                    const UnitDesc& nf = ring[(t + 1) & 7];
                    if (!nf.isShared) {
                        PrefetchUnsharedQK(nf);
                    }
                }
                // Current unit: shared V.
                if (hasNow) {
                    const UnitDesc& d = ring[t & 7];
                    if (d.isShared && d.blockInGroup == 0) {
                        PrefetchSharedV(d);
                    }
                }
            }

            // ---------------- Stage A: QK for unit t ----------------
            if (hasNow) {
                const UnitDesc& d = ring[t & 7];
                int32_t slot = d.slot;
                int32_t kSlot = d.kSlot;
                if (d.isShared) {
                    if constexpr (GF == 2) {
                        if (d.blockInGroup == 0) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(
                                slot == 0 ? EVENT_ID0 : EVENT_ID1);
                        }

                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                        {
                            AscendC::LoadData2DParamsV2 ldQ;
                            ldQ.mStartPosition = 0;
                            ldQ.kStartPosition = 0;
                            ldQ.mStep = 4;
                            ldQ.kStep = 8;
                            ldQ.srcStride = 8;
                            ldQ.dstStride = 4;
                            ldQ.ifTranspose = false;
                            AscendC::LoadData(qL0AT_, qL1T_[d.blockInGroup], ldQ);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
                        {
                            AscendC::LoadData2DParamsV2 ldK;
                            ldK.mStartPosition = 0;
                            ldK.kStartPosition = 0;
                            ldK.mStep = SHARED_N / 32;
                            ldK.kStep = 8;
                            ldK.srcStride = SHARED_N / 16;
                            ldK.dstStride = SHARED_N / 32;
                            ldK.ifTranspose = false;
                            AscendC::LoadData(kL0BT_, kL1T_[slot], ldK);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
                        {
                            AscendC::LoadData2DParamsV2 ldK;
                            ldK.mStartPosition = SHARED_N / 32;
                            ldK.kStartPosition = 0;
                            ldK.mStep = SHARED_N / 32;
                            ldK.kStep = 8;
                            ldK.srcStride = SHARED_N / 16;
                            ldK.dstStride = SHARED_N / 32;
                            ldK.ifTranspose = false;
                            AscendC::LoadData(kL0BT1_, kL1T_[slot], ldK);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID3);
                        if (d.blockInGroup == GF - 1) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot == 0 ? EVENT_ID0 : EVENT_ID1);
                        }
                        {
                            AscendC::LoadData2DParamsV2 ldQ;
                            ldQ.mStartPosition = 4;
                            ldQ.kStartPosition = 0;
                            ldQ.mStep = 4;
                            ldQ.kStep = 8;
                            ldQ.srcStride = 8;
                            ldQ.dstStride = 4;
                            ldQ.ifTranspose = false;
                            AscendC::LoadData(qL0AT_[8192], qL1T_[d.blockInGroup], ldQ);
                        }
                        if (d.isLastShared && d.blockInGroup == GF - 1) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID4);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                        AscendC::MmadParams mmQK;
                        mmQK.m = SHARED_M / 2;
                        mmQK.n = SHARED_N / 2;
                        mmQK.k = SHARED_K;
                        mmQK.unitFlag = 0;
                        mmQK.cmatrixInitVal = true;
                        mmQK.disableGemv = true;
                        AscendC::Mmad(sL0CT_, qL0AT_, kL0BT_, mmQK);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID3);
                        AscendC::Mmad(sL0CT_[8192], qL0AT_, kL0BT1_, mmQK);
                        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID4);
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID6);
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID4);
                        AscendC::Mmad(sL0CT1_, qL0AT_[8192], kL0BT_, mmQK);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
                        AscendC::Mmad(sL0CT1_[8192], qL0AT_[8192], kL0BT1_, mmQK);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
                        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID5);
                        AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> fpS;
                        fpS.nSize = SHARED_N;
                        fpS.mSize = SHARED_M / 2;
                        fpS.srcStride = SHARED_M / 2;
                        fpS.dstStride = SHARED_N;
                        fpS.quantPre = QuantMode_t::NoQuant;
                        fpS.reluEn = false;
                        fpS.unitFlag = 0;
                        fpS.dualDstCtl = 1;
                        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID4);
                        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(S_RELEASE_H[0]);
                        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(16 + S_RELEASE_H[0]);
                        AscendC::Fixpipe<float, float, CFG_ROW_MAJOR_UB>(sSharedT_[0], sL0CT_, fpS);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(S_READY_H[0]);
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(16 + S_READY_H[0]);
                        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID5);
                        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(S_RELEASE_H[1]);
                        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(16 + S_RELEASE_H[1]);
                        AscendC::Fixpipe<float, float, CFG_ROW_MAJOR_UB>(
                            sSharedT_[0][UB_S_HALF_FLOATS], sL0CT1_, fpS);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID6);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(S_READY_H[1]);
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(16 + S_READY_H[1]);
                    } else {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(slot == 0 ? EVENT_ID0 : EVENT_ID1);
                        if (d.isFirstShared) {
                            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                            AscendC::LoadData2DParamsV2 ldQ;
                            ldQ.mStartPosition = 0;
                            ldQ.kStartPosition = 0;
                            ldQ.mStep = 8;
                            ldQ.kStep = 8;
                            ldQ.srcStride = 8;
                            ldQ.dstStride = 8;
                            ldQ.ifTranspose = false;
                            AscendC::LoadData(qL0AT_, qL1T_[0], ldQ);
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
                        }
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
                        {
                            AscendC::LoadData2DParamsV2 ldK;
                            ldK.mStartPosition = 0;
                            ldK.kStartPosition = 0;
                            ldK.mStep = SHARED_N / 16;
                            ldK.kStep = 8;
                            ldK.srcStride = SHARED_N / 16;
                            ldK.dstStride = SHARED_N / 16;
                            ldK.ifTranspose = false;
                            AscendC::LoadData(kL0BT_, kL1T_[slot], ldK);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot == 0 ? EVENT_ID0 : EVENT_ID1);
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                        AscendC::MmadParams mmQK;
                        mmQK.m = SHARED_M;
                        mmQK.n = SHARED_N;
                        mmQK.k = SHARED_K;
                        mmQK.unitFlag = 0;
                        mmQK.cmatrixInitVal = true;
                        mmQK.disableGemv = true;
                        AscendC::Mmad(sL0CT_, qL0AT_, kL0BT_, mmQK);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
                        if (d.isLastShared) {
                            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(SYNC_QK_UB_RELEASE[kSlot]);
                        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(16 + SYNC_QK_UB_RELEASE[kSlot]);
                        AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> fpS;
                        fpS.nSize = SHARED_N;
                        fpS.mSize = SHARED_M;
                        fpS.srcStride = SHARED_M;
                        fpS.dstStride = SHARED_N;
                        fpS.quantPre = QuantMode_t::NoQuant;
                        fpS.reluEn = false;
                        fpS.unitFlag = 0;
                        fpS.dualDstCtl = 1;
                        AscendC::Fixpipe<float, float, CFG_ROW_MAJOR_UB>(sSharedT_[kSlot], sL0CT_, fpS);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(SYNC_QK_READY[kSlot]);
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(16 + SYNC_QK_READY[kSlot]);
                    }
                } else {
                    int32_t nuEff = NU;
                    if constexpr (GF == 2) {
                        nuEff = (decodeStep_ <= 8) ? 64 : NU;
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(slot == 0 ? EVENT_ID4 : EVENT_ID5);
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
                    AscendC::LoadData2DParamsV2 ldKU;
                    ldKU.mStartPosition = 0;
                    ldKU.kStartPosition = 0;
                    ldKU.mStep = nuEff / 16;
                    ldKU.kStep = 8;
                    ldKU.srcStride = nuEff / 16;
                    ldKU.dstStride = nuEff / 16;
                    ldKU.ifTranspose = false;
                    AscendC::LoadData(kL0BT_, kUL1T_[slot], ldKU);
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                    AscendC::LoadData2DParamsV2 ldQU;
                    ldQU.mStartPosition = 0;
                    ldQU.kStartPosition = 0;
                    ldQU.mStep = M_UNSHARED / 16;
                    ldQU.kStep = 8;
                    ldQU.srcStride = M_UNSHARED / 16;
                    ldQU.dstStride = M_UNSHARED / 16;
                    ldQU.ifTranspose = false;
                    AscendC::LoadData(qL0AT_, qUL1T_[slot], ldQU);
                    if constexpr (GF == 2) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
                    } else {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot == 0 ? EVENT_ID0 : EVENT_ID1);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
                    AscendC::MmadParams mmQKU;
                    mmQKU.m = M_UNSHARED;
                    mmQKU.n = nuEff;
                    mmQKU.k = HEAD_DIM;
                    mmQKU.unitFlag = 0;
                    mmQKU.cmatrixInitVal = true;
                    mmQKU.disableGemv = true;
                    AscendC::Mmad(sUL0CT_, qL0AT_, kL0BT_, mmQKU);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID2);
                    AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(QK_RELEASE_U_FLAG[kSlot]);
                    AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(16 + QK_RELEASE_U_FLAG[kSlot]);
                    AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> fpSU;
                    fpSU.nSize = nuEff;
                    fpSU.mSize = M_UNSHARED;
                    fpSU.srcStride = M_UNSHARED;
                    fpSU.dstStride = (nuEff == NU) ? HEAD_DIM : 64;
                    fpSU.quantPre = QuantMode_t::NoQuant;
                    fpSU.reluEn = false;
                    fpSU.unitFlag = 0;
                    fpSU.dualDstCtl = 1;
                    AscendC::Fixpipe<float, float, CFG_ROW_MAJOR_UB>(sUnsharedT_[kSlot], sUL0CT_, fpSU);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
                    AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(QK_READY_U_FLAG[kSlot]);
                    AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(16 + QK_READY_U_FLAG[kSlot]);
                }
            }

            // ---------------- Stage C: PV for unit k = t - 2 ----------------
            if (t >= 2) {
                const UnitDesc& kd = ring[(t - 2) & 7];
                int32_t kSlot = kd.kSlot;
                AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE1>(SYNC_SOFTMAX_READY[kSlot]);
                AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE1>(16 + SYNC_SOFTMAX_READY[kSlot]);
                if (kd.isShared) {
                    int32_t vSlot = kd.slot;
                    if constexpr (GF == 2) {
                        if (kd.blockInGroup == 0) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(
                                vSlot == 0 ? EVENT_ID2 : EVENT_ID3);
                        }
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
                        {
                            AscendC::LoadData2DParamsV2 ldP;
                            ldP.mStartPosition = 0;
                            ldP.kStartPosition = 0;
                            ldP.mStep = 8;
                            ldP.kStep = 8;
                            ldP.srcStride = 8;
                            ldP.dstStride = 8;
                            ldP.ifTranspose = false;
                            AscendC::LoadData(pL0AT_, pL1T_, ldP);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
                        {
                            AscendC::LoadData2DParamsV2 ldV;
                            ldV.mStartPosition = 0;
                            ldV.kStartPosition = 0;
                            ldV.mStep = 8;
                            ldV.kStep = 8;
                            ldV.srcStride = SHARED_N / 16;
                            ldV.dstStride = 8;
                            ldV.ifTranspose = true;
                            AscendC::LoadData(kL0BT_, vL1T_[vSlot], ldV);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
                        {
                            AscendC::LoadData2DParamsV2 ldV;
                            ldV.mStartPosition = 8;
                            ldV.kStartPosition = 0;
                            ldV.mStep = 8;
                            ldV.kStep = 8;
                            ldV.srcStride = SHARED_N / 16;
                            ldV.dstStride = 8;
                            ldV.ifTranspose = true;
                            AscendC::LoadData(kL0BT1_, vL1T_[vSlot], ldV);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID3);
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                        {
                            AscendC::LoadData2DParamsV2 ldP;
                            ldP.mStartPosition = 0;
                            ldP.kStartPosition = 8;
                            ldP.mStep = 8;
                            ldP.kStep = 8;
                            ldP.srcStride = 8;
                            ldP.dstStride = 8;
                            ldP.ifTranspose = false;
                            AscendC::LoadData(qL0AT_, pL1T_, ldP);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID2);
                        if (kd.su == 0) {
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(
                                kd.blockInGroup == 0 ? EVENT_ID4 : EVENT_ID5);
                        }
                        AscendC::LocalTensor<ElementS>& pvAcc =
                            (kd.blockInGroup == 0) ? pvSharedL0CT_ : pvSharedL0CT1_;
                        {
                            AscendC::MmadParams mmPV;
                            mmPV.m = SHARED_M;
                            mmPV.n = HEAD_DIM;
                            mmPV.k = SHARED_K;
                            mmPV.unitFlag = 0;
                            mmPV.cmatrixInitVal = (kd.su == 0);
                            mmPV.disableGemv = true;
                            AscendC::Mmad(pvAcc, pL0AT_, kL0BT_, mmPV);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID3);
                        {
                            AscendC::MmadParams mmPV;
                            mmPV.m = SHARED_M;
                            mmPV.n = HEAD_DIM;
                            mmPV.k = SHARED_K;
                            mmPV.unitFlag = 0;
                            mmPV.cmatrixInitVal = false;
                            mmPV.disableGemv = true;
                            AscendC::Mmad(pvAcc, qL0AT_, kL0BT1_, mmPV);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
                        if (kd.isLastShared) {
                            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                        }
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE1>(SYNC_P_CONSUMED);
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE1>(16 + SYNC_P_CONSUMED);
                        if (kd.blockInGroup == GF - 1) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(
                                vSlot == 0 ? EVENT_ID2 : EVENT_ID3);
                        }
                    } else {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(vSlot == 0 ? EVENT_ID2 : EVENT_ID3);
                        for (int32_t chunk = 0; chunk < SHARED_CHUNKS; ++chunk) {
                            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
                            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
                            AscendC::LoadData2DParamsV2 ldP;
                            ldP.mStartPosition = 0;
                            ldP.kStartPosition = chunk * 8;
                            ldP.mStep = 8;
                            ldP.kStep = 8;
                            ldP.srcStride = 8;
                            ldP.dstStride = 8;
                            ldP.ifTranspose = false;
                            AscendC::LoadData(pL0AT_, pL1T_, ldP);

                            AscendC::LoadData2DParamsV2 ldV;
                            ldV.mStartPosition = chunk * 8;
                            ldV.kStartPosition = 0;
                            ldV.mStep = 8;
                            ldV.kStep = 8;
                            ldV.srcStride = SHARED_N / 16;
                            ldV.dstStride = 8;
                            ldV.ifTranspose = true;
                            AscendC::LoadData(kL0BT_, vL1T_[vSlot], ldV);
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
                            if (chunk == 0) {
                                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                            }
                            AscendC::MmadParams mmPV;
                            mmPV.m = SHARED_M;
                            mmPV.n = HEAD_DIM;
                            mmPV.k = SHARED_K;
                            mmPV.unitFlag = 0;
                            mmPV.cmatrixInitVal = (chunk == 0);
                            mmPV.disableGemv = true;
                            AscendC::Mmad(pvSharedL0CT_, pL0AT_, kL0BT_, mmPV);
                            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
                            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE1>(SYNC_P_CONSUMED);
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE1>(16 + SYNC_P_CONSUMED);
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(vSlot == 0 ? EVENT_ID2 : EVENT_ID3);
                    }

                    if constexpr (GF == 2) {
                        if (kd.isLastShared) {
                            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(SYNC_PV_UB_RELEASE);
                            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(16 + SYNC_PV_UB_RELEASE);
                            AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> fpPV;
                            fpPV.nSize = HEAD_DIM;
                            fpPV.mSize = SHARED_M / 2;
                            fpPV.srcStride = SHARED_M;
                            fpPV.dstStride = HEAD_DIM;
                            fpPV.quantPre = QuantMode_t::NoQuant;
                            fpPV.reluEn = false;
                            fpPV.unitFlag = 0;
                            fpPV.dualDstCtl = 1;
                            AscendC::LocalTensor<ElementS>& pvAcc =
                                (kd.blockInGroup == 0) ? pvSharedL0CT_ : pvSharedL0CT1_;
                            AscendC::LocalTensor<ElementS>& oDst = oSharedT_[kd.blockInGroup];
                            AscendC::Fixpipe<float, float, CFG_ROW_MAJOR_UB>(oDst, pvAcc, fpPV);
                            AscendC::Fixpipe<float, float, CFG_ROW_MAJOR_UB>(
                                oDst[(AIV_SHARED_ROWS / 2) * HEAD_DIM],
                                pvAcc[(SHARED_M / 2) * 16], fpPV);
                            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(
                                kd.blockInGroup == 0 ? EVENT_ID4 : EVENT_ID5);
                            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(SYNC_PV_READY);
                            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(16 + SYNC_PV_READY);
                        }
                    } else {
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                    AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(SYNC_PV_UB_RELEASE);
                    AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(16 + SYNC_PV_UB_RELEASE);
                    AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> fpPV;
                    fpPV.nSize = HEAD_DIM;
                    fpPV.mSize = SHARED_M;
                    fpPV.srcStride = SHARED_M;
                    fpPV.dstStride = HEAD_DIM;
                    fpPV.quantPre = QuantMode_t::NoQuant;
                    fpPV.reluEn = false;
                    fpPV.unitFlag = 0;
                    fpPV.dualDstCtl = 1;
                    AscendC::Fixpipe<float, float, CFG_ROW_MAJOR_UB>(pvSharedT_, pvSharedL0CT_, fpPV);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                    AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(SYNC_PV_READY);
                    AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(16 + SYNC_PV_READY);
                    }
                } else {
                    int32_t nuEff = NU;
                    if constexpr (GF == 2) {
                        nuEff = (decodeStep_ <= 8) ? 64 : NU;
                    }
                    int32_t uSlot = kd.slot;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(uSlot == 0 ? EVENT_ID6 : EVENT_ID7);
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
                    AscendC::LoadData2DParamsV2 ldPU;
                    ldPU.mStartPosition = 0;
                    ldPU.kStartPosition = 0;
                    ldPU.mStep = M_UNSHARED / 16;
                    ldPU.kStep = nuEff / 16;
                    ldPU.srcStride = M_UNSHARED / 16;
                    ldPU.dstStride = M_UNSHARED / 16;
                    ldPU.ifTranspose = false;
                    AscendC::LoadData(pL0AT_, pUL1T_[kSlot], ldPU);
                    AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE1>(SYNC_P_CONSUMED_U);
                    AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE1>(16 + SYNC_P_CONSUMED_U);
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
                    AscendC::LoadData2DParamsV2 ldVU;
                    ldVU.mStartPosition = 0;
                    ldVU.kStartPosition = 0;
                    ldVU.mStep = nuEff / 16;
                    ldVU.kStep = 8;
                    ldVU.srcStride = nuEff / 16;
                    ldVU.dstStride = 8;
                    ldVU.ifTranspose = true;
                    AscendC::LoadData(kL0BT1_, vUL1T_[uSlot], ldVU);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
                    AscendC::MmadParams mmPVU;
                    mmPVU.m = M_UNSHARED;
                    mmPVU.n = HEAD_DIM;
                    mmPVU.k = nuEff;
                    mmPVU.unitFlag = 0;
                    mmPVU.cmatrixInitVal = true;
                    mmPVU.disableGemv = true;
                    AscendC::Mmad(pvUL0CT_, pL0AT_, kL0BT1_, mmPVU);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID3);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(uSlot == 0 ? EVENT_ID5 : EVENT_ID6);

                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID3);
                    AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(SYNC_PV_UB_RELEASE_U);
                    AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(16 + SYNC_PV_UB_RELEASE_U);
                    AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> fpPVU;
                    fpPVU.nSize = HEAD_DIM;
                    fpPVU.mSize = M_UNSHARED;
                    fpPVU.srcStride = M_UNSHARED;
                    fpPVU.dstStride = HEAD_DIM;
                    fpPVU.quantPre = QuantMode_t::NoQuant;
                    fpPVU.reluEn = false;
                    fpPVU.unitFlag = 0;
                    fpPVU.dualDstCtl = 1;
                    int32_t pvSlot = (UN_PV_SLOTS == 2) ? kSlot : 0;
                    AscendC::Fixpipe<float, float, CFG_ROW_MAJOR_UB>(pvUnsharedT_[pvSlot], pvUL0CT_, fpPVU);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
                    AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(SYNC_PV_READY_U);
                    AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(16 + SYNC_PV_READY_U);
                }
            }

            // ---------------- MTE2 prefetch (late issue) ----------------
            // GF2 prefetches that depend on same-iteration Stage A/C tokens stay
            // after Stage C/A: first-shared Q+K (MTE1_MTE2 ID4 from last shared
            // Stage A) and unshared V (MTE1_MTE2 from previous same-slot Stage C).
            if (t + 2 < totalUnits) {
                const UnitDesc& pf = ring[(t + 2) & 7];
                if (pf.isShared) {
                    if constexpr (GF == 2) {
                        if (pf.blockInGroup == 0 && pf.isFirstShared) {
                            PrefetchSharedQ(pf);
                            PrefetchSharedK(pf);
                        }
                    } else {
                        if (pf.isFirstShared) PrefetchSharedQ(pf);
                        PrefetchSharedK(pf);
                    }
                }
            }
            // Lookahead-1: unshared Q/K for unit t+1 (GF1 only).
            if constexpr (GF == 1) {
                if (fastU_ && t + 1 < totalUnits) {
                    const UnitDesc& nf = ring[(t + 1) & 7];
                    if (!nf.isShared) {
                        PrefetchUnsharedQK(nf);
                    }
                }
            }
            // Current unit: unshared V (and GF1 / legacy Q/K).
            if (hasNow) {
                const UnitDesc& d = ring[t & 7];
                if (d.isShared) {
                    if constexpr (GF == 1) {
                        PrefetchSharedV(d);
                    }
                } else {
                    if constexpr (GF == 2) {
                        if (!fastU_) {
                            PrefetchUnsharedQK(d);
                        }
                    } else {
                        PrefetchUnsharedQK(d);
                    }
                    PrefetchUnsharedV(d);
                }
            }
        }

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        if constexpr (GF == 2) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID6);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
        if constexpr (GF == 2) {
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(S_RELEASE_H[0]);
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(16 + S_RELEASE_H[0]);
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(S_RELEASE_H[1]);
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(16 + S_RELEASE_H[1]);
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(SYNC_QK_UB_RELEASE_U[0]);
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(16 + SYNC_QK_UB_RELEASE_U[0]);
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(SYNC_QK_UB_RELEASE_U[1]);
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(16 + SYNC_QK_UB_RELEASE_U[1]);
        } else {
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(SYNC_QK_UB_RELEASE[0]);
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(16 + SYNC_QK_UB_RELEASE[0]);
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(SYNC_QK_UB_RELEASE[1]);
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(16 + SYNC_QK_UB_RELEASE[1]);
        }
        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(SYNC_PV_UB_RELEASE);
        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(16 + SYNC_PV_UB_RELEASE);
        if constexpr (GF == 2) {
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(SYNC_PV_UB_RELEASE);
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(16 + SYNC_PV_UB_RELEASE);
        }
        for (int32_t i = 0; i < UN_PV_SLOTS; ++i) {
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(SYNC_PV_UB_RELEASE_U);
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(16 + SYNC_PV_UB_RELEASE_U);
        }
    }

    // ---------------------------------------------------------------------
    // AIV path
    // ---------------------------------------------------------------------
    CATLASS_DEVICE void InitUnsharedMask() {
        AscendC::Duplicate(maskT_, uint8_t(0), AIV_UNSHARED_ROWS * 128);
        AscendC::PipeBarrier<PIPE_V>();
        bool packedU = false;
        if constexpr (GF == 2) {
            packedU = (decodeStep_ <= 8);
        }
        for (int32_t r = 0; r < AIV_UNSHARED_ROWS; ++r) {
            int32_t tokenLocal = r % TP;
            int32_t slotStart = tokenLocal * (packedU ? decodeStep_ : 16);
            int32_t floorBase = slotStart & ~31;
            int32_t prefix = slotStart - floorBase;
            int32_t rowBase = r * 128;
            AscendC::Duplicate(maskT_[rowBase + floorBase], uint8_t(1), prefix + decodeStep_);
            if (prefix > 0) {
                AscendC::Duplicate(maskT_[rowBase + floorBase], uint8_t(0), prefix);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    CATLASS_DEVICE void RunAiv() {
        decodeStep_ = static_cast<int32_t>(decodeStepGm_.GetValue(0));
        InitUnsharedMask();
        if constexpr (GF == 2) {
            for (int32_t i = 0; i < GF; ++i) {
                VfFillMin((__ubuf__ ElementS*)maxStateT_[i].GetPhyAddr());
            }
        }

        CursorState countCursor;
        CursorInit(countCursor, false);
        int32_t totalUnits = 0;
        UnitDesc tmpDesc;
        while (CursorNext(countCursor, tmpDesc, totalUnits, false)) {
            totalUnits++;
        }
        if (totalUnits == 0) {
            return;
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        if constexpr (GF == 2) {
            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(S_RELEASE_H[0]);
            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(S_RELEASE_H[1]);
            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(SYNC_QK_UB_RELEASE_U[0]);
            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(SYNC_QK_UB_RELEASE_U[1]);
        } else {
            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(SYNC_QK_UB_RELEASE[0]);
            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(SYNC_QK_UB_RELEASE[1]);
        }
        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(SYNC_PV_UB_RELEASE);
        if constexpr (GF == 2) {
            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(SYNC_PV_UB_RELEASE);
        }
        for (int32_t i = 0; i < UN_PV_SLOTS; ++i) {
            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(SYNC_PV_UB_RELEASE_U);
        }

        CursorState cursor;
        CursorInit(cursor, false);
        UnitDesc ring[4];
        int32_t sharedSeq = 0;
        int32_t unsharedSeq = 0;

        for (int32_t t = 0; t < totalUnits + 2; ++t) {
            if (t < totalUnits) {
                UnitDesc dNow;
                if (CursorNext(cursor, dNow, t, false)) {
                    if (dNow.isShared) {
                        dNow.kSlot = sharedSeq & 1;
                        sharedSeq++;
                    } else {
                        dNow.kSlot = unsharedSeq & 1;
                        unsharedSeq++;
                    }
                    ring[t & 3] = dNow;
                }
            }

            // ---------------- Stage B: softmax for k = t - 1 ----------------
            bool deferredInit = false;
            int32_t deferredInitBlock = 0;
            int32_t deferredInitSnap = 0;
            if (t >= 1 && t - 1 < totalUnits) {
                const UnitDesc& kd = ring[(t - 1) & 3];
                int32_t kFlat = kd.flatIdx;
                int32_t kSlot = kd.kSlot;
                if (kd.isShared) {
                    __ubuf__ ElementS* sUb =
                        (__ubuf__ ElementS*)sSharedT_[GF == 2 ? 0 : kSlot].GetPhyAddr();
                    __ubuf__ ElementS* nowMaxUb = (__ubuf__ ElementS*)nowMaxT_.GetPhyAddr();
                    __ubuf__ ElementS* nowSumUb = (__ubuf__ ElementS*)nowSumT_.GetPhyAddr();
                    __ubuf__ ElementS* stateMaxUb =
                        (__ubuf__ ElementS*)maxStateT_[kd.blockInGroup].GetPhyAddr();
                    __ubuf__ ElementS* stateSumUb =
                        (__ubuf__ ElementS*)sumStateT_[kd.blockInGroup].GetPhyAddr();
                    __ubuf__ ElementS* expMaxUb = (__ubuf__ ElementS*)expMaxRingT_[kFlat % 3].GetPhyAddr();
                    __ubuf__ ElementP* pUb = (__ubuf__ ElementP*)pT_.GetPhyAddr();
                    __ubuf__ ElementS* snapMaxUb = (__ubuf__ ElementS*)snapMaxRingT_[kd.snapSlot].GetPhyAddr();
                    __ubuf__ ElementS* snapSumUb = (__ubuf__ ElementS*)snapSumRingT_[kd.snapSlot].GetPhyAddr();

                    __ubuf__ ElementS* nowSum2Ub = (__ubuf__ ElementS*)nowSum2T_.GetPhyAddr();
                    AscendC::DataCopyParams pCopy;
                    pCopy.blockCount = SHARED_N / 16;
                    pCopy.blockLen = AIV_SHARED_ROWS / 2;
                    pCopy.srcStride = AIV_SHARED_ROWS / 2;
                    pCopy.dstStride = 3 * (AIV_SHARED_ROWS / 2);
                    if constexpr (GF == 2) {
                        __ubuf__ ElementS* nowMax2Ub = (__ubuf__ ElementS*)nowMax2T_.GetPhyAddr();
                        bool fixedRef = (kd.su > 0);
                        // half 0 (rows 0..31)
                        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_V>(S_READY_H[0]);
                        if (kd.validN == SHARED_N) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                            if (fixedRef) {
                                VfSharedSoftmaxFixedRef(pUb, sUb, stateMaxUb, nowSumUb,
                                    scaleValue_, 0, AIV_SHARED_ROWS / 2);
                            } else {
                                VfSharedSoftmaxFullRange(pUb, sUb, nowMaxUb, stateMaxUb, nowSumUb,
                                    scaleValue_, 0, AIV_SHARED_ROWS / 2);
                            }
                        } else {
                            if (fixedRef) {
                                VfSharedScaleMaskRange(
                                    sUb, kd.validN, scaleValue_, 0, AIV_SHARED_ROWS / 2);
                                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                                VfSharedExpSubSumRange(pUb, sUb, stateMaxUb, nowSumUb, 0,
                                    AIV_SHARED_ROWS / 2);
                            } else {
                                VfSharedScaleMaxRange(
                                    sUb, nowMaxUb, kd.validN, scaleValue_, 0, AIV_SHARED_ROWS / 2);
                                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                                VfSharedExpSubSumRange(
                                    pUb, sUb, nowMaxUb, nowSumUb, 0, AIV_SHARED_ROWS / 2);
                            }
                        }
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(S_RELEASE_H[0]);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(SYNC_P_CONSUMED);
                        AscendC::DataCopy(
                            pL1T_[subVecIdx_ * (AIV_SHARED_ROWS / 2) * 16], pT_, pCopy);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        // half 1 (rows 32..63)
                        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_V>(S_READY_H[1]);
                        if (kd.validN == SHARED_N) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                            if (fixedRef) {
                                VfSharedSoftmaxFixedRef(pUb, sUb, stateMaxUb + AIV_SHARED_ROWS / 2,
                                    nowSum2Ub, scaleValue_, AIV_SHARED_ROWS / 2,
                                    AIV_SHARED_ROWS / 2);
                            } else {
                                VfSharedSoftmaxFullRange(pUb, sUb, nowMax2Ub,
                                    stateMaxUb + AIV_SHARED_ROWS / 2, nowSum2Ub, scaleValue_,
                                    AIV_SHARED_ROWS / 2, AIV_SHARED_ROWS / 2);
                            }
                        } else {
                            if (fixedRef) {
                                VfSharedScaleMaskRange(sUb, kd.validN, scaleValue_,
                                    AIV_SHARED_ROWS / 2, AIV_SHARED_ROWS / 2);
                                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                                VfSharedExpSubSumRange(pUb, sUb,
                                    stateMaxUb + AIV_SHARED_ROWS / 2, nowSum2Ub,
                                    AIV_SHARED_ROWS / 2, AIV_SHARED_ROWS / 2);
                            } else {
                                VfSharedScaleMaxRange(sUb, nowMax2Ub, kd.validN, scaleValue_,
                                    AIV_SHARED_ROWS / 2, AIV_SHARED_ROWS / 2);
                                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                                VfSharedExpSubSumRange(pUb, sUb, nowMax2Ub, nowSum2Ub,
                                    AIV_SHARED_ROWS / 2, AIV_SHARED_ROWS / 2);
                            }
                        }
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(S_RELEASE_H[1]);
                        if (!fixedRef) {
                            VfMergeSumHalf(nowMaxUb + AIV_SHARED_ROWS / 2, nowMax2Ub);
                        }
                        VfMergeSumHalf(nowSumUb + AIV_SHARED_ROWS / 2, nowSum2Ub);
                    } else {
                        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_V>(SYNC_QK_READY[kSlot]);
                        if (kd.validN == SHARED_N) {
                            VfSharedScaleMaxFull(sUb, nowMaxUb, scaleValue_);
                        } else {
                            VfSharedScaleMax(sUb, nowMaxUb, kd.validN, scaleValue_);
                        }
                        if (kd.su > 0) {
                            VfSharedUpdateMax(nowMaxUb, stateMaxUb);
                        }
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        if (kd.validN == SHARED_N) {
                            VfSharedExpSubSumFull(
                                pUb, sUb, nowMaxUb, nowSumUb, scaleValue_, 0, AIV_SHARED_ROWS / 2);
                        } else {
                            VfSharedExpSubSum(
                                pUb, sUb, nowMaxUb, nowSumUb, 0, AIV_SHARED_ROWS / 2);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                        if (kd.validN == SHARED_N) {
                            VfSharedExpSubSumFull(pUb, sUb, nowMaxUb,
                                nowSum2Ub, scaleValue_, AIV_SHARED_ROWS / 2, AIV_SHARED_ROWS / 2);
                        } else {
                            VfSharedExpSubSum(pUb, sUb, nowMaxUb, nowSum2Ub,
                                AIV_SHARED_ROWS / 2, AIV_SHARED_ROWS / 2);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(SYNC_QK_UB_RELEASE[kSlot]);
                        VfMergeSumHalf(nowSumUb + AIV_SHARED_ROWS / 2, nowSum2Ub);
                    }
                    if (kd.su > 0) {
                        if constexpr (GF == 2) {
                            VfSharedAccumSum(stateSumUb, nowSumUb);
                        } else {
                            VfSharedUpdateState(stateMaxUb, stateSumUb, nowMaxUb, nowSumUb, expMaxUb);
                        }
                    } else {
                        VfInitSharedState(stateMaxUb, stateSumUb, nowMaxUb, nowSumUb);
                    }
                    if (kd.isLastShared) {
                        VfSnapshot(snapMaxUb, snapSumUb, stateMaxUb, stateSumUb);
                        if constexpr (GF == 2) {
                            VfFillMin(stateMaxUb);
                        }
                    }
                    if constexpr (GF == 2) {
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                        AscendC::DataCopy(
                            pL1T_[(SHARED_M / 2) * 16 + subVecIdx_ * (AIV_SHARED_ROWS / 2) * 16],
                            pT_[(AIV_SHARED_ROWS / 2) * 16], pCopy);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(SYNC_SOFTMAX_READY[kSlot]);
                    } else {
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(SYNC_P_CONSUMED);
                        AscendC::DataCopy(pL1T_[subVecIdx_ * 1024], pT_, pCopy);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                        AscendC::DataCopy(
                            pL1T_[subVecIdx_ * 1024 + (AIV_SHARED_ROWS / 2) * 16],
                            pT_[(AIV_SHARED_ROWS / 2) * 16], pCopy);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(SYNC_SOFTMAX_READY[kSlot]);
                    }
                } else {
                    if (kd.initUnsharedOnly) {
                        deferredInit = true;
                        deferredInitBlock = kd.blockInGroup;
                        deferredInitSnap = kd.snapSlot;
                    }
                    AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_V>(QK_READY_U_FLAG[kSlot]);
                    __ubuf__ ElementS* sUb = (__ubuf__ ElementS*)sUnsharedT_[kSlot].GetPhyAddr();
                    __ubuf__ uint8_t* maskUb = (__ubuf__ uint8_t*)maskT_.GetPhyAddr();
                    __ubuf__ ElementS* uMaxUb = (__ubuf__ ElementS*)uMaxRingT_[kFlat % 3].GetPhyAddr();
                    __ubuf__ ElementS* uSumUb = (__ubuf__ ElementS*)uSumRingT_[kFlat % 3].GetPhyAddr();
                    __ubuf__ ElementP* pUb = (__ubuf__ ElementP*)pT_.GetPhyAddr();

                    bool packedU = false;
                    if constexpr (GF == 2) {
                        packedU = (decodeStep_ <= 8);
                    }
                    if (packedU) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                        VfUnsharedPacked(pUb, sUb, maskUb, uMaxUb, uSumUb, scaleValue_);
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(QK_RELEASE_U_FLAG[kSlot]);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(SYNC_P_CONSUMED_U);
                        AscendC::DataCopyParams pCopy;
                        pCopy.blockCount = 4;
                        pCopy.blockLen = AIV_UNSHARED_ROWS;
                        pCopy.srcStride = AIV_UNSHARED_ROWS;
                        pCopy.dstStride = AIV_UNSHARED_ROWS;
                        AscendC::DataCopy(
                            pUL1T_[kSlot][subVecIdx_ * AIV_UNSHARED_ROWS * 16], pT_, pCopy);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(SYNC_SOFTMAX_READY[kSlot]);
                    } else {
                        VfUnsharedMaskScale(sUb, maskUb, uMaxUb, scaleValue_);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                        VfUnsharedExpSubSum(pUb, sUb, uMaxUb, uSumUb);
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(QK_RELEASE_U_FLAG[kSlot]);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(SYNC_P_CONSUMED_U);
                        AscendC::DataCopyParams pCopy;
                        pCopy.blockCount = NU / 16;
                        pCopy.blockLen = AIV_UNSHARED_ROWS;
                        pCopy.srcStride = AIV_UNSHARED_ROWS;
                        pCopy.dstStride = AIV_UNSHARED_ROWS;
                        AscendC::DataCopy(
                            pUL1T_[kSlot][subVecIdx_ * AIV_UNSHARED_ROWS * 16], pT_, pCopy);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(SYNC_SOFTMAX_READY[kSlot]);
                    }
                }
            }

            // ---------------- Stage D: update / finalize for k = t - 2 ----------------
            if (t >= 2) {
                const UnitDesc& kd = ring[(t - 2) & 3];
                int32_t kFlat = kd.flatIdx;
                if (kd.isShared) {
                    if constexpr (GF == 1) {
                        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_V>(SYNC_PV_READY);
                        __ubuf__ ElementS* pvUb = (__ubuf__ ElementS*)pvSharedT_.GetPhyAddr();
                        __ubuf__ ElementS* oUb =
                            (__ubuf__ ElementS*)oSharedT_[kd.blockInGroup].GetPhyAddr();
                        if (kd.isFirstShared) {
                            VfCopyO(oUb, pvUb);
                        } else {
                            __ubuf__ ElementS* expMaxUb = (__ubuf__ ElementS*)expMaxRingT_[kFlat % 3].GetPhyAddr();
                            VfRescaleO(oUb, pvUb, expMaxUb);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(SYNC_PV_UB_RELEASE);
                    }
                } else {
                    if constexpr (GF == 2) {
                        if (kd.sharedUnits > 0 && kd.uu == 0) {
                            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_V>(SYNC_PV_READY);
                        }
                    }
                    AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_V>(SYNC_PV_READY_U);
                    __ubuf__ ElementS* outFloatUb = (__ubuf__ ElementS*)outFloatT_.GetPhyAddr();
                    __ubuf__ ElementS* oUb =
                        (__ubuf__ ElementS*)oSharedT_[kd.blockInGroup].GetPhyAddr();
                    int32_t pvSlot = (UN_PV_SLOTS == 2) ? kd.kSlot : 0;
                    __ubuf__ ElementS* pvUb = (__ubuf__ ElementS*)pvUnsharedT_[pvSlot].GetPhyAddr();
                    __ubuf__ ElementS* snapMaxUb = (__ubuf__ ElementS*)snapMaxRingT_[kd.snapSlot].GetPhyAddr();
                    __ubuf__ ElementS* snapSumUb = (__ubuf__ ElementS*)snapSumRingT_[kd.snapSlot].GetPhyAddr();
                    __ubuf__ ElementS* uMaxUb = (__ubuf__ ElementS*)uMaxRingT_[kFlat % 3].GetPhyAddr();
                    __ubuf__ ElementS* uSumUb = (__ubuf__ ElementS*)uSumRingT_[kFlat % 3].GetPhyAddr();
                    VfFinalize(outFloatUb, oUb, pvUb, snapMaxUb, snapSumUb, uMaxUb, uSumUb, kd.uu);
                    if constexpr (GF == 2) {
                        if (kd.sharedUnits > 0 && kd.uu == UNITS - 1) {
                            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(SYNC_PV_UB_RELEASE);
                        }
                    }
                    AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(SYNC_PV_UB_RELEASE_U);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                    AscendC::Cast(outT_, outFloatT_, AscendC::RoundMode::CAST_ROUND, AIV_UNSHARED_ROWS * HEAD_DIM);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                    int32_t unitTokenStart = kd.taskTokenStart + kd.uu * TP;
                    for (int32_t hLocal = 0; hLocal < GROUP_SIZE / 2; ++hLocal) {
                        int32_t globalHead = kd.kvHead * GROUP_SIZE + subVecIdx_ * (GROUP_SIZE / 2) + hLocal;
                        int64_t oOff =
                            ((int64_t)(kd.batch * beamSize_ + unitTokenStart) * qHeads_ + globalHead) * HEAD_DIM;
                        AscendC::DataCopyExtParams oCopy(
                            static_cast<uint16_t>(TP),
                            static_cast<uint32_t>(HEAD_DIM * sizeof(ElementP)),
                            0,
                            static_cast<uint32_t>((qHeads_ - 1) * HEAD_DIM * sizeof(ElementP)),
                            0);
                        AscendC::DataCopyPad(gO_[oOff], outT_[hLocal * TP * HEAD_DIM], oCopy);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                }
            }

            if (deferredInit) {
                AscendC::Duplicate(oSharedT_[deferredInitBlock], 0.0f, AIV_SHARED_ROWS * HEAD_DIM);
                AscendC::Duplicate(snapMaxRingT_[deferredInitSnap], MIN_VALUE, AIV_SHARED_ROWS);
                AscendC::Duplicate(snapSumRingT_[deferredInitSnap], 0.0f, AIV_SHARED_ROWS);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(SYNC_P_CONSUMED);
        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(SYNC_P_CONSUMED_U);
        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(SYNC_P_CONSUMED_U);
    }

    // ---------------------------------------------------------------------
    // Vector functions (AIV)
    // ---------------------------------------------------------------------
    __simd_vf__ inline void VfSharedScaleMaxFull(
        __ubuf__ ElementS* srcUb, __ubuf__ ElementS* nowMaxUb, ElementS scale) {
        using namespace AscendC::Reg;
        RegTensor<ElementS> v0;
        RegTensor<ElementS> v1;
        RegTensor<ElementS> v2;
        RegTensor<ElementS> v3;
        RegTensor<ElementS> m0;
        RegTensor<ElementS> m1;
        RegTensor<ElementS> maxTmp;
        RegTensor<ElementS> maxV;
        UnalignReg maxUreg;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        for (uint16_t i = 0; i < AIV_SHARED_ROWS; ++i) {
            __ubuf__ ElementS* row = srcUb + i * SHARED_N;
            if constexpr (SHARED_N == 256) {
                LoadAlign(v0, row);
                LoadAlign(v1, row + 64);
                LoadAlign(v2, row + 128);
                LoadAlign(v3, row + 192);
                Max(m0, v0, v1, pregFull);
                Max(m1, v2, v3, pregFull);
                Max(maxTmp, m0, m1, pregFull);
            } else {
                LoadAlign(v0, row);
                LoadAlign(v1, row + 64);
                Max(maxTmp, v0, v1, pregFull);
            }
            ReduceMax(maxV, maxTmp, pregFull);
            Muls(maxV, maxV, scale, pregFull);
            StoreUnAlign<ElementS, PostLiteral::POST_MODE_UPDATE>(nowMaxUb, maxV, maxUreg, 1);
        }
        StoreUnAlignPost(nowMaxUb, maxUreg, 0);
    }

    __simd_vf__ inline void VfSharedScaleMax(
        __ubuf__ ElementS* srcUb, __ubuf__ ElementS* nowMaxUb, uint32_t validN, ElementS scale) {
        using namespace AscendC::Reg;
        RegTensor<ElementS> minVreg;
        RegTensor<ElementS> maxAccVreg;
        RegTensor<ElementS> maxVreg;
        UnalignReg maxUreg;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        Duplicate(minVreg, MIN_VALUE);
        for (uint16_t i = 0; i < AIV_SHARED_ROWS; ++i) {
            Duplicate(maxAccVreg, MIN_VALUE);
            for (int32_t c = 0; c < SHARED_N / 64; ++c) {
                int32_t valid = static_cast<int32_t>(validN) - c * 64;
                __ubuf__ ElementS* ptr = srcUb + i * SHARED_N + c * 64;
                RegTensor<ElementS> v;
                if (valid >= 64) {
                    LoadAlign(v, ptr);
                    Muls(v, v, scale, pregFull);
                } else if (valid > 0) {
                    uint32_t validU = static_cast<uint32_t>(valid);
                    MaskReg pregTail = UpdateMask<ElementS>(validU);
                    LoadAlign(v, ptr);
                    Muls(v, v, scale, pregTail);
                    Select(v, v, minVreg, pregTail);
                } else {
                    Duplicate(v, MIN_VALUE);
                }
                StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(ptr, v, pregFull);
                Max(maxAccVreg, maxAccVreg, v, pregFull);
            }
            ReduceMax(maxVreg, maxAccVreg, pregFull);
            StoreUnAlign<ElementS, PostLiteral::POST_MODE_UPDATE>(nowMaxUb, maxVreg, maxUreg, 1);
        }
        StoreUnAlignPost(nowMaxUb, maxUreg, 0);
    }

    __simd_vf__ inline void VfSharedUpdateMax(
        __ubuf__ ElementS* nowMaxUb, __ubuf__ ElementS* stateMaxUb) {
        using namespace AscendC::Reg;
        RegTensor<ElementS> nowV;
        RegTensor<ElementS> stateV;
        RegTensor<ElementS> maxV;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        LoadAlign(nowV, nowMaxUb);
        LoadAlign(stateV, stateMaxUb);
        Max(maxV, nowV, stateV, pregFull);
        StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(nowMaxUb, maxV, pregFull);
    }

    __simd_vf__ inline void VfSharedScaleMaxFullRange(
        __ubuf__ ElementS* srcUb, __ubuf__ ElementS* nowMaxUb, ElementS scale,
        uint16_t rowStart, uint16_t rowCount) {
        using namespace AscendC::Reg;
        RegTensor<ElementS> v0;
        RegTensor<ElementS> v1;
        RegTensor<ElementS> v2;
        RegTensor<ElementS> v3;
        RegTensor<ElementS> m0;
        RegTensor<ElementS> m1;
        RegTensor<ElementS> maxTmp;
        RegTensor<ElementS> maxV;
        UnalignReg maxUreg;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        for (uint16_t i = 0; i < rowCount; ++i) {
            __ubuf__ ElementS* row = srcUb + (rowStart + i) * SHARED_N;
            if constexpr (SHARED_N == 256) {
                LoadAlign(v0, row);
                LoadAlign(v1, row + 64);
                LoadAlign(v2, row + 128);
                LoadAlign(v3, row + 192);
                Max(m0, v0, v1, pregFull);
                Max(m1, v2, v3, pregFull);
                Max(maxTmp, m0, m1, pregFull);
            } else {
                LoadAlign(v0, row);
                LoadAlign(v1, row + 64);
                Max(maxTmp, v0, v1, pregFull);
            }
            ReduceMax(maxV, maxTmp, pregFull);
            Muls(maxV, maxV, scale, pregFull);
            StoreUnAlign<ElementS, PostLiteral::POST_MODE_UPDATE>(nowMaxUb, maxV, maxUreg, 1);
        }
        StoreUnAlignPost(nowMaxUb, maxUreg, 0);
    }

    __simd_vf__ inline void VfSharedScaleMaxRange(
        __ubuf__ ElementS* srcUb, __ubuf__ ElementS* nowMaxUb, uint32_t validN, ElementS scale,
        uint16_t rowStart, uint16_t rowCount) {
        using namespace AscendC::Reg;
        RegTensor<ElementS> minVreg;
        RegTensor<ElementS> maxAccVreg;
        RegTensor<ElementS> maxVreg;
        UnalignReg maxUreg;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        Duplicate(minVreg, MIN_VALUE);
        for (uint16_t i = 0; i < rowCount; ++i) {
            Duplicate(maxAccVreg, MIN_VALUE);
            for (int32_t c = 0; c < SHARED_N / 64; ++c) {
                int32_t valid = static_cast<int32_t>(validN) - c * 64;
                __ubuf__ ElementS* ptr = srcUb + (rowStart + i) * SHARED_N + c * 64;
                RegTensor<ElementS> v;
                if (valid >= 64) {
                    LoadAlign(v, ptr);
                    Muls(v, v, scale, pregFull);
                } else if (valid > 0) {
                    uint32_t validU = static_cast<uint32_t>(valid);
                    MaskReg pregTail = UpdateMask<ElementS>(validU);
                    LoadAlign(v, ptr);
                    Muls(v, v, scale, pregTail);
                    Select(v, v, minVreg, pregTail);
                } else {
                    Duplicate(v, MIN_VALUE);
                }
                StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(ptr, v, pregFull);
                Max(maxAccVreg, maxAccVreg, v, pregFull);
            }
            ReduceMax(maxVreg, maxAccVreg, pregFull);
            StoreUnAlign<ElementS, PostLiteral::POST_MODE_UPDATE>(nowMaxUb, maxVreg, maxUreg, 1);
        }
        StoreUnAlignPost(nowMaxUb, maxUreg, 0);
    }

    __simd_vf__ inline void VfSharedUpdateMaxRange(
        __ubuf__ ElementS* nowMaxUb, __ubuf__ ElementS* stateMaxUb, uint16_t rowCount) {
        using namespace AscendC::Reg;
        RegTensor<ElementS> nowV;
        RegTensor<ElementS> stateV;
        RegTensor<ElementS> maxV;
        uint32_t cnt = rowCount;
        MaskReg preg = UpdateMask<ElementS>(cnt);
        LoadAlign(nowV, nowMaxUb);
        LoadAlign(stateV, stateMaxUb);
        Max(maxV, nowV, stateV, preg);
        StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(nowMaxUb, maxV, preg);
    }

    __simd_vf__ inline void VfSharedExpSubSumFull(
        __ubuf__ ElementP* expUb, __ubuf__ ElementS* srcUb, __ubuf__ ElementS* nowMaxUb,
        __ubuf__ ElementS* nowSumUb, ElementS scale, uint16_t rowStart, uint16_t rowCount) {
        using namespace AscendC::Reg;
        constexpr static CastTrait castTraitZero = {
            RegLayout::ZERO,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };
        constexpr static CastTrait castTraitOne = {
            RegLayout::ONE,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };
        RegTensor<ElementS> srcV0;
        RegTensor<ElementS> srcV1;
        RegTensor<ElementS> e0;
        RegTensor<ElementS> e1;
        RegTensor<ElementS> sumTmp;
        RegTensor<ElementS> sumV;
        RegTensor<ElementS> sumAcc;
        RegTensor<ElementS> maxV;
        RegTensor<ElementP> d0;
        RegTensor<ElementP> d1;
        RegTensor<ElementP> d;
        UnalignReg sumUreg;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        MaskReg pregFull16 = CreateMask<uint16_t, MaskPattern::ALL>();
        for (uint16_t i = rowStart; i < rowStart + rowCount; ++i) {
            LoadAlign<ElementS, LoadDist::DIST_BRC_B32>(maxV, nowMaxUb + i);
            for (int32_t h = 0; h < SHARED_N / 128; ++h) {
                LoadAlign<ElementS, LoadDist::DIST_DINTLV_B32>(
                    srcV0, srcV1, srcUb + i * SHARED_N + h * 128);
                Muls(srcV0, srcV0, scale, pregFull);
                Muls(srcV1, srcV1, scale, pregFull);
                ExpSub(e0, srcV0, maxV, pregFull);
                ExpSub(e1, srcV1, maxV, pregFull);
                if (h == 0) {
                    Add(sumAcc, e0, e1, pregFull);
                } else {
                    Add(sumTmp, e0, e1, pregFull);
                    Add(sumAcc, sumAcc, sumTmp, pregFull);
                }
                Cast<ElementP, ElementS, castTraitZero>(d0, e0, pregFull);
                Cast<ElementP, ElementS, castTraitOne>(d1, e1, pregFull);
                Or((RegTensor<uint16_t>&)d, (RegTensor<uint16_t>&)d0, (RegTensor<uint16_t>&)d1, pregFull16);
                __ubuf__ ElementP* dst = expUb + h * 8 * 64 * 16 + i * 16;
                StoreAlign<ElementP, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                    dst, d, 64, REPEAT_STRIDE, pregFull16);
            }
            ReduceSum(sumV, sumAcc, pregFull);
            StoreUnAlign<ElementS, PostLiteral::POST_MODE_UPDATE>(nowSumUb, sumV, sumUreg, 1);
        }
        StoreUnAlignPost(nowSumUb, sumUreg, 0);
    }

    __simd_vf__ inline void VfSharedExpSubSum(
        __ubuf__ ElementP* expUb, __ubuf__ ElementS* srcUb, __ubuf__ ElementS* nowMaxUb,
        __ubuf__ ElementS* nowSumUb, uint16_t rowStart, uint16_t rowCount) {
        using namespace AscendC::Reg;
        constexpr static CastTrait castTraitZero = {
            RegLayout::ZERO,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };
        constexpr static CastTrait castTraitOne = {
            RegLayout::ONE,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };
        RegTensor<ElementS> srcV0;
        RegTensor<ElementS> srcV1;
        RegTensor<ElementS> e0;
        RegTensor<ElementS> e1;
        RegTensor<ElementS> sumTmp;
        RegTensor<ElementS> sumV;
        RegTensor<ElementS> sumAcc;
        RegTensor<ElementS> maxV;
        RegTensor<ElementP> d0;
        RegTensor<ElementP> d1;
        RegTensor<ElementP> d;
        UnalignReg sumUreg;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        MaskReg pregFull16 = CreateMask<uint16_t, MaskPattern::ALL>();
        for (uint16_t i = rowStart; i < rowStart + rowCount; ++i) {
            LoadAlign<ElementS, LoadDist::DIST_BRC_B32>(maxV, nowMaxUb + i);
            for (int32_t h = 0; h < SHARED_N / 128; ++h) {
                LoadAlign<ElementS, LoadDist::DIST_DINTLV_B32>(
                    srcV0, srcV1, srcUb + i * SHARED_N + h * 128);
                ExpSub(e0, srcV0, maxV, pregFull);
                ExpSub(e1, srcV1, maxV, pregFull);
                if (h == 0) {
                    Add(sumAcc, e0, e1, pregFull);
                } else {
                    Add(sumTmp, e0, e1, pregFull);
                    Add(sumAcc, sumAcc, sumTmp, pregFull);
                }
                Cast<ElementP, ElementS, castTraitZero>(d0, e0, pregFull);
                Cast<ElementP, ElementS, castTraitOne>(d1, e1, pregFull);
                Or((RegTensor<uint16_t>&)d, (RegTensor<uint16_t>&)d0, (RegTensor<uint16_t>&)d1, pregFull16);
                __ubuf__ ElementP* dst = expUb + h * 8 * 64 * 16 + i * 16;
                StoreAlign<ElementP, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                    dst, d, 64, REPEAT_STRIDE, pregFull16);
            }
            ReduceSum(sumV, sumAcc, pregFull);
            StoreUnAlign<ElementS, PostLiteral::POST_MODE_UPDATE>(nowSumUb, sumV, sumUreg, 1);
        }
        StoreUnAlignPost(nowSumUb, sumUreg, 0);
    }

    __simd_vf__ inline void VfSharedExpSubSumFullRange(
        __ubuf__ ElementP* expUb, __ubuf__ ElementS* srcUb, __ubuf__ ElementS* nowMaxUb,
        __ubuf__ ElementS* nowSumUb, ElementS scale, uint16_t rowStart, uint16_t rowCount) {
        using namespace AscendC::Reg;
        constexpr static CastTrait castTraitZero = {
            RegLayout::ZERO,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };
        constexpr static CastTrait castTraitOne = {
            RegLayout::ONE,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };
        RegTensor<ElementS> srcV0;
        RegTensor<ElementS> srcV1;
        RegTensor<ElementS> e0;
        RegTensor<ElementS> e1;
        RegTensor<ElementS> sumTmp;
        RegTensor<ElementS> sumV;
        RegTensor<ElementS> sumAcc;
        RegTensor<ElementS> maxV;
        RegTensor<ElementP> d0;
        RegTensor<ElementP> d1;
        RegTensor<ElementP> d;
        UnalignReg sumUreg;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        MaskReg pregFull16 = CreateMask<uint16_t, MaskPattern::ALL>();
        for (uint16_t i = rowStart; i < rowStart + rowCount; ++i) {
            LoadAlign<ElementS, LoadDist::DIST_BRC_B32>(maxV, nowMaxUb + (i - rowStart));
            for (int32_t h = 0; h < SHARED_N / 128; ++h) {
                LoadAlign<ElementS, LoadDist::DIST_DINTLV_B32>(
                    srcV0, srcV1, srcUb + i * SHARED_N + h * 128);
                Muls(srcV0, srcV0, scale, pregFull);
                Muls(srcV1, srcV1, scale, pregFull);
                ExpSub(e0, srcV0, maxV, pregFull);
                ExpSub(e1, srcV1, maxV, pregFull);
                if (h == 0) {
                    Add(sumAcc, e0, e1, pregFull);
                } else {
                    Add(sumTmp, e0, e1, pregFull);
                    Add(sumAcc, sumAcc, sumTmp, pregFull);
                }
                Cast<ElementP, ElementS, castTraitZero>(d0, e0, pregFull);
                Cast<ElementP, ElementS, castTraitOne>(d1, e1, pregFull);
                Or((RegTensor<uint16_t>&)d, (RegTensor<uint16_t>&)d0, (RegTensor<uint16_t>&)d1, pregFull16);
                __ubuf__ ElementP* dst = expUb + h * 8 * 64 * 16 + i * 16;
                StoreAlign<ElementP, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                    dst, d, 64, REPEAT_STRIDE, pregFull16);
            }
            ReduceSum(sumV, sumAcc, pregFull);
            StoreUnAlign<ElementS, PostLiteral::POST_MODE_UPDATE>(nowSumUb, sumV, sumUreg, 1);
        }
        StoreUnAlignPost(nowSumUb, sumUreg, 0);
    }

    __simd_vf__ inline void VfSharedSoftmaxFullRange(
        __ubuf__ ElementP* expUb, __ubuf__ ElementS* srcUb, __ubuf__ ElementS* nowMaxUb,
        __ubuf__ ElementS* stateMaxUb, __ubuf__ ElementS* nowSumUb, ElementS scale,
        uint16_t rowStart, uint16_t rowCount) {
        using namespace AscendC::Reg;
        constexpr static CastTrait castTraitZero = {
            RegLayout::ZERO,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };
        constexpr static CastTrait castTraitOne = {
            RegLayout::ONE,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };
        RegTensor<ElementS> v0;
        RegTensor<ElementS> v1;
        RegTensor<ElementS> v2;
        RegTensor<ElementS> v3;
        RegTensor<ElementS> m0;
        RegTensor<ElementS> m1;
        RegTensor<ElementS> maxV;
        RegTensor<ElementS> stateV;
        RegTensor<ElementP> d0;
        RegTensor<ElementP> d1;
        RegTensor<ElementP> d;
        UnalignReg maxUreg;
        UnalignReg sumUreg;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        MaskReg pregFull16 = CreateMask<uint16_t, MaskPattern::ALL>();
        for (uint16_t i = 0; i < rowCount; ++i) {
            uint16_t gi = rowStart + i;
            __ubuf__ ElementS* row = srcUb + gi * SHARED_N;
            LoadAlign<ElementS, LoadDist::DIST_DINTLV_B32>(v0, v1, row);
            LoadAlign<ElementS, LoadDist::DIST_DINTLV_B32>(v2, v3, row + 128);
            Muls(v0, v0, scale, pregFull);
            Muls(v1, v1, scale, pregFull);
            Muls(v2, v2, scale, pregFull);
            Muls(v3, v3, scale, pregFull);
            Max(m0, v0, v1, pregFull);
            Max(m1, v2, v3, pregFull);
            Max(m0, m0, m1, pregFull);
            ReduceMax(maxV, m0, pregFull);
            LoadAlign<ElementS, LoadDist::DIST_BRC_B32>(stateV, stateMaxUb + i);
            Max(maxV, maxV, stateV, pregFull);
            Duplicate(maxV, maxV, pregFull);
            StoreUnAlign<ElementS, PostLiteral::POST_MODE_UPDATE>(nowMaxUb, maxV, maxUreg, 1);
            ExpSub(v0, v0, maxV, pregFull);
            ExpSub(v1, v1, maxV, pregFull);
            ExpSub(v2, v2, maxV, pregFull);
            ExpSub(v3, v3, maxV, pregFull);
            Add(m0, v0, v1, pregFull);
            Add(m1, v2, v3, pregFull);
            Add(m0, m0, m1, pregFull);
            Cast<ElementP, ElementS, castTraitZero>(d0, v0, pregFull);
            Cast<ElementP, ElementS, castTraitOne>(d1, v1, pregFull);
            Or((RegTensor<uint16_t>&)d, (RegTensor<uint16_t>&)d0, (RegTensor<uint16_t>&)d1, pregFull16);
            __ubuf__ ElementP* dst0 = expUb + gi * 16;
            StoreAlign<ElementP, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                dst0, d, 64, REPEAT_STRIDE, pregFull16);
            Cast<ElementP, ElementS, castTraitZero>(d0, v2, pregFull);
            Cast<ElementP, ElementS, castTraitOne>(d1, v3, pregFull);
            Or((RegTensor<uint16_t>&)d, (RegTensor<uint16_t>&)d0, (RegTensor<uint16_t>&)d1, pregFull16);
            __ubuf__ ElementP* dst1 = expUb + 8 * 64 * 16 + gi * 16;
            StoreAlign<ElementP, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                dst1, d, 64, REPEAT_STRIDE, pregFull16);
            ReduceSum(maxV, m0, pregFull);
            StoreUnAlign<ElementS, PostLiteral::POST_MODE_UPDATE>(nowSumUb, maxV, sumUreg, 1);
        }
        StoreUnAlignPost(nowMaxUb, maxUreg, 0);
        StoreUnAlignPost(nowSumUb, sumUreg, 0);
    }

    __simd_vf__ inline void VfSharedScaleMaskRange(
        __ubuf__ ElementS* srcUb, uint32_t validN, ElementS scale,
        uint16_t rowStart, uint16_t rowCount) {
        using namespace AscendC::Reg;
        RegTensor<ElementS> minVreg;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        Duplicate(minVreg, MIN_VALUE);
        for (uint16_t i = 0; i < rowCount; ++i) {
            for (int32_t c = 0; c < SHARED_N / 64; ++c) {
                int32_t valid = static_cast<int32_t>(validN) - c * 64;
                __ubuf__ ElementS* ptr = srcUb + (rowStart + i) * SHARED_N + c * 64;
                RegTensor<ElementS> v;
                if (valid >= 64) {
                    LoadAlign(v, ptr);
                    Muls(v, v, scale, pregFull);
                } else if (valid > 0) {
                    uint32_t validU = static_cast<uint32_t>(valid);
                    MaskReg pregTail = UpdateMask<ElementS>(validU);
                    LoadAlign(v, ptr);
                    Muls(v, v, scale, pregTail);
                    Select(v, v, minVreg, pregTail);
                } else {
                    Duplicate(v, MIN_VALUE);
                }
                StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(ptr, v, pregFull);
            }
        }
    }

    __simd_vf__ inline void VfSharedSoftmaxFixedRef(
        __ubuf__ ElementP* expUb, __ubuf__ ElementS* srcUb, __ubuf__ ElementS* refMaxUb,
        __ubuf__ ElementS* nowSumUb, ElementS scale, uint16_t rowStart, uint16_t rowCount) {
        using namespace AscendC::Reg;
        constexpr static CastTrait castTraitZero = {
            RegLayout::ZERO,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };
        constexpr static CastTrait castTraitOne = {
            RegLayout::ONE,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };
        RegTensor<ElementS> v0;
        RegTensor<ElementS> v1;
        RegTensor<ElementS> v2;
        RegTensor<ElementS> v3;
        RegTensor<ElementS> m0;
        RegTensor<ElementS> m1;
        RegTensor<ElementS> maxV;
        RegTensor<ElementP> d0;
        RegTensor<ElementP> d1;
        RegTensor<ElementP> d;
        UnalignReg sumUreg;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        MaskReg pregFull16 = CreateMask<uint16_t, MaskPattern::ALL>();
        for (uint16_t i = 0; i < rowCount; ++i) {
            uint16_t gi = rowStart + i;
            __ubuf__ ElementS* row = srcUb + gi * SHARED_N;
            LoadAlign<ElementS, LoadDist::DIST_BRC_B32>(maxV, refMaxUb + i);
            LoadAlign<ElementS, LoadDist::DIST_DINTLV_B32>(v0, v1, row);
            LoadAlign<ElementS, LoadDist::DIST_DINTLV_B32>(v2, v3, row + 128);
            Muls(v0, v0, scale, pregFull);
            Muls(v1, v1, scale, pregFull);
            Muls(v2, v2, scale, pregFull);
            Muls(v3, v3, scale, pregFull);
            ExpSub(v0, v0, maxV, pregFull);
            ExpSub(v1, v1, maxV, pregFull);
            ExpSub(v2, v2, maxV, pregFull);
            ExpSub(v3, v3, maxV, pregFull);
            Add(m0, v0, v1, pregFull);
            Add(m1, v2, v3, pregFull);
            Add(m0, m0, m1, pregFull);
            Cast<ElementP, ElementS, castTraitZero>(d0, v0, pregFull);
            Cast<ElementP, ElementS, castTraitOne>(d1, v1, pregFull);
            Or((RegTensor<uint16_t>&)d, (RegTensor<uint16_t>&)d0, (RegTensor<uint16_t>&)d1, pregFull16);
            __ubuf__ ElementP* dst0 = expUb + gi * 16;
            StoreAlign<ElementP, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                dst0, d, 64, REPEAT_STRIDE, pregFull16);
            Cast<ElementP, ElementS, castTraitZero>(d0, v2, pregFull);
            Cast<ElementP, ElementS, castTraitOne>(d1, v3, pregFull);
            Or((RegTensor<uint16_t>&)d, (RegTensor<uint16_t>&)d0, (RegTensor<uint16_t>&)d1, pregFull16);
            __ubuf__ ElementP* dst1 = expUb + 8 * 64 * 16 + gi * 16;
            StoreAlign<ElementP, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                dst1, d, 64, REPEAT_STRIDE, pregFull16);
            ReduceSum(maxV, m0, pregFull);
            StoreUnAlign<ElementS, PostLiteral::POST_MODE_UPDATE>(nowSumUb, maxV, sumUreg, 1);
        }
        StoreUnAlignPost(nowSumUb, sumUreg, 0);
    }

    __simd_vf__ inline void VfSharedAccumSum(
        __ubuf__ ElementS* stateSumUb, __ubuf__ ElementS* nowSumUb) {
        using namespace AscendC::Reg;
        RegTensor<ElementS> stateV;
        RegTensor<ElementS> nowV;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        LoadAlign(stateV, stateSumUb);
        LoadAlign(nowV, nowSumUb);
        Add(stateV, stateV, nowV, pregFull);
        StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(stateSumUb, stateV, pregFull);
    }

    __simd_vf__ inline void VfAddO(__ubuf__ ElementS* oUb, __ubuf__ ElementS* pvUb) {
        using namespace AscendC::Reg;
        RegTensor<ElementS> oV;
        RegTensor<ElementS> pvV;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        for (uint16_t i = 0; i < AIV_SHARED_ROWS; ++i) {
            for (int32_t j = 0; j < 2; ++j) {
                LoadAlign(oV, oUb + i * HEAD_DIM + j * 64);
                LoadAlign(pvV, pvUb + i * HEAD_DIM + j * 64);
                Add(oV, oV, pvV, pregFull);
                StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(oUb + i * HEAD_DIM + j * 64, oV, pregFull);
            }
        }
    }

    __simd_vf__ inline void VfFillMin(__ubuf__ ElementS* dstUb) {
        using namespace AscendC::Reg;
        RegTensor<ElementS> v;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        Duplicate(v, MIN_VALUE);
        StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(dstUb, v, pregFull);
    }

    __simd_vf__ inline void VfSharedExpSubSumRange(
        __ubuf__ ElementP* expUb, __ubuf__ ElementS* srcUb, __ubuf__ ElementS* nowMaxUb,
        __ubuf__ ElementS* nowSumUb, uint16_t rowStart, uint16_t rowCount) {
        using namespace AscendC::Reg;
        constexpr static CastTrait castTraitZero = {
            RegLayout::ZERO,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };
        constexpr static CastTrait castTraitOne = {
            RegLayout::ONE,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };
        RegTensor<ElementS> srcV0;
        RegTensor<ElementS> srcV1;
        RegTensor<ElementS> e0;
        RegTensor<ElementS> e1;
        RegTensor<ElementS> sumTmp;
        RegTensor<ElementS> sumV;
        RegTensor<ElementS> sumAcc;
        RegTensor<ElementS> maxV;
        RegTensor<ElementP> d0;
        RegTensor<ElementP> d1;
        RegTensor<ElementP> d;
        UnalignReg sumUreg;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        MaskReg pregFull16 = CreateMask<uint16_t, MaskPattern::ALL>();
        for (uint16_t i = rowStart; i < rowStart + rowCount; ++i) {
            LoadAlign<ElementS, LoadDist::DIST_BRC_B32>(maxV, nowMaxUb + (i - rowStart));
            for (int32_t h = 0; h < SHARED_N / 128; ++h) {
                LoadAlign<ElementS, LoadDist::DIST_DINTLV_B32>(
                    srcV0, srcV1, srcUb + i * SHARED_N + h * 128);
                ExpSub(e0, srcV0, maxV, pregFull);
                ExpSub(e1, srcV1, maxV, pregFull);
                if (h == 0) {
                    Add(sumAcc, e0, e1, pregFull);
                } else {
                    Add(sumTmp, e0, e1, pregFull);
                    Add(sumAcc, sumAcc, sumTmp, pregFull);
                }
                Cast<ElementP, ElementS, castTraitZero>(d0, e0, pregFull);
                Cast<ElementP, ElementS, castTraitOne>(d1, e1, pregFull);
                Or((RegTensor<uint16_t>&)d, (RegTensor<uint16_t>&)d0, (RegTensor<uint16_t>&)d1, pregFull16);
                __ubuf__ ElementP* dst = expUb + h * 8 * 64 * 16 + i * 16;
                StoreAlign<ElementP, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                    dst, d, 64, REPEAT_STRIDE, pregFull16);
            }
            ReduceSum(sumV, sumAcc, pregFull);
            StoreUnAlign<ElementS, PostLiteral::POST_MODE_UPDATE>(nowSumUb, sumV, sumUreg, 1);
        }
        StoreUnAlignPost(nowSumUb, sumUreg, 0);
    }

    __simd_vf__ inline void VfInitSharedState(
        __ubuf__ ElementS* stateMaxUb, __ubuf__ ElementS* stateSumUb, __ubuf__ ElementS* nowMaxUb,
        __ubuf__ ElementS* nowSumUb) {
        using namespace AscendC::Reg;
        RegTensor<ElementS> vMax;
        RegTensor<ElementS> vSum;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        LoadAlign(vMax, nowMaxUb);
        LoadAlign(vSum, nowSumUb);
        StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(stateMaxUb, vMax, pregFull);
        StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(stateSumUb, vSum, pregFull);
    }

    __simd_vf__ inline void VfSharedUpdateState(
        __ubuf__ ElementS* stateMaxUb, __ubuf__ ElementS* stateSumUb, __ubuf__ ElementS* nowMaxUb,
        __ubuf__ ElementS* nowSumUb, __ubuf__ ElementS* expMaxUb) {
        using namespace AscendC::Reg;
        RegTensor<ElementS> stateMaxV;
        RegTensor<ElementS> nowMaxV;
        RegTensor<ElementS> expMaxV;
        RegTensor<ElementS> stateSumV;
        RegTensor<ElementS> nowSumV;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        LoadAlign(stateMaxV, stateMaxUb);
        LoadAlign(nowMaxV, nowMaxUb);
        ExpSub(expMaxV, stateMaxV, nowMaxV, pregFull);
        StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(expMaxUb, expMaxV, pregFull);
        StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(stateMaxUb, nowMaxV, pregFull);
        LoadAlign(stateSumV, stateSumUb);
        LoadAlign(nowSumV, nowSumUb);
        MulDstAdd(expMaxV, stateSumV, nowSumV, pregFull);
        StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(stateSumUb, expMaxV, pregFull);
    }

    __simd_vf__ inline void VfMergeSumHalf(
        __ubuf__ ElementS* dstUb, __ubuf__ ElementS* srcUb) {
        using namespace AscendC::Reg;
        RegTensor<ElementS> v;
        uint32_t halfCount = AIV_SHARED_ROWS / 2;
        MaskReg pregHalf = UpdateMask<ElementS>(halfCount);
        LoadAlign(v, srcUb);
        StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(dstUb, v, pregHalf);
    }

    __simd_vf__ inline void VfSnapshot(
        __ubuf__ ElementS* snapMaxUb, __ubuf__ ElementS* snapSumUb, __ubuf__ ElementS* stateMaxUb,
        __ubuf__ ElementS* stateSumUb) {
        using namespace AscendC::Reg;
        RegTensor<ElementS> vMax;
        RegTensor<ElementS> vSum;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        LoadAlign(vMax, stateMaxUb);
        LoadAlign(vSum, stateSumUb);
        StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(snapMaxUb, vMax, pregFull);
        StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(snapSumUb, vSum, pregFull);
    }

    __simd_vf__ inline void VfCopyO(__ubuf__ ElementS* oUb, __ubuf__ ElementS* pvUb) {
        using namespace AscendC::Reg;
        RegTensor<ElementS> v;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        for (uint16_t i = 0; i < AIV_SHARED_ROWS; ++i) {
            for (int32_t j = 0; j < 2; ++j) {
                LoadAlign(v, pvUb + i * HEAD_DIM + j * 64);
                StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(oUb + i * HEAD_DIM + j * 64, v, pregFull);
            }
        }
    }

    __simd_vf__ inline void VfRescaleO(
        __ubuf__ ElementS* oUb, __ubuf__ ElementS* pvUb, __ubuf__ ElementS* expMaxUb) {
        using namespace AscendC::Reg;
        RegTensor<ElementS> scaleV;
        RegTensor<ElementS> oV;
        RegTensor<ElementS> pvV;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        for (uint16_t i = 0; i < AIV_SHARED_ROWS; ++i) {
            LoadAlign<ElementS, LoadDist::DIST_BRC_B32>(scaleV, expMaxUb + i);
            for (int32_t j = 0; j < 2; ++j) {
                LoadAlign(oV, oUb + i * HEAD_DIM + j * 64);
                LoadAlign(pvV, pvUb + i * HEAD_DIM + j * 64);
                MulDstAdd(oV, scaleV, pvV, pregFull);
                StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(oUb + i * HEAD_DIM + j * 64, oV, pregFull);
            }
        }
    }

    __simd_vf__ inline void VfUnsharedMaskScale(
        __ubuf__ ElementS* srcUb, __ubuf__ uint8_t* maskUb, __ubuf__ ElementS* uMaxUb, ElementS scale) {
        using namespace AscendC::Reg;
        RegTensor<ElementS> minVreg;
        RegTensor<ElementS> v0;
        RegTensor<ElementS> v1;
        RegTensor<ElementS> maxTmp;
        RegTensor<ElementS> maxV;
        UnalignReg maxUreg;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        MaskReg pc0;
        MaskReg pc1;
        Duplicate(minVreg, MIN_VALUE);
        __ubuf__ uint32_t* mp0 = (__ubuf__ uint32_t*)maskUb;
        if constexpr (NU == 128) {
            __ubuf__ uint32_t* mp1 = (__ubuf__ uint32_t*)(maskUb + 64);
            for (uint16_t i = 0; i < AIV_UNSHARED_ROWS; ++i) {
                LoadAlign(v0, srcUb + i * HEAD_DIM);
                LoadAlign(v1, srcUb + i * HEAD_DIM + 64);
                Muls(v0, v0, scale, pregFull);
                Muls(v1, v1, scale, pregFull);
                LoadAlign<uint32_t, PostLiteral::POST_MODE_UPDATE, MaskDist::DIST_DS>(pc0, mp0, 128);
                LoadAlign<uint32_t, PostLiteral::POST_MODE_UPDATE, MaskDist::DIST_DS>(pc1, mp1, 128);
                Select(v0, v0, minVreg, pc0);
                Select(v1, v1, minVreg, pc1);
                StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(srcUb + i * HEAD_DIM, v0, pregFull);
                StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(srcUb + i * HEAD_DIM + 64, v1, pregFull);
                Max(maxTmp, v0, v1, pregFull);
                ReduceMax(maxV, maxTmp, pregFull);
                StoreUnAlign<ElementS, PostLiteral::POST_MODE_UPDATE>(uMaxUb, maxV, maxUreg, 1);
            }
        } else {
            for (uint16_t i = 0; i < AIV_UNSHARED_ROWS; ++i) {
                LoadAlign(v0, srcUb + i * HEAD_DIM);
                Muls(v0, v0, scale, pregFull);
                LoadAlign<uint32_t, PostLiteral::POST_MODE_UPDATE, MaskDist::DIST_DS>(pc0, mp0, 128);
                Select(v0, v0, minVreg, pc0);
                StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(srcUb + i * HEAD_DIM, v0, pregFull);
                ReduceMax(maxV, v0, pregFull);
                StoreUnAlign<ElementS, PostLiteral::POST_MODE_UPDATE>(uMaxUb, maxV, maxUreg, 1);
            }
        }
        StoreUnAlignPost(uMaxUb, maxUreg, 0);
    }

    __simd_vf__ inline void VfUnsharedExpSubSum(
        __ubuf__ ElementP* expUb, __ubuf__ ElementS* srcUb, __ubuf__ ElementS* uMaxUb,
        __ubuf__ ElementS* uSumUb) {
        using namespace AscendC::Reg;
        constexpr static CastTrait castTraitZero = {
            RegLayout::ZERO,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };
        constexpr static CastTrait castTraitOne = {
            RegLayout::ONE,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };
        RegTensor<ElementS> maxV;
        RegTensor<ElementS> src0;
        RegTensor<ElementS> src1;
        RegTensor<ElementS> e0;
        RegTensor<ElementS> e1;
        RegTensor<ElementS> sumV;
        RegTensor<ElementS> esum;
        RegTensor<ElementP> d0;
        RegTensor<ElementP> d1;
        RegTensor<ElementP> d;
        UnalignReg sumUreg;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        MaskReg pregFull16 = CreateMask<uint16_t, MaskPattern::ALL>();
        for (uint16_t i = 0; i < AIV_UNSHARED_ROWS; ++i) {
            LoadAlign<ElementS, LoadDist::DIST_BRC_B32>(maxV, uMaxUb + i);
            if constexpr (NU == 128) {
                LoadAlign<ElementS, LoadDist::DIST_DINTLV_B32>(src0, src1, srcUb + i * HEAD_DIM);
                ExpSub(e0, src0, maxV, pregFull);
                ExpSub(e1, src1, maxV, pregFull);
                Add(esum, e0, e1, pregFull);
                Cast<ElementP, ElementS, castTraitZero>(d0, e0, pregFull);
                Cast<ElementP, ElementS, castTraitOne>(d1, e1, pregFull);
                Or((RegTensor<uint16_t>&)d, (RegTensor<uint16_t>&)d0, (RegTensor<uint16_t>&)d1, pregFull16);
                __ubuf__ ElementP* dst = expUb + i * 16;
                StoreAlign<ElementP, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                    dst, d, 2 * AIV_UNSHARED_ROWS, REPEAT_STRIDE, pregFull16);
                ReduceSum(sumV, esum, pregFull);
            } else {
                LoadAlign(src0, srcUb + i * HEAD_DIM);
                ExpSub(e0, src0, maxV, pregFull);
                Cast<ElementP, ElementS, castTraitZero>(d0, e0, pregFull);
                DeInterleave(d1, d, d0, d0);
                __ubuf__ ElementP* dst = expUb + i * 16;
                StoreAlign<ElementP, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                    dst, d1, 2 * AIV_UNSHARED_ROWS, REPEAT_STRIDE, pregFull16);
                ReduceSum(sumV, e0, pregFull);
            }
            StoreUnAlign<ElementS, PostLiteral::POST_MODE_UPDATE>(uSumUb, sumV, sumUreg, 1);
        }
        StoreUnAlignPost(uSumUb, sumUreg, 0);
    }

    __simd_vf__ inline void VfUnsharedPacked(
        __ubuf__ ElementP* expUb, __ubuf__ ElementS* srcUb, __ubuf__ uint8_t* maskUb,
        __ubuf__ ElementS* uMaxUb, __ubuf__ ElementS* uSumUb, ElementS scale) {
        using namespace AscendC::Reg;
        constexpr static CastTrait castTraitZero = {
            RegLayout::ZERO,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };
        RegTensor<ElementS> minVreg;
        RegTensor<ElementS> v0;
        RegTensor<ElementS> maxV;
        RegTensor<ElementS> sumV;
        RegTensor<ElementP> d0;
        RegTensor<ElementP> d1;
        RegTensor<ElementP> d;
        UnalignReg maxUreg;
        UnalignReg sumUreg;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        MaskReg pregFull16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg pc0;
        Duplicate(minVreg, MIN_VALUE);
        __ubuf__ uint32_t* mp0 = (__ubuf__ uint32_t*)maskUb;
        for (uint16_t i = 0; i < AIV_UNSHARED_ROWS; ++i) {
            LoadAlign(v0, srcUb + i * 64);
            Muls(v0, v0, scale, pregFull);
            LoadAlign<uint32_t, PostLiteral::POST_MODE_UPDATE, MaskDist::DIST_DS>(pc0, mp0, 128);
            Select(v0, v0, minVreg, pc0);
            ReduceMax(maxV, v0, pregFull);
            StoreUnAlign<ElementS, PostLiteral::POST_MODE_UPDATE>(uMaxUb, maxV, maxUreg, 1);
            Duplicate(maxV, maxV, pregFull);
            ExpSub(v0, v0, maxV, pregFull);
            ReduceSum(sumV, v0, pregFull);
            StoreUnAlign<ElementS, PostLiteral::POST_MODE_UPDATE>(uSumUb, sumV, sumUreg, 1);
            Cast<ElementP, ElementS, castTraitZero>(d0, v0, pregFull);
            DeInterleave(d1, d, d0, d0);
            __ubuf__ ElementP* dst = expUb + i * 16;
            StoreAlign<ElementP, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                dst, d1, 2 * AIV_UNSHARED_ROWS, REPEAT_STRIDE, pregFull16);
        }
        StoreUnAlignPost(uMaxUb, maxUreg, 0);
        StoreUnAlignPost(uSumUb, sumUreg, 0);
    }

    __simd_vf__ inline void VfFinalize(
        __ubuf__ ElementS* outFloatUb, __ubuf__ ElementS* oSharedUb, __ubuf__ ElementS* pvUnsharedUb,
        __ubuf__ ElementS* snapMaxUb, __ubuf__ ElementS* snapSumUb, __ubuf__ ElementS* uMaxUb,
        __ubuf__ ElementS* uSumUb, int32_t uu) {
        using namespace AscendC::Reg;
        RegTensor<ElementS> sMaxV;
        RegTensor<ElementS> uMaxV;
        RegTensor<ElementS> gMaxV;
        RegTensor<ElementS> sScaleV;
        RegTensor<ElementS> uScaleV;
        RegTensor<ElementS> sSumV;
        RegTensor<ElementS> uSumV;
        RegTensor<ElementS> denomV;
        RegTensor<ElementS> invV;
        RegTensor<ElementS> oneV;
        RegTensor<ElementS> oV;
        RegTensor<ElementS> pvV;
        RegTensor<ElementS> accV;
        MaskReg pregFull = CreateMask<ElementS, MaskPattern::ALL>();
        Duplicate(oneV, 1.0f);
        for (uint16_t r = 0; r < AIV_UNSHARED_ROWS; ++r) {
            int32_t sharedRow = (r / TP) * TT + uu * TP + (r % TP);
            LoadAlign<ElementS, LoadDist::DIST_BRC_B32>(sMaxV, snapMaxUb + sharedRow);
            LoadAlign<ElementS, LoadDist::DIST_BRC_B32>(uMaxV, uMaxUb + r);
            Max(gMaxV, sMaxV, uMaxV, pregFull);
            ExpSub(sScaleV, sMaxV, gMaxV, pregFull);
            ExpSub(uScaleV, uMaxV, gMaxV, pregFull);
            LoadAlign<ElementS, LoadDist::DIST_BRC_B32>(sSumV, snapSumUb + sharedRow);
            LoadAlign<ElementS, LoadDist::DIST_BRC_B32>(uSumV, uSumUb + r);
            Mul(denomV, sSumV, sScaleV, pregFull);
            MulAddDst(denomV, uSumV, uScaleV, pregFull);
            Div(invV, oneV, denomV, pregFull);
            Mul(sScaleV, sScaleV, invV, pregFull);
            Mul(uScaleV, uScaleV, invV, pregFull);
            for (int32_t j = 0; j < 2; ++j) {
                LoadAlign(oV, oSharedUb + sharedRow * HEAD_DIM + j * 64);
                LoadAlign(pvV, pvUnsharedUb + r * HEAD_DIM + j * 64);
                Mul(accV, oV, sScaleV, pregFull);
                MulDstAdd(pvV, uScaleV, accV, pregFull);
                StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(
                    outFloatUb + r * HEAD_DIM + j * 64, pvV, pregFull);
            }
        }
    }
};

#endif // X_ATTN_FUSED_FA_INFER_CATLASS_KERNEL_H
