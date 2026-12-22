#ifndef FUSED_GDN_CONV_QKV_GATE_TILING_DATA_H
#define FUSED_GDN_CONV_QKV_GATE_TILING_DATA_H

#include <cstdint>
#include "../../causal_conv1d/op_kernel/causal_conv1d_tiling_data.h"

struct FusedGdnConvQkvGateTilingData {
    int64_t dim;            // conv_dim
    int64_t kernelSize;     // K
    int64_t hist;           // K - 1
    int64_t numCacheSlots;
    int64_t cacheHist;
    int64_t cacheStride;
    int64_t cacheColOffset;
    int64_t batch;          // num_seqs
    int64_t numTokens;
    int64_t keyDim;
    int64_t valueDim;
    int64_t numValueHeads;
    int64_t baseDim;        // channel tile
    int64_t baseDimCnt;
    int64_t blockDim;
    int64_t computeGate;
    int64_t mode;           // 0: generic correctness path; 1: optimized K=4 path
    int64_t optRunMode;     // 0: FN, 1: UPDATE
    int64_t optFnPlan;      // 1: CUTBS, 2: CUTBSD
    CausalConv1dTilingData causal;
};

#endif // FUSED_GDN_CONV_QKV_GATE_TILING_DATA_H
