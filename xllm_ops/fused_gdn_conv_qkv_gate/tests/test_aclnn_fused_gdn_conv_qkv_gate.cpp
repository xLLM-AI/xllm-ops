/**
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 *
 * Minimal aclnn two-stage call skeleton for FusedGdnConvQkvGate.
 * Scenario: single-sequence decode (T=1, N=1), FLOAT32, cache in-place alias.
 * This file is a skeleton/examples; it does not perform golden comparison.
 */
#include <cstdint>
#include <cstdio>
#include <vector>

#include "acl/acl.h"
#include "aclnn_fused_gdn_conv_qkv_gate.h"

#define CHECK_ACL(expr)                                                              \
    do {                                                                             \
        aclError _ret = (expr);                                                      \
        if (_ret != ACL_SUCCESS) {                                                   \
            std::fprintf(stderr, "ACL failed: %s at %s:%d, ret=%d\n", #expr,         \
                         __FILE__, __LINE__, static_cast<int>(_ret));                \
            return -1;                                                               \
        }                                                                            \
    } while (0)

#define CHECK_ACLNN(expr)                                                            \
    do {                                                                             \
        aclnnStatus _ret = (expr);                                                   \
        if (_ret != ACLNN_SUCCESS) {                                                 \
            std::fprintf(stderr, "ACLNN failed: %s at %s:%d, ret=%d\n", #expr,       \
                         __FILE__, __LINE__, static_cast<int>(_ret));                \
            return -1;                                                               \
        }                                                                            \
    } while (0)

namespace {

std::vector<int64_t> MakeContiguousStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    return strides;
}

aclTensor* CreateNdTensor(const std::vector<int64_t>& shape, aclDataType dtype, void* data)
{
    std::vector<int64_t> strides = MakeContiguousStrides(shape);
    return aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                           shape.size(), data);
}

void* AllocAndCopy(const void* hostData, size_t bytes)
{
    void* devData = nullptr;
    if (aclrtMalloc(&devData, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return nullptr;
    }
    if (hostData != nullptr && aclrtMemcpy(devData, bytes, hostData, bytes, ACL_MEMCPY_HOST_TO_DEVICE) !=
                                   ACL_SUCCESS) {
        aclrtFree(devData);
        return nullptr;
    }
    return devData;
}

} // namespace

int main()
{
    // Shape configuration (decode, single sequence).
    constexpr int64_t kernelSize = 4;
    constexpr int64_t cacheHist = 3;
    constexpr int64_t keyDim = 8;
    constexpr int64_t valueDim = 16;
    constexpr int64_t convDim = 2 * keyDim + valueDim; // 32
    constexpr int64_t numTokens = 1;
    constexpr int64_t numSeqs = 1;
    constexpr int64_t numValueHeads = 2;
    constexpr int64_t numCacheSlots = 2;
    constexpr int64_t cacheStride = convDim;
    constexpr int64_t cacheColOffset = 0;
    constexpr bool computeGate = true;

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // Host inputs.
    std::vector<float> hQkv(numTokens * convDim, 0.5f);
    std::vector<float> hConvWeight(kernelSize * convDim, 0.25f);
    std::vector<float> hConvCache(numCacheSlots * cacheHist * cacheStride, 0.0f);
    std::vector<int32_t> hCuSeqlens = {0, static_cast<int32_t>(numTokens)};
    std::vector<int32_t> hReadIndices(numSeqs, 0);
    std::vector<int32_t> hWriteIndices(numSeqs, 0);
    std::vector<uint8_t> hInitialState(numSeqs, 1);
    std::vector<float> hA(numTokens * numValueHeads, 0.1f);
    std::vector<float> hB(numTokens * numValueHeads, -0.1f);
    std::vector<float> hALog(numValueHeads, 0.2f);
    std::vector<float> hDtBias(numValueHeads, 0.3f);

    // Device inputs.
    void* dQkv = AllocAndCopy(hQkv.data(), hQkv.size() * sizeof(float));
    void* dConvWeight = AllocAndCopy(hConvWeight.data(), hConvWeight.size() * sizeof(float));
    void* dConvCache = AllocAndCopy(hConvCache.data(), hConvCache.size() * sizeof(float));
    void* dCuSeqlens = AllocAndCopy(hCuSeqlens.data(), hCuSeqlens.size() * sizeof(int32_t));
    void* dReadIndices = AllocAndCopy(hReadIndices.data(), hReadIndices.size() * sizeof(int32_t));
    void* dWriteIndices = AllocAndCopy(hWriteIndices.data(), hWriteIndices.size() * sizeof(int32_t));
    void* dInitialState = AllocAndCopy(hInitialState.data(), hInitialState.size() * sizeof(uint8_t));
    void* dA = AllocAndCopy(hA.data(), hA.size() * sizeof(float));
    void* dB = AllocAndCopy(hB.data(), hB.size() * sizeof(float));
    void* dALog = AllocAndCopy(hALog.data(), hALog.size() * sizeof(float));
    void* dDtBias = AllocAndCopy(hDtBias.data(), hDtBias.size() * sizeof(float));
    if (!dQkv || !dConvWeight || !dConvCache || !dCuSeqlens || !dReadIndices || !dWriteIndices || !dInitialState ||
        !dA || !dB || !dALog || !dDtBias) {
        std::fprintf(stderr, "Device malloc/copy failed.\n");
        return -1;
    }

    // Device outputs.
    void* dQOut = AllocAndCopy(nullptr, numTokens * keyDim * sizeof(float));
    void* dKOut = AllocAndCopy(nullptr, numTokens * keyDim * sizeof(float));
    void* dVOut = AllocAndCopy(nullptr, numTokens * valueDim * sizeof(float));
    void* dGOut = AllocAndCopy(nullptr, numTokens * numValueHeads * sizeof(float));
    void* dBetaOut = AllocAndCopy(nullptr, numTokens * numValueHeads * sizeof(float));

    // Wrap tensors.
    aclTensor* qkv = CreateNdTensor({numTokens, convDim}, ACL_FLOAT, dQkv);
    aclTensor* convWeight = CreateNdTensor({kernelSize, convDim}, ACL_FLOAT, dConvWeight);
    aclTensor* convCache = CreateNdTensor({numCacheSlots, cacheHist, cacheStride}, ACL_FLOAT, dConvCache);
    aclTensor* cuSeqlens = CreateNdTensor({numSeqs + 1}, ACL_INT32, dCuSeqlens);
    aclTensor* convReadIndices = CreateNdTensor({numSeqs}, ACL_INT32, dReadIndices);
    aclTensor* convWriteIndices = CreateNdTensor({numSeqs}, ACL_INT32, dWriteIndices);
    aclTensor* initialState = CreateNdTensor({numSeqs}, ACL_BOOL, dInitialState);
    aclTensor* a = CreateNdTensor({numTokens, numValueHeads}, ACL_FLOAT, dA);
    aclTensor* b = CreateNdTensor({numTokens, numValueHeads}, ACL_FLOAT, dB);
    aclTensor* aLog = CreateNdTensor({numValueHeads}, ACL_FLOAT, dALog);
    aclTensor* dtBias = CreateNdTensor({numValueHeads}, ACL_FLOAT, dDtBias);

    aclTensor* qOut = CreateNdTensor({numTokens, keyDim}, ACL_FLOAT, dQOut);
    aclTensor* kOut = CreateNdTensor({numTokens, keyDim}, ACL_FLOAT, dKOut);
    aclTensor* vOut = CreateNdTensor({numTokens, valueDim}, ACL_FLOAT, dVOut);
    aclTensor* gOut = CreateNdTensor({numTokens, numValueHeads}, ACL_FLOAT, dGOut);
    aclTensor* betaOut = CreateNdTensor({numTokens, numValueHeads}, ACL_FLOAT, dBetaOut);

    // Stage 1: convCache is passed as both input and in-place output alias.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    CHECK_ACLNN(aclnnFusedGdnConvQkvGateGetWorkspaceSize(
        qkv, convWeight, convCache, cuSeqlens, convReadIndices, convWriteIndices, initialState, a, b, aLog, dtBias,
        keyDim, valueDim, computeGate, cacheColOffset, qOut, kOut, vOut, gOut, betaOut, /*convCacheOutOut=*/convCache,
        &workspaceSize, &executor));

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // Stage 2: async launch on the stream.
    CHECK_ACLNN(aclnnFusedGdnConvQkvGate(workspace, workspaceSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    std::printf("aclnnFusedGdnConvQkvGate finished, workspaceSize=%llu\n",
                static_cast<unsigned long long>(workspaceSize));

    // TODO: copy outputs back and compare against golden.py (see tests/README.md).
    // TODO: release aclTensor / device memory (omitted in this skeleton).

    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
