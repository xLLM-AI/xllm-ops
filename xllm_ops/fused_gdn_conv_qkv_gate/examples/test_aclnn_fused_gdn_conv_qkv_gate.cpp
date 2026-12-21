// Minimal ACLNN invocation example for FusedGdnConvQkvGate.
// Build (after the custom op package is installed):
//   g++ -std=c++17 -O2 -I$ASCEND_HOME_PATH/include \
//       -I$ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/op_api/include/aclnnop \
//       test_aclnn_fused_gdn_conv_qkv_gate.cpp -o test_aclnn_fused_gdn_conv_qkv_gate \
//       -L$ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/op_api/lib \
//       -L$ASCEND_HOME_PATH/lib64 -lascendcl -lnnopbase -lcust_opapi
// Run: source $ASCEND_HOME_PATH/set_env.sh;
//      source $ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/bin/set_env.bash;
//      ASCEND_RT_VISIBLE_DEVICES=0 ./test_aclnn_fused_gdn_conv_qkv_gate
//
// The example uses FLOAT32 for brevity: one sequence of 3 tokens, K=4, key=4,
// value=4, conv_dim=12, cache_hist=3, stride=16, offset=2, num_value_heads=2.
// convCache and convCacheOut are two aclTensor handles over the SAME device buffer.

#include <acl/acl.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "aclnn_fused_gdn_conv_qkv_gate.h"

namespace {

constexpr int64_t T = 3;
constexpr int64_t B = 1;
constexpr int64_t KEY = 4;
constexpr int64_t VAL = 4;
constexpr int64_t C = 2 * KEY + VAL;
constexpr int64_t K = 4;
constexpr int64_t HIST = 3;
constexpr int64_t STRIDE = 16;
constexpr int64_t SLOTS = 4;
constexpr int64_t OFF = 2;
constexpr int64_t HV = 2;
constexpr int64_t TILE_COLS = 256;

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
};

DevBuf AllocAndCopy(const std::vector<float>& host)
{
    DevBuf b;
    b.bytes = host.size() * sizeof(float);
    aclrtMalloc(&b.ptr, b.bytes > 0 ? b.bytes : 32, ACL_MEM_MALLOC_HUGE_FIRST);
    if (b.bytes > 0) {
        aclrtMemcpy(b.ptr, b.bytes, host.data(), b.bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    }
    return b;
}

aclTensor* MakeTensor(void* ptr, const std::vector<int64_t>& shape, aclDataType dt = ACL_FLOAT)
{
    return aclCreateTensor(shape.data(), shape.size(), dt, nullptr, 0, ACL_FORMAT_ND,
                           shape.data(), shape.size(), ptr);
}

}  // namespace

int main()
{
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    std::vector<float> qkv(T * C, 0.5f);
    std::vector<float> weight(K * C, 0.25f);
    std::vector<float> cache(SLOTS * HIST * STRIDE, 0.1f);
    std::vector<float> a(T * HV, 0.2f), b(T * HV, -0.3f);
    std::vector<float> aLog(HV, 0.1f), dtBias(HV, 0.05f);
    std::vector<int32_t> cu = {0, static_cast<int32_t>(T)};
    std::vector<int32_t> readIdx = {1};
    std::vector<int32_t> writeIdx = {1};  // same slot -> in-place update
    std::vector<uint8_t> initState = {1};

    DevBuf dQkv = AllocAndCopy(qkv), dW = AllocAndCopy(weight);
    DevBuf dCache = AllocAndCopy(cache);
    // INT32 / BOOL auxiliaries.
    DevBuf dCu32, dRead, dWrite, dInit;
    auto allocInt = [](DevBuf& b, const void* src, size_t bytes) {
        b.bytes = bytes;
        aclrtMalloc(&b.ptr, bytes > 0 ? bytes : 32, ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMemcpy(b.ptr, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    };
    allocInt(dCu32, cu.data(), cu.size() * sizeof(int32_t));
    allocInt(dRead, readIdx.data(), readIdx.size() * sizeof(int32_t));
    allocInt(dWrite, writeIdx.data(), writeIdx.size() * sizeof(int32_t));
    allocInt(dInit, initState.data(), initState.size());
    DevBuf dA = AllocAndCopy(a), dB = AllocAndCopy(b);
    DevBuf dALog = AllocAndCopy(aLog), dDt = AllocAndCopy(dtBias);

    DevBuf dQ = AllocAndCopy(std::vector<float>(T * KEY, 0.0f));
    DevBuf dK = AllocAndCopy(std::vector<float>(T * KEY, 0.0f));
    DevBuf dV = AllocAndCopy(std::vector<float>(T * VAL, 0.0f));
    DevBuf dG = AllocAndCopy(std::vector<float>(T * HV, 0.0f));
    DevBuf dBeta = AllocAndCopy(std::vector<float>(T * HV, 0.0f));

    aclTensor* tQkv = MakeTensor(dQkv.ptr, {T, C});
    aclTensor* tW = MakeTensor(dW.ptr, {K, C});
    aclTensor* tCache = MakeTensor(dCache.ptr, {SLOTS, HIST, STRIDE});
    aclTensor* tCacheOut = MakeTensor(dCache.ptr, {SLOTS, HIST, STRIDE});  // alias
    aclTensor* tCu = MakeTensor(dCu32.ptr, {B + 1}, ACL_INT32);
    aclTensor* tRead = MakeTensor(dRead.ptr, {B}, ACL_INT32);
    aclTensor* tWrite = MakeTensor(dWrite.ptr, {B}, ACL_INT32);
    aclTensor* tInit = MakeTensor(dInit.ptr, {B}, ACL_BOOL);
    aclTensor* tA = MakeTensor(dA.ptr, {T, HV});
    aclTensor* tB = MakeTensor(dB.ptr, {T, HV});
    aclTensor* tALog = MakeTensor(dALog.ptr, {HV});
    aclTensor* tDt = MakeTensor(dDt.ptr, {HV});
    aclTensor* tQ = MakeTensor(dQ.ptr, {T, KEY});
    aclTensor* tK = MakeTensor(dK.ptr, {T, KEY});
    aclTensor* tV = MakeTensor(dV.ptr, {T, VAL});
    aclTensor* tG = MakeTensor(dG.ptr, {T, HV});
    aclTensor* tBeta = MakeTensor(dBeta.ptr, {T, HV});

    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus st = aclnnFusedGdnConvQkvGateGetWorkspaceSize(
        tQkv, tW, tCache, tCu, tRead, tWrite, tInit, tA, tB, tALog, tDt,
        KEY, VAL, true, OFF,
        tQ, tK, tV, tG, tBeta, tCacheOut, &wsSize, &executor);
    std::cout << "GetWorkspaceSize ret=" << st << " workspace=" << wsSize << " bytes" << std::endl;
    if (st != ACL_SUCCESS) {
        return 1;
    }
    void* wsPtr = nullptr;
    if (wsSize > 0) {
        aclrtMalloc(&wsPtr, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    st = aclnnFusedGdnConvQkvGate(wsPtr, wsSize, executor, stream);
    std::cout << "aclnn run ret=" << st << std::endl;
    if (st != ACL_SUCCESS) {
        return 1;
    }
    aclrtSynchronizeStream(stream);

    std::vector<float> cacheOut(SLOTS * HIST * STRIDE);
    std::vector<float> qOut(T * KEY);
    aclrtMemcpy(cacheOut.data(), cacheOut.size() * sizeof(float), dCache.ptr,
                cacheOut.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(qOut.data(), qOut.size() * sizeof(float), dQ.ptr, qOut.size() * sizeof(float),
                ACL_MEMCPY_DEVICE_TO_HOST);
    std::cout << "qOut[0]=" << qOut[0] << " cache slot1 rows:";
    for (int r = 0; r < HIST; ++r) {
        std::cout << " [" << r << "," << OFF << "]=" << cacheOut[(1 * HIST + r) * STRIDE + OFF];
    }
    std::cout << " untouched slot0[0,0]=" << cacheOut[0] << std::endl;

    for (aclTensor* t : {tQkv, tW, tCache, tCacheOut, tCu, tRead, tWrite, tInit, tA, tB,
                         tALog, tDt, tQ, tK, tV, tG, tBeta}) {
        aclDestroyTensor(t);
    }
    for (DevBuf* d : {&dQkv, &dW, &dCache, &dCu32, &dRead, &dWrite, &dInit, &dA, &dB,
                      &dALog, &dDt, &dQ, &dK, &dV, &dG, &dBeta}) {
        if (d->ptr != nullptr) aclrtFree(d->ptr);
    }
    if (wsPtr != nullptr) aclrtFree(wsPtr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
