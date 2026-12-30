// Standalone C++ ACLNN verification & micro-benchmark for FusedGdnConvQkvGate.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_fused_gdn_conv_qkv_gate.h"

#define CHECK_ACL(call)                                                     \
  do {                                                                      \
    auto _st = (call);                                                      \
    if (_st != 0) {                                                         \
      std::fprintf(stderr, "ACL error %d at %s:%d\n", (int)_st, __FILE__,   \
                   __LINE__);                                               \
      std::exit(1);                                                         \
    }                                                                       \
  } while (0)

static aclTensor* MakeTensor(void* devPtr, const std::vector<int64_t>& shape,
                             aclDataType dt) {
  std::vector<int64_t> strides(shape.size(), 1);
  for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
    strides[i] = strides[i + 1] * shape[i + 1];
  }
  return aclCreateTensor(shape.data(), shape.size(), dt, strides.data(), 0,
                         ACL_FORMAT_ND, shape.data(), shape.size(), devPtr);
}

static bool RunCase(const char* name, int64_t batch, int64_t seqLen,
                    int64_t keyDim, int64_t valueDim, int64_t numVHeads,
                    int64_t K, aclrtStream stream) {
  const int64_t T = batch * seqLen;
  const int64_t D = 2 * keyDim + valueDim;
  const int64_t hist = K - 1;
  const int64_t slots = std::max<int64_t>(32, 2 * batch);

  std::vector<float> hQkv(T * D), hW(K * D), hCache(slots * hist * D);
  std::vector<float> hA(T * numVHeads), hB(T * numVHeads), hALog(numVHeads),
      hDtBias(numVHeads);
  std::vector<int32_t> hCu(batch + 1), hR(batch), hWidx(batch);
  std::vector<uint8_t> hInit(batch, 1);

  for (size_t i = 0; i < hQkv.size(); ++i) hQkv[i] = 0.01f * ((int)(i % 17) - 8);
  for (size_t i = 0; i < hW.size(); ++i) hW[i] = 0.05f * ((int)(i % 11) - 5);
  for (size_t i = 0; i < hCache.size(); ++i) hCache[i] = 0.02f * ((int)(i % 13) - 6);
  for (size_t i = 0; i < hA.size(); ++i) hA[i] = 0.1f * ((int)(i % 9) - 4);
  for (size_t i = 0; i < hB.size(); ++i) hB[i] = 0.1f * ((int)(i % 7) - 3);
  for (int64_t i = 0; i < numVHeads; ++i) {
    hALog[i] = -0.5f + 0.02f * i;
    hDtBias[i] = 0.1f;
  }
  for (int64_t s = 0; s <= batch; ++s) hCu[s] = static_cast<int32_t>(s * seqLen);
  for (int64_t s = 0; s < batch; ++s) {
    hR[s] = static_cast<int32_t>(s);
    hWidx[s] = static_cast<int32_t>(batch + s);
  }

  auto allocCopy = [](const void* src, size_t bytes) {
    void* p = nullptr;
    CHECK_ACL(aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    if (src != nullptr && bytes > 0) {
      CHECK_ACL(aclrtMemcpy(p, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    }
    return p;
  };

  void* dQkv = allocCopy(hQkv.data(), hQkv.size() * sizeof(float));
  void* dW = allocCopy(hW.data(), hW.size() * sizeof(float));
  void* dCache = allocCopy(hCache.data(), hCache.size() * sizeof(float));
  void* dCu = allocCopy(hCu.data(), hCu.size() * sizeof(int32_t));
  void* dR = allocCopy(hR.data(), hR.size() * sizeof(int32_t));
  void* dWi = allocCopy(hWidx.data(), hWidx.size() * sizeof(int32_t));
  void* dInit = allocCopy(hInit.data(), hInit.size() * sizeof(uint8_t));
  void* dA = allocCopy(hA.data(), hA.size() * sizeof(float));
  void* dB = allocCopy(hB.data(), hB.size() * sizeof(float));
  void* dALog = allocCopy(hALog.data(), hALog.size() * sizeof(float));
  void* dDt = allocCopy(hDtBias.data(), hDtBias.size() * sizeof(float));
  void* dQ = allocCopy(nullptr, T * keyDim * sizeof(float));
  void* dK = allocCopy(nullptr, T * keyDim * sizeof(float));
  void* dV = allocCopy(nullptr, T * valueDim * sizeof(float));
  void* dG = allocCopy(nullptr, T * numVHeads * sizeof(float));
  void* dBeta = allocCopy(nullptr, T * numVHeads * sizeof(float));

  aclTensor* tQkv = MakeTensor(dQkv, {T, D}, ACL_FLOAT);
  aclTensor* tW = MakeTensor(dW, {K, D}, ACL_FLOAT);
  aclTensor* tCache = MakeTensor(dCache, {slots, hist, D}, ACL_FLOAT);
  aclTensor* tCu = MakeTensor(dCu, {batch + 1}, ACL_INT32);
  aclTensor* tR = MakeTensor(dR, {batch}, ACL_INT32);
  aclTensor* tWi = MakeTensor(dWi, {batch}, ACL_INT32);
  aclTensor* tInit = MakeTensor(dInit, {batch}, ACL_BOOL);
  aclTensor* tA = MakeTensor(dA, {T, numVHeads}, ACL_FLOAT);
  aclTensor* tB = MakeTensor(dB, {T, numVHeads}, ACL_FLOAT);
  aclTensor* tALog = MakeTensor(dALog, {numVHeads}, ACL_FLOAT);
  aclTensor* tDt = MakeTensor(dDt, {numVHeads}, ACL_FLOAT);
  aclTensor* tQ = MakeTensor(dQ, {T, keyDim}, ACL_FLOAT);
  aclTensor* tK = MakeTensor(dK, {T, keyDim}, ACL_FLOAT);
  aclTensor* tV = MakeTensor(dV, {T, valueDim}, ACL_FLOAT);
  aclTensor* tG = MakeTensor(dG, {T, numVHeads}, ACL_FLOAT);
  aclTensor* tBeta = MakeTensor(dBeta, {T, numVHeads}, ACL_FLOAT);

  uint64_t wsSize = 0;
  aclOpExecutor* exec = nullptr;
  CHECK_ACL(aclnnFusedGdnConvQkvGateGetWorkspaceSize(
      tQkv, tW, tCache, tCu, tR, tWi, tInit, tA, tB, tALog, tDt, keyDim,
      valueDim, true, 0, tQ, tK, tV, tG, tBeta, tCache, &wsSize, &exec));
  void* dWs = wsSize > 0 ? allocCopy(nullptr, wsSize) : nullptr;
  CHECK_ACL(aclnnFusedGdnConvQkvGate(dWs, wsSize, exec, stream));
  CHECK_ACL(aclrtSynchronizeStream(stream));

  // Verify FP32 outputs + conv_cache_out against exact CPU reference
  std::vector<float> oQ(T * keyDim), oK(T * keyDim), oV(T * valueDim),
      oG(T * numVHeads), oBeta(T * numVHeads), oCache(slots * hist * D);
  CHECK_ACL(aclrtMemcpy(oQ.data(), oQ.size() * sizeof(float), dQ, oQ.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));
  CHECK_ACL(aclrtMemcpy(oK.data(), oK.size() * sizeof(float), dK, oK.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));
  CHECK_ACL(aclrtMemcpy(oV.data(), oV.size() * sizeof(float), dV, oV.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));
  CHECK_ACL(aclrtMemcpy(oG.data(), oG.size() * sizeof(float), dG, oG.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));
  CHECK_ACL(aclrtMemcpy(oBeta.data(), oBeta.size() * sizeof(float), dBeta, oBeta.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));
  CHECK_ACL(aclrtMemcpy(oCache.data(), oCache.size() * sizeof(float), dCache, oCache.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));

  std::vector<float> refCache = hCache;
  double maxErr = 0.0;
  for (int64_t s = 0; s < batch; ++s) {
    for (int64_t t = 0; t < seqLen; ++t) {
      int64_t gt = s * seqLen + t;
      for (int64_t d = 0; d < D; ++d) {
        double acc = 0.0;
        for (int64_t k = 0; k < K; ++k) {
          int64_t l = t + k;
          double x = (l < hist) ? hCache[(hR[s] * hist + l) * D + d]
                                : hQkv[(s * seqLen + (l - hist)) * D + d];
          acc += x * hW[k * D + d];
        }
        double ref = acc / (1.0 + std::exp(-acc));
        double act = (d < keyDim) ? oQ[gt * keyDim + d]
                   : (d < 2 * keyDim) ? oK[gt * keyDim + (d - keyDim)]
                   : oV[gt * valueDim + (d - 2 * keyDim)];
        maxErr = std::max(maxErr, std::abs(act - ref));
      }
      for (int64_t h = 0; h < numVHeads; ++h) {
        double x = hA[gt * numVHeads + h] + hDtBias[h];
        double sp = x > 0 ? (x + std::log1p(std::exp(-x))) : std::log1p(std::exp(x));
        double refG = -std::exp(hALog[h]) * sp;
        double refB = 1.0 / (1.0 + std::exp(-hB[gt * numVHeads + h]));
        maxErr = std::max(maxErr, std::abs(oG[gt * numVHeads + h] - refG));
        maxErr = std::max(maxErr, std::abs(oBeta[gt * numVHeads + h] - refB));
      }
    }
    for (int64_t h = 0; h < hist; ++h) {
      int64_t l = seqLen + h;
      for (int64_t d = 0; d < D; ++d) {
        float val = (l < hist) ? hCache[(hR[s] * hist + l) * D + d]
                               : hQkv[(s * seqLen + (l - hist)) * D + d];
        refCache[(hWidx[s] * hist + h) * D + d] = val;
      }
    }
  }
  double cacheErr = 0.0;
  for (size_t i = 0; i < oCache.size(); ++i) {
    cacheErr = std::max(cacheErr, static_cast<double>(std::abs(oCache[i] - refCache[i])));
  }

  // Time 50 runs using aclrtEvent
  aclrtEvent ev0 = nullptr, ev1 = nullptr;
  CHECK_ACL(aclrtCreateEvent(&ev0));
  CHECK_ACL(aclrtCreateEvent(&ev1));
  for (int i = 0; i < 10; ++i) {
    aclOpExecutor* e = nullptr;
    uint64_t ws = 0;
    CHECK_ACL(aclnnFusedGdnConvQkvGateGetWorkspaceSize(
        tQkv, tW, tCache, tCu, tR, tWi, tInit, tA, tB, tALog, tDt, keyDim,
        valueDim, true, 0, tQ, tK, tV, tG, tBeta, tCache, &ws, &e));
    CHECK_ACL(aclnnFusedGdnConvQkvGate(dWs, ws, e, stream));
  }
  CHECK_ACL(aclrtSynchronizeStream(stream));
  CHECK_ACL(aclrtRecordEvent(ev0, stream));
  for (int i = 0; i < 50; ++i) {
    aclOpExecutor* e = nullptr;
    uint64_t ws = 0;
    CHECK_ACL(aclnnFusedGdnConvQkvGateGetWorkspaceSize(
        tQkv, tW, tCache, tCu, tR, tWi, tInit, tA, tB, tALog, tDt, keyDim,
        valueDim, true, 0, tQ, tK, tV, tG, tBeta, tCache, &ws, &e));
    CHECK_ACL(aclnnFusedGdnConvQkvGate(dWs, ws, e, stream));
  }
  CHECK_ACL(aclrtRecordEvent(ev1, stream));
  CHECK_ACL(aclrtSynchronizeEvent(ev1));
  float ms = 0.0f;
  CHECK_ACL(aclrtEventElapsedTime(&ms, ev0, ev1));
  double us = (ms * 1000.0) / 50.0;
  bool ok = (maxErr < 1e-4) && (cacheErr == 0.0) && (wsSize == 0);
  std::printf("[CPP-ACLNN] %-22s | FP32 max_err=%.2e cache_err=%.1e | ws=%llu B | avg=%.2f us | %s\n",
              name, maxErr, cacheErr, (unsigned long long)wsSize, us, ok ? "PASS" : "FAIL");

  aclrtDestroyEvent(ev0); aclrtDestroyEvent(ev1);
  if (dWs) aclrtFree(dWs);
  aclDestroyTensor(tQkv); aclDestroyTensor(tW); aclDestroyTensor(tCache);
  aclDestroyTensor(tCu); aclDestroyTensor(tR); aclDestroyTensor(tWi);
  aclDestroyTensor(tInit); aclDestroyTensor(tA); aclDestroyTensor(tB);
  aclDestroyTensor(tALog); aclDestroyTensor(tDt);
  aclDestroyTensor(tQ); aclDestroyTensor(tK); aclDestroyTensor(tV);
  aclDestroyTensor(tG); aclDestroyTensor(tBeta);
  aclrtFree(dQkv); aclrtFree(dW); aclrtFree(dCache); aclrtFree(dCu);
  aclrtFree(dR); aclrtFree(dWi); aclrtFree(dInit); aclrtFree(dA);
  aclrtFree(dB); aclrtFree(dALog); aclrtFree(dDt);
  aclrtFree(dQ); aclrtFree(dK); aclrtFree(dV); aclrtFree(dG); aclrtFree(dBeta);
  return ok;
}

int main() {
  CHECK_ACL(aclInit(nullptr));
  CHECK_ACL(aclrtSetDevice(0));
  aclrtStream stream = nullptr;
  CHECK_ACL(aclrtCreateStream(&stream));

  bool ok = true;
  ok &= RunCase("dec_b1_d4096", 1, 1, 1024, 2048, 16, 4, stream);
  ok &= RunCase("dec_b16_d4096", 16, 1, 1024, 2048, 16, 4, stream);
  ok &= RunCase("mtp_b4_w4_d4096", 4, 4, 1024, 2048, 16, 4, stream);
  ok &= RunCase("prefill_b1_t256", 1, 256, 1024, 2048, 16, 4, stream);
  ok &= RunCase("prefill_b1_t1024", 1, 1024, 1024, 2048, 16, 4, stream);

  CHECK_ACL(aclrtDestroyStream(stream));
  CHECK_ACL(aclrtResetDevice(0));
  CHECK_ACL(aclFinalize());
  return ok ? 0 : 1;
}
