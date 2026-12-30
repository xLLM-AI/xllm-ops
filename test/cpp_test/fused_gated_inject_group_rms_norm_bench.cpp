// Standalone C++ ACLNN verification & micro-benchmark for FusedGatedInjectGroupRmsNorm.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_fused_gated_inject_group_rms_norm.h"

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

static bool RunCase(const char* name, int64_t T, int64_t S, int64_t G,
                    bool addOffset, aclrtStream stream) {
  const int64_t W = S * G;
  const double eps = 1e-6;
  std::vector<float> hRes(T * W), hOut(T * G), hGate(T * S), hW(W);
  for (size_t i = 0; i < hRes.size(); ++i) hRes[i] = 0.1f * ((int)(i % 19) - 9);
  for (size_t i = 0; i < hOut.size(); ++i) hOut[i] = 0.1f * ((int)(i % 13) - 6);
  for (size_t i = 0; i < hGate.size(); ++i) hGate[i] = 0.2f * ((int)(i % 7) - 3);
  for (size_t i = 0; i < hW.size(); ++i) hW[i] = 0.05f * ((int)(i % 11) - 5);

  auto allocCopy = [](const void* src, size_t bytes) {
    void* p = nullptr;
    CHECK_ACL(aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    if (src != nullptr && bytes > 0) {
      CHECK_ACL(aclrtMemcpy(p, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    }
    return p;
  };

  void* dRes = allocCopy(hRes.data(), hRes.size() * sizeof(float));
  void* dOut = allocCopy(hOut.data(), hOut.size() * sizeof(float));
  void* dGate = allocCopy(hGate.data(), hGate.size() * sizeof(float));
  void* dW = allocCopy(hW.data(), hW.size() * sizeof(float));
  void* dNorm = allocCopy(nullptr, T * W * sizeof(float));
  void* dRout = allocCopy(nullptr, T * W * sizeof(float));

  aclTensor* tRes = MakeTensor(dRes, {T, W}, ACL_FLOAT);
  aclTensor* tOut = MakeTensor(dOut, {T, G}, ACL_FLOAT);
  aclTensor* tGate = MakeTensor(dGate, {T, S}, ACL_FLOAT);
  aclTensor* tW = MakeTensor(dW, {W}, ACL_FLOAT);
  aclTensor* tNorm = MakeTensor(dNorm, {T, W}, ACL_FLOAT);
  aclTensor* tRout = MakeTensor(dRout, {T, W}, ACL_FLOAT);

  uint64_t wsSize = 0;
  aclOpExecutor* exec = nullptr;
  CHECK_ACL(aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize(
      tRes, tOut, tGate, tW, eps, addOffset, tNorm, tRout, &wsSize, &exec));
  CHECK_ACL(aclnnFusedGatedInjectGroupRmsNorm(nullptr, wsSize, exec, stream));
  CHECK_ACL(aclrtSynchronizeStream(stream));

  std::vector<float> oNorm(T * W), oRout(T * W);
  CHECK_ACL(aclrtMemcpy(oNorm.data(), oNorm.size() * sizeof(float), dNorm, oNorm.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));
  CHECK_ACL(aclrtMemcpy(oRout.data(), oRout.size() * sizeof(float), dRout, oRout.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));

  double maxNormErr = 0.0, maxResErr = 0.0;
  for (int64_t t = 0; t < T; ++t) {
    for (int64_t s = 0; s < S; ++s) {
      double g = hGate[t * S + s];
      double sumSq = 0.0;
      for (int64_t d = 0; d < G; ++d) {
        double r = hRes[t * W + s * G + d] + g * hOut[t * G + d];
        maxResErr = std::max(maxResErr, std::abs(oRout[t * W + s * G + d] - r));
        sumSq += r * r;
      }
      double invRms = 1.0 / std::sqrt(sumSq / static_cast<double>(G) + eps);
      for (int64_t d = 0; d < G; ++d) {
        double r = hRes[t * W + s * G + d] + g * hOut[t * G + d];
        double wv = addOffset ? (1.0 + hW[s * G + d]) : hW[s * G + d];
        double ref = r * invRms * wv;
        maxNormErr = std::max(maxNormErr, std::abs(oNorm[t * W + s * G + d] - ref));
      }
    }
  }

  aclrtEvent ev0 = nullptr, ev1 = nullptr;
  CHECK_ACL(aclrtCreateEvent(&ev0));
  CHECK_ACL(aclrtCreateEvent(&ev1));
  for (int i = 0; i < 10; ++i) {
    aclOpExecutor* e = nullptr; uint64_t ws = 0;
    CHECK_ACL(aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize(
        tRes, tOut, tGate, tW, eps, addOffset, tNorm, tRout, &ws, &e));
    CHECK_ACL(aclnnFusedGatedInjectGroupRmsNorm(nullptr, ws, e, stream));
  }
  CHECK_ACL(aclrtSynchronizeStream(stream));
  CHECK_ACL(aclrtRecordEvent(ev0, stream));
  for (int i = 0; i < 50; ++i) {
    aclOpExecutor* e = nullptr; uint64_t ws = 0;
    CHECK_ACL(aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize(
        tRes, tOut, tGate, tW, eps, addOffset, tNorm, tRout, &ws, &e));
    CHECK_ACL(aclnnFusedGatedInjectGroupRmsNorm(nullptr, ws, e, stream));
  }
  CHECK_ACL(aclrtRecordEvent(ev1, stream));
  CHECK_ACL(aclrtSynchronizeEvent(ev1));
  float ms = 0.0f;
  CHECK_ACL(aclrtEventElapsedTime(&ms, ev0, ev1));
  double us = (ms * 1000.0) / 50.0;
  bool ok = (wsSize == 0) && (maxNormErr < 1e-4) && (maxResErr < 1e-5);
  std::printf("[CPP-ACLNN] %-24s | norm_err=%.2e res_err=%.2e | ws=%llu B | avg=%.2f us | %s\n",
              name, maxNormErr, maxResErr, (unsigned long long)wsSize, us, ok ? "PASS" : "FAIL");

  aclrtDestroyEvent(ev0); aclrtDestroyEvent(ev1);
  aclDestroyTensor(tRes); aclDestroyTensor(tOut); aclDestroyTensor(tGate);
  aclDestroyTensor(tW); aclDestroyTensor(tNorm); aclDestroyTensor(tRout);
  aclrtFree(dRes); aclrtFree(dOut); aclrtFree(dGate);
  aclrtFree(dW); aclrtFree(dNorm); aclrtFree(dRout);
  return ok;
}

int main() {
  CHECK_ACL(aclInit(nullptr));
  CHECK_ACL(aclrtSetDevice(0));
  aclrtStream stream = nullptr;
  CHECK_ACL(aclrtCreateStream(&stream));

  bool ok = true;
  ok &= RunCase("decode_t1_h4_g2560", 1, 4, 2560, true, stream);
  ok &= RunCase("unaligned_t17_h4_g195", 17, 4, 195, false, stream);
  ok &= RunCase("prefill_t256_h4_g2560", 256, 4, 2560, true, stream);
  ok &= RunCase("prefill_t1024_h4_g2560", 1024, 4, 2560, true, stream);
  ok &= RunCase("wide_t32_h4_g8192", 32, 4, 8192, true, stream);

  CHECK_ACL(aclrtDestroyStream(stream));
  CHECK_ACL(aclrtResetDevice(0));
  CHECK_ACL(aclFinalize());
  return ok ? 0 : 1;
}
