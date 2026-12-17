/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <acl/acl.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "aclnnop/aclnn_fused_gated_inject_group_rms_norm.h"

namespace {
struct DeviceTensor {
    void* ptr = nullptr;
    aclTensor* tensor = nullptr;
    size_t bytes = 0;

    void Init(const std::vector<int64_t>& shape, const std::vector<float>* initHost)
    {
        int64_t n = 1;
        for (int64_t d : shape) {
            n *= d;
        }
        bytes = static_cast<size_t>(n) * sizeof(float);
        aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
        if (initHost != nullptr) {
            aclrtMemcpy(ptr, bytes, initHost->data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        }
        std::vector<int64_t> strides(shape.size(), 1);
        for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        tensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0,
            ACL_FORMAT_ND, shape.data(), shape.size(), ptr);
    }

    void Release()
    {
        if (tensor != nullptr) {
            aclDestroyTensor(tensor);
        }
        if (ptr != nullptr) {
            aclrtFree(ptr);
        }
    }
};
} // namespace

int main()
{
    constexpr int64_t T = 16;
    constexpr int64_t H = 4;
    constexpr int64_t G = 256;
    constexpr int64_t W = H * G;

    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) {
        printf("Failed to initialize AscendCL device 0\n");
        return 1;
    }
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    std::vector<float> hRes(T * W, 0.5f), hOut(T * G, 0.25f), hGate(T * H, 1.0f), hW(W, 0.0f);
    std::vector<float> hNormed(T * W, 0.0f), hResOut(T * W, 0.0f);
    DeviceTensor dRes, dOut, dGate, dW, dNormed, dResOut;
    dRes.Init({T, W}, &hRes);
    dOut.Init({T, G}, &hOut);
    dGate.Init({T, H}, &hGate);
    dW.Init({W}, &hW);
    dNormed.Init({T, W}, nullptr);
    dResOut.Init({T, W}, nullptr);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus st1 = aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize(
        dRes.tensor, dOut.tensor, dGate.tensor, dW.tensor, 1e-6, true,
        dNormed.tensor, dResOut.tensor, &workspaceSize, &executor);
    aclnnStatus st2 = (st1 == ACL_SUCCESS)
        ? aclnnFusedGatedInjectGroupRmsNorm(nullptr, workspaceSize, executor, stream)
        : st1;
    aclrtSynchronizeStream(stream);
    aclrtMemcpy(hNormed.data(), dNormed.bytes, dNormed.ptr, dNormed.bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(hResOut.data(), dResOut.bytes, dResOut.ptr, dResOut.bytes, ACL_MEMCPY_DEVICE_TO_HOST);

    printf("status=(%d, %d) workspaceSize=%llu residual_out[0]=%.6f normed[0]=%.6f\n",
        static_cast<int>(st1), static_cast<int>(st2),
        static_cast<unsigned long long>(workspaceSize), hResOut[0], hNormed[0]);

    dRes.Release(); dOut.Release(); dGate.Release(); dW.Release(); dNormed.Release(); dResOut.Release();
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return (st1 == ACL_SUCCESS && st2 == ACL_SUCCESS && workspaceSize == 0) ? 0 : 1;
}
