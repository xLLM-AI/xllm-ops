// Standalone ACLNN runner for FusedGdnConvQkvGate (accuracy / perf / memory self-test).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn_fused_gdn_conv_qkv_gate.h"

#define CHECK_RET(cond, msg)                                        \
    do {                                                            \
        if (!(cond)) {                                              \
            std::fprintf(stderr, "ERROR: %s\n", msg);               \
            return 1;                                               \
        }                                                           \
    } while (0)

struct TensorDesc {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::string path;
    void* devAddr = nullptr;
    aclTensor* tensor = nullptr;
};

static aclDataType ParseDtype(const std::string& s)
{
    if (s == "bfloat16") return ACL_BF16;
    if (s == "float16") return ACL_FLOAT16;
    if (s == "float32") return ACL_FLOAT;
    if (s == "int32") return ACL_INT32;
    if (s == "bool") return ACL_BOOL;
    std::fprintf(stderr, "unknown dtype %s\n", s.c_str());
    std::exit(2);
}

static size_t ElemSize(const std::string& s)
{
    if (s == "bfloat16" || s == "float16") return 2;
    if (s == "float32" || s == "int32") return 4;
    if (s == "bool") return 1;
    return 1;
}

static size_t NumElems(const std::vector<int64_t>& shape)
{
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    return n;
}

int main(int argc, char** argv)
{
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <desc.txt> <out_dir> [iters] [warmup]\n", argv[0]);
        return 1;
    }
    const std::string descPath = argv[1];
    const std::string outDir = argv[2];
    const int iters = argc > 3 ? std::atoi(argv[3]) : 1;
    const int warmup = argc > 4 ? std::atoi(argv[4]) : 0;

    int64_t keyDim = 0, valueDim = 0, cacheColOffset = 0;
    bool computeGate = true;
    std::vector<TensorDesc> inputs;
    std::vector<TensorDesc> outputs;
    std::map<std::string, std::string> aliases;

    std::ifstream fin(descPath);
    CHECK_RET(fin.is_open(), "cannot open desc file");
    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string tag;
        iss >> tag;
        if (tag == "ATTR") {
            iss >> keyDim >> valueDim >> computeGate >> cacheColOffset;
        } else if (tag == "IN" || tag == "OUT") {
            TensorDesc d;
            int ndim = 0;
            iss >> d.name >> d.dtype >> ndim;
            d.shape.resize(ndim);
            for (int i = 0; i < ndim; ++i) iss >> d.shape[i];
            iss >> d.path;
            if (tag == "IN") inputs.push_back(d);
            else outputs.push_back(d);
        } else if (tag == "ALIAS") {
            std::string a, b;
            iss >> a >> b;
            aliases[a] = b;
        }
    }

    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, "aclInit failed");
    CHECK_RET(aclrtSetDevice(0) == ACL_SUCCESS, "aclrtSetDevice failed");
    aclrtStream stream = nullptr;
    CHECK_RET(aclrtCreateStream(&stream) == ACL_SUCCESS, "aclrtCreateStream failed");

    for (auto& d : inputs) {
        const size_t bytes = NumElems(d.shape) * ElemSize(d.dtype);
        std::vector<char> host(bytes);
        std::ifstream f(d.path, std::ios::binary);
        CHECK_RET(f.is_open(), ("cannot open input " + d.path).c_str());
        f.read(host.data(), static_cast<std::streamsize>(bytes));
        CHECK_RET(static_cast<size_t>(f.gcount()) == bytes, "short read input");
        CHECK_RET(aclrtMalloc(&d.devAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc input");
        CHECK_RET(aclrtMemcpy(d.devAddr, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
                  "memcpy input");
        d.tensor = aclCreateTensor(d.shape.data(), d.shape.size(), ParseDtype(d.dtype), nullptr, 0,
                                   ACL_FORMAT_ND, d.shape.data(), d.shape.size(), d.devAddr);
        CHECK_RET(d.tensor != nullptr, "aclCreateTensor input failed");
    }

    std::map<std::string, TensorDesc*> inMap;
    for (auto& d : inputs) inMap[d.name] = &d;

    std::vector<void*> outAddrs;
    std::vector<aclTensor*> outTensors;
    for (auto& d : outputs) {
        auto it = aliases.find(d.name);
        if (it != aliases.end() && inMap.count(it->second)) {
            TensorDesc* src = inMap[it->second];
            d.devAddr = src->devAddr;
            d.tensor = src->tensor;
            outAddrs.push_back(d.devAddr);
            outTensors.push_back(d.tensor);
            continue;
        }
        const size_t bytes = NumElems(d.shape) * ElemSize(d.dtype);
        CHECK_RET(aclrtMalloc(&d.devAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc output");
        {
            std::vector<char> sentinel(bytes, static_cast<char>(0x5A));
            aclrtMemcpy(d.devAddr, bytes, sentinel.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        }
        d.tensor = aclCreateTensor(d.shape.data(), d.shape.size(), ParseDtype(d.dtype), nullptr, 0,
                                   ACL_FORMAT_ND, d.shape.data(), d.shape.size(), d.devAddr);
        CHECK_RET(d.tensor != nullptr, "aclCreateTensor output failed");
        outAddrs.push_back(d.devAddr);
        outTensors.push_back(d.tensor);
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = aclnnFusedGdnConvQkvGateGetWorkspaceSize(
        inputs[0].tensor, inputs[1].tensor, inputs[2].tensor, inputs[3].tensor, inputs[4].tensor,
        inputs[5].tensor, inputs[6].tensor, inputs[7].tensor, inputs[8].tensor, inputs[9].tensor,
        inputs[10].tensor, keyDim, valueDim, computeGate, cacheColOffset,
        outTensors[0], outTensors[1], outTensors[2], outTensors[3], outTensors[4], outTensors[5],
        &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "GetWorkspaceSize failed ret=%d\n", static_cast<int>(ret));
        return 1;
    }
    std::printf("workspace_size=%llu\n", static_cast<unsigned long long>(workspaceSize));
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
                  "malloc workspace");
    }

    for (int i = 0; i < warmup; ++i) {
        ret = aclnnFusedGdnConvQkvGate(workspaceAddr, workspaceSize, executor, stream);
        CHECK_RET(ret == ACL_SUCCESS, "warmup execution failed");
    }
    CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, "sync warmup failed");

    for (int i = 0; i < iters; ++i) {
        ret = aclnnFusedGdnConvQkvGate(workspaceAddr, workspaceSize, executor, stream);
        CHECK_RET(ret == ACL_SUCCESS, "execution failed");
    }
    CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, "sync failed");

    if (iters > 0) {
        for (auto& d : outputs) {
            const size_t bytes = NumElems(d.shape) * ElemSize(d.dtype);
            std::vector<char> host(bytes);
            CHECK_RET(aclrtMemcpy(host.data(), bytes, d.devAddr, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
                      "memcpy output");
            std::ofstream f(outDir + "/" + d.name + ".bin", std::ios::binary);
            f.write(host.data(), static_cast<std::streamsize>(bytes));
        }
    }

    aclrtDestroyStream(stream);
    aclFinalize();
    return 0;
}
