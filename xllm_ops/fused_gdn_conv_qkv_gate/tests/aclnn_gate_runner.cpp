// Minimal ACLNN runner for FusedGdnConvQkvGate self-validation.
// Reads a flat manifest produced by test_fused_gdn_conv_qkv_gate.py, runs the
// installed ACLNN API (convCache / convCacheOut share one device buffer to
// exercise in-place alias semantics), and dumps every output tensor to file.
//
// Manifest lines:
//   INPUT  <name> <dtype> <ndims> <d0 ... dNd-1> <path|->
//   OUTPUT <name> <dtype> <ndims> <d0 ... dNd-1> <path|->
//   ATTR   <keyDim> <valueDim> <computeGate 0|1> <cacheColOffset>
//   MODE   normal|expect_error
//   DUMP_DIR <dir>          (only used when OUTPUT path is "-")

#include <acl/acl.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "aclnn_fused_gdn_conv_qkv_gate.h"

namespace {

struct TensorSpec {
    std::string name;
    std::string dtype;
    std::vector<int64_t> dims;
    std::string path;
    aclDataType aclDtype = ACL_FLOAT;
    size_t elemSize = 4;
    size_t numel = 0;
    void* devAddr = nullptr;
    bool ownsAddr = true;
    aclTensor* tensor = nullptr;
};

aclDataType ParseDtype(const std::string& s, size_t* elemSize) {
    if (s == "float32") { *elemSize = 4; return ACL_FLOAT; }
    if (s == "float16") { *elemSize = 2; return ACL_FLOAT16; }
    if (s == "bfloat16") { *elemSize = 2; return ACL_BF16; }
    if (s == "int32") { *elemSize = 4; return ACL_INT32; }
    if (s == "bool") { *elemSize = 1; return ACL_BOOL; }
    std::cerr << "unsupported dtype: " << s << std::endl;
    std::exit(2);
}

bool ReadFile(const std::string& path, void* dst, size_t bytes) {
    if (path == "-") return true;
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "cannot open input file: " << path << std::endl;
        return false;
    }
    if (bytes > 0) {
        f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes));
        if (static_cast<size_t>(f.gcount()) != bytes) {
            std::cerr << "short read: " << path << " got " << f.gcount()
                      << " need " << bytes << std::endl;
            return false;
        }
    }
    return true;
}

bool WriteFile(const std::string& path, const void* src, size_t bytes) {
    if (path == "-") return true;
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        std::cerr << "cannot open output file: " << path << std::endl;
        return false;
    }
    if (bytes > 0) {
        f.write(reinterpret_cast<const char*>(src), static_cast<std::streamsize>(bytes));
    }
    return f.good();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: " << argv[0] << " <manifest>" << std::endl;
        return 2;
    }
    std::ifstream mf(argv[1]);
    if (!mf) {
        std::cerr << "cannot open manifest: " << argv[1] << std::endl;
        return 2;
    }

    int64_t keyDim = -1;
    int64_t valueDim = -1;
    int64_t computeGate = 1;
    int64_t cacheColOffset = 0;
    bool hasAttr = false;
    bool expectError = false;
    std::string dumpDir;
    std::vector<TensorSpec> inputs;
    std::vector<TensorSpec> outputs;

    std::string line;
    while (std::getline(mf, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string tag;
        iss >> tag;
        if (tag == "INPUT" || tag == "OUTPUT") {
            TensorSpec t;
            int ndims = 0;
            iss >> t.name >> t.dtype >> ndims;
            t.dims.resize(ndims);
            for (int i = 0; i < ndims; ++i) iss >> t.dims[i];
            iss >> t.path;
            t.aclDtype = ParseDtype(t.dtype, &t.elemSize);
            t.numel = 1;
            for (int64_t d : t.dims) t.numel *= static_cast<size_t>(d);
            if (tag == "INPUT") inputs.push_back(t);
            else outputs.push_back(t);
        } else if (tag == "ATTR") {
            iss >> keyDim >> valueDim >> computeGate >> cacheColOffset;
            hasAttr = true;
        } else if (tag == "MODE") {
            std::string mode;
            iss >> mode;
            if (mode == "expect_error") expectError = true;
        } else if (tag == "DUMP_DIR") {
            iss >> dumpDir;
        }
    }
    if (!hasAttr || keyDim < 0 || valueDim < 0) {
        std::cerr << "manifest missing ATTR" << std::endl;
        return 2;
    }

    const int deviceId = 0;
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclInit failed: " << ret << std::endl;
        return 1;
    }
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtSetDevice failed: " << ret << std::endl;
        return 1;
    }
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtCreateStream failed: " << ret << std::endl;
        return 1;
    }

    // Allocate input tensors and upload.
    std::vector<void*> allocated;
    for (auto& t : inputs) {
        size_t bytes = t.numel * t.elemSize;
        size_t allocBytes = bytes > 0 ? bytes : 32;
        ret = aclrtMalloc(&t.devAddr, allocBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            std::cerr << "aclrtMalloc failed for " << t.name << ": " << ret << std::endl;
            return 1;
        }
        allocated.push_back(t.devAddr);
        std::vector<uint8_t> host(bytes, 0);
        if (bytes > 0) {
            if (!ReadFile(t.path, host.data(), bytes)) return 1;
            ret = aclrtMemcpy(t.devAddr, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
            if (ret != ACL_SUCCESS) {
                std::cerr << "H2D failed for " << t.name << ": " << ret << std::endl;
                return 1;
            }
        }
        t.tensor = aclCreateTensor(t.dims.data(), t.dims.size(), t.aclDtype, nullptr, 0,
                                   ACL_FORMAT_ND, t.dims.data(), t.dims.size(), t.devAddr);
        if (t.tensor == nullptr) {
            std::cerr << "aclCreateTensor failed for input " << t.name << std::endl;
            return 1;
        }
    }

    // Map input names for lookup.
    std::map<std::string, TensorSpec*> inMap;
    for (auto& t : inputs) inMap[t.name] = &t;

    // Output tensors; convCacheOut aliases convCache storage.
    TensorSpec* cacheIn = inMap.count("convCache") ? inMap["convCache"] : nullptr;
    for (auto& t : outputs) {
        if (t.name == "convCacheOut" && cacheIn != nullptr) {
            t.devAddr = cacheIn->devAddr;
            t.ownsAddr = false;
        } else {
            size_t bytes = t.numel * t.elemSize;
            size_t allocBytes = bytes > 0 ? bytes : 32;
            ret = aclrtMalloc(&t.devAddr, allocBytes, ACL_MEM_MALLOC_HUGE_FIRST);
            if (ret != ACL_SUCCESS) {
                std::cerr << "aclrtMalloc failed for output " << t.name << ": " << ret << std::endl;
                return 1;
            }
            allocated.push_back(t.devAddr);
        }
        t.tensor = aclCreateTensor(t.dims.data(), t.dims.size(), t.aclDtype, nullptr, 0,
                                   ACL_FORMAT_ND, t.dims.data(), t.dims.size(), t.devAddr);
        if (t.tensor == nullptr) {
            std::cerr << "aclCreateTensor failed for output " << t.name << std::endl;
            return 1;
        }
    }
    std::map<std::string, TensorSpec*> outMap;
    for (auto& t : outputs) outMap[t.name] = &t;

    auto needIn = [&](const char* n) -> const aclTensor* {
        auto it = inMap.find(n);
        if (it == inMap.end()) {
            std::cerr << "missing input " << n << std::endl;
            std::exit(2);
        }
        return it->second->tensor;
    };
    auto needOut = [&](const char* n) -> const aclTensor* {
        auto it = outMap.find(n);
        if (it == outMap.end()) {
            std::cerr << "missing output " << n << std::endl;
            std::exit(2);
        }
        return it->second->tensor;
    };

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnFusedGdnConvQkvGateGetWorkspaceSize(
        needIn("qkv"), needIn("convWeight"), needIn("convCache"),
        needIn("cuSeqlens"), needIn("convReadIndices"), needIn("convWriteIndices"),
        needIn("initialState"), needIn("a"), needIn("b"), needIn("aLog"), needIn("dtBias"),
        keyDim, valueDim, computeGate != 0, cacheColOffset,
        needOut("qOut"), needOut("kOut"), needOut("vOut"),
        needOut("gOut"), needOut("betaOut"), needOut("convCacheOut"),
        &workspaceSize, &executor);
    std::cout << "RET_GET=" << ret << " WORKSPACE=" << workspaceSize << std::endl;

    if (expectError) {
        return 0;  // caller inspects RET_GET / RET_RUN from stdout
    }
    if (ret != ACL_SUCCESS) {
        std::cerr << "GetWorkspaceSize failed: " << ret << std::endl;
        return 1;
    }

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            std::cerr << "workspace malloc failed: " << ret << std::endl;
            return 1;
        }
        allocated.push_back(workspaceAddr);
    }

    ret = aclnnFusedGdnConvQkvGate(workspaceAddr, workspaceSize, executor, stream);
    std::cout << "RET_RUN=" << ret << std::endl;
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnn run failed: " << ret << std::endl;
        return 1;
    }
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtSynchronizeStream failed: " << ret << std::endl;
        return 1;
    }

    // Dump outputs.
    for (auto& t : outputs) {
        size_t bytes = t.numel * t.elemSize;
        if (bytes == 0) {
            if (!WriteFile(t.path, nullptr, 0)) return 1;
            continue;
        }
        std::vector<uint8_t> host(bytes);
        ret = aclrtMemcpy(host.data(), bytes, t.devAddr, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        if (ret != ACL_SUCCESS) {
            std::cerr << "D2H failed for " << t.name << ": " << ret << std::endl;
            return 1;
        }
        if (!WriteFile(t.path, host.data(), bytes)) return 1;
    }

    std::cout << "RUNNER_OK" << std::endl;
    (void)dumpDir;

    for (auto& t : inputs) if (t.tensor) aclDestroyTensor(t.tensor);
    for (auto& t : outputs) if (t.tensor) aclDestroyTensor(t.tensor);
    for (void* p : allocated) aclrtFree(p);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
