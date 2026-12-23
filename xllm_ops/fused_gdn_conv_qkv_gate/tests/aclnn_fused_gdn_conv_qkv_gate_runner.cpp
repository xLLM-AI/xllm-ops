/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "acl/acl.h"
#include "aclnn_fused_gdn_conv_qkv_gate.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;

constexpr std::array<const char *, 11> kInputs = {"qkv", "conv_weight", "conv_cache", "cu_seqlens",
    "conv_read_indices", "conv_write_indices", "initial_state", "a", "b", "a_log", "dt_bias"};
constexpr std::array<const char *, 6> kOutputs = {"q_out", "k_out", "v_out", "g_out", "beta_out", "conv_cache_out"};
constexpr size_t kCache = 2;

void Check(int status, const char *operation)
{
    if (status != ACL_SUCCESS) {
        const char *detail = aclGetRecentErrMsg();
        throw std::runtime_error(std::string(operation) + " failed with " + std::to_string(status) +
            (detail && *detail ? std::string(": ") + detail : ""));
    }
}

int64_t Nonnegative(const std::string &text, const std::string &name)
{
    int64_t value = -1;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < 0) {
        throw std::runtime_error(name + " must be a non-negative integer: " + text);
    }
    return value;
}

int64_t SignedInt64(const std::string &text, const std::string &name)
{
    int64_t value = 0;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end) {
        throw std::runtime_error(name + " must be a full int64 integer: " + text);
    }
    return value;
}

int Count(const std::string &text, const std::string &name)
{
    const auto number = Nonnegative(text, name);
    if (number > std::numeric_limits<int>::max()) {
        throw std::runtime_error(name + " out of range: " + text);
    }
    return static_cast<int>(number);
}

std::vector<std::string> Split(const std::string &line, char delim)
{
    std::vector<std::string> fields;
    size_t start = 0;
    for (size_t end = line.find(delim); end != std::string::npos; end = line.find(delim, start)) {
        fields.push_back(line.substr(start, end - start));
        start = end + 1;
    }
    fields.push_back(line.substr(start));
    return fields;
}

struct Options {
    fs::path manifest;
    fs::path output;
    int device = -1;
    int warmup = 0;
    int iterations = 1;
    bool dumpInputs = false;
    // Host-validation-only mode (--validate-col-offset): override operator
    // attributes with arbitrary (including illegal) int64 values and report
    // the public ACLNN host status without ever launching the kernel. The
    // manifest parser cannot express negative or extreme attribute values
    // (Nonnegative), so these overrides are the only path that reaches the
    // ACLNN API with them.
    bool validateHost = false;
    int64_t colOverride = 0;
    bool hasKeyDimOverride = false;
    int64_t keyDimOverride = 0;
    bool hasValueDimOverride = false;
    int64_t valueDimOverride = 0;
};

Options ParseOptions(int argc, char **argv)
{
    Options opts;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--dump-inputs") {
            opts.dumpInputs = true;
            continue;
        }
        if (flag != "--manifest" && flag != "--output-dir" && flag != "--device" && flag != "--warmup" &&
            flag != "--iterations" && flag != "--validate-col-offset" && flag != "--validate-key-dim" &&
            flag != "--validate-value-dim") {
            throw std::runtime_error("unknown option: " + flag);
        }
        if (++i == argc) {
            throw std::runtime_error("missing value for " + flag);
        }
        if (flag == "--manifest") {
            opts.manifest = argv[i];
        } else if (flag == "--output-dir") {
            opts.output = argv[i];
        } else if (flag == "--device") {
            opts.device = Count(argv[i], flag);
        } else if (flag == "--warmup") {
            opts.warmup = Count(argv[i], flag);
        } else if (flag == "--validate-col-offset") {
            opts.validateHost = true;
            opts.colOverride = SignedInt64(argv[i], flag);
        } else if (flag == "--validate-key-dim") {
            opts.hasKeyDimOverride = true;
            opts.keyDimOverride = SignedInt64(argv[i], flag);
        } else if (flag == "--validate-value-dim") {
            opts.hasValueDimOverride = true;
            opts.valueDimOverride = SignedInt64(argv[i], flag);
        } else {
            opts.iterations = Count(argv[i], flag);
        }
    }
    if (opts.manifest.empty() || opts.output.empty() || opts.iterations < 1 ||
        opts.warmup > std::numeric_limits<int>::max() - opts.iterations) {
        throw std::runtime_error("require --manifest, --output-dir and a positive, bounded iteration count");
    }
    return opts;
}

struct Dtype {
    aclDataType acl;
    size_t width;
};

Dtype ParseDtype(const std::string &name)
{
    if (name == "bfloat16") {
        return {ACL_BF16, 2};
    }
    if (name == "float16") {
        return {ACL_FLOAT16, 2};
    }
    if (name == "float32") {
        return {ACL_FLOAT, 4};
    }
    if (name == "int32") {
        return {ACL_INT32, 4};
    }
    if (name == "bool") {
        return {ACL_BOOL, 1};
    }
    throw std::runtime_error("unsupported dtype: " + name);
}

struct TensorSpec {
    Dtype type;
    std::vector<int64_t> shape;
    fs::path path;

    size_t Bytes() const
    {
        size_t result = type.width;
        for (const auto dim : shape) {
            if (dim != 0 && result > std::numeric_limits<size_t>::max() / static_cast<uint64_t>(dim)) {
                throw std::runtime_error("tensor byte size overflow");
            }
            result *= dim;
        }
        if (result > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
            throw std::runtime_error("tensor exceeds binary I/O limit");
        }
        return result;
    }
};

struct Case {
    std::map<std::string, TensorSpec> inputs;
    int64_t keyDim = 0;
    int64_t valueDim = 0;
    int64_t colOffset = 0;
    bool computeGate = true;
    int device = 0;
};

Case ReadCase(const fs::path &manifest)
{
    std::ifstream file(manifest);
    if (!file) {
        throw std::runtime_error("cannot open manifest: " + manifest.string());
    }
    Case spec;
    std::map<std::string, std::string> attrs;
    std::string line;
    for (size_t lineNo = 1; std::getline(file, line); ++lineNo) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const auto fields = Split(line, '\t');
        try {
            if (fields.size() == 2) {
                const auto &name = fields[0];
                if (name != "key_dim" && name != "value_dim" && name != "cache_col_offset" &&
                    name != "compute_gate" && name != "device") {
                    throw std::runtime_error("unknown attribute: " + name);
                }
                if (!attrs.emplace(name, fields[1]).second) {
                    throw std::runtime_error("duplicate attribute: " + name);
                }
            } else if (fields.size() == 4 && !fields[3].empty()) {
                if (std::find(kInputs.begin(), kInputs.end(), fields[0]) == kInputs.end()) {
                    throw std::runtime_error("unknown input: " + fields[0]);
                }
                TensorSpec tensor{ParseDtype(fields[1]), {}, fs::canonical(manifest.parent_path() / fields[3])};
                for (const auto &dim : Split(fields[2], ',')) {
                    tensor.shape.push_back(Nonnegative(dim, "shape dimension"));
                }
                if (!fs::is_regular_file(tensor.path) || fs::file_size(tensor.path) != tensor.Bytes()) {
                    throw std::runtime_error("binary size does not match shape and dtype: " + tensor.path.string());
                }
                if (!spec.inputs.emplace(fields[0], std::move(tensor)).second) {
                    throw std::runtime_error("duplicate input: " + fields[0]);
                }
            } else {
                throw std::runtime_error("expected two attribute fields or four tensor fields");
            }
        } catch (const std::exception &error) {
            throw std::runtime_error(manifest.string() + ":" + std::to_string(lineNo) + ": " + error.what());
        }
    }
    if (!file.eof()) {
        throw std::runtime_error("cannot read manifest: " + manifest.string());
    }
    for (const auto *name : kInputs) {
        if (spec.inputs.count(name) != 1) {
            throw std::runtime_error(std::string("missing input: ") + name);
        }
    }
    if (!attrs.count("key_dim") || !attrs.count("value_dim")) {
        throw std::runtime_error("manifest requires key_dim and value_dim");
    }
    spec.keyDim = Nonnegative(attrs.at("key_dim"), "key_dim");
    spec.valueDim = Nonnegative(attrs.at("value_dim"), "value_dim");
    if (attrs.count("cache_col_offset")) {
        spec.colOffset = Nonnegative(attrs.at("cache_col_offset"), "cache_col_offset");
    }
    if (attrs.count("device")) {
        spec.device = Count(attrs.at("device"), "device");
    }
    if (attrs.count("compute_gate")) {
        const auto &gate = attrs.at("compute_gate");
        if (gate != "0" && gate != "1" && gate != "true" && gate != "false") {
            throw std::runtime_error("compute_gate must be 0, 1, true or false");
        }
        spec.computeGate = gate == "1" || gate == "true";
    }
    return spec;
}

class Runtime {
public:
    explicit Runtime(int device) : device_(device)
    {
        Check(aclInit(nullptr), "aclInit");
        try {
            Check(aclrtSetDevice(device_), "aclrtSetDevice");
        } catch (...) {
            aclFinalize();
            throw;
        }
    }

    ~Runtime()
    {
        aclrtResetDevice(device_);
        aclFinalize();
    }

    Runtime(const Runtime &) = delete;
    Runtime &operator=(const Runtime &) = delete;

private:
    int device_;
};

class Stream {
public:
    Stream()
    {
        Check(aclrtCreateStream(&handle), "aclrtCreateStream");
    }

    ~Stream()
    {
        aclrtDestroyStream(handle);
    }

    Stream(const Stream &) = delete;
    Stream &operator=(const Stream &) = delete;

    int32_t Id() const
    {
        int32_t id = -1;
        Check(aclrtStreamGetId(handle, &id), "aclrtStreamGetId");
        return id;
    }

    aclrtStream handle = nullptr;
};

struct EventDeleter {
    void operator()(void *event) const
    {
        aclrtDestroyEvent(event);
    }
};
using EventHandle = std::unique_ptr<void, EventDeleter>;

struct DeviceDeleter {
    void operator()(void *address) const
    {
        aclrtFree(address);
    }
};
using DeviceBuffer = std::unique_ptr<void, DeviceDeleter>;
struct TensorDeleter {
    void operator()(aclTensor *tensor) const
    {
        aclDestroyTensor(tensor);
    }
};
using TensorHandle = std::unique_ptr<aclTensor, TensorDeleter>;

DeviceBuffer Allocate(size_t bytes)
{
    void *ptr = nullptr;
    if (bytes != 0) {
        Check(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    }
    return DeviceBuffer(ptr);
}

TensorHandle MakeTensor(const TensorSpec &spec, void *address)
{
    const auto &dims = spec.shape;
    std::vector<int64_t> strides(dims.size(), 1);
    for (size_t i = dims.size() - 1; i > 0; --i) {
        const auto dim = std::max<int64_t>(dims[i], 1);
        if (strides[i] > std::numeric_limits<int64_t>::max() / dim) {
            throw std::runtime_error("contiguous stride overflow");
        }
        strides[i - 1] = strides[i] * dim;
    }
    TensorHandle tensor(aclCreateTensor(dims.data(), dims.size(), spec.type.acl, strides.data(), 0, ACL_FORMAT_ND,
        dims.data(), dims.size(), address));
    if (!tensor) {
        throw std::runtime_error("aclCreateTensor failed");
    }
    return tensor;
}

void LoadInput(const TensorSpec &spec, void *device)
{
    std::ifstream file(spec.path, std::ios::binary);
    std::vector<char> data(spec.Bytes());
    if (!file || (!data.empty() && !file.read(data.data(), static_cast<std::streamsize>(data.size()))) ||
        file.peek() != std::ifstream::traits_type::eof()) {
        throw std::runtime_error("cannot read complete input: " + spec.path.string());
    }
    if (!data.empty()) {
        Check(aclrtMemcpy(device, data.size(), data.data(), data.size(), ACL_MEMCPY_HOST_TO_DEVICE), "input H2D");
    }
}

void SaveOutput(const fs::path &path, const void *device, size_t bytes)
{
    std::vector<char> data(bytes);
    if (!data.empty()) {
        Check(aclrtMemcpy(data.data(), data.size(), device, data.size(), ACL_MEMCPY_DEVICE_TO_HOST), "output D2H");
    }
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    if (!data.empty()) {
        file.write(data.data(), static_cast<std::streamsize>(data.size()));
    }
    file.close();
}

struct BufferTensor {
    DeviceBuffer storage;
    TensorHandle tensor;
    size_t logicalBytes = 0;
    size_t allocationBytes = 0;

    void Init(const TensorSpec &spec)
    {
        logicalBytes = spec.Bytes();
        // A distinct non-null address is kept for every empty tensor descriptor.
        allocationBytes = std::max<size_t>(logicalBytes, 1);
        storage = Allocate(allocationBytes);
        tensor = MakeTensor(spec, storage.get());
    }
};

struct Report {
    size_t inputBytes = 0;
    size_t outputBytes = 0;
    size_t cacheBytes = 0;
    size_t restoreBytes = 0;
    size_t emptyTensorBytes = 0;
    int32_t measuredStreamId = -1;
    std::vector<uint64_t> workspace;
    std::vector<std::array<uint32_t, 2>> measuredTaskRanges;
};

void SaveReport(const Options &opts, const Report &report)
{
    const uint64_t bytes = report.workspace.front();
    const size_t uniqueIoBytes = report.inputBytes + report.outputBytes - report.cacheBytes;
    std::ofstream meta(opts.output / "workspace_meta.json");
    meta.exceptions(std::ios::badbit | std::ios::failbit);
    meta << "{\n  \"workspace_bytes\": " << bytes
         << ",\n  \"input_bytes\": " << report.inputBytes
         << ",\n  \"output_bytes\": " << report.outputBytes
         << ",\n  \"cache_alias_bytes\": " << report.cacheBytes
         << ",\n  \"unique_io_bytes\": " << uniqueIoBytes
         << ",\n  \"workspace_source\": \"aclnnFusedGdnConvQkvGateGetWorkspaceSize aggregate\""
         << ",\n  \"requested_device_bytes\": " << uniqueIoBytes + bytes + report.restoreBytes + report.emptyTensorBytes
         << ",\n  \"cache_restore_buffer_bytes\": " << report.restoreBytes
         << ",\n  \"empty_tensor_placeholder_bytes\": " << report.emptyTensorBytes
         << ",\n  \"cache_in_place\": true"
         << ",\n  \"warmup\": " << opts.warmup
         << ",\n  \"iterations\": " << opts.iterations
         << ",\n  \"measured_stream_id\": " << report.measuredStreamId
         << ",\n  \"workspace_bytes_per_call\": [";
    for (size_t i = 0; i < report.workspace.size(); ++i) {
        meta << (i ? ", " : "") << report.workspace[i];
    }
    meta << "],\n  \"measured_task_ranges\": [";
    for (size_t i = 0; i < report.measuredTaskRanges.size(); ++i) {
        const auto &range = report.measuredTaskRanges[i];
        meta << (i ? ", " : "") << '[' << range[0] << ", " << range[1] << ']';
    }
    meta << "]\n}\n";
    meta.close();

    // Binary encoding of the byte count (uint64 LE). Workspace scratch contents are not an operator output.
    std::array<char, 8> encoded{};
    for (size_t i = 0; i < encoded.size(); ++i) {
        encoded[i] = static_cast<char>((bytes >> (8 * i)) & 0xff);
    }
    std::ofstream binary(opts.output / "workspace.bin", std::ios::binary);
    binary.exceptions(std::ios::badbit | std::ios::failbit);
    binary.write(encoded.data(), encoded.size());
    binary.close();
}

struct HostValidation {
    int32_t status = 0;
    bool accepted = false;
    uint64_t workspaceBytes = 0;
    std::string message;
};

std::string JsonEscape(const std::string &text)
{
    std::string out;
    out.reserve(text.size());
    for (const char c : text) {
        switch (c) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                out += c;
        }
    }
    return out;
}

// Exercise only the public ACLNN host path (InferShape + tiling inside
// aclnnFusedGdnConvQkvGateGetWorkspaceSize) with the requested attribute
// values. The kernel launch API is deliberately never called, so illegal
// attributes can be regression-tested without starting any device work.
HostValidation ValidateHostOnly(const Options &opts, const Case &spec)
{
    const auto &qkv = spec.inputs.at("qkv");
    const auto &a = spec.inputs.at("a");
    if (qkv.shape.size() != 2 || a.shape.size() != 2) {
        throw std::runtime_error("qkv and a must both have rank 2 to derive the output shapes");
    }
    const int64_t tokens = qkv.shape[0];
    const std::array<std::vector<int64_t>, 5> outputShapes = {
        std::vector<int64_t>{tokens, spec.keyDim}, {tokens, spec.keyDim}, {tokens, spec.valueDim}, a.shape, a.shape};
    fs::create_directories(opts.output);

    const Runtime runtime(opts.device >= 0 ? opts.device : spec.device);
    std::array<BufferTensor, kInputs.size()> inputs;
    for (size_t i = 0; i < inputs.size(); ++i) {
        // Descriptors and buffers only; host validation never reads tensor data.
        inputs[i].Init(spec.inputs.at(kInputs[i]));
    }
    // Output descriptors only: placeholder storage backs even intentionally
    // huge shapes whose byte size would not be allocatable.
    std::array<TensorHandle, kOutputs.size() - 1> outputs;
    std::array<DeviceBuffer, kOutputs.size() - 1> outputStorage;
    for (size_t i = 0; i < outputs.size(); ++i) {
        outputStorage[i] = Allocate(16);
        outputs[i] = MakeTensor(TensorSpec{qkv.type, outputShapes[i], {}}, outputStorage[i].get());
    }

    HostValidation result;
    aclOpExecutor *executor = nullptr;
    uint64_t bytes = 0;
    const auto *const cacheTensor = inputs[kCache].tensor.get();
    result.status = aclnnFusedGdnConvQkvGateGetWorkspaceSize(inputs[0].tensor.get(), inputs[1].tensor.get(),
        cacheTensor, inputs[3].tensor.get(), inputs[4].tensor.get(), inputs[5].tensor.get(), inputs[6].tensor.get(),
        inputs[7].tensor.get(), inputs[8].tensor.get(), inputs[9].tensor.get(), inputs[10].tensor.get(),
        spec.keyDim, spec.valueDim, spec.computeGate, spec.colOffset, outputs[0].get(), outputs[1].get(),
        outputs[2].get(), outputs[3].get(), outputs[4].get(), cacheTensor, &bytes, &executor);
    result.accepted = result.status == ACL_SUCCESS;
    result.workspaceBytes = result.accepted ? bytes : 0;
    if (result.accepted && executor != nullptr) {
        // This mode never launches the executor, so release it here.
        (void)aclDestroyAclOpExecutor(executor);
    }
    const char *detail = aclGetRecentErrMsg();
    if (detail && *detail) {
        result.message = detail;
    }
    return result;
}

void SaveValidationReport(const Options &opts, const Case &spec, const HostValidation &result)
{
    std::ofstream meta(opts.output / "host_validation.json");
    meta.exceptions(std::ios::badbit | std::ios::failbit);
    meta << "{\n  \"mode\": \"host_validation_only\""
         << ",\n  \"kernel_launched\": false"
         << ",\n  \"cache_col_offset\": " << spec.colOffset
         << ",\n  \"key_dim\": " << spec.keyDim
         << ",\n  \"value_dim\": " << spec.valueDim
         << ",\n  \"compute_gate\": " << (spec.computeGate ? "true" : "false")
         << ",\n  \"host_status\": " << result.status
         << ",\n  \"host_accepted\": " << (result.accepted ? "true" : "false")
         << ",\n  \"workspace_bytes\": " << result.workspaceBytes
         << ",\n  \"host_message\": \"" << JsonEscape(result.message) << "\"\n}\n";
    meta.close();
    std::cout << "HOST_VALIDATE col_offset=" << spec.colOffset << " key_dim=" << spec.keyDim
              << " value_dim=" << spec.valueDim << " status=" << result.status
              << " accepted=" << (result.accepted ? 1 : 0) << " message=\"" << result.message << "\"\n";
}

void Run(const Options &opts, const Case &spec)
{
    const auto &qkv = spec.inputs.at("qkv");
    const auto &a = spec.inputs.at("a");
    if (qkv.shape.size() != 2 || a.shape.size() != 2) {
        throw std::runtime_error("qkv and a must both have rank 2 to derive the output shapes");
    }
    const int64_t tokens = qkv.shape[0];
    const std::array<std::vector<int64_t>, 5> outputShapes = {
        std::vector<int64_t>{tokens, spec.keyDim}, {tokens, spec.keyDim}, {tokens, spec.valueDim}, a.shape, a.shape};
    fs::create_directories(opts.output);

    const Runtime runtime(opts.device >= 0 ? opts.device : spec.device);
    Stream measured;
    std::unique_ptr<Stream> warm;
    if (opts.warmup > 0) {
        warm = std::make_unique<Stream>();
    }
    const int calls = opts.warmup + opts.iterations;
    Report report;
    report.measuredStreamId = measured.Id();
    report.workspace.reserve(calls);
    std::array<BufferTensor, kInputs.size()> inputs;
    std::array<BufferTensor, kOutputs.size() - 1> outputs;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto &input = spec.inputs.at(kInputs[i]);
        inputs[i].Init(input);
        LoadInput(input, inputs[i].storage.get());
        report.inputBytes += inputs[i].logicalBytes;
        report.emptyTensorBytes += inputs[i].allocationBytes - inputs[i].logicalBytes;
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        outputs[i].Init(TensorSpec{qkv.type, outputShapes[i], {}});
        if (outputs[i].logicalBytes != 0) {
            Check(aclrtMemset(outputs[i].storage.get(), outputs[i].logicalBytes, 0, outputs[i].logicalBytes),
                "initialize output");
        }
        report.outputBytes += outputs[i].logicalBytes;
        report.emptyTensorBytes += outputs[i].allocationBytes - outputs[i].logicalBytes;
    }

    auto &cache = inputs[kCache];
    report.cacheBytes = cache.logicalBytes;
    report.outputBytes += report.cacheBytes;
    report.restoreBytes = calls > 1 ? report.cacheBytes : 0;
    auto pristine = Allocate(report.restoreBytes);
    if (pristine) {
        Check(aclrtMemcpy(pristine.get(), report.cacheBytes, cache.storage.get(), report.cacheBytes,
            ACL_MEMCPY_DEVICE_TO_DEVICE), "snapshot initial cache");
    }
    DeviceBuffer workspace;
    const char *profileEnv = std::getenv("FUSED_GDN_COLLECT_TASK_RANGES");
    const bool collectRanges = profileEnv && std::string(profileEnv) == "1";
    std::vector<EventHandle> markers;
    if (collectRanges) {
        report.measuredTaskRanges.reserve(opts.iterations);
        markers.reserve(2 * static_cast<size_t>(opts.iterations));
        for (size_t i = 0; i < 2 * static_cast<size_t>(opts.iterations); ++i) {
            aclrtEvent event = nullptr;
            Check(aclrtCreateEvent(&event), "aclrtCreateEvent for profiling boundary");
            markers.emplace_back(event);
        }
    }
    try {
        for (int i = 0; i < calls; ++i) {
            const bool isWarmup = i < opts.warmup;
            auto stream = isWarmup ? warm->handle : measured.handle;
            if (opts.warmup > 0 && i == opts.warmup) {
                Check(aclrtSynchronizeStream(warm->handle), "synchronize warmup stream");
            }
            if (i > 0 && pristine) {
                // Same-stream ordering restores exactly the original state before the next launch.
                // The profiler filter excludes these DMA tasks from device operator durations.
                Check(aclrtMemcpyAsync(cache.storage.get(), report.cacheBytes, pristine.get(), report.cacheBytes,
                    ACL_MEMCPY_DEVICE_TO_DEVICE, stream), "restore cache asynchronously");
            }

            aclOpExecutor *executor = nullptr;
            uint64_t bytes = 0;
            const auto *const cacheTensor = cache.tensor.get();
            Check(aclnnFusedGdnConvQkvGateGetWorkspaceSize(inputs[0].tensor.get(), inputs[1].tensor.get(), cacheTensor,
                inputs[3].tensor.get(), inputs[4].tensor.get(), inputs[5].tensor.get(), inputs[6].tensor.get(),
                inputs[7].tensor.get(), inputs[8].tensor.get(), inputs[9].tensor.get(), inputs[10].tensor.get(),
                spec.keyDim, spec.valueDim, spec.computeGate, spec.colOffset, outputs[0].tensor.get(),
                outputs[1].tensor.get(), outputs[2].tensor.get(), outputs[3].tensor.get(), outputs[4].tensor.get(),
                cacheTensor, &bytes, &executor), "aclnnFusedGdnConvQkvGateGetWorkspaceSize");
            if (i == 0) {
                if (bytes > std::numeric_limits<size_t>::max()) {
                    throw std::runtime_error("workspace exceeds addressable size");
                }
                workspace = Allocate(static_cast<size_t>(bytes));
            } else if (bytes != report.workspace.front()) {
                throw std::runtime_error("workspace size changed between launches of identical descriptors");
            }
            if (collectRanges && !isWarmup) {
                const auto marker = 2 * static_cast<size_t>(i - opts.warmup);
                uint32_t before = 0;
                uint32_t after = 0;
                Check(aclrtRecordEvent(markers[marker].get(), stream), "record profiling start boundary");
                Check(aclrtGetThreadLastTaskId(&before), "get profiling start task ID");
                Check(aclnnFusedGdnConvQkvGate(workspace.get(), bytes, executor, stream), "aclnnFusedGdnConvQkvGate");
                Check(aclrtRecordEvent(markers[marker + 1].get(), stream), "record profiling end boundary");
                Check(aclrtGetThreadLastTaskId(&after), "get profiling end task ID");
                report.measuredTaskRanges.push_back({before, after});
            } else {
                Check(aclnnFusedGdnConvQkvGate(workspace.get(), bytes, executor, stream), "aclnnFusedGdnConvQkvGate");
            }
            report.workspace.push_back(bytes);
        }
        Check(aclrtSynchronizeStream(measured.handle), "synchronize measured stream");
    } catch (...) {
        // Buffers and descriptors can outlive in-flight work during exception unwinding.
        aclrtSynchronizeStream(measured.handle);
        if (warm) {
            aclrtSynchronizeStream(warm->handle);
        }
        throw;
    }

    for (size_t i = 0; i < outputs.size(); ++i) {
        SaveOutput(opts.output / (std::string(kOutputs[i]) + ".bin"), outputs[i].storage.get(), outputs[i].logicalBytes);
    }
    SaveOutput(opts.output / "conv_cache_out.bin", cache.storage.get(), cache.logicalBytes);
    SaveReport(opts, report);
}
} // namespace

int main(int argc, char **argv)
{
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << "Usage: aclnn_fused_gdn_conv_qkv_gate_runner --manifest FILE --output-dir DIR\n"
            "  [--device N] [--warmup N] [--iterations N] [--dump-inputs]\n"
            "  [--validate-col-offset SIGNED_INT64 [--validate-key-dim SIGNED_INT64]\n"
            "   [--validate-value-dim SIGNED_INT64]]\n"
            "Manifest rows (tab-separated): ATTR VALUE or INPUT DTYPE SHAPE_CSV BINARY_PATH\n"
            "Relative input paths are resolved against the manifest directory.\n"
            "--validate-col-offset switches to host-validation-only mode: the signed\n"
            "int64 values override the operator attributes and only the public ACLNN\n"
            "GetWorkspaceSize host path runs; the device kernel is never launched and\n"
            "host_validation.json records the host status and message.\n";
        return 0;
    }
    try {
        const auto opts = ParseOptions(argc, argv);
        Case spec = ReadCase(opts.manifest);
        if (opts.validateHost) {
            // Signed overrides are applied after manifest parsing, whose
            // attribute parser only accepts non-negative values.
            spec.colOffset = opts.colOverride;
            if (opts.hasKeyDimOverride) {
                spec.keyDim = opts.keyDimOverride;
            }
            if (opts.hasValueDimOverride) {
                spec.valueDim = opts.valueDimOverride;
            }
            const auto result = ValidateHostOnly(opts, spec);
            SaveValidationReport(opts, spec, result);
            return 0;
        }
        if (opts.dumpInputs) {
            for (const auto *name : kInputs) {
                const auto &tensor = spec.inputs.at(name);
                std::cout << "input\t" << name << '\t' << tensor.path.string() << '\t' << tensor.Bytes() << '\n';
            }
            std::cout.flush();
        }
        Run(opts, spec);
    } catch (const std::exception &error) {
        std::cerr << "FusedGdnConvQkvGate runner: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
