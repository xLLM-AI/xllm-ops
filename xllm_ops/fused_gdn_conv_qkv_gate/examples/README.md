# ACLNN 调用示例

算子安装后可用的 ACLNN API（见安装目录 `opp/vendors/custom_xllm_math/op_api/include/aclnnop/aclnn_fused_gdn_conv_qkv_gate.h`）：

```cpp
aclnnStatus aclnnFusedGdnConvQkvGateGetWorkspaceSize(
    const aclTensor* qkv,
    const aclTensor* convWeight,
    const aclTensor* convCache,
    const aclTensor* cuSeqlens,
    const aclTensor* convReadIndices,
    const aclTensor* convWriteIndices,
    const aclTensor* initialState,
    const aclTensor* a,
    const aclTensor* b,
    const aclTensor* aLog,
    const aclTensor* dtBias,
    int64_t keyDim,
    int64_t valueDim,
    bool computeGate,
    int64_t cacheColOffset,
    const aclTensor* qOut,
    const aclTensor* kOut,
    const aclTensor* vOut,
    const aclTensor* gOut,
    const aclTensor* betaOut,
    const aclTensor* convCacheOut,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);
```

调用顺序：

1. 按接口创建 11 个输入 `aclTensor` 和 6 个输出 `aclTensor`；`conv_cache_out` 必须与 `conv_cache` 共享底层 device 存储。
2. 调用 `aclnnFusedGdnConvQkvGateGetWorkspaceSize(...)`；本算子 `workspaceSize` 为 0。
3. 调用 `aclnnFusedGdnConvQkvGate(workspace, workspaceSize, executor, stream)`。
4. `aclrtSynchronizeStream(stream)`。

骨架见 `aclnn_call_skeleton.cpp`。

可运行的完整示例由 AscendOpTest 生成的 ACLNN 测试工程提供（包含 `aclTensor` 创建、H2D/D2H、golden 比较），生成与运行步骤见 `../tests/README.md` 和私仓 `task_submission/selftest/readme.md`。

要点：

- 6 个输出 dtype 与 `qkv` 一致；`a_log`/`dt_bias` 固定 FLOAT32。
- `key_dim`/`value_dim` 必填；`compute_gate` 默认 true；`cache_col_offset` 默认 0。
- `cu_seqlens`/读索引/写索引为 INT32，`initial_state` 为 BOOL。
- `conv_cache_out` 与 `conv_cache` 同址是调用方契约；未写槽位/列保持不变。
- `compute_gate=false` 时 `g_out`/`beta_out` 输出全零。
- 不支持非连续 tensor；调用方保证输入连续 ND。
