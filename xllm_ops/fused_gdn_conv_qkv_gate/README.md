# FusedGdnConvQkvGate

面向 Ascend Atlas 800T A3（`Ascend910_93` / arch32）的 ACLNN 工程化融合算子：单次核函数调用完成
变长打包序列的短程因果深度卷积、`q/k/v` 特征输出、多请求离散缓存槽位就地更新与门控参数生成。

## 1. 数学语义

记 `K = kernel_size`、`C = conv_dim = 2 * key_dim + value_dim`、`Hv = num_value_heads`、
`off = cache_col_offset`。对第 `s` 条序列（Token 区间 `[cu_seqlens[s], cu_seqlens[s+1])`，长度 `L`）：

1. `L == 0`：跳过该序列，不写任何输出与缓存。
2. 历史窗口 `h[K-1, C]`：`initial_state[s] && conv_read_indices[s] >= 0` 时取
   `conv_cache[read_idx, 0:K-1, off:off+C]`，否则全零。
3. `stream = concat(h, qkv[st:en])`，`pre[i, c] = sum_{k=0}^{K-1} conv_weight[k, c] * stream[i+k, c]`。
4. `act = SiLU(pre) = pre * sigmoid(pre)`；`q_out = act[:, :key_dim]`、
   `k_out = act[:, key_dim:2*key_dim]`、`v_out = act[:, 2*key_dim:2*key_dim+value_dim]`。
5. 缓存写回（`L > 0 && conv_write_indices[s] >= 0`）：
   `conv_cache_out[w, 0:K-1, off:off+C] = stream[L:L+K-1]`；
   若 `cache_hist > K-1`，`conv_cache_out[w, K-1:cache_hist, off:off+C] = 0`；
   其余槽位与列区间保持原值（`conv_cache` / `conv_cache_out` 为原地别名，允许 `read == write`）。
6. 门控（`compute_gate == true`）：
   `g_out = -exp(a_log) * softplus(a + dt_bias)`（`softplus(x) = x (x > 20) else log1p(exp(x))`），
   `beta_out = sigmoid(b)`；`a_log` / `dt_bias` 为逐 head FLOAT32 并在 Token 维广播。
   `compute_gate == false` 时跳过门控计算，不写 `g_out` / `beta_out`。

所有关键累加与非线性在 FP32 完成，再按输出 dtype 舍入。

## 2. 接口

```cpp
aclnnStatus aclnnFusedGdnConvQkvGateGetWorkspaceSize(
    const aclTensor *qkv, const aclTensor *convWeight, const aclTensor *convCache,
    const aclTensor *cuSeqlens, const aclTensor *convReadIndices, const aclTensor *convWriteIndices,
    const aclTensor *initialState, const aclTensor *a, const aclTensor *b,
    const aclTensor *aLog, const aclTensor *dtBias,
    int64_t keyDim, int64_t valueDim, bool computeGate, int64_t cacheColOffset,
    const aclTensor *qOutOut, const aclTensor *kOutOut, const aclTensor *vOutOut,
    const aclTensor *gOutOut, const aclTensor *betaOutOut, const aclTensor *convCacheOutOut,
    uint64_t *workspaceSize, aclOpExecutor **executor);
aclnnStatus aclnnFusedGdnConvQkvGate(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
```

- dtype：`qkv/convWeight/convCache/a/b/输出` 均为 `BFLOAT16` 或 `FLOAT16` 或 `FLOAT32`（三者一致）；
  `cuSeqlens/convReadIndices/convWriteIndices` 为 INT32；`initialState` 为 BOOL；
  `aLog/dtBias` 为 FLOAT32。
- 形状：`qkv [T, C]`、`convWeight [K, C]`、`convCache/convCacheOut [S, H, stride]`、
  `cuSeqlens [B+1]`、`convReadIndices/convWriteIndices/initialState [B]`、
  `a/b [T, Hv]`、`aLog/dtBias [Hv]`、`qOut/kOut [T, keyDim]`、`vOut [T, valueDim]`、
  `gOut/betaOut [T, Hv]`。
- 约束：`1 <= K <= 8`、`H >= K-1`、`cacheColOffset >= 0`、`cacheColOffset + C <= stride`、
  `C == 2*keyDim + valueDim`；非连续 Tensor 不支持；`convCache` 与 `convCacheOut` 必须为同一底层存储。
- 空 Tensor：`T == 0` 或 `B == 0` 直接成功返回，不启动内核。
- 异步执行：随传入 `aclrtStream` 异步执行，不隐式同步。

## 3. 工程结构

```
fused_gdn_conv_qkv_gate/
├── CMakeLists.txt
├── README.md
├── op_host/
│   ├── CMakeLists.txt
│   ├── fused_gdn_conv_qkv_gate_def.cpp
│   ├── fused_gdn_conv_qkv_gate_infershape.cpp
│   ├── fused_gdn_conv_qkv_gate_tiling.h/.cpp
│   └── op_api/aclnn_fused_gdn_conv_qkv_gate.h/.cpp, fused_gdn_conv_qkv_gate.h/.cpp
├── op_kernel/
│   ├── fused_gdn_conv_qkv_gate.cpp
│   ├── fused_gdn_conv_qkv_gate.h
│   └── fused_gdn_conv_qkv_gate_tiling_data.h
├── tests/test_fused_gdn_conv_qkv_gate.py
└── examples/example_fused_gdn_conv_qkv_gate.py
```

## 4. 实现要点

- **单内核 AIV**：`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`，一次调用仅启动 1 个 kernel；
  `workspace = 0`，无任何 HBM 中间缓冲。
- **通用切分**：通道按 `(q|k|v)` 三区间切成宽度 256 的列块；序列按 32 行分块；
  Token 门控按 64 行分块、头维按 32 切块。任务由运行时形状动态分派到 AIV 核，
  不针对具体用例硬编码。
- **原地隔离**：每个任务只访问自身列区间；只有包含序列末尾的行块任务执行写回与尾部清零；
  `read == write` 时先读入 UB 再写回，无跨任务写冲突。
- **精度**：FP32 域完成卷积累加、SiLU、门控；BF16/FP16 使用 `CAST_RINT` 写回，
  `conv_cache_out` 写回为原始输入经无损 FP32 round-trip，逐位一致。
- **UB 规划**：单 `TBuf` 手动分区，卷积与门控复用；16-bit 峰值约 133 KiB、
  FP32 峰值约 92 KiB（A3 UB 192 KiB），初始化时整体清零避免任何未初始化读。

## 5. 构建与安装

在 `xllm-ops` 仓库根目录执行（需要 CANN 配套环境）：

```bash
source /usr/local/Ascend/cann-9.2.2/set_env.sh
export PATH=/usr/local/python3.12.16/bin:$PATH
# 单独构建本算子（建议同时带上一个自动 aclnn 算子以保证过滤构建的默认组非空）
bash build.sh -n "causal_conv1d_qkv;fused_gdn_conv_qkv_gate" -c ascend910_93 \
    --no-build-transformer --no-build-flash --no-install-flash
```

构建产物位于 `build/` 下生成的 `cann-ops-xllm-custom-*.run`，按 CANN 自定义算子包方式安装后，
通过 `set_env.bash` 与 `LD_LIBRARY_PATH=<vendor>/op_api/lib` 使能。

## 6. 测试

- `tests/test_fused_gdn_conv_qkv_gate.py`：基于官方 `task_package`（`case.json` / `generated_data/v1` / `golden/`）
  驱动 ACLNN 调用，按任务书 §3.2 精度口径逐输出判定（matched_ratio、max_abs_error、`conv_cache_out` 精确一致），
  并包含 `compute_gate=false`、空 Tensor、`L==0`、`read==write` 隔离与非法参数单测。
- `tests/bench_fused_gdn_conv_qkv_gate.py`：基于官方 16 条固定性能用例的端到端性能与内存采集脚本
  （ACLNN 异步直调 + `torch_npu.profiler` Level0 `kernel_details.csv` Device Duration）。
- `tests/aclnn_gate_runner.cpp`：C++ ACLNN runner（按 manifest 构造任意 shape/dtype，原地共享 `conv_cache` 缓冲）。
- `examples/test_aclnn_fused_gdn_conv_qkv_gate.cpp`：最小 C++ 调用示例（构造输入、调用 ACLNN、读取输出）。

## 7. 验收记录

官方原始自验包（核心文件逐字节一致 + 补齐脚本/资产）重跑结果：精度 66/66、边界单测 13/13、
性能 core min 25.43× / avg 29.96×、general min 5.96× / avg 12.89×、workspace 恒 512 B；
原始结果归档于 `/workspace/results/` 与 `/workspace/task_submission/`。
