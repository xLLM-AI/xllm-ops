# FusedGdnConvQkvGate

Ascend Atlas 800T A3（Ascend910_93）上的线性注意力前端统一融合算子：

- 变长打包输入 `qkv [num_tokens, conv_dim]` 经短程因果深度卷积（`conv_weight [kernel_size, conv_dim]`）+ SiLU 后，拆分为 `q_out/k_out/v_out`；
- 支持离散状态缓存池的读槽位 / 写槽位分离、同槽原地更新、负槽位跳过及任意非零列偏移，并严格保持未写槽位与目标列区间外的数据不变；
- 可选门控分支同步输出 `g_out = -exp(a_log) * softplus(a + dt_bias)` 与 `beta_out = sigmoid(b)`；
- 内部计算（卷积累加、SiLU、softplus、sigmoid）均在 FP32 精度域完成，最后按目标 dtype 舍入写出。

支持 `BFLOAT16` / `FLOAT16` / `FLOAT32`（`a_log`、`dt_bias` 固定 `FLOAT32`），`1 <= kernel_size <= 8`，
`cache_hist >= kernel_size - 1`，`cache_col_offset + conv_dim <= cache_stride`；支持空输入与任意动态 shape。

## 构建与安装

在仓库根目录使用现有构建入口，仅构建本算子：

```bash
source /usr/local/Ascend/cann-9.2.2/set_env.sh
bash build.sh -c ascend910_93 -n fused_gdn_conv_qkv_gate \
    --no-build-transformer --no-build-flash
```

默认安装到 `${ASCEND_HOME_PATH}/opp/vendors/` 下并更新 vendor `config.ini`。
生成的公开 ACLNN 接口为 `aclnnFusedGdnConvQkvGateGetWorkspaceSize` 与 `aclnnFusedGdnConvQkvGate`。

## ACLNN 调用

```cpp
aclnnStatus aclnnFusedGdnConvQkvGateGetWorkspaceSize(
    const aclTensor *qkv, const aclTensor *convWeight, const aclTensor *convCache,
    const aclTensor *cuSeqlens, const aclTensor *convReadIndices,
    const aclTensor *convWriteIndices, const aclTensor *initialState,
    const aclTensor *a, const aclTensor *b, const aclTensor *aLog,
    const aclTensor *dtBias,
    int64_t keyDim, int64_t valueDim, bool computeGate, int64_t cacheColOffset,
    const aclTensor *qOutOut, const aclTensor *kOutOut, const aclTensor *vOutOut,
    const aclTensor *gOutOut, const aclTensor *betaOutOut,
    const aclTensor *convCacheOutOut,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnFusedGdnConvQkvGate(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
    aclrtStream stream);
```

`convCache` 与 `convCacheOutOut` 为原地别名，调用方须传入同一块 `conv_cache` 显存/张量。

## Torch 调用（custom_ops 集成）

`test/python_test/RegisterOps.cpp` 已注册 `fused_gdn_conv_qkv_gate` 绑定，
`test/python_test/custom_ops.py` 提供 Python 封装：

```python
import custom_ops

q, k, v, g, beta, cache = custom_ops.fused_gdn_conv_qkv_gate_npu(
    qkv, conv_weight, conv_cache, cu_seqlens,
    conv_read_indices, conv_write_indices, initial_state,
    a, b, a_log, dt_bias,
    key_dim, value_dim, compute_gate=True, cache_col_offset=0)
```

## 验证

```bash
pytest -q test/python_test/test_fused_gdn_conv_qkv_gate.py
```

测试覆盖三种 dtype、`kernel_size ∈ {1,2,3,4,5,7,8}`、读写槽位分离 / 同槽原地更新 / 负槽位、
非零列偏移与 `cache_hist > kernel_size - 1` 尾部清零、`compute_gate=false` 及空输入。

## 实现要点

- 以 `(序列, token 分块, 通道分块)` 为工作项，按 block 轮询分配以平衡变长混批负载；
- 通道分块按 Q/K/V 分支对齐，避免跨分支写出；所有高精度计算在 FP32 寄存器/UB 中完成；
- 写回缓存由每条序列的首个 token 分块负责：该块先读取历史前缀再写回尾部，并强制
  `tokenChunk >= kernel_size - 1`，从而在 `read_idx == write_idx` 原地更新时天然避免跨核读写竞争；
- 未写槽位、写槽位之外列区间及目标列区间外历史行均不被访问或写坏。
