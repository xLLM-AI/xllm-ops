# FusedGdnConvQkvGate

Gated DeltaNet（GDN）前端融合算子（Ascend C / ACLNN，目标硬件 **Ascend Atlas 800T A3**，同时声明 `ascend910b` 配置）。
单次 kernel 调用完成：

1. 变长打包输入的因果深度卷积（causal depthwise conv1d）+ SiLU（FP32 累加与非线性，按输入 dtype 舍入输出）；
2. 输出按列切分为 `q_out` / `k_out` / `v_out`；
3. 根据 `conv_read_indices` / `conv_write_indices` / `initial_state` 从离散缓存槽位加载历史并**原地**写回 `conv_cache_out`（未写槽位及列区间外数据保持不变）；
4. `compute_gate=true` 时按 value head 计算 `g_out = -exp(a_log) * softplus(a + dt_bias)`、`beta_out = sigmoid(b)`；`compute_gate=false` 时 `g_out` / `beta_out` 写 0。

零 workspace，AIV-only 单 kernel。

## 接口

### OpDef

- Op 名：`FusedGdnConvQkvGate`
- 输入（顺序固定）：
  `qkv [T, C]`、`conv_weight [KW, C]`、`conv_cache [S, cache_hist, cache_stride]`、`cu_seqlens [N+1]`、
  `conv_read_indices [N]`、`conv_write_indices [N]`、`initial_state [N]`、`a [T, H]`、`b [T, H]`、
  `a_log [H]`、`dt_bias [H]`
- 输出（顺序固定）：
  `q_out [T, key_dim]`、`k_out [T, key_dim]`、`v_out [T, value_dim]`、`g_out [T, H]`、`beta_out [T, H]`、
  `conv_cache_out [S, cache_hist, cache_stride]`
- 属性：`key_dim`(int, REQUIRED)、`value_dim`(int, REQUIRED)、`compute_gate`(bool, OPTIONAL 默认 true)、
  `cache_col_offset`(int, OPTIONAL 默认 0)
- dtype：`qkv/conv_weight/conv_cache/a/b` 与全部输出同 dtype，取 `FLOAT16 / FLOAT32 / BF16`；
  `cu_seqlens/conv_read_indices/conv_write_indices` 固定 `INT32`；`initial_state` 固定 `BOOL`；
  `a_log/dt_bias` 固定 `FLOAT32`。
- 约束：`2 * key_dim + value_dim == C`，`1 <= KW <= 8`，`cache_hist >= KW - 1`，
  `cache_col_offset >= 0` 且 `cache_col_offset + C <= cache_stride`。
- 所有 tensor 均声明 `AutoContiguous()`（连续 ND）。

TilingKey：FP16=10、FP32=20、BF16=30（定义在 `op_kernel/fused_gdn_conv_qkv_gate_tiling_data.h`）。

### ACLNN 接口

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

头文件（`opbuild` 由 OpDef + `ACLNNTYPE aclnn` 自动生成，构建安装后位于
`${ASCEND_HOME_PATH}/opp/vendors/custom_xllm_math/op_api/include/aclnnop/aclnn_fused_gdn_conv_qkv_gate.h`，
公共库为 `opp/vendors/custom_xllm_math/op_api/lib/libcust_opapi.so`）。

**原地别名约定（重要）**：`convCache` 与 `convCacheOutOut` 必须是同一块显存张量（同一个 `aclTensor*`
或指向同一 device memory 的两个 tensor 对象）。算子只读被引用槽位的有效历史行，并就地写回
`conv_write_indices` 指定的槽位、`[cache_col_offset, cache_col_offset + conv_dim)` 列区间；
未写槽位和区间外列必须保持原值。ACLNN 层不做 `Contiguous` 拷贝、不做 `ViewCopy`，输出直接使用调用方传入的
`aclTensor*`。

## 目录结构

```
fused_gdn_conv_qkv_gate/
├── CMakeLists.txt
├── README.md
├── op_host/
│   ├── CMakeLists.txt
│   ├── fused_gdn_conv_qkv_gate_def.cpp          # OpDef（11 输入 / 6 输出 / 4 属性）
│   ├── fused_gdn_conv_qkv_gate_infershape.cpp   # InferShape + InferDataType
│   └── fused_gdn_conv_qkv_gate_tiling.h/.cpp    # 普通 struct tiling（零 workspace）
│   # 对外 aclnn 两段式接口由 opbuild 根据 OpDef 自动生成（ACLNNTYPE aclnn），无手写 op_api 目录
├── op_kernel/
│   ├── fused_gdn_conv_qkv_gate_tiling_data.h    # host/kernel 共享 tiling struct（只读）
│   └── fused_gdn_conv_qkv_gate.h/.cpp           # AIV-only kernel
└── tests/
    ├── README.md
    └── test_aclnn_fused_gdn_conv_qkv_gate.cpp   # 最小 aclnn 调用骨架
```

## 编译

仓库根目录（需要已 source CANN 环境，A3 用 `ascend910_93`）：

```bash
# 单 op 构建 + 安装（推荐；实测 A3 环境 RC=0）
bash build.sh -n fused_gdn_conv_qkv_gate -c ascend910_93 \
    --no-build-transformer --no-build-flash \
    --build-dir=/mnt/workspace/build_gdn
```

- 构建前确认 `third_party/catlass/include` 与 `third_party/pto-isa/include` 存在；无子模块网络时
  `mkdir -p` 空目录即可（本算子不依赖二者），或 `git submodule update --init -- third_party/catlass third_party/pto-isa`。
- 板端 CANN 9.1.0 / Python 3.11.4 实测若缺 `regex`、`ml_dtypes`，先
  `pip install regex "ml_dtypes==0.4.0"`（opbuild 参数脚本依赖）。
- `-n/--op-name` 会覆盖默认 `CUSTOM_OPS_ARRAY`，因此无需修改 `xllm_ops/build_aclnn.sh`。
- 构建脚本会调用 `xllm_ops/build.sh --pkg --ops=fused_gdn_conv_qkv_gate --soc=ascend910_93`
  生成 `cann-ops-xllm*.run` 自定义算子包（含 host tiling、自动生成的 aclnn 适配与 opapi 库）。

## 安装

顶层 `build.sh` 的 `install_artifacts` 会自动执行安装包，把算子安装到
`${ASCEND_HOME_PATH}/opp` 并补写 `opp/vendors/config.ini`（`load_priority=custom_xllm_math`）。
实测安装后的关键产物：

```
${ASCEND_HOME_PATH}/opp/vendors/custom_xllm_math/
├── op_api/include/aclnnop/aclnn_fused_gdn_conv_qkv_gate.h
├── op_api/lib/libcust_opapi.so
├── op_impl/ai_core/tbe/kernel/ascend910_93/fused_gdn_conv_qkv_gate
└── op_impl/ai_core/tbe/impl/ascendc/fused_gdn_conv_qkv_gate/*
```

## aclnn 调用示例（两段式 + conv_cache 原地别名）

```cpp
#include "acl/acl.h"
#include "aclnn_fused_gdn_conv_qkv_gate.h"

// aclTensor* 由 aclCreateTensor 构造；convCache 与 convCacheOutOut 指向同一块 device memory
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnStatus ret = aclnnFusedGdnConvQkvGateGetWorkspaceSize(
    qkv, convWeight, convCache, cuSeqlens, convReadIndices, convWriteIndices, initialState,
    a, b, aLog, dtBias,
    keyDim, valueDim, computeGate, cacheColOffset,
    qOut, kOut, vOut, gOut, betaOut, /*convCacheOutOut=*/convCache,
    &workspaceSize, &executor);
// 本算子 workspaceSize 为 0；为 0 时 workspace 可传 nullptr
void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}
ret = aclnnFusedGdnConvQkvGate(workspace, workspaceSize, executor, stream);
aclrtSynchronizeStream(stream);
```

完整可编译骨架见 `tests/test_aclnn_fused_gdn_conv_qkv_gate.cpp`。

### 空输入行为

当 `T == 0`（`num_tokens == 0`）或 `N == 0`（`num_seqs == 0`）时，
`GetWorkspaceSize` 在参数检查通过后直接返回 `workspaceSize = 0` 并释放空 executor，第二段为空操作，
不启动 kernel。单条序列 `seq_len == 0` 由 kernel 跳过（不写该序列缓存）。

## 自验 / 测试

- 数值参考：任务包内 `golden.py`（`calc_reference_float64`），容差按任务书 §3.2
  （BF16 `1e-1`、FP16 `5e-2`、FP32 `1e-2`，`conv_cache_out` 需逐字节精确一致）。
- 最小 C++ 调用骨架：`tests/test_aclnn_fused_gdn_conv_qkv_gate.cpp`，编译/运行说明见 `tests/README.md`。
- 端到端回归可参考仓库 `test/python_test/` 的 `torch_npu + EXEC_NPU_CMD` 模式（调用本算子的
  aclnn 公共接口，`EXEC_NPU_CMD(aclnnFusedGdnConvQkvGate, ...)`；不修改仓库已有 `test/` 文件）。
- 已在 Ascend Atlas 800T A3（CANN 9.1.0，Python 3.11.4，torch_npu 2.10.0.post4）实测：
  66 条主精度用例 + 20 条边界用例全部 PASS；16 条性能用例全部达标（核心特化档平均 25.17×，
  通用高吞吐档平均 8.34×）；16 条性能用例 allocator 内存增量为 0 字节、workspace = 0。

## Host 侧实现要点

- Tiling（`fused_gdn_conv_qkv_gate_tiling.cpp`）：普通 struct，`context->GetTilingData<FusedGdnConvQkvGateTilingData>()`
  写入并 `SetDataSize`；校验 rank/dtype/属性约束；`tokenBlock = 32`；`channelWidth` 64/128 启发式：

  ```
  tiles128 = 2 * ceil(K / 128) + ceil(V / 128)
  channelWidth = (numSeqs * tiles128 < max(1, aivCoreNum / 2)) ? 64 : 128
  numChannelTiles = ceil(K/CW) + ceil(K/CW) + ceil(V/CW)
  blockDim = min(aivCoreNum, max(numSeqs * numChannelTiles, 1))   // T==0 || N==0 时 blockDim = 1
  ```

  `SetBlockDim` / `SetTilingKey` / workspace = 0。
- aclnn 公共接口由 opbuild 自动生成的 wrapper 实现（`ACLNNTYPE aclnn`）：直接以调用方传入的
  输出 tensor 发起本算子，不分配输出、不 ViewCopy；`*workspaceSize = 0`。
