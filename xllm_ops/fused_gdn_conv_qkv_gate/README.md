# FusedGdnConvQkvGate

`FusedGdnConvQkvGate` 是面向 Gated DeltaNet / 混合线性注意力模型的单算子融合实现：在同一个 ACLNN 算子内完成因果 depthwise 卷积、SiLU、q/k/v 切分、gate/beta 计算以及多请求状态缓存的分离读写与原地更新。

- 目标硬件：Ascend Atlas 800T A3（`ascend910_93`）
- 实现：Ascend C kernel + ACLNN host 工程（op_def / infershape / tiling / CMake）
- 支持 dtype：`BFLOAT16`、`FLOAT16`、`FLOAT32`；`a_log`、`dt_bias` 固定 `FLOAT32`
- 支持 `kernel_size ∈ [1, 8]`、`cache_hist ≥ kernel_size - 1`、动态 shape、变长打包批处理
- 自验：66 条精度用例（396 输出）+ 16 条性能用例；另含 compute_gate=false 单测与 7 条评审回归用例（见私仓自测包）；性能用例如下，全部达标

## 接口

### 输入

| 名称 | dtype | shape | 说明 |
| --- | --- | --- | --- |
| `qkv` | 与输出一致 | `[T, 2*key_dim + value_dim]` | 打包的 Q/K/V 输入 |
| `conv_weight` | 与 `qkv` 一致 | `[K, 2*key_dim + value_dim]` | 因果 depthwise 卷积权重 |
| `conv_cache` | 与 `qkv` 一致 | `[S, cache_hist, cache_stride]` | 多请求状态缓存池，与 `conv_cache_out` 共享底层存储 |
| `cu_seqlens` | INT32 | `[N+1]` | 变长序列前缀和 |
| `conv_read_indices` | INT32 | `[N]` | 读槽位索引；`-1` 表示全零历史 |
| `conv_write_indices` | INT32 | `[N]` | 写槽位索引；`-1` 表示跳过写回 |
| `initial_state` | BOOL | `[N]` | 是否使用 `conv_cache` 中已有历史 |
| `a` | 与 `qkv` 一致 | `[T, num_value_heads]` | gate 输入 `a` |
| `b` | 与 `qkv` 一致 | `[T, num_value_heads]` | gate 输入 `b` |
| `a_log` | FLOAT32 | `[num_value_heads]` | gate 参数 |
| `dt_bias` | FLOAT32 | `[num_value_heads]` | gate 偏置 |

### 输出

| 名称 | dtype | shape | 说明 |
| --- | --- | --- | --- |
| `q_out` | 与 `qkv` 一致 | `[T, key_dim]` | 卷积 + SiLU 后的 Q |
| `k_out` | 与 `qkv` 一致 | `[T, key_dim]` | 卷积 + SiLU 后的 K |
| `v_out` | 与 `qkv` 一致 | `[T, value_dim]` | 卷积 + SiLU 后的 V |
| `g_out` | 与 `qkv` 一致 | `[T, num_value_heads]` | gate |
| `beta_out` | 与 `qkv` 一致 | `[T, num_value_heads]` | beta |
| `conv_cache_out` | 与 `qkv` 一致 | `[S, cache_hist, cache_stride]` | 状态缓存输出；**必须与 `conv_cache` 共享底层存储（原地别名）** |

### 属性

| 名称 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `key_dim` | INT | 必填 | Q/K 通道数 |
| `value_dim` | INT | 必填 | V 通道数 |
| `compute_gate` | BOOL | `true` | 是否计算 gate/beta；`false` 时输出零 |
| `cache_col_offset` | INT | `0` | 状态缓存列偏移 |

约束：`2 * key_dim + value_dim == qkv.shape[1]`，`1 <= kernel_size <= 8`，`cache_hist >= kernel_size - 1`，`cache_col_offset + conv_dim <= cache_stride`；输入为连续 ND。

## 语义

语义以随任务提供的 `golden.py` 为准，关键点：

1. 对每个序列，取历史窗口 `K-1` 行：`T` 内前 `K-1` 个 token 以及 `conv_cache` 中读槽位的历史；`initial_state == false` 或读索引 `< 0` 时历史为零。
2. 每个 token 做因果 depthwise 卷积（FP32 累加），再执行 `SiLU`，按 `key_dim/key_dim/value_dim` 切分为 `q_out/k_out/v_out`。
3. gate：`g = -exp(a_log) * softplus(a + dt_bias)`，`beta = sigmoid(b)`；中间计算在 FP32 域完成。
4. 写回：当写索引 `>= 0` 时，把当前序列最后 `kernel_size - 1` 行写入写槽位 `[cache_col_offset, cache_col_offset + conv_dim)`；`cache_hist > kernel_size - 1` 时多余历史行清零。`conv_cache_out` 与 `conv_cache` 同址；未被写到的槽位和列区间保持原值。
5. 读、写槽位可相同，也可分离；`read/write == -1` 均支持。调用方须保证批内有效写槽位互异且不与其他序列的读槽位冲突（任务书 §2.4）；仅同序列允许 `read == write`。

## 实现

### 双路径

- **优化路径（`mode=1`）**：复用 `causal_conv1d` 的 FN/UPDATE 内核（复用其 token/channel 分块、ring buffer、cache 读写和低延迟 Decode/MTP 映射），在 epilogue 中将卷积结果按 q/k/v 直接写入三个独立输出，并在覆盖 channel 0 的 block 中融合 gate/beta 计算。不分配 qkv 同尺度 HBM 中间张量，不启用 `packedQkv`。UPDATE（Decode/MTP）不使用 init-state 快照 workspace；FN（Prefill/变长）为保护跨 token-tile 的初始化 cache 读取，启用共享 init-state 快照（详见下文）。目标 FN 入口先调用 `AscendC::GetUserWorkspace(workspace)`，再传给共享内核/`SetFusedGdn`，确保系统 workspace 初始化且快照位于 16MB 保留区之后。
- **通用正确性路径（`mode=0`）**：按 q/k/v 分段独立对齐计算（避免 DMA 的 UB 源地址未对齐），ring 尾部向上取整；gate 按 `MAX_HV=64` 分块，支持任意 `num_value_heads`；覆盖 K=1..8、BF16/FP16/FP32、任意非对齐 key/value、`cache_hist > K-1`、`compute_gate=false`、`read/write=-1`、空张量等全部支持范围。通用路径同样不分配 qkv 中间张量，workspace 为 0。

### 优化路径选择条件

host tiling 在以下条件全部成立时选择 `mode=1`：

- `kernel_size == 4`、`cache_hist == 3`、`compute_gate == true`
- `qkv` dtype 为 `BFLOAT16` 或 `FLOAT16`
- `conv_dim ∈ {4096, 8192}`，`key_dim/value_dim` 均为 32 元素对齐，`num_value_heads <= 64`
- `num_cache_slots == max(32, 2 * num_seqs)`（任务书 §3.3 的固定参数配置）
- `num_tokens > 0`、`num_seqs > 0`

其余输入走通用路径。优化路径中：

- `num_tokens == num_seqs` 或 `num_tokens == 4 * num_seqs` 时走 `CausalConv1dUpdate`（Decode/MTP，低延迟）；
- 否则走 `CausalConv1dFn`（Prefill / 变长混批），`fnPlan` 由 `base_dim_cnt` 选择 CUTBS/CUTBSD；
- `cu_seqlens`、`conv_read_indices`、`conv_write_indices`、`initial_state` 均为目标接口 dtype，读/写槽位分离；
- `cache_stride`、`cache_col_offset` 通过 `CachedOffset` 进入读写地址；
- 每个 q/k/v 输出由卷积结果直接写出，gate 在 channel 0 block 内计算，避免额外 kernel 与中间 HBM；
- FN 路径启用共享 `hasInitStateWorkspace` 快照：workspace = 16MB 保留区 + `blockDim * 32`（`GetBlockNum()*INIT_STATE_SYNCALL_NEED_SIZE*sizeof(int32_t)`）sync 前缀 + `numCacheSlots * cacheHist * cacheStride * sizeof(T)`；快照布局按目标 `cacheStride`/`cacheColOffset`（通过 `CacheOffset`）而不是 packed `[slots, hist, dim]`；`SyncAll` 后再处理各 token tile。
- 任务书 §2.4 约定：批内有效写槽位互异，且不得与其他序列的读槽位冲突；同序列允许 `read == write`。fast FN 对同序列 `read==write`（以及防御性跨槽重叠）使用快照；`reg_fn_inplace` 与 `reg_fn_overlap` 覆盖两种情形。`reg_fn_overlap` 是针对 out-of-contract 跨序列重叠的防御性回归，generic/UPDATE 不扩展该超契约输入；目标 FN 入口先 `GetUserWorkspace`，再传入共享内核。

### 对共享 `causal_conv1d` 的兼容性改动

共享 `CausalConv1d` 类新增了受 `fusedGdn_` 保护的适配：

- 目标输入读取（int32 `cu_seqlens`/read/write、bool `initial_state`、分离读写槽位）；
- `cache_stride`/`cache_col_offset` 偏移；
- q/k/v/g/beta 直接输出与 gate 计算；
- 新增 `causal_conv1d_fused_gdn.h`，不改变原 `causal_conv1d`/`causal_conv1d_qkv` 在 `fusedGdn_ == false` 时的行为。

## 构建与安装

```bash
source /usr/local/Ascend/cann-9.2.2/set_env.sh
cd /path/to/xllm-ops
bash build.sh -n fused_gdn_conv_qkv_gate -c ascend910_93 \
  --no-build-transformer --no-build-flash --build-dir=build_gdn
source /usr/local/Ascend/cann-9.2.2/opp/vendors/custom_xllm_math/bin/set_env.bash
```

构建产物安装到 `opp/vendors/custom_xllm_math`，包含 `aclnnFusedGdnConvQkvGateGetWorkspaceSize` / `aclnnFusedGdnConvQkvGate`。

## 自验

完整自验包位于私仓 `KCN258/xllm-fused-gdn` 的 `task_submission/selftest/`，包含：

- `op.json`、`case.json`、`generate_data.py`、`golden.py`
- 66 条完整用例清单与 `inputs/`、`golden/`
- 16 条性能用例结果 `perf/`（含每例 `OpBasicInfo.csv`）
- `compute_gate=false` 单测、7 条评审回归用例（FN in-place 多序列 / FN 跨序列 read-write 槽重叠 / Hv=128 / ring 尾部 16/17 / 193-382 非对齐 split BF16/FP16/FP32）及结果
- `facts.json`、`readme.md`（完整命令、环境、AscendOpTest 兼容处理、复现步骤）

本仓库 `tests/` 提供同一组测试脚本与接口文件；完整输入/参考输出见私仓包。AscendOpTest 兼容性说明见 `tests/README.md`。

已验证结果：

- **精度**：66/66 用例、396/396 输出通过（16 固定 + 38 随机 + 12 组合边界；K=2/3/4/5、FP32、非对齐、cache_hist>K-1、read/write=-1、初始态、列偏移、compute_gate=false 单测均覆盖）。
- **性能**：16/16 固定性能用例全部达到任务书 §3.3 门槛（详见下表）。
- **内存**：UPDATE 与通用路径 `GetWorkspaceSize` 为 0；fast FN 路径因共享 init-state 快照返回 `16MB + blockDim*32 + numCacheSlots*cacheHist*cacheStride*2`（perf 通用档 10 例；6 条 core UPDATE 仍为 0）。无 qkv 同尺度 HBM 中间缓冲。

### 性能结果（Ascend Atlas 800T A3，CANN 9.2.2）

测量方法：单卡独占，`msprof op --warm-up=15 --launch-count=30 --aic-metrics=BasicInfo --kernel-name=FusedGdnConvQkvGate`，取 `OpBasicInfo.csv` 的 `Task Duration(us)`；基线取任务书 §3.3 的 Atlas 800T A3 baseline。

| 分组 | case | baseline (µs) | measured (µs) | 加速比 | 门槛 | 达标 |
|---|---|---:|---:|---:|---:|---|
| 核心特化档 | dec_b1_d4096 | 260.64 | 8.362 | 31.17× | ≥18× | 是 |
| 核心特化档 | dec_b4_d4096 | 305.77 | 12.283 | 24.89× | ≥18× | 是 |
| 核心特化档 | dec_b8_d4096 | 356.40 | 17.724 | 20.11× | ≥18× | 是 |
| 核心特化档 | dec_b16_d4096 | 439.43 | 19.184 | 22.91× | ≥18× | 是 |
| 核心特化档 | mtp_b4_w4_d4096 | 346.32 | 15.863 | 21.83× | ≥18× | 是 |
| 核心特化档 | mtp_b16_w4_d4096 | 482.00 | 26.366 | 18.28× | ≥18× | 是 |
| 通用高吞吐档 | prefill_b1_t256 | 378.11 | 33.387 | 11.32× | ≥4× | 是 |
| 通用高吞吐档 | prefill_b1_t1024 | 456.78 | 64.694 | 7.06× | ≥4× | 是 |
| 通用高吞吐档 | prefill_b1_t1024_cont | 457.59 | 60.673 | 7.54× | ≥4× | 是 |
| 通用高吞吐档 | prefill_b1_t2048 | 620.30 | 100.242 | 6.19× | ≥4× | 是 |
| 通用高吞吐档 | prefill_b1_t4096 | 965.21 | 179.459 | 5.38× | ≥4× | 是 |
| 通用高吞吐档 | varlen_b4_mixed | 1331.63 | 82.938 | 16.06× | ≥4× | 是 |
| 通用高吞吐档 | varlen_b8_t2048 | 2597.66 | 104.423 | 24.88× | ≥4× | 是 |
| 通用高吞吐档 | tp1_d8192_t1024 | 747.45 | 96.141 | 7.77× | ≥4× | 是 |
| 通用高吞吐档 | stride_offset_t1024 | 482.21 | 60.993 | 7.91× | ≥4× | 是 |
| 通用高吞吐档 | fp16_b1_t1024 | 457.31 | 62.714 | 7.29× | ≥4× | 是 |

- 核心特化档：单例最低 **18.28×**，档内平均 **23.20×**（门槛 ≥18× / ≥22×）
- 通用高吞吐档：单例最低 **5.38×**，档内平均 **10.14×**（门槛 ≥4× / ≥6.5×）

## 调用示例

一次 ACLNN 调用的核心流程（完整 ACLNN 测试工程由 AscendOpTest 生成，见 `tests/README.md`）：

```cpp
#include "aclnn_fused_gdn_conv_qkv_gate.h"

// 按接口创建 aclTensor：qkv/conv_weight/conv_cache/cu_seqlens/.../conv_cache_out
// 注意：conv_cache_out 必须与 conv_cache 共享 device 存储（原地别名）。
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnStatus ret = aclnnFusedGdnConvQkvGateGetWorkspaceSize(
    qkv, convWeight, convCache, cuSeqlens, convReadIndices, convWriteIndices, initialState,
    a, b, aLog, dtBias, key_dim, value_dim, compute_gate, cache_col_offset,
    qOut, kOut, vOut, gOut, betaOut, convCacheOut, &workspaceSize, &executor);
// UPDATE/generic workspaceSize 为 0；fast FN 因 init-state 快照返回 >0，按返回值申请并释放
ret = aclnnFusedGdnConvQkvGate(workspace, workspaceSize, executor, stream);
aclrtSynchronizeStream(stream);
```

具体 `aclTensor` 创建、数据准备、精度对比和性能采集命令见私仓 `task_submission/selftest/readme.md`。

## 支持范围与限制

- 支持 `K ∈ [1,8]`；性能优化路径仅覆盖 `K=4`、`cache_hist=3`、BF16/FP16、`conv_dim ∈ {4096,8192}`、`num_value_heads <= 64` 且 `num_cache_slots=max(32, 2*N)` 的配置；其余走通用路径（任意 `num_value_heads` 分块、任意非对齐 key/value）。
- 支持 `read_write` 分离、`read=-1`、`write=-1`、`initial_state=false`、`cache_hist > K-1`、非零 `cache_col_offset`、`compute_gate=false`（通用路径）和空张量；批内写槽位互异且不与其他序列读槽位冲突由调用方保证（任务书 §2.4），同序列 `read==write` 支持。
- 输入输出均为连续 ND；不支持非连续/广播。
- `conv_cache_out` 必须与 `conv_cache` 同址；调用方负责该原地别名。
- 语义以 `golden.py` 为唯一参考；FP32 累加与非线性在 FP32 域完成。

## 文件结构

```
fused_gdn_conv_qkv_gate/
  CMakeLists.txt
  op_host/
    CMakeLists.txt
    fused_gdn_conv_qkv_gate_def.cpp
    fused_gdn_conv_qkv_gate_infershape.cpp
    fused_gdn_conv_qkv_gate_tiling.cpp
  op_kernel/
    fused_gdn_conv_qkv_gate.cpp
    fused_gdn_conv_qkv_gate_tiling_data.h
  tests/           # 66/16 用例脚本、接口文件与 AscendOpTest 说明
  examples/        # ACLNN 调用示例说明
  README.md
```

## 参考

- `xLLM-AI/xllm-ops`：算子工程架构与 `causal_conv1d`/`causal_conv1d_qkv` 实现
- `HIT1920/AscendOpTest`：自验工具
- 任务书 §2～§5 的接口、精度、性能、内存与交付要求
