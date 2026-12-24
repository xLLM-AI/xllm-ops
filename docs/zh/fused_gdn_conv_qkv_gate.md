# FusedGdnConvQkvGate 算子设计文档

## 背景

### 应用场景

本算子面向 `xLLM-AI/xllm-ops` 算子仓，服务于面向线性注意力 / Gated DeltaNet（GDN）混合大语言模型架构（如 Qwen4、Qwen3-Next、Qwen3.5）在 **Ascend Atlas 800T A3（`ascend910_93` / `Ascend910_9382`）** 上的高频在线推理前端热路径。

### 现有实现与优化动机

在主流开源推理框架（如 `vllm-ascend`）的常规线性注意力前端路径中，因果卷积状态读取与拼接、`F.conv1d`、SiLU 激活、连续 `Q/K/V` 切分、离散槽位状态写回以及每头衰减门控 `(g, beta)` 需要拆分为 **20～122 个碎片化设备内核**，并在 HBM 上反复读写全尺寸中间张量。在 Decode 单步（`B=1..16`）、MTP 短窗口投机校验（`W=4`）以及变长混批场景下，Kernel 派发与多阶段 HBM 往返成为主要性能瓶颈。

本设计通过单核 **纯向量核（`KERNEL_TYPE_AIV_ONLY` / `AI_VECTOR_CORE`）** 与 **全场景严格零显式 HBM workspace（`workspaceSize == 0 B`）** 的 Ascend C + ACLNN 融合实现，将全部计算与稀疏状态更新压缩为 **1 次设备内核调用**。

### 参数定义

| 参数 | 分类 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `qkv` | 输入 | 打包投影输入张量 | Tensor | `BF16`、`FP16`、`FP32` | 2D 连续 ND，`D = 2*key_dim + value_dim` | `[T, D]` |
| `conv_weight` | 输入 | 深度可分离因果卷积核权重 | Tensor | 同 `qkv` | 2D，`1 <= K <= 8` | `[K, D]` |
| `conv_cache` | 输入 | 稀疏槽位卷积状态缓存池 | Tensor | 同 `qkv` | 3D，`T>0` 或 `B>0` 时 `cache_hist >= K-1`；`T=0 && B=0` 时允许 `cache_hist >= 0`；`cache_col_offset + D <= cache_stride` | `[num_slots, cache_hist, cache_stride]` |
| `cu_seqlens` | 输入 | 变长序列累加边界 | Tensor | `INT32` | 1D，单调非递减，首项 `0`，末项 `T` | `[num_seqs + 1]` |
| `conv_read_indices` | 输入 | 每序列状态读槽索引 | Tensor | `INT32` | 1D，合法槽位 `[0, num_slots)`，`-1` 表示全零历史 | `[num_seqs]` |
| `conv_write_indices` | 输入 | 每序列状态写槽索引 | Tensor | `INT32` | 1D，合法槽位 `[0, num_slots)`，`-1` 表示跳过写回；批内有效写槽互异 | `[num_seqs]` |
| `initial_state` | 输入 | 每序列是否加载历史状态 | Tensor | `BOOL` | 1D，`True` 热启动 / `False` 冷启动 | `[num_seqs]` |
| `a` | 输入 | 门控衰减输入 | Tensor | 同 `qkv` | 2D，`0 <= Hv <= 1024` | `[T, Hv]` |
| `b` | 输入 | 门控更新率输入 | Tensor | 同 `qkv` | 2D，与 `a` 同形 | `[T, Hv]` |
| `a_log` | 输入 | 衰减对数缩放参数 | Tensor | `FLOAT32` | 1D | `[Hv]` |
| `dt_bias` | 输入 | 门控偏置参数 | Tensor | `FLOAT32` | 1D | `[Hv]` |
| `q_out` | 输出 | 切分后连续 Query 输出 | Tensor | 同 `qkv` | 2D 独立连续输出 | `[T, key_dim]` |
| `k_out` | 输出 | 切分后连续 Key 输出 | Tensor | 同 `qkv` | 2D 独立连续输出 | `[T, key_dim]` |
| `v_out` | 输出 | 切分后连续 Value 输出 | Tensor | 同 `qkv` | 2D 独立连续输出 | `[T, value_dim]` |
| `g_out` | 输出 | 每头衰减门控输出 | Tensor | 同 `qkv` | 2D，`compute_gate=false` 时严格写零 | `[T, Hv]` |
| `beta_out` | 输出 | 每头更新率输出 | Tensor | 同 `qkv` | 2D，`compute_gate=false` 时严格写零 | `[T, Hv]` |
| `conv_cache_out` | 输出 | 更新后的卷积状态缓存池 | Tensor | 同 `qkv` | 3D，与 `conv_cache` 原地别名；未写槽位与非目标列严禁污染 | `[num_slots, cache_hist, cache_stride]` |
| `key_dim` | 属性 | `Q` / `K` 各自列宽 | `int64` | `int64` | `> 0` 且 `2*key_dim + value_dim == D` | 标量 |
| `value_dim` | 属性 | `V` 列宽 | `int64` | `int64` | `> 0` 且 `2*key_dim + value_dim == D` | 标量 |
| `compute_gate` | 可选属性 | 是否计算 `(g_out, beta_out)` | `bool` | `bool` | 默认 `true`；为 `false` 时确定性清零 `g_out`/`beta_out` | 标量 |
| `cache_col_offset` | 可选属性 | 状态缓存列切片起始偏移 | `int64` | `int64` | 默认 `0`，须满足 `>= 0` 且 `cache_col_offset + D <= cache_stride` | 标量 |

### 算子功能

单次 ACLNN 调用完成三个融合子阶段：
1. **深度可分离因果卷积（Causal Conv1d）+ 稀疏槽位状态读写**：按 `cu_seqlens` 隔离每条变长序列；支持 `read == write` 同槽原地更新、`read == -1` 零历史、`write == -1` 跳过写回、`initial_state` 按序列冷/热启动以及 `cache_col_offset` 列切片偏移更新，严格保证未写槽位与偏移区间外列零污染。
2. **FP32 SiLU 激活与连续 `Q/K/V` 零拷贝切分**：卷积累加与 `SiLU` 全程在 FP32 精度域计算，回转目标 dtype 后按 `key_dim` / `value_dim` 直接输出到三个连续张量 `q_out`、`k_out`、`v_out`。
3. **每头衰减门控与更新率计算**：`compute_gate=true` 时在 FP32 域数值稳定计算 `g_out` 和 `beta_out`；`compute_gate=false` 时确定性清零 `g_out` 和 `beta_out`。

---

## 设计

### 接口与数学定义

#### 数学公式

对任意序列 $s \in [0, B)$（token 区间 $[t_s, t_{s+1})$、长度 $L_s = t_{s+1} - t_s$）和局部位置 $\ell \in [0, L_s)$、通道 $d \in [0, D)$：

$$
x_{s,\ell,d} = \mathrm{fp32}\!\left(\mathrm{qkv}[t_s + \ell,\, d]\right), \qquad
h_{s,j,d} = \begin{cases}
\mathrm{fp32}\!\left(\mathrm{conv\_cache}[\mathrm{read}[s],\, j,\, c_{\text{off}} + d]\right), & \mathrm{initial\_state}[s] = \mathrm{True} \land \mathrm{read}[s] \ge 0 \\
0, & \text{otherwise}
\end{cases}
$$

构造拼接历史序列 $u_{s,m,d}$（$m = 0,\dots,K-2$ 取 $h_{s,m,d}$；$m = K-1+\ell$ 取 $x_{s,\ell,d}$），因果卷积与 SiLU 输出：

$$
y_{s,\ell,d} = \mathrm{cast}_T\!\left(\mathrm{SiLU}\!\left(\sum_{k=0}^{K-1} u_{s,\ell+k,d} \cdot \mathrm{fp32}(\mathrm{conv\_weight}[k, d])\right)\right), \qquad \mathrm{SiLU}(z) = \frac{z}{1 + e^{-\mathrm{clip}(z,-88,88)}}
$$

连续切分输出：`q_out[t, :] = y[t, 0 : key_dim]`、`k_out[t, :] = y[t, key_dim : 2*key_dim]`、`v_out[t, :] = y[t, 2*key_dim : D]`；当 `write[s] >= 0` 时将序列卷积前末尾 $K-1$ 行状态写回 `conv_cache_out[write[s], 0:K-1, c_off:c_off+D]`（若 `cache_hist > K-1` 则将多余历史槽行清零）。

门控输出（$t \in [0, T),\, h \in [0, H_v)$）：

$$
\mathrm{g\_out}[t, h] = \begin{cases}
\mathrm{cast}_T\!\left(-e^{a_{\log}[h]} \cdot \mathrm{softplus}(\mathrm{fp32}(a[t, h]) + \mathrm{dt\_bias}[h])\right), & \mathrm{compute\_gate}=\mathrm{True} \\
0, & \mathrm{compute\_gate}=\mathrm{False}
\end{cases}
$$

$$
\mathrm{beta\_out}[t, h] = \begin{cases}
\mathrm{cast}_T\!\left(\sigma(\mathrm{fp32}(b[t, h]))\right), & \mathrm{compute\_gate}=\mathrm{True} \\
0, & \mathrm{compute\_gate}=\mathrm{False}
\end{cases}
$$

其中数值稳定 $\mathrm{softplus}(z) = \max(z, 0) + \ln(1 + e^{-|z|})$，$\sigma(z) = 1 / (1 + e^{-\mathrm{clip}(z,-88,88)})$。

#### 支持数据类型

- 浮点主路径张量（`qkv`、`conv_weight`、`conv_cache`、`a`、`b` 及全部 6 个输出）：`BFLOAT16`、`FLOAT16`、`FLOAT32`（同次调用 dtype 须一致）。
- 索引/边界张量（`cu_seqlens`、`conv_read_indices`、`conv_write_indices`）：`INT32`。
- 冷热启动标志（`initial_state`）：`BOOL`。
- 门控参数（`a_log`、`dt_bias`）：固定 `FLOAT32`。

#### 支持形状

- 全动态形状与动态序列数：`T >= 0`、`B >= 0`、`1 <= K <= 8`、`D = 2*key_dim + value_dim`（支持任意非对齐/非 2 的幂维如 `192/384` 及超宽 `D=8192`）、`0 <= Hv <= 1024`、`cache_col_offset + D <= cache_stride`。
- 不涉及广播；支持空输入 `T = 0`（含 `num_seqs = 0, cache_hist = 0`）与批内空序列 `seq_len = 0`。

### 实现

#### 实现方案

##### 1. Host 侧设计（`op_host/fused_gdn_conv_qkv_gate_*.cpp/.h`）

###### (1) Tiling 与分核策略

- **纯向量核单波次自适应调度**：通过 `platform.GetCoreNumAiv()` 获取物理 AIV 核数（Atlas 800T A3 为 `48` 核），按 `(colTileIdx, seqIdx, splitIdx)` 生成三维任务网格 `totalTasks = numSeqs * totalColTiles * rowSplits`，并将任务尽量均匀分配给 `usedCores = min(cores, totalTasks)`（若 `compute_gate` 或清零路径涉及 `T > 0` 且 `Hv > 0`，确保至少启动 `min(cores, max(usedCores, T))` 核并行处理门控）。
- **Decode / MTP 短序列（`avgSeqLen <= 8`）单波次特化**：依据 `platform.GetCoreMemSize(UB)` 动态计算最大安全列块 `maxDecodeCol`（BF16/FP16 下可达 `2048`），在 `[64, maxDecodeCol]` 内选择满足 `numSeqs * countColTiles(colTile) <= cores` 的最小 32 对齐 `colTile`，确保 **严格单波次执行**：
  - `B=1 (D=4096)`：`colTile=96`（44 核 1 波，实测 `10.80 μs`）；
  - `B=4 (D=4096)`：`colTile=352`（48 核 1 波，实测 `11.44 μs`）；
  - `B=8 (D=4096)`：`colTile=1024`（32 核 1 波，实测 **`9.39 μs`**，彻底消除 2 波次退化）；
  - `B=16 (D=4096)`：`colTile=2048`（48 核 1 波，实测 `12.31 μs` / MTP `14.58 μs`）。
- **Prefill / Varlen 长序列（`avgSeqLen > 8`）**：维持大列块 `colTile <= 1024`（2 KB 连续 HBM 突发）并沿时间维自适应切分 `rowSplits`，打满 48 核单波吞吐。
- **零 Workspace 契约**：`workspaces[0] = 0`，不向运行时申请任何显式或跨核 `SyncAll` 辅助空间。

###### (2) 数据分块与内存优化策略

- 基于 `platform.GetCoreMemSize(UB)` 扣除固定标量/门控工作区后，精确预算 `inQue_(2) + outQue_(2) + accBuf_ + tapBuf_ + tmpBuf_ + wTapBuf_(K) + ringBuf_(next_pow2(K)) + zeroRowBuf_` 所需字节数并预留安全余量，动态确定最大安全 `colTile`。
- **列块优先（`colTile`-major）任务序**：同一物理核连续处理多个序列时在 UB 常驻并复用已转 FP32 的 `K × colTile` 卷积权重 `wTapBuf_`，消除重复 MTE2 权重加载。
- **零 `SyncAll` 原地状态写回不变量**：
  1. 强制每段最小长度 `chunk = max(max(1, histLen), ceil(seqLen / rowSplits))`，保证所有 `splitIdx >= 1` 的起始位置 `localT0 = splitIdx * chunk >= histLen`，其前导历史行全部来自只读输入 `qkv`，**永不读取 `conv_cache[readSlot]`**；
  2. 仅 `splitIdx == 0` 读取 `conv_cache[readSlot]`，并在完成自身计算后**独占写回 `conv_cache_out[writeSlot]`**（单切分直接从 UB 环形缓冲 `ringBuf_` 写出；多切分直接从只读 `qkv[seqEnd - histLen : seqEnd]` 写出并清零多余 `cache_hist` 尾行）。
  由此在任意 `rowSplits >= 1` 与同槽原地更新（`read == write`）下均做到 **零跨核栅栏、零数据竞争、严格 `0 B` workspace**。

###### (3) TilingKey 规划策略

本算子通过 `FusedGdnConvQkvGateTilingData`（含 `colTile`、`qColTiles`/`kColTiles`/`vColTiles`、`rowSplits`、`ringCap`、`usedCores`、`computeGate` 等标量字段）由单一统一入口 `TilingKey = 0`（按模板类型 `DTYPE_QKV` 分别实例化 `BF16` / `FP16` / `FP32` 核函数）动态驱动全部 Decode / MTP / Prefill / Varlen / 空张量路径，避免多套内核二进制膨胀并保持 `aiv_icache_miss_rate == 0.0`。

###### (4) Host 侧数据检测（`InferShape` / `InferDataType` / `Tiling`）

- 校验全部 11 个输入与 6 个输出非空、精确 Rank（`qkv/conv_weight/a/b` 为 2D、`conv_cache` 为 3D、`cu_seqlens/read/write/init/a_log/dt_bias` 为 1D）。
- 校验 Dtype 一致性（主浮点张量同为 `BF16/FP16/FP32`，索引为 `INT32`，`initial_state` 为 `BOOL`，`a_log/dt_bias` 为 `FP32`）。
- 校验维度与属性合法性：`key_dim > 0`、`value_dim > 0`、`2*key_dim + value_dim == D`、`1 <= K <= 8`、`cache_col_offset >= 0`、`cache_col_offset + D <= cache_stride`、`0 <= Hv <= 1024`、`T > 0 || num_seqs > 0` 时 `cache_hist >= K - 1`（`T == 0 && num_seqs == 0` 时 `cache_hist >= 0`）。任意越界或非法参数立即返回 `ge::GRAPH_FAILED`。

##### 2. Kernel 侧设计（`op_kernel/fused_gdn_conv_qkv_gate.cpp/.h`）

- **纯向量核声明**：入口显式声明 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`，经 `msprof` 实测确认所有场景均为纯 `AI_VECTOR_CORE` 任务，消除 `MIX_AIC` 派发与核间同步开销。
- **双阶段流水执行**：
  - **Phase 1（Conv1d + SiLU + Q/K/V Split + Cache Writeback）**：使用 `inQue_`（双缓冲）预取下一 token 行，`ringBuf_`（2 的幂长度环形缓冲）维护滑动窗口，`GdnCopyInPad`/`GdnCopyOutPad`（`DataCopyPad`）原生支持任意非 32B 对齐列宽与任意 `cache_col_offset`，FP32 卷积累加与数值稳定 `SiLU` 后经 `outQue_` 直接落盘至 `q_out` / `k_out` / `v_out`；`splitIdx == 0` 在本核完成后独占写回 `conv_cache_out` 并在任务切换前插入 `MTE3 -> MTE2` 与 `V -> MTE2` 同步。
  - **Phase 2（Per-Head Gating / Zero-Fill）**：在活跃核间均分 `[0, T)`，当 `compute_gate=true` 时向量化计算数值稳定 `g_out` 与 `beta_out`；当 `compute_gate=false` 时调用 `ZeroGateAndBeta()` 对 `g_out` / `beta_out` 确定性写零，防止脏输出缓冲残留。

### 支持平台

| 支持的芯片版本 | 涉及勾选 | 说明 |
| :--- | :---: | :--- |
| **Ascend Atlas 800T A3（`ascend910_93` / `Ascend910_9382`）** | √ | 主要验证平台，已完成实机验证（CANN 9.1.0） |
| Ascend Atlas 800I/T A2（`ascend910b`） | √ | 已在 `OpDef` 与 `build_aclnn.sh` 注册支持 |
| Ascend Atlas A5（`ascend950`） | √ | 已在 `OpDef` 与 `build_aclnn.sh` 注册支持 |

### 约束

1. `1 <= K <= 8`，`0 <= Hv <= 1024`，`key_dim > 0`，`value_dim > 0`，`2 * key_dim + value_dim == D`。
2. `cache_col_offset >= 0` 且 `cache_col_offset + D <= cache_stride`；非空执行时 `cache_hist >= K - 1`。
3. 同一批次内不同序列的有效写槽索引 `conv_write_indices[s] >= 0` 须互异（允许单序列内部 `read[s] == write[s]` 原地更新，严禁多序列并发写同一槽位）。
4. `cu_seqlens` 须单调非递减且满足 `cu_seqlens[0] == 0`、`cu_seqlens[num_seqs] == T`。

---

## 验证与兼容性

### 精度与资源约束

| 项目 | 约束 | 依据 |
| :--- | :--- | :--- |
| 精度 | 66 个精度用例相对 CPU FP64 `golden.py` 满足混合容差：`BF16` (`rtol=atol=2^-7`, `matched_ratio>=0.99`, `max_abs<=max(1e-1, 32*ULP)` 且 `conv_cache_out` 精确一致)；`FP16` (`2^-8`, `max(5e-2, 32*ULP)`)；`FP32` (`2^-13`, `max(1e-2, 32*ULP)`) | CANN `opbase` 混合容差 |
| 内存 | 所有场景严格 `workspaceSize == 0 B`，无与 `qkv` 同尺度中间 HBM 缓冲，20 次循环零泄漏，双流并发无竞争，MindStudio Sanitizer 检测安全 | 接口设计约束 |

### 兼容性

新算子合入 `xLLM-AI/xllm-ops/xllm_ops/fused_gdn_conv_qkv_gate`，不修改或破坏任何已有算子接口；遵循仓库统一 ACLNN 两阶段导出与 `custom_ops` Python 绑定规范，可与仓内其他算子共存编译和同进程调用。

### Ascend Atlas 800T A3 实测结果（`Ascend910_9382`，CANN `9.1.0`）

#### 1. 精度与工程测试
- **66 个精度用例 vs FP64 `golden.py`**（16 fixed + 38 random + 12 combo，种子 `shape_seed=42, master_seed=7`）：**66/66 通过**（所有用例 `matched_ratio = 1.000000`，`conv_cache_out` 最大绝对误差 `0.0`，所有用例 **66/66 `workspace = 0 B`**）。
- **工程边界/隔离性/20x 多切分原地压测/确定性/非法输入（含 `K=1,8`、批内 `seq_len=0`、dtype 校验）**：**15/15 通过**；**补充边界测试（`compute_gate=False` 脏缓冲严格写零 + `T=0` 空缓存 `cache_hist=0`）**：**4/4 通过**。
- **独立 C++ ACLNN 校验 (`gdn_cpp_bench`)**：**5/5 通过**（全部 6 输出含 `conv_cache_out` 精确通过，所有用例 `ws = 0 B`）。
- **仓内 Pytest (`test_fused_gdn_conv_qkv_gate.py`)**：**33/33 通过**。

#### 2. 性能对比（参考实现与同机实测 `vllm-ascend`，warmup=15, iters=50）

| Case ID | 档位 | SeqLens | Dims(kd/vd/Hv) | Dtype | 参考实现(us) | 同机实测(us) | AscendC(us) | vs 参考实现 | vs 同机实测 | WS(B) | 状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dec_b1_d4096` | 核心特化档 | `[1]` | `1024/2048/16` | `bfloat16` | 260.64 | 266.11 (20k) | **10.80** (1k) | **24.12x** | **24.63x** | 0 | 通过 |
| `dec_b4_d4096` | 核心特化档 | `[1, 1, 1, 1]` | `1024/2048/16` | `bfloat16` | 305.77 | 310.67 (23k) | **11.44** (1k) | **26.73x** | **27.16x** | 0 | 通过 |
| `dec_b8_d4096` | 核心特化档 | `B=8, T=8` | `1024/2048/16` | `bfloat16` | 356.40 | 361.82 (23k) | **9.39** (1k) | **37.95x** | **38.53x** | 0 | 通过 |
| `dec_b16_d4096` | 核心特化档 | `B=16, T=16` | `1024/2048/16` | `bfloat16` | 439.43 | 445.53 (23k) | **12.31** (1k) | **35.70x** | **36.19x** | 0 | 通过 |
| `mtp_b4_w4_d4096` | 核心特化档 | `[4, 4, 4, 4]` | `1024/2048/16` | `bfloat16` | 346.32 | 356.39 (24k) | **13.32** (1k) | **26.01x** | **26.76x** | 0 | 通过 |
| `mtp_b16_w4_d4096` | 核心特化档 | `B=16, T=64` | `1024/2048/16` | `bfloat16` | 482.00 | 487.00 (24k) | **14.58** (1k) | **33.07x** | **33.41x** | 0 | 通过 |
| `prefill_b1_t256` | 通用高吞吐档 | `[256]` | `1024/2048/16` | `bfloat16` | 378.11 | 394.61 (25k) | **23.70** (1k) | **15.95x** | **16.65x** | 0 | 通过 |
| `prefill_b1_t1024` | 通用高吞吐档 | `[1024]` | `1024/2048/16` | `bfloat16` | 456.78 | 475.26 (25k) | **58.02** (1k) | **7.87x** | **8.19x** | 0 | 通过 |
| `prefill_b1_t1024_cont` | 通用高吞吐档 | `[1024]` | `1024/2048/16` | `bfloat16` | 457.59 | 474.73 (25k) | **58.12** (1k) | **7.87x** | **8.17x** | 0 | 通过 |
| `prefill_b1_t2048` | 通用高吞吐档 | `[2048]` | `1024/2048/16` | `bfloat16` | 620.30 | 651.20 (25k) | **104.28** (1k) | **5.95x** | **6.24x** | 0 | 通过 |
| `prefill_b1_t4096` | 通用高吞吐档 | `[4096]` | `1024/2048/16` | `bfloat16` | 965.21 | 1002.97 (25k) | **196.66** (1k) | **4.91x** | **5.10x** | 0 | 通过 |
| `varlen_b4_mixed` | 通用高吞吐档 | `[1, 3, 512, 1024]` | `1024/2048/16` | `bfloat16` | 1331.63 | 1362.78 (60k) | **194.82** (1k) | **6.84x** | **7.00x** | 0 | 通过 |
| `varlen_b8_t2048` | 通用高吞吐档 | `B=8, T=2048` | `1024/2048/16` | `bfloat16` | 2597.66 | 2681.33 (122k) | **282.01** (1k) | **9.21x** | **9.51x** | 0 | 通过 |
| `tp1_d8192_t1024` | 通用高吞吐档 | `[1024]` | `2048/4096/32` | `bfloat16` | 747.45 | 785.28 (25k) | **103.46** (1k) | **7.22x** | **7.59x** | 0 | 通过 |
| `stride_offset_t1024` | 通用高吞吐档 | `[1024]` | `1024/2048/16` | `bfloat16` | 482.21 | 494.04 (28k) | **57.93** (1k) | **8.32x** | **8.53x** | 0 | 通过 |
| `fp16_b1_t1024` | 通用高吞吐档 | `[1024]` | `1024/2048/16` | `float16` | 457.31 | 469.71 (25k) | **57.68** (1k) | **7.93x** | **8.14x** | 0 | 通过 |

- **核心特化档（6 组）**：vs 参考实现 **24.12x ~ 37.95x**（均值 **30.60x**）；vs 同机实测 **24.63x ~ 38.53x**（均值 **31.11x**）。
- **通用高吞吐档（10 组）**：vs 参考实现 **4.91x ~ 15.95x**（均值 **8.21x**）；vs 同机实测 **5.10x ~ 16.65x**（均值 **8.51x**）。

#### 3. `msprof` 硬件流水线剖析（`PipeUtilization`）

| 指标 | `dec_b1_d4096` (BF16) | `dec_b8_d4096` (BF16) | `prefill_b1_t1024` (BF16) |
| :--- | :---: | :---: | :---: |
| `Task Type` | `AI_VECTOR_CORE` | `AI_VECTOR_CORE` | `AI_VECTOR_CORE` |
| `Task Duration(us)` (median) | `11.061` | `9.611` | `58.531` |
| `aiv_time(us)` | `9.538` | `6.898` | `57.167` |
| `aiv_vec_ratio` | `0.038` | `0.106` | `0.743` |
| `aiv_scalar_ratio` | `0.533` | `0.606` | `0.499` |
| `aiv_mte2_ratio` | `0.513` | `0.417` | `0.287` |
| `aiv_mte3_ratio` | `0.02` | `0.031` | `0.208` |
| `aiv_icache_miss_rate` | `0.0` | `0.0` | `0.0` |

#### 4. 内存与流生命周期
- 66 个精度用例 + 16 个性能用例 + 5 个 C++ ACLNN 用例（含 Prefill/Varlen 多切分）均严格满足 **`workspaceSize == 0 B`**，无同尺度 HBM 中间缓冲。
- `prefill_b1_t4096` 峰值显存增量 `33,819,136 B`（理论 5 输出 `33,816,576 B`），20 次循环释放完全回落至调用前水平（0 字节泄漏）。
- 双独立 NPU Stream 并发各 3 次执行，**6/6 精度通过、无数据竞争**。
- **MindStudio Sanitizer（`mssanitizer --tool=memcheck`）**：实机运行 5 个代表场景、10/10 kernel launches (`dec_b1`/`dec_b16`/`mtp_b4`/`prefill_t256`/`prefill_t1024`) `No error detected.`
