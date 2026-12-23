# FusedGatedInjectGroupRmsNorm 算子设计文档

## 背景

### 应用场景

本算子面向 `xLLM-AI/xllm-ops` 算子仓，服务于面向多流超连接残差架构（Hyper-Connections / mHC、Qwen4 `GatedResidual.inject + GroupRMSNorm`）在 **Ascend Atlas 800T A3（`ascend910_93` / `Ascend910_9382`）** 上的高频高带宽受限推理热路径。

### 现有实现与优化动机

1. **常规组合路径（`torch_npu`）**：将门控残差注入与分组 RMSNorm 拆为多算子组合，须将全尺寸中间残差 `residual_out` 完整写回 HBM 后再重新读入做归一化，额外引入大量 HBM 访存与多核启动开销。
2. **开源单核融合实现（`vllm-ascend` Triton `_hc_combine_norm_kernel`）**：虽已实现单核融合，但在非 2 的幂隐藏维（如 `G = 2560 / 3072 / 3584 / 5120`）上按 `next_power_of_2(G)` 补齐产生掩码与向量计算浪费，且未针对 Atlas 800T A3 硬件 UB 容量做跨流权重常驻与异步 `output` 预取。

本设计在 **严格零显式 HBM workspace（`workspaceSize == 0 B`）** 与 **纯向量核（`KERNEL_TYPE_AIV_ONLY` / `AI_VECTOR_CORE`）** 约束下，结合异步 `outInQue_` 预取、单突发三档自适应 UB 权重驻留、两级硬件 `BlockReduceSum` 规约与超宽 `Split-D` 零 workspace 兜底，将峰值有效 HBM 带宽推至 **1551.1 GB/s**，相对 `vllm-ascend` Triton 单核实现再提速 **1.73x～2.57x（均值 2.20x）**。

### 参数定义

| 参数 | 分类 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `residual` | 输入 | 多流输入残差张量 | Tensor | `BF16`、`FP16`、`FP32` | 任意 `rank >= 2` 连续 ND，末维 `W = S * G` | `[*batch, S * G]` |
| `output` | 输入 | 待注入分支输出张量 | Tensor | 同 `residual` | 与 `residual` 前导维完全一致，广播至全部 `S` 流 | `[*batch, G]` |
| `gate` | 输入 | 每流门控缩放系数 | Tensor | 同 `residual` | 与 `residual` 前导维完全一致 | `[*batch, S]` |
| `weight` | 输入 | 分组 RMSNorm 缩放权重 | Tensor | 同 `residual` | 1D，长度严格等于 `S * G` | `[S * G]` |
| `normed` | 输出 | 分组 RMSNorm 归一化输出 | Tensor | 同 `residual` | 独立输出张量，与 `residual` 同形 | `[*batch, S * G]` |
| `residual_out` | 输出 | 门控注入后更新残差输出 | Tensor | 同 `residual` | 独立输出张量，与 `residual` 同形 | `[*batch, S * G]` |
| `epsilon` | 可选属性 | RMSNorm 数值稳定项 | `float` / ACLNN `double` | 标量浮点 | 默认 `1e-6`，Host 侧严格校验 `epsilon > 0 && isfinite(epsilon)` | 标量 |
| `add_gamma_offset` | 可选属性 | 是否采用 `1.0 + weight` 偏移 | `bool` | `bool` | 默认 `true`；`false` 时直接使用 `weight` | 标量 |

### 算子功能

单次 ACLNN 调用对任意 `>= 2D` 前导维展平后的每个 token $t \in [0, T)$ 与每条残差流 $s \in [0, S)$ 并行执行门控残差注入并写出 `residual_out`，同时在片上 FP32 寄存器/UB 内直接完成该组 $G$ 维向量的 RMSNorm 规约与权重调制，写出独立张量 `normed`，输入张量全程只读不可变。

---

## 设计

### 接口与数学定义

#### 数学公式

将任意 `>= 2D` 前导维展平为 $T = \prod \mathrm{batch}$，对每个 $t \in [0, T)$、$s \in [0, S)$、$d \in [0, G)$：

$$
r[t, s, d] = \mathrm{fp32}(\mathrm{residual}[t, s, d]) + \mathrm{fp32}(\mathrm{gate}[t, s]) \cdot \mathrm{fp32}(\mathrm{output}[t, d])
$$

$$
\mathrm{residual\_out}[t, s, d] = \mathrm{cast}_T\!\left(r[t, s, d]\right)
$$

$$
\mathrm{inv\_rms}[t, s] = \frac{1}{\sqrt{\frac{1}{G}\sum_{d=0}^{G-1} r[t, s, d]^2 + \epsilon}}, \qquad
\gamma_{\text{eff}}[s, d] = \begin{cases}
1.0 + \mathrm{fp32}(\mathrm{weight}[s, d]), & \mathrm{add\_gamma\_offset}=\mathrm{True} \\
\mathrm{fp32}(\mathrm{weight}[s, d]), & \mathrm{add\_gamma\_offset}=\mathrm{False}
\end{cases}
$$

$$
\mathrm{normed}[t, s, d] = \mathrm{cast}_T\!\left(r[t, s, d] \cdot \mathrm{inv\_rms}[t, s] \cdot \gamma_{\text{eff}}[s, d]\right)
$$

#### 支持数据类型

- `residual`、`output`、`gate`、`weight`、`normed`、`residual_out` 均支持 `BFLOAT16`、`FLOAT16`、`FLOAT32`（同次调用 dtype 须一致）。

#### 支持形状

- 任意 `rank >= 2` 连续 ND（2D `[T, S*G]`、3D `[B, S_len, S*G]`、4D 等）；
- `num_streams (S) >= 1`（实测覆盖 `{1, 2, 4, 8}`）、`group_size (G) >= 1`（支持非 2 的幂维 `2560/3072/3584/5120`、非对齐尾部 `195/333` 及超宽 `8192+`）；
- 支持空批次 `T = 0`（Host 安全短路返回，零越界）。

### 实现

#### 实现方案

##### 1. Host 侧设计（`op_host/fused_gated_inject_group_rms_norm_*.cpp/.h`）

###### (1) 分核策略

- 将总工作量展平为 `totalGroups = T * S`，依据 `platform.GetCoreNumAiv()`（Atlas 800T A3 为 `48` 核）优先满核均分：`baseGroupsPerCore = totalGroups / usedCores`，余数 `extraGroups = totalGroups % usedCores` 分配给前 `extraGroups` 个核，每核处理连续组区间以最大化相邻流的 `output[t, :]` 片上复用。
- 当 `totalGroups == 0` 时设置 `blockDim = 1` 与 `TILING_KEY_SINGLE_PASS_SB`，安全空返且 `workspace = 0 B`。

###### (2) 数据分块、三档 UB 权重驻留与内存优化策略

- 通过 `platform.GetCoreMemSize(UB)` 获取单核 UB 容量，精确扣除固定缓冲开销 `fixedUbBytes = 512 * elemBytes + 512 * 4 + 2560` 与 `8 KB` 安全余量得到 `availUb`。
- 根据 `maxGroupsPerCore > numStreams` 判断权重是否值得驻留，结合 `alignedGroupSize` 动态选择三档权重模式：
  1. `WEIGHT_MODE_PINNED_FP32`（值 `2`）：UB 足够时在 Prologue 以**单次连续突发**加载全部 `S` 流权重并一次性升至 FP32、预折叠 `+1.0` 偏移，主循环零权重 MTE2、零 Cast/Adds；
  2. `WEIGHT_MODE_PINNED_RAW`（值 `1`）：UB 不足 FP32 完整驻留时常驻原始 `BF16/FP16` 权重，仍消除全部重复 HBM 权重读；
  3. `WEIGHT_MODE_STREAM`（值 `0`）：超宽维度或极低复用场景按组流式加载权重。
- 所有路径均显式设置 `workspaces[0] = 0`（严格零额外 HBM workspace）。

###### (3) TilingKey 规划策略

| TilingKey 常量 | 值 | 适用条件与执行方案 |
| :--- | :---: | :--- |
| `TILING_KEY_SINGLE_PASS_DB` | `1` | UB 容纳单行双缓冲（含异步 `outInQue_` 预取下一 token `output[t+1]`），主热路径，MTE2/Vector/MTE3 高度重叠 |
| `TILING_KEY_SINGLE_PASS_SB` | `2` | UB 仅容纳单缓冲（及 `totalGroups == 0` 空返路径），保持单遍零回读 |
| `TILING_KEY_SPLIT_D` | `3` | 单行超过 UB 上限（如 `G = 8192+`），按 `ubCols`（64 对齐、最大 4096）分块两遍流式执行，**无需全局 workspace** 且与 `SinglePass` 精度完全等价 |

###### (4) Host 侧数据检测（`InferShape` / `InferDataType` / `Tiling`）

- 校验 4 个输入与 2 个输出指针非空、Rank 关系（`residual/output/gate` 同秩且 `>= 2`，`weight` 为 1D）、前导维逐维一致且非负、`groupSize > 0`、`numStreams > 0`、`width == numStreams * groupSize`、`weightLen == width`。
- 校验 4 个输入 dtype 完全一致且属于 `{FP16, BF16, FP32}`。
- 校验属性 `epsilon` 严格满足 `epsilon > 0.0f && std::isfinite(epsilon)`（拦截 `0`、负数、`NaN`、`Inf`）。非法入参统一返回 `ge::GRAPH_FAILED`。

##### 2. Kernel 侧设计（`op_kernel/fused_gated_inject_group_rms_norm.cpp/.h`）

- **纯向量核形态**：显式声明 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`，编译为纯 `AI_VECTOR_CORE` 内核。
- **跨流 `output` 异步预取 + 批量 `gate` 加载**：独立 `outInQue_` 队列在处理 token `t` 的多条流时后台预取 `output[t+1, :]`，消除逐 token 访存气泡并在 UB 仅转 FP32 一次 `output[t, :]`；`gate` 按 512 组批量读取并转换。
- **两级硬件 `BlockReduceSum` 规约（`ReduceSumFast`）**：按精确 `groupSize` 执行 `BlockReduceSum -> WholeReduceSum` 规约（非对齐尾段先精确折叠再规约，杜绝尾字节污染并将每组 `PipeBarrier` 从 10 处压至 3 处）；对齐行用高速 `DataCopy`，非 32B 对齐行自动切换 `DataCopyPad`。
- **超宽 `Split-D` 精度无损两遍路径**：Pass 1 按 `ubCols` 块计算 FP32 `r` 直写 `residual_out` 并累加 `sumSq` 求 `inv_rms`；Pass 2 基于已得 `inv_rms` 分块重算 FP32 `r` 并乘 `inv_rms * gamma_eff` 写出 `normed`（避免回读低精度 `residual_out` 引入二次舍入误差），全程严格 `0 B` workspace。

### 支持平台

| 支持的芯片版本 | 涉及勾选 | 说明 |
| :--- | :---: | :--- |
| **Ascend Atlas 800T A3（`ascend910_93` / `Ascend910_9382`）** | √ | 主要验证平台，已完成实机验证（CANN 9.1.0） |
| Ascend Atlas 800I/T A2（`ascend910b`） | √ | 已在 `OpDef` 与 `build_aclnn.sh` 注册支持 |
| Ascend Atlas A5（`ascend950`） | √ | 已在 `OpDef` 与 `build_aclnn.sh` 注册支持 |

### 约束

1. `residual`、`output`、`gate` 须为连续 ND 张量，Rank 一致且 `>= 2`，前导维完全一致，不支持前导维隐式广播。
2. `group_size > 0`、`num_streams > 0`、`residual.shape[-1] == num_streams * group_size == weight.shape[0]`。
3. `epsilon` 须严格大于 `0` 且为有限浮点数；`normed` 与 `residual_out` 为独立输出，不覆写任何输入张量。

---

## 验证与兼容性

### 精度与资源约束

| 项目 | 约束 | 依据 |
| :--- | :--- | :--- |
| 精度 | 66 个精度用例双输出相对 CPU FP64 `golden.py` 满足生态混合容差：`BF16` (`2^-7`, `>=0.99`, `max(1e-1, 32*ULP)`)、`FP16` (`2^-8`, `max(5e-2, 32*ULP)`)、`FP32` (`2^-13`, `max(1e-2, 32*ULP)`) | CANN `opbase` 混合容差 |
| 内存 | 所有场景（含 `G=8192` Split-D）严格 `workspaceSize == 0 B`，零额外 HBM 中间缓冲，20 次循环零泄漏，双流并发无竞争，MindStudio Sanitizer 检测安全 | 接口设计约束 |

### 兼容性

新算子合入 `xLLM-AI/xllm-ops/xllm_ops/fused_gated_inject_group_rms_norm`，不修改或破坏任何已有算子接口；遵循仓库统一 ACLNN 两阶段导出与 `custom_ops` Python 绑定规范，与仓内既有算子完全兼容。

### Ascend Atlas 800T A3 实测结果（`Ascend910_9382`，CANN `9.1.0`）

#### 1. 精度与工程测试
- **66 个精度用例 vs FP64 `golden.py`**（16 fixed + 38 random + 12 combo，种子 `shape_seed=42, master_seed=7`）：**66/66 通过**（双输出匹配率 `100.00%`，所有用例 `workspace = 0 B`）。
- **工程不可变性/边界/确定性/非法输入（含 4D 张量、`Split-D` 5x 确定性、`epsilon <= 0 / NaN / Inf`）**：**14/14 通过**。
- **独立 C++ ACLNN 测试 (`rms_cpp_bench`)**：**5/5 通过**（所有用例 `workspace = 0 B`）；仓内 `pytest`：**27/27 通过**。

#### 2. 性能对比（参考实现与同机实测，warmup=15, iters=50）

| Case ID | T | S | G | Dtype | 参考 torch (us) | 参考 vllm (us) | 同机 torch (us) | 同机 vllm (us) | AscendC (us) | 带宽 (GB/s) | vs torch (参考/同机) | vs vllm (参考/同机) | WS (B) | 状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `prefill_t256_h4_g2560` | `256` | `4` | `2560` | `bfloat16` | 176.03 | 44.55 | 153.77 | 40.03 | **20.59** | 828.8 | **8.55x** / 7.47x | **2.16x** / 1.94x | 0 | 通过 |
| `prefill_t512_h4_g2560` | `512` | `4` | `2560` | `bfloat16` | 226.12 | 69.24 | 220.16 | 69.49 | **33.28** | 1024.7 | **6.79x** / 6.62x | **2.08x** / 2.09x | 0 | 通过 |
| `prefill_t1024_h4_g2560` | `1024` | `4` | `2560` | `bfloat16` | 445.24 | 133.99 | 354.22 | 133.78 | **58.95** | 1156.7 | **7.55x** / 6.01x | **2.27x** / 2.27x | 0 | 通过 |
| `prefill_t2048_h4_g2560` | `2048` | `4` | `2560` | `bfloat16` | 921.57 | 257.99 | 759.05 | 257.83 | **110.89** | 1229.7 | **8.31x** / 6.85x | **2.33x** / 2.33x | 0 | 通过 |
| `prefill_t3072_h4_g2560` | `3072` | `4` | `2560` | `bfloat16` | 1645.38 | 416.73 | 1348.82 | 410.67 | **162.24** | 1260.6 | **10.14x** / 8.31x | **2.57x** / 2.53x | 0 | 通过 |
| `prefill_t4096_h4_g2560` | `4096` | `4` | `2560` | `bfloat16` | 2455.01 | 583.60 | 2059.20 | 596.72 | **227.57** | 1198.3 | **10.79x** / 9.05x | **2.56x** / 2.62x | 0 | 通过 |
| `stream2_t512_g2560` | `512` | `2` | `2560` | `bfloat16` | 166.38 | 38.59 | 154.72 | 38.95 | **20.85** | 880.7 | **7.98x** / 7.42x | **1.85x** / 1.87x | 0 | 通过 |
| `stream2_t2048_g2560` | `2048` | `2` | `2560` | `bfloat16` | 366.31 | 138.26 | 367.51 | 138.74 | **60.75** | 1208.6 | **6.03x** / 6.05x | **2.28x** / 2.28x | 0 | 通过 |
| `stream8_t256_g2560` | `256` | `8` | `2560` | `bfloat16` | 218.05 | 74.07 | 214.88 | 74.75 | **33.38** | 982.9 | **6.53x** / 6.44x | **2.22x** / 2.24x | 0 | 通过 |
| `stream8_t1024_g2560` | `1024` | `8` | `2560` | `bfloat16` | 717.91 | 260.78 | 689.43 | 260.76 | **109.01** | 1202.9 | **6.59x** / 6.32x | **2.39x** / 2.39x | 0 | 通过 |
| `dim3072_t1024_h4` | `1024` | `4` | `3072` | `bfloat16` | 453.18 | 134.48 | 396.85 | 135.02 | **63.46** | 1289.4 | **7.14x** / 6.25x | **2.12x** / 2.13x | 0 | 通过 |
| `dim3584_t1024_h4` | `1024` | `4` | `3584` | `bfloat16` | 606.72 | 135.26 | 457.74 | 135.71 | **66.17** | 1442.5 | **9.17x** / 6.92x | **2.04x** / 2.05x | 0 | 通过 |
| `dim4096_t1024_h4` | `1024` | `4` | `4096` | `bfloat16` | 699.47 | 121.64 | 521.20 | 121.58 | **70.33** | 1551.1 | **9.94x** / 7.41x | **1.73x** / 1.73x | 0 | 通过 |
| `dim5120_t512_h4` | `512` | `4` | `5120` | `bfloat16` | 432.84 | 103.86 | 395.53 | 104.18 | **48.31** | 1411.6 | **8.96x** / 8.19x | **2.15x** / 2.16x | 0 | 通过 |
| `fp16_t512_h4_g2560` | `512` | `4` | `2560` | `float16` | 228.38 | 66.39 | 205.17 | 66.66 | **32.08** | 1063.1 | **7.12x** / 6.40x | **2.07x** / 2.08x | 0 | 通过 |
| `fp16_t2048_h4_g2560` | `2048` | `4` | `2560` | `float16` | 880.17 | 246.38 | 764.71 | 247.03 | **105.69** | 1290.1 | **8.33x** / 7.24x | **2.33x** / 2.34x | 0 | 通过 |

- **vs `torch_npu`**：vs 参考实现 **6.03x ~ 10.79x**（均值 **8.12x**）；vs 同机实测 **6.01x ~ 9.05x**（均值 **7.06x**）。
- **vs `vllm-ascend` Triton**：vs 参考实现 **1.73x ~ 2.57x**（均值 **2.20x**）；vs 同机实测 **1.73x ~ 2.62x**（均值 **2.19x**）。

#### 3. `msprof` 硬件流水线剖析（`PipeUtilization`）

| 指标 | `prefill_t1024_h4_g2560` (BF16) | `prefill_t4096_h4_g2560` (BF16) |
| :--- | :---: | :---: |
| `Task Type` | `AI_VECTOR_CORE` | `AI_VECTOR_CORE` |
| `Task Duration(us)` (median) | `59.411` | `233.035` |
| `aiv_time(us)` | `57.411` | `227.57` |
| `aiv_vec_ratio` | `0.724` | `0.726` |
| `aiv_scalar_ratio` | `0.597` | `0.575` |
| `aiv_mte2_ratio` | `0.292` | `0.803` |
| `aiv_mte3_ratio` | `0.449` | `0.463` |
| `aiv_icache_miss_rate` | `0.0` | `0.0` |

#### 4. 内存与流生命周期
- 66 个精度用例 + 16 个性能用例 + 5 个 C++ ACLNN 用例（含 `G=8192` Split-D）严格满足 **`workspaceSize == 0 B`**。
- `prefill_t4096_h4_g2560` 峰值显存增量 `167,773,184 B`（理论双输出 `167,772,160 B`），20 次循环释放完全归零（零泄漏）。
- 双独立 NPU Stream 并发各 3 次执行，**6/6 精度通过、无数据竞争**。
- **MindStudio Sanitizer（`mssanitizer --tool=memcheck`）**：实机运行 5 个代表场景、10/10 kernel launches (`decode_t1`/`unaligned_g195`/`prefill_t256`/`prefill_t1024` [`SINGLE_PASS_DB`] 及 `wide_g8192` [`SPLIT_D`]) `No error detected.`
