# FusedGatedInjectGroupRmsNorm 算子设计文档（Ascend Atlas 800T A3）

# 需求背景（required）

## 需求来源

本设计文档对应 2026 年昇腾 CANN 社区算子开发任务 **FusedGatedInjectGroupRmsNorm（Ascend Atlas 800T A3）**，目标合入代码仓为 [`xLLM-AI/xllm-ops`](https://github.com/xLLM-AI/xllm-ops/tree/main/xllm_ops)（`main` 分支，目标目录 `xllm_ops/fused_gated_inject_group_rms_norm`）。

- **任务书依据**：《FusedGatedInjectGroupRmsNorm 算子开发任务书 · Ascend Atlas 800T A3》
- **数值验收唯一真源**：随任务下发的 CPU PyTorch `float64` 参考实现 `golden.py`（`gated_inject_group_rms_norm_reference` / `calc_reference_float64` / `calc_expect_func`）
- **输入规格与用例基线**：随任务下发的 `op.json`、`case.json`、`generate_data.py`（66 条全量精度用例，含 16 条固定性能用例）
- **精度标准依据**：[CANN 算子生态混合容差精度标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)
- **工程模式**：Ascend C Kernel + ACLNN 算子工程化开发（严格遵循 `xLLM-AI/xllm-ops` `main` 分支目录结构与 CMake 自动发现体系）

## 背景介绍

### 算子定位与生产痛点

在 Qwen4 及其他采用多流超连接（Hyper-Connections / mHC）残差架构的大语言模型（Transformer / MoE 主干网络）线上推理部署中，每层主干子层（Attention / FFN / MoE）输出后均需高频执行“子层输出向 $H$ 路并行残差流的标量门控注入 + 逐流独立分组 RMSNorm 归一化”。典型线上配置为流数 `num_streams` $H \in \{2, 4, 8\}$、单流隐藏维 `group_size` $G \in \{1024, 2048, 2560, 3072, 3584, 4096, 5120\}$（残差拼接总宽度 $W = H \cdot G$），完整覆盖 **PD 分离高并发 Decode、MTP 投机校验及 256～4096 长度 Prefill** 全场景。

该路径位于每层必经的极高带宽受限（Memory-bound）关键热路径上，单步推理串联调用数十次，直接决定在线服务的 **TTFT、TPOT 与单机并发吞吐上限**。生产落地面临三层递进挑战：

1. **常规多算子组合路径（`torch_npu` 基线）的巨额 HBM 带宽放大与调度开销**：拆分为 `reshape` / `mul` / `add` / `square` / `mean` / `rsqrt` / `mul` 等十余个独立小核函数执行时，完整多流残差张量 `[T, H*G]` 需反复读写 HBM，并触发大量内核启动与同步开销，实测有效带宽仅约 `110～200 GB/s`。
2. **在强社区单核融合基线（`vllm-ascend` 基线）上进一步逼近硬件带宽天花板的高难度**：`vllm-ascend` 已实现单核融合并相对 `torch_npu` 取得约 `2.7×～5.8×` 加速，但经对任务书 §3.3 全部 16 条公开基线数据的 Roofline 反推可见：
   - 在 2 的幂维 `group_size = 4096`（`dim4096_t1024_h4`）上，`vllm-ascend` 已达 `896.9 GB/s`（`121.64 μs`）；
   - 而在 Qwen4 广泛采用的非 2 的幂隐藏维（`2560` / `3072` / `3584` / `5120`）上，编译型融合核按 `next_power_of_2(group_size)` 向上补齐（例如 `2560 → 4096`、`5120 → 8192`），导致高达 **12.5%～37.5%** 的向量通道、UB 容量与掩码访存浪费，有效带宽跌至 `383～706 GB/s`；
   - 若按 `(token, stream)` 独立并行而不跨流复用 `output[t]`，每 Token 的子层输出 `output[t]` 被重复从 HBM 读取 $H$ 次，造成 **19%～22%** 的额外 HBM 流量放大与 $(H-1)\times$ 冗余类型转换开销。
   - 任务要求相对 `vllm-ascend` 单核对单核再提速 **逐项 $\ge 1.50\times$、均值 $\ge 1.80\times$**，其中最严苛用例 `dim4096_t1024_h4` 需将耗时压缩至 $\le 81.09\,\mu\text{s}$，对应有效 HBM 带宽须达到 **$\ge 1345\,\text{GB/s}$**，属于直逼 Atlas 800T A3 硬件 HBM 物理带宽上限的极限优化工程。
3. **全量程无性能断崖与严格零 Workspace 约束**：同一算子接口须同时支持单 Token Decode / MTP 小批次、长序列 4096 Prefill、非 32B 对齐尾部维度（如 `group_size = 195`）及超宽隐藏维（如 `group_size = 8192`），且严格保证 **运行期零额外 HBM workspace（`workspaceSize == 0`）**，不得在 HBM 物化任何与 `residual` 同尺度的临时缓冲。

### 与双基线及仓内现状核查

经核查目标仓 `xLLM-AI/xllm-ops`（`main` 分支）现状：

- 仓库在 `xllm_ops/` 下已包含 `ada_rms_norm`、`add_gamma_add_rms_norm`、`gamma_add_rms_norm`、`rms_norm_channels` 等归一化算子，**尚未包含 `fused_gated_inject_group_rms_norm` 目录**，本任务属于全新算子新增。
- 仓库顶层 `xllm_ops/CMakeLists.txt` 通过 `op_add_subdirectory(OP_LIST OP_DIR_LIST)` 自动扫描并注册 `xllm_ops/<op_name>/op_host`，使用统一的 CANN `opbuild` / ACLNN 自定义 OPP 包构建体系（入口为根目录 `build.sh -c ascend910_93` 或按算子增量构建 `-n fused_gated_inject_group_rms_norm`）。
- 本算子采用与 `xllm_ops/ada_rms_norm`、`xllm_ops/add_gamma_add_rms_norm` 一致的工程结构，面向 `Ascend910_93`（Atlas 800T A3，`DAV_2201` / `dav-c220`）深度特化，同时在 `OpDef` 中配置兼容的 `ascend910_93` / `ascend910b` 目标。

### 设计阶段范围声明

本窗口仅完成算子方案设计与设计文档编写（不连接 NPU 实机、不修改代码仓）。文中引用的双基线耗时均为任务书 §3.3 公开基线数据，理论延迟上限与目标带宽均为 Roofline 预算模型推导值，**非本算子 NPU 实测结果**。

---

# 需求分析（required）

## 需求描述

在 `xLLM-AI/xllm-ops` 仓 `xllm_ops/fused_gated_inject_group_rms_norm` 目录下，采用 Ascend C 与 ACLNN 工程化模式实现 `FusedGatedInjectGroupRmsNorm` 融合算子：在单次 AI Core 核函数调用与严格零额外 HBM workspace（`workspaceSize == 0`）约束下，完成输入 `residual`、`output`、`gate` 的逐流门控注入（输出 `residual_out`）以及逐流独立分组 RMSNorm 仿射变换（输出 `normed`）。

### 1. ACLNN 公开接口（逐字对齐任务书 §2.3）

```cpp
aclnnStatus aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize(
    const aclTensor *residual,
    const aclTensor *output,
    const aclTensor *gate,
    const aclTensor *weight,
    double epsilon,
    bool addGammaOffset,
    const aclTensor *normedOut,
    const aclTensor *residualOutOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnFusedGatedInjectGroupRmsNorm(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

### 2. 参数、属性与输出规格（对齐任务书 §2.4 与 `op.json`）

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 支持 dtype | 数据排布 | 维度 (shape) | 值域与约束 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `residual` | 输入（required） | 多流拼接的残差状态张量 | Tensor | `BFLOAT16` / `FLOAT16` / `FLOAT32` | `ND` | `[..., H * G]`（`rank >= 2`） | 连续（非连续经 `AutoContiguous` 适配）；末维 `W == H * G` |
| `output` | 输入（required） | 待注入各残差流的子层输出张量 | Tensor | 与 `residual` 一致 | `ND` | `[..., G]`（`rank >= 2`） | 前导维与 `residual` 完全一致，`G > 0` |
| `gate` | 输入（required） | 逐 Token 逐流标量门控系数张量 | Tensor | 与 `residual` 一致 | `ND` | `[..., H]`（`rank >= 2`） | 前导维与 `residual` 完全一致，`H > 0` |
| `weight` | 输入（required） | 逐流逐通道归一化仿射权重 | Tensor | 与 `residual` 一致 | `ND` | `[H * G]`（严格 1D） | 长度等于 `residual` 末维 `W` |
| `epsilon` | 属性（optional，默认 `1e-6`） | RMSNorm 防除零平滑项 | Scalar (`double` / `float`) | `FLOAT64`（kernel 内转 FP32） | `-` | 标量 | 必须为有限正数（`> 0` 且非 `NaN`/`Inf`） |
| `add_gamma_offset` | 属性（optional，默认 `true`） | 仿射偏移模式开关 | Scalar (`bool`) | `BOOL` | `-` | 标量 | `true` 时使用 `weight + 1.0`；`false` 时使用 `weight` |
| `normed`（L2: `normedOut`） | 输出（required，独立分配） | 逐流分组归一化输出 | Tensor | 与 `residual` 一致 | `ND` | 与 `residual` 完全一致 | 独立显存，不与输入别名或重叠 |
| `residual_out`（L2: `residualOutOut`） | 输出（required，独立分配） | 门控更新后的多流残差输出 | Tensor | 与 `residual` 一致 | `ND` | 与 `residual` 完全一致 | 独立显存，不与输入别名或重叠 |

## 需求拆解

1. **多精度统一支持与 FP32 内部计算域**：支持 `BFLOAT16`、`FLOAT16`、`FLOAT32` 三种输入/输出统一 dtype；内部门控注入乘加、平方求和归约、倒数平方根计算及仿射缩放全部在 FP32 精度域完成，再舍入回目标 dtype。
2. **动态 Shape / 动态 Rank 全覆盖**：开启 `DynamicShapeSupportFlag=true` 与 `DynamicRankSupportFlag=true`，支持任意 `rank >= 2`（如 2D `[T, H*G]`、3D `[B, S, H*G]` 及更高维），自动将前导维度展平为 `num_tokens = prod(leading_shape)` 统一调度。
3. **全量程维度与边界适配**：
   - 覆盖 `num_streams` $H \ge 1$（典型 `1/2/4/8`）与任意正整数 `group_size` $G > 0$（含非 32B 对齐尾部如 `195`、非 2 的幂主流隐藏维 `2560/3072/3584/5120`、2 的幂 `4096` 以及超宽隐藏维 `8192` 及以上）；
   - 支持 `add_gamma_offset = true` 与 `false` 两种仿射模式；
   - 支持 `num_tokens == 0` 的空张量输入，直接成功返回、不启动 AI Core kernel；
   - 拒绝非法输入（空指针、`rank < 2`、`weight` 非 1D、前导维不等、`W != H * G`、dtype 不一致、`epsilon <= 0` 或非有限值、0 维张量）。
4. **严格零额外 HBM Workspace**：`GetWorkspaceSize` 在连续 ND 路径及空张量路径均返回 `0`（`SetWorkspaceSizes({0})`），算子全路径（包括超宽 `group_size` 分块路径）严禁在 HBM 分配任何临时缓冲。
5. **极限性能双基线达标（Ascend Atlas 800T A3）**：
   - 相对 `torch_npu` 常规组合路径基线：16 条固定用例 **逐项 $\ge 4.5\times$ 且均值 $\ge 6.0\times$**；
   - 相对 `vllm-ascend` 社区单核融合基线：16 条固定用例 **逐项 $\ge 1.50\times$ 且均值 $\ge 1.80\times$**；
   - 覆盖单 Token Decode / MTP 小批次至 4096 Prefill 及 8192 超宽维全量程无性能断崖。
6. **精度 100% 达标与确定性**：66 条全量用例（16 固定 + 38 随机 + 12 组合边界）在 `normed` 和 `residual_out` 两个输出上 100% 满足 CANN 生态混合容差标准，重复执行结果完全确定。
7. **完整工程化交付**：符合 `xLLM-AI/xllm-ops` `main` 规范的算子源码、CMake 注册、ACLNN 封装、README、单测与调用示例，以及任务书 §4 规定的 `task_submission` 自验交付件。

---

# 详细设计（required）

## 算子分析

### 数学公式

将输入前导维度展平为总 Token 数 $T = \prod_{i=0}^{\text{rank}-2} \text{shape}[i]$，令流数 $H = \text{gate.shape}[-1]$、单流通道数 $G = \text{output.shape}[-1]$、拼接总宽 $W = H \cdot G = \text{residual.shape}[-1]$。

逻辑重塑视图如下（不发生任何物理转置或内存拷贝）：
- `residual` $\to \mathbf{R} \in \mathbb{T}^{T \times H \times G}$
- `output` $\to \mathbf{O} \in \mathbb{T}^{T \times 1 \times G}$
- `gate` $\to \mathbf{A} \in \mathbb{T}^{T \times H \times 1}$
- `weight` $\to \mathbf{W} \in \mathbb{T}^{1 \times H \times G}$

对每个 Token $t \in [0, T)$、每路残差流 $h \in [0, H)$、每个通道 $g \in [0, G)$，严格对齐 `golden.py` 定义如下计算步骤（所有内部计算均提升至 FP32）：

1. **FP32 精度提升**：
   $$r_{t,h,g} = \text{fp32}(R_{t,h,g}), \quad o_{t,g} = \text{fp32}(O_{t,g}), \quad \alpha_{t,h} = \text{fp32}(A_{t,h}), \quad w_{h,g} = \text{fp32}(W_{h,g})$$
2. **门控残差注入与 `residual_out` 写出**：
   $$c_{t,h,g} = r_{t,h,g} + \alpha_{t,h} \cdot o_{t,g}$$
   $$\text{residual\_out}_{t,h,g} = \text{cast}_{\mathbb{T}}(c_{t,h,g})$$
3. **逐流独立 RMS 统计量计算（归约轴为单流内通道维 $g \in [0, G)$）**：
   $$\mu^2_{t,h} = \frac{1}{G}\sum_{g=0}^{G-1} c_{t,h,g}^2, \qquad \text{inv\_rms}_{t,h} = \frac{1}{\sqrt{\mu^2_{t,h} + \epsilon}}$$
4. **可选偏移仿射缩放与 `normed` 写出**：
   $$\gamma_{h,g} = \begin{cases} w_{h,g} + 1.0, & \text{if } \text{add\_gamma\_offset} = \text{true} \\ w_{h,g}, & \text{if } \text{add\_gamma\_offset} = \text{false} \end{cases}$$
   $$\text{normed}_{t,h,g} = \text{cast}_{\mathbb{T}}\!\left((c_{t,h,g} \cdot \text{inv\_rms}_{t,h}) \cdot \gamma_{h,g}\right)$$

> **数值稳定性与求值顺序对齐**：
> - `normed` 严格按 `(c * inv_rms) * gamma` 从左至右结合计算，与 `golden.py`（`combined * inv_rms * gamma`）完全一致，可避免大值 `c` 与 `gamma` 先乘导致中间溢出；
> - `1.0f / G` 作为 `invGroupSize` 在 Host 侧以 FP64 计算后转为 FP32 随 Tiling 下发，Kernel 内执行 `sumSq * invGroupSize + eps`，消除每次归约的除法指令；
> - `inv_rms = 1.0f / sqrtf(meanSq + eps)` 在标量单元以完整 IEEE-754 FP32 精度求值（避免近似向量 `Rsqrt` 在 FP32 用例下引入 ULP 偏大误差）；
> - 针对近零残差边界（如 `comb_*_rank3_s8_near0` 中 `gate_scale = 0.0, residual_scale = 1e-3, eps = 1e-5`），`meanSq + eps` 严格受正数 `eps` 托底，杜绝除零与 `NaN`。

### 支持数据类型

- 输入 `residual`、`output`、`gate`、`weight` 与输出 `normed`、`residual_out` 统一支持：`BFLOAT16`、`FLOAT16`、`FLOAT32`，且 6 个张量的 dtype 必须完全一致。
- 属性 `epsilon` 在 ACLNN L2 接口为 `double`（OpDef 属性为 `float`），Kernel 内以 FP32 参与计算；`add_gamma_offset` 为 `bool`。
- 类型转换链（严格对齐 Ascend C `Cast` 硬件矩阵）：
  - `BF16` / `FP16` $\to$ `FP32`：`Cast<float, T>(..., RoundMode::CAST_NONE, count)`（无损升精度）；
  - `FP32` $\to$ `BF16` / `FP16`：`Cast<T, float>(..., RoundMode::CAST_RINT, count)`（向最近偶数舍入，与 PyTorch/IEEE-754 默认舍入对齐）；
  - `FP32` 路径通过编译期 `if constexpr (std::is_same_v<T, float>)` 完全跳过所有 `Cast` 指令与独立转换缓冲。

### 支持形状

- 支持任意 `rank >= 2` 的动态维度张量：
  - `residual` / `normed` / `residual_out`：`[d_0, d_1, ..., d_{k-1}, H * G]`
  - `output`：`[d_0, d_1, ..., d_{k-1}, G]`
  - `gate`：`[d_0, d_1, ..., d_{k-1}, H]`
  - `weight`：`[H * G]`（严格 1D）
- 不支持一般 NumPy 广播；语义上 `output` 沿流维 $H$ 自动复用，`gate` 沿通道维 $G$ 自动标量广播，`weight` 沿 Token 维 $T$ 自动复用。
- 支持空张量（任一前导维为 `0`，即 `num_tokens == 0`，且 `H > 0, G > 0`），直接成功返回且不启动 AI Core kernel；不支持 0 维张量。
- 物理内存布局：性能主路径要求连续 `ND` 排布；非连续张量通过 `OpDef` 的 `.AutoContiguous()` 在框架入口自动转连续。

### 性能 Roofline 与带宽瓶颈量化分析

单次算子调用的**理论最小算法 HBM 读写总量**（不计重复读取与冗余中间写回）为：

$$B_{\text{min}} = \bigl(\underbrace{T \cdot H \cdot G}_{\text{read residual}} + \underbrace{T \cdot G}_{\text{read output}} + \underbrace{T \cdot H}_{\text{read gate}} + \underbrace{H \cdot G}_{\text{read weight}} + \underbrace{T \cdot H \cdot G}_{\text{write residual\_out}} + \underbrace{T \cdot H \cdot G}_{\text{write normed}}\bigr) \cdot s$$

其中 $s = \text{sizeof}(T)$（BF16/FP16 为 2B，FP32 为 4B），渐近字节数为 $(3 + 1/H) \cdot T \cdot H \cdot G \cdot s$。

若算术强度以每元素计（每输出元素约 6～8 FLOPs 对应 6.5～7 B HBM 流量），**算术强度 $I \approx 1.0\text{ FLOP/Byte}$**，远低于 Atlas 800T A3 向量单元的 Roofline 拐点，属于**极度 Memory-bound 算子**。基于任务书 §3.3 公开的 16 条固定性能用例，计算精确算法流量、`vllm-ascend` 基线有效带宽及双基线最严耗时上限如下（均为理论推导预算，非 NPU 实测数据）：

| 用例名 | 形状 `(T, H, G)` & dtype | 最小 HBM 流量 (MiB) | `torch_npu` 公开基线 (μs) | `vllm-ascend` 公开基线 (μs) | `vllm-ascend` 有效带宽 (GB/s) | 双基线最严耗时上限 (μs) | 达标所需有效带宽 (GB/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `prefill_t256_h4_g2560` | `(256, 4, 2560)` BF16 | 16.27 | 176.03 | 44.55 | 383.0 | 29.70 (`1.5× vllm`) | 574.5 |
| `prefill_t512_h4_g2560` | `(512, 4, 2560)` BF16 | 32.52 | 226.12 | 69.24 | 492.5 | 46.16 (`1.5× vllm`) | 738.8 |
| `prefill_t1024_h4_g2560` | `(1024, 4, 2560)` BF16 | 65.03 | 445.24 | 133.99 | 508.9 | 89.33 (`1.5× vllm`) | 763.3 |
| `prefill_t2048_h4_g2560` | `(2048, 4, 2560)` BF16 | 130.04 | 921.57 | 257.99 | 528.5 | 171.99 (`1.5× vllm`) | 792.8 |
| `prefill_t3072_h4_g2560` | `(3072, 4, 2560)` BF16 | 195.04 | 1645.38 | 416.73 | 490.8 | 277.82 (`1.5× vllm`) | 736.2 |
| `prefill_t4096_h4_g2560` | `(4096, 4, 2560)` BF16 | 260.05 | 2455.01 | 583.60 | 467.2 | 389.07 (`1.5× vllm`) | 700.9 |
| `stream2_t512_g2560` | `(512, 2, 2560)` BF16 | 17.51 | 166.38 | 38.59 | 475.8 | 25.73 (`1.5× vllm`) | 713.7 |
| `stream2_t2048_g2560` | `(2048, 2, 2560)` BF16 | 70.02 | 366.31 | 138.26 | 531.0 | 81.40 (`4.5× torch`) | 901.9 |
| `stream8_t256_g2560` | `(256, 8, 2560)` BF16 | 31.29 | 218.05 | 74.07 | 443.0 | 48.46 (`4.5× torch`) | 677.2 |
| `stream8_t1024_g2560` | `(1024, 8, 2560)` BF16 | 125.05 | 717.91 | 260.78 | 502.8 | 159.54 (`4.5× torch`) | 821.9 |
| `dim3072_t1024_h4` | `(1024, 4, 3072)` BF16 | 78.03 | 453.18 | 134.48 | 608.4 | 89.65 (`1.5× vllm`) | 912.6 |
| `dim3584_t1024_h4` | `(1024, 4, 3584)` BF16 | 91.04 | 606.72 | 135.26 | 705.7 | 90.17 (`1.5× vllm`) | 1058.6 |
| `dim4096_t1024_h4` | `(1024, 4, 4096)` BF16 | 104.04 | 699.47 | 121.64 | **896.9** | **81.09 (`1.5× vllm`)** | **1345.3** |
| `dim5120_t512_h4` | `(512, 4, 5120)` BF16 | 65.04 | 432.84 | 103.86 | 656.7 | 69.24 (`1.5× vllm`) | 985.0 |
| `fp16_t512_h4_g2560` | `(512, 4, 2560)` FP16 | 32.52 | 228.38 | 66.39 | 513.7 | 44.26 (`1.5× vllm`) | 770.5 |
| `fp16_t2048_h4_g2560` | `(2048, 4, 2560)` FP16 | 130.04 | 880.17 | 246.38 | 553.4 | 164.25 (`1.5× vllm`) | 830.1 |

**核心瓶颈洞察**：
1. 全部 16 条用例中，**非 2 的幂维（`2560/3072/3584/5120`）** 之所以在 `vllm-ascend` 上表现较弱（`383～706 GB/s`），核心原因是 2 的幂块补齐造成的向量/UB 浪费与多流重复访存；
2. **最难硬骨头是 `dim4096_t1024_h4`**（`1345.3 GB/s` 门槛）与 **`dim3584_t1024_h4`**（`1058.6 GB/s` 门槛），仅消除 2 的幂补齐不足以在 `G=4096` 上取得 $\ge 1.50\times$ 加速，必须在 Ascend C 层同时落地 **五大协同硬件极限优化**：
   - **(1) 精确长度向量化**：仅按 32B（`16` 个 BF16/FP16 或 `8` 个 FP32）对齐，`2560/3072/3584/4096/5120` 天然是 256B（Vector Repeat 宽度）的整数倍，零掩码浪费；
   - **(2) Token 外层 + Stream 内层 `output[t]` 片上驻留**：每个 Token 仅从 HBM 搬入并 `Cast` 一次 `output[t]`，在 UB 内供 $H$ 路残差流直接复用，直接削减 **19%～22%** HBM 流量并消除 $(H-1)$ 次 `Cast`；
   - **(3) 核心生命周期 `weight` / `gamma` 片上常驻与偏移外提**：当 UB 容量允许时（覆盖 **15/16 条性能用例**含 `G=4096, H=4` 与 `G=2560, H=8`），在核函数 `Init`/循环前一次性搬入全部 $H$ 路 `weight` 并完成 FP32 `Cast` + `+1.0` 偏移预计算；`dim5120_t512_h4` 常驻原始 BF16 `weight`，彻底消除逐 Token 的 `weight` HBM/L2 搬运；
   - **(4) `residual_out` 提前异步回写 + 流间三级流水重叠（MTE2 || Vector || MTE3）**：在单流完成 `Axpy` 与 `Cast(residual_out)` 后**立即触发 `MTE3` 异步写出 `residual_out`**，将其回写延迟完全隐藏在后续 `Mul(sq)` + `ReduceSum` + `Muls(inv_rms)` + `Mul(gamma)` + `Cast(normed)` 的向量计算周期内，并配合 `residual[t, h+1]` 的 `MTE2` 乒乓预取与 `normed[t, h-1]` 的 `MTE3` 异步写出，使三条硬件流水线满载并发；
   - **(5) `gate` 批量预取与全量程防断崖路由**：将每核处理的连续 Token 段的 `gate` 合并为单次大块 `DataCopyPad` 预取进 UB 批量转 FP32，消除 `< 32B` 碎块 DMA 损耗；小批次 Decode/MTP（$T < \text{coreNum}$）自动切换 `(token, stream)` 行级切分放大并行度至 $H\times$；超宽 `G` 自动切换零 Workspace 两遍 Split-G 路径。

---

## 算子实现

### 工程目录结构（严格对齐 `xLLM-AI/xllm-ops` `main` 规范）

本算子新增在 `xLLM-AI/xllm-ops` 仓 `xllm_ops/fused_gated_inject_group_rms_norm/` 下，依托仓顶层 `xllm_ops/CMakeLists.txt` 的 `op_add_subdirectory` 自动发现机制集成，不修改无关算子代码：

```text
xllm_ops/fused_gated_inject_group_rms_norm/
├── CMakeLists.txt                                      # 转发至 op_host（与仓内算子一致）
├── README.md                                           # 算子功能、编译、安装、调用与自验说明
├── docs/
│   └── design.md                                       # 设计文档副本（按仓内规范随代码归档）
├── op_host/
│   ├── CMakeLists.txt                                  # add_op_to_compiled_list / compile_options / add_modules_sources
│   ├── fused_gated_inject_group_rms_norm_def.cpp       # OpDef 注册（AutoContiguous / DynamicShape / Ascend910_93）
│   ├── fused_gated_inject_group_rms_norm_infershape.cpp# InferShape / InferDataType 与合法性校验
│   ├── fused_gated_inject_group_rms_norm_tiling.h      # TilingData 结构与 TilingKey 常量定义
│   └── fused_gated_inject_group_rms_norm_tiling.cpp    # 平台探测、四模式路由、UB 静态核算与多核切分
├── op_kernel/
│   ├── fused_gated_inject_group_rms_norm.cpp           # __global__ __aicore__ 入口与 TilingKey 分发
│   ├── fused_gated_inject_group_rms_norm_common.h      # 公共对齐/同步/规约/DataCopyPad 辅助模板
│   ├── fused_gated_inject_group_rms_norm_full_load.h   # 单遍全载核（Mode 0/1/2：FP32常驻/原始常驻/流式权重）
│   └── fused_gated_inject_group_rms_norm_split_g.h     # 零 Workspace 两遍 Split-G 核（Mode 3：超宽 G 兜底）
├── examples/
│   └── test_aclnn_fused_gated_inject_group_rms_norm.cpp# ACLNN 两阶段 C++ 调用示例
└── tests/
    ├── op_host/                                        # OpHost InferShape / Tiling 单元测试（GTest）
    └── python/                                         # AscendOpTest / 自验测试与双基线性能采集脚本
```

> **ACLNN 接口生成策略**：在 `op_host/CMakeLists.txt` 中采用 `add_modules_sources(OPTYPE fused_gated_inject_group_rms_norm ACLNNTYPE aclnn)` 接入仓库标准 `opbuild` 自动化生成体系（与 `xllm_ops/ada_rms_norm` 一致）。当 `OpDef` 注册输入 `residual/output/gate/weight`、输出 `normed/residual_out`、可选属性 `epsilon/add_gamma_offset` 时，`opbuild` 自动生成与任务书 §2.3 逐字符一致的 L2 接口符号 `aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize`（参数含 `const aclTensor *normedOut, const aclTensor *residualOutOut`）与 `aclnnFusedGatedInjectGroupRmsNorm`。若需额外 L2 入口拦截（例如空张量零启动或 `epsilon` 有限性前置校验），可无缝切换至 `ACLNNTYPE aclnn_exclude` 并在 `op_host/op_api/` 提供显式 L2/L0 实现（与 `xllm_ops/add_gamma_add_rms_norm` 一致），两者的外部 C API 签名与零 Workspace 行为完全等价。

### 实现方案

#### 3.2.1 host侧设计：

Host 侧包含 **算子原型定义（OpDef）**、**形状/类型推导（InferShape/InferDataType）** 与 **动态 Tiling（OpTiling）** 三部分，全部在 O(1) 时间内于 Host 侧同步完成，**零 H2D/D2H 数据拷贝**。

##### 0. OpDef 注册与 InferShape / 参数校验规则

- **OpDef（`fused_gated_inject_group_rms_norm_def.cpp`）**：
  - 四个必选输入（`residual`、`output`、`gate`、`weight`）与两个必选输出（`normed`、`residual_out`）均声明支持 `{ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT}`、`FORMAT_ND`、`UnknownShapeFormat(FORMAT_ND)` 与 `.AutoContiguous()`；
  - 属性 `epsilon` 声明为 `.AttrType(OPTIONAL).Float(1e-6f)`，`add_gamma_offset` 声明为 `.AttrType(OPTIONAL).Bool(true)`；
  - 开启动态 shape 与动态 rank 支持（`DynamicShapeSupportFlag=true`、`DynamicRankSupportFlag=true`），AI Core 目标配置 `AddConfig("ascend910_93")` 与 `AddConfig("ascend910b")`。
- **O(1) 合法性校验顺序（InferShape & Tiling 双保险）**：
  1. 空指针检查：校验 4 输入、2 输出及属性表非空；
  2. 维度秩检查：`rank(residual) == rank(output) == rank(gate) >= 2`（拒绝 0D/1D），`rank(weight) == 1`；
  3. 形状匹配检查：所有前导维 $i \in [0, \text{rank}-2]$ 满足 `residual[i] == output[i] == gate[i]`；令 `groupSize = output[-1]`、`numStreams = gate[-1]`、`width = residual[-1]`，校验 `groupSize > 0`、`numStreams > 0`、`width == numStreams * groupSize`（采用防溢出乘法校验）且 `weight[0] == width`；输出 `normed` 与 `residual_out` 的 shape 推导为与 `residual` 完全一致；
  4. 数据类型一致性检查：6 个张量 dtype 均为 `{BF16, FP16, FP32}` 之一且彼此相等；
  5. 属性合法性检查：`std::isfinite(epsilon) && epsilon > 0.0f`（拒绝 `<= 0`、`NaN`、`±Inf`）；
  6. 空张量快速返回：计算 `numTokens = prod(leading_shape)`；若 `numTokens == 0`（任一前导维为 0），`SetBlockDim(0)` 或直接于 L2/Tiling 层置 `*workspaceSize = 0` 并合法返回 `GRAPH_SUCCESS` / `ACLNN_SUCCESS`，**不启动 AI Core kernel**。

##### 1. 分核策略：

通过 `platform_ascendc::PlatformAscendC(context->GetPlatformInfo())` 运行时动态查询可用向量核数 `aivCoreNum = platform.GetCoreNumAiv()` 与单核可用 UB 容量 `ubSize = platform.GetCoreMemSize(CoreMemType::UB)`（Atlas 800T A3 / `DAV_2201` 下为 `196608 B = 192 KB`，**严禁硬编码**），并按负载形态选择两档分核策略：

- **策略 A — Token 级均分（`splitMode = 0`，主力模式，适用于 `numTokens >= aivCoreNum` 或 `numStreams == 1`）**：
  - 将总 Token 数 $T$ 均匀切分到 $C = \min(T, \text{aivCoreNum})$ 个 AIV 核上：
    $$\text{baseTokens} = \left\lfloor \frac{T}{C} \right\rfloor, \quad \text{remTokens} = T \bmod C$$
    - 前 `remTokens` 个大核（`blockIdx < remTokens`）各处理 `baseTokens + 1` 个连续 Token，起始偏移 `tokenStart = blockIdx * (baseTokens + 1)`；
    - 其余小核（`blockIdx >= remTokens`）各处理 `baseTokens` 个连续 Token，起始偏移 `tokenStart = remTokens * (baseTokens + 1) + (blockIdx - remTokens) * baseTokens`。
  - **核心优势**：每核独占连续 Token 区间，不仅保证 `gate` 批量连续预取与 HBM 写入局部性，更重要的是 **同一 Token 的 `output[t]` 仅搬入一次并在 UB 中跨全部 $H$ 路流复用**，最大化削减 HBM 流量。
- **策略 B — `(token, stream)` 行级均分（`splitMode = 1`，Decode/MTP 小批次加速模式，适用于 `numTokens < aivCoreNum && numStreams > 1`）**：
  - 当线上处于低并发 Decode（如 $T \in [1, 16]$）或 MTP 校验场景时，若仅按 Token 切分会导致大量 AIV 核空闲。此时将总任务数扩展为 $R = T \cdot H$ 行，调度 $C = \min(R, \text{aivCoreNum})$ 个 AIV 核按相同大/小核均分公式分配行区间 `[rowStart, rowStart + rowCount)`，每行映射为 `t = row / H, h = row % H`；
  - 将并发核数瞬间提升至 $H\times$（2×～8×），彻底消除 Decode/MTP 小批次性能断崖，同时严格保持零 HBM workspace（无需跨核归约）。

##### 2. 数据分块和内存优化策略：

严格遵循**“零 HBM Workspace + 充分复用并吃满 192 KB UB + 32B/256B 对齐”**原则。

令单个元素字节数为 $s = \text{sizeof}(T)$，硬件最小对齐块为 `32B`（$E_{32} = 32 / s$，BF16/FP16 为 16、FP32 为 8），Vector Repeat 宽度为 `256B`（`64` 个 FP32 元素）。定义：
- `alignedG` $= \lceil G / \max(E_{32}, 8) \rceil \times \max(E_{32}, 8)$（同时保证 BF16/FP16 至少 32B 对齐且 FP32 至少 32B 对齐；对于 `2560/3072/3584/4096/5120` 均等于 $G$ 本身且天然 256B 对齐）；
- 预留控制与归约固定开销 `UB_FIXED_RESERVE = 8192 B`（涵盖 `gate` 批量预取缓冲 `4 KB`：最多一次缓存 `256` Token × `8` 流 × `2B` + 转 FP32、归约工作缓冲 `reduceWorkBuf` `2 KB` 及安全余量 `2 KB`）；
- 可用动态 UB 预算 `ubBudget = ubSize - UB_FIXED_RESERVE`（在 Atlas A3 192 KB UB 下为 `184 KB = 188,416 B`）。

针对 `BF16` / `FP16`（$s = 2$）与 `FP32`（$s = 4$），各模式下单核 UB 静态占用公式如下（均以 `alignedG` 计，设 $B_{16} = 2 \cdot \text{alignedG}$、$B_{32} = 4 \cdot \text{alignedG}$）：

| 模式 | `modeKey` | 适用条件（UB 预算判定） | UB 缓冲区明细与复用设计 | 典型用例 UB 占用与利用率（192 KB 基准） |
| --- | :---: | --- | --- | --- |
| **Mode 0：FullLoad + FP32 Gamma 常驻** | `0` | `splitMode == 0` 且总 UB $\le$ `ubBudget` | • `gammaFp32Buf`: $H \cdot B_{32}$（核心生命周期常驻，含 `+1.0` 预偏移）<br>• `outFp32Buf`: $B_{32}$（每 Token 驻留）<br>• `combFp32Buf` + `sqFp32Buf`: $2 \cdot B_{32}$<br>• `inResQ`(DB=2) + `outResQ`(DB=2) + `outNormQ`(DB=2): BF16/FP16 为 $6 \cdot B_{16}$；FP32 复用 `comb`/`out` 队列为 $4 \cdot B_{32}$ | • `H=4, G=2560` BF16: `40+10+20+30+8 = 108 KB` (56.3%)<br>• `H=8, G=2560` BF16: `80+10+20+30+8 = 148 KB` (77.1%)<br>• `H=4, G=3072` BF16: `48+12+24+36+8 = 128 KB` (66.7%)<br>• `H=4, G=3584` BF16: `56+14+28+42+8 = 148 KB` (77.1%)<br>• `H=4, G=4096` BF16: `64+16+32+48+8 = 168 KB` (87.5%) |
| **Mode 1：FullLoad + 原始权重常驻** | `1` | `BF16/FP16`、`splitMode == 0`、不满足 Mode 0 但总 UB $\le$ `ubBudget` | • `weightRawBuf`: $H \cdot B_{16}$（核心生命周期常驻原始 BF16/FP16）<br>• `outFp32Buf` + `combFp32Buf` + `tmpFp32Buf`(复用 `sq` 与 `gammaFp32`): $3 \cdot B_{32}$<br>• `inResQ`(DB=2) + `outResQ`(DB=2) + `outNormQ`(DB=2): $6 \cdot B_{16}$ | • `H=4, G=5120` BF16 (`dim5120_t512_h4`): `40+60+60+8 = 168 KB` (87.5%，零逐 Token 权重 HBM 搬运，全双缓冲！) |
| **Mode 2：FullLoad + 流式权重** | `2` | 不满足 Mode 0/1（含 `splitMode == 1` 或超宽 BF16/FP16 如 `G=8192`），且单流全载 UB $\le$ `ubBudget` | • `outFp32Buf` + `combFp32Buf` + `tmpFp32Buf`(复用 `sq` 与 `gammaFp32`): $3 \cdot B_{32}$<br>• `inResQ`(DB=2 或 1) + `inWeightQ`(单缓冲 L2 命中) + `outResQ`(DB=1/2) + `outNormQ`(DB=1/2)<br>• `G=8192` BF16：`out/comb/tmp`=96 KB，`inRes`(DB=2)=32 KB，`inW`/`outRes`/`outNorm`=48 KB | • `H=4, G=8192` BF16/FP16: `96+32+48+8 = 184 KB` (95.8%，**单遍完成无重读！**)<br>• Decode/MTP 小批次 (`splitMode=1`)：视 `G` 自动开启 DB=2，全速并行 |
| **Mode 3：Two-Pass Split-G（零 Workspace）** | `3` | 超宽维度单流全载放不下 192 KB（例如 FP32 `G=8192` 或任意 `G > 8192`） | • 沿通道维 $G$ 切分为 `tileG`（按 64 向下对齐，使 UB 占用逼近 `ubBudget`，如 FP32 下 `tileG = 4096`、`BF16/FP16` 下 `tileG = 4096`）<br>• 缓冲区：`inResQ`(DB=2)、`inOutQ`(DB=2)、`inWeightQ`(DB=2)、`outQ`(DB=2，Pass1 写 `residual_out` / Pass2 写 `normed`) + `combFp32` + `tmpFp32` | • `H=4, G=8192` FP32 (`tileG=4096`): 分 2 块完成，UB 利用率 ~87.5%，**严格零 HBM workspace** |

> **关键 UB 复用技巧**：
> 1. 在 Mode 1/2 中，`sqFp32` 仅在 `ReduceSum` 阶段存活，一旦得到标量 `sumSq` 后生命周期即结束；因此 `gammaFp32` 直接复用同一块 `TBuf`（`tmpFp32Buf`），立省 1 个 $4G$ 缓冲区（在 `G=8192` 时省下整整 `32 KB`，使 BF16/FP16 `G=8192` 得以落入单遍全载！）；
> 2. 在 FP32 路径下，输入/输出本身即 FP32，通过 `if constexpr` 省去所有 `Cast` 临时缓冲，且 `pipe.InitBuffer()` 与 `TBuf::Get<T>()` 严格使用完全一致的 `if constexpr` 守卫（杜绝多核 ACL `507035` 陷阱）。

##### 3. tilingkey规划策略与 TilingData 定义：

采用与 `xllm_ops/add_gamma_add_rms_norm` 一致的 `dtypeKey * 10 + modeKey` 两级编码（共 **11 个有效 TilingKey**，兼顾极速编译与分支零膨胀）：

| TilingKey | 数据类型 (`T`) | 执行内核模板 | 核心覆盖场景 |
| :---: | :---: | :--- | :--- |
| `10` / `20` / `30` | `half` / `float` / `bfloat16_t` | `KernelFullLoadWeightFp32<T>` | 主力高性能路径（覆盖 15/16 条性能用例，含 `G=2560/3072/3584/4096`, `H=2/4/8`） |
| `11` / `31` | `half` / `bfloat16_t` | `KernelFullLoadWeightRaw<T>` | 原始 16-bit 权重常驻路径（覆盖 `dim5120_t512_h4` 等宽维多流场景） |
| `12` / `22` / `32` | `half` / `float` / `bfloat16_t` | `KernelFullLoadWeightStream<T>` | 小批次 Decode/MTP 行切分路径 + `G=8192` BF16/FP16 单遍全载路径 |
| `13` / `23` / `33` | `half` / `float` / `bfloat16_t` | `KernelSplitGTwoPass<T>` | 超宽维度兜底路径（FP32 `G=8192` 及任意 `G > 8192`，严格零 Workspace） |

**按值下发 Tiling 数据结构（`fused_gated_inject_group_rms_norm_tiling.h`）**：

```cpp
namespace optiling {
BEGIN_TILING_DATA_DEF(FusedGatedInjectGroupRmsNormTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, numTokens);        // 展平后的总 Token 数 T
    TILING_DATA_FIELD_DEF(uint32_t, numStreams);       // 残差流数 H
    TILING_DATA_FIELD_DEF(uint32_t, groupSize);        // 单流有效通道数 G
    TILING_DATA_FIELD_DEF(uint32_t, alignedGroupSize); // 32B 对齐后的单流通道数
    TILING_DATA_FIELD_DEF(uint32_t, totalTasks);       // 总任务数（Mode 0/1/2-Token: T; RowSplit: T*H）
    TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);      // 实际启用的 AIV 核数 C
    TILING_DATA_FIELD_DEF(uint32_t, baseTasksPerCore); // 小核任务数 floor(totalTasks / C)
    TILING_DATA_FIELD_DEF(uint32_t, bigCoreNum);       // 大核数量 totalTasks % C
    TILING_DATA_FIELD_DEF(uint32_t, tileG);            // Mode 3 通道分块长度（Mode 0/1/2 下等于 alignedGroupSize）
    TILING_DATA_FIELD_DEF(uint32_t, gateBatchTokens);  // gate 批量预取 Token 数（如 256）
    TILING_DATA_FIELD_DEF(uint32_t, dbFactor);         // I/O 队列缓冲数（1 或 2）
    TILING_DATA_FIELD_DEF(uint32_t, splitMode);        // 0: Token 切分; 1: (t, h) 行切分
    TILING_DATA_FIELD_DEF(uint32_t, isAligned);        // 1: (G*sizeof(T))%32==0 走 DataCopy; 0: 走 DataCopyPad
    TILING_DATA_FIELD_DEF(uint32_t, addGammaOffset);   // 1: gamma = weight + 1.0f; 0: gamma = weight
    TILING_DATA_FIELD_DEF(float, epsilon);             // FP32 平滑项 (> 0)
    TILING_DATA_FIELD_DEF(float, invGroupSize);        // FP64 预计算的 1.0 / G 转 FP32
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(FusedGatedInjectGroupRmsNorm, FusedGatedInjectGroupRmsNormTilingData)
} // namespace optiling
```

Host 侧在 `TilingFunc` 末尾显式设置 `context->SetWorkspaceSizes({0})` 与 `context->SetBlockDim(usedCoreNum)`，从架构层面锁死 **零额外 HBM workspace**。

---

#### 3.2.2 kernel侧设计：

Kernel 侧遵循 Ascend C `Init` + `Process` 标准流水线架构，所有代码严格规避设备侧陷阱（不使用 host 侧 `ceil_div`/`align_up`，全部采用内联整数算术 `(a + b - 1) / b`；所有非对齐搬运走 `DataCopyPad` 且保证有效 DMA 字节满足硬件规范；显式除数守卫；无动态分配）。

##### 1. 总体数据流与指令级流水线（以主力路径 Mode 0 为例）

```mermaid
flowchart TD
    A["Init: 绑定 GM 地址与 TPipe 缓冲，分配连续 Token 区间"] --> B["Pre-Loop: 一次性加载全部 H 路 weight -> Cast FP32 -> 可选 Adds +1.0 -> 常驻 gammaFp32Buf"]
    B --> C["外层循环: 按 gateBatchTokens 批量 DataCopyPad 预取 gate 并批量 Cast FP32"]
    C --> D["中层循环: 遍历 Token t，单次加载 output[t] 并 Cast FP32 常驻 outFp32Buf"]
    D --> E["内层循环: 遍历残差流 h = 0..H-1，三级异步流水重叠"]
    E --> F1["MTE2 预取: DataCopy/Pad residual[t, h+1] 到 inResQ"]
    E --> F2["Vector 计算: Cast -> Axpy -> Cast residual_out 并立即入队 MTE3 -> Mul/ReduceSum -> invRms -> Muls/Mul gamma -> Cast normed"]
    E --> F3["MTE3 回写: 异步写回 residual_out[t, h] 与 normed[t, h-1] 至 GM"]
    F1 --> G["下一流 / 下一 Token / 结束"]
    F2 --> G
    F3 --> G
```

##### 2. 关键微架构优化详解

1. **单指令 `Axpy` 融合门控注入与 `residual_out` 提前发射**：
   - 将 `residual[t, h]` 转换为 FP32 放入 `combFp32` 后，调用 `AscendC::Axpy<float, float>(combFp32, outFp32, alpha, alignedG)` 在单条向量指令内完成 `combFp32 += alpha * outFp32`，无需额外 `tmp` 缓冲，向量吞吐提升 2×。
   - 随后立即将 `combFp32` 经 `Cast<T, float>(..., RoundMode::CAST_RINT)` 写入 `outResQ` 并 `EnQue` 提交 `MTE3` 异步回写 `residual_out[t, h]`——此时 RMSNorm 的归约与缩放尚未开始，`residual_out` 的 GM 写事务与后续向量归约**完全并行执行**，显著压缩关键路径尾延迟。
2. **高精度两级向量归约与零填充尾部防污染**：
   - **对齐路径（`isAligned == 1`，全部 16 条性能用例）**：`alignedG == G` 且为 64 个 FP32（256B Vector Repeat）整数倍。先执行 `Mul(sqFp32, combFp32, combFp32, G)`，随后采用两级无额外重排归约：
     - Stage 1：`WholeReduceSum<float>(reduceWork, sqFp32, 64, G / 64, 1, 1, 8)`（每个 256B Repeat 将 64 个 FP32 压缩为 1 个部分和，仅输出 `G / 64` 个标量，例如 `G = 4096` 仅 64 个数、`G = 2560` 仅 40 个数）；
     - Stage 2：对 `G / 64` 个部分和再执行一次 `WholeReduceSum<float>(reduceScalar, reduceWork, G / 64, 1, 1, 1, 8)` 得到最终 `sumSq`；
     - 若 `G` 非 64 整数倍但 32B 对齐（如随机用例中 `G = 192`），先用 `WholeReduceSum` 归约整 Repeat 部分，再对余数 `G % 64` 执行掩码 `WholeReduceSum` 并累加，全程仅需约 15～25 个向量周期。
   - **非对齐尾部路径（`isAligned == 0`，如 `G = 195`）**：
     - 输入侧使用 `DataCopyPad` 配合 `DataCopyPadExtParams<T>{true, 0, padElems, 0}` 由硬件自动对尾部 `[G, alignedG)` 补零；
     - 考虑到 `residual` 与 `output` 补零后 `combFp32` 在 `[G, alignedG)` 严格为 `0.0f`，其平方也为 `0.0f`，但为绝对杜绝数值边界异常（如 `NaN` 传播或未来拓展），在 `ReduceSum` 前仍显式仅归约有效长度 `G`（或将 `[G, alignedG)` 显式清零）；输出侧以 `DataCopyExtParams{1, static_cast<uint32_t>(G * sizeof(T)), 0, 0, 0}` 调用 `DataCopyPad` 精确写出 `G * sizeof(T)` 字节，确保**绝不越界覆盖相邻流或相邻 Token**。
3. **`gate` 批量大块预取（规避 `< 32B` 碎块 DMA）**：
   - 单 Token 的 `gate` 长度仅 $H \cdot s$（如 $H=4, s=2 \Rightarrow 8\text{ B} < 32\text{ B}$）。Kernel 按 `batch = min(remainTokens, gateBatchTokens)`（`gateBatchTokens = 256`）一次调用 `DataCopyPad` 搬入 `batch * H * s` 字节（如 `256 * 4 * 2 = 2048 B`），统一 `Cast` 为 FP32 存于 `gateFp32Buf`，内部标量读取 `float alpha = gateFp32Buf.GetValue(localT * H + h)`，彻底消除碎块 DMA 事务与标量等待停顿。
4. **精确手动同步（`--cce-auto-sync=off`）与 `TQue` 零冗余屏障**：
   - 参考仓内 `add_gamma_add_rms_norm` 的 `op_host/CMakeLists.txt` 编译选项，针对核心高性能路径可配合 `TQue`（`AllocTensor`/`EnQue`/`DeQue`/`FreeTensor`）或精确 `SetFlag`/`WaitFlag`（`MTE2→V`、`V→MTE3`、`MTE3→V`）精确控制流水同步，避免编译器保守自动插全管线屏障（`PipeBarrier<PIPE_ALL>`），并在代码冻结前经 `sync_audit.py` 静态死锁与缺失屏障扫描确保 0 红线告警。
5. **Mode 1 / Mode 2 / Mode 3 差异化路径简述**：
   - **Mode 1（`KernelFullLoadWeightRaw`，命中 `dim5120_t512_h4`）**：`Init` 阶段将 $H$ 路原始 BF16/FP16 `weight` 一次性搬入 `weightRawBuf` 常驻 UB；内层每流计算 `normed` 前，利用与 `sqFp32` 复用同一 `TBuf` 的 `tmpFp32Buf` 对 `weightRawBuf[h]` 执行 `Cast` (+ 可选 `Adds(1.0f)`)，实现 **零每 Token 权重 HBM 读取** 与 **全双缓冲 I/O**。
   - **Mode 2（`KernelFullLoadWeightStream`，命中 Decode/MTP 小批次与 `G=8192` BF16/FP16）**：在 `splitMode == 1` 下按 `(t, h)` 行切分；每流从 GM/L2 流式预取当前流 `weight[h]` 至 `inWeightQ`（因 `weight` 体积仅数十 KB，高概率 100% 命中 L2 Cache），在单遍内完成全部计算并写回 `residual_out` 与 `normed`，无需任何二遍重读。
   - **Mode 3（`KernelSplitGTwoPass`，命中 FP32 `G=8192` 及任意 `G > 8192`）**：严格保持 **零 HBM workspace**：
     - **Pass 1**：按 `tileG` 分块遍历通道 $g \in [0, G)$，加载 `residual` 与 `output` 分块，在 FP32 计算 `c = r + alpha * o`，**立即转换并写出 `residual_out` 分块至 GM**，同时计算分块平方和并累加至 FP32 标量寄存器 `totalSumSq`；
     - **标量结算**：Pass 1 结束后计算精确的 `invRms = 1.0f / sqrtf(totalSumSq * invGroupSize + epsilon)`；
     - **Pass 2**：再次按 `tileG` 分块遍历通道，从 L2 热的 GM 重读 `residual` 与 `output` 分块并**在 FP32 原样重算 `c = r + alpha * o`**（**严禁回读已量化为 BF16/FP16 的 `residual_out`**，杜绝二次量化精度损失！），加载对应 `weight` 分块完成 `normed = cast_T((c * invRms) * gamma)` 并写出至 GM。

## 支持硬件

| 支持的芯片版本 | NpuArch / 编译目标 | 单核可用 UB | 涉及勾选 |
| --- | --- | :---: | :---: |
| Ascend Atlas 800T A3（`Ascend910_93`） | `DAV_2201` / `dav-c220` (`ascend910_93`) | 192 KB（运行时通过 `GetCoreMemSize` 查询） | √（主目标平台） |
| Ascend Atlas 800I/T A2（`Ascend910B`） | `DAV_2201` / `dav-c220` (`ascend910b`) | 192 KB（同代微架构兼容） | √（兼容支持） |

## 算子约束限制

1. **硬件平台**：面向 `DAV_2201`（Atlas 800T A3 / `Ascend910_93`，兼容 `Ascend910B`）SIMD-Membase 架构设计，不包含 Ascend 950（`arch35`）SIMT/RegBase 指令。
2. **输入维度与排布**：
   - `residual`、`output`、`gate` 的 `rank` 必须一致且 $\ge 2$，`weight` 必须为 1D 张量；不支持 0 维张量。
   - 前导维度须严格一致，`residual` 末维须等于 `num_streams * group_size` 且与 `weight` 长度一致，`num_streams > 0`、`group_size > 0`。
   - 数据排布为 `ND`；非连续张量通过框架 `AutoContiguous` 适配，性能路径要求输入输出均为连续 `ND` 排布。
   - 不支持一般 NumPy 广播；仅遵循算子内置的流维/通道维语义映射。
3. **数据类型与数值域**：
   - 仅支持 `BFLOAT16`、`FLOAT16`、`FLOAT32`，且 4 输入与 2 输出 dtype 须完全相同。
   - `epsilon` 必须为有限正数（`> 0`）；输入张量数值有限性（不含 `NaN`/`Inf`）由调用方保证。
4. **内存与执行语义**：
   - `normed` 与 `residual_out` 均为独立输出张量，不支持与输入原地（in-place）复用或显存地址重叠，不返回视图。
   - 运行期严格零额外设备侧 workspace（`GetWorkspaceSize` 返回 `0`）。
   - 随 `aclrtStream` 异步执行，Host 侧读取结果前须显式同步流（`aclrtSynchronizeStream`）。

---

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 以 CPU PyTorch `float64` 参考实现（`golden.py`）为唯一标杆，对 `normed` 与 `residual_out` 两个输出分别逐元素校验；全量 **66 条用例**（16 固定 + 38 随机 + 12 组合边界，覆盖 BF16=36 / FP16=18 / FP32=12）须 **100% 同时满足** CANN 生态混合容差标准（逐元素匹配条件 `abs(actual - golden) <= atol + rtol * abs(golden)`，`matched_ratio >= 0.99` 且 `max_abs_error <= max(常数上限, 32×ULP)`） | 任务书 §3.2、[CANN 生态混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) |
| 性能标准 | 目标硬件 Ascend Atlas 800T A3，单卡独占空闲状态（`ASCEND_RT_VISIBLE_DEVICES=0`）预热 15～20 次、连续采样 30～200 次，取 `msprof` / `torch_npu.profiler` `kernel_details.csv` 设备侧平均 `Duration(us)`。16 条固定性能用例须**全部同时满足**：<br>1. 相对 `torch_npu` 常规组合路径基线：逐项加速比 **$\ge 4.5\times$**，16 例平均加速比 **$\ge 6.0\times$**；<br>2. 相对 `vllm-ascend` 社区单核融合基线：逐项加速比 **$\ge 1.50\times$**，16 例平均加速比 **$\ge 1.80\times$**；<br>3. 全量程覆盖单 Token Decode / MTP 至 4096 Prefill 及 8192 超宽维无性能断崖 | 任务书 §3.3 |
| 内存标准 | 算子内部严格零额外设备侧 workspace（`aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize` 返回 `workspaceSize == 0`），严禁在 HBM 分配与 `residual` 同尺度中间缓冲；自验报告记录每例输入、输出与 workspace 字节数 | 任务书 §3.4 |
| 确定性标准 | 同一输入重复执行多次，输出的 `normed` 与 `residual_out` 须逐比特完全一致 | 任务书 §2.5 |

### 逐 dtype 精度阈值明细（对齐任务书 §3.2）

| 指标 | `BFLOAT16` | `FLOAT16` | `FLOAT32` |
| --- | ---: | ---: | ---: |
| `rtol` | $2^{-7}$ (`7.8125e-3`) | $2^{-8}$ (`3.90625e-3`) | $2^{-13}$ (`1.220703125e-4`) |
| `atol` | $2^{-7}$ (`7.8125e-3`) | $2^{-8}$ (`3.90625e-3`) | $2^{-13}$ (`1.220703125e-4`) |
| `required_matched_ratio` | `0.99` | `0.99` | `0.99` |
| `max_abs_error_limit` | `1e-1` 或 `32×ULP`（取大值） | `5e-2` 或 `32×ULP`（取大值） | `1e-2` 或 `32×ULP`（取大值） |

### 测试用例覆盖与验证计划

1. **全量 66 条标准精度用例（由 `generate_data.py --suite all` 生成，`shape_seed=42, master_seed=7`）**：
   - **16 条固定用例**（同时作为性能验收子集）：覆盖 Prefill `T ∈ {256, 512, 1024, 2048, 3072, 4096}`、流数 `H ∈ {2, 4, 8}`、非 2 的幂维 `G ∈ {2560, 3072, 3584, 5120}`、2 的幂维 `G = 4096` 以及 `BF16` / `FP16` 精度；
   - **38 条随机用例（`random_00`～`random_37`）**：覆盖 `H ∈ {1,2,4,8}`、`G ∈ [64, 5120]`、`T ∈ [1, 1536]`、`BF16/FP16/FP32`、`epsilon ∈ {1e-6, 1e-5}`、`add_gamma_offset ∈ {true, false}` 以及 3D `[B, S, W]` 动态秩输入；
   - **12 条组合边界用例（`comb_*_s7`）**：覆盖 3 种 dtype × `add_gamma_offset` 交替组合 × 四类关键角点——非 32B 对齐尾部（`T=17, H=4, G=195`）、超宽维度（`T=32, H=4, G=8192`）、极小单 Token 单流（`T=1, H=1, G=2560`）、3D 8 流近零残差与零门控稳定性边界（`[4, 6, 4096], gate_scale=0.0, residual_scale=1e-3, eps=1e-5`）。
2. **补充工程契约与异常单测（OpHost GTest + Python/ACLNN 集成测试）**：
   - 空张量输入（`T = 0` 如 `[0, 10240]`、`[2, 0, 10240]`）：验证返回 `ACLNN_SUCCESS`、`workspaceSize == 0` 且不触发核函数异常；
   - 非连续张量输入（切片/转置视图）：验证 `AutoContiguous` 正确性；
   - 非法参数拦截：`nullptr`、0D/1D 输入、`weight` 非 1D、前导维不匹配、`W != H * G`、混合 dtype、`epsilon <= 0` 或 `NaN`/`Inf`，验证精准返回对应 `ACLNN_ERR_PARAM_*` / `GRAPH_FAILED`；
   - 确定性与多流隔离：同一输入重复执行 5 次校验按位一致；独立 `aclrtStream` 并发调用无数据串扰；
   - 内存与零 Workspace 专项校验：对全部 66 条用例断言 `workspaceSize == 0`，并借助 `msprof` / 显存探针确认无额外 HBM 峰值分配。
3. **典型开发与自验命令规划（面向后续代码实施阶段，于 Atlas 800T A3 CANN 9.1.0+ 环境执行）**：
   ```bash
   # 1. 在 xLLM-AI/xllm-ops 仓内单算子编译（Ascend Atlas 800T A3）
   bash build.sh -c ascend910_93 -n fused_gated_inject_group_rms_norm --no-build-transformer --no-build-flash

   # 2. 生成全量 66 条验收输入并校验清单完整性
   python3 generate_data.py --suite all --overwrite
   python3 generate_data.py --check

   # 3. 精度全量 66 例验收（逐例比对 golden.py float64 真值与混合容差标准）
   # 4. 单卡独占空闲状态性能采集（ASCEND_RT_VISIBLE_DEVICES=0，16 条固定用例，warmup 20 / iters 100）
   # 5. 零 workspace 内存校验与 task_submission/ 交付件归档
   ```

## 兼容性分析

- **新算子兼容性**：`FusedGatedInjectGroupRmsNorm` 为 `xLLM-AI/xllm-ops` 新增算子，独立目录 `xllm_ops/fused_gated_inject_group_rms_norm/` 通过现有 `op_add_subdirectory` 机制自动发现，不改动已有算子的接口签名、TilingKey 或构建产物，对仓库存量算子零侵入、完全向后兼容。
- **软件栈兼容性**：设计面向参考软件环境 CANN 9.1.0、PyTorch 2.10.0、`torch_npu` 2.10.0、Python 3.12 及兼容配套版本，不依赖非公开私有 ABI；运行时硬件参数（核数、UB 容量）全部通过 `PlatformAscendC` 动态查询，兼容同属 `DAV_2201` 架构的 Atlas A3 / Atlas A2 不同核数 SKU。
- **已知边界与风险规避**：
  - 极端输入幅值导致 `c^2` 超过 FP32 最大值（`~3.4e38`）时存在 FP32 平方溢出固有边界，输入有限性与合理量级由调用方保证；
  - 若未来需扩展至超大规模 `G`（如 `G > 65536`），Mode 3 两遍 Split-G 路径无需更改接口或申请 workspace 即可自然承接。

## 验收交付件对照（对齐任务书 §4）

| 序号 | 交付件 | 对应载体与内容规划 |
| :---: | --- | --- |
| 1 | 算子设计文档 | 本文档（同步提交至 `cann/cann-ops-competitions` 与目标代码仓算子目录 `docs/design.md`） |
| 2 | 自测用例及测试代码 | `case.json`、`op.json`、`generate_data.py`、`golden.py`、完整用例清单、`perf/`、`inputs/`、`golden/`、`facts.json` 与 `readme.md` |
| 3 | 自测报告 | `task_submission/` 目录下的 `1 自验证步骤说明.md`、`2.1/2.2` 精度报告与日志、`3.1/3.2` 性能报告与日志（含双基线逐例加速比）、`4.1/4.2` 内存与零 Workspace 报告与日志 |
| 4 | 待验收代码地址 | 个人 Fork 代码仓（邀请 `Ascend-CANN` 为开发者）、目标分支、单提交 Commit 链接及 `xllm_ops/fused_gated_inject_group_rms_norm/` 完整实现与 README |

## AI 辅助披露

本文档在编写过程中借助 AI 编程助手辅助完成任务书需求拆解、Roofline 带宽核算、UB 内存预算推导与 Markdown 排版校对；所有接口签名、数学公式、精度阈值、双基线数据与仓库结构均已由贡献者对照任务书、《CANN 算子生态混合容差标准》、`golden.py`、`op.json`、`generate_data.py` 及 `xLLM-AI/xllm-ops` `main` 分支源码逐项核实确认。
