# FusedGatedInjectGroupRmsNorm 算子设计文档

| 项 | 内容 |
|---|---|
| 算子名 | `FusedGatedInjectGroupRmsNorm` |
| 代码位置 | `xllm_ops/fused_gated_inject_group_rms_norm/`（xLLM-AI/xllm-ops 仓库新增算子目录；工程骨架已随本交付件落盘于 `交付件/impl/fused_gated_inject_group_rms_norm/`） |
| 提交位置 | GitCode 仓库 xLLM-AI/xllm-ops 分支/PR：（待提交，按任务书 §5；提交后在此补 PR 链接） |
| 目标硬件 | Ascend Atlas 800T A3（`ascend910_93`，整机 8×昇腾 910、单颗 128 GB HBM / 3.2 TB/s） |
| 参考软件 | CANN 9.1.0、PyTorch 2.10.0、torch_npu 2.10.0、Python 3.12 |
| 融合来源 | 「门控注入（residual + gate ⊙ output）+ 逐流分组 RMSNorm（× gamma）」，由 `torch_npu` 十余个算子 / vllm-ascend 单核融合基线合并为 1 个 ACLNN 单核 |
| 版本 | v0.1（2026-12-18，设计 + 工程骨架 + CPU 先行件；**未上 A3 编译/实测**） |
| 验收基准 | 后台 `golden.py`（CPU float64）为唯一语义基准；§3.2 混合容差 66/66；§3.3 双基线 16 例；零 HBM workspace |
| 状态 | CPU 先行件已落盘：66 用例 inputs/golden 已生成；CPU 数值契约预验 66/66 PASS（`cpu_verify_report.json`）；A3 编译/精度/性能待上机 |

---

## 1. 背景与融合动机

### 1.1 原始链路

Qwen4 等采用多流超连接（Hyper-Connections / mHC）残差架构的模型，每层主干子层之后有一条高频热路径：

```text
子层输出 output[T, G] ──┐
gate[T, H]（每 token 每流标量）──┼──▶ residual_out[T, H, G] = residual + gate·output   （H 路残差流状态更新）
residual[T, H, G] ───────┘                 │
                                           ▼
                        normed[T, H, G] = RMSNorm_group(residual_out) · gamma     （逐流在 G 维独立归一化 + 仿射）
```

其中 `H = num_streams ∈ {2,4,8}`，`G = group_size ∈ {1024,2048,2560,3072,3584,4096,5120}`，`width = H·G`。

在 `torch_npu` 常规组合路径下，这一链路被拆成十余个小算子（broadcast mul、add、square、reduce mean、adds eps、rsqrt、mul、gamma add、两个 cast、若干 reshape/contiguous），每次中间张量都要完整写回 HBM 再读回，属于典型的**访存受限（memory-bound）热路径**：

```text
常规组合路径（每次调用）：residual/output/gate 各读多遍 + 中间量 T·H·G 尺度反复写回/读回 + 十余次 kernel 下发
本算子（单次调用）：      residual 读 1 遍、output 读 1 遍（每 token 一次，流间复用）、权重按 L2 命中计 1 遍；
                          normed 写 1 遍、residual_out 写 1 遍；中间量全在 UB，零 HBM workspace
```

### 1.2 业务场景与量级

- **Prefill**：`T = 256…4096`，`H = 2/4/8`，`G = 2560…5120`；单次张量最大 `4096×10240`（bf16 约 84 MB/张量）。
- **Decode / MTP 投机校验**：`T = 1…64` 小批次，单 token 也要高频调用；此时按 token 切核会闲置大量 AIV 核 → 必须能按 `(token, stream)` 对切核。
- **非 2 的幂维与边界**：`G = 2560/3072/3584/5120`、超宽 `8192`、非 32B 对齐尾 `195`、3D 输入 `[B,S,H·G]`、近零残差、`add_gamma_offset=false`、`ε=1e-5`。
- 目标：在社区已单核融合的 vllm-ascend 基线上再取得 **逐例 ≥1.50×、均值 ≥1.80×** 的纯设备侧加速（对 torch_npu 常规路径逐例 ≥4.5×、均值 ≥6.0×），且全量程无性能断崖（任务书 §3.3）。

### 1.3 融合边界约束

- 只融合「门控注入 + 逐流分组 RMSNorm」两段；`gate` 的上游计算（超连接混合矩阵 / Sinkhorn 归一化等，仓库内已有 `hc_pre_*` 系列算子）**不并入**本算子，`gate` 以每 token 每流一个标量的形式直接传入；
- 输入 `residual` 不被原地改写：`residual_out`、`normed` 都是独立输出（任务书 §2.4/§2.5：不原地、不返回视图）；
- 不物化任何 HBM 中间张量（`GetWorkspaceSize` 返回 `0`）。

---

## 2. 算子语义与接口

### 2.1 数学定义（以 `golden.py` 为唯一基准）

记 `T = prod(residual.shape[:-1])`（前导维展平为 token 数），`H = gate.shape[-1]`，`G = output.shape[-1]`，`width = H·G`：

```text
res  = residual.view(T, H, G)          out  = output.view(T, 1, G)
gate = gate.view(T, H, 1)              w    = weight.view(1, H, G)

combined      = res + gate * out                              # 逐流、逐通道
mean_sq       = (1/G) · Σ_{j=0..G-1} combined[t,h,j]^2        # 每 (t,h) 在 G 维上独立求均值
inv_rms       = 1 / sqrt(mean_sq + epsilon)                   # fp32 域
gamma         = w + 1.0   (add_gamma_offset = true)
              = w         (add_gamma_offset = false)
normed        = combined · inv_rms · gamma
residual_out  = combined
```

输出（均为独立分配，形状/dtype 与 `residual` 完全一致）：

| 输出 | 形状 | dtype | 说明 |
|---|---|---|---|
| `normed` | 同 `residual` | 同 `residual` | 逐流分组 RMSNorm 结果（已含 gamma 仿射） |
| `residual_out` | 同 `residual` | 同 `residual` | 门控注入后的多流残差（供下一层残差复用） |

注意 `gamma = weight + 1` 中 `+1` 的量纲与 `weight` 相同（`weight ~ N(0, 0.5²)`），**不能**只加在 16-bit dtype 上做（会造成一次额外舍入），须在 fp32 内完成（见 §5）。

### 2.2 属性

| 属性 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `epsilon` | double（kernel 内转 fp32） | `1e-6` | 防除零；要求 `> 0` 且有限；非正值属非法输入 |
| `add_gamma_offset` | bool | `true` | `true`：`gamma = weight + 1`；`false`：`gamma = weight` |

> 任务书 §2.4 给出 `add_gamma_offset` 默认 `true`、`epsilon` 默认 `1e-6`；`op.json` 中同为 `epsilon=1e-6`、`add_gamma_offset=true`。OpDef 默认值按任务书登记（`Attr("add_gamma_offset").AttrType(OPTIONAL).Bool(true)`）。

### 2.3 dtype 支持

- 输入 `residual / output / gate / weight` 与输出 `normed / residual_out` 六者 dtype 必须一致，支持 `FLOAT16 / BFLOAT16 / FLOAT32`；
- 算子内部统一走 **fp32 计算通路**（三种 dtype 同一套数值契约，见 §5）：输入在 UB 内 `Cast` 到 fp32 → 全部规约/乘加/`+1` 在 fp32 → 输出前 `Cast` 回目标 dtype（仅 1 次舍入）。
- tiling key = `dtypeKey * 10 + modeKey`，`dtypeKey: FP16=1, FP32=2, BF16=3`。

### 2.4 形状与参数约束（host / InferShape / Tiling 校验）

| 校验项 | 规则 |
|---|---|
| rank | `residual / output / gate / normed / residual_out` 均 `rank >= 2`，`weight` 为 1D（`rank == 1`）；`residual / output / gate` 的 rank 一致 |
| 前导维 | `output.shape[:-1] == residual.shape[:-1]`，`gate.shape[:-1] == residual.shape[:-1]` |
| 末维 | `residual.shape[-1] == H·G`，其中 `H = gate.shape[-1] > 0`，`G = output.shape[-1] > 0` |
| 权重 | `weight.shape == [H·G]`（1D 连续） |
| 连续性 | 性能路径要求连续 ND；非连续由 `AutoContiguous` / `l0op::Contiguous` 适配 |
| 广播 | 不支持一般 NumPy 广播；`output` 沿流维复用（`[T,1,G]`），`gate` 沿通道维作用（`[T,H,1]`） |
| 空 Tensor | `num_tokens == 0`（任一前导维为 0）时直接成功返回 `workspaceSize=0`，不启动 AI Core kernel |
| 0 维 Tensor | 不支持；属性以标量传入 |
| 动态 shape | `DynamicShapeSupportFlag=true`、`DynamicRankSupportFlag=true`（`num_tokens / H / G` 任意正整数） |
| 属性合法 | `epsilon > 0` 且有限（`!(epsilon > 0) || isnan || isinf` → `ACLNN_ERR_PARAM_INVALID`） |
| 确定性 | 同一输入重复执行逐 bit 一致（无原子加、无跨核规约） |

### 2.5 aclnn 两段式接口（任务书 §2.3 原文签名）

```c
aclnnStatus aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize(
    const aclTensor *residual, const aclTensor *output, const aclTensor *gate, const aclTensor *weight,
    double epsilon, bool addGammaOffset, const aclTensor *normedOut, const aclTensor *residualOutOut,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnFusedGatedInjectGroupRmsNorm(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
```

- 输出参数 `normedOut`、`residualOutOut` 类型为 `const aclTensor*`（与任务书签名逐字一致；实现内部按 `ViewCopy` 写回目标视图）。
- **workspace**：用户区 `*workspaceSize == 0`（严格零额外 HBM workspace；L0/L1 均为 0）。框架若有系统区占用，由 `aclnn` 框架自行管理，不属于算子申请的用户 workspace。
- PyTorch 侧封装（`test/python_test/RegisterOps.cpp` + `custom_ops.py`）：

```cpp
std::tuple<at::Tensor, at::Tensor> fused_gated_inject_group_rms_norm_impl_npu(
    const at::Tensor& residual, const at::Tensor& output, const at::Tensor& gate,
    const at::Tensor& weight, double epsilon, bool add_gamma_offset) {
  at::Tensor normed = at::empty_like(residual);
  at::Tensor residual_out = at::empty_like(residual);
  EXEC_NPU_CMD(aclnnFusedGatedInjectGroupRmsNorm,
               residual, output, gate, weight, epsilon, add_gamma_offset, normed, residual_out);
  return std::make_tuple(normed, residual_out);
}
```

```python
custom_ops.fused_gated_inject_group_rms_norm_npu(residual, output, gate, weight,
                                                 eps=1e-6, add_gamma_offset=True)
# -> (normed, residual_out)
```

### 2.6 异步与流

随传入 `aclrtStream` 异步执行；host 读回前由调用方 `torch.npu.synchronize()`（与仓库其它 `aclnn` 算子一致）。

---

## 3. Tiling 设计

### 3.1 tiling key

```text
tilingKey = dtypeKey * 10 + modeKey
dtypeKey: FP16 = 1, FP32 = 2, BF16 = 3
modeKey:  TOKEN = 0, PAIR = 1, SPLIT_D = 2
```

| modeKey | 模式 | key（fp16 / fp32 / bf16） | 触发条件 | 用途 |
|---|---|---|---|---|
| 0 | `TOKEN` | 10 / 20 / 30 | 整行驻留 UB 且 `num_tokens >= core_num` | 主力模式：一核负责若干完整 token，token 内的 `output` 行在流间复用 |
| 1 | `PAIR` | 11 / 21 / 31 | 整行驻留 UB 且 `num_tokens < core_num` | 小 T（Decode / MTP）：把 `num_tokens × num_streams` 个 `(t,h)` 对均匀铺到全部 AIV 核，避免核闲置 |
| 2 | `SPLIT_D` | 12 / 22 / 32 | 整行放不进 UB（如 fp32 `G=8192`；或动态 shape `G > UB_FULL_ROW_LIMIT`） | 列向分块两遍（先归约、再重算写出），**不申请 HBM workspace** |

**整行 UB 阈值**（`tiling.cpp` 运行时按 `GetCoreMemSize(UB)` 实测值与 dtype 字节数 `d` 计算，下表以 910_93 的 192 KB 预算）：

```text
G_pad          = ceil(G / 64) * 64                    // fp32 向量 256 B = 64 lane，向上取整到 64 的倍数
single_bytes   = 12·G_pad + 5·G_pad·d                 // 3 个常驻 fp32 行(outRow/combRow/wRow) + 5 个单缓冲队列(residual/output/weight/residual_out/normed)
double_bytes   = single_bytes + 3·G_pad·d             // 流式输入输出队列(残差入、残差出、normed 出)再各加 1 级 ping-pong
if single_bytes > ubSize - 2048            -> SPLIT_D
elif double_bytes <= ubSize - 2048         -> TOKEN/PAIR + double_buffer=1
else                                       -> TOKEN/PAIR + double_buffer=0（单缓冲）
```

| G | dtype | G_pad | 单缓冲 UB 需求 | 双缓冲 UB 需求 | 选择 |
|---:|---|---:|---:|---:|---|
| 2560 | fp16/bf16 | 2560 | 55.0 KB | 70.0 KB | TOKEN/PAIR + 双缓冲 |
| 3072 | fp16/bf16 | 3072 | 66.0 KB | 84.0 KB | TOKEN/PAIR + 双缓冲 |
| 3584 | fp16/bf16 | 3584 | 77.0 KB | 98.0 KB | TOKEN/PAIR + 双缓冲 |
| 4096 | fp16/bf16 | 4096 | 88.0 KB | 112.0 KB | TOKEN/PAIR + 双缓冲 |
| 5120 | fp16/bf16 | 5120 | 110.0 KB | 140.0 KB | TOKEN/PAIR + 双缓冲 |
| 8192 | fp16/bf16 | 8192 | 176.0 KB | 224.0 KB（> 192） | TOKEN + 单缓冲 |
| 2560 | fp32 | 2560 | 42.5 KB | 50.0 KB | TOKEN/PAIR + 双缓冲 |
| 4096 | fp32 | 4096 | 128.0 KB | 176.0 KB | TOKEN/PAIR + 双缓冲 |
| 5120 | fp32 | 5120 | 160.0 KB | 220.0 KB（> 192） | TOKEN + 单缓冲 |
| 8192 | fp32 | 8192 | 256.0 KB（> 192） | — | **SPLIT_D** |
| 195 | fp16/bf16 | 256 | 5.5 KB | 7.0 KB | TOKEN/PAIR + 双缓冲（`DataCopyPad` 尾块） |
| 128 | fp32 | 128 | 4.0 KB | 5.5 KB | TOKEN/PAIR + 双缓冲 |

> 说明：66 条用例中仅 `comb_float32_g0_wide_d_8192_s7` 走 SPLIT_D（精度用例，不进性能子集）；16 条性能用例（bf16/fp16，G∈{2560,3072,3584,4096,5120}）全部落在 TOKEN/PAIR + 双缓冲。`UB_FULL_ROW_LIMIT` 取 8192（bf16/fp16）— fp32 由 `single_bytes` 公式自然落到 `G=8191` 附近，无需硬编码。

**TOKEN / PAIR 判据**：`num_tokens >= core_num` 用 TOKEN；否则（`T < core_num`，如 `T=1,2,3,7,16,17,24,31,32` 等随机/组合用例）用 PAIR。`core_num` 取平台 AIV 核数（910_93：48；`tiling.cpp` 从 `platform_ascendc::PlatformAscendC::GetCoreNumAiv()` 读取，不写死）。

### 3.2 tiling data（`FusedGatedInjectGroupRmsNormTilingData`）

| 字段 | 含义 | 计算方式 |
|---|---|---|
| `num_tokens` | 展平 token 总数 | `residual.numel() / width` |
| `num_streams` | 流数 `H` | `gate.shape[-1]` |
| `group_size` | 单流隐藏维 `G` | `output.shape[-1]` |
| `group_size_align` | 行内 64-lane 对齐长度 | `ceil(G / 64) * 64` |
| `block_factor` | TOKEN 模式：每核 token 数 | `ceil(num_tokens / core_num)` |
| `last_block_factor` | TOKEN 模式：末核 token 数 | `num_tokens - block_factor*(use_core_num-1)` |
| `use_core_num` | 实际启用核数（= BlockDim） | `ceil(num_tokens / block_factor)`（TOKEN）；PAIR 同式用对总数 |
| `pairs_per_core` | PAIR 模式：每核 `(t,h)` 对数 | `ceil(num_tokens*num_streams / core_num)` |
| `last_pairs_per_core` | PAIR 模式：末核对数 | `num_tokens*num_streams - pairs_per_core*(use_core_num-1)` |
| `split_chunk` | SPLIT_D 模式：每遍列块长度 | 64 对齐、满足 `(12+5d)·split_chunk <= ubSize-4096` 的最大 64 倍数（192 KB 下 bf16/fp16 取 8704，fp32 取 6016） |
| `double_buffer` | 1=流式队列 ping-pong | 按 §3.1 预算 |
| `epsilon` | 防除零（fp32 透传） | 属性 |
| `inv_group_size` | `1.0f / G` | 均值系数（fp32） |
| `add_gamma_offset` | 0/1 | 属性 |

`TILING_KEY_IS` 与 `GetTilingKey()` 使用同一 `dtypeKey*10+modeKey`。`BLOCKDIM` 需与 `use_core_num` 一致（`SetBlockDim(use_core_num)`），空 tensor 直接返回成功不 launch。

### 3.3 切核策略

- **TOKEN**：`block_factor = ceil(T / core_num)`，核 `i` 负责 token 区间 `[i·block_factor, min((i+1)·block_factor, T))`；区间内顺序处理，GM 访问是连续大块，利于 HBM 合并。
- **PAIR**：把 `T×H` 个 `(t,h)` 对按行优先展平，核 `i` 负责 `[i·pairs_per_core, min((i+1)·pairs_per_core, T·H))`；每对独立完成「读该流残差行 + 读 `output[t]` 行 + 标量 `gate[t,h]` + `weight[h]` → 写 `residual_out[t,h]`、`normed[t,h]`」，**无需跨核规约与原子操作**；`output[t]` 在 `H` 个对之间存在 L2 复用。
- **SPLIT_D**：核 `i` 处理 token 区间（同 TOKEN）；每个 `(t,h)` 行分两遍扫列块：遍 1 只累加平方和（不写），遍 2 重算 combined 并写出 `residual_out` 与 `normed`。零 HBM 中间量，代价是多读一遍 `residual/output`（仅极端 `G` / fp32 宽维触发，按规格属兜底路径）。

---

## 4. Kernel 设计

### 4.1 总体结构

入口 `op_kernel/fused_gated_inject_group_rms_norm.cpp`：

```cpp
extern "C" __global__ __aicore__ void fused_gated_inject_group_rms_norm(
    GM_ADDR residual, GM_ADDR output, GM_ADDR gate, GM_ADDR weight,
    GM_ADDR normed, GM_ADDR residual_out, GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    // TILING_KEY_IS 分发：10/20/30 -> KernelFusedGatedInjectGroupRmsNorm<T>（TOKEN）
    //                    11/21/31 -> KernelFusedGatedInjectGroupRmsNormPair<T>
    //                    12/22/32 -> KernelFusedGatedInjectGroupRmsNormSplitD<T>
    // T ∈ {half, float, bfloat16_t}；bf16 在 dav_c220 无原生向量算术，统一 Cast 到 fp32
}
```

| 模式 | kernel 类 | 头文件 |
|---|---|---|
| TOKEN | `KernelFusedGatedInjectGroupRmsNorm<T>` | `fused_gated_inject_group_rms_norm.h` |
| PAIR | `KernelFusedGatedInjectGroupRmsNormPair<T>` | `fused_gated_inject_group_rms_norm_pair.h` |
| SPLIT_D | `KernelFusedGatedInjectGroupRmsNormSplitD<T>` | `fused_gated_inject_group_rms_norm_split_d.h` |
| 公共 | `DataCopyRowIn/Out`（`DataCopyPad` 封装）、`CastRowToFp32`、`ReduceSumRow`、常量 | `fused_gated_inject_group_rms_norm_base.h` |

`workspace` 形参按 CANN kernel 签名保留但**不使用**（用户 workspace 为 0）。

### 4.2 TOKEN 模式数据流（主力路径）

Init：按 `GetBlockIdx()` 计算本核 token 区间；分配 UB（见 §4.6）；`Duplicate` 清零 `outRow/combRow/wRow` 的填充尾（`[G, G_pad)`），保证对齐通道永不为脏。

```text
for t in [t_begin, t_end):                       // 本核 token 区间
    CopyIn output[t, 0:G]        -> outRaw       // 1 次 DataCopyPad（含非对齐尾）; double_buffer 时 ping-pong
    Cast(outRaw, outRow)                          // fp32 行，后续 H 条流共用，不再读 GM
    zero_tail(outRow)                             // 填充尾 [G, G_pad) 置 0（仅 G % 64 != 0 时需要）
    LoadGateScalars(gate[t, 0:H]) -> gateF32[H]   // 1 次小 DataCopyPad（H<=8），Cast 到 fp32
    for h in 0..H-1:
        CopyIn residual[t, h, 0:G]  -> resRaw     // MTE2
        CopyIn weight[h, 0:G]       -> wRaw       // MTE2（总宽 H·G 的 weight 在 L2 热命中）
        Cast(resRaw, combRow)                     // combRow = fp32(residual)
        Axpy(combRow, outRow, gateF32[h])         // combRow += gate_h * outRow   （即 combined = residual + gate*output）
        // 1) 写 residual_out（第一次也是唯一一次 cast）
        Cast(combRow, resOutRaw, RINT)            // fp32 -> T
        CopyOut(resOutRaw -> residual_out[t,h,0:G])   // DataCopyPad，MTE3，与后续 V 计算重叠
        // 2) 平方和 -> 均值 -> inv_rms（wRow 暂借作平方临时区，随后被 weight 覆盖）
        Mul(wRow, combRow, combRow)               // fp32 平方
        ReduceSumRow(wRow) -> sumSq               // 整行 fp32 求和（树形 ReduceSum）
        meanSq  = sumSq * inv_group_size
        invRms  = 1.0f / sqrtf(meanSq + epsilon)  // fp32 标量（或 1-lane 向量 Sqrt + Div 后 V_S 取回）
        // 3) gamma 与归一化（fp32）
        Cast(wRaw, wRow)                          // wRow = fp32(weight)
        if add_gamma_offset: Adds(wRow, wRow, 1.0f)
        Muls(combRow, combRow, invRms)            // combined * inv_rms
        Mul(combRow, combRow, wRow)               // * gamma
        Cast(combRow, normRaw, RINT)              // fp32 -> T，一次舍入
        CopyOut(normRaw -> normed[t,h,0:G])       // DataCopyPad，MTE3
```

（`Axpy(dst, src, scalar)`：`dst = dst + scalar·src`，AscendC 向量指令，fp32；若首编发现平台不支持 fp32 `Axpy` 形态，则退回 `Muls(wRow, outRow, gate_h); Add(combRow, combRow, wRow)` 两步，临时区复用 `wRow`，UB 预算不变。）

关键点：

1. **`output` 每 token 只读 1 次**：`H=4/8` 时省掉 `(H-1)/H`（75%/87.5%）的 `output` 读流量；`outRow` 常驻 UB。
2. **`weight` 小且热**：`H·G·d` 最大 40 KB（bf16，H=4,G=5120）～ 80 KB（fp32），整块常驻 L2；每核每 token 重读命中 L2，不占 HBM 带宽（HBM 流量按 1 遍计）。
3. **`residual` 读 1 遍、`normed`/`residual_out` 各写 1 遍**：最小 HBM 流量 `(3·T·H·G + T·G + T·H + H·G)·d`。
4. **残差写出立即发起**：`residual_out` 的 `CopyOut` 紧跟 `combined` 计算，MTE3 与后续平方/归约/`normed` 计算重叠。

### 4.3 PAIR 模式数据流

与 TOKEN 相同的单对流程，只是循环变量是 `(t, h) = divmod(pair_idx, H)`：每次只读 `residual[t,h]`、`output[t]`（L2 命中，最多被 H 核共享）、`gate[t,h]` 标量、`weight[h]`；不保留 token 级 `outRow` 复用（该模式只为小 T 把 48 核填满，T 小时总流量本来就小）。

### 4.4 SPLIT_D 模式（零 workspace 两遍）

```text
// 对每个 (t, h) 行：
sumSq = 0
for c in 0, split_chunk, 2*split_chunk, ... < G:          // 遍 1：只读不写
    CopyIn residual[t,h,c:c+len] -> resRaw; CopyIn output[t,c:c+len] -> outRaw
    Cast -> fp32; comb = res + gate*out; sumSq += ReduceSum(comb*comb)
invRms = 1 / sqrt(sumSq * inv_group_size + epsilon)
for c in 0, split_chunk, ... < G:                        // 遍 2：重算并写出
    CopyIn residual[t,h,c:c+len]; CopyIn output[t,c:c+len]; CopyIn weight[h,c:c+len]
    Cast -> fp32; comb = res + gate*out
    Cast(comb) -> CopyOut residual_out[t,h,c:c+len]
    norm = comb * invRms * (weight + offset) ; Cast -> CopyOut normed[t,h,c:c+len]
```

- 遍 1/遍 2 之间 `invRms` 是标量寄存器/UB 标量，不落 HBM → **workspace = 0**；
- 额外代价：`residual`、`output` 各多读 1 遍（+2·T·H·G·d 与 +T·G·d 量级）；仅在 `G` 超出 UB 整行预算时使用（静态 66 用例中仅 fp32 G=8192 一条）。

### 4.5 dtype 数据通路（全 fp32 计算契约）

| dtype | 输入→fp32 | 计算 | 输出 cast | 说明 |
|---|---|---|---|---|
| bf16 | `Cast` 到 fp32 | 全程 fp32（combined、平方和、均值、inv_rms、`weight+1`、`*inv_rms*gamma`） | 末尾 1 次 `Cast(RINT)` → bf16 | dav_c220 无 bf16 向量算术，必须 cast；单次舍入保证与 fp64 golden 的误差 ≤ 0.5 ULP 量级 |
| fp16 | `Cast` 到 fp32 | 同上 | 末尾 1 次 `Cast` → fp16 | 任务书要求「关键内部累加、归约与仿射变换在 FP32 精度域完成」→ fp16 也走 fp32 通路（不沿用 half 原生算术），与 CPU 契约预验一致 |
| fp32 | 无 cast | 全程 fp32 | 无 cast | — |

### 4.6 UB 布局与对齐

- 常驻 fp32 行：`outRow[G_pad]`、`combRow[G_pad]`、`wRow[G_pad]`（各 `4·G_pad` 字节）；`wRow` 在平方/归约阶段临时存平方值，随后被 `fp32(weight)` 覆盖复用（故不需要额外 `sqRow`）；
- 流式队列（`TQue<TPosition::VECIN/VECOUT>`）：`inRes`、`inOut`、`inW`、`outRes`、`outNorm`，每块 `d·G_pad` 字节（`d∈{2,4}`）；`double_buffer=1` 时入/出各 2 块深；
- 规约工作区：`workBuf`（`ReduceSum` 的 256 B 临时 + 标量槽，共 512 B）；`gate` 标量区 32 B 对齐（`H<=8`，fp32 32 B；`DataCopyPad` 读入后 Cast）；
- §3.1 的预算公式已预留 2 KB 余量（`ubSize - 2048`）覆盖 `workBuf`/gate/对齐开销；首编时按平台 `GetCoreMemSize(UB)` 实测值核对。

**对齐与尾部**：

- GM↔UB 统一走 `DataCopyPad`（`DataCopyExtParams` 指定真实字节数 + 两侧 32B 对齐填充），非 32 B 对齐的 `G=195`（bf16 390 B、fp32 780 B）自动处理；
- 向量计算按 `G_pad = ceil(G/64)*64`（fp32 lane 数 64，256 B/repeat）整块执行；`[G, G_pad)` 填充通道在初始化时置 0，且每条流计算时 `res`/`out`/`weight` 的填充通道保持 0 → 平方和与输出不受污染；写出用 `DataCopyPad` 只写 `G` 个元素（`G*d` 字节）；
- 非 2 的幂维 `2560/3072/3584/5120` 均为 256 的倍数 → 正好是 64 lane 的整数倍 repeats（40/48/56/80 repeats），向量利用率 100%，无尾块。

### 4.7 同步设计

- 队列 `EnQue/DeQue` 建立 MTE2→V、V→MTE3 依赖；`double_buffer=1` 时同一队列两块轮转，MTE2 预取下一流/下一 token 的残差同时 V 处理当前流、MTE3 写出上一流；
- 行内向量链 `Cast → Mul → Add → Mul → ReduceSum → ...` 之间用 `PipeBarrier<PIPE_V>()` 串联；
- 归约结果从 UB 取回标量寄存器：`V_S` / `S_V` 事件对（`SetFlag/WaitFlag<HardEvent::V_S>`），`invRms` 经标量 `1.0f / sqrtf(meanSq + eps)` 或 1-lane 向量 `Sqrt+Div`（首编确认平台标量 `sqrtf` 可用性；不可用则用向量 1-lane `Sqrt`→`Div` 后 `V_S` 取回）；
- 写 `residual_out` 的 `outRes` 队列在每个 `(t,h)` 结束 `DeQue` 回收，保证缓冲复用前 MTE3 已完成。

### 4.8 与仓库已有融合算子的代码复用

- 工程结构、CMake 写法、OpDef / InferShape / tiling / aclnn 两段式接口、`op_api` 的 `L0_DFX + ADD_TO_LAUNCHER_LIST_AICORE`、`RegisterOps.cpp` 的 `EXEC_NPU_CMD` 均对照 `xllm_ops/add_gamma_add_rms_norm`（`docs/zh/add_gamma_add_rms_norm.md`）范式；
- `DataCopyRowIn/Out`（`DataCopyPad` 封装）、`ReduceSumRow` 参考其 `add_gamma_add_rms_norm_base.h` 的 `DataCopyCustom` / `ReduceSumCustom` 思路重写为「单行 dtype→fp32→归约」的最小集合（不照搬 5 模式状态机，本算子只有 3 个正交模式）；
- 不动 `add_gamma_add_rms_norm` 原算子任何文件，新增目录独立演进。

---

## 5. 数值契约

| 环节 | 契约 | 误差来源 |
|---|---|---|
| 门控注入 | `comb = fp32(residual) + fp32(gate) * fp32(output)`（fp32 FMA 序：`tmp = gate*out` 再 `+res`） | 输入到 fp32 无损；fp32 乘加 1 次舍入 |
| 平方和 | `Σ fp32(comb_j^2)`，`ReduceSum` 树形归约（fp32） | 归约序与 fp64 不同，相对误差 ~O(√G·2^-24) |
| 均值/eps | `mean = sum * (1/G)`（fp32）、`mean + fp32(epsilon)`（fp32） | 2 次 fp32 舍入 |
| rsqrt | `inv_rms = 1.0f / sqrt(mean + eps)`（fp32） | fp32 1–2 ULP |
| gamma | `fp32(weight) + (add_gamma_offset ? 1.0f : 0.0f)`（fp32） | fp32 1 次舍入 |
| 归一化 | `normed = comb * inv_rms * gamma`（fp32，先乘 inv_rms 再乘 gamma） | fp32 2 次舍入 |
| 输出 | `residual_out = cast_dtype(comb)`；`normed = cast_dtype(normed_f32)`，各 **1 次** RINT 舍入 | 目标 dtype 0.5 ULP |

- 全部中间量不落回 16-bit；与 `golden.py`（float64）的差值上界 ≈ fp32 计算误差 + 0.5 ULP(dtype)，远低于任务书 §3.2 的 `rtol=atol=2^-7 / 2^-8 / 2^-13`（0.99 matched）；
- **CPU 契约预验实测**（`verify_cpu.py`，按上表仿真，对 float64 golden）：66/66 用例 PASS，`matched_ratio` 全为 1.000000；最大绝对误差 bf16 0.0605（<0.1）、fp16 0.0039（<5e-2）、fp32 1.96e-6（<1e-2）；明细 `测试用例包\cpu_verify_report.json`；
- 确定性：无原子操作、无跨核规约，逐 bit 可复现。

---

## 6. 性能设计

### 6.1 带宽 Roofline（理论下限 vs 达标门槛）

最小 HBM 流量 `Bytes_min = (3·T·H·G + T·G + T·H + H·G) · d`；理论下限 `t_roof = Bytes_min / 3.2 TB/s`（Atlas 800T A3 单卡 HBM 带宽标称 3.2 TB/s）。达标门槛：vs `torch_npu` 逐例 ≥4.5× → 允许耗时 `baseline_torch/4.5`；vs `vllm-ascend` 逐例 ≥1.50× → 允许耗时 `baseline_vllm/1.5`。取两者更紧者：

| case | dtype | T | H | G | 最小流量 MB | roofline µs | torch_npu µs | vllm-ascend µs | 允许耗时(vs torch) | **允许耗时(vs vllm)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prefill_t256_h4_g2560 | bf16 | 256 | 4 | 2560 | 17.1 | 5.3 | 176.03 | 44.55 | 39.1 | 29.7 |
| prefill_t512_h4_g2560 | bf16 | 512 | 4 | 2560 | 34.1 | 10.7 | 226.12 | 69.24 | 50.2 | 46.2 |
| prefill_t1024_h4_g2560 | bf16 | 1024 | 4 | 2560 | 68.2 | 21.3 | 445.24 | 133.99 | 98.9 | 89.3 |
| prefill_t2048_h4_g2560 | bf16 | 2048 | 4 | 2560 | 136.4 | 42.6 | 921.57 | 257.99 | 204.8 | 172.0 |
| prefill_t3072_h4_g2560 | bf16 | 3072 | 4 | 2560 | 204.5 | 63.9 | 1645.38 | 416.73 | 365.6 | 277.8 |
| prefill_t4096_h4_g2560 | bf16 | 4096 | 4 | 2560 | 272.7 | 85.2 | 2455.01 | 583.60 | 545.6 | 389.1 |
| stream2_t512_g2560 | bf16 | 512 | 2 | 2560 | 18.4 | 5.7 | 166.38 | 38.59 | 37.0 | 25.7 |
| stream2_t2048_g2560 | bf16 | 2048 | 2 | 2560 | 73.4 | 22.9 | 366.31 | 138.26 | 81.4 | 92.2 |
| stream8_t256_g2560 | bf16 | 256 | 8 | 2560 | 32.8 | 10.3 | 218.05 | 74.07 | 48.5 | 49.4 |
| stream8_t1024_g2560 | bf16 | 1024 | 8 | 2560 | 131.1 | 41.0 | 717.91 | 260.78 | 159.5 | 173.9 |
| dim3072_t1024_h4 | bf16 | 1024 | 4 | 3072 | 81.8 | 25.6 | 453.18 | 134.48 | 100.7 | 89.7 |
| dim3584_t1024_h4 | bf16 | 1024 | 4 | 3584 | 95.5 | 29.8 | 606.72 | 135.26 | 134.8 | 90.2 |
| dim4096_t1024_h4 | bf16 | 1024 | 4 | 4096 | 109.1 | 34.1 | 699.47 | 121.64 | 155.4 | 81.1 |
| dim5120_t512_h4 | bf16 | 512 | 4 | 5120 | 68.2 | 21.3 | 432.84 | 103.86 | 96.2 | 69.2 |
| fp16_t512_h4_g2560 | fp16 | 512 | 4 | 2560 | 34.1 | 10.7 | 228.38 | 66.39 | 50.8 | 44.3 |
| fp16_t2048_h4_g2560 | fp16 | 2048 | 4 | 2560 | 136.4 | 42.6 | 880.17 | 246.38 | 195.6 | 164.3 |

**结论**：允许耗时平均约为 roofline 的 3.9×（roofline / 允许耗时均值 ≈ 0.257）——达标不要求打满带宽，只要把**有效带宽做到理论峰值的 ~26% 以上**且无额外流量放大。基线（vllm-ascend）在 t256 上 44.55 µs 对应有效带宽仅 0.38 TB/s（12%），说明其瓶颈在重复访存/向量利用/多流处理；我们的设计把这三个问题直接消掉（见 §6.2）。

### 6.2 针对性优化点

| # | 优化 | 作用 | 对应痛点 |
|---|---|---|---|
| 1 | **单核全融合**：注入 + RMSNorm + gamma 一次 kernel 下发，中间量零 HBM 往返、零 workspace | 去掉十余次 kernel 下发与 T·H·G 级中间读写 | 常规组合路径 |
| 2 | **`output` 行 token 级 UB 复用**：每 token 读 1 次 `output` 行（fp32 常驻 `outRow`），H 条流共用 | 省 `(H-1)·T·G·d` 读流量（H=8 省 87.5% 的 output 读） | vllm-ascend 多流重复访存 |
| 3 | **`weight` 小体积 L2 常驻**：`H·G·d ≤ 40 KB(bf16) / 80 KB(fp32)`，per-(t,h) 重读命中 L2；后续可加「权重驻 UB」模式（当 `H·G·4 ≤ UB 余量`，如 H=1 或小 G） | 权重不占 HBM 带宽 | 多流重复访存 |
| 4 | **256 B 满宽向量**：fp32 64-lane/repeat；`2560/3072/3584/5120` 均为 64 的整数倍（无尾 repeat）；尾部 `195` 等用零填充到 64 lane 整数倍，向量效率 100% | 消除非 2 的幂维的向量利用率损耗 | 非 2 的幂维难点 |
| 5 | **全 fp32 单次 cast 通路**：bf16/fp16 载入 cast 一次、写出 cast 一次；无 bf16 双重舍入 | 精度最优 + 少 2 次 cast 的向量开销 | 精度与算力效率 |
| 6 | **流式队列 ping-pong 双缓冲**（budget 允许时）+ `residual_out` 写完即发起 | MTE2/MTE3 与 V 重叠，隐藏访存延迟 | 带宽逼近 |
| 7 | **`T < core_num` 时 PAIR 模式把 `T·H` 个对铺满 48 核** | 小 T（Decode/MTP）不闲置核，避免性能断崖 | 全量程稳定 |
| 8 | **TOKEN 模式按 token 连续区间切核**（`block_factor = ceil(T/core_num)`） | GM 访问连续大块，HBM 合并最好；无跨核同步/原子 | 带宽逼近 |
| 9 | **SPLIT_D 两遍零 workspace 兜底** | 任意 `G`（动态 shape）均为正确路径，不申请 HBM 中间量 | 零 workspace 约束 |

### 6.3 性能测量方法（任务书 §3.3）

- 单卡独占空闲：`ASCEND_RT_VISIBLE_DEVICES=0`；预热 15–20 次，连续测量 30–200 次；
- 口径：`msprof` / `torch_npu.profiler` 的 `kernel_details.csv` 中 `Device Duration(us)`，单次调用设备侧累计平均 Device task 耗时（μs），不计输入准备与 host 调度；
- 每个性能用例同时记录：本算子耗时、双基线加速比（vs torch_npu 阈值 4.5×/6.0×均值；vs vllm-ascend 阈值 1.50×/1.80×均值）、是否达标；
- 全量程曲线：T=256→4096、H=2/4/8、G=2560→5120、dtype bf16/fp16；无断崖判据（相邻规模耗时随流量线性增长、加速比不塌方）。

---

## 7. 编译与部署

遵循目标仓 `xLLM-AI/xllm-ops` 现有工程规范（对照 `add_gamma_add_rms_norm` 的构建方式）：

```bash
# 仓库根目录（xllm-ops），指定算子（分号分隔可含同 vendor 其它算子）与 SoC
bash build.sh --pkg --ops="fused_gated_inject_group_rms_norm" --soc="ascend910_93"

# 安装自定义算子包（否则 vendor 里的 kernel 仍是旧包）
./build_out/cann-ops-xllm-custom_linux-aarch64.run --quiet --nox11 --force

# 使能环境（CANN 9.1.0 路径按实际安装）
source /usr/local/Ascend/cann-9.1.0/opp/vendors/custom_xllm_math/bin/set_env.bash

# 运行测试（NPU）
python -m pytest -q test/python_test/test_fused_gated_inject_group_rms_norm.py -s
```

注意事项（沿用仓库经验）：

- `build/binary` 是增量目录，kernel 源码改动后先 `mv build/binary build/binary_prev_<tag>` 再构建，否则 `.o` 不重编；
- 正式出包必须把同 vendor 的所有算子一起构建（只构建单算子时 vendor 包会缺其它自定义算子）；
- `--soc="ascend910_93"` 对应 Atlas 800T A3；`CMakeLists` 的 `add_ops_compile_options` 已按参考算子配置 `--cce-auto-sync=off -Wno-deprecated-declarations -Wno-error`（同步事件在 kernel 中显式管理）。

---

## 8. 已知限制与后续工作

| 限制 | 影响 | 后续 |
|---|---|---|
| **尚未在 A3 上编译/实测** | `op_host/op_kernel` 代码按 CANN 9.1 / dav_c220 API 编写但未经 `bisheng` 编译；`ReduceSum` 工作区、标量 `sqrt` 通路、`DataCopyPad` 参数需首编微调 | HiDevLab 资格 / 租卡到位后 ≤1 卡时打通编译，再跑 66 精度 + 16 性能 |
| 仅配置 `ascend910_93` | 未在 ascend910b/950 声明 | 若社区需要再评估 UB 与对齐分支 |
| fp32 `G=8192` 走 SPLIT_D | 多读 1 遍输入，非性能路径（精度用例 `comb_float32_g0_wide_d_8192_s7`） | 若需性能可考虑 fp32 专用单缓冲整行（需 ≥256 KB UB，A3 192 KB 不可行） |
| bf16/fp16 全 fp32 通路 | 相对「half 原生算术」多消耗向量指令但精度更优；fp16 输入若超过 65504 已在输入 dtype 溢出（不在测试范围） | 视 A3 实测决定是否对 fp16 恢复 half 原生乘法优化（需保持 §3.2 容差） |
| 未接图模式（GE） | 仅 torch_npu 单算子调用 | 后续补 GE 融合规则注册 |
| `fact` 层面：无 `shared_init` 等 | — | — |
| SPLIT_D 两遍的 `output` 复用 | 遍 1/遍 2 各自读 `output` 行（未做行缓存） | 若出现宽维性能需求再优化 |

---

## 9. 文件清单

（路径相对 `xllm_ops/fused_gated_inject_group_rms_norm/`；随交付件落盘的骨架在 `交付件/impl/fused_gated_inject_group_rms_norm/`，目录结构与之逐文件对应）

| 文件 | 作用 |
|---|---|
| `CMakeLists.txt` | 算子目录入口，转发 `op_host/CMakeLists.txt`（与仓库各算子一致） |
| `op_host/CMakeLists.txt` | `add_op_to_compiled_list()`、`target_sources(op_host_aclnnExc ...)` 注册 `_def.cpp`、`add_ops_compile_options(OP_NAME FusedGatedInjectGroupRmsNorm ...)`、`add_modules_sources` |
| `op_host/fused_gated_inject_group_rms_norm_def.cpp` | 算子原型 `OpDef`：4 入 2 出、3 dtype（FLOAT16/FLOAT/BF16）、2 属性（`epsilon` 默认 1e-6、`add_gamma_offset` 默认 true）、`AutoContiguous`、`AICore().AddConfig("ascend910_93")`、动态 shape/rank 支持 |
| `op_host/fused_gated_inject_group_rms_norm_infershape.cpp` | InferShape：`normed/residual_out` 形状 = `residual`；InferDataType：输出 dtype = `residual` dtype |
| `op_host/fused_gated_inject_group_rms_norm_tiling.h` | `FusedGatedInjectGroupRmsNormTilingData` 字段定义、`CompileInfo`、`REGISTER_TILING_DATA_CLASS` |
| `op_host/fused_gated_inject_group_rms_norm_tiling.cpp` | 参数校验（rank、前导维、末维、dtype 一致、epsilon>0）、模式选择（TOKEN/PAIR/SPLIT_D）、UB 预算与双缓冲判定、切核、tiling key、`SetTilingData/SetBlockDim`、空 tensor 处理 |
| `op_host/fused_gated_inject_group_rms_norm_error_log.h` | 错误码与日志宏（对照参考算子） |
| `op_host/op_api/fused_gated_inject_group_rms_norm.h/.cpp` | L0 封装 `l0op::FusedGatedInjectGroupRmsNorm`：`OP_TYPE_REGISTER` + `ADD_TO_LAUNCHER_LIST_AICORE`（4 入 2 出 + 2 属性） |
| `op_host/op_api/aclnn_fused_gated_inject_group_rms_norm.h/.cpp` | 两段式 aclnn 接口：空指针/dtype/形状/rank 校验、空 tensor 快速返回、`Contiguous`、调 `l0op`、`ViewCopy`、`GetWorkspaceSize()`（期望 0） |
| `op_kernel/fused_gated_inject_group_rms_norm.cpp` | kernel 入口，按 tiling key（9 个：10/20/30、11/21/31、12/22/32）分发 |
| `op_kernel/fused_gated_inject_group_rms_norm_base.h` | 公共常量（UB 预算、64 lane）、`DataCopyRowIn/Out`（`DataCopyPad` 封装）、`CastRow`、`ReduceSumRow`、标量 rsqrt 辅助 |
| `op_kernel/fused_gated_inject_group_rms_norm.h` | TOKEN 模式 kernel 类（`output` 行复用、`weight` per-row 载入、fp32 单次 cast、双缓冲） |
| `op_kernel/fused_gated_inject_group_rms_norm_pair.h` | PAIR 模式 kernel 类（`(t,h)` 对铺满核） |
| `op_kernel/fused_gated_inject_group_rms_norm_split_d.h` | SPLIT_D 两遍零 workspace kernel 类 |
| `docs/zh/fused_gated_inject_group_rms_norm.md` | 本设计文档（随 PR 提交到仓库 `docs/zh/`） |
| `README.md` | 算子说明、编译/安装/调用/自验命令、当前状态（未上 A3） |
| `tests/README.md` | 测试说明（用例包位置、pytest 用法、与 AscendOpTest 的关系） |
| `tests/test_fused_gated_inject_group_rms_norm.py` | pytest：形状/dtype/属性参数化回归（NPU 时走 custom_ops，无 NPU 时 skip），golden 用 §2.1 公式（float32 契约） |
| `tests/verify_against_golden.py` | 通用校验器：给定 actual 输出 bin 与 `golden/`，按 §3.2 混合容差输出逐例 PASS/FAIL（上机自验用） |
| `tests/bench_fused_gated_inject_group_rms_norm.py` | 16 条性能用例计时脚本（torch_npu.profiler / kernel_details.csv，输出 perf_report.json） |
| `tests/example_usage.py` | 调用示例（residual/output/gate/weight → normed/residual_out） |

**配套交付件（`交付件/` 下）**：`01_算子设计文档_FusedGatedInjectGroupRmsNorm.md`（本文）、`2.1 精度自验证报告.xlsx` / `2.2 精度自验证日志.log` / `3.1 性能自验证报告.xlsx` / `3.2 性能自验证日志.log` / `4.1 内存自验证报告.xlsx` / `4.2 内存自验证日志.log`（骨架，待 A3 实测回填）、`测试用例包/`（`readme.md` + 66 用例 inputs/golden + facts/清单/perf + `verify_cpu.py` 预验）、`impl/fused_gated_inject_group_rms_norm/`（工程骨架）。

---

## 10. 验证方法

| 层 | 内容 | 状态 / 证据 |
|---|---|---|
| L0 语义与数据 | `generate_data.py --suite all` 生成 66 条 inputs；`make_golden.py` 以 float64 参考生成 66×2 golden | 已跑：266 输入文件 770,024,965 B；133 golden 文件 1,219,697,129 B；`测试用例包\inputs\manifest.json`、`golden\manifest.json` |
| L1 数值契约（CPU 仿真） | `verify_cpu.py`：fp32 计算 + 单次 cast 仿真结果 vs float64 golden，按 §3.2 混合容差 66 条判定 | **已跑：66/66 PASS**，75.5 s，`测试用例包\cpu_verify_report.json` / `cpu_verify.log` |
| L2 上板精度（A3） | AscendOpTest / pytest 跑 66 条（3 dtype），`normed`、`residual_out` 逐元素混合容差 | **待 A3**（HiDevLab 资格开通 / 租卡后） |
| L3 上板性能（A3） | 16 条固定用例：torch_npu.profiler `kernel_details.csv` Device Duration，双基线加速比 | **待 A3** |
| L4 内存/workspace | `aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize` `*workspaceSize == 0`；输入/输出字节统计 | **待 A3**（静态可核：kernel 未引用 workspace） |
| L5 确定性 | 同输入重复 5 次逐 bit 对比 | **待 A3** |

—— Yuren1231（GitCode）｜2026-12-18｜v0.1