<!-- Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0 -->

# FusedQkvRmsnormRope 算子设计

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Ascend 950PR/Ascend 950DT | √ |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | √ |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | × |

实现说明：

- Ascend 950（`DAV_3510`，arch35）走 `CATLASS_ARCH=3510` 路径：32 AIC / 64 AIV，
  `TileM=256 / TileN=256 / TileK=256`，4 个 workspace slot，Cube 使用
  `MmadPingpongTlaMulti<Ascend950, ...>`。
- Atlas A3（`ascend910_93`，arch22）走 `CATLASS_ARCH=2201` 路径：24 AIC / 48 AIV，
  `TileM=128 / TileN=128 / TileK=256`，2 个 workspace slot，Cube 使用
  `MmadAtlasA2Pingpong`。
- 本文的性能与上板数据在 Ascend 950DT 上采集；A3 路径由同一份源码按 arch22 编译。

## 功能说明

`FusedQkvRmsnormRope` 把 QKV 投影、QK-RMSNorm 与 RoPE 融合成一个 mixed kernel：

```text
1. QKV Projection : x[1,rows,hidden] @ weight^T -> [rows,(qHeads+2*kvHeads)*128] bf16
2. Q/K Bias       : 可选 q_bias / k_bias，在 fp32 上累加
3. QK-RMSNorm     : q、k 按 head 做 RMSNorm（q_gamma / k_gamma 独立，eps=1e-6）
4. RoPE           : q、k 做 NeoX 半分化旋转（cos/sin 由 positions 从 cache 直接 gather）
5. V              : 原始 bf16 投影结果直通输出，不做 bias / norm / rope
```

对应原始小算子链路：

| 原始小算子 | 本算子中的实现 |
| --- | --- |
| `MatMulV3`（`x @ weight^T`） | Cube GEMM，FIX 阶段把 fp32 累加结果舍入为 bf16 |
| `precompute_rope_cos_sin_kernel` | 去掉独立 kernel，Vector 按 `positions` 直接从 `cos_sin_cache` gather |
| `split_qkv_rmsnorm_rope_simt_kernel` | Vector 阶段按 head 切分并完成 bias / RMSNorm / RoPE / V 直通 |

融合收益来自四点：

1. **3 个 kernel 收成 1 个**：省去 2 次 kernel 下发与调度；
2. **去掉 precompute 输出张量**：不再单独生成 `[rows, rope_dim]` 的 cos/sin 中间结果；
3. **Cube / Vector tile 级流水**：Cube 通过 per-core workspace slot 把投影 tile 交给两个 AIV，
   下一 tile 的 MTE2 / MTE1 / MMA 与上一 tile 的 FIX / Vector 处理重叠；
4. **中间投影按 tile 交接**：workspace 为每核固定 slot 的小缓冲，而不是整块
   `[rows, columns]` 中间张量，工作集更小、更容易命中 L2。

权重列布局（`weight` 按行存储，每行 `hidden` 个元素，每 128 行为一个 head）：

```text
weight rows = [ Q_0 ... Q_(qHeads-1) | K_0 V_0 | K_1 V_1 | ... | K_(kvHeads-1) V_(kvHeads-1) ]
```

即 Q 头连续排列，KV 头按 `(K_i, V_i)` 逐 head 交错；每个 head 固定 128 列。
`q_bias` 对应 `qHeads*128` 个元素，`k_bias` 对应 `kvHeads*128` 个元素，V 无 bias。

## 符号与形状

```text
rows      = x.dim(1)，要求 > 0（rows=0 由 aclnn 封装短路返回空输出）
hidden    = x.dim(2) = weight.dim(1)，要求 > 0
headDim   = 128（固定）
qHeads    = Q 头数，要求 > 0
kvHeads   = KV 头数，要求 > 0
columns   = weight.dim(0) = (qHeads + 2*kvHeads) * 128
ropeDim   = 参与 NeoX 旋转的维度数，要求 ∈ {32, 64, 96, 128}（即 0 < ropeDim <= 128 且 % 32 == 0）
maxPos    = cosSinCache.dim(0)，要求 > 0
cacheStride = cosSinCache.dim(1)，要求 == ropeDim * 2
cosSinCache 每行布局：[cos(half), sin(half), 未使用区(ropeDim)]
            half = ropeDim / 2；kernel 只读每行前 ropeDim 个 float
positions = [rows] int64，值必须在 [0, maxPos) 内
hasBias   = 0/1；为 1 时 q_bias 与 k_bias 必须同时提供且形状精确匹配
```

张量形状与 dtype：

| 张量 | 形状 | dtype | 说明 |
| --- | --- | --- | --- |
| `x` | `[1, rows, hidden]` | bf16 | batch 固定为 1 |
| `weight` | `[columns, hidden]` | bf16 | Q 头后接 `(K_i, V_i)` 交错列布局 |
| `q_gamma` | `[128]` | bf16 | Q RMSNorm gamma |
| `k_gamma` | `[128]` | bf16 | K RMSNorm gamma |
| `cos_sin_cache` | `[max_pos, 2*rope_dim]` | fp32 | 每行前 `rope_dim` 个有效 |
| `positions` | `[rows]` | int64 | 位置索引 |
| `q_bias`（可选） | `[q_heads*128]` | bf16 | `has_bias=1` 时必填 |
| `k_bias`（可选） | `[kv_heads*128]` | bf16 | `has_bias=1` 时必填 |
| `q` | `[rows, q_heads*128]` | bf16 | 2D 展平输出 |
| `k` | `[rows, kv_heads*128]` | bf16 | 2D 展平输出 |
| `v` | `[rows, kv_heads*128]` | bf16 | 原始投影直通 |

各项约束与校验情况（host tiling 校验失败时通过 `OPS_LOG_E` 打印期望值与实际值，并返回 `GRAPH_FAILED`）：

| 项 | 约束 | 违反时 |
| --- | --- | --- |
| 输入 dtype | `x`/`weight`/`q_gamma`/`k_gamma` 必须 bf16；`cos_sin_cache` 必须 fp32；`positions` 必须 int64；`has_bias=1` 时 `q_bias`/`k_bias` 必须 bf16 | `GRAPH_FAILED`（tiling 内 `CheckDtype` 显式校验并打印期望/实际 dtype） |
| 输出 dtype | `q`/`k`/`v` 必须 bf16 | `GRAPH_FAILED`（tiling 内 `CheckDtype` 显式校验） |
| `x` rank / batch | rank=3，`x.dim(0) == 1` | `GRAPH_FAILED` |
| `rows` | `> 0` 且 `<= INT32_MAX` | `GRAPH_FAILED`（rows=0 由 aclnn 封装短路） |
| `hidden` | `> 0` 且 `<= INT32_MAX`，`x.dim(2) == weight.dim(1)` | `GRAPH_FAILED` |
| `weight` | rank=2，`weight.dim(0) > 0` 且 `<= INT32_MAX`，`weight.dim(0) == (qHeads+2*kvHeads)*128` | `GRAPH_FAILED` |
| `q_heads` / `kv_heads` | 均 `> 0` 且 `<= INT32_MAX/128` | `GRAPH_FAILED` |
| `rope_dim` | `> 0`、`<= 128`、`% 32 == 0` | `GRAPH_FAILED` |
| `has_bias` | `0` 或 `1` | `GRAPH_FAILED` |
| `q_gamma` / `k_gamma` | rank=1，形状 `[128]` | `GRAPH_FAILED` |
| `cos_sin_cache` | rank=2，`maxPos > 0`，`stride == ropeDim*2` | `GRAPH_FAILED` |
| `positions` | rank=1，形状 `[rows]` | `GRAPH_FAILED` |
| `q_bias` / `k_bias` | `has_bias=1` 时 rank=1，形状分别为 `[qHeads*128]`、`[kvHeads*128]` | `GRAPH_FAILED` |
| 平台核数 | `aicNum>=32 && aivNum>=64` 或 `aicNum>=24 && aivNum>=48` | `GRAPH_FAILED` |
| `positions` 取值 | 必须在 `[0, maxPos)` | host 不校验，越界会读越界 |

## 接口

aclnn 接口由 opbuild 依据 OpDef 自动生成（本算子不手写 `op_api/`）：

```cpp
// 生成物，签名由 OpDef 的 input/attr/output 顺序决定
aclnnStatus aclnnFusedQkvRmsnormRopeGetWorkspaceSize(
    const aclTensor *x, const aclTensor *weight,
    const aclTensor *qGamma, const aclTensor *kGamma,
    const aclTensor *cosSinCache, const aclTensor *positions,
    const aclTensor *qBias, const aclTensor *kBias,
    int64_t qHeads, int64_t kvHeads, int64_t ropeDim, int64_t hasBias,
    aclTensor *qOut, aclTensor *kOut, aclTensor *vOut,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnFusedQkvRmsnormRope(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
    aclrtStream stream);
```

属性：

| 属性 | 类型 | 默认 | 取值约束 | 说明 |
| --- | --- | --- | --- | --- |
| `q_heads` | Int | 必填 | `> 0` | Q 头数 |
| `kv_heads` | Int | 必填 | `> 0` | KV 头数（K/V 各 `kv_heads` 个头） |
| `rope_dim` | Int | 必填 | `0 < rope_dim <= 128` 且 `% 32 == 0` | 参与旋转的维度数；`< 128` 时其余维度经 norm*gamma 直通 |
| `has_bias` | Int | 0 | `0` 或 `1` | 为 1 时启用 Q/K bias |

workspace：

- host 侧设置 `workspace[0] = GetLibApiWorkSpaceSize() + userWorkspaceBytes`；
- arch35：`userWorkspaceBytes = 32 * 4 * 256 * 256 * 2 = 16,777,216 B`（16 MB）；
- arch22：`userWorkspaceBytes = 24 * 2 * 128 * 128 * 2 = 1,572,864 B`（1.5 MB）；
- arch35 kernel 用 `GetUserWorkspace(workspace)` 跳过 libApi 保留区，`workspaceOffset = 0`；
- arch22 kernel 在 workspace 上显式加 `data.workspaceOffset`（即 libApi 大小）。

PyTorch 侧封装（`test/python_test/RegisterOps.cpp` + `custom_ops.py`）：

```python
custom_ops.fused_qkv_rmsnorm_rope_npu(
    x, weight, q_gamma, k_gamma, cos_sin_cache, positions,
    q_bias=None, k_bias=None,
    q_heads=32, kv_heads=8, rope_dim=128, has_bias=0)
# -> (q, k, v)
```

封装侧校验 `x.dim() == 3`，并按 `[rows, q_heads*128]`、`[rows, kv_heads*128]`、
`[rows, kv_heads*128]` 分配三个 bf16 输出。

## 算法

对每行 `r`、每个 head（128 维）：

```text
P = X @ W^T                         # bf16 MMA，fp32 累加，FIX 舍入为 bf16
                                    # 与独立 MatMulV3 的 bf16 输出边界一致

q = P[:, Q 区]                       # bf16 -> fp32
k = P[:, K 区]                       # bf16 -> fp32
if has_bias:
    q += q_bias[head]
    k += k_bias[head]

# RMSNorm（fp32，eps 固定 1e-6）
mean_sq = (1/128) * sum_i q_i^2
inv_rms = 1 / sqrt(mean_sq + 1e-6)
q = q * inv_rms * gamma_q
（k 同理，使用 k_gamma）

# NeoX 半分化 RoPE（fp32，half = rope_dim / 2）
for i in [0, half):
    out[i]        = q[i] * cos[i] - q[i+half] * sin[i]
    out[i+half]   = q[i+half] * cos[i] + q[i] * sin[i]
for i in [rope_dim, 128):
    out[i]        = q[i] * inv_rms * gamma_q[i]   # 未参与旋转，norm*gamma 直通

q_out = bf16_rint(out)               # 仅末尾一次 bf16 舍入
（k 同理）

v = P[:, V 区]                       # 原始 bf16 投影，直接写回
```

其中 `cos = cos_sin_cache[positions[r], 0:half]`，
`sin = cos_sin_cache[positions[r], half:rope_dim]`。

数值边界：

- 投影结果先经 FIX 从 fp32 舍入到 bf16，再进入 Vector 的 fp32 链路，
  与「独立 MatMulV3 输出 bf16，再由后续小算子读入」的舍入边界一致；
- bias、RMSNorm、RoPE 全程 fp32；gamma / bias 在每个 head 处理前 cast 到 fp32；
- V 不经过任何向量计算，直接按 bf16 搬运。

## 内存布局与 workspace

### 权重与输出

- `x`：`[1, rows, hidden]` 行主序，行步长 `hidden`；
- `weight`：`[columns, hidden]` 行主序，每 128 行对应一个 head；
  Cube 计算 `x @ weight^T` 时把 `weight` 视为 `ColumnMajor(hidden, columns)`；
- 输出 `q/k/v`：2D 展平行主序，行步长分别为 `qHeads*128`、`kvHeads*128`、`kvHeads*128`；
- 写回按 head 做 2D `DataCopy`：每次搬 `active` 行 × 128 bf16（256 B），
  行间目的 stride 为 `(output_hidden - 128) / 16` 个 32 B block。

### Workspace slot

每个 AIC 拥有 `kWorkspaceSlots` 个 `TileM × TileN` bf16 tile，与其两个 AIV 共享：

```text
slot = iteration % kWorkspaceSlots
cube 写偏移   = (core * kSlots + slot) * TileM * TileN
vector 读偏移 = (core * kSlots + slot) * TileM * TileN
              + (subcore * (TileM/2) + local_row) * TileN + hb * 128
```

| 配置 | `kBlocks` | `TileM` | `TileN` | `kSlots` | 每核 slot 大小 | 用户 workspace |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arch35（Ascend 950） | 32 | 256 | 256 | 4 | 128 KB | 16 MB |
| arch22（Ascend 910_93） | 24 | 128 | 128 | 2 | 32 KB | 1.5 MB |

Cube 把 fp32 累加结果经 FIX 舍入为 bf16 写入 workspace slot；两个 AIV 各处理
`TileM/2` 行（`subcore=0` 处理上半，`subcore=1` 处理下半），每个 `TileN` 覆盖
`TileN/128` 个 head block（arch35 为 2，arch22 为 1）。

### UB 布局（Vector 阶段）

两个 AIV 使用相同的 UB 布局，按 64 行 × 128 列为一个 batch 组织（总占用 234,496 B）：

| 区域 | 字节范围 | 大小 | 内容 |
| --- | --- | ---: | --- |
| `tile0` | `[0, 16384)` | 16 KB | 64×128 bf16 投影 tile |
| `value` | `[16384, 49152)` | 32 KB | 64×128 fp32 工作区 |
| `frequency` | `[49152, 114688)` | 64 KB | 128×128 fp32 cos/sin（任务内跨 head 共享） |
| `products` | `[114688, 180224)` | 64 KB | 4×64×64 fp32 RoPE 乘积 / 平方暂存 |
| `tile1` | `[180224, 196608)` | 16 KB | 第二块投影 tile（双缓冲） |
| `output1` | `[196608, 212992)` | 16 KB | 第二块输出 buffer（双缓冲） |
| `output0` | `[212992, 229376)` | 16 KB | 64×128 bf16 输出 |
| 小缓冲 | `[229376, 234496)` | 5 KB | gamma/bias fp32、sum、ones、inverse、positions 等 |

其中 `pos_buf` 可容纳 128 个 int64，对应 arch35 每个 subcore 最多 `TileM/2=128` 行；
`frequency` 按行步长 128 个 fp32（512 B）存放，`rope_dim < 128` 时只写每行前
`rope_dim` 个元素。

## Tiling

### 平台配置

host 根据平台 AIC/AIV 核数选择固定 tile 配置（kernel 按 arch 编译期固定
`kBlocks/kTileM/kTileN`，host 只负责选择匹配配置并设置 blockDim）：

| 条件 | `blocks` | `tileM` | `tileN` | `tileK` | `workspaceSlots` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `aicNum >= 32 && aivNum >= 64`（950） | 32 | 256 | 256 | 256 | 4 |
| `aicNum >= 24 && aivNum >= 48`（A3） | 24 | 128 | 128 | 256 | 2 |
| 其余 | — | — | — | — | 报错 `GRAPH_FAILED` |

`SetBlockDim(cfg.blocks)`，`SetTilingKey(0)`（单一 kernel 入口，无 `TILING_KEY_IS` 分支）。

### TilingData 字段

| 字段 | 含义 |
| --- | --- |
| `rows` | `x.dim(1)` |
| `hiddenSize` | `weight.dim(1)` |
| `qHeads` / `kvHeads` | 属性透传 |
| `ropeDim` | 属性透传 |
| `hasBias` | 属性转 0/1 |
| `columns` | `weight.dim(0) = (qHeads+2*kvHeads)*128` |
| `workspaceOffset` | `platform.GetLibApiWorkSpaceSize()`（arch22 使用） |

### 任务划分与 L2 分组

```text
row_tiles    = ceil(rows / TileM)
column_tiles = ceil(columns / TileN)
tasks        = row_tiles * column_tiles

for task = core; task < tasks; task += blockDim:
    coord = MapTask(task)
```

`MapTask` 把列 tile 按 `kColGroup = 8` 分组，组内按「行优先」展开：

```text
for group in 0, 8, 16, ...:
    width      = min(8, column_tiles - group)
    groupTasks = row_tiles * width
    if rem < groupTasks:
        row_tile    = rem / width
        column_tile = group + rem % width
```

这样同一时刻 32 个核处理的是相邻的 4 个 row tile × 8 个 column tile，
共享约 24 MB 的输入/权重工作集，避免所有核同时流式扫完整权重和 `x`。

主场景（rows=9008，hidden=4096，qHeads=32，kvHeads=8）：

```text
columns = (32 + 2*8) * 128 = 6144
arch35: row_tiles = ceil(9008/256) = 36, column_tiles = 6144/256 = 24, tasks = 864
        每核任务数 = 864 / 32 = 27
arch22: row_tiles = ceil(9008/128) = 71, column_tiles = 6144/128 = 48, tasks = 3408
        每核任务数 ≈ 142
```

decode 主场景（rows=16）：

```text
arch35: row_tiles = 1, column_tiles = 24, tasks = 24
        32 个 AIC 中 24 个各处理 1 个 task，8 个核空闲
arch22: row_tiles = 1, column_tiles = 48, tasks = 48
        24 个 AIC 每核处理 2 个 task
```

### Vector 侧划分

每个 AIC 配对 2 个 AIV（`KERNEL_TYPE_MIX_AIC_1_2`）：

```text
half_rows   = TileM / 2          # arch35: 128，arch22: 64
row_base    = row_tile*TileM + subcore*half_rows
valid_rows  = clamp(rows - row_base, 0, half_rows)
batches     = ceil(valid_rows / 64)   # 固定 64 行一批
head_blocks = TileN / 128             # arch35: 2，arch22: 1
```

每个 head block 按列位置判定 Q/K/V：

```text
is_q   = col < qHeads * 128
kv_col = col / 128 - qHeads
is_v   = !is_q && (kv_col % 2 != 0)
head_idx = is_q ? col/128 : kv_col/2
v_column = (kv_col/2) * 128
```

## Kernel 实现要点

### 入口与总体结构

```text
fused_qkv_rmsnorm_rope(...)
 ├─ KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)
 ├─ GET_TILING_DATA
 └─ FusedQkvCv<kTileM, kTileN, kTileK>::operator()
      ├─ Core == AIC -> cube(p)   # Cube GEMM + workspace slot 生产
      └─ Core == AIV -> vector(p) # gather cos/sin + bias/norm/rope + 写 q/k/v
```

### Cube 阶段

- **arch35（Ascend 950）**：
  - 使用 `A5GemmBlock<ComputeN>`（`BlockMmadTla<MmadPingpongTlaMulti<Ascend950, true,
    false, 1, false, 2, 2, 2, 2>, ...>`），`ComputeN == TileN == 256`；
  - L1 2 stage（512 KB 用满）、L0 2 stage（`256×256×64`）、L0C 256 KB；
  - **持久化 Block**：每个 AIC 在任务循环外只构造一次 `block`，循环前调用一次
    `preSetFlags()`，循环后调用一次 `finalWaitFlags()`；L1/L0 双缓冲状态与事件 credit
    跨 task 延续，下一个 task 的 MTE2/MTE1 预取可与上一个 task 的尾 MMA/FIX 重叠；
  - 每个 task 先等 workspace slot 的释放 credit（`CrossCoreWaitFlag<0x4, PIPE_FIX>`，
    `kSlots+slot` 与 `kSlots+slot+16` 两个 subcore）；等待放在 PIPE_FIX 上，
    scalar/MTE2/M 可以继续准备下一个 GEMM；
  - 对 `TileN` 内的 head block 逐个执行 GEMM，FIX 把 fp32 累加舍入为 bf16 写入
    workspace slot；
  - task 结束 `PipeBarrier<PIPE_FIX>()` 后 `CrossCoreSetFlag<0x4, PIPE_FIX>` 设置
    ready 标志 `slot` 与 `slot+16`；
  - 循环结束 `finalWaitFlags()`，在 PIPE_S 上 drain 所有 `kSlots` 个 primed credit
    （每个 slot 两个 subcore），最后 `PipeBarrier<PIPE_ALL>()`。
- **arch22（Ascend 910_93）**：
  - 使用 `NativeBlock`（`BlockMmad<MmadAtlasA2Pingpong<true>, ...>`），
    `TileM=128, TileN=128, TileK=256`；
  - 2 个 workspace slot；task 开始 `CrossCoreWaitFlag(2+slot)`，
    结束 `CrossCoreSetFlag<0x2, PIPE_FIX>(slot)`；循环结束等待 credit 2/3 并
    `PipeBarrier<PIPE_ALL>()`。

### Vector 阶段

1. **cos/sin gather（每 task 一次，跨 head block 共享）**
   - `DataCopyPad` 把本 subcore 负责的 `positions[row_base .. row_base+valid_rows)`
     搬入 `pos_buf`；
   - 第一遍：连续位置段合并成一次 2D `DataCopy`（`rope_dim % 8 == 0` 时总是走
     对齐路径）；相同位置段只搬一行；
   - 第二遍：相同位置段在 UB 内用 `Adds(..., 0.0f)` 复制到后续行；
   - `frequency` 行步长 128 个 fp32，`rope_dim < 128` 时只写前 `rope_dim` 个元素。

2. **V 路径**
   - 通过 `prefetch_tile_v` 双缓冲读取 workspace tile（`tile0/tile1`），
     `MTE2_MTE3` 事件衔接后直接 `store_head_2d` 写到 `v` 输出；
   - 不经过任何 Vector 计算，保持原始 bf16 投影语义。

3. **Q/K 路径**
   - 每个 head block 先 `load_head_params`：搬入 128 个 bf16 gamma（以及可选 bias），
     cast 到 fp32；`V_MTE2(EVENT_ID2)` 事件确保 cast 完成前下一次 MTE2 不会覆盖
     临时 bf16 缓冲；
   - 以 64 行为一批处理（`tile0/tile1` 双缓冲预取，`output0/output1` 双缓冲写出）：
     - bf16 → fp32 `Cast`；
     - 可选 bias：对 `[0:64)` 与 `[64:128)` 各做一次 `Add`；
     - RMSNorm：平方 → 上下 64 lane 折叠相加 → `WholeReduceSum` →
       `* (1/128)` → `+ 1e-6` → `Sqrt` → `Div(1, sum)` → `Brcb` 广播 →
       乘 inverse → 乘 gamma；
     - RoPE：
       - `rope_dim == 128`：4 次 `Mul`（`x1*cos`、`x2*sin`、`x2*cos`、`x1*sin`）
         + `Sub`/`Add` + 2 次 `Cast(CAST_RINT)` 写回；
       - `rope_dim < 128`：先把整行 norm*gamma 结果 cast 为 bf16 作为直通，
         再对前 `rope_dim` 维逐行做 4 次 `Mul` + `Sub`/`Add` + `Cast` 覆盖旋转部分；
     - `V_MTE3` 事件后 `store_head_2d` 写出到 `q` 或 `k`。

4. **同步与双缓冲**
   - tile 预取：`MTE2_V` / `V_MTE2`（parity 0/1），`tile_vec_pending` 记录待回收；
   - V 直通：`MTE2_MTE3` / `MTE3_MTE2`；
   - 输出：`V_MTE3` 写出前同步，`MTE3_V` 记录输出 buffer 占用；
   - 每个 task 结束用 `V_MTE2(EVENT_ID2)` 释放 `frequency` 给下一个 task 的 gather；
   - 循环结束统一等待所有 pending 事件并 `PipeBarrier<PIPE_ALL>()`。

5. **跨核同步（arch35）**
   - AIV 启动时为每个 slot 在 PIPE_S 上 prime 一个 credit（flag `kSlots+slot`）；
   - Cube 在 PIPE_FIX 上等待本 slot 的两个 subcore credit（`id` / `id+16`）后再写
     workspace；
   - Cube 写完在 PIPE_FIX 上 set ready（`slot` / `slot+16`）；
   - AIV 在 PIPE_S 上等待 ready，处理完本 task 后在 PIPE_MTE2 上释放 credit
     （`kSlots+slot`），保证 workspace 读完成后 Cube 才能复用该 slot。

## 精度

| 环节 | 精度路径 |
| --- | --- |
| QKV 投影 | bf16 输入、fp32 累加，FIX 舍入为 bf16（与独立 MatMulV3 输出一致） |
| bias | bf16 bias cast 到 fp32，在 fp32 上与投影结果相加 |
| RMSNorm | 投影 bf16 cast 到 fp32，平方/均值/rsqrt/gamma 全程 fp32，eps=1e-6 |
| RoPE | fp32 计算（cos/sin cache 本身为 fp32），旋转后一次 `CAST_RINT` 到 bf16 |
| V | 原始 bf16 投影直通，不经过 fp32 |
| 输出 | q/k/v 均为 bf16 |

测试判据：Python UT 对 q/k/v 使用 `atol=2e-2, rtol=2e-2`（torch 参考实现按同样
bf16 投影舍入边界计算）；C++ 直调 harness 覆盖 123 组形状/参数组合，全部通过。

## 性能

测试环境：Ascend 950DT（32 AIC / 64 AIV，CANN 9.2.1，容器 `wise-vllm3`，单卡）。
主场景 shape：hidden=4096、qHeads=32、kvHeads=8、ropeDim=128、hasBias=0
（Qwen 8B），列数 `columns=6144`。

### 与三个小算子对比

小算子基线取自 Qwen 8B profiling `kernel_details.csv`：prefill 36 层样本取中位数，
decode 为 36 层 × 11 step 共 396 组样本取中位数。融合算子为最终版本 `msprof`
设备侧 Task Duration。

**Prefill（rows=9008）**

| 项 | 耗时 (us) |
| --- | ---: |
| `MatMulV3`（中位数，36 层） | 1072.34 |
| `precompute_rope_cos_sin_kernel` | 15.75 |
| `split_qkv_rmsnorm_rope_simt_kernel` | 159.82 |
| **小算子合计** | **1247.91** |
| **融合算子（4 次均值，范围 1108.66–1111.73）** | **1110.22** |
| **节省** | **137.69 us（-11.0%，1.12x）** |

按 36 层估算：prefill 一步从 44.92 ms 降到 39.97 ms，约省 4.96 ms。

**Decode（rows=16）**

| 项 | 耗时 (us) |
| --- | ---: |
| `MatMulV3`（中位数；min 19.29 / max 29.67） | 20.61 |
| `precompute_rope_cos_sin_kernel`（中位数） | 7.51 |
| `split_qkv_rmsnorm_rope_simt_kernel`（中位数） | 6.77 |
| **小算子合计（中位数；396 组三元组中位数 34.93）** | **34.89** |
| **融合算子（稳态 3 次均值，范围 25.69–26.06）** | **25.92** |
| **节省** | **8.97 us（-25.7%，1.35x）** |

按 36 层估算：decode 一步从 1.256 ms 降到 0.933 ms，约省 0.323 ms。
decode 的 `MatMulV3` 最大值 29.67 us 来自首层首个 kernel 的离群值，中位数为 20.61 us；
融合算子首个 warmup run 为 39.32 us，稳态为 25.69–26.06 us。

### Cube 流水指标（rows=9008，最终版 4 次采集）

| 指标 | 范围 |
| --- | ---: |
| `Task Duration(us)` | 1108.66–1111.73 |
| `aicore_time(us)` | 1108.33–1110.85 |
| `aic_mac_time(us)` | 1072.32–1073.98 |
| `aic_mac_ratio` | 0.965–0.968 |
| `aic_scalar_ratio` | 0.229–0.230 |
| `aic_mte1_ratio` | 0.316–0.320 |
| `aic_mte2_ratio` | 0.709–0.749 |
| `aic_fixpipe_ratio` | 0.150–0.151 |
| `aiv_time(us)` | 1086.04–1089.34 |
| `aiv_vec_time(us)` | 857.39–858.29 |
| `cube_utilization(%)` | 97.99–98.07 |

优化前后对比（同 shape，msprof）：Cube 流水优化前 Task Duration 约
1183.6–1188.1 us、`aic_mac_ratio` 89.3–89.8%；引入持久化 Block、4 个 workspace slot
与 PIPE_FIX 上等待 slot credit 后，Task Duration 降至 1108.7–1111.7 us，
`aic_mac_ratio` 提升到 96.5–96.8%，耗时下降约 6.2%。

### Decode 指标（rows=16，稳态 3 次采集）

| 指标 | 范围 |
| --- | ---: |
| `Task Duration(us)` | 25.69–26.06 |
| `aic_mac_time(us)` | 6.28–6.31 |
| `aic_mac_ratio` | 0.244–0.248 |
| `aic_scalar_ratio` | 0.527–0.531 |
| `aic_mte1_ratio` | 0.348–0.352 |
| `aic_mte2_ratio` | 0.560–0.569 |
| `aic_fixpipe_ratio` | 0.068–0.069 |
| `aiv_time(us)` | 15.62–15.90 |
| `aiv_vec_time(us)` | 1.72–1.73 |
| `cube_utilization(%)` | 69.66–69.96 |

decode 只有 1 个 row tile × 24 个 column tile = 24 个 task，32 个 AIC 中仅 24 个
参与计算，且单 task 的 K 维循环很短，瓶颈在 MTE2/scalar 与 AIV 后处理；融合算子
相对三个小算子仍有 1.35x 收益（主要来自少 2 次 kernel 下发与去掉 precompute 张量）。

> 以上均为设备侧 kernel 时间，未计入 3 次 kernel 下发合并为 1 次带来的 host 侧收益。

## 测试

`test/python_test/test_fused_qkv_rmsnorm_rope.py`，共 69 条用例：

- **功能用例 41 条**：
  - Qwen 8B 主 shape 行数扫描：rows = 1/16/63/64/65/127/128/129/255/256/257/300/513/1000/9008；
  - 位置模式：连续、全相同、连续/相同/不规则混合、小 cache（max_pos=1024）；
  - bias：rows=16/128/1000/9008，以及 partial rope + bias；
  - 部分 rope：rope_dim = 32/64/96/128；
  - head 组合：qHeads/kvHeads = 3/1、4/1、8/1、16/4、32/8、64/8；
  - hidden 变体：300/384/512/1024/2048/4096。
  - 参考实现用 torch 逐元素复算（投影先舍入 bf16，再做 fp32 bias/RMSNorm/RoPE），
    q/k/v 判据 `atol=2e-2, rtol=2e-2`。
- **host 拒绝用例 27 条**：非法 rope_dim（0/16/48/80/100/63/129）、cache stride
  不匹配、columns 不匹配、has_bias=1 但 bias 缺失或形状错误、positions 长度不匹配、
  x hidden 不匹配、x batch=2、x rank=2、x dtype=fp32、weight dtype=fp16、
  q_gamma dtype=fp32、k_gamma dtype=fp16、cache dtype=bf16、positions dtype=int32、
  q_bias dtype=fp32、k_bias dtype=fp16、q_heads/kv_heads=0。
- **空 rows 用例 1 条**：rows=0 返回空输出。

上板验证结果：Python UT **69 passed**；另用 C++ 直调 harness 运行 123 组用例，
结果 `pass=123 fail=0`。

端到端编译与验证（以 Ascend 950 为例）：

```bash
# 1) 改过 kernel 后清理对应 soc 的 op_kernel 拷贝缓存（框架只拷贝一次）
rm -rf xllm_ops/build/binary/ascend950/src/fused_qkv_rmsnorm_rope

# 2) 编译并安装算子包（A3 将 -c 改为 ascend910_93）
bash build.sh -n fused_qkv_rmsnorm_rope -c ascend950 \
    --no-build-transformer --no-build-flash
bash output/cann-ops-xllm-custom_linux-aarch64.run --install-path=<install_dir>

# 3) 使能 vendor 环境后跑 Python UT
export VEND=<install_dir>/vendors/custom_xllm_math
export ASCEND_CUSTOM_OPP_PATH=$VEND
export LD_LIBRARY_PATH=$VEND/op_api/lib:$LD_LIBRARY_PATH
cd test/python_test
python3 -m pytest -q test_fused_qkv_rmsnorm_rope.py
```

## 已知限制与后续工作

| 限制 | 影响 | 后续 |
| --- | --- | --- |
| `headDim` 固定 128 | 不支持其他 head 维度 | 如需泛化需同步修改 gamma/bias/输出布局与 Vector 模板 |
| dtype 仅 bf16 | 不支持 fp16/fp32 输入输出 | 可按需增加 dtype 模板实例 |
| `x` batch 固定为 1 | 仅支持 `[1, rows, hidden]` | 多 batch 可由调用方 flatten 到 rows |
| `ropeDim` 仅支持 32 的倍数 | 不支持任意部分 rope 维度 | host 已显式校验并打印期望/实际值 |
| `cos_sin_cache` 行布局为 `[cos, sin, padding]`，stride=2*ropeDim | 调用方必须按该布局准备 cache | 与上游 precompute 布局保持一致即可 |
| `positions` 值范围未校验 | 越界索引会读越界 | 调用方保证 `0 <= pos < maxPos` |
| 部分 rope 路径逐行循环 | `rope_dim < 128` 时 Vector 效率低于全 rope | 主场景 rope_dim=128 走批量路径 |
| V 不支持 bias/norm/rope | 符合当前模型语义 | 如未来需要可在 Vector 增加 V 分支 |
| A3 路径仅完成 arch22 适配 | 本文性能与 UT 数据来自 950DT | A3 上板后补充对应性能数据 |

## 文件清单

| 文件 | 作用 |
| --- | --- |
| `op_host/fused_qkv_rmsnorm_rope_def.cpp` | OpDef：8 输入（含 2 可选）、3 输出、4 属性；注册 ascend910_93/ascend950 |
| `op_host/fused_qkv_rmsnorm_rope_infershape.cpp` | 输出形状 `[rows, qHeads*128]` / `[rows, kvHeads*128]`；dtype 固定 bf16 |
| `op_host/fused_qkv_rmsnorm_rope_tiling.cpp` | dtype/形状/属性/平台校验、tiling data、workspace 大小、blockDim |
| `op_host/fused_qkv_rmsnorm_rope_tiling.h` | `FusedQkvRmsnormRopeTilingData` 字段定义 |
| `op_host/fused_qkv_rmsnorm_rope_contract.h` | 输入 shape 契约与校验公共函数 |
| `op_host/CMakeLists.txt` | 按 SOC 选择 `CATLASS_ARCH=3510/2201` 与编译选项 |
| `op_kernel/fused_qkv_rmsnorm_rope_common.h` | `kBlocks/kTileM/kTileN/kTileK/kL1Stages/kWorkspaceSlots` 与 workspace 字节数 |
| `op_kernel/fused_qkv_rmsnorm_rope.cpp` | mixed kernel：Cube GEMM、Vector norm/rope、任务调度与跨核同步 |
| `op_kernel/private_include/catlass/gemm/block/block_mmad_pingpong.hpp` | arch22 路径使用的 vendored Catlass block 头 |
| `test/python_test/test_fused_qkv_rmsnorm_rope.py` | 69 条 pytest 用例（41 功能 + 27 拒绝 + 1 空 rows） |
| `test/python_test/RegisterOps.cpp` / `custom_ops.py` | PyTorch 侧绑定与 `fused_qkv_rmsnorm_rope_npu` 封装 |
