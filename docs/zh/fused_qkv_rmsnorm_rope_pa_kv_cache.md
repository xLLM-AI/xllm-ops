<!-- Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0 -->

# FusedQkvRmsnormRopePaKvCache 算子设计

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Ascend 950PR/Ascend 950DT | √ |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | × |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | × |

实现说明：

- 当前版本仅支持 Ascend 950（A5，`DAV_3510`，arch35）：走 `CATLASS_ARCH=3510`
  路径，32 AIC / 64 AIV，`TileM=256 / TileN=256 / TileK=256`，4 个 workspace slot，
  Cube 使用 `MmadPingpongTlaMulti<Ascend950, ...>`。
- 本文的性能与上板数据均在 Ascend 950DT 上采集。

## 功能说明

`FusedQkvRmsnormRopePaKvCache` 把 QKV 投影、QK-RMSNorm、RoPE 与 paged KV cache 写入融合成一个 mixed kernel：

```text
1. QKV Projection : x[batch,seq,hidden] @ weight^T -> [batch*seq,(qHeads+2*kvHeads)*128] bf16
2. Q/K Bias       : 可选 q_bias / k_bias，在 fp32 上累加
3. QK-RMSNorm     : q、k 按 head 做 RMSNorm（q_gamma / k_gamma 独立，eps=1e-6）
4. RoPE           : q、k 做 NeoX 半分化旋转（cos/sin 由 positions 从 cache 直接 gather）
5. V              : 原始 bf16 投影结果直通输出，不做 bias / norm / rope
6. ScatterKV      : 可选，按 slot_mapping 把 K/V 逐行写入 paged key_cache/value_cache
```

对应原始小算子链路：

| 原始小算子 | 本算子中的实现 |
| --- | --- |
| `MatMulV3`（`x @ weight^T`） | Cube GEMM，FIX 阶段把 fp32 累加结果舍入为 bf16 |
| `precompute_rope_cos_sin_kernel` | 去掉独立 kernel，Vector 按 `positions` 直接从 `cos_sin_cache` gather |
| `split_qkv_rmsnorm_rope_simt_kernel` | Vector 阶段按 head 切分并完成 bias / RMSNorm / RoPE / V 直通 |
| `ScatterPaKvCache`（Norm 4D cache） | Vector 写出 K/V 时直接从 UB 按 slot 写入 cache，跳过非法 slot |

融合收益来自四点：

1. **4 个 kernel 收成 1 个**：省去 3 次 kernel 下发与调度；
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
batch     = x.dim(0)，要求 > 0
seq       = x.dim(1)，要求 > 0
rows      = batch * seq，要求 > 0 且 <= INT32_MAX（rows=0 由 aclnn 封装短路返回空输出）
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
positions = [rows] 或 [batch, seq] int64，按行展平后与 x 的 batch*seq 行一一对应，值必须在 [0, maxPos) 内
hasBias   = 0/1；为 1 时 q_bias 与 k_bias 必须同时提供且形状精确匹配
numBlocks = key_cache.dim(0) = value_cache.dim(0)，要求 > 0
blockSize = key_cache.dim(1) = value_cache.dim(1)，要求 > 0
totalSlots = numBlocks * blockSize（不允许 int64 溢出）
slotMapping = [rows] 或 [batch, seq] int32 或 int64，按行展平后与 x 对应；slot < 0 或 slot >= totalSlots 的行跳过不写
```

张量形状与 dtype：

| 张量 | 形状 | dtype | 说明 |
| --- | --- | --- | --- |
| `x` | `[batch, seq, hidden]` | bf16 | `batch>=1`、`seq>=1`，内部按 `batch*seq` 展平 |
| `weight` | `[columns, hidden]` | bf16 | Q 头后接 `(K_i, V_i)` 交错列布局 |
| `q_gamma` | `[128]` | bf16 | Q RMSNorm gamma |
| `k_gamma` | `[128]` | bf16 | K RMSNorm gamma |
| `cos_sin_cache` | `[max_pos, 2*rope_dim]` | fp32 | 每行前 `rope_dim` 个有效 |
| `positions` | `[rows]` 或 `[batch, seq]` | int64 | 位置索引，展平后与 `x` 行对应 |
| `q_bias`（可选） | `[q_heads*128]` | bf16 | `has_bias=1` 时必填 |
| `k_bias`（可选） | `[kv_heads*128]` | bf16 | `has_bias=1` 时必填 |
| `slot_mapping`（可选） | `[rows]` 或 `[batch, seq]` | int32 / int64 | 展平后与 `x` 行对应；与两个 cache 同时提供或同时省略 |
| `key_cache`（可选） | `[num_blocks, block_size, kv_heads, 128]` | bf16 | Norm 4D layout |
| `value_cache`（可选） | `[num_blocks, block_size, kv_heads, 128]` | bf16 | Norm 4D layout |
| `q` | `[rows, q_heads*128]` | bf16 | 2D 展平输出 |
| `k` | `[rows, kv_heads*128]` | bf16 | 2D 展平输出 |
| `v` | `[rows, kv_heads*128]` | bf16 | 原始投影直通 |
| `key_cache_out`（可选） | 同 `key_cache` | bf16 | 与 `key_cache` 传同一张量实现原地更新 |
| `value_cache_out`（可选） | 同 `value_cache` | bf16 | 与 `value_cache` 传同一张量实现原地更新 |

各项约束与校验情况（host tiling 校验失败时通过 `OPS_LOG_E` 打印期望值与实际值，并返回 `GRAPH_FAILED`）：

| 项 | 约束 | 违反时 |
| --- | --- | --- |
| 输入 dtype | `x`/`weight`/`q_gamma`/`k_gamma` 必须 bf16；`cos_sin_cache` 必须 fp32；`positions` 必须 int64；`has_bias=1` 时 `q_bias`/`k_bias` 必须 bf16 | `GRAPH_FAILED`（tiling 内 `CheckDtype` 显式校验并打印期望/实际 dtype） |
| 输出 dtype | `q`/`k`/`v` 必须 bf16 | `GRAPH_FAILED`（tiling 内 `CheckDtype` 显式校验） |
| `x` rank / batch | rank=3，`batch > 0`、`seq > 0`，`batch*seq <= INT32_MAX` | `GRAPH_FAILED` |
| `rows` | `batch * seq > 0` 且 `<= INT32_MAX` | `GRAPH_FAILED`（rows=0 由 aclnn 封装短路） |
| `hidden` | `> 0` 且 `<= INT32_MAX`，`x.dim(2) == weight.dim(1)` | `GRAPH_FAILED` |
| `weight` | rank=2，`weight.dim(0) > 0` 且 `<= INT32_MAX`，`weight.dim(0) == (qHeads+2*kvHeads)*128` | `GRAPH_FAILED` |
| `q_heads` / `kv_heads` | 均 `> 0` 且 `<= INT32_MAX/128` | `GRAPH_FAILED` |
| `rope_dim` | `> 0`、`<= 128`、`% 32 == 0` | `GRAPH_FAILED` |
| `has_bias` | `0` 或 `1` | `GRAPH_FAILED` |
| `q_gamma` / `k_gamma` | rank=1，形状 `[128]` | `GRAPH_FAILED` |
| `cos_sin_cache` | rank=2，`maxPos > 0`，`stride == ropeDim*2` | `GRAPH_FAILED` |
| `positions` | rank=1 形状 `[rows]`，或 rank=2 形状 `[batch, seq]` | `GRAPH_FAILED` |
| `q_bias` / `k_bias` | `has_bias=1` 时 rank=1，形状分别为 `[qHeads*128]`、`[kvHeads*128]` | `GRAPH_FAILED` |
| cache 可选输入 | `slot_mapping`/`key_cache`/`value_cache` 必须同时提供或同时省略 | `GRAPH_FAILED` |
| `slot_mapping` | rank=1 长度 `rows`，或 rank=2 形状 `[batch, seq]`，dtype 为 int32 或 int64 | `GRAPH_FAILED` |
| `key_cache` / `value_cache` | 均 bf16、rank=4、形状 `[num_blocks, block_size, kv_heads, 128]`，`num_blocks/block_size > 0` 且两者一致 | `GRAPH_FAILED`（显式拒绝 rank 3/5 等非 Norm 4D layout） |
| `key_cache_out` / `value_cache_out` | 与对应 cache 输入同时存在、dtype bf16、形状一致 | `GRAPH_FAILED` |
| `totalSlots` | `num_blocks * block_size > 0` 且不溢出 int64；`kv_heads*128` 可放入 int32 | `GRAPH_FAILED` |
| 平台核数 | `aicNum>=32 && aivNum>=64`（Ascend 950） | `GRAPH_FAILED` |
| `positions` 取值 | 必须在 `[0, maxPos)` | host 不校验，越界会读越界 |
| `slot_mapping` 取值 | `< 0` 或 `>= num_blocks*block_size` 的行跳过不写 | kernel 内跳过（与 `ScatterPaKvCache` 语义一致） |

## 接口

aclnn 接口由 opbuild 依据 OpDef 自动生成（本算子不手写 `op_api/`）：

```cpp
// 生成物，签名由 OpDef 的 input/attr/output 顺序决定
aclnnStatus aclnnFusedQkvRmsnormRopePaKvCacheGetWorkspaceSize(
    const aclTensor *x, const aclTensor *weight,
    const aclTensor *qGamma, const aclTensor *kGamma,
    const aclTensor *cosSinCache, const aclTensor *positions,
    const aclTensor *qBias, const aclTensor *kBias,
    const aclTensor *slotMapping, const aclTensor *keyCache,
    const aclTensor *valueCache,
    int64_t qHeads, int64_t kvHeads, int64_t ropeDim, int64_t hasBias,
    aclTensor *qOut, aclTensor *kOut, aclTensor *vOut,
    aclTensor *keyCacheOut, aclTensor *valueCacheOut,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnFusedQkvRmsnormRopePaKvCache(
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
- `userWorkspaceBytes = 32 * 4 * 256 * 256 * 2 = 16,777,216 B`（16 MB）；
- kernel 用 `GetUserWorkspace(workspace)` 跳过 libApi 保留区，无需额外偏移。

PyTorch 侧封装（`test/python_test/RegisterOps.cpp` + `custom_ops.py`）：

```python
custom_ops.fused_qkv_rmsnorm_rope_pa_kv_cache_npu(
    x, weight, q_gamma, k_gamma, cos_sin_cache, positions,
    q_bias=None, k_bias=None,
    q_heads=32, kv_heads=8, rope_dim=128, has_bias=0,
    slot_mapping=None, key_cache=None, value_cache=None)
# -> (q, k, v)
```

封装侧校验 `x.dim() == 3`，并按 `[rows, q_heads*128]`、`[rows, kv_heads*128]`、
`[rows, kv_heads*128]` 分配三个 bf16 输出；`rows == 0` 时跳过 aclnn 调用直接返回空输出。
提供 cache 参数时，`key_cache`/`value_cache` 同时作为输入和 `key_cache_out`/`value_cache_out`
传入，实现原地更新；不提供时 `key_cache_out`/`value_cache_out` 传 `nullptr`。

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

# 可选 ScatterKV（Norm 4D cache: [numBlocks, blockSize, kvHeads, 128]）
for r in [0, rows):
    slot = slot_mapping[r]
    if slot < 0 or slot >= numBlocks * blockSize:
        continue
    dst = slot * (kvHeads * 128)
    key_cache.flat[dst + head*128 : dst + (head+1)*128] = k_out[r, head, :]
    value_cache.flat[dst + head*128 : dst + (head+1)*128] = v_out[r, head, :]
```

其中 `cos = cos_sin_cache[positions[r], 0:half]`，
`sin = cos_sin_cache[positions[r], half:rope_dim]`。

数值边界：

- 投影结果先经 FIX 从 fp32 舍入到 bf16，再进入 Vector 的 fp32 链路，
  与「独立 MatMulV3 输出 bf16，再由后续小算子读入」的舍入边界一致；
- bias、RMSNorm、RoPE 全程 fp32；gamma / bias 在融合 VF 内由 bf16 cast 到 fp32
  （`rope_dim < 128` 的通用路径按 head 预先 cast）；
- V 不经过任何向量计算，直接按 bf16 搬运。

## 内存布局与 workspace

### 权重与输出

- `x`：`[batch, seq, hidden]` 行主序（与 `[rows, hidden]` 展平等价），行步长 `hidden`；
- `weight`：`[columns, hidden]` 行主序，每 128 行对应一个 head；
  Cube 计算 `x @ weight^T` 时把 `weight` 视为 `ColumnMajor(hidden, columns)`；
- 输出 `q/k/v`：2D 展平行主序，行步长分别为 `qHeads*128`、`kvHeads*128`、`kvHeads*128`；
- 写回按 head 做 2D `DataCopy`：每次搬 `active` 行 × 128 bf16（256 B），
  行间目的 stride 为 `(output_hidden - 128) / 16` 个 32 B block。
- 可选 paged cache：`key_cache`/`value_cache` 为 `[num_blocks, block_size, kv_heads, 128]`
  行主序，可视为 `[totalSlots, kv_heads*128]`；第 `r` 行、第 `head` 个头的 K/V
  写入偏移为 `slot * (kv_heads*128) + head*128`（128 bf16 = 256 B 对齐），
  `slot` 来自 `slot_mapping[r]`（int32/int64 均支持），非法 slot 跳过。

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
| Ascend 950（A5） | 32 | 256 | 256 | 4 | 128 KB | 16 MB |

Cube 把 fp32 累加结果经 FIX 舍入为 bf16 写入 workspace slot；两个 AIV 各处理
`TileM/2` 行（`subcore=0` 处理上半，`subcore=1` 处理下半），每个 `TileN` 覆盖
`TileN/128 = 2` 个 head block。

### UB 布局（Vector 阶段）

两个 AIV 使用相同的 UB 布局，按 64 行 × 128 列为一个 batch 组织（总占用 236,032 B）：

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
| `gamma_q_bf16` / `gamma_k_bf16` | `[234496, 235008)` | 512 B | 预加载的 Q/K gamma（bf16，每 kernel 一次） |
| `slot_i64` / `slot_i32` | `[235008, 236032)` | 1 KB | 当前 task 的 slot_mapping（最多 128 行，int64/int32 复用同一缓冲） |

其中 `pos_buf` 可容纳 128 个 int64，对应 arch35 每个 subcore 最多 `TileM/2=128` 行；
`frequency` 按行步长 128 个 fp32（512 B）存放，`rope_dim < 128` 时只写每行前
`rope_dim` 个元素。

## Tiling

### 平台配置

host 根据平台 AIC/AIV 核数选择固定 tile 配置（kernel 按 arch 编译期固定
`kBlocks/kTileM/kTileN`，host 只负责选择匹配配置并设置 blockDim）：

| 条件 | `blocks` | `tileM` | `tileN` | `tileK` | `workspaceSlots` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `aicNum >= 32 && aivNum >= 64`（Ascend 950） | 32 | 256 | 256 | 256 | 4 |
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
| `hasCache` | 是否提供可选 slot/cache 输入（0/1） |
| `slotDtype` | `slot_mapping` dtype 编码（0=int32，1=int64） |
| `totalSlots` | `num_blocks * block_size` |
| `cacheRowElements` | `kv_heads * 128`，cache 单行元素数 |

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
row_tiles = ceil(9008/256) = 36, column_tiles = 6144/256 = 24, tasks = 864
每核任务数 = 864 / 32 = 27
```

decode 主场景（rows=16）：

```text
row_tiles = 1, column_tiles = 24, tasks = 24
32 个 AIC 中 24 个各处理 1 个 task，8 个核空闲
```

### Vector 侧划分

每个 AIC 配对 2 个 AIV（`KERNEL_TYPE_MIX_AIC_1_2`）：

```text
half_rows   = TileM / 2          # 128
head_blocks = TileN / 128        # 2
if tile_rows <= 64:
    # decode 小 tile：两个 subcore 按 head block 拆分（各处理 1 个 head、全部行）
    valid_rows = tile_rows
    hb_begin   = subcore
    hb_end     = subcore + 1
else:
    # 大 tile：两个 subcore 按行拆分（各处理一半行、2 个 head）
    half0      = ceil(tile_rows / 2)
    row_offset = (subcore == 0 ? 0 : half0)
    valid_rows = subcore == 0 ? half0 : tile_rows - half0
    hb_begin   = 0
    hb_end     = head_blocks
batches = ceil(valid_rows / 64)   # 固定 64 行一批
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
fused_qkv_rmsnorm_rope_pa_kv_cache(...)
 ├─ KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)
 ├─ GET_TILING_DATA
 └─ FusedQkvCv<kTileM, kTileN, kTileK>::operator()
      ├─ Core == AIC -> cube(p)   # Cube GEMM + workspace slot 生产
      └─ Core == AIV -> vector(p) # gather cos/sin + bias/norm/rope + 写 q/k/v
```

### Cube 阶段

- **Ascend 950（A5，arch35）**：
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

### Vector 阶段

1. **cos/sin gather 与 slot 预取（每 task 一次，跨 head block 共享，且在等待 Cube ready 前发起）**
   - `DataCopyPad` 把本 subcore 负责的 `positions[row_base .. row_base+valid_rows)`
     搬入 `pos_buf`；
   - 第一遍：连续位置段合并成一次 2D `DataCopy`（`rope_dim % 8 == 0` 时总是走
     对齐路径）；相同位置段只搬一行；
   - 第二遍：相同位置段用 `ReplicateRow128VF` 在 UB 内把首行复制到后续行
     （每个 run 一次 VF 调用，不额外产生 GM MTE2 请求）；
   - `frequency` 行步长 128 个 fp32，`rope_dim < 128` 时只写前 `rope_dim` 个元素；
   - 若提供 cache 输入，同一函数内用 `DataCopyPad` 把 `slot_mapping` 的对应段搬入
     `slot_i64`/`slot_i32`，并在 `MTE2_S` 上等待搬运完成后再进入计算。

2. **V 路径**
   - 通过 `prefetch_tile_v` 双缓冲读取 workspace tile（`tile0/tile1`），
     `MTE2_MTE3` 事件衔接后直接 `store_head_2d` 写到 `v` 输出；
   - 提供 cache 时，同一 UB tile 按行读取 `slot_mapping`，把每个合法 slot 的
     128 bf16 直接 `DataCopy` 到 `value_cache` 对应位置（跳过 `<0` 或 `>=totalSlots`）；
   - 不经过任何 Vector 计算，保持原始 bf16 投影语义。

3. **Q/K 路径**
   - kernel 启动时一次性预加载 `q_gamma`/`k_gamma` 到 `gamma_q_bf16`/`gamma_k_bf16`；
   - 以 64 行为一批处理（`tile0/tile1` 双缓冲预取，`output0/output1` 双缓冲写出）：
     - `rope_dim == 128`（主场景）：使用融合 MicroAPI VF `QkNormRope128VF`，在寄存器内
       完成 bf16→fp32 cast、可选 bias 累加、RMSNorm（平方/归约/rsqrt/gamma）与 RoPE
       旋转，最后 `CAST_RINT` 舍入回 bf16；bias 仅在 `has_bias=1` 时按 head 搬入
       `bias_bf16`（`V_MTE2(EVENT_ID4)` 保护复用）；
     - `rope_dim < 128`：走通用路径，按 head `load_head_params` 搬入 gamma/bias 并
       cast 到 fp32，用高层向量指令完成 Cast / bias Add / RMSNorm / RoPE，再写出；
     - `V_MTE3` 事件后 `store_head_2d` 写出到 `q` 或 `k`；
     - K 路径在写 `k` 输出的同时，按行把 `slot_mapping` 合法的 128 bf16 写入
       `key_cache`（`slot * (kv_heads*128) + head*128`），Q 路径不写 cache；
     - cache 写入同样在 `V_MTE3` 之后、释放输出 buffer 之前完成，复用 `MTE3_V`
       同步保护。

4. **同步与双缓冲**
   - tile 预取：`MTE2_V` / `V_MTE2`（parity 0/1），`tile_vec_pending` 记录待回收；
   - V 直通：`MTE2_MTE3` / `MTE3_MTE2`；
   - 输出：`V_MTE3` 写出前同步，`MTE3_V` 记录输出 buffer 占用；
   - slot 预取：`MTE2_S`（`EVENT_ID0`/`EVENT_ID5`）保证 scalar 读取 slot 前 UB 已就绪；
   - gamma 预加载：`MTE2_V(EVENT_ID4)`；
   - 每个 task 结束用 `V_MTE2(EVENT_ID3)` 释放 `frequency` 给下一个 task 的 gather；
   - 循环结束统一等待所有 pending 事件并 `PipeBarrier<PIPE_ALL>()`。

5. **跨核同步**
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
| Cache Scatter | K/V 的 bf16 结果按 128 元素直接搬运，无额外舍入 |
| 输出 | q/k/v 均为 bf16；cache 更新值与 k/v 输出逐元素一致 |

测试判据：Python UT 对 q/k/v 及 key_cache/value_cache 使用 `atol=2e-2, rtol=2e-2`
（torch 参考实现按同样 bf16 投影舍入边界计算）；C++ 直调 harness 覆盖 123 组
形状/参数组合，全部通过。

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
| **融合算子（13 个稳态 kernel 均值，范围 1085.43–1087.55）** | **1086.54** |
| **节省** | **161.37 us（-12.9%，1.15x）** |

按 36 层估算：prefill 一步从 44.92 ms 降到 39.12 ms，约省 5.81 ms。

**Decode（rows=16）**

| 项 | 耗时 (us) |
| --- | ---: |
| `MatMulV3`（中位数；min 19.29 / max 29.67） | 20.61 |
| `precompute_rope_cos_sin_kernel`（中位数） | 7.51 |
| `split_qkv_rmsnorm_rope_simt_kernel`（中位数） | 6.77 |
| **小算子合计（中位数；396 组三元组中位数 34.93）** | **34.89** |
| **融合算子（22 个稳态 kernel 均值，范围 19.48–21.57）** | **20.33** |
| **节省** | **14.56 us（-41.7%，1.72x）** |

按 36 层估算：decode 一步从 1.256 ms 降到 0.732 ms，约省 0.524 ms。
decode 融合算子设备侧耗时已与独立 `MatMulV3`（中位数 20.61 us）基本持平，
RMSNorm 与 RoPE 的后处理基本完全被 GEMM 流水覆盖；`bench_time` 端到端
（含 host API）稳态 3 次为 21.9–22.7 us（均值 22.23 us）。
decode 的 `MatMulV3` 最大值 29.67 us 来自首层首个 kernel 的离群值，中位数为 20.61 us；
融合算子首个 warmup kernel 为 32.59 us，稳态为 19.48–21.57 us。

### ScatterPaKvCache 融合（msprof，NPU 6）

同一 950DT 环境对比「不写 cache」与「写 cache」的融合算子，以及独立
`aclnnScatterPaKvCache`（Norm 4D cache，slot_mapping int32，5 个稳态 kernel 均值）：

| Shape | 融合算子（无 cache） | 融合算子（含 cache scatter） | 增量 | 独立 `ScatterPaKvCache` | 链路节省 |
| --- | ---: | ---: | ---: | ---: | ---: |
| prefill rows=9008 | 1087.06 us | 1091.80 us | +4.74 us (+0.44%) | 37.43 us | 32.69 us |
| decode rows=16 | 20.57 us | 20.59 us | +0.03 us | 2.48 us | 2.46 us |

- prefill 含 cache 时 `aic_mac_ratio` 0.9868 → 0.9830，`aiv_mte3_time` 30.4 → 67.9 us，
  `aiv_scalar_time` 125.1 → 176.7 us；Vector 侧新增的逐行 slot 读取与写回被 Cube
  GEMM 流水覆盖，整体只增加约 4.7 us。
- 与 Qwen 8B profiling 中独立 `ScatterPaKvCache` 的 53.17 us 相比，融合后链路收益更大
  （按同环境实测 37.43 us 计，prefill 四算子链路合计 1247.91 + 37.43 = 1285.34 us，
  融合后 1091.80 us，节省 193.54 us / -15.1% / 1.18x；decode 链路合计
  34.89 + 2.48 = 37.37 us，融合后 20.59 us，节省 16.78 us / -44.9% / 1.81x）。

### Cube 流水指标（rows=9008，最终版 13 个稳态 kernel）

| 指标 | 范围 |
| --- | ---: |
| `Task Duration(us)` | 1085.43–1087.55 |
| `aicore_time(us)` | 1085.05–1087.11 |
| `aic_mac_time(us)` | 1071.24–1072.70 |
| `aic_mac_ratio` | 0.986–0.988 |
| `aic_scalar_ratio` | 0.234–0.235 |
| `aic_mte1_ratio` | 0.322–0.326 |
| `aic_mte2_ratio` | 0.713–0.755 |
| `aic_fixpipe_ratio` | 0.155–0.156 |
| `aiv_time(us)` | 1065.73–1067.46 |
| `aiv_vec_time(us)` | 103.53–104.01 |
| `cube_utilization(%)` | 98.07–98.18 |

优化前后对比（同 shape，msprof）：Cube 流水优化前 Task Duration 约
1183.6–1188.1 us、`aic_mac_ratio` 89.3–89.8%；引入持久化 Block、4 个 workspace slot
与 PIPE_FIX 上等待 slot credit 后，Task Duration 降至 1108.7–1111.7 us，
`aic_mac_ratio` 提升到 96.5–96.8%；随后把 Vector 的 cast/bias/norm/rope 合并为
MicroAPI 融合 VF、预加载 gamma 并让小 tile 按 head 拆分到两个 AIV，Task Duration
进一步降至 1085.4–1087.6 us，`aic_mac_ratio` 提升到 98.6–98.8%，
`aiv_vec_time` 从约 858 us 降到约 104 us。

### Decode 指标（rows=16，22 个稳态 kernel）

| 指标 | 范围 |
| --- | ---: |
| `Task Duration(us)` | 19.48–21.57 |
| `aic_mac_time(us)` | 6.02–6.39 |
| `aic_mac_ratio` | 0.300–0.320 |
| `aic_scalar_ratio` | 0.664–0.692 |
| `aic_mte1_ratio` | 0.424–0.454 |
| `aic_mte2_ratio` | 0.689–0.735 |
| `aic_fixpipe_ratio` | 0.083–0.090 |
| `aiv_time(us)` | 13.86–14.77 |
| `aiv_vec_time(us)` | 0.257 |
| `cube_utilization(%)` | 68.51–73.98 |

decode 只有 1 个 row tile × 24 个 column tile = 24 个 task，32 个 AIC 中仅 24 个
参与计算，因此 `cube_utilization` 受参与核数限制；融合 VF 与 head 拆分后，
Vector 后处理已基本隐藏在 GEMM 流水内，kernel 时长与独立 `MatMulV3` 持平。
`bench_time` 端到端稳态 21.9–22.7 us，相对小算子合计仍有 1.57–1.72x 收益。

> 以上均为设备侧 kernel 时间，未计入 3 次 kernel 下发合并为 1 次带来的 host 侧收益。

## 测试

`test/python_test/test_fused_qkv_rmsnorm_rope_pa_kv_cache.py`，共 95 条用例：

- **功能用例 41 条**：
  - Qwen 8B 主 shape 行数扫描：rows = 1/16/63/64/65/127/128/129/255/256/257/300/513/1000/9008；
  - 位置模式：连续、全相同、连续/相同/不规则混合、小 cache（max_pos=1024）；
  - bias：rows=16/128/1000/9008，以及 partial rope + bias；
  - 部分 rope：rope_dim = 32/64/96/128；
  - head 组合：qHeads/kvHeads = 3/1、4/1、8/1、16/4、32/8、64/8；
  - hidden 变体：300/384/512/1024/2048/4096。
  - 参考实现用 torch 逐元素复算（投影先舍入 bf16，再做 fp32 bias/RMSNorm/RoPE），
    q/k/v 判据 `atol=2e-2, rtol=2e-2`。
- **多 batch 功能用例 6 条**：`x` 为 `[batch, seq, hidden]`（batch = 2/3/4/5，
  seq = 1/17/64/65/128/300），覆盖 flat `[rows]` 与 2D `[batch, seq]` 两种 positions 形状、
  bias / partial rope / 多 head / hidden 变体，校验输出为 `[batch*seq, ...]` 2D 展平且数值一致。
- **ScatterPaKvCache 功能用例 4 条**：
  - `scatter_i32_r16`（int32 slot，decode 行数）、`scatter_i64_r128`（int64 slot）、
    `scatter_i32_r300`（多 batch / 跨 block）、`scatter_rope64_bias_r64`（partial rope + bias）；
  - slot_mapping 同时包含合法唯一 slot、`-1`、`totalSlots`、`totalSlots+7`，校验非法 slot
    被跳过、cache 其余区域保持原值；同时校验 q/k/v 输出与 cache 更新值。
- **多 batch ScatterPaKvCache 功能用例 2 条**：`x` 为 `[2,64,hidden]`（2D positions/slot）和
  `[3,33,hidden]`（flat positions/slot、int64 slot、partial rope + bias），同时校验输出与 cache。
- **host 拒绝用例 28 条**：非法 rope_dim（0/16/48/80/100/63/129）、cache stride
  不匹配、columns 不匹配、has_bias=1 但 bias 缺失或形状错误、positions 长度不匹配、
  positions 2D 形状不匹配、positions rank=3、x hidden 不匹配、x rank=2、
  x dtype=fp32、weight dtype=fp16、
  q_gamma dtype=fp32、k_gamma dtype=fp16、cache dtype=bf16、positions dtype=int32、
  q_bias dtype=fp32、k_bias dtype=fp16、q_heads/kv_heads=0。
- **ScatterPaKvCache 拒绝用例 13 条**：只传部分 cache 输入（slot_mapping 缺失、
  value_cache 缺失）、slot rank=3、slot 2D 形状与 `[batch, seq]` 不匹配、slot 长度不匹配、
  slot dtype=fp32、cache rank=3、
  cache rank=5（PA_NZ layout 显式拒绝）、cache kv_heads 不匹配、cache head_dim 不匹配、
  cache dtype=fp16、key/value cache block 数不一致、key/value cache block_size 不一致。
- **空 rows 用例 1 条**：rows=0 返回空输出。

上板验证结果：Python UT **95 passed**；另用 C++ 直调 harness 运行 123 组用例，
结果 `pass=123 fail=0`。

端到端编译与验证（Ascend 950）：

```bash
# 1) 改过 kernel 后清理对应 soc 的源码拷贝缓存和已生成 kernel .o（框架只拷贝/编译一次）
rm -rf <build_dir>/binary/ascend950/src/fused_qkv_rmsnorm_rope_pa_kv_cache \
       <build_dir>/binary/ascend950/bin/fused_qkv_rmsnorm_rope_pa_kv_cache

# 若修改了 OpDef（输入/输出签名），opbuild 生成物不会因源码变新而自动重跑，
# 需一并清理该算子的 autogen 产物后重新构建：
rm -f  <build_dir>/autogen/aclnn_fused_qkv_rmsnorm_rope_pa_kv_cache.* \
       <build_dir>/autogen/fused_qkv_rmsnorm_rope_pa_kv_cache_proto.* \
       <build_dir>/autogen/aic-ascend950-ops-info.ini \
       <build_dir>/autogen/aic-ascend950-ops-info.json
rm -rf <build_dir>/impl/dynamic/fused_qkv_rmsnorm_rope_pa_kv_cache.py \
       <build_dir>/prepare_build/fused_qkv_rmsnorm_rope_pa_kv_cache

# 2) 编译并安装算子包
# 单算子编译：
bash build.sh -n fused_qkv_rmsnorm_rope_pa_kv_cache -c ascend950 \
    --no-build-transformer --no-build-flash
# 或通过 ascend950 默认算子列表全量编译（已登记 fused_qkv_rmsnorm_rope_pa_kv_cache）：
bash xllm_ops/build_aclnn.sh "$PWD/xllm_ops" ascend950
bash output/cann-ops-xllm-custom_linux-aarch64.run --install-path=<install_dir>

# 3) 使能 vendor 环境后跑 Python UT
export VEND=<install_dir>/vendors/custom_xllm_math
export ASCEND_CUSTOM_OPP_PATH=$VEND
export LD_LIBRARY_PATH=$VEND/op_api/lib:$LD_LIBRARY_PATH
cd test/python_test
python3 -m pytest -q test_fused_qkv_rmsnorm_rope_pa_kv_cache.py
```

## 已知限制与后续工作

| 限制 | 影响 | 后续 |
| --- | --- | --- |
| `headDim` 固定 128 | 不支持其他 head 维度 | 如需泛化需同步修改 gamma/bias/输出布局与 Vector 模板 |
| dtype 仅 bf16 | 不支持 fp16/fp32 输入输出 | 可按需增加 dtype 模板实例 |
| 输出固定为 2D 展平 | 多 batch 输出为 `[batch*seq, ...]`，调用方需 reshape 为 `[batch, seq, ...]` | 保持与 `batch=1` 的既有调用兼容 |
| `ropeDim` 仅支持 32 的倍数 | 不支持任意部分 rope 维度 | host 已显式校验并打印期望/实际值 |
| `cos_sin_cache` 行布局为 `[cos, sin, padding]`，stride=2*ropeDim | 调用方必须按该布局准备 cache | 与上游 precompute 布局保持一致即可 |
| `positions` 值范围未校验 | 越界索引会读越界 | 调用方保证 `0 <= pos < maxPos` |
| 部分 rope 路径逐行循环 | `rope_dim < 128` 时 Vector 效率低于全 rope | 主场景 rope_dim=128 走批量路径 |
| V 不支持 bias/norm/rope | 符合当前模型语义 | 如未来需要可在 Vector 增加 V 分支 |
| paged cache 仅支持 Norm 4D layout `[num_blocks, block_size, kv_heads, 128]` | 不支持 PA_NZ 5D cache | host 显式校验并拒绝 rank≠4；如需支持需按 layout 增加 kernel 分支 |
| cache 原地更新通过输入/输出传同一张量实现 | 调用方需保证 alias | 封装已按此方式传递 `key_cache`/`value_cache` |
| 仅支持 Ascend 950（A5） | 不支持 Atlas A2/A3 | 如需支持其他平台需补充对应 arch 路径并上板验证 |

## 文件清单

| 文件 | 作用 |
| --- | --- |
| `CMakeLists.txt` | 算子目录入口，加入 `op_host` 子目录 |
| `op_host/fused_qkv_rmsnorm_rope_pa_kv_cache_def.cpp` | OpDef：11 输入（5 可选，含 slot_mapping/key_cache/value_cache）、5 输出（2 可选）、4 属性；注册 ascend950 |
| `op_host/fused_qkv_rmsnorm_rope_pa_kv_cache_infershape.cpp` | 输出形状 `[batch*seq, qHeads*128]` / `[batch*seq, kvHeads*128]`；cache 输出形状透传；dtype 固定 bf16 |
| `op_host/fused_qkv_rmsnorm_rope_pa_kv_cache_tiling.cpp` | dtype/形状/属性/cache/平台校验、tiling data、workspace 大小、blockDim |
| `op_host/fused_qkv_rmsnorm_rope_pa_kv_cache_tiling.h` | `FusedQkvRmsnormRopePaKvCacheTilingData` 字段定义（含 cache 相关字段） |
| `op_host/fused_qkv_rmsnorm_rope_pa_kv_cache_contract.h` | 输入 shape 契约与校验公共函数 |
| `op_host/CMakeLists.txt` | A5 编译配置（`CATLASS_ARCH=3510` 与编译选项） |
| `op_kernel/fused_qkv_rmsnorm_rope_pa_kv_cache_common.h` | `kBlocks/kTileM/kTileN/kTileK/kL1Stages/kWorkspaceSlots` 与 workspace 字节数 |
| `op_kernel/fused_qkv_rmsnorm_rope_pa_kv_cache.cpp` | mixed kernel：Cube GEMM、Vector norm/rope、cache scatter、任务调度与跨核同步 |
| `xllm_ops/build_aclnn.sh` | `ascend950` 默认算子列表登记 `fused_qkv_rmsnorm_rope_pa_kv_cache` |
| `test/python_test/test_fused_qkv_rmsnorm_rope_pa_kv_cache.py` | 95 条 pytest 用例（41 功能 + 6 多 batch 功能 + 4 scatter 功能 + 2 多 batch scatter 功能 + 28 拒绝 + 13 scatter 拒绝 + 1 空 rows） |
| `test/python_test/RegisterOps.cpp` / `custom_ops.py` | PyTorch 侧绑定与 `fused_qkv_rmsnorm_rope_pa_kv_cache_npu` 封装（含可选 cache 参数） |
