<!-- Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0 -->

# QkvPartRmsnormRope 算子设计

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Ascend 950PR/Ascend 950DT | √ |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | √ |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | √ |

## 功能说明

`QkvPartRmsnormRope` 在单个 kernel 内完成「QKV/gate 单分支投影 + 分支后处理」。
调用方用同一份激活 `x`、按分支切好的权重 `weight` 调用四次（`part=0/1/2/3`），
分别得到 Q/K/V/gate，替代「GEMM + RMSNorm + RoPE / sigmoid」的多 kernel 串行。

### 计算步骤

第一步对所有 part 相同：GEMM 投影（`A[rows,hidden]` RowMajor BF16，
`B = weightᵀ` 按 `weight[nCols,hidden]` 原地址以 ColumnMajor 消费，FP32
累加），得到中间结果 `r[rows, nCols]`：

```text
r = x @ weightᵀ
```

第二步按 `part` 做分支后处理（`row` 为行号，`d ∈ [0,128)` 为 head 内列号；
Q/K/V 按 head——每 128 列一个 head——独立处理，gate 无 head 语义）：

**part=0（Q）/ part=1（K）：逐 head RMSNorm + rotate_half RoPE**

```text
1. RMSNorm（对每个 head 的 128 列独立计算）:
   rstd      = rsqrt( mean_d( r[d]² ) + 1e-6 )        # fp32
   x̂         = bf16( r · rstd · gamma )               # 先舍入到 bf16 再进 RoPE

2. RoPE 系数（rope 输入为 FP32，先量化到 bf16 再回 fp32 参与计算）:
   cos = bf16( rope[row][0:64] )
   sin = bf16( rope[row][64:128] )

3. rotate_half 旋转（每个中间乘积先舍入 bf16 再回 fp32 加减）:
   y[0:64]   = bf16( bf16(x̂[0:64]·cos)  − bf16(x̂[64:128]·sin) )
   y[64:128] = bf16( bf16(x̂[64:128]·cos) + bf16(x̂[0:64]·sin) )
```

**part=2（V）：恒等**

```text
y = r        # 无归一化、无 RoPE，仅按 head 把 [rows,128] 块散写到输出列切片
```

**part=3（gate）：sigmoid**

```text
y = sigmoid(r) = 1 / (1 + exp(−r))     # fp32 计算（Cast→Muls(−1)→Exp→Adds(1)→Div），CAST_RINT 到 bf16
```

上述逐级 bf16 舍入链就是数值口径本身：CPU 参考实现必须逐级镜像，
bit-exact 看护以其为准。完整推导与跨架构位级行为见
[design.md §2](../../xllm_ops/qkv_part_rmsnorm_rope/docs/design.md)。

### 使用范围

| 维度 | 范围 | 超出时行为 |
| --- | --- | --- |
| 用途 | attention 层 QKV/gate 单分支的「投影+后处理」融合；生产形态 `rows=15620, hidden=6144`，四分支 `nCols` = 6144/2048/2048/48 | — |
| batch | 仅单 batch（`x.dim0 == 1`） | Tiling 拒绝（561002） |
| head_dim | 固定 128（`gamma`/`rope` 的列数即 head_dim） | 不可配置 |
| hidden | `hidden % 256 == 0` 且 `hidden ≤ 6144`（上限源于 A2/A3 复用的 legacy catlass 头的 K 块折叠空间） | Tiling 拒绝 |
| nCols | 非 gate：`nCols % 128 == 0` 且 head 数 `nCols/128 ≤ 8192`；gate：`0 < nCols ≤ 128`（单列 tile） | Tiling 拒绝 |
| dtype | x/weight/gamma BF16，rope FP32，y BF16；FP 累加 | op def / Tiling 拒绝（161002/561002） |
| 平台 | AIC ≥ 24 且 AIV ≥ 48（固定 `SetBlockDim(24)` + MIX_AIC_1_2）；A5 与 A2/A3 走各自的 cube 路径，Q/K/V 跨架构位模式不同但均在容差内，gate 两架构逐位一致 | Tiling 拒绝 |

不适用的场景：batch > 1、head_dim ≠ 128、hidden 超 6144、需要 QKV 三分支
一次调用产出（本算子一次只算一个分支）、rope 布局非 `[cos(64)|sin(64)]`
rotate_half（如 NeoX 之外的其它旋转约定需改 kernel）。

## 符号与形状

```text
rows   = 激活行数（> 0）
hidden = 输入特征维（% 256 == 0 且 ≤ 6144）
nCols  = 分支输出宽度；非 gate 时 % 128 == 0，gate 时 ≤ 128
```

| 名称 | 方向 | 数据类型 | Shape | 说明 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | BF16 | `[1, rows, hidden]` | 激活；dim0 固定 1；AutoContiguous |
| `weight` | 输入 | BF16 | `[nCols, hidden]` | 分支权重，数学上按 `wᵀ` 消费 |
| `gamma` | 输入 | BF16 | `[128]` | RMSNorm 缩放（head_dim 固定 128） |
| `rope` | 输入 | FLOAT | `[rows, 128]` | 布局 `[cos(64) | sin(64)]`（rotate_half） |
| `y` | 输出 | BF16 | `[1, rows, nCols]` | kernel 直写，必须连续 |

属性：

| 名称 | 类型 | 含义 |
| --- | --- | --- |
| `part` | INT64（REQUIRED） | 0=Q / 1=K / 2=V / 3=gate |

## aclnn 接口

```cpp
aclnnStatus aclnnQkvPartRmsnormRopeGetWorkspaceSize(
    const aclTensor *x, const aclTensor *weight,
    const aclTensor *gamma, const aclTensor *rope,
    int64_t part, const aclTensor *y,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnQkvPartRmsnormRope(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
    aclrtStream stream);
```

完整语义、参数约束、调用示例与失败行为见算子目录内文档：
[`qkv_part_rmsnorm_rope/docs/api.md`](../../xllm_ops/qkv_part_rmsnorm_rope/docs/api.md)
（设计说明：
[`docs/design.md`](../../xllm_ops/qkv_part_rmsnorm_rope/docs/design.md)）。

## 实现说明

- `KERNEL_TYPE_MIX_AIC_1_2`（1 AIC : 2 AIV），`SetBlockDim(24)`，
  Tiling 要求平台 AIC ≥ 24 且 AIV ≥ 48，否则拒绝。
- 任务划分：输出按 `TileM=256 × TileN=128` 切成 `row_tiles × column_tiles`
  个任务，`task = core + i × coreCount` 轮转分配；AIC 完成整个任务的 GEMM
  写入本核私有 workspace ping-pong 槽（3 MiB，24 核 × 2 槽），AIV 双子核各
  处理半个 tile 的后处理并直写 `y`；AIV 搬入 UB 后立即归还槽位，下一个
  GEMM 与后处理完全重叠。
- 双架构 cube 路径，编译期宏分派、无运行期分支：A5/Ascend950（arch35）走
  `BlockMmadTla + MmadPingpongTlaMulti<Ascend950> + PackedTileCopyTla`；
  A2/A3 走 `BlockMmad<MmadAtlasA2Pingpong<true>>`（复用兄弟算子
  `qkv_projection_rmsnorm_rope_gate` 的 private_include 头，hidden 上限
  6144 亦源于此）。
- Shape 合同集中在 `op_host/qkv_part_rmsnorm_rope_contract.h`，Tiling 与
  InferShape 共用；非法输入一律在 kernel launch 前拒绝（561002/161002），
  输出缓冲不被触碰。
- **分支区分方式**：`part` 属性由 host Tiling 打进 tiling data（`rows/
  nCols/heads/part/kShift/hidden` 共 6 个 int32），设备端 AIV 运行期三路
  分派——gate 走 sigmoid 向量链、V 走纯散写（无向量计算）、Q/K 走同一个
  `prepare_head`（RMSNorm+RoPE，两者数学上后处理相同，差异只在调用方传的
  `weight`）。AIC 的 GEMM 四分支完全一致，不看 `part`。单编译实例
  （tilingKey=0），一次 launch 内所有任务走同一分支，无运行期开销；
  `part` 另决定搬运路径（gate 宽度可能非 32B 对齐，走 `DataCopyPad`）。

## 精度

数值口径即「功能说明」中的逐级 bf16 舍入链（最终 `CAST_RINT`），CPU 参考
实现逐级镜像。Q/K/V 的 cube 累加顺序在 A2/A3 与 A5 上不同，输出位模式
跨架构不同但均在容差内正确；gate 只有向量运算，两架构逐位一致。
bit-exact 回归基线按架构分组记录，架构无关的正确性由 golden 容差比对把关。

## 性能

生产形态四分支串行（warmup=2 / iters=5）：

| 指标 | A3（910_93） | A5（Ascend950） | Δ |
| --- | --- | --- | --- |
| 墙钟合计（avg） | 8.750 ms | 7.317 ms | **−16.4%** |
| 设备端合计（Task Duration） | 8.309 ms | 7.249 ms | −12.8% |
| Q 墙钟 / 设备 | 5.394 / 5.181 ms | 4.261 / 4.245 ms | −21.0% / −18.1% |
| Q MAC 利用率 | 66.2% | 85.9% | — |

A5 唯一回退项是 gate 的设备端时间（~163-176 vs ~92-114 µs，占整体 ~2%）。
双芯片 msprof 对照已定位根因：gate 在两芯片上都是 MTE2（GM→L1 拷贝）管线
打满（A3 忙比 0.89 / A5 0.97，无 per-task 构建或 launch 空隙），差距全部
来自零复用 HBM 流读的有效带宽——gate 只有一个列 tile，24 核读互不相交的
行 tile、无 L2 跨核复用，192 MB 激活全从 HBM 走：A3 芯片级 ~2.1 TB/s，
A5 仅 ~1.1-1.4 TB/s（每核 58-61 GB/s）。Q/K/V 因相邻任务号共享 A tile
获得 L2 命中，故不回退。属 A5 访存侧硬件特性，非代码问题。

## 测试

本地 C++ 看护套件（不随仓库发布）三层互补：golden（CPU 参考逐级镜像舍入
链，容差比对，架构无关正确性门）、prod（生产形态四分支 FNV 哈希按运行 SoC
选基线 + determinism，bit-exact 回归门）、reject（15 类非法输入必须在
launch 前被拒且输出不脏写）。A5 上 pass=107 / fail=0 / skip=0。
