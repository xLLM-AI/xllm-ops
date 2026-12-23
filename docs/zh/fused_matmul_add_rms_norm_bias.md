<!-- Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0 -->

# FusedMatmulAddRmsNormBias 算子设计

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Ascend 950PR/Ascend 950DT | √ |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | × |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | × |

实现说明：

- 当前版本仅支持 Ascend 950（A5，`DAV_3510`，arch35）：走 `CATLASS_ARCH=3510`
  路径，32 AIC / 64 AIV，`TileM=256 / TileN=256 / TileK=128`（大 shape）或
  `TileM=32 / TileN=128 / TileK=256`（小行 decode），Cube 使用
  `MmadPingpongTlaMulti<Ascend950, ...>` 模板。
- 本文的性能与上板数据均在 Ascend 950DT 上采集。

## 功能说明

`FusedMatmulAddRmsNormBias` 把 `MatMulV3`（`aclnnMatmul_MatMulV3Common`）与
`AddRmsNormBias` 融合成一个 mixed kernel：

```text
1. Projection : proj = x @ weight^T                 # bf16 输出（FIX 舍入）
2. Residual   : x_out = proj + residual             # bf16 输出，fp32 累加后舍入
3. RMSNorm    : rstd = 1 / sqrt(mean(x_out^2) + eps) # fp32，eps 默认 1e-6
4. Scale/Bias : y = x_out * rstd * gamma [+ beta]   # bf16 输出
```

对应原始小算子链路：

| 原始小算子 | 本算子中的实现 |
| --- | --- |
| `MatMulV3`（`x @ weight^T`） | Cube GEMM，FIX 阶段把 fp32 累加结果舍入为 bf16 |
| `AddRmsNormBias` | Vector 阶段在 `__simd_vf__`（MicroAPI）内完成残差加、平方和、rstd 与缩放/bias |

融合收益来自四点：

1. **2 个 kernel 收成 1 个**：省去 1 次 kernel 下发与调度；
2. **投影结果不落框架调度**：Cube 直接产出 bf16 投影，Vector 紧跟消费；
3. **Cube / Vector tile 级流水**：按 wave 组织任务，Cube 通过 Fixpipe 直写 AIV UB
   （CV 1:2）或经 workspace relay 交接（CV 1:1 decode），下一 tile 的 GEMM 与上一 tile
   的 Vector 后处理重叠；
4. **小行 decode 使用 CV 1:1**：`rows <= 32` 的 decode 场景只启用 32 个 AIV，避免唤醒
   空闲 subblock，同时保持每个 AIC 对应一个 AIV 的 1:1 调度。

## 符号与形状

```text
x         = [rows, hidden]（2D）或 [batch, seq, hidden]（3D）
batch     = x.dim(0)，rank=3 时要求 > 0
seq       = x.dim(1)，rank=3 时要求 > 0
rows      = rank=2 时为 x.dim(0)，rank=3 时为 batch * seq，要求 > 0 且 <= INT32_MAX
            （rows=0 由 aclnn 封装短路返回空输出）
hidden    = x.dim(rank-1) = weight.dim(1)，要求 > 0 且 <= INT32_MAX
columns   = weight.dim(0)，要求 1 <= columns <= 8192
            （gamma/beta 整行需驻留 UB，且 column_tiles <= kBlocks=32）
residual  形状必须匹配 x 的前导维 + [columns]：
            x 为 2D 时 residual 为 [rows, columns]
            x 为 3D 时 residual 为 [batch, seq, columns]
gamma     = [columns]
beta      = 可选，[columns]
epsilon   = float 属性，可选，默认 1e-6，要求有限且 >= 0
```

张量形状与 dtype：

| 张量 | 形状 | dtype | 说明 |
| --- | --- | --- | --- |
| `x` | `[rows, hidden]` 或 `[batch, seq, hidden]` | bf16 | 内部按 `rows = batch*seq` 展平 |
| `weight` | `[columns, hidden]` | bf16 | 线性层权重（`x @ weight^T`） |
| `residual` | `[rows, columns]` 或 `[batch, seq, columns]` | bf16 | 残差输入（原 AddRmsNormBias 的 `x2`） |
| `gamma` | `[columns]` | bf16 | RMSNorm 缩放 |
| `beta`（可选） | `[columns]` | bf16 | 偏置 |
| `y` | `[rows, columns]` | bf16 | `bf16(x_out * rstd * gamma [+ beta])`，2D 展平输出 |
| `rstd` | `[rows, 1]` | fp32 | `1 / sqrt(mean(x_out^2) + eps)` |
| `x_out` | `[rows, columns]` | bf16 | `bf16(proj + residual)`，2D 展平输出 |

各项约束与校验情况（host tiling / infershape 校验失败时通过 `OPS_LOG_E` 打印期望值与
实际值，并返回 `GRAPH_FAILED`）：

| 项 | 约束 | 违反时 |
| --- | --- | --- |
| 输入 dtype | `x`/`weight`/`residual`/`gamma` 必须 bf16；提供 `beta` 时必须 bf16 | `GRAPH_FAILED`（tiling 内 `CheckDtype` 显式校验） |
| 输出 dtype | `y`/`x_out` 必须 bf16；`rstd` 必须 fp32 | `GRAPH_FAILED`（tiling 内 `CheckDtype` 显式校验） |
| `x` rank | rank=2 或 rank=3 | `GRAPH_FAILED`（`ResolveShape` 校验） |
| `rows` / `hidden` | rank=2：`rows>0, hidden>0`；rank=3：`batch>0, seq>0, hidden>0`，`batch*seq <= INT32_MAX` | `GRAPH_FAILED`（静态与动态 shape 均校验 int32 溢出） |
| `weight` | rank=2，形状 `[columns, hidden]`，`1 <= columns <= 8192` | `GRAPH_FAILED` |
| `residual` | rank 与 x 一致，形状匹配 x 前导维 + `[columns]` | `GRAPH_FAILED` |
| `gamma` | rank=1，形状 `[columns]` | `GRAPH_FAILED` |
| `beta`（可选） | rank=1，形状 `[columns]` | `GRAPH_FAILED` |
| `epsilon` | 有限且 `>= 0` | `GRAPH_FAILED` |
| `column_tiles` | `ceil(columns / tileN) <= kBlocks=32` | `GRAPH_FAILED` |
| 平台核数 | `aicNum>=32 && aivNum>=64`（Ascend 950） | `GRAPH_FAILED` |
| `rows=0` | aclnn 封装短路返回空输出（`[0, columns]`、`[0, 1]`、`[0, columns]`） | 不进入 tiling/kernel |

## 接口

aclnn 接口由 opbuild 依据 OpDef 自动生成（本算子不手写 `op_api/`）：

```cpp
// 生成物，签名由 OpDef 的 input/attr/output 顺序决定
aclnnStatus aclnnFusedMatmulAddRmsNormBiasGetWorkspaceSize(
    const aclTensor *x, const aclTensor *weight, const aclTensor *residual,
    const aclTensor *gamma, const aclTensor *beta, double epsilon,
    aclTensor *y, aclTensor *rstd, aclTensor *xOut,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnFusedMatmulAddRmsNormBias(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
    aclrtStream stream);
```

属性：

| 属性 | 类型 | 默认 | 取值约束 | 说明 |
| --- | --- | --- | --- | --- |
| `epsilon` | Float | `1e-6` | 有限且 `>= 0` | RMSNorm 的 eps |

workspace：

- host 侧设置 `workspace[0] = GetLibApiWorkSpaceSize() + userWorkspaceBytes`；
- `userWorkspaceBytes = partialRegionBytes + projBytes`：
  - `partialRegionBytes = align512(partialBytes + 512)`，保存 fp32 行 partial sum；
  - `projBytes` 仅在 CV 1:1 decode（tilingKey=1）时非 0，为
    `align512(rows * columns * sizeof(bf16))` 的 bf16 投影 relay buffer；
  - CV 1:2 路径把投影直接从 L0C 写入 AIV UB，`projBytes = 0`。
- kernel 用 `GetUserWorkspace(workspace)` 跳过 libApi 保留区，无需额外偏移。

PyTorch 侧封装（`test/python_test/RegisterOps.cpp` + `custom_ops.py`）：

```python
custom_ops.fused_matmul_add_rms_norm_bias_npu(
    x, weight, residual, gamma, beta=None, eps=1e-6)
# -> (y, rstd, x_out)
```

封装侧校验 `x.dim() == 2 || x.dim() == 3`，按 `rows = batch*seq`（3D）或
`rows = x.size(0)`（2D）分配 `[rows, columns]`、`[rows, 1]`、`[rows, columns]` 输出；
`rows == 0` 时跳过 aclnn 调用直接返回空输出。

## 算法

对每行 `r`、每列 `j`：

```text
P = X @ W^T                          # bf16 MMA，fp32 累加，FIX 舍入为 bf16
                                     # 与独立 MatMulV3 的 bf16 输出边界一致

x_f32 = fp32(P) + fp32(residual)     # fp32 加法
x_out = bf16_rint(x_f32)             # 仅此处 bf16 舍入，写 x_out

var   = (1 / columns) * sum_j x_f32[j]^2    # fp32 平方和，按列 tile 分块 partial
rstd  = 1 / sqrt(var + epsilon)             # fp32
y     = bf16_rint(x_f32 * rstd * fp32(gamma) [+ fp32(beta)])
```

数值边界：

- 投影结果先经 FIX 从 fp32 舍入到 bf16，再进入 Vector 的 fp32 链路，
  与「独立 MatMulV3 输出 bf16，再由 AddRmsNormBias 读入」的舍入边界一致；
- 残差加、平方、归约、rstd 与缩放全程 fp32；gamma/beta 在融合 VF 内由 bf16
  cast 到 fp32；最终 `CAST_RINT` 舍入回 bf16；
- 平方和按列 tile 分块做 fp32 partial sum，pass2 再跨列 tile 归约；仅归约顺序与
  整行顺序归约不同，属于浮点尾差范围。

## 内存布局与 workspace

### 权重与输出

- `x`：`[rows, hidden]` 或 `[batch, seq, hidden]` 行主序（二者按 `rows=batch*seq`
  展平等价），行步长 `hidden`；
- `weight`：`[columns, hidden]` 行主序；Cube 计算 `x @ weight^T` 时把 `weight`
  视为 `ColumnMajor(hidden, columns)`；
- `residual`：与 x 前导维一致的行主序，行步长 `columns`；
- 输出 `y`/`x_out`：2D 展平行主序，行步长 `columns`；`rstd`：`[rows, 1]` fp32；
- Vector 侧 `residual` 与输出 `y`/`x_out` 按列 tile 做 2D `DataCopyPad`，每次搬
  `active` 行 × `valid_cols` bf16，行间 GM stride 为
  `(columns - valid_cols) * sizeof(bf16)` 字节。

### Workspace slot

用户 workspace 由两部分组成：

```text
[ partials (fp32) | 512B pad/align ] [ proj relay (bf16, 仅 CV 1:1) ]
```

partial 区域采用转置布局，便于 pass2 一次连续/带 stride 读回本行块所有列 tile 的
partial：

```text
partial[row_tile][slot][col_tile][halfStride]
```

| 符号 | 含义 |
| --- | --- |
| `wsTileM` | `tileN == 128 ? kDecodeTileM(32) : kTileM(256)` |
| `wsRowTiles` | `ceil(rows / wsTileM)` |
| `wsSlots` | tilingKey=1（CV 1:1）为 1；tilingKey=0（CV 1:2）为 2（对应两个 subblock） |
| `wsSlotRows` | `wsTileM / wsSlots`（1:1 为 32；1:2 为 16 或 128） |
| `halfStride` | `align8(min(rows, wsSlotRows))`（fp32 行按 32B 对齐） |
| `columnTiles` | `ceil(columns / tileN)` |

```text
partialBytes       = wsRowTiles * wsSlots * columnTiles * halfStride * sizeof(float)
partialRegionBytes = align512(partialBytes + 512)
projBytes          = tilingKey == 1
                     ? align512(rows * columns * sizeof(bf16))
                     : 0
userWorkspaceBytes = partialRegionBytes + projBytes
```

kernel 内 1:1 relay buffer 偏移为 `align512(partialBytes)`（与 host 预留区域相差一个
512B 对齐块，host 端多预留 512B 作为对齐余量，二者不重叠）。

| 配置 | `kBlocks` | `TileM` | `TileN` | `SubBlocks` | workspace slot |
| --- | ---: | ---: | ---: | ---: | --- |
| Ascend 950 大 shape（key 0） | 32 | 256 | 256 | 2 | partials，无 proj relay |
| Ascend 950 小行 decode（key 0，rows>32） | 32 | 32 | 128 | 2 | partials，无 proj relay |
| Ascend 950 decode（key 1，rows<=32） | 32 | 32 | 128 | 1 | partials + bf16 proj relay `[rows, columns]` |

### UB 布局（Vector 阶段）

两个 AIV 使用相同 UB 布局（A5 每 AIV 248KB = 253952B），总占用
`250112B ≈ 244.25KB`：

| 区域 | 字节范围 | 大小 | 内容 |
| --- | --- | ---: | --- |
| `gamma` | `[0, 512)` | 512 B | 本 core 列 tile 的 gamma 切片（256 bf16） |
| `beta` | `[512, 1024)` | 512 B | 可选 beta 切片（256 bf16） |
| `rstd` | `[1024, 2048)` | 1 KB | 2 级 rstd packed 缓冲（每级 256 fp32，实际使用 <=128 行） |
| `partials` | `[2048, 18688)` | 16.25 KB | pass2 加载的列 tile partial（32 × 128 fp32 + slack） |
| `residual` | `[18688, 84224)` | 64 KB | 128 行 × 256 bf16 residual tile，pass2 重算 x 复用 |
| `out` | `[84224, 116992)` | 32 KB | 2 级输出缓冲（每级 32 行 × 256 bf16），pass1 x_out 与 pass2 y 顺序复用 |
| `p1 partial` | `[116992, 119040)` | 2 KB | 2 级 pass1 partial 缓冲（每级 32 行 × 8 fp32） |
| `proj` | `[119040, 250112)` | 128 KB | 2 级 proj 缓冲（每级 128 行 × 256 bf16），Fixpipe/relay 目标 |

其中 1:2 路径由 AIC Fixpipe 直接写 `proj` stage；1:1 路径由 AIV 在等待 ready 后经
`DataCopyPad` 从 GM relay buffer 把本 core 的 `active_rows × valid_cols` 投影搬入同一
`proj` stage。

## Tiling

### 平台配置

host 根据平台 AIC/AIV 核数选择固定 tile 配置（kernel 按 arch 编译期固定
`kBlocks/kTileM/kTileN`，host 只负责选择匹配配置并设置 blockDim）：

| 条件 | `blocks` | `tileM` | `tileN` | `tileK` | `L1A/L1B stages` | `L0K` | `SubBlocks` | `tilingKey` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `aicNum >= 32 && aivNum >= 64`，tileN=256 | 32 | 256 | 256 | 128 | 4 / 4 | 64 | 2 | 0 |
| 同上，tileN=128 且 `rows > 32` | 32 | 32 | 128 | 256 | 2 / 6 | 128 | 2 | 0 |
| 同上，tileN=128 且 `rows <= 32` | 32 | 32 | 128 | 256 | 2 / 6 | 128 | 1 | 1 |
| 其余 | — | — | — | — | — | — | — | 报错 `GRAPH_FAILED` |

`tileN` 选择规则：

```text
rowTiles    = ceil(rows / 256)
colTiles256 = ceil(columns / 256)
tileN = (rowTiles * colTiles256 >= 32 || columns > 128 * 32) ? 256 : 128
columnTiles = ceil(columns / tileN)   # 要求 <= kBlocks=32
tilingKey = (tileN == 128 && rows <= 32) ? 1 : 0
```

即 256 宽网格不足以占满 32 个 AIC（如 decode `rows=16, columns=4096`：1 row tile ×
16 col tiles）时切到 128 宽 tile，使 32 个 AIC 都有任务；`rows <= 32` 时进一步切到
CV 1:1（`KERNEL_TYPE_MIX_AIC_1_1`），只用 32 个 AIV 完成小规模 Vector 后处理。

`SetBlockDim(cfg.blocks)`，`SetTilingKey(tilingKey)`，`SetScheduleMode(1)`
（`SyncAll<false>()` 需要所有 AIC/AIV 对同时调度）。

### TilingData 字段

| 字段 | 含义 |
| --- | --- |
| `rows` | `x.dim(0)`（2D）或 `batch*seq`（3D） |
| `hiddenSize` | `weight.dim(1)` |
| `columns` | `weight.dim(0)` |
| `epsilon` | 属性透传 |
| `hasBeta` | 是否提供 `beta`（0/1） |
| `tileN` | host 选择的 N tile（256 或 128） |

### 任务划分与 L2 分组

```text
row_tiles    = ceil(rows / TileM)
column_tiles = ceil(columns / TileN)
rows_per_wave = max(1, kBlocks / column_tiles)
```

按 wave 遍历行 tile：

```text
for row_tile_base in 0, rows_per_wave, 2*rows_per_wave, ...:
    wave_row_tiles = min(rows_per_wave, row_tiles - row_tile_base)
    wave_tasks     = wave_row_tiles * column_tiles
    for t = core; t < wave_tasks; t += core_count:     # core_count = 32
        row_tile = row_tile_base + t / column_tiles
        col_tile = t % column_tiles
```

因为 `rows_per_wave * column_tiles <= 32`，每个 core 在每个 wave 中最多领取 1 个
task；且 `col_tile = core % column_tiles` 在所有 wave 中保持不变，因此每个 AIV 的
gamma/beta 切片只需在 kernel 入口加载一次。

主场景示例：

```text
prefill rows=9008, hidden=4096, columns=4096：
    row_tiles = 36, column_tiles = 16, rows_per_wave = 2
    每 wave 32 tasks（每 core 1 tile），共 18 个 wave
decode rows=16, hidden=4096, columns=4096：
    tileN = 128, row_tiles = 1, column_tiles = 32, rows_per_wave = 1
    单 wave 32 tasks（每 core 1 tile），tilingKey = 1（CV 1:1）
decode rows=16, hidden=12288, columns=4096：
    同上，hidden 更长、K 循环更多
```

### Vector 侧划分

- **CV 1:2（SubBlocks=2）**：每个 AIC 配对 2 个 AIV，按行拆分：
  ```text
  split = FmarbSplitRows(valid_rows)
        = valid_rows <= 16 ? valid_rows
        : min(valid_rows, align16(ceil(valid_rows / 2)))
  subcore 0：row_offset = 0，active_rows = split
  subcore 1：row_offset = split，active_rows = valid_rows - split
  ```
  16 行对齐保证每个 Fixpipe 写入从 L0C fractal 行边界开始；`valid_rows <= 16` 时
  全部归 subcore 0。
- **CV 1:1（SubBlocks=1）**：每个 AIC 配对 1 个 AIV，处理全部 `valid_rows`（<= 32）。
- pass1/pass2 均按 `kPass1Batch = 32` 行分批，M/MTE3 双缓冲。

## Kernel 实现要点

### 入口与总体结构

```text
fused_matmul_add_rms_norm_bias(...)
 ├─ GET_TILING_DATA
 ├─ GetUserWorkspace(workspace)
 ├─ TILING_KEY_IS(0):
 │    KERNEL_TASK_TYPE(0, KERNEL_TYPE_MIX_AIC_1_2)
 │    ├─ tileN == 128 -> FusedMatmulAddRmsNormBiasCv<32, 128, 256, 2, 128, 6, 2>
 │    └─ else          -> FusedMatmulAddRmsNormBiasCv<256, 256, 128, 4, 64, 4, 2>
 └─ TILING_KEY_IS(1):
      KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_1)
      └─ FusedMatmulAddRmsNormBiasCv<32, 128, 256, 2, 128, 6, 1>
           ├─ Core == AIC -> cube(p)   # Cube GEMM + Fixpipe 产出 proj
           └─ Core == AIV -> vector(p) # pass1/pass2 残差加 + RMSNorm + 缩放/bias
```

### Cube 阶段

- **Ascend 950（A5，arch35）**：
  - 使用 `A5GemmBlock`（`BlockMmadTla<MmadPingpongTlaMulti<Ascend950, true,
    false, 1, false, L1AStages, L1BStages, 2, 2>, ...>`），UnitFlag 打开，L1/L0
    双缓冲；
  - 大 shape：`TileM=256, TileN=256, TileK=128, L0K=64`，L1A/L1B 各 4 stage
    （L1 512KB 用满），L0A/L0B 各 2 stage；
  - 小行 decode：`TileM=32, TileN=128, TileK=256, L0K=128`，L1A 2 stage + L1B 6
    stage（共 416KB，EVENT_ID 上限 8），L0A/L0B 各 2 stage；TileM=32 保证 AIV 双子核
    按 16 行对齐拆分，同时释放 L1/L0 预算给更深的 B 预取和更宽的 L0 K 步长；
  - **持久化 Block**：每个 AIC 在任务循环外只构造一次 `block`，循环前调用一次
    `preSetFlags()`，循环后调用一次 `finalWaitFlags()`；L1/L0 双缓冲状态与事件 credit
    跨 tile 延续；
  - 每个 tile 计算 `proj[valid_rows, valid_cols] = A[row:row+valid_rows, hidden]
    @ B[hidden, col:col+valid_cols]`，其中 B 为 `weight^T`（`ColumnMajor`）。
- **投影交接方式**：
  - **CV 1:2（`FmarbCopyL0CToUBTla`）**：L0C fp32 经 Fixpipe `F322BF16` 直写两个配对
    AIV 的 UB `proj` stage。两次 `NO_SPLIT` Fixpipe：subblock 0 从行 0 开始写
    `split` 行，subblock 1 从行 `split` 开始写 `valid_rows - split` 行；两 subblock
    的目标 UB 偏移相同，各自从自身 UB tile 行 0 开始。投影结果不经过 GM。
  - **CV 1:1（`FmarbCopyL0CToGmTla`）**：1:1 loose-coupled 模式不支持
    `FIX_L0C_TO_UB`，L0C fp32 经 Fixpipe `F322BF16` 以 `AscendC::CFG_ROW_MAJOR`
    写入 GM workspace relay buffer `[rows, columns]`（`nSize` 保持精确的
    `valid_cols`，避免越界写相邻 tile 区域）；AIV 等待 ready 后经 MTE2
    `DataCopyPad` 把本 core 的 `active_rows × valid_cols` 投影搬入 `proj` stage。
- **跨核同步**：
  - 1:2 为 intra-block（mode 0x4）：flag 6/7 为 AIV→AIC 的 proj UB 空闲信用，
    flag 8/9 为 AIC→AIV 的 proj 就绪通知；AIC 用 `flag+16` 寻址 subblock 1
    （信用 6+s / 22+s，就绪 8+s / 24+s）；
  - 1:1 为 loose-coupled（mode 0x2，`ffts_cross_core_sync`）：只有 flag 6/7（信用）
    与 flag 8/9（就绪），无 `+16`；AIV-only wave barrier 使用 flag 10，避免与 8/9
    在 `wait_flag_dev` id 空间冲突；
  - AIV 在 `vector()` 入口先为两个 stage 各发 1 个初始信用；AIC 每次 FIX 前等待
    信用（1:2 等待两个 subblock 的信用），FIX 完成后发 ready；AIV 在 pass2 读完 UB
    中的 proj/residual 后于 `PIPE_MTE3` 归还信用；AIC 循环结束后 drain 初始信用。

### Vector 阶段

1. **准备与预取**
   - 在等待 Cube ready 前，先把本 core 列 tile 的 gamma/beta 切片从 GM 加载到 UB
     （`MTE2_V(EVENT_ID2)`），整个 kernel 只加载一次；
   - 每个 task 在等待 ready 前先发起本 tile 第一批 residual 的 `DataCopyPad`
     预取（residual 独立于投影，其延迟隐藏在 GEMM 内）；1:1 路径还会在等待 ready
     后把 GM relay 的投影搬入 `proj` stage（`MTE2_V(EVENT_ID2)`）。
2. **Pass1（流式，与 Cube 重叠）**
   - 按 32 行分批，V/M 双缓冲（stage 0/1，`EVENT_ID0/1`）；
   - `TileAddSumSqVF`：proj（Fixpipe 已舍入为 bf16）与 residual 转 fp32 相加得 x，
     `x_out = bf16_rint(x)` 写入双缓冲 `out` stage 并经 2D `DataCopyPad` 写回 GM；
   - 平方和按列 tile 归约为本行 partial（fp32），写入转置 workspace
     `partial[row_tile][slot][col_tile][row]`；
   - 最后一批 partial 写出后立刻在 `PIPE_MTE3` 上发跨核 flag，使 `x_out` 写回与后续
     屏障/pass2 重叠。
3. **Wave 屏障**
   - AIV 间 `CrossCoreSetFlag<0x0, PIPE_MTE3>(kWaveBarrierFlag)` +
     `CrossCoreWaitFlag(kWaveBarrierFlag)`（不阻塞 Cube 继续计算下一 wave），保证本
     wave 所有 partial 对 pass2 可见；无任务或 `active_rows == 0` 的 core 自行补发
     flag。
4. **Pass2（wave 内，与下一 wave Cube 重叠）**
   - 从 GM 读取本行块所有列 tile 的 partial：满行块时一次连续拷贝，尾块时带 stride
     的 2D 拷贝（`DataCopyPad`）；
   - `Pass2RstdVF`：按行向量化累加 `column_tiles` 个列 tile 的 partial →
     `rstd = 1/sqrt(sum * avgFactor + eps)`（fp32，写 UB packed 缓冲；`col_tile == 0`
     时写回 GM `rstd`）；
   - `Pass2TileVF<HAS_BETA>`：从 UB 常驻的 proj + residual 重算 x，按行广播 rstd，
     乘 gamma（可选加 beta），`CAST_RINT` 到 bf16 写入 `out` stage 并经
     `DataCopyPad` 写回 `y`；
   - pass2 完成后在 `PIPE_MTE3` 归还 proj stage 信用，允许 Cube 复用该 stage。
5. **访存与竞争**
   - `residual` 为一次性流式读，设置 `CACHE_MODE_DISABLE` 绕过 L2，避免把 AIC 复用
     的 weight 挤出 L2；`y`/`x_out`/`rstd` 写回保持默认 cacheable；
   - pass2 的 y 输出缓冲与 pass1 的 residual 缓冲分离，避免跨 wave 复用时产生流水
     竞争；
   - `resV2Mte2Pending` / `partV2Mte2Pending` / `rstdMte3Pending` / `mte3VPending`
     记录跨批/跨 tile 的事件占用，循环结束统一等待并 `PipeBarrier<PIPE_ALL>()`。

## 精度

| 环节 | 精度路径 |
| --- | --- |
| 投影 | bf16 输入、fp32 累加，FIX `QuantMode_t::F322BF16` 舍入为 bf16（与独立 MatMulV3 输出一致） |
| 残差加 | bf16 投影与 bf16 residual 均 cast 到 fp32 后相加，`x_out` 经 `CAST_RINT` 舍入回 bf16 |
| RMSNorm | fp32 平方、按列 tile 分块 fp32 partial sum、pass2 fp32 归约、`rsqrt(var + eps)` 全程 fp32 |
| 缩放与 bias | x（fp32）× rstd（fp32）× gamma（bf16→fp32）[+ beta（bf16→fp32）] 全程 fp32，末尾一次 `CAST_RINT` 到 bf16 |
| 输出 | `y`/`x_out` bf16，`rstd` fp32 |

测试判据：Python UT 对 `y`、`x_out` 使用 `atol=2e-2, rtol=2e-2`，对 `rstd` 使用
`atol=2e-3, rtol=2e-3`（torch 参考实现按同样 bf16 投影舍入边界计算）。

## 性能

测试环境：Ascend 950DT（32 AIC / 64 AIV，CANN 9.2.1，容器 `wise-vllm3`，单卡），
torch_npu profiler kernel 时长中位数（30 次，warm），同脚本配对测量融合前后。

### Decode（CV 1:1，tilingKey=1）

| Shape | 未融合合计（MatMulV3 + AddRmsNormBias） | 融合 1:2 基线 | 融合 1:1（最终） | 相对未融合 |
| --- | ---: | ---: | ---: | ---: |
| `16×4096×4096` | 15.91 us（12.72 + 3.19） | 14.57 us | **13.74 us** | **1.16x** |
| `16×12288×4096` | 29.18 us（25.95 + 3.23） | 28.00 us | **27.08 us** | **1.08x** |

- `16×4096×4096`：1:1 相比 1:2 快 0.83 us（约 5.7%），max|y diff| 0.00195，
  rstd diff 1.86e-9；
- `16×12288×4096`：1:1 相比 1:2 快 0.92 us（约 3.3%），max|y diff| 0.0039，
  rstd diff 9.3e-9；
- 冷态首次调用（`16×12288×4096`）：未融合约 49.0 us → 融合 41.1–41.7 us（约 1.18x）。

### Prefill（CV 1:2，tilingKey=0）

| Shape | 未融合合计（MatMulV3 + AddRmsNormBias） | 融合（最终） | 相对未融合 | 相对纯 MatMulV3 |
| --- | ---: | ---: | ---: | ---: |
| `9008×4096×4096` | 802.61 us（715.90 + 86.71） | **728.41 us** | **1.10x（省 74.48 us）** | +1.7% |

- prefill 的 Vector 后处理大部分被 Cube GEMM 流水覆盖，融合 kernel 仅比独立
  `MatMulV3` 高约 12.5 us；相对未融合链路节省约 74.5 us。
- 原 profiling 数据中 decode `MatMulV3` 18.277 us + `AddRmsNormBias` 5.976 us
  （合计 24.25 us）来自另一采集口径；融合后在 950DT 上设备侧耗时 13.74 us
  （warm 中位数），相对该口径同样显著低于两个小算子之和。

> 以上均为设备侧 kernel 时间，未计入 2 次 kernel 下发合并为 1 次带来的 host 侧收益。

## 测试

`test/python_test/test_fused_matmul_add_rms_norm_bias.py`，共 69 条用例：

- **2D 功能用例 32 条**：
  - profiling 形态：`decode_r16_c4096`（含/不含 beta）；
  - 行数扫描：rows = 1/31/32/33/63/64/65/127/128/129/255/256/257/300/513/1000/9008
    （含 `r9008_prefill_beta`），覆盖 CV 1:1（<=32）、CV 1:2 小 tile（33–256）与
    prefill 大 tile（>256）以及尾 tile；
  - epsilon 变体：`eps=1e-5`、`eps=0`；
  - columns 变体：300/1000（非 64 对齐尾块）、512/1024/2048/8192（上限）；
  - hidden 变体：300（K 尾块）、512/1024/2048；
  - 参考实现用 torch 逐元素复算（投影先舍入 bf16，再做 fp32 add/RMSNorm/scale），
    `y`/`x_out` 判据 `atol=2e-2, rtol=2e-2`，`rstd` 判据
    `atol=2e-3, rtol=2e-3`。
- **多 batch（3D）功能用例 16 条**：`x` 为 `[batch, seq, hidden]`、`residual` 为
  `[batch, seq, columns]`，batch/seq = 2/17、3/65、4/128、5/1、2/300、2/64、1/63、
  8/16、2/16、3/33、16/16、32/1、32/16、32/17、32/33、32/64，覆盖 beta、decode 小行、
  columns 尾块、hidden 尾块、8192 上限与 batch=32 边界；校验输出为
  `[batch*seq, columns]`/`[batch*seq, 1]` 2D 展平且数值与参考一致。
- **host 拒绝用例 20 条**：x rank=1/rank=4、x hidden 不匹配、x/weight/residual/gamma/
  beta dtype 错误、weight rank=3、residual 行数/列数不匹配、residual rank 与 3D x
  不匹配、3D x 的 residual batch/seq/columns 不匹配、gamma 长度/rank 错误、beta 长度
  错误、columns 超过 UB 上限（8192+64）、epsilon 为负。
- **空 rows 用例 1 条**：2D `(0, hidden)` 与 3D `(1, 0, hidden)`，校验返回
  `(0, columns)`、`(0, 1)`、`(0, columns)` 空输出。

上板验证结果（Ascend 950DT）：Python UT **69 passed**（`29.21s`）。

端到端编译与验证（Ascend 950）：

```bash
# 1) 改过 kernel 后清理对应 soc 的源码拷贝缓存和已生成 kernel .o（框架只拷贝/编译一次）
rm -rf <build_dir>/binary/ascend950/src/fused_matmul_add_rms_norm_bias \
       <build_dir>/binary/ascend950/bin/fused_matmul_add_rms_norm_bias

# 若修改了 OpDef（输入/输出签名），opbuild 生成物不会因源码变新而自动重跑，
# 需一并清理该算子的 autogen 产物后重新构建：
rm -f  <build_dir>/autogen/aclnn_fused_matmul_add_rms_norm_bias.* \
       <build_dir>/autogen/fused_matmul_add_rms_norm_bias_proto.* \
       <build_dir>/autogen/aic-ascend950-ops-info.ini \
       <build_dir>/autogen/aic-ascend950-ops-info.json
rm -rf <build_dir>/impl/dynamic/fused_matmul_add_rms_norm_bias.py \
       <build_dir>/prepare_build/fused_matmul_add_rms_norm_bias

# 2) 编译并安装算子包
# 单算子编译（与 add_rms_norm_bias 一起构建，便于未融合对照与测试）：
bash build.sh -n "fused_matmul_add_rms_norm_bias;add_rms_norm_bias" -c ascend950 \
    --no-build-transformer --no-build-flash
# 或通过 ascend950 默认算子列表全量编译（已登记 fused_matmul_add_rms_norm_bias）：
bash xllm_ops/build_aclnn.sh "$PWD/xllm_ops" ascend950
bash output/cann-ops-xllm-custom_linux-aarch64.run --install-path=<install_dir>

# 3) 使能 vendor 环境并重编 Python 绑定后跑 Python UT
export VEND=<install_dir>/vendors/custom_xllm_math
export ASCEND_CUSTOM_OPP_PATH=$VEND
export LD_LIBRARY_PATH=$VEND/op_api/lib:$LD_LIBRARY_PATH
cd test/python_test
python setup.py build_ext --inplace
python3 -m pytest -q test_fused_matmul_add_rms_norm_bias.py
```

## 已知限制与后续工作

| 限制 | 影响 | 后续 |
| --- | --- | --- |
| dtype 仅 bf16 | 不支持 fp16/fp32 输入输出 | 可按需增加 dtype 模板实例 |
| `columns <= 8192` | 超过 UB 容量与列 tile 上限 | host 显式校验并拒绝；如需更大 columns 需增加列 tile 循环/分块 |
| 输出固定为 2D 展平 | 3D 输入（多 batch）输出为 `[batch*seq, ...]`，调用方需 reshape 为 `[batch, seq, ...]` | 保持与 `batch=1` 的既有调用兼容 |
| `rows=0` 仅在 aclnn 封装短路 | 直接调用 aclnn 且 rows=0 时 tiling 会拒绝 | 封装已处理；如需 kernel 支持需增加空输出分支 |
| 小行 decode 的 CV 1:1 路径经 GM relay 交接投影 | 多一次 L0C→GM→UB 的 bf16 写读（1:1 不支持 `FIX_L0C_TO_UB`） | 当前 1:1 相比 1:2 仍快 0.83–0.92 us；如后续架构支持 1:1 L0C→UB 可去掉 relay |
| 1:2 路径 AIV 按 16 行对齐拆分 | `valid_rows <= 16` 时全部归 subblock 0，subblock 1 空转 | 仅影响极小尾块，属预期取舍 |
| 仅支持 Ascend 950（A5） | 不支持 Atlas A2/A3 | 如需支持其他平台需补充对应 arch 路径并上板验证 |
| `x` 与 `residual` 仅支持 ND 行主序 | 不支持 NZ 等布局 | 调用方保证输入连续 ND；如需 NZ 需增加 layout 分支 |

## 文件清单

| 文件 | 作用 |
| --- | --- |
| `CMakeLists.txt` | 算子目录入口，加入 `op_host` 子目录 |
| `op_host/fused_matmul_add_rms_norm_bias_def.cpp` | OpDef：4 必选输入 + 1 可选输入（beta）、3 输出、1 属性（epsilon）；注册 ascend950 |
| `op_host/fused_matmul_add_rms_norm_bias_infershape.cpp` | 输出形状 `[rows, columns]` / `[rows, 1]` / `[rows, columns]`；dtype 固定 bf16/fp32/bf16 |
| `op_host/fused_matmul_add_rms_norm_bias_tiling.cpp` | dtype/形状/属性/平台校验、tileN 与 tilingKey 选择、workspace 大小、blockDim |
| `op_host/fused_matmul_add_rms_norm_bias_tiling.h` | `FusedMatmulAddRmsNormBiasTilingData` 字段定义 |
| `op_host/fused_matmul_add_rms_norm_bias_contract.h` | 输入 shape 契约与校验公共函数（含 2D/3D 解析与 int32 溢出校验） |
| `op_host/CMakeLists.txt` | A5 编译配置（`CATLASS_ARCH=3510`、tiling keys 0/1、编译选项） |
| `op_kernel/fused_matmul_add_rms_norm_bias_common.h` | `kBlocks/kTileM/kTileN/kTileN128/kDecodeTileM/kTileK/kL1Stages/kMaxColumns/kPass1Batch/kPartialRowAlign` |
| `op_kernel/fmarb_mmad.hpp` | 自包含的 CATLASS `BlockMmadTla`/`MmadPingpongTlaMulti` 模板 |
| `op_kernel/fused_matmul_add_rms_norm_bias.cpp` | mixed kernel：Cube GEMM、Fixpipe 交接（1:2 UB / 1:1 GM relay）、Vector pass1/pass2、wave 同步 |
| `xllm_ops/build_aclnn.sh` | `ascend950` 默认算子列表登记 `fused_matmul_add_rms_norm_bias` |
| `test/python_test/test_fused_matmul_add_rms_norm_bias.py` | 63 条 pytest 用例（32 2D 功能 + 10 多 batch 3D 功能 + 20 拒绝 + 1 空 rows） |
| `test/python_test/RegisterOps.cpp` / `custom_ops.py` | PyTorch 侧绑定与 `fused_matmul_add_rms_norm_bias_npu` 封装（支持 2D/3D x，展平输出） |
| `docs/zh/fused_matmul_add_rms_norm_bias.md` | 本文档 |
