# QkvPartRmsnormRope 设计

## 1. 边界

`QkvPartRmsnormRope` 是独立的 Ascend C 算子，在单个 kernel 内完成
「QKV/gate 单分支投影 + 分支后处理」：

```text
y = post_part(x @ weightᵀ)      part ∈ {0=Q, 1=K, 2=V, 3=gate}
```

调用方用同一份激活 `x`、按分支切好的权重 `weight` 调用四次，分别得到 Q/K/V/gate。
生产形态为 `rows=15620, hidden=6144`，四个分支的 `nCols` 依次为
6144（Q）、2048（K）、2048（V）、48（gate）。

分支后处理由 `part` 属性选择，编译期无分支、运行期单 tilingKey：

| part | 后处理 |
| --- | --- |
| 0（Q）/ 1（K） | 按 head（128 列）做 RMSNorm（eps=1e-6，`gamma` 缩放）+ RoPE |
| 2（V） | 恒等，仅按 head 散写重排 |
| 3（gate） | sigmoid |

A2/A3 的 cube 路径复用兄弟算子 `qkv_projection_rmsnorm_rope_gate` 的
`private_include` 头（`MmadAtlasA2Pingpong` / legacy `block_mmad_pingpong.hpp`），
这也是 hidden 上限 6144 的来源（见 §7）。

接口签名、参数约束与失败行为见 [api.md](api.md)。

## 2. 数学语义

GEMM 主体：`A[rows, hidden]` RowMajor（BF16），`B = weightᵀ` 以 ColumnMajor
读取（即按 `weight[nCols, hidden]` 原地址转置消费），C 为 BF16，FP32 累加。

### 2.1 Q/K（part=0/1）

对每个 head（输出 tile 的 128 列）逐行执行，`r` 为 GEMM 结果行：

```text
rstd   = rsqrt( mean_d(r[d]²) + 1e-6 )          # fp32，d ∈ [0,128)
x̂      = bf16( r * rstd * gamma )               # RoPE 前先舍入到 bf16
cos    = bf16( rope[row][0:64] )                # FP32 输入先量化到 bf16 再回 fp32
sin    = bf16( rope[row][64:128] )
y[0:64]    = bf16( bf16(x̂[0:64]·cos)    − bf16(x̂[64:128]·sin) )
y[64:128]  = bf16( bf16(x̂[64:128]·cos) + bf16(x̂[0:64]·sin) )
```

即 rotate_half 布局的 RoPE。每个中间乘积都先舍入到 bf16 再回 fp32 参与加减，
最终结果 `CAST_RINT` 到 bf16——这条舍入链是 bit-exact 看护的口径，CPU 参考
实现必须逐级镜像。

### 2.2 V（part=2）

恒等：`y = r`，无归一化、无 RoPE，仅按 head 散写到输出列切片。

### 2.3 gate（part=3）

```text
y = sigmoid(r) = 1 / (1 + exp(−r))
```

fp32 计算（Cast → Muls(−1) → Exp → Adds(1) → Div），`CAST_RINT` 到 bf16。
`nCols ≤ 128`（一个列 tile），head 语义退化为「列数」。

### 2.4 跨架构位级行为

Q/K/V 的 cube 累加顺序在 A2/A3（`BlockMmad` pingpong）与 A5（`BlockMmadTla`）
上不同，FP 加法不满足结合律，因此两架构输出的 Q/K/V **位模式不同但都在容差内
正确**；gate 只有向量运算，两架构逐位一致。bit-exact 回归基线按架构分组记录，
架构无关的正确性由 CPU 参考容差比对（golden）把关。

## 3. Cube/Vector 流水

kernel 以 `KERNEL_TYPE_MIX_AIC_1_2` 运行：1 个 AIC 配 2 个 AIV 子核。
`SetBlockDim(24)`，即 24 AIC + 48 AIV；tiling 阶段要求平台
`AIC ≥ 24 && AIV ≥ 48`，否则拒绝。

任务划分：输出按 `TileM=256 × TileN=128` 切成 `row_tiles × column_tiles` 个
任务，`task = core + i × coreCount` 轮转分配给 24 个 AIC。

- **AIC**：对每个任务完成 `[valid_rows, hidden] × [hidden, valid_cols]` 的完整
  GEMM，结果写入本核私有的 workspace ping-pong 槽（`TileM × TileN` BF16）。
  `rows ≤ 48` 时模板取 `ComputeN=64`（每个 128 列 tile 拆成两次 64 列 GEMM，
  适配小 M 形态），否则 `ComputeN=128`。
- **AIV**：子核 `s ∈ {0,1}` 各处理任务的半个 tile（`half_rows = 128` 行），
  从 workspace 搬入 UB 后执行 §2 的后处理并直写 `y`。

跨核握手（每方向 8 个 flag id 预算，`kSlots ≤ 4`，当前 `kSlots=2`）：

```text
AIV: 启动时预发 free[kSlots..2·kSlots−1] 初始信用
AIC: wait free[2+slot] → GEMM 写 workspace → CrossCoreSetFlag<0x2, PIPE_FIX>(slot)   # ready
AIV: wait ready[slot] → DataCopy workspace→UB → 立即归还 free[2+slot] → 向量后处理 → store y
AIC: 排空阶段 wait 全部 free，再 PipeBarrier<PIPE_ALL>
```

ready id `0..kSlots−1`（AIC→AIV，方向掩码 0x2），free id `kSlots..2·kSlots−1`
（AIV→AIC，`PIPE_MTE2` 时机发出，保证搬运指令已消费 workspace）。AIV 在
搬入 UB 后立刻归还槽位，AIC 的下一个 GEMM 与 AIV 的后处理完全重叠——这是
ping-pong 双槽的全部意义。

## 4. 双架构 cube 路径

kernel 内以编译宏检测架构，无任何运行期分支：

```text
#if __CCE_AICORE__==310 || __NPU_ARCH__==3510 || CATLASS_ARCH==3510
    → QKV_PART_ARCH35（A5 / Ascend950）
#else
    → CATLASS_ARCH=2201（A2/A3，原路径逐字节保留）
```

**arch35（A5）路径** `gemm_a5<ComputeN>`：

- `BlockMmadTla` + `MmadPingpongTlaMulti<Ascend950, true, false>` +
  `PackedTileCopyTla`（A/B/C 均 BF16，L0_K 固定 64）；
- B 以 ColumnMajor layout 消费 `weight` 原地址（数学上的 `wᵀ`）；
- C 的父 layout 为 `[TileM, TileN]` RowMajor，`GetTile` 裁到
  `(valid_rows, valid_cols)` 并继承行 stride——fixpipe 按 TileN 行距写回，
  与 A2 路径的 workspace 布局完全一致，向量侧代码两架构共用；
- `preSetFlags() / operator() / finalWaitFlags()` 三段式保证「C 已落 GM」，
  之后才允许发 ready flag；
- 丢弃 `native_k_order`（A2 专属调优，见 §4.1）；
- `Catlass::GemmCoord::Index` 在 arch35 为 unsigned，维度传参需显式
  `static_cast` 规避 C++11 narrowing 错误。

**A2/A3 路径**：`BlockMmad<MmadAtlasA2Pingpong<true>, L1, L0, A, B, C>`，
`#else` 分支源码与移植前逐字节相同，设备 .o 不受 arch35 移植影响。

**构建注入**（`op_host/CMakeLists.txt`）：SOC/compute-unit 匹配
`ascend950|ascend310p5` 时注入 `-DCATLASS_ARCH=3510`、repo 内
`kernel_utils` include（`block_mmad_pingpong_tla_multi.hpp`）与
`-mllvm -cce-aicore-dcci-before-kernel-end=false`；其余 SOC 注入
`-DCATLASS_ARCH=2201`，编译选项与历史命令行逐字一致。

### 4.1 native_k_order（仅 A2/A3）

legacy pingpong 头允许重排 L1 的 K 块加载顺序。针对 `k_shift==0 &&
rows < 4096 && hidden==6144` 且 rows 落在特定形态（≤48、737/738、807/808）时
返回非 0 的重排偏移，其余情况返回 0（顺序加载）。这是 A2 上的 L2 命中调优，
arch35 路径不使用。tiling 当前恒置 `kShift=0`，该机制处于「在位但关闭」状态。

## 5. Vector 后处理与 UB 布局

AIV 的 UB 全部静态分段（`GetBufferByByte`，无动态队列），峰值 ≤ 192 KiB：

| 区域 | 偏移 | 大小 | 用途 |
| --- | --- | --- | --- |
| tile | 0 | 32 KiB | workspace 搬入的 `[128, 128]` BF16 半 tile |
| value / ones / sigmoid | 32 KiB | 64+64+32 KiB | gate 路径 fp32 中间量与输出 |
| prepare_head 分区 | base=32 KiB | ~122 KiB | Q/K 路径批处理工作区（与 gate 区复用地址，不同时活跃） |

workspace→UB 搬入按分支宽度二选一：`width % 16 == 0` 时用块对齐
`DataCopy`（blockCount=valid_rows，每行 `width/16` 块、跳 `(TileN−width)/16`
块）；否则 `DataCopyPad`（字节粒度 + pad 到 `gate_stride = ceil(width/16)×16`），
覆盖 gate 宽度非 32B 对齐的场景。

**Q/K（`prepare_head`）**：每批 32 行。RMS 段：`v²` → 前 64 列与后 64 列相加
→ 64 元素 `WholeReduceSum` → `×1/128 + 1e-6` → `Sqrt` → 倒数 → `Brcb` 广播乘；
再乘 `gamma`（bf16→fp32 展开）。RoPE 段：rope 行先做 bf16 往返量化，四个
`[32,64]` fp32 plane 分别存 `x̂₁cos / x̂₂sin / x̂₂cos / x̂₁sin`，每个 plane
`CAST_RINT` 舍入到 bf16 再回 fp32，然后 `plane0−plane1`、`plane2+plane3`，
最终 `CAST_RINT` 到 bf16。逐级 `PipeBarrier<PIPE_V>` 保序，与 §2.1 舍入链一一对应。

**散写（`store_head`）**：输出行主序 `[rows, heads×128]`，UB tile 是单 head 的
`[n,128]`，用 `DataCopy{blockCount=n, 每行 8 块, dstGap=(heads−1)×8 块}` 把每行
128 元素散射到 `row×heads×128 + head×128`。`dstGap` 以 uint16 的 32B 块数编码，
`(heads−1)×8` 不得回绕 ⇒ `heads ≤ 8192`（`kMaxHeads` 守卫的来源）。

**gate**：`sigmoid` 结果 `CAST_RINT` 后按 `valid_rows × heads×2B` 行块
`DataCopyPad` 直写 `y`，无散写。

## 6. 内存与 workspace

- **用户 workspace**：`kBlocks × kSlots × TileM × TileN × sizeof(bf16)`
  = 24×2×256×128×2 = **3 MiB**，按 `(core×kSlots+slot)` 定址，核间零共享。
  tiling 上报 `workspace[0] = LibApiWorkSpaceSize + 3 MiB`。
- **L1**：`TileM × TileN × TileK = 256×128×256`（BF16），由 BlockMmad 内部管理；
  K 维按 `hidden/256`（≤24）个 L1 K 块流水。
- **L0**：K 块固定 64。
- tiling data 仅 6 个 int32 字段：`rows / nCols / heads / part / kShift / hidden`。

## 7. Shape 合同与守卫

host 侧合同集中在 `op_host/qkv_part_rmsnorm_rope_contract.h`（`CheckShapes`），
Tiling 与 InferShape 共用，kernel 不重复校验：

| 守卫 | 规则 | 动机 |
| --- | --- | --- |
| batch | `x.dim0 == 1` | 单 batch 语义 |
| hidden | `hidden > 0 && hidden % 256 == 0 && hidden ≤ 6144` | `kTileK=256` 整除；**6144 为硬上限**：legacy `block_mmad_pingpong.hpp` 把 K 块重排折叠硬编码在 24 块（6144/256）空间内，超限会静默累加错误 K 块而非报错；`native_k_order` 调优常数也绑定该值 |
| heads | 非 gate：`nCols % 128 == 0 && nCols/128 ≤ 8192` | `store_head` 的 uint16 块编码不回绕（§5） |
| gate 宽度 | `0 < nCols ≤ 128` | 单列 tile |
| 平台 | `AIC ≥ 24 && AIV ≥ 48` | 固定 `SetBlockDim(24)` + MIX_AIC_1_2 的最低核数 |
| dtype | x/weight/gamma BF16，rope FP32，y BF16 | op def REQUIRED + AutoContiguous（输入） |

不满足任一条时 Tiling 返回 `GRAPH_FAILED`，kernel 不会上板。InferShape 在
dynamic 模式下放行 `-1` 维（`DynamicShapeSupportFlag(true)`），运行期由 Tiling
按静态合同复检。

## 8. 验证策略

三层互补的看护（本地 C++ 测试套件，不随仓库发布）：

1. **golden（架构无关正确性门）**：CPU 参考实现逐级镜像 §2 舍入链，
   容差比对（2e-2 abs/rel，mismatch==0），覆盖 TileM/ComputeN 切换边界、
   gate 各宽度、rows=1~512 多行形态。
2. **prod（bit-exact 回归门）**：生产形态四分支输出的 FNV-1a 哈希按
   「运行 SoC」选择期望基线（910 legacy / 950 arch35，gate 两架构同值），
   并连跑两次验证 determinism。哈希编码 cube 累加顺序，故基线必须架构感知，
   跨架构位不同≠错误（§2.4）。
3. **reject（失败安全门）**：15 类非法输入（part 越界、hidden 不对齐/超上限、
   heads 超 8192、dtype/format 错配、rows=0 等）必须在 kernel launch 前被拒，
   且输出缓冲不被触碰；拒绝序列之后合法调用仍须成功（设备健康检查）。

## 9. 性能基线

生产形态 `rows=15620, hidden=6144`，Q/K/V/gate 串行调用，warmup=2 / iters=5：

| 指标 | A3（910_93） | A5（Ascend950） | Δ |
| --- | --- | --- | --- |
| 墙钟合计（avg） | 8.750 ms | 7.317 ms | **−16.4%** |
| 设备端合计（Task Duration） | 8.309 ms | 7.249 ms | −12.8% |
| Q 墙钟 / 设备 | 5.394 / 5.181 ms | 4.261 / 4.245 ms | −21.0% / −18.1% |
| Q MAC 利用率 | 66.2% | 85.9% | — |

A5 唯一回退项是 gate 的设备端时间（~163-176 vs ~92-114 µs，占整体 ~2%，
墙钟均值反而 A5 更优）。msprof 双芯片对照定位：gate 在两芯片上都是
MTE2（GM→L1 拷贝）管线打满（A3 忙比 0.89 / A5 0.97，无任何 per-task
构建或 launch 空隙），差距全部来自零复用 HBM 流读的有效带宽——gate 只有
一个列 tile，24 核读互不相交的行 tile、无 L2 跨核复用，192 MB 激活全从
HBM 走：A3 芯片级 ~2.1 TB/s，A5 仅 ~1.2-1.4 TB/s（每核 58-61 GB/s）。
Q/K/V 因相邻任务号共享 A tile 获得 L2 命中（A5 每核 L1 填充 126-133 GB/s），
故不回退。属 A5 访存侧硬件特性，非代码问题。历史优化：`kTileM` 128→256 在
A3 上带来 −12.3%。详细测试方法与全量数据见
《QkvPartRmsnormRope 优化方案与性能测试报告》。
