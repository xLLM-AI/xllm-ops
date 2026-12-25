<!-- Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0 -->

# AlltoallGateMatmulRmsnormGateAdd 算子设计

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Ascend 950PR/Ascend 950DT | × |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | √（仅 Ascend 910_93） |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | × |

## 功能说明

`AlltoallGateMatmulRmsnormGateAdd` 在 [`AlltoallGateMatmul`](./alltoall_gate_matmul.md)（带 `gate`）的基础上，
把 joyo v2 注意力块之后的两步归一化也放进同一个 kernel，一次调用给出三个结果：

```text
y      = (alltoall(x1) ⊙ gate) @ x2                         [rows, N]  注意力输出的投影
h      = residual + rmsnorm(y) ⊙ gate_table[ids]            [rows, N]  残差支路的输出
ffn_in = rmsnorm(h) ⊙ (1 + scale[ids]) + shift[ids]         [rows, N]  MoE 块的输入
```

`y` 的计算与基础算子完全相同（all-to-all、乘门控、矩阵乘的定义见基础算子的文档）。`h` 和 `ffn_in` 替换模型里
紧跟在投影之后的两个 Triton 内核。原来这条路径是「基础算子写 `y` → 归一化内核读 `y` → 写 `h`、`ffn_in`」，
融合之后归一化在矩阵乘写出每个任务的结果时就在同一个 kernel 里完成。

与基础算子的差别：

| | `AlltoallGateMatmul` | `AlltoallGateMatmulRmsnormGateAdd` |
| --- | --- | --- |
| `gate` | 可选 | 必选 |
| `bias`、量化 | 可选（不带 `gate` 时） | 不支持 |
| 数据类型 | bf16 或 float16 | 只有 bf16 |
| 输出 | `y` | `y`、`h`、`ffn_in` |
| 任务划分 | 行数等分 | 按任务表划分，第一个任务较小（见「任务表」） |
| 转置阶段的输入 | 工作区里暂存的数据 | 窗口里的数据（窗口放得下时） |

### 使用范围

| 维度 | 范围 | 超出时行为 |
| --- | --- | --- |
| 用途 | joyo v2 注意力输出投影及其后的两步归一化 | — |
| `x1`、`x2`、`gate`、`heads_per_rank`、`head_dim`、`y` | 与基础算子相同：rank 数为 2、4、8 或 16，`x1` 为 `[rank 数 × rows, heads_per_rank × head_dim]`，`x2` 在 A3 上必须连续，`head_dim` 是 8 的倍数、能整除 256、不小于 32 | aclnn / tiling 拒绝 |
| `N`（`x2` 的列数） | 不超过 8192，且是 64 的倍数 | aclnn / tiling 拒绝 |
| `residual`、`h`、`ffn_in` | 二维 `[rows, N]`，bf16 | aclnn / tiling 拒绝 |
| `norm_weight`、`next_weight` | 一维 `[N]`，bf16 | aclnn / tiling 拒绝 |
| `gate_table`、`scale`、`shift` | 二维 `[S, N]`，bf16，`S > 0` 且三者相同 | aclnn / tiling 拒绝 |
| `ids` | 一维 `[rows]`，int64，取值在 `[0, S)` | 越界的下标按第 0 行处理 |
| `epsilon` | 不小于 0，默认 `1e-6` | aclnn / tiling 拒绝 |

`N` 是 64 的倍数这个限制来自归一化收尾的实现：它的向量指令一律按「每 64 个 float32 元素一个重复」的形式
发出。

## 符号与形状

以 joyo v2 在 16 rank、单样本形状为例（`rows = 7827`，`heads_per_rank = 3`，`head_dim = 128`，`N = 6144`；
`S` 取 2，对应两个 CFG 样本）：

| 名称 | 方向 | 数据类型 | 形状 | 示例 |
| --- | --- | --- | --- | --- |
| `x1` | 输入 | bf16 | `[rank 数 × rows, heads_per_rank × head_dim]` | `[125232, 384]` |
| `x2` | 输入 | bf16 | `[rank 数 × heads_per_rank × head_dim, N]` | `[6144, 6144]` |
| `gate` | 输入 | bf16 | `[rows, rank 数 × heads_per_rank]` | `[7827, 48]` |
| `residual` | 输入 | bf16 | `[rows, N]` | `[7827, 6144]` |
| `norm_weight` | 输入 | bf16 | `[N]` | `[6144]` |
| `gate_table` | 输入 | bf16 | `[S, N]` | `[2, 6144]` |
| `next_weight` | 输入 | bf16 | `[N]` | `[6144]` |
| `scale` | 输入 | bf16 | `[S, N]` | `[2, 6144]` |
| `shift` | 输入 | bf16 | `[S, N]` | `[2, 6144]` |
| `ids` | 输入 | int64 | `[rows]` | `[7827]` |
| `y` | 输出 | bf16 | `[rows, N]` | `[7827, 6144]` |
| `h` | 输出 | bf16 | `[rows, N]` | `[7827, 6144]` |
| `ffn_in` | 输出 | bf16 | `[rows, N]` | `[7827, 6144]` |

算子原型里还有 `bias`、`x1_scale`、`x2_scale`、`comm_scale`、`x1_offset`、`x2_offset` 六个可选输入和输出
`all2all_out`，它们的位置与基础算子相同，本算子不使用，调用时不传。属性也沿用基础算子，另加一个 `epsilon`。

## aclnn 接口

```cpp
aclnnStatus aclnnAlltoallGateMatmulRmsnormGateAddGetWorkspaceSize(
    const aclTensor *x1, const aclTensor *x2, const aclTensor *gate, const aclTensor *residual,
    const aclTensor *normWeight, const aclTensor *gateTable, const aclTensor *nextWeight,
    const aclTensor *scale, const aclTensor *shift, const aclTensor *ids,
    const aclIntArray *alltoAllAxesOptional, const char *group, bool transposeX2, int64_t headsPerRank,
    int64_t headDim, float epsilon, const aclTensor *y, const aclTensor *h, const aclTensor *ffnIn,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnAlltoallGateMatmulRmsnormGateAdd(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
```

`alltoAllAxesOptional` 传空指针或 `[-2, -1]`。PyTorch 侧的绑定在 `test/python_test/RegisterOps.cpp`：

```python
import custom_ops_lib
y, h, ffn_in = (torch.empty(rows, n, dtype=torch.bfloat16, device="npu:0") for _ in range(3))
custom_ops_lib.alltoall_gate_matmul_rmsnorm_gate_add(
    x1, x2t, gate, residual, norm_weight, gate_table, next_weight, scale, shift, ids,
    hcom, True, heads_per_rank, head_dim, 1e-6, y, h, ffn_in)
```

三个输出都必须由调用方预先分配，算子原位写入。调用前的准备与基础算子相同：通信域上先完成过一次集合通信，
同一个通信域上使用窗口的算子依次执行。

## 实现说明

### 与基础算子共用的部分

通信器、转置阶段（含乘 `gate`）、矩阵乘阶段直接使用 `AlltoallGateMatmul` 的实现；窗口直写通信的协议见基础
算子文档的「窗口直写通信」。本算子的不同之处有三点：流水里多了一个归一化收尾阶段；任务按任务表划分；转置
阶段直接读窗口。

本算子默认走窗口直写路径。设置 `XLLM_A2AMM_WINCOMM=0` 时改走基础算子默认的 MC2/AICPU 协议，这时通信、
转置和任务划分与基础算子相同，归一化收尾照常执行；任务表和转置直读窗口只在窗口直写路径上生效。窗口直写
要求通信组内的 rank 在同一台机器上，跨机器的通信组要用 `XLLM_A2AMM_WINCOMM=0`。

### 流水

行方向的任务依次处理，每个任务里四个阶段按下面的顺序衔接。一个 Cube 核和它的两个向量核称为一组。

```text
向量核：通信(i) → 全部向量核同步 → 转置(i) → 置标志 9
         →（i > 0 时）等标志 10 → 全部向量核同步 → 归一化收尾(i−1)
Cube 核：等标志 9 → 矩阵乘(i) → 置标志 10
全部任务处理完后：等标志 10 → 全部向量核同步 → 归一化收尾(最后一个任务)
```

- **收尾与矩阵乘重叠**。第 `i` 个任务的收尾处理的是第 `i−1` 个任务的 `y`，这时 Cube 核正在写第 `i` 个任务的
  `y`，两者的行区间不同。只有最后一个任务的收尾露在矩阵乘之外。
- **标志 10** 由 Cube 核在矩阵乘返回后、在 Fixpipe 流水上置位，所以它对向量核可见时，本组 Cube 核负责的
  输出分片已经全部写回全局内存。
- **标志 10 之后还要做一次全部向量核同步**。一个任务的 `y` 由全部 Cube 核分摊写出，而向量核等到的标志 10
  只能说明本组的 Cube 核写完了。只等本组的标志时，收尾会读到别的 Cube 核还没写完的 `y`。这个问题在第一次
  上板时出现过，当时用「调用前把输出填成 NaN」的办法确认了原因。
- 每个任务的收尾由全部向量核分摊：输出块的行按向量核数连续分段，每个核处理自己的一段。

### 任务表

基础算子把行数等分给各任务。本算子默认改用一张任务表：第一个任务较小，后面的任务较大，最后一个任务取
剩下的行。

整次调用是一条流水。流水开头第一个任务的通信和转置没有矩阵乘可以掩盖，是露在外面的时间；把第一个任务
切小，这段时间就随之缩短。后面的任务用较大的行数，减少每个任务都要付出的固定开销（跨 rank 屏障、片上缓冲
的重新申请）。

默认任务表按下面的规则生成：

```text
第一个任务：1280 行（总行数超过 12000 时为 1536 行），不超过总行数的一半，按 128 行向下取整，最少 128 行
后续任务：  1920 行一个（总行数超过 12000 时先 2560 行、再 3072 行），
            直到剩下的行数不够再放一个整任务（多出不足 256 行时不再添加）
最后一个任务：剩下的全部行数
```

以 7827 行为例，按上面的规则得到 5 个任务：`1280 / 1920 / 1920 / 1920 / 787` 行；2606 行得到两个任务
`1280 / 1326` 行。

行数少时两个任务大致对半最好。16 rank、每个 rank 2606 行（2026-12-24，同一次测量）：`1280 / 1326` 为
1.34 ms，`1303 / 1303` 为 1.35 ms，`1024 / 1582` 为 1.38 ms，`640 / 1966` 为 1.39 ms（旧规则把第一个任务限制在
四分之一以内），单个任务为 1.56 ms。

约束和回退：

| 条件 | 不满足时 |
| --- | --- |
| 任务数不超过 8，不同的行数不超过 5 种（每种行数一份矩阵乘分块） | 改用等分任务 |
| 全部任务的窗口槽位能同时放进窗口：`rank 数 × 总行数 × K × 元素字节数 ≤ HCCL_BUFFSIZE − 1 MiB` | 改用等分任务 |
| 行数太少，放不下「第一个任务 + 256 行」 | 改用等分任务 |

`XLLM_A2AMM_TASKS` 可以直接给出任务表，例如 `"1280,1920"` 表示前两个任务的行数，最后一个任务取剩下的行；
设为 `0` 回到等分任务。默认任务表和等分任务的结果逐位相同，测试里有一项专门检查。

### 转置阶段直接读窗口

基础算子的数据要依次经过「x1 → 对端窗口 → 工作区 → 转置输出」，其中「窗口 → 工作区」的暂存拷贝只是为了
给转置阶段提供输入。本算子在窗口放得下整次调用的全部槽位时去掉这一步：

- 窗口的槽位区不再按任务复用，而是每个任务各有一块，按 `[任务][源 rank][行][K]` 排列，所以任务内部不再
  需要「对端已读走上一个任务的数据」的检查；
- 转置阶段直接从各源 rank 的窗口槽位读数据（本 rank 发给自己的分片不在窗口里，从 `x1` 读），乘 `gate` 后
  写出。

槽位的排列与原来暂存到工作区后的排列相同，只是每个源 rank 的起始地址不同，所以转置阶段只需换一下源地址。
窗口放不下时退回基础算子的做法。工作区的 `commOut` 部分仍然申请，但在这条路径上不再写入。

转置阶段读窗口分片时默认按 256 列分块。joyo v2 的 `rankK = 384` 会被切成 256 加 128 两块，每次搬入是 64 个
512 B（或 256 B）的小块。满足下面的条件时改用整行模式：一个块就是完整的 64 行 × `rankK`，搬入是一段连续的
数据，只用一条搬运指令，搬出的块数也减半。

| 条件 |
| --- |
| `rankK` 是 `head_dim` 的整数倍，且 `rankK / head_dim` 不超过 8 |
| 一个块（64 行 × `rankK`，按输入的数据类型）不超过 48 KiB |
| `head_dim = 128`（乘 `gate` 的快速路径只在 `head_dim = 128` 时启用） |

`rankK = 384`、`head_dim = 128`、bf16 时一个块是 48 KiB，整行模式生效，转置阶段从约 0.23 ms 降到约 0.09 ms
（每个 rank 2606 行）。其它形状仍按 256 列分块。

### 归一化收尾

收尾只在向量核上运行，全部计算在 float32 里进行，中间结果按模型原实现的顺序逐项舍入到 bf16（`T` 表示
bf16）：

```text
inv      = rsqrt(sum(y × y) / N + eps)                          float32 求和
norm     = (y × inv × norm_weight).to(T).to(float32)
h        = (residual + (norm × gate_table[ids]).to(T).to(float32)).to(T).to(float32)
inv2     = rsqrt(sum(h × h) / N + eps)                          用舍入后的 h
ffn_in   = (h × inv2 × next_weight).to(T).to(float32)
           × (1 + scale[ids]).to(T).to(float32)
           + shift[ids]，再 .to(T)
```

实现要点：

- **切分**：每个核把自己那一段行按每批最多 4 行处理，整行留在片上缓冲里。每批按 1024 列分成若干列块，
  分三遍扫描：第一遍读 `y` 求 `inv`；第二遍读 `y`、`gate_table`、`residual`，算出 `h`，写出 `h` 的同时
  累计 `sum(h × h)`；第三遍读 `scale`、`shift`，用留在片上缓冲里的 `h` 算 `ffn_in`。
- **搬入与计算重叠**：一个列块要读的全局数据一次全部发出；处理第 `c` 个列块时，第 `c+1` 个列块的搬入已经
  发到另一套缓冲里。两套缓冲按列块奇偶交替。
- **每行在表里取哪一行**由 `ids` 决定，同一批里各行取的行不同，所以表的数据逐行搬入。
- 通信、转置和收尾共用一个 `TPipe`，前两个阶段每处理一个任务都会重置它。所以收尾在每次处理时重新申请
  缓冲、重新搬入两份权重，结束时再重置一次，把片上缓冲还给下一个任务的通信阶段。

### 调用结束时的释放握手

本算子每次调用结束时做一次跨 rank 的握手：等到每个对端都已把本 rank 写入的数据从窗口里读走，本 rank 才
离开（基础算子文档「窗口直写通信」的第 7 步）。

任务内部的「对端已读走」检查只在槽位按任务复用时才有。使用任务表时每个任务有自己的槽位，任务内部没有
这项检查，这个握手就是唯一的保护。没有它的话，跑得快的 rank 可以先进入下一个共用窗口的算子
（下一层的 `QkvProjectionRmsnormRopeGateAlltoall`）并覆盖窗口，而慢的对端还在读本算子最后一个任务的数据。
反过来的顺序（同层的 QKV 算子之后是本算子）由 QKV 算子最后一个分块结束时的握手保证。

### 调试开关

除基础算子文档列出的几个环境变量之外，本算子还有两个只用于定位问题的开关，它们会使输出无效：

| 环境变量 | 作用 |
| --- | --- |
| `XLLM_A2AMM_STAGEDBG` | 位掩码。bit 0 跳过转置，bit 1 跳过矩阵乘，bit 2 跳过归一化收尾（同步标志照常收发，输出无效）；bit 3 关闭「转置直接读窗口」，回到暂存拷贝（输出不变）；bit 4 在 `x1` 头部记录各阶段的周期计数；bit 5 到 bit 11 用来测量向量核上的计算和访存对 Cube 核矩阵乘的影响（让向量核空转、做指定大小的搬运、给访存加「不进 L2 缓存」的提示等） |
| `XLLM_A2AMM_STAGEAUX` | 上述测量项的附加参数（重复次数） |

## 精度

- `y`：与基础算子相同，`A` 的元素是 `bf16(alltoall(x1) × gate)`，矩阵乘 fp32 累加。
- `h`、`ffn_in`：中间量逐项舍入到 bf16，舍入位置与模型原实现相同。差别只有两处：每行平方和的结合顺序
  （这里每个 64 元素块先求部分和，再两两相加）和 `inv` 的算法（`1 / sqrt(x)`）。两者只影响 `inv` 的最后
  几位。
- 同一个输入连续调用两次，三个输出逐位相同；默认任务表与等分任务（`XLLM_A2AMM_TASKS=0`）逐位相同。

## 性能

16 卡 Ascend 910_93，算子级耗时，各 rank 取中位数后再取中位数。`N = 6144`，`heads_per_rank = 3`，
`head_dim = 128`，全部走窗口直写路径：

| 每个 rank 的行数 | 基础算子 | 本算子 | 未融合（基础算子 + 归一化内核） |
| --- | --- | --- | --- |
| 7827 | 2.70 ms | 3.03 ms | 3.77 ms |
| 15555 | 4.94 ms | 5.83 ms | 6.72 ms |

表中的数字来自 2026-12-22 的几次测量，不全是同一次得到的。「基础算子」和「未融合」两列在同一个时间窗里
测得；「本算子」一列是加入释放握手之后测得的（见下文）。加入握手之前，本算子在与那两列同一个时间窗里
测得 3.22 ms 和 5.85 ms。同一个版本在不同时间窗里的差别可以达到 0.2 ms 左右，所以下面的差值只宜看量级：

- 与未融合路径相比，本算子少 0.55 到 0.74 ms（7827 行）、0.87 到 0.89 ms（15555 行）。
- 与基础算子相比，本算子多 0.33 到 0.52 ms（7827 行）、0.89 到 0.91 ms（15555 行）。多出的时间由两部分
  组成：归一化收尾与矩阵乘重叠之后仍然露在外面的时间（主要是最后一个任务的收尾），以及收尾与矩阵乘
  同时访问内存时矩阵乘被拖慢的时间。

上表的数字包含释放握手。加入握手前后在同一时间窗里交替测量，新版本每个形状 3 次、旧版本每个形状 2 次：
7827 行 3.03 ms 对 3.01 ms，差别在运行之间的波动范围内；15555 行 5.83 ms 对 5.72 ms，约多 0.1 ms。

默认任务表的效果（代码注释里记录的同机对比，2026-12-22，在加入释放握手之前测量）：7827 行从等分任务的
3.24 ms 降到 2.98 ms，15555 行从 5.96 ms 降到 5.67 ms。

### 48 卡模型里的形状

joyo v2 在 48 卡上运行时（16 rank 一组，每个 rank 2606 行），各 rank 对齐后单独测量的耗时（2026-12-24；这里
每个 rank 取各次调用的中位数，再取这些中位数里最小的一个，即最快的 rank）：

| 路径 | 耗时 |
| --- | --- |
| MC2 协议（`XLLM_A2AMM_WINCOMM=0`） | 1.69 ms |
| 窗口直写，转置按 256 列分块 | 1.39 ms |
| 窗口直写，转置整行读入（当前版本） | 1.28 ms（不同时间窗里 1.27 到 1.34 ms） |

当前版本里各部分的耗时（同一个时间窗里逐项跳过测得；`XLLM_WINCOMM_DBG=65` 去掉发送和全部跨 rank 屏障，
`XLLM_A2AMM_STAGEDBG` 跳过指定阶段，输出无效）：

| 保留的阶段 | 耗时 |
| --- | --- |
| 矩阵乘（含向量核与 Cube 核之间的标志握手） | 0.64 ms |
| 转置 + 矩阵乘 | 0.71 ms |
| 转置 + 矩阵乘 + 归一化收尾 | 1.02 ms |
| 只做归一化收尾 | 0.38 ms |
| 整算子（加上通信和跨 rank 屏障） | 1.30 ms |

按这张表，整算子里矩阵乘连同标志握手约 0.64 ms（乘加本身约 0.57 ms，已经达到 Cube 核峰值 354 TFLOPS 的
97%），转置露出约 0.07 ms，归一化收尾约 0.31 ms（单独运行是 0.38 ms，只有一小部分藏进了矩阵乘），通信和
跨 rank 同步露出约 0.3 ms（整算子 1.30 ms 对不通信的 1.02 ms；按流水的顺序，这部分主要是开头第一个任务的
发送，之前没有矩阵乘可以掩盖）。

任务表在当前版本上的差别很小：第一个任务取 640、896、1024、1280 行，以及三个任务的 `1024 / 1024`、
`1280 / 1280`，整算子都在 1.29 到 1.33 ms 之间，没有超出运行之间的波动，所以保留 `1280 / 1326`。

试过、没有保留的两项改动：

- 发送阶段改成每个向量核负责对端分片里的一段连续区间。只测通信阶段时没有差别，但整算子在 7827 行慢约
  0.1 ms，15555 行慢约 0.2 ms，2606 行也没有收益。
- 行数多时把任务表改成两个任务（第一个任务 1920 或 3840 行）：7827 行慢 0.4 到 0.5 ms，15555 行慢 0.8 到
  1.1 ms，都比默认任务表（第一个任务之后的任务逐级变大）慢。

当前版本与改动前在同一个时间窗里交替测量，各两次。改动前指上一版在窗口直写路径上的耗时（它的默认路径是
MC2 协议，2606 行时 1.69 ms）：

| 每个 rank 的行数 | 改动前 | 当前版本 |
| --- | --- | --- |
| 2606 | 1.40 / 1.41 ms | 1.27 / 1.29 ms |
| 7827 | 3.01 / 3.10 ms | 2.97 / 2.96 ms |
| 15555 | 5.83 / 5.80 ms | 5.71 / 5.72 ms |

模型内的耗时并不等于上面的数字。48 卡的一次 profile（rank 0、16、32）里，本算子每次调用的中位数是 3.88、
4.90、4.51 ms，其中大部分时间是在等本机 16 个 rank 里最晚启动的那个 rank：等得最短的一次调用（2.93 ms）
里也有约 1.2 ms 属于等待。那次运行走的是 MC2 协议路径。被采集的三个 rank 都不是最晚的，所以等待的长短
由别的 rank 决定，算子内部的优化只缩短最晚的那个 rank 自己的工作时间。

在 joyo v2 模型里的效果（xllm 侧的接入代码不在本仓库）：16 rank 的 50 步运行，同时启用本算子和
`QkvProjectionRmsnormRopeGateAlltoall` 时快 1.55%；蒸馏模型的 8 步请求快 2% 到 3.5%。

## 测试

`test/python_test/test_alltoall_gate_matmul_rmsnorm_gate_add.py`，依赖与基础算子的测试相同，在默认的窗口
直写路径上运行。每个 rank 上的检查项：

1. `y` 与「同一个 bf16 `A` 的 float32 矩阵乘」比较，最大绝对误差不超过参考值平均幅度的 5%；
2. `h`、`ffn_in` 与「在算子自己的 `y` 上按同样的舍入顺序用 torch 复算」比较。算子的求和顺序不同，中间量
   会差一个 bf16 最小单位，容差按相加各项的幅度给出，`h` 的误差按 `|inv2 × next_weight × (1 + scale)|`
   传递到 `ffn_in` 的容差里；
3. 连续调用两次，三个输出逐位相同；
4. 调用前用 NaN 填充的三个输出缓冲被完全覆盖（上一个任务的收尾与当前任务的矩阵乘同时进行）；
5. 默认任务表与 `XLLM_A2AMM_TASKS=0` 的结果逐位相同。

环境变量 `WORLD_SIZE`（默认 `2`）、`A2AMM_ROWS`（默认 `7827`）、`A2AMM_N`（默认 `6144`）的含义与基础算子
的测试相同。

```bash
cd test/python_test
python3 setup.py build bdist_wheel && pip3 install --force-reinstall --no-deps dist/custom_ops_lib*.whl
WORLD_SIZE=16 python3 -m pytest -q test_alltoall_gate_matmul_rmsnorm_gate_add.py
```

图模式下的 shape 与 dtype 推断（包括 `h`、`ffn_in` 的类型和形状）由
`test/cpp_test/alltoall_gate_matmul_infer_test.cpp` 检查，见
[`AlltoallGateMatmul` 的「测试」](./alltoall_gate_matmul.md#测试)。

## 构建

与基础算子相同，见 [`AlltoallGateMatmul` 的「构建」](./alltoall_gate_matmul.md#构建)。

## 已知限制

| 限制 | 说明 |
| --- | --- |
| 只支持 Ascend 910_93 和 bf16 | 其它产品和数据类型没有实现 |
| 不支持 `bias` 和量化 | 算子原型保留了这些可选输入的位置，但内核不使用 |
| 任务表、转置直接读窗口只在窗口直写路径上生效 | 本算子默认走窗口直写；设了 `XLLM_A2AMM_WINCOMM=0`（或 `XLLM_A2AMM_AIVPLAN=0`）时回到 MC2 协议路径，通信、转置和任务划分与基础算子相同。16 rank 组跨越多台机器时必须设 `XLLM_A2AMM_WINCOMM=0` |
| 模型内的耗时有一大部分是在等最晚启动的 rank | 算子的第一个跨 rank 屏障要等所有 rank 都启动本次调用。模型内的测量（2026-12-21，16 rank 的蒸馏形状）里，本算子每次调用的平均耗时约 8.25 ms，其中约 3.2 ms 属于这部分等待，不受算子内部优化影响。这是模型级的收益（见「性能」）明显小于算子级收益的原因之一。48 卡（16 rank 一组）的测量见「性能」一节 |

## 文件清单

路径相对 `xllm_ops/mc2/alltoall_gate_matmul_rmsnorm_gate_add/`。

| 文件 | 作用 |
| --- | --- |
| `op_host/alltoall_gate_matmul_rmsnorm_gate_add_def.cpp` | 算子原型：在基础算子上加归一化收尾的 7 个输入、2 个输出和 `epsilon` |
| `op_host/alltoall_gate_matmul_rmsnorm_gate_add_infershape.cpp` | `y`、`h`、`ffn_in` 的形状与数据类型推断 |
| `op_host/op_api/aclnn_alltoall_gate_matmul_rmsnorm_gate_add.h`、`alltoall_gate_matmul_rmsnorm_gate_add_base.cpp` | aclnn 两段式接口、参数校验 |
| `op_host/op_tiling/alltoall_gate_matmul_rmsnorm_gate_add_tiling_base.cpp` | 任务切分、默认任务表的生成与回退 |
| `op_host/op_tiling/arch32/alltoall_gate_matmul_rmsnorm_gate_add_tiling.cpp` | A3 的 tiling：输入校验、每种任务行数一份矩阵乘分块 |
| `op_kernel/arch32/alltoall_gate_matmul_rmsnorm_gate_add.cpp` | 内核入口，组装四个阶段 |
| `op_kernel/alltoall_gate_matmul_rmsnorm_gate_add_pipeline.h` | 四阶段流水、核间同步、转置直接读窗口的设置 |
| `op_kernel/alltoall_gate_matmul_rmsnorm_gate_add_kernel_base.h` | 每个任务的各阶段地址与大小 |
| `op_kernel/mc2_rmsnorm_gate_add_epilogue.h` | 归一化收尾 |
| `test/python_test/test_alltoall_gate_matmul_rmsnorm_gate_add.py` | pytest 用例 |
| `test/python_test/RegisterOps.cpp` | PyTorch 侧绑定 |
