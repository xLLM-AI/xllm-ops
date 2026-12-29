<!-- Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0 -->

# AlltoallGateMatmul 算子设计

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Ascend 950PR/Ascend 950DT | × |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | √（仅 Ascend 910_93） |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | × |

本仓库只为 `ascend910_93` 定义了算子原型。算子来自
[ops-transformer](https://gitcode.com/cann/ops-transformer.git) 的同名算子，xllm-ops 在它上面加了可选的
`gate` 输入和一条窗口直写的通信路径（见「实现说明」）。

## 功能说明

在 Ulysses 序列并行里，注意力计算之后每个 rank 持有全部 token 的一部分 head。注意力输出投影需要对每个
token 的全部 head 做矩阵乘，所以投影之前要先把 token 按 rank 重新分布（all-to-all）。`AlltoallGateMatmul`
把这次 all-to-all、随后的逐列缩放和矩阵乘放进一个 kernel：

```text
y = (alltoall(x1) ⊙ gate) @ x2 [+ bias]
```

joyo v2 用它替换「all-to-all → 转置 → 乘门控 → matmul」这一串算子。在注意力输出之后紧跟归一化的场景，
使用进一步融合的 [`AlltoallGateMatmulRmsnormGateAdd`](./alltoall_gate_matmul_rmsnorm_gate_add.md)。

### 计算步骤

记 `R = world_size`，`rows = M / R`，`H = heads_per_rank`，`D = head_dim`，`K = H × D`。

```text
1. all-to-all：每个 rank 的 x1 形状为 [M, K]，其中第 r × rows 到 (r+1) × rows − 1 行要发往 rank r。
   交换之后 rank r 得到 A0[t][s × K + c] = x1(s)[r × rows + t][c]，形状 [rows, R × K]，
   即本 rank 的 rows 个 token、来自全部源 rank s 的 K 列。
2. 乘门控：gate 形状为 [rows, R × H]，第 (t, s × H + h) 个系数乘到 A0 的第 t 行、
   第 s × K + h × D 列起的 D 个元素上（每个系数沿 head_dim 连续重复 D 次），结果舍入到 x1 的数据类型：
   A[t][s × K + h × D + d] = bf16( A0[t][s × K + h × D + d] × gate[t][s × H + h] )
3. 矩阵乘：y = A @ x2，形状 [rows, N]，fp32 累加。
```

`gate` 可以省略。省略时算子就是 ops-transformer 原来的 `AlltoallGateMatmul`，只做「all-to-all + matmul」，
可以带 `bias`。

### 使用范围

| 维度 | 范围 | 超出时行为 |
| --- | --- | --- |
| 用途 | Ulysses 注意力输出投影前的 token 重分布与投影 | — |
| 通信域 | `group` 对应的 HCCL 通信域，rank 数为 2、4、8 或 16 | tiling / 形状推断拒绝 |
| `x1` | 二维 `[M, K]`，`M` 能被 rank 数整除，`K ≤ 65535`；`M = rank 数 × rows` | tiling / 形状推断拒绝 |
| `x2` | 二维，`transpose_x2=false` 时为 `[rank 数 × K, N]`，`transpose_x2=true` 时为 `[N, rank 数 × K]`；在 A3 上必须连续 | aclnn 拒绝 |
| `gate` | 二维 `[rows, rank 数 × H]`，数据类型与 `x1` 相同；`H × D` 必须等于 `K` | aclnn / tiling 拒绝 |
| `head_dim` | 8 的倍数、能整除 256、且不小于 32（模型取 128） | tiling 拒绝 |
| `y` | 二维 `[rows, N]`，数据类型与 `x1` 相同 | tiling 拒绝 |
| `bias` | 数据类型为 `x1` 的数据类型或 float32，形状沿用 ops-transformer 原算子的约定；给出 `gate` 的接口不支持 `bias` | — |
| 数据类型 | `x1`、`x2`、`y`：bf16 或 float16（仓库内的测试只用 bf16） | aclnn 拒绝 |
| 其它 | `transpose_x1` 必须为 `false`；`all2all_axes` 为空或 `[-2, -1]`；`group` 名称不超过 128 字节 | aclnn 拒绝 |

`head_dim` 的三个限制来自转置阶段乘门控的实现：它按 256 列一块处理，要求每块内的列与 head 对齐；门控系数
先转成 float32，再经 `Brcb` 展开，一个 32 字节的块里最多放 8 个系数。

aclnn 层或 tiling 拒绝的调用不会启动 kernel，输出缓冲不被改写。

### 两条通信路径

| 路径 | 启用方式 | 做法 |
| --- | --- | --- |
| MC2 协议（默认） | 不设置环境变量 | 内核登记通信任务，由 AICPU 上的 MC2 server 任务执行 HCCL AlltoAll |
| 窗口直写 | `XLLM_A2AMM_WINCOMM=1` | 向量核把数据直接写进目的 rank 的 HCCL 共享内存窗口，不经过 AICPU |

两条路径的转置、矩阵乘两个阶段相同，只有通信阶段不同。窗口直写路径不启动 AICPU 的 MC2 server 任务，数据
由向量核直接写进对端窗口，再暂存到工作区。下文和性能数据都以这条路径为准。

## 符号与形状

以 joyo v2 在 16 rank、单样本形状为例（`rows = 7827`，`H = 3`，`D = 128`，`N = 6144`）：

| 名称 | 方向 | 数据类型 | 形状 | 示例 | 说明 |
| --- | --- | --- | --- | --- | --- |
| `x1` | 输入 | bf16 | `[rank 数 × rows, H × D]` | `[125232, 384]` | 注意力输出，本 rank 负责的 head |
| `x2` | 输入 | bf16 | `[rank 数 × H × D, N]` | `[6144, 6144]` | 输出投影的权重 |
| `gate` | 输入（可选） | bf16 | `[rows, rank 数 × H]` | `[7827, 48]` | 注意力输出的门控 |
| `bias` | 输入（可选） | bf16 / float32 | 沿用 ops-transformer 的约定 | — | 只有不带 `gate` 的接口可用 |
| `y` | 输出 | bf16 | `[rows, N]` | `[7827, 6144]` | 投影结果 |
| `all2all_out` | 输出（可选） | bf16 | `[rows, rank 数 × H × D]` | — | 本仓库的调用路径不使用 |

属性：

| 名称 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `group` | String（必填） | — | HCCL 通信域名 |
| `world_size` | Int（必填） | — | 通信域的 rank 数 |
| `transpose_x2` | Bool | `false` | `x2` 是否已转置 |
| `heads_per_rank` | Int | `0` | 本 rank 负责的 head 数 `H`；给出 `gate` 时必须为正 |
| `head_dim` | Int | `0` | 每个 head 的维度 `D`；给出 `gate` 时必须为正 |
| `bias`、量化相关 | — | — | 其余输入与属性沿用 ops-transformer 的算子原型，带 `gate` 的路径不使用 |

## aclnn 接口

带 `gate` 的调用使用下面两个接口（`x1`、`x2`、`gate`、`output` 的约束见「使用范围」）：

```cpp
aclnnStatus aclnnAlltoallGateMatmulWithGateGetWorkspaceSize(
    const aclTensor *x1, const aclTensor *x2, const aclTensor *biasOptional, const aclTensor *gateOptional,
    const aclIntArray *alltoAllAxesOptional, const char *group, bool transposeX2, int64_t headsPerRank,
    int64_t headDim, const aclTensor *output, const aclTensor *alltoAllOutOptional,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnAlltoallGateMatmulWithGate(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
```

- `gateOptional` 为空指针时等价于 `aclnnAlltoallGateMatmul`，此时 `headsPerRank` 和 `headDim` 必须为 0。
- 不带 `gate` 的原接口 `aclnnAlltoallGateMatmulGetWorkspaceSize` / `aclnnAlltoallGateMatmul` 仍然保留。
- 接口里没有 `world_size`：tiling 从 `group` 对应的通信域读取 rank 数。

PyTorch 侧的绑定在 `test/python_test/RegisterOps.cpp`（扩展名 `custom_ops_lib`），用法与测试一致：

```python
import custom_ops_lib
# x1  : [rank 数 * rows, heads_per_rank * head_dim]
# x2t : x2.t().contiguous()，即 [N, rank 数 * heads_per_rank * head_dim]
# gate: [rows, rank 数 * heads_per_rank]
y = torch.empty(rows, n, dtype=torch.bfloat16, device="npu:0")
custom_ops_lib.alltoall_gate_matmul(x1, x2t, gate, hcom, True, heads_per_rank, head_dim, y)
```

`hcom` 是通信域的 HCCL 通信域名（torch_npu 的 `get_hccl_comm_name`）。使用窗口直写路径时，调用前必须先在
这个通信域上完成一次集合通信：HCCL 的共享内存窗口在通信域第一次通信之后才建立，之前启动的算子读不到窗口
地址。另外，同一个通信域上所有使用窗口的算子（本算子、`AlltoallGateMatmulRmsnormGateAdd`、
`QkvProjectionRmsnormRopeGateAlltoall`）共用这块窗口，调用方要保证它们依次执行，例如放在同一条流上。

## 实现说明

### 目录与来源

算子目录是 `xllm_ops/mc2/alltoall_gate_matmul/`。通信、转置、矩阵乘三个阶段的通用模板，以及主机侧的公共
校验代码，来自仓库的 `third_party/ops-transformer` 子模块，不复制进本仓库。本算子和
`AlltoallGateMatmulRmsnormGateAdd` 共用的代码和构建支持放在 `xllm_ops/mc2/common/`：窗口直写通信器和带 `gate`
的转置阶段（`op_kernel/`），`gate` 扩展的输入、属性序号（`op_host/alltoall_gate_matmul_ext.h`，上游的 tiling
代码原样使用），以及 `mc2_common.cmake`。算子自己的源码由框架的 `add_modules_sources` 按目录收集；
`mc2_common.cmake` 把子模块里两个算子用到的 mc2 主机源码编译进公共的主机目标，再加上内核的 include 目录（子模块的
`mc2` 目录和 `mc2/common/op_kernel`），一次构建只做一次。

`mc2/common/utils/mc2_comm_algo_selector.{h,cpp}` 是子模块里同名文件的修正版：增加拓扑标志
`TOPO_FLAG_L0_NONCOVER_INST`，使混联（mesh + CLOS）的表项不再命中全互联拓扑。构建时编译这一份，不编译子模块里的
那份；其余 mc2 源码都用子模块里的原文件。

`mc2/common/op_host/cann_log_macros.h` 用于在 CANN 9.0.0 的工具包上编译 ops-transformer 的 mc2 主机源码：它修正
其中一个写错的日志宏。mc2 源码还引用 opbase 的 `op_host/util/op_const_def.h`。这个头文件不在 ops-transformer
仓库里，CANN 工具包也没有：ops-transformer 自己的构建在配置阶段用 `cmake/third_party/opbase.cmake` 按其固定的
提交把 opbase 取到检出的 `third_party/opbase` 目录。`mc2_common.cmake` 在配置阶段调用同一个脚本（目录已存在时
直接复用，否则从 `https://atomgit.com/cann/opbase.git` 下载），再把其中的 `include/op_common` 加进这些源码的
include 路径。仓库里不保存它的副本。

### 主机侧

tiling 依次完成输入校验、通信与计算的切分、矩阵乘分块和通信任务的填写。

1. **输入校验**：沿用 ops-transformer 的公共校验（数据类型、形状关系、`all2all_out`），再检查 `gate` 的形状、
   数据类型和 `head_dim` 的取值。
2. **任务切分**：行方向切成若干个任务，每个任务是一次通信和一次矩阵乘的单位。窗口直写路径按约每 2048 行一个
   任务切分，任务数限制在 2 到 8 之间（`XLLM_A2AMM_TILECNT` 可覆盖，仅用于调试）。之后按窗口容量收紧：
   一个任务的全部源 rank 分片要一起放进窗口，所以
   `rank 数 × 每任务行数 × K × 元素字节数 ≤ HCCL_BUFFSIZE（MiB，默认 200）− 1 MiB`，超出就继续切小。
3. **矩阵乘分块**：主块和尾块各算一份 tiling（`Mc2MatmulV3` 的分块器）。
4. **tilingKey**：沿用 ops-transformer 的编码。`gate` 存在时在最高位（bit 8）加 1，键值等于原键值加 256，
   所以不带 `gate` 时选到的内核与原来相同。

工作区大小为「高阶 API 工作区 + `commLen` + `permuteLen` + `biasLen`」。`commLen` 是 all-to-all 结果的
大小（`M × K × 元素字节数`，按 512 字节对齐），`permuteLen` 与它相等，存转置之后的矩阵 `A`。按上面的示例
形状，两者各约 91.7 MiB（125232 × 384 × 2 字节）。

### 内核流水

内核按 1 个 Cube 核配 2 个向量核的方式启动（`KERNEL_TYPE_MIX_AIC_1_2`），Cube 核数等于平台的全量 Cube 核。
行方向的任务依次处理，每个任务内三个阶段按下面的顺序衔接：

```text
向量核：通信(i) → 全部向量核同步 → 转置(i)，结果写进工作区的 A → 置标志 9
Cube 核：等标志 9 → 矩阵乘(i)
```

- 转置的搬出在 MTE3 流水上完成。向量核先用标志 8 等到本核的搬出结束，再置标志 9；本组的 Cube 核等到
  标志 9 才开始读 `A`。
- **通信**（窗口直写路径）：见下一小节。
- **转置**：把 `[源 rank][行][K]` 排列的 all-to-all 结果重排成 `[行][rank 数 × K]`。按 64 行 × 256 列分块，
  各向量核分摊。给出 `gate` 时，在搬入和搬出之间于片上缓冲里完成乘法：数据转成 float32，乘以展开后的门控
  系数，再舍入回原数据类型。`head_dim` 为 128 时走一条省去系数展开的路径，每条乘法指令让同一个系数块被
  读取两次。门控系数的搬入与数据的搬入、计算、搬出用三块缓冲重叠起来。
- **矩阵乘**：由 ops-transformer 的 `MatmulImpl`（mat_mul_v3）完成，`A` 为 `[每任务行数, rank 数 × K]`，
  `x2` 为 `[rank 数 × K, N]`，输出写到 `y` 的对应行。

### 窗口直写通信

HCCL 为每个通信域的每个 rank 准备一块共享内存窗口，通信域里的每个 rank 都能直接写入对端的窗口。内核从
`GetHcclContext` 返回的上下文里读到本 rank 的窗口地址和每个对端的窗口地址。窗口的布局是：

```text
[槽位区：每个任务一份，按 [源 rank][每任务行数][K] 紧排][空闲][标志区：窗口末尾的 4 KB]
```

标志区里放了三个 int32 的字，每个 rank 的窗口里各有一份：

| 字 | 在标志区里的偏移 | 含义 |
| --- | --- | --- |
| 进度字 | +16 | 本 rank 已经完成到第几个任务的数据发送 |
| 消费字 | +32 | 本 rank 已经从窗口里读走了几个任务的数据 |
| 纪元字 | +48 | 本 rank 正在执行第几次调用 |

协议如下：

```text
每次调用的入口：
  1. 块 0 把本 rank 的进度字、消费字清零，最后把纪元字加一。
  2. 所有向量核等到每个对端的纪元字都不再等于上一次调用的值，才开始发送。
     这一步不依赖各 rank 的启动先后：先启动的 rank 等后启动的 rank。
每个任务：
  3. 槽位按任务复用时，先确认每个对端都已读走本 rank 上一个任务的数据（消费字）。
  4. 发送：全部向量核把 x1 里发往每个对端的分片按交错条带直接写进对端窗口里本任务的槽位。
     发往本 rank 的分片不发送。
  5. 数据屏障：等到每个对端的进度字都到达本任务的序号，说明各源 rank 发给本 rank 的数据都已到齐。
  6. 暂存：把窗口里各源 rank 的分片（以及 x1 里本 rank 自己的分片）拷到工作区的 commOut，
     排成转置阶段需要的布局。
调用结束时：
  7. 释放握手：等到每个对端的消费字都到达本次调用的任务总数。
```

几个设计要点：

- **进度字和消费字用「大于等于」判断，不用「等于」**。各 rank 的进度可能相差一个任务，先到的 rank 会把
  正好等于等待值的那个数覆盖掉；用「等于」判断会错过它，落后的 rank 一直等到超时。
- **入口用纪元字而不是进度字判断**。窗口里的标志在两次调用之间不会清零，只看进度字是否变化的话，上一次
  调用留下的值会被当成本次调用的信号。
- **读对端的标志之前先让缓存行失效**（`DataCacheCleanAndInvalid`）。内核里对标量读取有缓存，对端写进来的
  新值不刷新缓存就看不到。
- **发送的目的 rank 按轮转顺序访问**。所有 rank 同时向同一个对端写会造成链路热点，数据屏障的等待时间比
  拷贝本身长得多。
- **等待有上限**。每次等待最多自旋 2000 万次（按代码注释里的估计约 15 到 30 秒），设计意图是让真正的
  协议死锁先以内核或流的超时暴露出来，而不是无限自旋。
- **释放握手只在调用结束时做一次**。任务内部的消费字检查只保护本次调用内的槽位复用。调用结束时，快的
  rank 可能已经开始执行下一个共用这块窗口的算子并覆盖槽位，而慢的对端还在读本算子最后一个任务的数据。
  释放握手保证一个 rank 离开本次调用之前，所有对端都已读完它的数据。它比没有握手时多一次跨 rank 屏障，
  实测代价见 [AlltoallGateMatmulRmsnormGateAdd](./alltoall_gate_matmul_rmsnorm_gate_add.md#性能)。

数据搬运走「全局内存 → 片上缓冲 → 全局内存」的路由，`DataCopyPad` 可以处理任意长度。片上缓冲分成 8 个
槽位轮流使用，默认每个槽位 16 KB：一个槽位在等远端写入完成时，其它槽位可以继续搬，不必在每一段数据上都
停下来等。缓冲注册在 kernel 的 `TPipe` 上，并且在每个任务开始时重新注册，因为转置阶段每个任务都会重置
`TPipe`。

窗口直写路径不启动 AICPU 的 MC2 server 任务，aclnn 层为此向框架登记 MTE 类型的 server，并把通信模式
以 `aiv` 计划传给下层。这两处修改只在 `XLLM_A2AMM_WINCOMM=1` 时生效。

### 调试开关

以下环境变量只用于定位问题，会改变算子的行为或使输出无效，正常运行时不要设置。

| 环境变量 | 取值 | 作用 |
| --- | --- | --- |
| `XLLM_A2AMM_WINCOMM` | `1` | 启用窗口直写路径；不设置或为 `0` 时走 MC2 协议。`AlltoallGateMatmulRmsnormGateAdd` 相反：默认走窗口直写路径，设为 `0` 时走 MC2 协议 |
| `XLLM_A2AMM_AIVPLAN` | `0` | 窗口直写路径下退回 AICPU server 类型（仅用于对照） |
| `XLLM_A2AMM_TILECNT` | 任务数 | 覆盖窗口直写路径的任务数 |
| `XLLM_WINCOMM_DBG` | 位掩码，按十进制解析（`65` = bit 0 + bit 6，写成 `0x41` 会被读成 0） | bit 0 跳过发送；bit 1 跳过暂存；bit 3 在 `x1` 头部写调试标记（破坏数值）；bit 4–5 选择搬运缓冲总量 128K / 32K / 8K / 160K；bit 6 跳过全部屏障；bit 7 通信阶段整体旁路 |
| `HCCL_BUFFSIZE` | MiB | 窗口大小，默认 200；tiling 用它计算任务行数的上限 |

## 精度

矩阵 `A` 的每个元素是 `bf16(alltoall(x1) × gate)`，与未融合路径里「乘门控后得到 bf16 张量」的舍入位置相同。
测试用同样的 bf16 `A` 做 float32 矩阵乘作为参考。矩阵乘的累加顺序由 mat_mul_v3 的分块决定，与参考实现
不同；测试的判据是 `y` 与参考的最大绝对误差不超过参考值平均幅度的 5%。同一个输入连续调用两次的结果逐位
相同。

## 性能

16 卡 Ascend 910_93，算子级耗时，各 rank 取中位数后再取中位数，窗口直写路径，2026-12-22 测量：

| 每个 rank 的行数 | `AlltoallGateMatmul` | 说明 |
| --- | --- | --- |
| 7827 | 2.70 ms | 单样本形状 |
| 15555 | 4.94 ms | 双样本形状 |

这组数字是在加入「释放握手」之前测的。握手是此后加入的，每次调用多一次跨 rank 屏障；在
`AlltoallGateMatmulRmsnormGateAdd` 上测得它的代价是 7827 行在运行之间的波动范围内、15555 行约 0.1 ms
（见该算子文档的「性能」）。本算子在加入握手之后没有单独重测。

两个形状的 `N` 均为 6144，`heads_per_rank = 3`，`head_dim = 128`。与未融合路径的对比以及加上归一化收尾
之后的数字见 [`AlltoallGateMatmulRmsnormGateAdd`](./alltoall_gate_matmul_rmsnorm_gate_add.md#性能)。

## 测试

`test/python_test/test_alltoall_gate_matmul.py`，依赖 `custom_ops_lib`（由 `test/python_test/RegisterOps.cpp`
构建）和 `ASCEND_CUSTOM_OPP_PATH` 指向的算子包。测试固定设置 `XLLM_A2AMM_WINCOMM=1`。

每个 rank 上的检查项：

1. `y` 与「同一个 bf16 `A` 的 float32 矩阵乘」比较，最大绝对误差不超过参考值平均幅度的 5%；
2. 连续调用两次的结果逐位相同；
3. 调用前用 NaN 填充的输出缓冲被完全覆盖。

| 环境变量 | 默认值 | 含义 |
| --- | --- | --- |
| `WORLD_SIZE` | `2` | rank 数 |
| `A2AMM_ROWS` | `7827` | all-to-all 之后每个 rank 的行数 |
| `A2AMM_N` | `6144` | `x2` 的列数 |

```bash
cd test/python_test
python3 setup.py build bdist_wheel && pip3 install --force-reinstall --no-deps dist/custom_ops_lib*.whl
WORLD_SIZE=16 python3 -m pytest -q test_alltoall_gate_matmul.py
```

图模式下的 shape 与 dtype 推断不由这个测试覆盖（aclnn 路径不调用它们，输出张量的类型和形状由调用方
给出）。`test/cpp_test/alltoall_gate_matmul_infer_test.cpp` 加载算子包里的原型库，直接调用注册的推断函数，
不需要 NPU：

- 不带量化属性时，各输出的类型是 `x1` 的类型；显式给出 `y_dtype` 时 `y` 使用它；量化而不给 `y_dtype` 时
  推断失败；
- `y` 的形状，以及 `all2all_out` 是否随 `alltoall_out_flag` 给出、形状如何。

同一个测试也检查 `AlltoallGateMatmulRmsnormGateAdd`（另检查 `h`、`ffn_in` 的类型和形状）。

## 构建

三个算子都在 `xllm_ops/build_aclnn.sh` 的 `ascend910_93` 完整构建列表里，完整构建会一并产出。只构建这几个
算子时，列表里要带上一个 aclnn 类型的算子（例如 `layer_norm_fwd`）：在未改动的框架下，只含 aclnn_inner 类型
算子的过滤构建不会生成 aclnn 分组的算子信息文件，构建会失败，上游的 `dispatch_ffn_combine` 也一样。

```bash
bash build.sh -n "layer_norm_fwd;alltoall_gate_matmul;alltoall_gate_matmul_rmsnorm_gate_add;qkv_projection_rmsnorm_rope_gate_alltoall" -c ascend910_93
```

构建依赖 `third_party/ops-transformer` 子模块（提供 mc2 的公共源码），`build.sh` 在选中本算子时会自动初始化
这个子模块。

## 已知限制

| 限制 | 说明 |
| --- | --- |
| 只支持 Ascend 910_93 | 算子原型只为它定义了配置。目录里保留了 ops-transformer 的 A2 内核代码，但 A3 的 tiling 只在 `Ascend910_93` 上生效，A2 上不可用，也没有验证 |
| 乘 `gate` 只在 A3 的转置阶段实现 | 带 `gate` 的接口固定通信模式为 MC2 协议，窗口直写路径由环境变量另外启用 |
| rank 数只支持 2、4、8、16 | 形状推断和 tiling 都会检查 |
| 窗口上下文的结构只在 CANN 9.0.0 上核对过 | 窗口地址是按 CANN 9.0 工具包里的 HCCL 上下文布局读取的，910B 之外的芯片用同一种布局；更新的版本没有检查 |
| 使用窗口的算子在同一个通信域上必须依次执行 | 它们共用一块窗口，数据区相互重叠 |
| 只在 bf16 下测试 | 接口接受 float16，但仓库内没有 float16 的测试 |

## 文件清单

路径相对 `xllm_ops/mc2/alltoall_gate_matmul/`。

| 文件 | 作用 |
| --- | --- |
| `op_host/alltoall_gate_matmul_def.cpp` | 算子原型：输入、属性、输出，`ascend910_93` 的配置 |
| `op_host/alltoall_gate_matmul_infershape.cpp` | 形状与数据类型推断，`world_size` 等校验 |
| `op_host/op_api/aclnn_alltoall_gate_matmul.h`、`alltoall_gate_matmul_base.cpp` | aclnn 两段式接口、参数校验、通信路径的登记 |
| `op_host/op_tiling/alltoall_gate_matmul_tiling_base.cpp` | 任务切分、窗口容量上限、工作区大小 |
| `op_host/op_tiling/arch32/alltoall_gate_matmul_tiling.cpp` | A3 的 tiling：输入校验、矩阵乘分块、tilingKey |
| `op_kernel/arch32/alltoall_gate_matmul.cpp` | 内核入口，按通信路径和 `gate` 组装三个阶段 |
| `op_kernel/alltoall_gate_matmul_pipeline.h` | 三阶段流水与核间同步 |
| `../common/op_kernel/mc2_vec_transpose_gate.h` | 转置阶段，在片上缓冲里乘 `gate`（两个 all-to-all 算子共用，`xllm_ops/mc2/common/`） |
| `../common/op_kernel/window_communicator.h` | 窗口直写通信器（两个 all-to-all 算子共用） |
| `test/python_test/test_alltoall_gate_matmul.py` | pytest 用例 |
| `test/cpp_test/alltoall_gate_matmul_infer_test.cpp` | 主机侧的 shape 与 dtype 推断检查（两个融合算子共用） |
| `test/python_test/RegisterOps.cpp` | PyTorch 侧绑定 |
